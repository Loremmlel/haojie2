"""从冻结自对弈的压缩轨迹复算混合批，分离裁剪前各任务对同一网络的梯度。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from training.haojie.model import Network
from training.haojie.runtime.compute import Compute, GRADIENT_LIMIT, POLICY_ENTROPY
from training.haojie.runtime.config import Config
from training.haojie.runtime.storage import Replay


def learner(checkpoint, device, seed):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    engine = Compute()
    engine.config = Config.from_checkpoint(saved)
    engine.stats = Counter(updates=saved["stats"]["updates"])
    engine.initialize_network(device, saved["model"])
    engine.restore_optimizer(saved["optimizer"], legacy=Network.legacy_key(saved["model"]))
    torch.manual_seed(seed)
    return engine


def load_games(directory, limit=None):
    # 完整局按局号留出两个独立组。首波以后衍生的残局可能来自留出局，全部排除。
    with (directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        for index, row in enumerate(map(json.loads, stream)):
            if limit is not None and index >= limit:
                break
            number = row["game"]
            if row["winner"] is None or row["partial"] or row["kind"] not in ("endgame", "full"):
                continue
            path = directory / f"game-{number:06d}.pt"
            if not path.is_file():
                continue
            if row["kind"] == "endgame":
                if number < 64:
                    yield "endgame", path
            else:
                yield ("fit", "fit", "fit", "dev", "test")[number % 5], path


def read_game(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def replay_games(directory, seed, limit=None):
    # 屏蔽一部分整局的终局标签，模拟在途席。保留全部已采集的未来回传。
    groups = {"fit": [], "endgame": []}
    for key, path in load_games(directory, limit):
        if key in groups:
            groups[key].append(path)
    rng = np.random.default_rng(seed)
    full, short = groups.values()
    if len(full) < 12:
        raise ValueError("至少需要 12 盘完整拟合局")
    rng.shuffle(full)
    rng.shuffle(short)
    split = max(4, len(full) // 3)
    live = [read_game(p) for p in full[:split]]
    for g in live:
        g["metadata"].update(winner=None, status="running")
    finished = full[split:] + short[:len(full[split:]) // 4]
    rng.shuffle(finished)
    return live, [read_game(p) for p in finished]


def batches(games, seed, count, replay, inventory=14, *, arrival=59):
    # 各对照共享只读压缩数组，释放片段与回放计数限定在本次对照内。
    def copy_game(game):
        chunks = [dict(c, sampled_sources=np.zeros_like(c["sampled_sources"])) for c in game["chunks"]]
        return dict(game, chunks=chunks, metadata=game["metadata"].copy())

    live, finished = games
    # 人工构造的静态库存比在线池保留更多完整局。对照中不允许字节裁剪改变候选集。
    replay.max_bytes = sum(g["bytes"] for g in live + finished)
    for game in live:
        replay.add(copy_game(game))
    # 初始库存覆盖不同剩余额度，后续按指定更新间隔到达一盘自然终局。
    available = iter(finished)
    prime = np.random.default_rng(seed + 1)
    for j in range(min(inventory, len(finished))):
        current = copy_game(next(available))
        replay.add(current)
        if replay.split_terminals:
            replay.start_single_pass(current)
        meta = current["metadata"]
        limit = replay.terminal_limit(current)
        for _ in range(int(limit * j / inventory)):
            replay._position(current, prime)
            meta["terminal_draws"] = meta.get("terminal_draws", 0) + 1
    rng = np.random.default_rng(seed)
    for step in range(count):
        if step and step % arrival == 0:
            incoming = next(available, None)
            if incoming is None:
                raise ValueError("采集的完整局不足以覆盖本次更新")
            replay.add(copy_game(incoming))
        if not replay.terminals:
            raise ValueError("真值库存已耗尽，请减少批次数")
        yield replay.batch(32, rng, balance=True)


def gradients(engine, batch, *, trace=None, threshold=10.):
    # 同一次前向和 Dropout，分别反传；不调用 step，不写入 .grad。
    loss, terms, _ = engine.batch_losses(batch)
    names, params = zip(*engine.model.named_parameters())

    def vector(value):
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                          for p, g in zip(params, grads, strict=True)]).float()

    policy = terms["policy"] - POLICY_ENTROPY * terms["policy_entropy"]
    future = terms["consistency"] + terms["bootstrap"]
    aux = .2 * terms["auxiliary"] + .1 * terms["units"]
    rest = policy + future + aux
    if not rest.requires_grad:
        raise ValueError("缺少非终局监督")
    total = vector(loss)
    if trace is not None:
        norm = total.norm().item()
        trace["norms"].append(norm)
        if norm < threshold:
            return
        squares = torch.stack([v.square().sum() for v in total.split([p.numel() for p in params])])
        shares = (squares / squares.sum()).tolist()
        top = sorted(zip(names, shares, strict=True), key=lambda x: -x[1])[:5]
    other = vector(rest)
    zero = torch.zeros_like(total)
    terminal, soft, pi, extra = (vector(v) if v.requires_grad else zero
                                 for v in (terms["terminal"], future, policy, aux))
    result = torch.stack((
        total.norm(), other.norm(), terminal.norm(), soft.norm(), pi.norm(), extra.norm(),
        torch.nn.functional.cosine_similarity(terminal, pi, dim=0),
        torch.nn.functional.cosine_similarity(terminal, soft, dim=0),
    )).tolist()
    if trace is not None:
        losses = torch.stack([v.detach() for v in terms.values()]).tolist()
        trace["spikes"].append(dict(
            index=len(trace["norms"]) - 1, loss=dict(zip(terms, losses, strict=True)),
            norms=dict(zip(("joint", "nonterminal", "terminal", "soft", "policy", "auxiliary"), result[:6])),
            terminal_games=[s.terminal_game for s in batch if s.terminal], top_parameters=dict(top),
        ))
    return result


def summarize(samples):
    data = np.asarray(samples)
    norms = data[:, 0]
    scales = np.minimum(1., GRADIENT_LIMIT / (norms + 1.e-6))
    return dict(
        batches=len(data), clip_rate=float(np.mean(norms > GRADIENT_LIMIT)),
        clip_without_terminal=float(np.mean(data[:, 1] > GRADIENT_LIMIT)),
        mean_scale=float(scales.mean()), scale_below_quarter=float(np.mean(scales < .25)),
        mean=dict(zip(("joint", "nonterminal", "terminal", "soft", "policy", "auxiliary",
                       "terminal_policy_cosine", "terminal_soft_cosine"), data.mean(0).tolist())),
        norm_p95=np.percentile(data[:, :6], 95, axis=0).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--batches", type=int, default=256)
    parser.add_argument("--inventory", type=int, default=14, help="初始自然终局库存")
    parser.add_argument("--arrival", type=int, default=59, help="每隔多少次更新到达一盘自然终局")
    parser.add_argument("--trace-above", type=float, help="仅分解达到此范数的批次并报告参数占比")
    parser.add_argument("--first-games", type=int, help="只使用完局日志的前若干盘")
    parser.add_argument("--qkv-limit", type=float, help="覆盖第一层 QKV 范数上限，0 关闭")
    parser.add_argument("--unit-weight", action="store_true", help="自然真值逐行权重为 1，复算 v9.7")
    parser.add_argument("--legacy-rotation", action="store_true", help="按 v9.8 的额度和席位轮转")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if (min(args.batches, args.inventory, args.arrival) < 1
            or args.first_games is not None and args.first_games < 1
            or args.qkv_limit is not None and not 0 <= args.qkv_limit < float("inf")
            or args.trace_above is not None and not 0 < args.trace_above < float("inf")):
        parser.error("批次数、库存、到达间隔和阈值必须为正且有限")
    engine = learner(args.checkpoint, args.device, args.seed)
    if args.unit_weight:
        engine.model.blocks[0].qkv_grad_limit = None
    if args.qkv_limit is not None:
        engine.model.blocks[0].qkv_grad_limit = args.qkv_limit or None
    games = replay_games(args.directory, args.seed, args.first_games)
    rows = Counter()
    samples = []
    trace = None if args.trace_above is None else dict(norms=[], spikes=[])
    replay = Replay()
    replay.split_terminals = not (args.legacy_rotation or args.unit_weight)
    for batch in batches(games, args.seed, args.batches, replay, args.inventory, arrival=args.arrival):
        if args.unit_weight:
            for sample in batch:
                if sample.terminal:
                    sample.value_weight = 1.
        rows[sum(s.terminal for s in batch)] += 1
        samples.append(gradients(engine, batch, trace=trace, threshold=args.trace_above))
    if trace is not None:
        print(json.dumps(dict(terminal_rows=rows, **trace), allow_nan=False))
        return
    print(json.dumps(dict(live=len(games[0]), terminal=len(games[1]), terminal_rows=rows,
                          **summarize(samples)), allow_nan=False))


if __name__ == "__main__":
    main()
