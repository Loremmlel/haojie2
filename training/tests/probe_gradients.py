"""从冻结自对弈的压缩轨迹复算混合批，分离裁剪前各任务对同一网络的梯度。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from training.haojie.runtime.compute import Compute, GRADIENT_LIMIT, POLICY_ENTROPY
from training.haojie.runtime.config import Config
from training.haojie.runtime.storage import Replay


def learner(checkpoint, device, seed):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    engine = Compute()
    engine.config = Config.from_checkpoint(saved)
    engine.stats = Counter(updates=saved["stats"]["updates"])
    engine.initialize_network(device, saved["model"])
    engine.restore_optimizer(saved["optimizer"])
    torch.manual_seed(seed)
    return engine


def load_games(directory):
    # 完整局按局号留出两个独立组。首波以后衍生的残局可能来自留出局，全部排除。
    with (directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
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


def replay_games(directory, seed):
    # 屏蔽一部分整局的终局标签，模拟在途席。保留全部已采集的未来回传。
    groups = {"fit": [], "endgame": []}
    for key, path in load_games(directory):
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


def batches(games, seed, count, replay, inventory=14):
    # 各对照共享只读压缩数组，释放片段与回放计数限定在本次对照内。
    def copy_game(game):
        chunks = [dict(c, sampled_sources=np.zeros_like(c["sampled_sources"])) for c in game["chunks"]]
        return dict(game, chunks=chunks, metadata=game["metadata"].copy())

    live, finished = games
    # 人工构造的静态库存比在线池保留更多完整局。对照中不允许字节裁剪改变候选集。
    replay.max_bytes = sum(g["bytes"] for g in live + finished)
    for game in live:
        replay.add(copy_game(game))
    # 按实录每约 59 步一盘，初始库存覆盖不同剩余额度；不把所有完局在同一步倒进回放。
    available = iter(finished)
    prime = np.random.default_rng(seed + 1)
    for j in range(min(inventory, len(finished))):
        current = copy_game(next(available))
        replay.add(current)
        meta = current["metadata"]
        limit = replay.terminal_limit(current)
        for _ in range(int(limit * j / inventory)):
            replay._position(current, prime)
            meta["terminal_draws"] = meta.get("terminal_draws", 0) + 1
    rng = np.random.default_rng(seed)
    for step in range(count):
        if step and step % 59 == 0:
            incoming = next(available, None)
            if incoming is None:
                raise ValueError("采集的完整局不足以覆盖本次更新")
            replay.add(copy_game(incoming))
        if not replay.terminals:
            raise ValueError("真值库存已耗尽，请减少批次数")
        yield replay.batch(32, rng, balance=True)


def gradients(engine, batch):
    # 同一次前向和 Dropout，分别反传；不调用 step，不写入 .grad。
    loss, terms, _ = engine.batch_losses(batch)
    params = tuple(engine.model.parameters())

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
    total, other = vector(loss), vector(rest)
    zero = torch.zeros_like(total)
    terminal, soft, pi, extra = (vector(v) if v.requires_grad else zero
                                 for v in (terms["terminal"], future, policy, aux))
    return torch.stack((
        total.norm(), other.norm(), terminal.norm(), soft.norm(), pi.norm(), extra.norm(),
        torch.nn.functional.cosine_similarity(terminal, pi, dim=0),
        torch.nn.functional.cosine_similarity(terminal, soft, dim=0),
    )).tolist()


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
    parser.add_argument("--unit-weight", action="store_true", help="自然真值逐行权重为 1，复算 v9.7")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if min(args.batches, args.inventory) < 1:
        parser.error("批次数和库存必须为正")
    engine = learner(args.checkpoint, args.device, args.seed)
    games = replay_games(args.directory, args.seed)
    rows = Counter()
    samples = []
    for batch in batches(games, args.seed, args.batches, Replay(), args.inventory):
        if args.unit_weight:
            for sample in batch:
                if sample.terminal:
                    sample.value_weight = 1.
        rows[sum(s.terminal for s in batch)] += 1
        samples.append(gradients(engine, batch))
    print(json.dumps(dict(live=len(games[0]), terminal=len(games[1]), terminal_rows=rows,
                          **summarize(samples)), allow_nan=False))


if __name__ == "__main__":
    main()
