"""分局留出，自对弈与完整换边评测各自比较冻结主干的价值读出。只输出统计。"""

import argparse
from collections import defaultdict
import gzip
from itertools import batched
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from training.haojie.evaluation import load, paired_summary
from training.haojie.model import collate_states, masked_mean
from training.haojie.native import Environment
from training.haojie.runtime.evaluation import round_results


PER_SIDE = 12


def paired_splits(directory, train_end, calibration_end, test_end):
    groups = [[], [], []]
    seen = set()
    for manifest in sorted(directory.glob("round-*/round.json")):
        info = json.loads(manifest.read_bytes())
        index = info["round_index"]
        if index > test_end:
            continue
        pairs = defaultdict(list)
        for row in round_results(manifest.parent):
            pairs[row["difficulty"], row["pair"]].append(row)
        for (difficulty, _), pair in sorted(pairs.items()):
            if not paired_summary(pair, [difficulty])[difficulty]["pairs"]:
                continue
            if any(r.get("truncation") or r["winner"] not in (1, 2) for r in pair):
                continue
            seed = pair[0]["seed"]
            if seed in seen or any(r["version"] != info["version"] for r in pair):
                raise ValueError("评测种子重复或镜像权重不匹配")
            seen.add(seed)
            groups[int(index > train_end) + int(index > calibration_end)].append((manifest.parent, pair))
    return groups


def select(actors):
    # 按真实决策者在各自的命令序列上等距取点，两席、每局等权。
    selected = set()
    for side in (1, 2):
        indices = [i for i, actor in enumerate(actors) if actor == side]
        if len(indices) < PER_SIDE:
            raise ValueError("单方命令数不足以无放回取样")
        selected.update(indices[(2 * j + 1) * len(indices) // (2 * PER_SIDE)] for j in range(PER_SIDE))
    return selected


def replay(folder, game, *, with_ply=False):
    # 裁判独占原局种子。网络只看到经过正式公开编码的局面。
    with gzip.open(folder / game["replay"], "rb") as stream:
        moves = [json.loads(line) for line in stream]
    selected = select([m["actor"] for m in moves])
    with Environment(game["seed"]) as env:
        info = env.call("info")
        for i, move in enumerate(moves):
            if move["step"] != i + 1 or move["actor"] != info["actor"]:
                raise ValueError(f"复盘顺序或决策方分叉：{game['replay']} 第 {i + 1} 步")
            if i in selected:
                # 按命令执行前的回合分段，结束回合的命令仍属于当前 ply。
                sample = env.encode()[1], int(info["actor"] != game["winner"]) * 2
                yield (*sample, info["ply"]) if with_ply else sample
            info = env.call("apply", command=move["command"])
            if info.get("rejected") or any(info[k] != move["after"][k] for k in ("actor", "ply", "winner")):
                raise ValueError(f"复盘结果分叉：{game['replay']} 第 {i + 1} 步")
        if len(moves) != game["steps"] or info["winner"] != game["winner"]:
            raise ValueError("评测记录与自然结果不一致")


def selfplay(paths):
    from training.haojie.runtime.storage import unpack_state

    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=False)
        meta = data["metadata"]
        game, winner = meta["game"], meta["winner"]
        if (game["opponent"] != "self" or game.get("endgame") or game.get("course")
                or meta["status"] != "terminal" or meta.get("truncation") or winner not in (1, 2)):
            continue
        if path.name != f"game-{game['id']:06d}.pt":
            raise ValueError("自对弈局号与文件名不符")
        positions = [(chunk, i) for chunk in data["chunks"] for i in range(len(chunk["actors"]))]
        if len(positions) != meta["steps"] or any(c["steps"][i] != j for j, (c, i) in enumerate(positions)):
            raise ValueError("非完整自对弈轨迹")
        for j in sorted(select([c["actors"][i] for c, i in positions])):
            c, i = positions[j]
            yield unpack_state(c, i), 2 * int(c["actors"][i] != winner)


def side_features(x, states, valid, ids):
    live = (ids[..., 0] == 2) & (states[..., 4] == 0) & (states[..., 14] > 0)
    parts = []
    for side in (1, -1):
        ally = valid & (states[..., 2] == side)
        for mask in (ally & live, ally & (ids[..., 0] == 3)):
            parts.extend((masked_mean(x, mask), (x * mask[..., None]).sum(1)))
    return torch.cat(parts, dim=1)


@torch.no_grad()
def features(net, samples):
    batches = []
    for batch in batched(samples, 32):
        bundles, labels = zip(*batch)
        inputs = tuple(t.float() if t.dtype == torch.bfloat16 else t
                       for t in collate_states(bundles, "cpu"))
        (x, _), logits, _ = net.encode(*inputs, auxiliary=False)
        states, valid, ids = inputs[0], inputs[1], inputs[5]
        current = net.value_features(x, states, valid, ids)
        bases = x[:, 1:3].flatten(1)
        sides = side_features(x, states, valid, ids)
        batches.append((logits, current, bases, sides, torch.tensor(labels)))
    if not batches:
        raise ValueError("拟合、校准、检验三段都需要有效样本")
    return [torch.cat(rows) for rows in zip(*batches)]


def fit(x, y, seed):
    # 各模型用相同的批次顺序和更新次数。标准化只读拟合段，消除计数尺度的影响。
    std, mean = torch.std_mean(x[0], dim=0)
    train, calibration, test = [(v - mean) / std.clamp_min(1e-4) for v in x]
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(train.shape[1], 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 3))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(20):
        for batch in torch.randperm(len(train), generator=rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(head(train[batch]), y[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        head.eval()
        return head(calibration), head(test)


def score_logits(logits):
    # 胜分取 W + D/2。直接算胜分的对数赔率，避免极端置信时概率先舍入到 1。
    win, draw, loss = logits.double().unbind(1)
    half = draw - math.log(2)
    return torch.logaddexp(win, half) - torch.logaddexp(loss, half)


def measure(calibration, test, y_calibration, y_test):
    z = score_logits(calibration)
    grid = torch.logspace(-1, 1, 101, dtype=z.dtype)
    sign = y_calibration.double() - 1
    temperature = grid[F.softplus(sign * z / grid[:, None]).mean(1).argmin()]
    raw = score_logits(test)
    scaled = raw / temperature
    target = (y_test == 0).double()
    return dict(temperature=float(temperature),
                accuracy=float(((raw > 0) == target).double().mean()),
                raw_nll=float(F.softplus((y_test - 1) * raw).mean()),
                raw_brier=float((raw.sigmoid() - target).square().mean()),
                nll=float(F.softplus((y_test - 1) * scaled).mean())), (scaled.sigmoid() - target).square()


def compare(data, games_per_group):
    logits, current, bases, sides, labels = zip(*data)
    report = {}
    errors = {}
    for name, extra in (("checkpoint", ()), ("original", ()), ("bases", (bases,)),
                        ("sides", (sides,)), ("combined", (bases, sides))):
        x = [torch.cat(group, dim=1) for group in zip(current, *extra)] if extra else current
        results = []
        for seed in ([0] if name == "checkpoint" else [71, 72, 73]):
            output = logits[1:] if name == "checkpoint" else fit(x, labels[0], seed)
            results.append(measure(*output, *labels[1:]))
        rows, squared = zip(*results)
        errors[name] = torch.stack(squared).mean(0).view(-1, games_per_group * 2 * PER_SIDE).mean(1)
        report[name] = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
        report[name]["brier"] = float(errors[name].mean())
    for name, scores in errors.items():
        delta = scores - errors["original"]
        report[name]["delta_brier"] = float(delta.mean())
        report[name]["paired_se"] = float(delta.std() / math.sqrt(len(delta))) if len(delta) > 1 else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluations", type=Path)
    source.add_argument("--selfplay", type=Path)
    parser.add_argument("--train-end", type=int)
    parser.add_argument("--calibration-end", type=int)
    parser.add_argument("--test-end", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    limits = (args.train_end, args.calibration_end, args.test_end)
    if args.evaluations:
        if None in limits or not 0 < limits[0] < limits[1] < limits[2]:
            parser.error("评测需要指定递增的拟合、校准、检验轮次上限")
        groups = paired_splits(args.evaluations, *limits)
        group_size = 2
    else:
        if any(n is not None for n in limits):
            parser.error("自对弈按局号分组，不使用评测轮次上限")
        # 局号模 5 的余数 0–2、3、4 分配给拟合、校准、最终检验。分完再逐局解包。
        groups = [[], [], []]
        for path in sorted(args.selfplay.glob("game-*.pt")):
            groups[(0, 0, 0, 1, 2)[int(path.stem[5:]) % 5]].append(path)
        group_size = 1
    net = load(args.checkpoint, "cpu").float().requires_grad_(False)
    data = []
    for group in groups:
        if args.evaluations:
            rows = (r for folder, pair in group for game in pair for r in replay(folder, game))
        else:
            rows = selfplay(group)
        data.append(features(net, rows))
    counts = [len(block[-1]) // (2 * PER_SIDE * group_size) for block in data]
    print(json.dumps(dict(groups=counts, games_per_group=group_size,
                          positions_per_side=PER_SIDE, scores=compare(data, group_size)), allow_nan=False))


if __name__ == "__main__":
    main()
