"""在固定换边棋谱上比较权重平均或分阶段的价值漂移。只在 CPU 上复盘和推理。"""

import argparse
from itertools import batched
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from training.haojie.evaluation import checkpoint_weights, read_weights
from training.haojie.model import Network, collate_states
from training.tests.probe_value_head import PER_SIDE, paired_splits, replay, score_logits


def windows(saved, count, ends=None):
    # 不从磁盘扫描，排除上次回退后遗留的归档。
    current = saved["stats"]["updates"]
    earlier = {entry["version"] for entry in saved["pool"] if entry["version"] < current}
    versions = [*sorted(earlier), current]
    if ends is not None:
        # 以实际归档步数为窗口末尾，每次向前取齐四份，禁止重复计入同一权重。
        indices = {v: i for i, v in enumerate(versions, 1)}
        groups = []
        previous = 0
        for end in ends:
            stop = indices.get(end, 0)
            if stop - previous < 4:
                raise ValueError(f"窗口截止步数 {end} 不在当前分支或缺少四份不重叠的连续权重")
            groups.append(tuple(versions[stop - 4:stop]))
            previous = stop
        if not groups:
            raise ValueError("至少需要一个归档窗口")
        return groups
    if count < 1 or len(versions) < 4 * count:
        raise ValueError("每个窗口需四份不同步数的权重")
    return list(batched(versions[-4 * count:], 4))


def candidates(snapshots):
    # 指数平均从各窗口第一份重新开始。所有方案在发布前仅做一次 BF16 舍入。
    if len(snapshots) != 4 or any(s.keys() != snapshots[-1].keys() for s in snapshots):
        raise ValueError("需要四份同构权重")
    current = snapshots[-1]
    average, ema = current.copy(), current.copy()
    for name, target in current.items():
        tensors = [s[name] for s in snapshots]
        if any(t.shape != target.shape or t.dtype != target.dtype for t in tensors):
            raise ValueError(f"历史权重形状或精度不同 {name}")
        if not target.is_floating_point():
            if any(not torch.equal(t, target) for t in tensors):
                raise ValueError("模型标记不同")
            continue
        total = tensors[0].to(dtype=torch.float32, copy=True)
        smooth = total.clone()
        for t in tensors[1:]:
            total.add_(t)
            smooth.add_(t).mul_(.5)
        average[name] = total.div_(4).bfloat16()
        ema[name] = smooth.bfloat16()
    return current, average, ema


def metrics(scores, labels, *, drift=False):
    # 输入为胜分的对数赔率。标签按决策者视角取胜 0、负 2，镜像局在同一行。
    p = scores.sigmoid()
    error = (p - (labels == 0).double()).abs()
    columns = [error.square(), F.softplus((labels - 1) * scores),
               ((scores > 0) == (labels == 0)).double(), (error >= .99).double()]
    if drift:
        columns.append(((p <= .01) | (p >= .99)).double())
    return torch.stack(columns, -1)


def paired_stats(scores, reference):
    delta = scores[:, 0] - reference[:, 0]
    names = ("brier", "nll", "accuracy", "wrong99", "saturated")
    return dict(zip(names[:scores.shape[1]], scores.mean(0).tolist(), strict=True),
                delta_brier=delta.mean().item(),
                paired_se=(delta.std().item() / len(delta)**.5 if len(delta) > 1 else None))


def summarize(values):
    # 先对同一个种子跨权重窗口平均，再以种子为单位对比。每个种子只贡献一次。
    return {name: paired_stats(scores, values[0])
            for name, scores in zip(("raw", "mean4", "ema"), values, strict=True)}


def drift_report(groups, values, plies):
    # 每份网络分别计分。先在同一镜像对的有效位置内求均值，再跨四份权重平均。
    # 某阶段两局都没有采样的种子不进入该阶段的分母，配对差值始终相对首窗。
    report = [dict(versions=versions) for versions in groups]
    for stage, keep in (("all", plies > 0), ("ply1_20", plies <= 20),
                        ("ply21_60", (plies > 20) & (plies <= 60)), ("ply61_plus", plies > 60)):
        counts = keep.sum(1)
        present = counts > 0
        if not present.any():
            continue
        totals = (values * keep[..., None]).sum(3)
        by_seed = totals[:, :, present] / counts[present, None]
        means = by_seed.mean(1)
        for i, row in enumerate(report):
            row[stage] = dict(pairs=int(present.sum()), positions=int(counts.sum()),
                              brier_by_version=by_seed[i, :, :, 0].mean(1).tolist(),
                              wrong99_counts=totals[i, :, :, 3].sum(1).long().tolist(),
                              **paired_stats(means[i], means[0]))
    return report


@torch.inference_mode()
def compare(directory, count, last_round, *, first_round=1, drift=False, ends=None):
    if not 1 <= first_round <= last_round:
        raise ValueError("评测轮次范围无效")
    saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    groups = windows(saved, count, ends)
    latest = saved["stats"]["updates"]
    current = checkpoint_weights(saved, frozen=True)
    del saved
    pairs = paired_splits(directory / "evaluations", first_round - 1, first_round - 1, last_round)[2]
    if not pairs:
        raise ValueError("没有完整且自然结束的镜像对")
    models = []
    for versions in groups:
        weights = [current if v == latest else read_weights(
            directory / "models" / f"model-{v:08d}.pt", frozen=True
        ) for v in versions]
        snapshots = weights if drift else candidates(weights)
        models.extend(Network.from_weights(s, "cpu", frozen=True).float() for s in snapshots)

    # 每盘只复盘一次，共用公开编码。原始棋谱和全部推理输入都不写盘。
    positions = (s for folder, pair in pairs for game in pair for s in replay(folder, game, with_ply=True))
    results, plies = [], []
    for batch in batched(positions, 32):
        states, labels, turns = zip(*batch)
        plies.extend(turns)
        inputs = tuple(t.float() if t.dtype == torch.bfloat16 else t for t in collate_states(states, "cpu"))
        scores = torch.stack([score_logits(model.encode(*inputs, auxiliary=False)[1]) for model in models])
        results.append(metrics(scores, torch.tensor(labels), drift=drift))
    result = dict(pairs=len(pairs), positions=len(plies), last_round=last_round)
    if first_round != 1 or drift:
        result["first_round"] = first_round
    values = torch.cat(results, dim=1).reshape(len(groups), -1, len(pairs), 4 * PER_SIDE, results[0].shape[-1])
    if drift:
        result["drift"] = drift_report(groups, values, torch.tensor(plies).reshape(len(pairs), -1))
    else:
        by_pair = values.mean(3)
        result["windows"] = [dict(versions=versions, **summarize(scores))
                             for versions, scores in zip(groups, by_pair, strict=True)]
        result["overall"] = summarize(by_pair.mean(0))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--windows", type=int, default=4, help="最近若干不重叠的四份权重窗口")
    source.add_argument("--window-ends", type=int, nargs="+", help="各窗口截止步数，按当前分支从早到晚排列")
    parser.add_argument("--drift", action="store_true", help="各权重单独计分，报告各阶段相对首窗的变化")
    parser.add_argument("--first-round", type=int, default=1)
    parser.add_argument("--last-round", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(args.directory, args.windows, args.last_round, first_round=args.first_round,
                             ends=args.window_ends, drift=args.drift), allow_nan=False))
