"""在同一批完整换边棋谱上，比较不重叠的四份权重窗口。只在 CPU 上复盘和推理。"""

import argparse
from itertools import batched
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from training.haojie.evaluation import checkpoint_weights, read_weights
from training.haojie.model import Network, collate_states
from training.tests.probe_value_head import PER_SIDE, paired_splits, replay, score_logits


def windows(saved, count):
    # 不从磁盘扫描，排除上次回退后遗留的归档。
    current = saved["stats"]["updates"]
    earlier = {entry["version"] for entry in saved["pool"] if entry["version"] < current}
    versions = [*sorted(earlier), current]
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


def metrics(scores, labels):
    # 输入为胜分的对数赔率。标签按决策者视角取胜 0、负 2，镜像局在同一行。
    p = scores.sigmoid()
    error = (p - (labels == 0).double()).abs()
    return torch.stack((error.square(), F.softplus((labels - 1) * scores),
                        ((scores > 0) == (labels == 0)).double(), (error >= .99).double()), -1)


def summarize(values):
    # 先对同一个种子跨权重窗口平均，再以种子为单位对比。每个种子只贡献一次。
    result = {}
    for name, scores in zip(("raw", "mean4", "ema"), values, strict=True):
        delta = scores[:, 0] - values[0, :, 0]
        result[name] = dict(zip(("brier", "nll", "accuracy", "wrong99"), scores.mean(0).tolist()),
                            delta_brier=delta.mean().item(),
                            paired_se=(delta.std().item() / len(delta)**.5 if len(delta) > 1 else None))
    return result


@torch.inference_mode()
def compare(directory, count, last_round):
    saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    groups = windows(saved, count)
    current = checkpoint_weights(saved, frozen=True)
    del saved
    pairs = paired_splits(directory / "evaluations", 0, 0, last_round)[2]
    if not pairs:
        raise ValueError("没有完整且自然结束的镜像对")
    models = []
    for versions in groups:
        weights = [current if v == groups[-1][-1] else read_weights(
            directory / "models" / f"model-{v:08d}.pt", frozen=True
        ) for v in versions]
        models.extend(Network.from_weights(s, "cpu", frozen=True).float() for s in candidates(weights))

    # 每盘只复盘一次，共用公开编码。原始棋谱和全部推理输入都不写盘。
    positions = (sample for folder, pair in pairs for game in pair for sample in replay(folder, game))
    results = []
    for batch in batched(positions, 32):
        states, labels = zip(*batch)
        inputs = tuple(t.float() if t.dtype == torch.bfloat16 else t for t in collate_states(states, "cpu"))
        scores = torch.stack([score_logits(model.encode(*inputs, auxiliary=False)[1]) for model in models])
        results.append(metrics(scores, torch.tensor(labels)))
    by_pair = torch.cat(results, dim=1).reshape(count, 3, len(pairs), 4 * PER_SIDE, 4).mean(3)
    return dict(pairs=len(pairs), positions=len(pairs) * 4 * PER_SIDE, last_round=last_round,
                windows=[dict(versions=versions, **summarize(values))
                         for versions, values in zip(groups, by_pair, strict=True)],
                overall=summarize(by_pair.mean(0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--last-round", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(args.directory, args.windows, args.last_round), allow_nan=False))
