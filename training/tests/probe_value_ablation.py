"""同一批冻结自对弈、主权重和 AdamW 状态下短窗对照。只在内存更新，不接入训练目录。"""

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from training.haojie.model import collate_states
from training.haojie.runtime.compute import GRADIENT_LIMIT
from training.haojie.runtime.config import Config, DEVICES
from training.haojie.runtime.storage import Replay, unpack_state
from training.tests.probe_gradients import batches, learner, load_games, read_game, replay_games


class Trial(Replay):
    split_terminals = False

    def __init__(self, cycle, full, short, divisor, *, spread=0):
        super().__init__()
        self.terminal_cycle = cycle
        self.full, self.short, self.divisor = full, short, divisor
        self.spread = spread

    def terminal_limit(self, game):
        if self.short:
            limit = self.short if game["metadata"]["game"].get("endgame") else self.full
            if self.divisor is None or game["metadata"]["game"].get("endgame"):
                return min(limit, game["metadata"]["samples"])
        return self.full

    def terminal_slots(self, size, population):
        if self.spread:
            return min(size // 4, population, max(2, (population + self.spread - 1) // self.spread))
        if self.divisor is None:
            return min(size // 4, population, 2 * ((population + 7) // 8))
        return min(size // 4, (population + self.divisor - 1) // self.divisor)

    def _position(self, game, rng):
        # 只在候选的完整终局上试验局内分配。基线、在途和分叉沿用正式实现。
        meta = game["metadata"]
        if self.terminal_cycle == "GCLG" or meta["winner"] is None or meta["game"].get("endgame"):
            return super()._position(game, rng)
        chunks = game["chunks"]
        rows, _ = self.offsets[id(game)]
        if id(game) not in self.terminal_masks:
            self.terminal_masks[id(game)] = (
                np.ones(rows[-1] - rows[0], dtype=bool),
                np.concatenate([c["choices"] for c in chunks]),
                np.concatenate([c["plies"] for c in chunks]),
            )
        unseen, choices, plies = self.terminal_masks[id(game)]
        if not unseen.any():
            unseen.fill(True)
        turn = self.terminal_cycle[meta.get("terminal_draws", 0) % len(self.terminal_cycle)]
        eligible = unseen
        if turn == "C":
            eligible = unseen & choices
        elif turn == "L":
            eligible = unseen & (plies >= meta["timeline"][-1][0] - 3)
        elif turn == "E":
            eligible = unseen & (plies <= 20)
        options = np.flatnonzero(eligible)
        if turn == "P":
            turns = plies[options]
            cuts = np.flatnonzero(turns[1:] != turns[:-1]) + 1
            group = int(rng.integers(len(cuts) + 1))
            options = options[cuts[group - 1] if group else 0 : cuts[group] if group < len(cuts) else None]
        index = int(rng.choice(options if len(options) else np.flatnonzero(unseen)))
        unseen[index] = False
        index += rows[0]
        j = bisect_right(rows, index) - 1
        return chunks[j], index - rows[j]


# 顺序为局内轮换、完整局上限、残局上限（0 表示沿用完整局）、每席局数（None 表示每八局两席）、
# 真值分母下限和初始库存。这里固定批量 32，保留旧方案以便跨版本对照。
TRIALS = {
    "base": ("GCLG", 128, 0, 8, 1, 14),
    "ply": ("GCLPGCPP", 128, 0, 8, 1, 14),
    "quota": ("GCLG", 192, 64, 8, 1, 19),
    "quota4": ("GCLG", 192, 64, 8, 4, 19),
    "quota6": ("GCLG", 192, 64, 8, 6, 19),
    "mixed": ("GCLPGCPP", 192, 64, 8, 1, 19),
    "wide": ("GCLPGCPP", 256, 64, 6, 1, 20),
    "early": ("GCLGGCEG", 192, 64, 8, 1, 19),
    "floor": ("GCLG", 128, 0, 8, 4, 14),
    "floor8": ("GCLG", 128, 0, 8, 8, 14),
    "split": ("GCLG", 256, 256, None, 8, 14),
    "split16": ("GCLG", 256, 256, None, 16, 14),
    "split_budget": ("GCLG", 288, 128, None, 8, 14),
    "split_light": ("GCLG", 288, 128, None, 16, 14),
    "budget4": ("GCLG", 144, 64, 8, 4, 14),
    "budget_ply4": ("GCLPGCPP", 144, 64, 8, 4, 14),
    "mixed4": ("GCLPGCPP", 192, 64, 8, 4, 19),
    "wide4": ("GCLPGCPP", 256, 64, 6, 4, 20),
    "mixed6": ("GCLPGCPP", 192, 64, 8, 6, 19),
    "wide6": ("GCLPGCPP", 256, 64, 6, 6, 20),
    "early4": ("GCLGGCEG", 192, 64, 8, 4, 19),
}


def validation(directory, split):
    # 每局每个 ply 取一条居中的命令，评估时先局内再逐局等权，所有方案使用完全相同的位置。
    states, labels = [], []
    for group, path in load_games(directory):
        if group != split and not (split == "held" and group in ("dev", "test")):
            continue
        data = read_game(path)
        meta = data["metadata"]
        chunks = data["chunks"]
        plies = np.concatenate([c["plies"] for c in chunks])
        limits = np.cumsum([len(c["plies"]) for c in chunks])
        starts = np.r_[0, np.flatnonzero(plies[1:] != plies[:-1]) + 1, len(plies)]
        for j in (starts[1:] + starts[:-1]) // 2:
            k = np.searchsorted(limits, j, side="right")
            i = j - (limits[k - 1] if k else 0)
            states.append(unpack_state(chunks[k], i))
            target = .5 if meta["winner"] == "draw" else float(chunks[k]["actors"][i] == meta["winner"])
            labels.append((meta["game"]["id"], plies[j], target))
    if not labels:
        raise ValueError("没有留出局面")
    return states, np.asarray(labels).T


@torch.no_grad()
def evaluate(engine, held):
    states, (games, plies, y) = held
    engine.model.eval()
    preds = []
    for i in range(0, len(states), 32):
        _, logits, _ = engine.model.encode(*collate_states(states[i:i+32], engine.device), auxiliary=False)
        p = logits.float().softmax(-1)
        preds.append(p[:, 0] + .5 * p[:, 1])
    score = torch.cat(preds).cpu().numpy().astype(float)
    p = np.clip(score, 1e-8, 1-1e-8)
    accuracy = np.where(y == .5, .5, (p > .5) == y)
    errors = np.stack(((p - y)**2, -y * np.log(p) - (1 - y) * np.log1p(-p),
                       accuracy, np.abs(p - .5) >= .49, np.abs(p - y) >= .99), axis=1)
    result = {}
    for name, keep in (("all", plies>0), ("opening", plies<=20), ("middle", (plies>20)&(plies<=60)),
                       ("late", plies>60)):
        means = [errors[keep & (games == g)].mean(0) for g in np.unique(games[keep])]
        if means:
            result[name] = np.array(means)
    return result


def report(metrics, ref):
    summary = {}
    for key, values in metrics.items():
        delta = values[:, 0] - ref[key][:, 0]
        se = delta.std(ddof=1) / len(delta)**.5 if len(delta)>1 else None
        summary[key] = dict(games=len(delta), brier_delta_se=se,
                            **dict(zip(("brier", "nll", "accuracy", "saturated", "wrong99"),
                                       values.mean(0).tolist(), strict=True)))
    return summary


def run(args):
    held = validation(args.directory, args.split)
    games = replay_games(args.directory, args.seed)
    print(json.dumps(dict(live=len(games[0]), terminal=len(games[1]), validation=len(held[0]),
                          split=args.split, seed=args.seed, batches=args.batches)), flush=True)
    ref = None
    for name in args.trials:
        engine = learner(args.checkpoint, args.device, args.seed)
        engine.config.learning_rate *= args.lr_factor
        engine.model.blocks[0].qkv_grad_limit = args.qkv_limit
        if ref is None:
            original = evaluate(engine, held)
            print(json.dumps(dict(trial="start", **report(original, original))), flush=True)
        *settings, floor, inventory = TRIALS[name]
        replay = Trial(*settings)
        hist = Counter()
        norms, ce, strengths = [], [], []
        for batch in batches(games, args.seed, args.batches, replay, args.inventory or inventory,
                             arrival=args.arrival):
            n = sum(s.terminal for s in batch)
            hist[n] += 1
            scale = n / max(n, floor)
            for s in batch:
                if s.terminal:
                    s.value_weight = scale
            engine.update(batch)
            norms.append(engine.stats["loss"]["gradient_norm"])
            strengths.append(scale)
            if n:
                ce.append(engine.stats["loss"]["terminal"] / scale)
        metrics = evaluate(engine, held)
        if ref is None:
            ref = metrics
        norms = np.asarray(norms)
        print(json.dumps(dict(trial=name, rows=hist, lr=engine.stats["effective_lr"], qkv_limit=args.qkv_limit,
                              clip=float((norms > GRADIENT_LIMIT).mean()),
                              mean_scale=float(np.minimum(1., GRADIENT_LIMIT / (norms + 1.e-6)).mean()),
                              terminal_mass=float(np.mean(strengths)),
                              norm95=float(np.percentile(norms, 95)), norm99=float(np.percentile(norms, 99)),
                              ce=float(np.mean(ce)), **report(metrics, ref)), allow_nan=False), flush=True)
        del engine, replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batches", type=int, default=480)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--inventory", type=int)
    parser.add_argument("--arrival", type=int, default=59)
    parser.add_argument("--lr-factor", type=float, default=1.)
    parser.add_argument("--qkv-limit", type=float, help="第一层 QKV 每个样本的反向范数上限，省略时关闭")
    parser.add_argument("--device", choices=DEVICES, default=Config.device)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--trials", nargs="+", choices=TRIALS,
                        default=["base", "floor", "budget4", "budget_ply4"])
    args = parser.parse_args()
    if (args.batches < 1 or args.arrival < 1 or not 0 < args.lr_factor < float("inf")
            or args.qkv_limit is not None and not 0 < args.qkv_limit < float("inf")
            or args.inventory is not None and args.inventory < 1):
        parser.error("批次数、到达间隔、库存和学习率倍率须为正且有限")
    run(args)
