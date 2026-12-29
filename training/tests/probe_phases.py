"""分开统计生成位置、普通策略前缀和已知结局的深搜根。只读取价值日志。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from training.haojie.runtime.config import TRAINING_VERSION
from training.haojie.runtime.value_monitor import phase
from training.tests.probe_calibration import branch, outcome


def calibration(roots, winner, counts, bins):
    # 每个阶段内先给一局总权重 1，再汇总到各个置信区间，避免长局主宰校准曲线。
    weight = 1 / len(roots)
    counts["games"] += 1
    counts["roots"] += len(roots)
    counts["observed_p1"] += .5 if winner == "draw" else float(winner == 1)
    for root in roots:
        y = outcome(root, winner)
        for key in ("v", "q"):
            p = (1 + root[key]) * .5
            counts[key + "_p1"] += weight * (p if root["actor"] == 1 else 1 - p)
            counts[key] += weight * (p - y) ** 2
            bucket = bins[key][min(9, int(p * 10))]
            bucket["mass"] += weight
            bucket["prediction"] += weight * p
            bucket["observed"] += weight * y


def summarize(counts, bins):
    report = {}
    for k, c in counts.items():
        row = report[k] = {key: c[key] for key in ("positions", "truncated_positions", "deep")}
        if n := c["labels"]:
            # 同一位置的条件前缀已按搜索权重归一。KL 只比较该根绑定的冻结策略。
            h = c["target_entropy_sum"] / n
            kl = c["kl_sum"] / n
            row["policy"] = dict(positions=n, target_entropy=h, kl=kl, cross_entropy=h + kl)
        if n := c["games"]:
            row["games"] = n
            row["roots"] = c["roots"]
            row["observed_p1"] = c["observed_p1"] / n
            for key in ("v", "q"):
                buckets = bins[k][key]
                row[key] = dict(
                    mean_p1=c[key + "_p1"] / n,
                    brier=c[key] / n,
                    ece=sum(abs(b["observed"] - b["prediction"]) for b in buckets.values()) / n,
                    bins={
                        i: dict(mass=b["mass"], predicted=b["prediction"] / b["mass"],
                                actual=b["observed"] / b["mass"])
                        for i, b in sorted(buckets.items())
                    },
                )
    return report


def analyze(rows, *, from_game=0):
    counts = defaultdict(lambda: defaultdict(Counter))
    def empty_bins():
        return {key: defaultdict(Counter) for key in ("v", "q")}

    bins = defaultdict(lambda: defaultdict(empty_bins))
    excluded, opponents = Counter(), defaultdict(Counter)
    for row in rows:
        if from_game and row["game"] < from_game:
            excluded["before_game"] += 1
            continue
        if row["partial"] or row["start_step"] != 1:
            excluded["partial"] += 1
            continue
        kind, winner = row["kind"], row["winner"]
        known = winner in (1, 2, "draw") and not row.get("truncation")
        group = counts[kind]
        for ply, count, _ in row["plies"]:
            c = group[phase(ply)]
            c["positions"] += count
            if not known:
                c["truncated_positions"] += count
        for k, p in row.get("policy_by_phase", {}).items():
            group[k].update(labels=p["positions"], target_entropy_sum=p["target_entropy_sum"],
                            kl_sum=p["kl_sum"])
        roots = defaultdict(list)
        for root in row["returns"]:
            k = phase(root["ply"])
            group[k]["deep"] += 1
            if known:
                roots[k].append(root)
        for k, values in roots.items():
            calibration(values, winner, group[k], bins[kind][k])
        if kind == "history" and row.get("opponent_version") is not None and row.get("learner") in (1, 2):
            c = opponents[row["opponent_version"]]
            if known:
                c["games"] += 1
                c["wins"] += winner == row["learner"]
                c["draws"] += winner == "draw"
            else:
                c["unknown"] += 1
    # 训练内历史席随时间换版，和固定两份权重的镜像对评测分开。
    for c in opponents.values():
        if c["games"]:
            c["score"] = (c["wins"] + c["draws"] * .5) / c["games"]
    return dict(sources={k: summarize(v, bins[k]) for k, v in counts.items()},
                history_opponents=dict(opponents), excluded=excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--from-update", type=int, default=0)
    parser.add_argument("--from-game", type=int, default=0, help="只统计指定局号及以后的新局，可用 status.json 的 run_first_game")
    parser.add_argument("--version", default=TRAINING_VERSION)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as f:
        rows = (r for r in map(json.loads, f) if r["updates"] >= args.from_update)
        report = analyze(branch(rows, args.version), from_game=args.from_game)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
