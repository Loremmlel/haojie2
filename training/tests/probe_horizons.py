"""用 value-monitor.jsonl 比较完整自对弈的跨回合目标。仅读日志，结果写标准输出。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean


# 列对应 t+1…t+6。邻域平滑将 t+2 和 t+4 各自的四分之一分给左右邻居。
# 前三种的平均跨度同为 3.4 ply，第三种也保留三个非零点。均匀组为 3.5 ply。
WEIGHTS = {
    "current": (0, .5, 0, .3, 0, .2),
    "adjacent": (.125, .25, .2, .15, .075, .2),
    "three": (0, .5, .2, 0, 0, .3),
    "uniform": (1 / 6,) * 6,
}
PAIR_KEYS = ("teacher", "multistep", "shadow", "shadow_even", "calibration")


def series(row, mix):
    """日志已将 ply 内的 V 换到一号方，Q 仍是实际决策者视角，反应不能按奇偶翻转。"""
    means, ends = [], [0]
    for ply, count, score in row["plies"]:
        if ply != len(means) + 1 or count <= 0 or not 0 <= score <= 1:
            raise ValueError("回合不连续或胜分无效")
        means.append(score)
        ends.append(ends[-1] + count)
    if ends[-1] != row["positions"] or len(row["returns"]) != row["deep"]["roots"]:
        raise ValueError("局面或深搜记录数量不符")
    deep = defaultdict(list)
    previous = 0
    for root in row["returns"]:
        ply, actor, step, q = (root[k] for k in ("ply", "actor", "step", "q"))
        if (not 1 <= ply <= len(means) or not ends[ply - 1] < step <= ends[ply]
                or step <= previous or actor not in (1, 2) or not -1 <= q <= 1
                or root["simulations"] <= 0):
            raise ValueError("深搜位置或回传无效")
        previous = step
        deep[ply - 1].append((1 + (q if actor == 1 else -q)) / 2)
    mixed = means.copy()
    for i, values in deep.items():
        mixed[i] = (1 - mix) * means[i] + mix * fmean(values)
    return {"mean_v": means, "mean_vq": mixed}


def paired_errors(scores, outcome):
    # 全部方案使用同一批已到齐 t+6 的起点。局内每个起点等权，先算局均再跨局汇总。
    errors = []
    for t in range(len(scores) - 6):
        future = scores[t + 1:t + 7]
        errors.append(tuple((sum(w * v for w, v in zip(weights, future)) - outcome) ** 2
                            for weights in WEIGHTS.values()))
    for span, rows in (("opening", errors[:10]), ("all", errors)):
        for turn, part in (("both", rows), ("odd", rows[::2]), ("even", rows[1::2])):
            if part:
                yield f"{span}_{turn}", tuple(map(fmean, zip(*part)))


def summarize(errors):
    # 连续 64 个完局为一段，末段可较短。报告改善段数，便于发现整体均值遮住的时段反转。
    baseline = [e[0] for e in errors]
    summary = dict(games=len(errors), blocks=(len(errors) + 63) // 64)
    for name, values in zip(WEIGHTS, zip(*errors), strict=True):
        delta = [v - b for v, b in zip(values, baseline)]
        summary[name] = dict(brier=fmean(values), delta=fmean(delta),
                             lower_blocks=sum(sum(delta[i:i + 64]) < 0 for i in range(0, len(delta), 64)))
    return summary


def logged_pairs(rows):
    result = {}
    for key in PAIR_KEYS:
        pairs = [r[key] for r in rows if r.get(key, {}).get("draws", 0)]
        if pairs:
            result[key] = dict(games=len(pairs), draws=sum(r["draws"] for r in pairs),
                               before=fmean(r["before"] for r in pairs),
                               after=fmean(r["after"] for r in pairs),
                               delta=fmean(r["after"] - r["before"] for r in pairs))
    return result


def analyze(rows, *, holdout_updates=None, version="v9.5", mix=.75):
    if not 0 <= mix <= 1:
        raise ValueError("Q 混合比例应在 0 到 1 内")
    if holdout_updates is None and version == "v9.5":
        holdout_updates = 300000
    groups, logged = defaultdict(list), defaultdict(list)
    seen, counts, excluded = set(), Counter(), Counter()
    partial = []
    target = "even_532" if version == "v9.5" else None
    previous = -1
    for row in rows:
        if row.get("training_version") != version:
            excluded["version"] += 1
            continue
        game, updates = row["game"], row["updates"]
        if game in seen or updates < previous:
            raise ValueError(f"检测到重复局号或训练回退，请提供单一连续分支，局号 {game}")
        seen.add(game)
        previous = updates
        if marker := row.get("consistency_target"):
            if target is not None and marker != target:
                raise ValueError("同版日志混入不同的一致性目标")
            target = marker
        if row.get("kind") != "full":
            excluded["other_source"] += 1
            continue
        if row.get("truncation") is not None or row.get("winner") not in (1, 2, "draw"):
            excluded["incomplete_or_short"] += 1
            continue
        # 不持有历史逐步回传和逐回合列表。
        pairs = {key: row[key] for key in PAIR_KEYS if key in row}
        # 新版接手时已在途的局只单列其实际抽样，不能与完整开局混合或用于重建代理。
        if (row.get("partial") is not False or row.get("start_step") != 1
                or row["positions"] != row["steps"] or (holdout_updates is not None and len(row["plies"]) < 7)):
            if (holdout_updates is None and row.get("partial") is True and row.get("start_step", 0) > 1
                    and row["positions"] == row["steps"] - row["start_step"] + 1):
                partial.append(pairs)
            excluded["incomplete_or_short"] += 1
            continue
        split = "all" if holdout_updates is None else "holdout" if updates >= holdout_updates else "earlier"
        counts[split] += 1
        outcome = {1: 1., 2: 0., "draw": .5}[row["winner"]]
        for source, scores in series(row, mix).items():
            for window, errors in paired_errors(scores, outcome):
                groups[split, source, window].append(errors)
        logged[split].append(pairs)
    if holdout_updates is not None and (not counts["earlier"] or not counts["holdout"]):
        raise ValueError("按完局更新步数切分后两侧都须有合格对局")
    if not counts and not partial:
        raise ValueError("没有符合条件的标准自对弈自然终局")
    proxy = {split: defaultdict(dict) for split in counts}
    for (split, source, window), errors in groups.items():
        proxy[split][source][window] = summarize(errors)
    return dict(
        training_version=version, consistency_target=target, holdout_updates=holdout_updates,
        games=counts, excluded=excluded,
        weights=WEIGHTS, deep_mix=mix,
        proxy_scope="逐 ply 平均胜分代替首根，取完整的六个未来 ply。Q 按实际根等权，缺和棋概率无法复原裁剪。"
                    "开局为起点 1–10，奇偶表示先后手回合。current 始终指 v9.5 的 5∶3∶2 基线。",
        proxy=proxy,
        logged_scope="实际抽样按局等权，calibration 比较同样本原始与校准后的在途目标。"
                     "旧版 shadow 和 shadow_even 均比较偶数 5∶3∶2 到可用时点等权，"
                     "前者含奇数时点，后者仅偶数。delta 为 Brier 差，负值较好。接手在途局单列。",
        logged_training_pairs={split: logged_pairs(data) for split, data in logged.items()},
        logged_partial_pairs=logged_pairs(partial),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--version", default="v9.5")
    parser.add_argument("--holdout-updates", type=int, help="按完局步数留出。v9.5 默认 30 万，其他版本默认不切分")
    parser.add_argument("--deep-value-mix", type=float, default=.75)
    args = parser.parse_args()
    with (args.directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        report = analyze(map(json.loads, stream), holdout_updates=args.holdout_updates,
                         version=args.version, mix=args.deep_value_mix)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
