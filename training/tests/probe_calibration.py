"""按完局时间留出，比较同一批深搜根的胜分温标和实际 Q。仅读价值日志。"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean


def scale(value, temperature, center=0.):
    # center=0 对应胜分的 logit 除以温度，0.2 对应原生 leaf_value 的保中心变换。
    magnitude = abs(value)
    if magnitude <= center or magnitude >= 1:
        return value
    tail = (magnitude - center) / (1 - center)
    return math.copysign(center + (1 - center) * math.tanh(math.atanh(tail) / temperature), value)


def game_errors(roots, winner):
    totals = defaultdict(lambda: [0., 0., 0.])
    for root in roots:
        actor, v, q = root["actor"], root["v"], root["q"]
        if (actor not in (1, 2) or not -1 <= v <= 1 or not -1 <= q <= 1
                or root["ply"] < 1 or root["simulations"] <= 0):
            raise ValueError("深搜根的席位、回合、预测或回传无效")
        # 反应时按实际决策者对齐，和局胜分 0.5。日志没有三类 WDL 概率。
        y = .5 if winner == "draw" else float(actor == winner)
        values = dict(score_t1=v, score_t15=scale(v, 1.5), score_t2=scale(v, 2),
                      center_t15=scale(v, 1.5, .2), center_t2=scale(v, 2, .2), q=q)
        for name, value in values.items():
            p = (1 + value) / 2
            total = totals[name]
            total[0] += (p - y) ** 2
            total[1] -= y * math.log(max(p, 1e-8)) + (1 - y) * math.log(max(1 - p, 1e-8))
            total[2] += (2 * y - 1) * value <= -.98
    count = len(roots)
    return {name: (b / count, n / count, None if winner == "draw" else w / count)
            for name, (b, n, w) in totals.items()}


def summarize(games):
    # 局内每个深搜根等权，局间每局等权。和局不计入高置信判反比例。
    summary = dict(games=len(games), roots=sum(n for n, _ in games))
    for name in games[0][1]:
        brier, nll, wrong = zip(*(errors[name] for _, errors in games))
        decisive = [w for w in wrong if w is not None]
        summary[name] = dict(brier=fmean(brier), nll=fmean(nll),
                             wrong99=fmean(decisive) if decisive else None)
    return summary


def target_proxy(row):
    """按 ply 均值代替首根，比较只校准 V 后再混入同一组 Q 的六点目标。"""
    qs = defaultdict(list)
    for root in row["returns"]:
        qs[root["ply"]].append(root["q"] if root["actor"] == 1 else -root["q"])
    qs = {p: fmean(v) for p, v in qs.items()}
    values = {p: 2 * value - 1 for p, _, value in row["plies"]}
    y = {1: 1., 2: 0., "draw": .5}[row["winner"]]
    errors = []
    for temperature in (1., 1.5, 2., 2.5, 3.):
        scores = {p: scale(v, temperature) for p, v in values.items()}
        for p, q in qs.items():
            scores[p] = .25 * scores[p] + .75 * q
        predictions = [fmean(scores[t] for t in range(p+1, p+7) if t in scores)
                       for p in scores if p+2 in scores]
        if not predictions:
            return None
        errors.append(fmean(((1 + v) / 2 - y) ** 2 for v in predictions))
    return errors


def analyze(rows, *, version, holdout_updates, lanes=64):
    if lanes < 1:
        raise ValueError("在途局数必须为正")
    groups, earlier, excluded = defaultdict(list), Counter(), Counter()
    proxy = defaultdict(list)
    seen, previous, last_game = set(), -1, -1
    settings = set()
    for row in rows:
        if row.get("training_version") != version:
            continue
        game, updates = row["game"], row["updates"]
        if game in seen or updates < previous:
            raise ValueError(f"检测到重复局号或训练回退，请提供单一连续分支，局号 {game}")
        seen.add(game)
        previous = updates
        # 切点前所有已结束局都参与局号边界，包括截断和接手在途的局。
        if updates < holdout_updates:
            last_game = max(last_game, game)
        kind, winner, roots = row["kind"], row["winner"], row["returns"]
        if (kind not in ("full", "history", "endgame") or winner not in (1, 2, "draw")
                or row.get("truncation") is not None or row["partial"] or row["start_step"] != 1
                or not roots):
            excluded["incomplete_or_no_roots"] += 1
            continue
        if updates < holdout_updates:
            earlier[kind] += 1
            continue
        if game <= last_game + lanes or any(r["version"] < holdout_updates for r in roots):
            excluded["overlap"] += 1
            continue
        settings.add((row["search_version"], row["value_temperature"]))
        if len(settings) > 1:
            raise ValueError("留出日志混入不同的搜索版本或叶估值温度")
        if len(roots) != row["deep"]["roots"] or any(r["version"] > updates for r in roots):
            raise ValueError(f"第 {game} 局深搜根数量或发布版本无效")
        groups[kind].append((len(roots), game_errors(roots, winner)))
        if row.get("plies") and (errors := target_proxy(row)):
            proxy[kind].append(errors)
        if kind == "full":
            for span, part in (("opening", [r for r in roots if r["ply"] <= 10]),
                               ("late", [r for r in roots if r["ply"] > 80])):
                if part:
                    groups[span].append((len(part), game_errors(part, winner)))
    if not earlier["full"] or not groups.get("full"):
        raise ValueError("切分后两侧都须有完整自对弈自然终局和可配对深搜根")
    search, temperature = settings.pop()
    return dict(training_version=version, search_version=search, value_temperature=temperature,
                holdout_updates=holdout_updates, lanes=lanes, excluded_through_game=last_game + lanes,
                earlier_games=earlier, excluded=excluded,
                scope="逐局等权。score 为胜分温标，center 保留 |V|≤0.2，t15 表示 1.5。"
                      "仅 q 为实测回传。NLL 按二元胜分计算，概率下限 1e-8。"
                      "opening 和 late 取纯自对弈第 1–10 和 81+ ply。",
                proxy_scope="依次为 T=1、1.5、2、2.5、3。以逐 ply 平均胜分替代首根，"
                            "混入 75% 同回合 Q 后，取已记录的未来六个时点等权，要求 t+2。"
                            "忽略和棋质量和实际到样时序，逐局等权 Brier。",
                target_proxy={key: dict(games=len(rows), brier=list(map(fmean, zip(*rows))))
                              for key, rows in proxy.items()},
                holdout={key: summarize(games) for key, games in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--holdout-updates", type=int, required=True)
    parser.add_argument("--lanes", type=int, default=64, help="切点处预留的在途局数")
    args = parser.parse_args()
    with (args.directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        report = analyze(map(json.loads, stream), version=args.version,
                         holdout_updates=args.holdout_updates, lanes=args.lanes)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
