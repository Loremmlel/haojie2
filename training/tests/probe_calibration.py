"""按完局时间留出，比较同一批深搜根的胜分温标和实际 Q。仅读价值日志。"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev


TEMPERATURES = (1., 1.5, 2., 2.5, 3., 4., 5., 6.)


def phase(ply):
    return "ply1_20" if ply <= 20 else "ply21_60" if ply <= 60 else "ply61_plus"


def branch(rows, version, resume_at=None):
    """仅在显式指定保存点时跳过一次回退产生的废弃区间。"""
    previous, seen = -1, set()
    for row in rows:
        if row.get("training_version") != version:
            continue
        game, updates = row["game"], row["updates"]
        if updates < previous:
            if resume_at is None or not 0 <= resume_at <= updates:
                raise ValueError(f"日志回退与指定的保存点不符，局号 {game}")
            resume_at = None
        previous = updates
        if resume_at is not None and updates > resume_at:
            continue
        if game in seen:
            raise ValueError(f"检测到重复局号 {game}，请提供单一连续分支")
        seen.add(game)
        yield row
    if resume_at is not None:
        raise ValueError("指定了保存点却未检测到回退")


def scale(value, temperature, center=0.):
    # center=0 对应胜分的 logit 除以温度，0.2 对应原生 leaf_value 的保中心变换。
    magnitude = abs(value)
    if magnitude <= center or magnitude >= 1:
        return value
    tail = (magnitude - center) / (1 - center)
    return math.copysign(center + (1 - center) * math.tanh(math.atanh(tail) / temperature), value)


def parts(roots):
    groups = defaultdict(list)
    for root in roots:
        groups[phase(root["ply"])].append(root)
    return groups


def outcome(root, winner):
    if (root["actor"] not in (1, 2) or not -1 <= root["v"] <= 1 or not -1 <= root["q"] <= 1
            or root["ply"] < 1 or root["simulations"] <= 0):
        raise ValueError("深搜根的席位、回合、预测或回传无效")
    return .5 if winner == "draw" else float(root["actor"] == winner)


def fit_game(grid, roots, winner):
    # 每个温标只试算一次。分别累加整局和各阶段的局均误差，不保存整份轨迹。
    for span, part in parts(roots).items():
        values = [(r, outcome(r, winner)) for r in part]
        for key, totals in grid.items():
            for t in TEMPERATURES:
                loss = sum(((1 + scale(r[key], t)) / 2 - y) ** 2 for r, y in values)
                totals[span][t] += loss / len(part)
                totals["all"][t] += loss / len(roots)


def game_errors(roots, winner, fitted):
    totals = defaultdict(lambda: [0., 0., 0.])
    for root in roots:
        # 反应时按实际决策者对齐，和局胜分 0.5。日志没有三类 WDL 概率。
        v, q, y = root["v"], root["q"], outcome(root, winner)
        values = dict(score_t1=v, score_t15=scale(v, 1.5), score_t2=scale(v, 2),
                      center_t15=scale(v, 1.5, .2), center_t2=scale(v, 2, .2), q=q)
        for key, temps in fitted.items():
            values[key + "_global"] = scale(root[key], temps["all"])
            values[key + "_phase"] = scale(root[key], temps.get(phase(root["ply"]), temps["all"]))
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


def paired(before, after):
    delta = [b - a for a, b in zip(before, after, strict=True)]
    n = len(delta)
    return dict(games=n, before=fmean(before), after=fmean(after), delta=fmean(delta),
                se=stdev(delta) / math.sqrt(n) if n > 1 else None)


def target_proxy(row, fitted):
    """按 ply 均值代替首根，比较只校准 V 后再混入同一组 Q 的六点目标。"""
    qs = defaultdict(list)
    for root in row["returns"]:
        qs[root["ply"]].append(root["q"] if root["actor"] == 1 else -root["q"])
    qs = {p: fmean(v) for p, v in qs.items()}
    values = {p: 2 * value - 1 for p, _, value in row["plies"]}
    windows = [[t for t in range(p + 1, p + 7) if t in values] for p in values if p + 2 in values]
    if not windows:
        return None
    y = {1: 1., 2: 0., "draw": .5}[row["winner"]]
    errors = []
    for temperature in (1., 1.5, 2., 2.5, 3., None):
        # 对未来各时点的 V 分别变换，跨阶段的六点窗也不能沿用样本所在阶段。
        scores = {p: scale(v, temperature or fitted.get(phase(p), fitted["all"]))
                  for p, v in values.items()}
        for p, q in qs.items():
            scores[p] = .25 * scores[p] + .75 * q
        predictions = (fmean(scores[t] for t in window) for window in windows)
        errors.append(fmean(((1 + v) / 2 - y) ** 2 for v in predictions))
    return errors


def analyze(rows, *, version, holdout_updates, lanes=64, resume_at=None):
    if lanes < 1:
        raise ValueError("在途局数必须为正")
    groups, earlier, excluded = defaultdict(list), Counter(), Counter()
    proxy, logged = defaultdict(list), defaultdict(list)
    grid = {key: defaultdict(Counter) for key in ("v", "q")}
    fitted = {}
    last_game = -1
    settings = set()
    for row in branch(rows, version, resume_at):
        game, updates = row["game"], row["updates"]
        # 切点前所有已结束局都参与局号边界，包括截断和接手在途的局。
        if updates < holdout_updates:
            last_game = max(last_game, game)
        kind, winner, roots = row["kind"], row["winner"], row["returns"]
        if (kind not in ("full", "history", "endgame") or winner not in (1, 2, "draw")
                or row.get("truncation") is not None or row["partial"] or row["start_step"] != 1
                or not roots):
            excluded["incomplete_or_no_roots"] += 1
            continue
        if updates >= holdout_updates and (
                game <= last_game + lanes or any(r["version"] < holdout_updates for r in roots)):
            excluded["overlap"] += 1
            continue
        settings.add((row["search_version"], row["value_temperature"], row.get("consistency_target")))
        if len(settings) > 1:
            raise ValueError("日志混入不同的搜索版本、叶估值温度或一致性目标")
        if len(roots) != row["deep"]["roots"] or any(r["version"] > updates for r in roots):
            raise ValueError(f"第 {game} 局深搜根数量或发布版本无效")
        if updates < holdout_updates:
            earlier[kind] += 1
            if kind == "full":
                fit_game(grid, roots, winner)
            continue
        if not earlier["full"]:
            raise ValueError("切分前缺少完整自对弈自然终局")
        if not fitted:
            fitted = {key: {span: min(loss, key=loss.get) for span, loss in spans.items()}
                      for key, spans in grid.items()}
        groups[kind].append((len(roots), game_errors(roots, winner, fitted)))
        if row.get("plies") and (errors := target_proxy(row, fitted["v"])):
            proxy[kind].append(errors)
        if row.get("calibration", {}).get("draws"):
            logged[kind].append(row["calibration"])
        if kind == "full":
            spans = parts(roots)
            spans["opening"] = [r for r in roots if r["ply"] <= 10]
            spans["late"] = [r for r in roots if r["ply"] > 80]
            for span, part in spans.items():
                if part:
                    groups[span].append((len(part), game_errors(part, winner, fitted)))
    if not groups.get("full"):
        raise ValueError("切分后两侧都须有完整自对弈自然终局和可配对深搜根")
    search, temperature, target = settings.pop()
    proxies = {}
    for kind, errors in proxy.items():
        *uniform, staged = zip(*errors)
        proxies[kind] = dict(games=len(errors), brier=list(map(fmean, uniform)),
                             t2_vs_phase=paired(uniform[2], staged))
    actual = {kind: dict(draws=sum(r["draws"] for r in samples),
                         **paired([r["before"] for r in samples], [r["after"] for r in samples]))
              for kind, samples in logged.items()}
    return dict(training_version=version, search_version=search, value_temperature=temperature,
                resume_at=resume_at, consistency_target=target, temperatures=TEMPERATURES, fitted=fitted,
                holdout_updates=holdout_updates, lanes=lanes, excluded_through_game=last_game + lanes,
                earlier_games=earlier, excluded=excluded,
                scope="逐局等权。score 为胜分温标，center 保留 |V|≤0.2，t15 表示 1.5。"
                      "仅 q 为实测回传。NLL 按二元胜分计算，概率下限 1e-8。"
                      "opening 和 late 取纯自对弈第 1–10 和 81+ ply。global 和 phase 在切点前"
                      "纯自对弈按局均 Brier 拟合，阶段缺样本用全局温度，不改变实测搜索。"
                      "logged_calibration 取真实在途配对。delta 为后减前，se 为局间配对标准误。",
                proxy_scope="依次为 T=1、1.5、2、2.5、3。以逐 ply 平均胜分替代首根，"
                            "混入 75% 同回合 Q 后，取已记录的未来六个时点等权，要求 t+2。"
                            "t2_vs_phase 对照统一 T=2 与分阶段深搜根 V 温标。"
                            "忽略和棋质量和实际到样时序，逐局等权 Brier。",
                target_proxy=proxies, logged_calibration=actual,
                holdout={key: summarize(games) for key, games in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--holdout-updates", type=int, required=True)
    parser.add_argument("--lanes", type=int, default=64, help="切点处预留的在途局数")
    parser.add_argument("--resume-at", type=int, help="仅在有一次明确回退时提供恢复点的更新数")
    args = parser.parse_args()
    with (args.directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        report = analyze(map(json.loads, stream), version=args.version,
                         holdout_updates=args.holdout_updates, lanes=args.lanes, resume_at=args.resume_at)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
