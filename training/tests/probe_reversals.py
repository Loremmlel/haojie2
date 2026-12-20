"""只读分析同一深搜根上高置信的网络判断与搜索回传，终局只用于事后计分。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from training.tests.probe_calibration import branch, outcome


def root_events(root, winner):
    # V、Q 都来自同一决策者，包括换手反应。先统一到实际胜方，再比较符号。
    sign = 2 * outcome(root, winner) - 1
    v, q = sign * root["v"], sign * root["q"]
    yield "deep"
    if q <= -.98:
        yield "q_wrong99"
    if v <= -.98:
        yield "wrong99"
        if q > 0:
            yield "corrected"
            if root["first"]:
                yield "corrected_first"
        elif q < 0:
            yield "still_wrong"
        else:
            yield "neutral"
    elif v >= .98 and q < 0:
        # 仅在已知 V 错误的根上评估 Q 会漏掉这些副作用。
        yield "spoiled"


def counts(row):
    roots = row["returns"]
    if len(roots) != row["deep"]["roots"] or not row["plies"]:
        raise ValueError(f"第 {row['game']} 局缺少回合或深搜记录数不符")
    last = row["plies"][-1][0]
    total, tail = Counter(), Counter()
    previous = 0
    for root in roots:
        if (not previous < root["step"] <= row["steps"] or root["ply"] > last
                or root["version"] > row["updates"]):
            raise ValueError(f"第 {row['game']} 局深搜记录顺序或发布版本无效")
        previous = root["step"]
        events = tuple(root_events(root, row["winner"]))
        total.update(events)
        if root["ply"] >= last - 3:
            tail.update(events)
    return total, tail


def summarize(cases):
    # 同局同类事件只记一盘，不同类可在同一盘同时出现。
    return {key: dict(roots=sum(c[key] for c in cases), games=sum(c[key] > 0 for c in cases))
            for key in ("deep", "wrong99", "q_wrong99", "corrected", "corrected_first",
                        "still_wrong", "neutral", "spoiled")}


def analyze(rows, *, version, start, end, lanes=64, games=(), resume_at=None):
    if not 0 <= start < end or lanes < 1 or (resume_at is not None and resume_at > start):
        raise ValueError("需要有效步数窗口、正的在途槽位数及窗口前的恢复点")
    cutoff = lanes - 1

    def timeline():
        # 版本升级保留在途局和监控，切点前须计入旧训练版本的最大局号。
        nonlocal cutoff
        for row in rows:
            if row["updates"] <= start:
                cutoff = max(cutoff, row["game"] + lanes)
            yield row

    groups = defaultdict(list)
    examples, excluded = {}, Counter()
    settings = set()
    for row in branch(timeline(), version, resume_at):
        if not start < row["updates"] <= end:
            continue
        game, kind = row["game"], row["kind"]
        if (kind not in ("full", "history", "endgame") or row["winner"] not in (1, 2)
                or row.get("truncation") or row["partial"] or row["start_step"] != 1):
            excluded["incomplete_or_not_decisive"] += 1
            continue
        if game <= cutoff or any(r["version"] < start for r in row["returns"]):
            excluded["overlap"] += 1
            continue
        settings.add((row["search_version"], row["value_temperature"]))
        if len(settings) > 1:
            raise ValueError("日志混入不同的搜索版本或叶估值温度")
        total, tail = counts(row)
        for label in ("all", kind):
            groups[label].append((total, tail))
        if game in games:
            examples[game] = {k: row[k] for k in
                              ("kind", "updates", "winner", "positions", "p1", "wrong99", "returns")}
    if not groups:
        raise ValueError("窗口内没有完整、胜负已知的自然终局")
    if missing := set(games) - examples.keys():
        raise ValueError(f"指定局号未进入本次统计 {sorted(missing)}")
    search, temperature = settings.pop()
    report = {}
    for label, cases in groups.items():
        total, tail = zip(*cases)
        report[label] = dict(games=len(cases), overall=summarize(total), last4=summarize(tail))
    return dict(training_version=version, search_version=search, value_temperature=temperature,
                start=start, end=end, excluded_through_game=cutoff, excluded=excluded,
                scope="更新步数左开右闭。deep 为同根 V、Q 总数。wrong99 和 q_wrong99 分别为 V、Q "
                      "给败方至少 99% 胜分。错根按 Q 方向分为 corrected、still_wrong、neutral，"
                      "corrected_first 为其中的回合首根纠正。"
                      "spoiled 指 V 高置信判对而 Q 反向。last4 从最后有学习方记录的 ply 倒数四个 ply。"
                      "各项 games 单独按局去重。示例保留决策者视角，整局 wrong99 为全部观察位置判反比例。",
                groups=report, examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--lanes", type=int, default=64)
    parser.add_argument("--resume-at", type=int)
    parser.add_argument("--games", type=int, nargs="+", default=())
    args = vars(parser.parse_args())
    with (args.pop("directory") / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        report = analyze(map(json.loads, stream), **args)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
