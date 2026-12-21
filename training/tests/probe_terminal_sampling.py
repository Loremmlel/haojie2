"""只读完局日志，对照终局轮转压力与局内抽样的阶段覆盖。"""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import random

import numpy as np

from training.tests.probe_calibration import branch


# G 全局，C 非强制（日志缺少逐行标记，以 G 代替），L 末四，E 前二十，P 等概率抽有库存的 ply。
RECIPES = dict(baseline="GCLG", uniform="P", half="GCPP", opening="GCLGGCEG", mixed="GCLPGCPP")


def _draw_plies(plies, recipe, rng):
    # 相同 ply 内的各位置对覆盖率等价，直接从未抽数量扣减，避免复制完整轨迹。
    left = {p: n for p, n, _ in plies}
    all_plies = list(left)
    live = all_plies.copy()
    masks = {"L": all_plies[-4:], "E": all_plies[:20]}
    size = sum(left.values())
    result = []
    for i in range(256):
        mode = recipe[i % len(recipe)]
        if mode == "P":
            ply = rng.choice(live)
        else:
            pool = masks.get(mode, ())
            count = sum(left[p] for p in pool)
            if not count:
                pool = all_plies
                count = size - i
            ticket = rng.randrange(count)
            for ply in pool:
                ticket -= left[ply]
                if ticket < 0:
                    break
        result.append(ply)
        left[ply] -= 1
        if left[ply] == 0:
            live.remove(ply)
    return np.asarray(result)


def _coverage(games, recipe, seed):
    totals = defaultdict(list)
    for game, row in games.items():
        picks = _draw_plies(row["plies"], recipe, random.Random((seed << 32) + game))
        for limit in (128, 192, 256):
            x = picks[:limit]
            totals[limit].append(((x <= 10).mean(), (x <= 20).mean(),
                                  (x > len(row["plies"]) - 4).mean(), len(np.unique(x))))
    return {n: dict(zip(("first10", "first20", "last4", "distinct_plies"), np.mean(v, axis=0).tolist()))
            for n, v in totals.items()}


def _rotate(games, start, end, full, short, divisor, floor=1, *, split=False, spread=False):
    # 批量 32，普通在途池始终有可用样本，每批至多 8 个不同终局。
    arrivals, limits = defaultdict(list), {}
    for game, row in games.items():
        arrivals[row["updates"]].append(game)
        if row["kind"] == "endgame":
            limits[game] = 128 if short is None else min(short, row["positions"])
        else:
            limits[game] = full
        if split:
            limits[game] = min(limits[game], row["positions"])
    live, draws, weights = deque(), Counter(), Counter()
    delays, loads, windows = [], [], []
    single = covered = positions = 0
    total_weight = 0.
    for step in range(start, end):
        for game in arrivals.get(step, ()):
            live.append(game)
            positions += games[game]["positions"]
        loads.append(positions)
        slots = (len(live) + divisor - 1) // divisor
        count = min(8, len(live), max(2, slots) if spread else slots * (2 if split else 1))
        covered += count > 0
        single += count == 1
        denominator = max(count, floor)
        total_weight += count / denominator
        for _ in range(count):
            game = live.popleft()
            delays.append(step - games[game]["updates"])
            weights[game] += 1 / denominator
            draws[game] += 1
            if draws[game] < limits[game]:
                live.append(game)
            else:
                positions -= games[game]["positions"]
        if (step - start + 1) % 32 == 0 and weights:
            mass = sum(weights.values())
            windows.append((mass * mass / sum(w*w for w in weights.values()), max(weights.values()) / mass))
            weights.clear()
    short_games = [g for g in draws if games[g]["kind"] == "endgame"]
    return dict(full=full, endgame=short or 128, cap_endgame=short is not None, games_per_slot=divisor,
                split=split, spread=spread, denominator_floor=floor, terminal_mass=total_weight / (end - start),
                distinct_positions=sum(min(n, games[g]["positions"]) for g, n in draws.items()),
                draws_per_batch=len(delays) / (end - start), coverage=covered / (end - start),
                single_rate=single / covered, pending=sum(limits[g] - draws[g] for g in live),
                endgame_draws=sum(draws[g] for g in short_games),
                endgame_repeats=sum(max(0, draws[g] - games[g]["positions"]) for g in short_games),
                delay_p95=float(np.percentile(delays, 95)), live_positions_p95=float(np.percentile(loads, 95)),
                effective_games_p50=float(np.median([e for e, _ in windows])) if windows else None,
                largest_share_p95=float(np.percentile([w for _, w in windows], 95)) if windows else None)


def analyze(rows, start, end, *, version="v9.7", seed=71, lanes=64, resume_at=None):
    if not 0 <= start < end or lanes < 1 or (resume_at is not None and start < resume_at):
        raise ValueError("需要同次恢复内的有效更新区间及正的在途局数")
    games = {}
    last_game = -1
    for row in branch(rows, version, resume_at):
        step, game = row["updates"], row["game"]
        if step < start:
            last_game = max(last_game, game)
        elif step < end and row["winner"] is not None:
            if (row["winner"] not in (1, 2, "draw") or row.get("truncation")
                    or row["kind"] not in ("endgame", "history", "full")
                    or not row["plies"] or any(n <= 0 for _, n, _ in row["plies"])
                    or sum(n for _, n, _ in row["plies"]) != row["positions"]):
                raise ValueError(f"终局数据异常，局号 {game}")
            games[game] = {k: row[k] for k in ("updates", "kind", "positions", "partial", "plies")}
    if not games:
        raise ValueError("指定区间没有自然终局")
    full = {g: r for g, r in games.items() if g > last_game + lanes and r["kind"] == "full"
            and not r["partial"] and r["positions"] >= 256}
    if any(p != i for r in full.values() for i, (p, _, _) in enumerate(r["plies"], 1)):
        raise ValueError("完整自对弈的回合不连续")
    return dict(version=version, start=start, end=end, seed=seed, resume_at=resume_at,
                games=len(games), coverage_games=len(full), excluded_through=last_game + lanes,
                scope="从空池按自然终局到达步数重放，按批均权计算 32 步窗。终局库存按日志位置估算，"
                      "包含恢复前的预测，未模拟字节裁剪。局内覆盖仅统计排除在途、至少 256 行的完整"
                      "纯自对弈，按完整额度不放回。非强制席用全局代理，不估计梯度或棋力。",
                recipes=RECIPES,
                rotation=[_rotate(games, start, end, *policy) for policy in
                          [(128, None, 8), (128, 64, 8), (144, 64, 8), (192, 64, 8), (192, 64, 6),
                           (256, 64, 8), (256, 64, 6), (128, None, 8, 4)]],
                split_rotation=[_rotate(games, start, end, full_limit, short_limit, 8, floor, split=True)
                                for full_limit, short_limit, floor in ((256, 256, 8), (288, 128, 8), (256, 256, 16))],
                spread_rotation=[_rotate(games, start, end, 256, 256, divisor, 16, split=True, spread=True)
                                 for divisor in (4, 6, 8)],
                coverage={key: _coverage(full, recipe, seed) for key, recipe in RECIPES.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True, help="此次恢复点步数")
    parser.add_argument("--end", type=int, required=True, help="停止时累计更新数")
    parser.add_argument("--version", default="v9.7")
    parser.add_argument("--resume-at", type=int, help="存在一次回退时显式指定恢复步数")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--lanes", type=int, default=64)
    args = parser.parse_args()
    with (args.directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        report = analyze(map(json.loads, stream), args.start, args.end,
                         version=args.version, seed=args.seed, lanes=args.lanes, resume_at=args.resume_at)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
