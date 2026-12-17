"""按连续训练日志的真实终局到达步数，比较 v9.6 和轮转抽局。只读日志，不加载模型。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np

from training.haojie.runtime.storage import Replay


BATCH = 32


def _quantiles(values):
    if not values:
        return None
    return dict(count=len(values), mean=sum(values) / len(values),
                **dict(zip(("min", "p50", "p95", "p99", "max"),
                           np.percentile(values, (0, 50, 95, 99, 100)).tolist())))


def _simulate(games, arrivals, start, end, active, seed, rotate):
    rng = random.Random(seed)
    terminal, truncated = [], []
    draws = Counter()
    ages, inventory, positions = [], [], []
    previous = set()
    repeated = duplicates = 0
    histogram = Counter()
    windows = {length: defaultdict(list) for length in (32, 64)}
    weights = {length: Counter() for length in windows}
    worst = {}

    def take(game, pool, limit):
        draws[game] += 1
        if draws[game] == limit:
            pool.remove(game)

    for step in range(start, end):
        for game in arrivals.get(step, ()):
            (terminal if games[game]["winner"] is not None else truncated).append(game)
        n = len(terminal)
        inventory.append(n)
        positions.append(sum(games[g]["positions"] for g in terminal))
        if rotate:
            count = Replay.terminal_slots(BATCH, n)
            selected = terminal[:count]
            del terminal[:count]
            for game in selected:
                draws[game] += 1
                if draws[game] < Replay.terminal_reuse:
                    terminal.append(game)
        else:
            # 旧版有两局优先跨局；单局只剩一次额度时，第二席回到普通池。
            if n == 1:
                selected = terminal * min(2, Replay.terminal_reuse - draws[terminal[0]])
            else:
                selected = rng.sample(terminal, min(n, 2))
            for game in selected:
                take(game, terminal, Replay.terminal_reuse)

        # 假定每批八个在途策略席都能填满。其余普通席逐行等概率抽局，耗尽后即时出队。
        for _ in range(BATCH - BATCH // 4 - len(selected)):
            eligible = 0 if rotate else len(terminal)
            if not eligible and not truncated:
                break
            index = rng.randrange(eligible + len(truncated) + active)
            if index < eligible:
                game = terminal[index]
                selected.append(game)
                take(game, terminal, Replay.terminal_reuse)
            elif index < eligible + len(truncated):
                take(truncated[index - eligible], truncated, Replay.truncated_reuse)

        histogram[len(selected)] += 1
        current = set(selected)
        duplicates += len(current) < len(selected)
        repeated += bool(previous & current)
        previous = current
        ages.extend(step - games[g]["updates"] for g in selected)
        # 真终局损失在每批内按行平均。每批合计权重 1，空批为 0，随后按不重叠窗口聚合。
        for length, weight in weights.items():
            for game in selected:
                weight[game] += 1 / len(selected)
            if (step - start + 1) % length or not weight:
                continue
            stats = windows[length]
            mass = sum(weight.values())
            stats["largest_game_share"].append(max(weight.values()) / mass)
            stats["effective_games"].append(mass * mass / sum(w*w for w in weight.values()))
            for metric in ("brier", "wrong99"):
                valid = [(w, games[g][metric]) for g, w in weight.items() if games[g][metric] is not None]
                if valid:
                    stats[metric].append(sum(w*x for w, x in valid) / sum(w for w, _ in valid))
            brier = stats["brier"][-1]
            if length not in worst or brier > worst[length]["brier"]:
                game, total = weight.most_common(1)[0]
                worst[length] = dict(first_update=step + 2 - length, last_update=step + 1,
                                     brier=brier, leading_game=game, share=total / mass,
                                     game_brier=games[game]["brier"], game_wrong99=games[game]["wrong99"])
            weight.clear()

    return dict(terminal_draws=len(ages), rows_per_batch=histogram,
                pending_draws=sum(Replay.terminal_reuse - draws[g] for g in terminal),
                coverage=1 - histogram[0] / (end - start),
                duplicate_game_rate=duplicates / (end - start),
                adjacent_overlap=repeated / (end - start - 1),
                delay_updates=_quantiles(ages), inventory=_quantiles(inventory),
                inventory_positions=_quantiles(positions),
                worst_brier_window=worst,
                windows={k: {m: _quantiles(v) for m, v in d.items()} for k, d in windows.items()})


def analyze(rows, start, end, *, version="v9.6", active=64, seed=71):
    if start < 0 or end - start < 2 or active < 1:
        raise ValueError("需要连续两次以上更新，且在途局数为正")
    games, arrivals = {}, defaultdict(list)
    previous = start
    for row in rows:
        if row.get("training_version") != version or not start <= row["updates"] < end:
            continue
        key, step = row["game"], row["updates"]
        if key in games or step < previous:
            raise ValueError("有重复局号或进度回退，请提供单一连续分支")
        if row["winner"] is not None and (row["winner"] not in (1, 2, "draw")
                                          or row.get("truncation") or row["brier"] is None):
            raise ValueError(f"终局结果或 Brier 无效，局号 {key}")
        previous = step
        games[key] = {k: row[k] for k in ("updates", "positions", "winner", "brier", "wrong99")}
        arrivals[step].append(key)
    if not games:
        raise ValueError("指定版本和区间内无对局")
    return dict(
        version=version, start=start, end=end, batch=BATCH, active=active, seed=seed,
        games=len(games), natural=sum(g["winner"] is not None for g in games.values()),
        assumptions="从空回放开始，按已完成更新数在下一批前入队。固定在途局数，八个策略席，"
                    "无人工课程、重启及字节裁剪。只模拟抽局，不复现抽步或正式随机流。"
                    "32/64 步窗只统计有真值的完整窗口，按批均摊权重。逐局 Brier 和判反率"
                    "是监控误差代理，判反跳过和棋。库存位置为未裁剪估算。",
        baseline=_simulate(games, arrivals, start, end, active, seed, False),
        rotation=_simulate(games, arrivals, start, end, active, seed, True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--version", default="v9.6")
    parser.add_argument("--start", required=True, type=int, help="恢复时的累计更新数")
    parser.add_argument("--end", required=True, type=int, help="停止时的累计更新数")
    parser.add_argument("--active", default=64, type=int)
    parser.add_argument("--seed", default=71, type=int)
    args = parser.parse_args()
    with (args.directory / "value-monitor.jsonl").open(encoding="utf-8") as stream:
        result = analyze(map(json.loads, stream), args.start, args.end,
                         version=args.version, active=args.active, seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
