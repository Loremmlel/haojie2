"""在同一组实际对局种子上将每份候选权重与同一参考换边对弈，结果仅写标准输出。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from training.haojie.evaluation import history_summary, load, paired_summary, play_frozen_pairs
from training.haojie.model import device_for_bf16
from training.haojie.runtime.config import Config, DEVICES, SEARCH_VERSION


def summarize(rows, games):
    summary = history_summary(rows, ["reference"], games)["reference"]
    mirrors = defaultdict(list)
    for row in rows:
        mirrors[row["pair"]].append(row)
    seats = {side: dict(wins=0, draws=0, losses=0) for side in (1, 2)}
    scores = {}
    for pair in mirrors.values():
        # 按座次拆分以前先用正式评测的完整对判定，单局已结束也不能单独入分。
        counts = paired_summary(pair, ["reference"])["reference"]
        if not counts["pairs"]:
            continue
        scores[pair[0]["seed"]] = (counts["wins"] + .5 * counts["draws"]) / 2
        for game in pair:
            side, winner = game["learner"], game["winner"]
            key = "draws" if winner == "draw" else "wins" if winner == side else "losses"
            seats[side][key] += 1
    return dict(summary, seats=seats, pair_scores=scores,
                truncations=Counter(r["truncation"] for r in rows if r.get("truncation")))


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="实际对局种子，每个种子换边两局")
    parser.add_argument("--device", choices=DEVICES, default=Config.device)
    parser.add_argument("--simulations", type=int, default=Config.simulations)
    parser.add_argument("--depth", type=int, default=Config.depth)
    parser.add_argument("--max-commands", type=int, default=Config.max_commands)
    parser.add_argument("--value-temperature", type=float, default=Config.value_temperature)
    parser.add_argument("--seconds", type=float, default=300,
                        help="每份候选对弈时限，默认 300 秒，0 不限时；超时和未开局均为未知")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or not all(1 <= seed < 2**32 for seed in args.seeds):
        parser.error("对局种子必须互异且在 1 到 4294967295 之间")
    if len(set(args.candidates)) != len(args.candidates):
        parser.error("候选文件不能重复")
    budget = dict(simulations=args.simulations, depth=args.depth, max_commands=args.max_commands,
                  value_temperature=args.value_temperature)
    Config(device=args.device, seconds=args.seconds, **budget).validate()
    # TPU 冻结槽在 CPU 上载入，由 FrozenNetworks 验证 JAX 单芯片和原生 BF16。
    device = "tpu" if args.device == "tpu" else device_for_bf16(args.device)
    fixtures = [dict(difficulty="reference", pair=i, seed=seed, learner=side, left=0, right=1)
                for i, seed in enumerate(args.seeds) for side in (1, 2)]
    reference = load(args.reference, device)
    print(json.dumps(dict(event="budget", reference=str(args.reference), seeds=args.seeds,
                          search_version=SEARCH_VERSION, device=str(device), dtype="bfloat16",
                          seconds=args.seconds, **budget)), flush=True)
    # 每次只驻留参考与一份候选。原生评测使用零采样温度、独立模拟流与冻结网络。
    scores = {}
    for path in args.candidates:
        rows = []
        for fixture, result in play_frozen_pairs(
            [load(path, device), reference], fixtures, device,
            seconds=args.seconds or float("inf"), parallel_games=192 if device == "tpu" else 16,
            **budget
        ):
            result.pop("commands", None)
            rows.append({**fixture, **result})
            print(json.dumps(dict(event="game", candidate=str(path), **rows[-1])), flush=True)
        summary = summarize(rows, len(fixtures))
        scores[str(path)] = summary["pair_scores"]
        print(json.dumps(dict(event="summary", candidate=str(path), **summary)), flush=True)

    # 候选速度不同会造成缺对。横向比较只取所有候选都完成的种子。
    common = [seed for seed in args.seeds if all(seed in group for group in scores.values())]
    means = {path: sum(group[s] for s in common) / len(common) if common else None
             for path, group in scores.items()}
    print(json.dumps(dict(event="common", seeds=common, score_rate=means)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
