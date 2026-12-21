"""离线复查冲锋后的停手、三类公开反例和同一动作的 Q 差波动。"""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median
import time

import numpy as np
import torch

from training.haojie.evaluation import FrozenNetworks, load, paired_summary
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, rng_transport
from training.haojie.runtime.config import Config
from training.haojie.runtime.evaluation import round_results


def openings(directory):
    # 只让裁判按原谱推进。模拟只接收发令方的公开观察。
    for folder in sorted((directory / "evaluations").glob("round-*"))[:4]:
        for game in round_results(folder):
            if not game.get("replay"):
                continue
            with gzip.open(folder / game["replay"], "rt", encoding="utf8") as stream:
                moves = list(map(json.loads, stream))
            with Environment(game["seed"]) as env:
                for i, move in enumerate(moves):
                    cmd = move["command"]
                    if env.call("apply", command=cmd).get("rejected"):
                        raise ValueError(f"旧谱与裁判不符 {folder.name} 第 {i + 1} 步")
                    if ("search" in move and cmd["type"] == "deploy" and cmd.get("charge")
                            and i + 1 < len(moves) and moves[i + 1]["command"]["type"] == "end"):
                        yield env.call("observe")


def controls():
    with Environment(913) as env:
        snap = env.call("snapshot")
        snap["state"].update(phase="play", summonSlots=0)
        snap["state"]["hands"]["1"] = [dict(id="one", kind=1)]
        env.call("restore", snapshot=snap)
        start = env.call("observe")
        env.call("apply", command=dict(type="deploy", cardId="one", charge=False, x=1, y=1))
        soldier = env.call("observe")["units"][0]
        table = env.call("kind-table")
        loner_hp = round(table["attributes"][table["kinds"]["23"]][1] * 128)

    def board(kind, side, variant):
        foe = 3 - side
        ply = 40 + side
        view = dict(start, active=side, ply=ply, serial=301, turns={"1": 21, "2": 19 + side},
                    units=[], hands={"1": [], "2": []}, bases=dict(start["bases"]))
        view["bases"][str(side)] = (60, 120, 260)[variant]

        def row(y):
            return y if side == 1 else 14 - y

        def add(x, y, card=1, hp=None):
            full = loner_hp if card == 23 else 50
            view["units"].append(dict(
                soldier, id=f"u{10 + len(view['units'])}", x=x, y=row(y), kind=card,
                hp=hp or full, maxHp=full, owner=side, born=18 if hp else 21,
                deployedAt=ply - 6 if hp else ply,
            ))

        if kind == "stop":
            # 两个合法移动格都在换边时触发敌方致命风暴，原位安全。
            x = 9 if variant == 1 else 1
            add(x, 1, hp=10 + 5 * variant)
            view["hazards"] = [
                dict(id=f"h{i}", owner=foe, due=ply + 1, axis=axis, line=line)
                for i, (axis, line) in enumerate([("row", row(2)), ("column", 2 if x == 1 else 8)])
            ]
        else:
            # 用独行侠禁区限制到唯一落点。普通组付费后只能停手，冲锋组可立即攻击获胜。
            rush = kind == "rush"
            y = 9 + variant if rush else 8
            if rush:
                view["bases"][str(foe)] = (20, 10, 5)[variant]
            view["hands"][str(side)] = [dict(id="one", kind=1)]
            for x in (2, 8):
                for r in ([2, 5, 7, y] if rush else [2, 5, 7]):
                    add(x, r, 23)
            for r in ([2, 5, 7] if rush else [2, 4, 6]):
                add(5, r, 23)
            for x in (4, 6):
                add(x, y)
            if y > 9:
                add(5, y - 1)
            add(5, y + 1)
        return view

    return [board(k, s, v) for k in ("stop", "plain", "rush") for v in range(3) for s in (1, 2)]


def search(net, positions, deep, simulations, scenario=2205, inner=None, *,
           paired_inner=False, paired_chance=False, review_pairs=4):
    if paired_inner and inner is None:
        raise ValueError("配对竞赛需要独立的内部随机流")
    scenario_probe = paired_inner or paired_chance or review_pairs != 4
    cfg = Config(workers=6, games_per_worker=(len(positions) + 5) // 6, temperature=0,
                 simulations=simulations, slow_search_fraction=1, deep_fraction=float(deep),
                 deep_final_fraction=float(deep),
                 critical_multiplier=1, max_commands=1, warmup=0, device=str(next(net.parameters()).device))
    runner = FrozenNetworks(cfg, [net])
    results = {}
    deadline = time.monotonic() + 300
    with NativePool(cfg, audit=True) as pool:
        if (scenario_probe or inner is not None) and not pool.control("status").get("search_probe"):
            raise RuntimeError("内部 Gumbel 分流需要用 --features search-probe 构建诊断库")
        for i, view in enumerate(positions):
            game = dict(id=i, opponent="self", endgame=True, actor_version=0,
                        learner=view["active"], seed=2205 + i)
            if paired_inner:
                # 第 k 次新访问沿用同一内部竞赛带。末四条独立用于复核的四对场景。
                gen = np.random.default_rng(inner + i)
                game["paired_inner"] = [rng_transport(g.bit_generator.state, True)
                                        for g in [gen, *gen.spawn(simulations + 3)]]
            elif inner is not None:
                game["inner_rng"] = rng_transport(np.random.default_rng(inner + i).bit_generator.state, True)
            if paired_chance:
                game["paired_chance"] = True
            if review_pairs != 4:
                game["review_pairs"] = review_pairs
            rng = np.random.default_rng((scenario + i) ^ 0xA53113).bit_generator.state
            pool.assign(i, game, rng=rng, opening=view)
        while len(results) < len(positions):
            if time.monotonic() > deadline:
                raise TimeoutError("探针超时")
            batch = pool.take_requests(min(64, len(positions) - len(results)), published=0)
            if batch:
                with batch:
                    runner.infer(batch)
            records = pool.take_records()
            for rec in records:
                if "error" in rec:
                    raise RuntimeError(rec["error"])
                if scenario_probe and not rec["audit"].get("scenario_probe"):
                    raise RuntimeError("场景探针未生效，请重建 search-probe 诊断库")
                results[rec["lane"]] = dict(rec["audit"], command=rec["command"],
                                             encodes=rec["encodes"], cost=rec["cost"])
            pool.ack_records([r["lane"] for r in records])
    return [results[i] for i in range(len(positions))]


def estimates(row):
    return {json.dumps(e["command"], sort_keys=True): e["total"] / e["visits"]
            for e in row["edges"] if e["visits"]}


def compare(left, right):
    pairs = []
    for a, b in zip(left, right, strict=True):
        x, y = estimates(a), estimates(b)
        # 必须用两次都实际访问的同一条参考命令，不能一边减停手、另一边减普通部署。
        common = x.keys() & y.keys()
        candidates = (json.dumps(e["command"], sort_keys=True) for e in a["edges"]
                      if e["command"]["type"] == "end" or e["command"].get("charge") is False)
        ref = next((key for key in candidates if key in common), None)
        if ref is not None:
            pairs.extend((x[k] - x[ref], y[k] - y[ref]) for k in common if k != ref)
    if not pairs:
        return None
    return dict(shared=len(pairs), median_abs_change=median(abs(x - y) for x, y in pairs),
                mean_abs_change=mean(abs(x - y) for x, y in pairs),
                sign_flip=mean(x * y < 0 for x, y in pairs))


def matched_positions(directory, first, last):
    """完整镜像局各取一个有竞争的模型根。种子只用于原谱回放，胜负只在搜索后计分。"""
    seen = set()
    for path in sorted((directory / "evaluations").glob("round-*/round.json")):
        manifest = json.loads(path.read_bytes())
        index = manifest["round_index"]
        if not first <= index <= last:
            continue
        ledger = round_results(path.parent)
        for seed in sorted({g["seed"] for g in ledger}):
            pair = sorted((g for g in ledger if g["seed"] == seed), key=lambda g: g["learner"])
            level = pair[0]["difficulty"]
            if len(pair) != 2 or not paired_summary(pair, [level])[level]["pairs"]:
                continue
            if any(not g.get("replay") or g["winner"] not in (1, 2) or g.get("truncation") for g in pair):
                continue
            if any(g["version"] != manifest["version"] for g in pair):
                raise ValueError(f"第 {index} 轮权重版本不符")
            if seed in seen:
                raise ValueError("评测种子重复")
            seen.add(seed)
            roots = []
            for game in pair:
                with gzip.open(path.parent / game["replay"], "rb") as stream:
                    moves = list(map(json.loads, stream))
                if len(moves) != game["steps"] or not moves or moves[-1]["after"]["winner"] != game["winner"]:
                    raise ValueError(f"复盘终态不符：{game['replay']}")
                eligible = [i for i, m in enumerate(moves) if m.get("search", {}).get("visits", 0) >= 16]
                if not eligible:
                    break
                at = eligible[len(eligible) // 2]
                with Environment(seed) as env:
                    info = env.call("info")
                    for move in moves[:at]:
                        info = env.call("apply", command=move["command"])
                        if info.get("rejected") or info["ply"] != move["after"]["ply"]:
                            raise ValueError(f"复盘分叉：{game['replay']}")
                    if info["actor"] != game["learner"] or info["actor"] != moves[at]["actor"]:
                        raise ValueError("复盘决策方不符")
                    roots.append((env.call("observe"), float(info["actor"] == game["winner"])))
            if len(roots) == 2:
                yield from roots


def seed_losses(rows, outcomes):
    # 每个种子有两个座次，各跑两条独立随机带。新根被直接证明、无模拟时沿用原估值。
    if len(rows) != 2 or len(outcomes) == 0 or len(outcomes) % 2:
        raise ValueError("需要成对换边且每局两次搜索")
    losses = []
    for left, right, y in zip(*rows, outcomes, strict=True):
        for row in (left, right):
            v = row["root_value"]
            q = row["root_return_sum"] / row["visits"] if row["visits"] else v
            losses.append([((1 + e) / 2 - y)**2 for e in (v, q)])
    return np.array(losses).reshape(-1, 4, 2).mean(1)


def quality(rows, outcomes, shared, reference):
    # 仅比较所有组都访问过的完整命令，根内对全部命令对等权，再逐根等权。
    by_seed = seed_losses(rows, outcomes)
    flips, change, disagree, costs, encodes, visits = [], [], [], [], [], []
    for left, right, keys in zip(*rows, shared, strict=True):
        x, z = estimates(left), estimates(right)
        deltas = [(x[i] - x[j], z[i] - z[j]) for i, j in combinations(sorted(keys), 2)]
        if deltas:
            flips.append(mean(a * b < 0 for a, b in deltas))
            change.append(mean(abs(a - b) for a, b in deltas))
        disagree.append(left["command"] != right["command"])
        for row in (left, right):
            visits.append(row["visits"])
            costs.append(row["cost"])
            encodes.append(row["encodes"])
    gain = by_seed[:, 0] - by_seed[:, 1]
    delta = by_seed[:, 1] - reference[:, 1]
    return dict(roots=len(outcomes), comparable=len(flips), visits=mean(visits), encodes=mean(encodes),
                cost=mean(costs), brier_v=float(by_seed[:, 0].mean()), brier_q=float(by_seed[:, 1].mean()),
                gain_per_10000=float(gain.mean() * 10000 / mean(costs)) if sum(costs) else None,
                delta_vs_16=float(delta.mean()),
                paired_se=float(delta.std(ddof=1) / len(delta)**.5) if len(delta) > 1 else None,
                flip=mean(flips) if flips else None, gap_mae=mean(change) if change else None,
                action_disagree=mean(disagree))


def sweep(net, directory, first, last):
    cases = list(matched_positions(directory, first, last))
    if not cases:
        raise ValueError("在所选轮次未找到可比较的完整镜像局")
    positions, outcomes = zip(*cases)
    plans = {f"n{n}": (n, {}) for n in (16, 32, 48, 64)}
    plans.update(chance=(16, dict(paired_chance=True)), inner=(16, dict(paired_inner=True)),
                 both=(16, dict(paired_chance=True, paired_inner=True)),
                 half=(16, dict(review_pairs=2)), none=(16, dict(review_pairs=0)))
    results = {}
    for label, (budget, options) in plans.items():
        results[label] = [search(net, positions, True, budget, scenario, inner, **options)
                          for scenario, inner in ((2205, 17405), (5267, 68117))]
        print(json.dumps(dict(finished=label, roots=len(cases))), flush=True)
    shared = [set.intersection(*(set(estimates(row)) for row in same))
              for same in zip(*(run for pair in results.values() for run in pair), strict=True)]
    print(json.dumps(dict(pairs=len(cases) // 2, command_pairs=sum(len(s) * (len(s) - 1) // 2 for s in shared))))
    reference = seed_losses(results["n16"], outcomes)
    for label, rows in results.items():
        print(json.dumps(dict(plan=label, **quality(rows, outcomes, shared, reference)), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--noise", action="store_true", help="对照两档模拟数及独立内部竞赛流")
    mode.add_argument("--sweep", type=int, nargs=2, metavar=("FIRST", "LAST"),
                      help="从完整镜像局取成对公开根，比较模拟预算与单位推理成本")
    args = parser.parse_args()
    if args.sweep and not 1 <= args.sweep[0] <= args.sweep[1]:
        parser.error("轮号区间需从正数起且不逆序")
    torch.set_num_threads(1)
    net = load(args.directory / "checkpoint.pt", "cuda")
    if args.sweep:
        return sweep(net, args.directory, *args.sweep)
    positions = list(openings(args.directory)) + controls()
    baseline = {}
    for deep in (False, True):
        for n in ((16, 64) if args.noise else (16,)):
            rows = search(net, positions, deep, n)
            baseline[deep, n] = rows
            cmds = [r["command"] for r in rows]
            out = dict(deep=deep, simulations=n, paid=len(rows) - 18,
                       stop=sum(c["type"] == "end" for c in cmds[:-18]),
                       reviews=sum(bool(r.get("review")) for r in rows),
                       safe_stop=sum(c["type"] == "end" for c in cmds[-18:-12]),
                       plain=sum(c.get("charge") is False for c in cmds[-12:-6]),
                       rush=sum(c.get("charge") is True for c in cmds[-6:]))
            if args.noise:
                chance = search(net, positions, deep, n, scenario=5267)
                a, b = (search(net, positions, deep, n, inner=seed) for seed in (17405, 68117))
                for name, section in (("original", slice(None, -18)), ("controls", slice(-18, None))):
                    stats = dict(chance=compare(rows[section], chance[section]),
                                 inner=compare(a[section], b[section]))
                    if deep:
                        stats["depth"] = compare(rows[section], baseline[False, n][section])
                    if n == 64:
                        stats["budget"] = compare(rows[section], baseline[deep, 16][section])
                    out[name] = stats
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
