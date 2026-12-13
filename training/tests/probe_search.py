"""离线复查冲锋后的停手、三类公开反例和同一动作的 Q 差波动。"""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median
import time

import numpy as np
import torch

from training.haojie.evaluation import FrozenNetworks, load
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


def search(net, positions, deep, simulations, scenario=2205, inner=None):
    cfg = Config(workers=6, games_per_worker=(len(positions) + 5) // 6, temperature=0,
                 simulations=simulations, slow_search_fraction=1, deep_fraction=float(deep),
                 critical_multiplier=1, max_commands=1, warmup=0, device=str(next(net.parameters()).device))
    runner = FrozenNetworks(cfg, [net])
    results = {}
    deadline = time.monotonic() + 300
    with NativePool(cfg, audit=True) as pool:
        if inner is not None and not pool.control("status").get("search_probe"):
            raise RuntimeError("内部 Gumbel 分流需要用 --features search-probe 构建诊断库")
        for i, view in enumerate(positions):
            game = dict(id=i, opponent="self", endgame=True, actor_version=0,
                        learner=view["active"], seed=2205 + i)
            if inner is not None:
                game["inner_rng"] = rng_transport(np.random.default_rng(inner + i).bit_generator.state, True)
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
                a = rec["audit"]
                results[rec["lane"]] = rec["command"], a["edges"], bool(a.get("review"))
            pool.ack_records([r["lane"] for r in records])
    return [results[i] for i in range(len(positions))]


def gaps(edges):
    def q(e):
        return e["total"] / e["visits"]

    ref = next(e for e in edges if e["command"]["type"] == "end" or e["command"].get("charge") is False)
    return {json.dumps(e["command"], sort_keys=True): q(e) - q(ref) for e in edges if e is not ref}


def compare(left, right):
    pairs = []
    for (_, a, _), (_, b, _) in zip(left, right, strict=True):
        x, y = gaps(a), gaps(b)
        pairs.extend((x[k], y[k]) for k in x.keys() & y.keys())
    if not pairs:
        return None
    return dict(shared=len(pairs), median_abs_change=median(abs(x - y) for x, y in pairs),
                mean_abs_change=mean(abs(x - y) for x, y in pairs),
                sign_flip=mean(x * y < 0 for x, y in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--noise", action="store_true", help="对照两档模拟数及独立内部竞赛流")
    args = parser.parse_args()
    torch.set_num_threads(1)
    positions = list(openings(args.directory)) + controls()
    net = load(args.directory / "checkpoint.pt", "cuda")
    baseline = {}
    for deep in (False, True):
        for n in ((16, 64) if args.noise else (16,)):
            rows = search(net, positions, deep, n)
            baseline[deep, n] = rows
            cmds = [cmd for cmd, _, _ in rows]
            out = dict(deep=deep, simulations=n, paid=len(rows) - 18,
                       stop=sum(c["type"] == "end" for c in cmds[:-18]),
                       reviews=sum(r for _, _, r in rows),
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
