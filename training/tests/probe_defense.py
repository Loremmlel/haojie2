"""冻结网络的普通局阻挡回归。仅复盘裁判读取原局种子，搜索只接收公开观察。"""

import argparse
import copy
import gzip
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from training.haojie.evaluation import FrozenNetworks, load
from training.haojie.model import collate_states, collate_options
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool
from training.haojie.runtime.config import Config
from training.tests.probe_search import controls


def public_board(side, cards, pieces, hp=10):
    # 通过裁判建立不同牌的完整随从模板，测试摆位只改变公开状态。
    with Environment(31) as env:
        snap = env.call("snapshot")
        snap["state"].update(phase="play", summonSlots=0)
        pieces_out = []
        for owner, kind, x, y, extra in pieces:
            snap["state"]["hands"]["1"] = [dict(id="temp", kind=kind)]
            env.call("restore", snapshot=snap)
            result = env.call("apply", command=dict(type="deploy", cardId="temp", x=2, y=3))
            assert not result.get("rejected")
            u = env.call("observe")["units"][0]
            u.update(id=f"u{len(pieces_out)}", owner=owner, x=x,
                     y=y if side == 1 else 14 - y, born=1, deployedAt=2)
            u.update(extra)
            pieces_out.append(u)
        start = snap["state"]
        start.update(active=side, ply=20 + side, turns={"1": 11, "2": 9 + side},
                     serial=611, units=pieces_out, hands={"1": [], "2": []},
                     bases={"1": 260, "2": 260})
        start["hands"][str(side)] = [dict(id=f"c{j}", kind=k, summonedPly=start["ply"],
                                          drawnAt=11, summonPool="normal") for j, k in enumerate(cards)]
        start["bases"][str(side)] = hp
        env.call("restore", snapshot=snap)
        return env.call("observe")


def blocking_cases():
    for mode in ("alone", "stun", "freeze", "range"):
        for side in (1, 2):
            for left in (True, False):
                units = []
                for west in (True, False):
                    threat = left == west
                    if not threat and mode == "alone":
                        continue
                    extra = {}
                    if not threat and mode in ("stun", "freeze"):
                        extra["effects"] = [{"type": mode, "owner": side, "from": 20 + side, "until": 22 + side}]
                    x = (1 if west else 9) if mode == "range" else (3 if west else 7)
                    kind = (9 if threat else 15) if mode == "range" else 2
                    units.append((3 - side, kind, x, 1, extra))
                xs = range(2, 5) if mode == "range" else [4]
                yield public_board(side, [15], units), {
                    (x if left else 10 - x, 1 if side == 1 else 13) for x in xs
                }


def siphon_cases():
    for kind in (2, 15):
        for x in (4, 6):
            for side in (1, 2):
                b = public_board(side, [], [(side, kind, x, 3, {}), (3 - side, "u14", 5, 6, {})], 20)
                b["bases"][str(3 - side)] = 150
                b["siphons"] = [dict(id="ls", sourceId="u1", owner=3-side,
                                      fromId=f"base-{side}", toId="u1")]
                yield b, (5, 3 if side == 1 else 11)


def easy_case():
    # easy-pair1-p1 第 254 步的最小场景。第二发来自 (5,5)，(5,4) 已有同阵营单位。
    return public_board(1, [14, 20], [(2, 11, 6, 4, {"hp": 20}),
                                      (2, 6, 5, 5, {"hp": 15}), (2, 4, 5, 4, {})], 25)


def at(c):
    return c.get("x"), c.get("y")


def trace(net, views, *, temperature=0., deep=True, value_temperature=Config.value_temperature):
    cfg = Config(workers=4, games_per_worker=8, temperature=temperature, simulations=16,
                 value_temperature=value_temperature,
                 slow_search_fraction=1, deep_fraction=float(deep), critical_multiplier=1,
                 max_commands=1, warmup=0, device=str(next(net.parameters()).device))
    runner = FrozenNetworks(cfg, [net])
    results = {}
    todo = iter(enumerate(views))
    deadline = time.monotonic() + 300
    with NativePool(cfg, audit=True) as pool:
        def assign(lane):
            i, view = next(todo, (None, None))
            if i is not None:
                pool.assign(lane, dict(id=i, opponent="self", endgame=True, actor_version=0,
                                       learner=view["active"], seed=777+i), opening=view)
        for lane in range(min(len(views), 32)):
            assign(lane)
        while len(results) < len(views):
            if time.monotonic() > deadline:
                raise TimeoutError("防守探针超时")
            batch = pool.take_requests(32, published=0)
            if batch:
                with batch:
                    runner.infer(batch)
            records = pool.take_records()
            pool.ack_records([r["lane"] for r in records])
            for r in records:
                results[r["game"]["id"]] = r
                assign(r["lane"])
    return [results[i] for i in range(len(views))]


def reachable(env, position, side, attacks):
    info, bundle = env.encode(position)
    units = env.call("observe", id=position)["units"]
    target = 1 if info["actor"] == side else 2
    return {u["id"] for i, u in enumerate(units, 3)
            if u["id"] in attacks and u["owner"] != side and bundle[0][i, 2] != 0
            and bundle[0][i, 48] > 0 and bundle[3][i, target, 4] > 0.5}


def landings(env, view, c):
    side = str(view["active"])
    source = 3 + len(view["units"]) + next(
        i for i, h in enumerate(view["hands"][side]) if h["id"] == c["cardId"])
    root, options = env.decode(0)
    path = root["next"][int(np.flatnonzero(options[1][:, 7] == source)[0])]
    modes, options = env.decode(0, path)
    for j, path in enumerate(modes["next"]):
        if options[1][j, 0] == 5 and bool(options[0][j, 0]) == bool(c.get("charge")):
            _, points = env.decode(0, path)
            return np.rint(points[0][:, 2:4] * 13).astype(int)
    raise ValueError("找不到原棋谱的部署模式")


def real_cases(folder):
    # 只在离线验收中用下一回合的实际攻击作筛选，不把攻击者或答案交给搜索。
    for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines():
        game = json.loads(line)
        side = game["learner"]
        with gzip.open(folder / game["replay"], "rt", encoding="utf-8") as stream:
            moves = list(map(json.loads, stream))
        shots = defaultdict(set)
        for m in moves:
            c = m["command"]
            if "search" not in m and c["type"] == "attack" and c.get("targetId") == f"base-{side}":
                shots[int(m["after"]["ply"])-1].add(c["unitId"])
        with Environment(game["seed"]) as env, Environment(311) as sim:
            snap = sim.call("snapshot")
            for m in moves:
                c = m["command"]
                if "search" in m and c["type"] == "deploy":
                    view = env.call("observe")
                    targets = reachable(env, 0, side, shots[view["ply"]])
                    if targets and not view["pending"]:
                        sim.call("restore", snapshot=dict(snap, state={**snap["state"], **view}))
                        good = set()
                        for x, y in landings(sim, view, c):
                            cmd = dict(c, x=int(x), y=int(y))
                            r = sim.call("sample-command", command=cmd, seed=670903)
                            if targets - reachable(sim, r["id"], side, targets):
                                good.add((x, y))
                        if good:
                            yield view, c, good, game["replay"], m["step"], targets
                info = env.call("apply", command=c)
                if info.get("rejected") or any(info[k] != m["after"][k] for k in ("actor", "ply", "winner")):
                    raise ValueError("复盘结果分叉")


def blocks_with_other_card(view, targets, candidates):
    side = view["active"]
    with Environment(311) as sim:
        snap = sim.call("snapshot")
        sim.call("restore", snapshot=dict(snap, state={**snap["state"], **view}))
        for cmd in candidates:
            if cmd["type"] != "deploy":
                continue
            r = sim.call("sample-command", command=cmd, seed=670903)
            if not r.get("rejected") and targets - reachable(sim, r["id"], side, targets):
                return cmd
    return None


def mode_probe(net):
    """用成对相反标签测试可表达性。只更新私有副本的旁路，测试标签不进入回放。"""
    branch = copy.deepcopy(net).cpu().eval().requires_grad_(False)
    states, options, labels, learn = [], [], [], []
    with Environment(91) as env:
        snap = env.call("snapshot")
        for kind in (1, 2, 3, 6, 7, 9, 11, 15):
            for side in (1, 2):
                view = public_board(side, [1], [(3 - side, kind, 5, 7, {})], 120)
                env.call("restore", snapshot=dict(snap, state={**snap["state"], **view}))
                root, row = env.decode(0)
                choice = root["next"][int(np.flatnonzero(row[1][:, 7] == 4)[0])]
                modes, row = env.decode(0, choice)
                for y in (2, 3, 4):
                    for rush in (0, 1):
                        j = int(np.flatnonzero((row[1][:, 0] == 5) & (row[0][:, 0] == rush))[0])
                        _, (f, ids, path) = env.decode(0, modes["next"][j])
                        xy = np.rint(f[:, 2:4] * 13).astype(int).tolist()
                        pair = [xy.index([x, y if side == 1 else 14-y]) for x in (2, 8)]
                        options.append((f[pair], ids[pair], path))
                        states.append(env.encode()[1])
                        labels.append(rush)
                        learn.append(kind not in (9, 1))
    ctx = tuple(x.float() for x in branch.evaluate(*collate_states(states, "cpu"))[0])
    inputs = tuple(x.float() if x.dtype == torch.bfloat16 else x for x in collate_options(options, "cpu"))
    branch.float().local_policy.requires_grad_(True)
    train, target = torch.tensor(learn), torch.tensor(labels)
    def scores():
        return branch.decode(ctx, *inputs)[:, :2]
    @torch.no_grad()
    def held():
        ok = scores()[~train].argmax(1) == target[~train]
        return int(ok.reshape(-1, 2).all(1).sum())
    before = held()
    opt = torch.optim.Adam(branch.local_policy.parameters(), lr=0.03)
    for _ in range(120):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(scores()[train], target[train]).backward()
        opt.step()
    after = held()
    with torch.no_grad():
        branch.local_policy.modes.zero_()
    print("留出普通/冲锋反向排序，迁移、拟合、撤掉模式", before, after, held(), "/ 12", flush=True)
    assert after >= 11


def check(net, folder):
    blocks, links = list(blocking_cases()), list(siphon_cases())
    cases = list(real_cases(folder)) if folder else []
    views = [v[0] for v in blocks + links] + controls() + [v[0] for v in cases]
    rows = trace(net, views)
    def candidates(r):
        return [e["command"] for e in r["audit"]["edges"]]
    recall = sum(any(at(c) in good for c in candidates(r))
                 for r, (_, good) in zip(rows[:16], blocks, strict=True))
    def saved(group):
        return sum(at(r["command"]) == p for r, (_, p) in zip(group, links, strict=True))
    print("挡路召回", recall, "/ 16，虹吸深搜", saved(rows[16:24]), "/ 8", flush=True)
    for tier, group in (("深搜", rows[24:42]), ("局部", trace(net, controls(), deep=False))):
        for i, label in enumerate(("停手", "普通", "冲锋")):
            subset = group[i*6:i*6+6]
            def matches(c):
                return c["type"] == "end" if i == 0 else c.get("charge") == (i == 2)
            admitted = sum(any(matches(c) for c in candidates(r)) for r in subset)
            correct = sum(matches(r["command"]) for r in subset)
            print(tier, label, "入围", admitted, "选中", correct, "/ 6", flush=True)
            assert admitted == 6
    exact = covered = 0
    easy = []
    for r, (view, original, good, game, step, targets) in zip(rows[42:], cases, strict=True):
        hit = any(c["type"] == "deploy" and c.get("cardId") == original["cardId"]
                  and bool(c.get("charge")) == bool(original.get("charge"))
                  and at(c) in good for c in candidates(r))
        exact += hit
        alternate = None if hit else blocks_with_other_card(view, targets, candidates(r))
        covered += hit or alternate is not None
        if not hit:
            print("同牌未召回", game, step, original, "其他可挡候选", alternate, flush=True)
        if game == "easy-pair1-p1.jsonl.gz" and step in (254, 255):
            easy.append((step, hit, at(r["command"])))
    print("实战阻挡", covered, "同牌同模式", exact, "/", len(cases), "easy-pair1-p1", easy, flush=True)
    noisy = trace(net, [v[0] for v in blocks + links], temperature=1., deep=False)
    training = sum(any(at(c) in good for c in candidates(r))
                   for r, (_, good) in zip(noisy[:16], blocks, strict=True))
    print("训练温度局部召回", training, "/ 16，虹吸", saved(noisy[16:]), "/ 8", flush=True)
    assert recall >= 15 and training >= 15 and saved(noisy[16:]) == saved(rows[16:24]) == 8
    if folder:
        assert len(cases) == covered == 93 and exact >= 92 and len(easy) == 2 and all(v for _, v, _ in easy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--round", type=Path, help="第六轮评测目录")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    network = load(args.weights, args.device)
    mode_probe(network)
    check(network, args.round)
