"""长射程穿透攻击回归。隔离子进程，旧实现回退时也不会吃光宿主内存。"""

import multiprocessing
import time
import unittest
from unittest.mock import patch

import numpy as np
import psutil

from training.haojie.native import Environment, FrozenHead
from training.haojie.native_pool import NativePool


def charged_formless(env):
    def play(kind, **fields):
        result = env.call("apply", command=dict(type=kind, **fields))
        assert not result.get("rejected"), (kind, fields, result)

    snap = env.call("snapshot")
    state = snap["state"]
    state.update(phase="play", summonSlots=0)
    state["hands"]["1"] = [dict(id=f"piece{i}", kind="u23") for i in range(3)]
    env.call("restore", snapshot=snap)
    for i in range(3):
        play("deploy", cardId=f"piece{i}", x=2 + i, y=3)
    snap = env.call("snapshot")
    state = snap["state"]
    state.update(phase="synthesis", active=1, ply=31, turns={"1": 16, "2": 15},
                 summonSlots=2, bases={"1": 260, "2": 250})
    state["hands"]["1"] = [dict(id="heart", kind="u28", summonedPly=29,
                                drawnAt=15, summonPool="ultimate")]
    env.call("restore", snapshot=snap)
    play("synthesize", recipeId="formless", materialIds=[u["id"] for u in state["units"]], x=6, y=1)

    def begin():
        while env.call("observe")["phase"] != "play":
            if not env.call("apply", command=dict(type="begin")).get("rejected"):
                break
            play("summon", ultimate=False)

    begin()
    uid = env.call("observe")["units"][0]["id"]
    play("equip", cardId="heart", targetId=uid)
    # 固定种子下按实际抽牌、部署和换边推进，含第一次攻击蓄力。
    for turn, points in enumerate([[(1, 1)], [(1, 13), (2, 13)], [(2, 1), (3, 1)], [(3, 13), (1, 12)]]):
        if turn == 2:
            play("charge", unitId=uid, mode="attack")
        for x, y in points:
            view = env.call("observe")
            for card in view["hands"][str(view["active"])]:
                cmd = dict(type="deploy", cardId=card["id"], x=x, y=y, charge=False)
                if not env.call("apply", command=cmd).get("rejected"):
                    break
            else:
                raise AssertionError((turn, x, y))
        play("end")
        begin()
    view = env.call("observe")
    unit = view["units"][0]
    assert (view["ply"], len(view["units"]), unit["kind"], unit["equipment"],
            unit["readyCharge"], unit["chargeType"]) == (35, 8, "formless", ["u28"], 1, "attack")
    return view


def check_routes(env, uid):
    sources, _ = env.decode(0)
    actions, _ = env.decode(0, sources["next"][0])
    start = next(i for i in actions["next"] if env.decode(0, i)[0].get("focus") == "path")
    for row in range(2, 13):
        route = ([(6, 1)] + [(5, y) for y in range(1, row + 1)]
                 + [(6, y) for y in range(row, 14)] + [(5, 13)])
        prefix = start
        for at in route:
            meta, (_, _, points) = env.decode(0, prefix)
            children = {tuple(points[points[:, 0] == i][-1, 1:3]): j
                        for i, j in enumerate(meta["next"])}
            if at == (5, 13):
                # 第 6 列与前缀一起封死右侧，继续往右有大量自避走法却一个目标都没有。
                assert set(children) == {at}, children
            prefix = children[at]
        end, _ = env.decode(0, prefix)
        leaf, _ = env.decode(0, end["next"][0])
        command = dict(type="attack", unitId=uid, mode="damage", path=[dict(x=x, y=y) for x, y in route])
        assert leaf["leaf"] and leaf["command"] == command
        assert not env.call("sample-command", id=0, seed=789, command=command).get("rejected")


def search_position():
    with Environment(123) as env:
        view = charged_formless(env)
        check_routes(env, view["units"][0]["id"])
    head = FrozenHead(17, np.zeros(49_033, np.float32))
    config = dict(workers=1, games_per_worker=1, simulations=16, fast_simulations=4, depth=2,
                  slow_search_fraction=0, deep_fraction=0, max_commands=1, temperature=1)
    with NativePool(config) as pool:
        pool.assign(0, dict(id=5, opponent="self", learner=1, seed=81, endgame=True), opening=view)
        while True:
            batch = pool.take_requests(4, wait_ms=4, published=17)
            if batch:
                with batch:
                    reply = np.zeros(batch.shape, np.float32)
                    reply[:, 1:4] = [.48, .04, .48]
                    batch.reply(reply, head)
            records = pool.take_records()
            if records:
                pool.ack_records([r["lane"] for r in records])
                assert records[-1]["done"] and records[-1]["command"]
                return


class PathMemoryTests(unittest.TestCase):
    def test_charged_formless_path_search_is_bounded(self):
        child = multiprocessing.get_context("spawn").Process(target=search_position)
        # 排除 BLAS 线程池在导入 NumPy 时按逻辑核心数预留的内存。
        with patch.dict("os.environ", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"):
            child.start()
        try:
            proc = psutil.Process(child.pid)
            deadline = time.monotonic() + 10
            while child.is_alive():
                try:
                    info = proc.memory_info()
                except psutil.NoSuchProcess:
                    break
                self.assertLess(getattr(info, "private", info.rss), 192 << 20)
                self.assertLess(time.monotonic(), deadline)
                child.join(.02)
            child.join(1)
            self.assertEqual(child.exitcode, 0)
        finally:
            if child.is_alive():
                child.kill()
                child.join(2)
            child.close()
