"""通过原生池的真实边界检验搜索的隔离、可复现性与恢复。"""

import copy
import time
import unittest

import numpy as np

from training.haojie.native import Environment
from training.haojie.native_pool import NativePool
from training.haojie.runtime.config import Config
from training.tests.helpers import equal_tree


def feedback(req):
    if req.op == "decode":
        return (np.arange(len(req.arrays[0]), dtype=np.float32) % 7 - 3) / 16
    return (
        np.array([0.125, 0, 0, 0, 0], np.float32)
        if req.op == "encode"
        else np.array([0.125], np.float32)
    )


def command(pool):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        batch = pool.take_requests(16, wait_ms=1)
        if batch:
            with batch:
                batch.reply(
                    [feedback(r) for r in batch.requests], [17] * len(batch.requests)
                )
        records = pool.take_records()
        if records:
            pool.ack_records([r["lane"] for r in records])
            return records[0]
    raise TimeoutError("原生搜索未及时提交")


class PipelineTests(unittest.TestCase):
    config = Config(
        workers=1, games_per_worker=1, simulations=4, fast_simulations=4, depth=2
    )
    game = dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200)

    def test_public_search_ignores_hidden_rng_and_labels_have_full_support(self):
        with Environment(713) as env:
            snap = env.call("snapshot")
            self.assertFalse(
                set(env.call("observe")) & {"seed", "rng", "events", "log"}
            )

        def run(snapshot):
            with NativePool(self.config, audit=True) as pool:
                game = dict(self.game)
                rng = np.random.default_rng(13).bit_generator.state
                pool.assign(0, game, {"environment": snapshot, "rng": rng})
                return command(pool)

        a = run(snap)
        other = copy.deepcopy(snap)
        other["state"].update(seed=891, rng=9871)
        b = run(other)
        equal_tree(a["audit"], b["audit"])
        self.assertEqual(a["command"], b["command"])
        self.assertEqual(a["audit"]["visits"], 4)
        self.assertGreater(a["audit"]["boundaries"] + a["audit"]["cutoffs"], 0)
        for _, p, weight in a["sample"]["decisions"]:
            self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
            self.assertTrue((p > 0).all() and weight > 0)

    def test_pause_at_neural_request_recomputes_original_root(self):
        with NativePool(self.config, audit=True) as pool:
            pool.assign(0, self.game)
            command(pool)
            batch = pool.take_requests(1, wait_ms=1000)
            self.assertIsNotNone(batch)
            pool.pause()
            with batch:
                batch.reply([feedback(r) for r in batch.requests], [17])
            deadline = time.monotonic() + 5
            while not pool.barrier()["ready"] and time.monotonic() < deadline:
                time.sleep(0.001)
            lane = pool.snapshot()[0]
            pool.resume()
            expected = command(pool)
        with NativePool(self.config, audit=True) as pool:
            pool.assign(0, lane["game"], lane)
            actual = command(pool)
        equal_tree(actual["audit"], expected["audit"])
        equal_tree(actual["sample"], expected["sample"])
        self.assertEqual(actual["command"], expected["command"])

    def test_two_waves_own_independent_buffers(self):
        cfg = Config(workers=2, games_per_worker=1, simulations=2, fast_simulations=2)
        with NativePool(cfg) as pool:
            for lane in range(2):
                pool.assign(lane, dict(self.game, id=lane))
            first = pool.take_requests(1, wait_ms=1000, slot=0)
            with first:
                copied = first.requests[0].arrays[0].copy()
                second = pool.take_requests(1, wait_ms=1000, slot=1)
                with second:
                    second.reply([feedback(second.requests[0])], [17])
                np.testing.assert_array_equal(first.requests[0].arrays[0], copied)
                first.reply([feedback(first.requests[0])], [17])
