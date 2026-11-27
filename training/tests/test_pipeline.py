"""通过原生池的真实边界检验搜索的隔离、可复现性与恢复。"""

import copy
import io
import tempfile
import threading
from pathlib import Path
from unittest.mock import Mock, patch
import torch
from training.haojie.model import Network, ModelConfig
from training.haojie.runtime.trainer import Trainer
import time
import unittest

import numpy as np

from training.haojie.native import Environment
from training.haojie.native_pool import NativePool
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.tests.helpers import equal_tree


def feedback(req):
    if req.op == "decode":
        return (np.arange(len(req.arrays[0]), dtype=np.float32) % 7 - 3) / 16
    return (
        np.array([0.125, 0, 0, 0, 0], np.float32)
        if req.op == "encode"
        else np.array([0.375], np.float32)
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
    config = Config(workers=1, games_per_worker=1, simulations=4, depth=2)
    game = dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200)

    def test_read_controls_leave_waves_running_and_release_waits_for_callbacks(self):
        pool, ex, waves = Mock(), Mock(), Mock()
        local = Local(pool)
        for op in ("stats", "evaluation", "archive"):
            future = local.submit(op, version=4)
            local.execute_one(ex, waves)
            future.result()
        waves.drain.assert_not_called()
        order = []
        waves.drain.side_effect = lambda: order.append("回调完成")
        ex.release.side_effect = lambda owner: order.append(owner)
        future = local.submit("release", lanes=[3])
        local.execute_one(ex, waves)
        future.result()
        self.assertEqual(order, ["回调完成", (0, 3)])
        self.assertEqual(pool.wake.call_count, 4)

    def test_forced_opening_keeps_root_sample_without_search_visits(self):
        with NativePool(self.config, audit=True) as pool:
            pool.assign(0, self.game)
            record = command(pool)
        self.assertEqual(record["command"], {"type": "summon", "ultimate": False})
        self.assertEqual(record["audit"]["visits"], 0)
        self.assertEqual(record["audit"]["max_depth"], 0)
        self.assertEqual(record["sample"]["version"], 17)
        self.assertEqual(record["sample"]["decisions"], [])

    def test_public_search_ignores_hidden_rng_and_labels_have_full_support(self):
        with Environment(713) as env:
            # 走过强制召唤与开局，选择有真实分岔的根来核对预算和训练目标。
            for move in [
                {"type": "summon", "ultimate": False},
                {"type": "summon", "ultimate": False},
                {"type": "begin"},
            ]:
                self.assertFalse(env.call("apply", command=move).get("rejected"))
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
        self.assertTrue(a["sample"]["decisions"])
        for _, p, weight in a["sample"]["decisions"]:
            self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
            self.assertTrue((p > 0).all() and weight > 0)

    def test_pause_at_neural_request_recomputes_original_root(self):
        with NativePool(self.config, audit=True) as pool:
            pool.assign(0, self.game)
            for _ in range(3):
                self.assertEqual(command(pool)["audit"]["visits"], 0)
            with pool.take_requests(1, wait_ms=1000) as root:
                self.assertEqual(root.requests[0].op, "encode")
                root.reply([feedback(root.requests[0])], [17])
            batch = pool.take_requests(1, wait_ms=1000)
            self.assertIsNotNone(batch)
            self.assertEqual(batch.requests[0].op, "decode")
            pool.pause()
            with batch:
                batch.reply([feedback(r) for r in batch.requests], [17])
            deadline = time.monotonic() + 5
            while not pool.barrier()["ready"] and time.monotonic() < deadline:
                time.sleep(0.001)
            lane = pool.snapshot()[0]
            pool.resume()
            expected = command(pool)
            self.assertEqual(expected["audit"]["visits"], 4)
        with NativePool(self.config, audit=True) as pool:
            pool.assign(0, lane["game"], lane)
            actual = command(pool)
        equal_tree(actual["audit"], expected["audit"])
        equal_tree(actual["sample"], expected["sample"])
        self.assertEqual(actual["command"], expected["command"])

    def test_two_waves_own_independent_buffers(self):
        cfg = Config(workers=2, games_per_worker=1, simulations=2)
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

    def test_collection_continues_during_checkpoint_write_and_stop_saves_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(
                device="cpu",
                workers=1,
                games_per_worker=1,
                simulations=1,
                save_seconds=0.1,
                seconds=15,
                chunk_commands=1,
                evaluation_seconds=0,
            )
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(ModelConfig(16, 1, 4, 2)).state_dict(),
            )
            writing, release = threading.Event(), threading.Event()
            progress = []
            writes = []
            original = trainer.write_checkpoint

            def slow_write(payload):
                writes.append(payload["stats"]["commands"])
                if len(writes) == 1:
                    writing.set()
                    if not release.wait(15):
                        raise TimeoutError("测试没有释放检查点写入")
                return original(payload)

            def observe_progress():
                try:
                    if writing.wait(10):
                        before = trainer.stats["commands"]
                        deadline = time.monotonic() + 8
                        while (
                            trainer.stats["commands"] < before + 8
                            and time.monotonic() < deadline
                        ):
                            time.sleep(0.01)
                        progress.extend([before, trainer.stats["commands"]])
                finally:
                    trainer.stop_requested = True
                    release.set()

            observer = threading.Thread(target=observe_progress)
            observer.start()
            try:
                with patch.object(trainer, "write_checkpoint", side_effect=slow_write):
                    trainer.run()
            finally:
                release.set()
                observer.join()
            self.assertEqual(len(progress), 2)
            self.assertGreaterEqual(progress[1] - progress[0], 8)
            self.assertEqual(len(writes), 2)
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], trainer.stats["commands"])
            self.assertGreater(writes[1], writes[0])

    def test_background_checkpoint_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="训练-") as directory:
            config = Config(
                device="cpu",
                workers=1,
                games_per_worker=1,
                simulations=1,
                save_seconds=0.1,
                seconds=10,
                chunk_commands=1,
                evaluation_seconds=0,
            )
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(ModelConfig(16, 1, 4, 2)).state_dict(),
            )
            path = Path(directory) / "checkpoint.pt"
            config.updates = 1
            trainer.run()
            original = torch.load(path, weights_only=False)["stats"]["commands"]
            config.updates = 0
            trainer = Trainer(directory, config, resume=True)
            # Windows 非 UTF-8 终端也要完整输出中文路径和错误，不能中断故障落盘。
            with (
                io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as output,
                patch("sys.stdout", output),
                patch.object(
                    trainer, "write_checkpoint", side_effect=OSError("保存失败")
                ),
            ):
                with self.assertRaisesRegex(OSError, "保存失败"):
                    trainer.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], original)
            self.assertTrue((Path(directory) / "failed-native.json").is_file())
