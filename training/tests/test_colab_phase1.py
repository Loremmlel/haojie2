"""Colab 阶段 1 高并发、无压缩回放、窗口化对手池与启动器单测。"""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from training.haojie.model import ModelConfig, Network
from training.haojie.native import ACTION_FEATURES, RELATION_WIDTH
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import InferenceWaves
from training.haojie.runtime.opponents import Opponents
from training.haojie.runtime.storage import GameBuffer, Replay, unpack_state
from training.haojie.web.settings import validate

REPO_ROOT = Path(__file__).resolve().parents[2]
_LAUNCH_SPEC = importlib.util.spec_from_file_location(
    "colab_launch", REPO_ROOT / "training" / "colab" / "launch.py"
)
colab_launch = importlib.util.module_from_spec(_LAUNCH_SPEC)
sys.modules["colab_launch"] = colab_launch
_LAUNCH_SPEC.loader.exec_module(colab_launch)


def _sample_bundle(n=4, m=2):
    rng = np.random.default_rng(7)
    return (
        rng.normal(size=(n, 128)).astype(np.float32),
        rng.normal(size=(m, 128)).astype(np.float32),
        np.zeros(m, dtype=np.int32),
        rng.normal(size=(n, n, RELATION_WIDTH)).astype(np.float32),
        np.zeros((n, 3), dtype=np.int32),
        np.zeros((m, 3), dtype=np.int32),
    )


class Phase1ColabTests(unittest.TestCase):
    def test_uncompressed_game_buffer_matches_compressed_bit_for_bit(self):
        bundle = _sample_bundle(6, 3)
        decisions = [
            (
                (
                    np.zeros((2, ACTION_FEATURES), dtype=np.float32),
                    np.zeros((2, 22), dtype=np.int32),
                    np.empty((0, 4), dtype=np.int32),
                ),
                np.array([0.6, 0.4], dtype=np.float32),
                1.0,
            )
        ]
        game = {"id": 1, "learner": 1, "seed": 42}
        compressed = GameBuffer(game, compress=True)
        raw = GameBuffer(game, compress=False)
        for buf in (compressed, raw):
            buf.sample(bundle, decisions, 1, 0, version=1, slow=True)
            buf.transition({"ply": 1, "metrics": [0.0, 0.0, 0.0, 0.0], "winner": 1})
        c_chunk = compressed.flush()["chunks"][0]
        r_chunk = raw.flush()["chunks"][0]
        self.assertEqual(c_chunk["states"].dtype, np.uint8)
        self.assertEqual(r_chunk["states"].dtype, np.uint16)
        for a, b in zip(unpack_state(c_chunk, 0), unpack_state(r_chunk, 0), strict=True):
            np.testing.assert_array_equal(a, b)
        # Replay 内存记账对无压缩块正常工作。
        replay = Replay(capacity=8, max_bytes=32 * 1024**2)
        replay.add(raw.data)
        self.assertGreater(replay.bytes, 0)

    def test_windowed_opponents_concentrates_versions_and_rotates(self):
        pool = Opponents([{"version": i * 100, "games": i, "wins": 0, "matches": 0} for i in range(1, 25)])
        rng = np.random.default_rng(123)
        first_round = [pool.choose_windowed(rng, window=4, rotate_games=20) for _ in range(20)]
        self.assertLessEqual(len(set(first_round)), 4)
        second_round = [pool.choose_windowed(rng, window=4, rotate_games=20) for _ in range(20)]
        self.assertLessEqual(len(set(second_round)), 4)
        # 窗口轮换后应抽取到新的版本集合。
        self.assertNotEqual(set(first_round), set(second_round))

    def test_evaluate_values_matches_evaluate_outputs(self):
        net = Network(ModelConfig(width=32, layers=2, heads=4), dtype=torch.float32).eval()
        n, m = 4, 2
        inputs = (
            torch.zeros((2, n, 128)),
            torch.ones((2, n), dtype=torch.bool),
            torch.zeros((2, m, 128)),
            torch.ones((2, m), dtype=torch.bool),
            torch.zeros((2, m), dtype=torch.long),
            torch.zeros((2, n, 3), dtype=torch.long),
            torch.zeros((2, m, 3), dtype=torch.long),
            torch.zeros((2, n, n, RELATION_WIDTH)),
        )
        with torch.inference_mode():
            _, val_full, wdl_full = net.evaluate(*inputs)
            val_fast, wdl_fast = net.evaluate_values(*inputs)
        torch.testing.assert_close(val_fast, val_full)
        torch.testing.assert_close(wdl_fast, wdl_full)

    def test_multi_slot_inference_waves_and_native_pool(self):
        cfg = Config(device="cpu", workers=1, games_per_worker=1, wave_slots=4, record_window=6)
        cfg.validate()
        packed = PackedInputs(torch.device("cpu"), capacity=8, slots=4)
        self.assertEqual(len(packed.host), 4)
        self.assertEqual(len(packed.views), 4)
        pool = NativePool(cfg, record_window=6, wave_slots=4)
        try:
            status = pool.status()
            self.assertEqual(status["wave_slots"], 4)
        finally:
            pool.close()

        # 验证 InferenceWaves 能同时推进 4 个在途槽。
        slots_seen = []
        class FakeEvent:
            def __init__(self):
                self.done = False
            def query(self):
                return self.done
            def synchronize(self):
                self.done = True
        class FakeBatch:
            def __init__(self, slot):
                self.slot = slot
                self.count = 1
                self.desc = SimpleNamespace(version=1, n=4, m=0)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        class FakeProfile:
            def stage(self, _):
                from contextlib import nullcontext
                return nullcontext()
        fake_ex = SimpleNamespace(
            config=cfg,
            published=1,
            profile=FakeProfile(),
            stats={"overlapped_waves": 0},
            bind=lambda b: None,
            infer=lambda b, asynchronous=True: (FakeEvent(), lambda: None),
        )
        class FakePool:
            def take_requests(self, max_b, wait_ms, **kw):
                slots_seen.append(kw["slot"])
                return FakeBatch(kw["slot"])
        waves = InferenceWaves(fake_ex, FakePool(), slots=4)
        for _ in range(4):
            waves.step(0)
        self.assertEqual(slots_seen, [0, 1, 2, 3])
        self.assertEqual(len(waves.pending), 4)
        waves.drain()
        self.assertEqual(len(waves.pending), 0)

    def test_settings_allows_high_concurrency_up_to_2048(self):
        cfg = validate({"workers": 32, "games_per_worker": 32, "wave_slots": 4, "opponent_window": 4})
        self.assertEqual(cfg["workers"] * cfg["games_per_worker"], 1024)
        cfg2 = validate({"workers": 64, "games_per_worker": 32})
        self.assertEqual(cfg2["workers"] * cfg2["games_per_worker"], 2048)

    def test_colab_launch_profile_detection_and_drive_mirror(self):
        t4 = colab_launch.HardwareInfo("Tesla T4", 15.0, False, 2, 12.7)
        with self.assertRaisesRegex(RuntimeError, "BF16"):
            colab_launch.select_profile(t4)

        l4 = colab_launch.HardwareInfo("NVIDIA L4", 22.5, True, 12, 53.0)
        name, args = colab_launch.select_profile(l4)
        self.assertEqual(name, "l4")
        self.assertEqual(args["workers"], 8)
        self.assertEqual(args["games_per_worker"], 28)
        self.assertEqual(args["inference_batch"], 128)
        self.assertEqual(args["wave_slots"], 2)
        self.assertEqual(args["replay_compress"], 0)
        self.assertEqual(args["opponent_window"], 4)

        g4 = colab_launch.HardwareInfo(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, True, 48, 176.9
        )
        name, args = colab_launch.select_profile(g4)
        self.assertEqual(name, "g4")
        self.assertEqual(args["workers"], 40)
        self.assertEqual(args["inference_batch"], 256)
        self.assertEqual(args["wave_slots"], 4)
        self.assertEqual(args["record_window"], 8)
        self.assertEqual(args["weights_cache_mib"], 16384)
        self.assertEqual(args["replay_compress"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            backup = Path(tmp) / "backup"
            (work / "models").mkdir(parents=True)
            (work / "models" / "model-00000128.pt").write_bytes(b"weights-128")
            (work / "status.json").write_text('{"updates":128}', encoding="utf-8")
            (work / "checkpoint.pt").write_bytes(b"ckpt-v1")

            mirror = colab_launch.DriveBackupMirror(work, backup)
            self.assertTrue(mirror.sync_once())
            self.assertEqual((backup / "checkpoint.pt").read_bytes(), b"ckpt-v1")
            self.assertEqual(
                (backup / "models" / "model-00000128.pt").read_bytes(), b"weights-128"
            )
            # 无新变化时不重复拷贝。
            self.assertFalse(mirror.sync_once())

            # 模拟新容器恢复。
            fresh = Path(tmp) / "fresh"
            self.assertTrue(colab_launch.DriveBackupMirror.restore(backup, fresh))
            self.assertEqual((fresh / "checkpoint.pt").read_bytes(), b"ckpt-v1")
            self.assertEqual(
                (fresh / "models" / "model-00000128.pt").read_bytes(), b"weights-128"
            )


if __name__ == "__main__":
    unittest.main()
