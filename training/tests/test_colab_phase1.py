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

    def test_pool_records_scatter_and_compact_expand_with_wider_stride(self):
        # 校验新 pool_records（scatter_）与原 one_hot + cat 归约逐位一致。
        net = Network(ModelConfig(width=32, layers=1, heads=4), dtype=torch.bfloat16).eval()
        torch.manual_seed(17)
        b, n, m, d = 3, 12, 20, 32
        x = torch.randn((b, n, d), dtype=torch.bfloat16)
        local = torch.randn((b, m, d), dtype=torch.bfloat16)
        record_mask = torch.rand((b, m)) > 0.35
        owners = torch.randint(0, n, (b, m), dtype=torch.long)
        record_ids = torch.zeros((b, m, 3), dtype=torch.long)
        record_ids[..., 0] = torch.where(torch.rand((b, m)) > 0.5, 4, 5)
        actual = net.pool_records(x, local, record_mask, owners, record_ids)
        grave = record_ids[..., 0] == 4
        one_hot = torch.nn.functional.one_hot(owners, n).to(local.dtype)
        weights = torch.cat(
            (one_hot * (record_mask & grave)[..., None], one_hot * (record_mask & ~grave)[..., None]),
            dim=2,
        ).transpose(1, 2)
        counts = weights.float().sum(-1, keepdim=True).clamp_min_(1).sqrt_().to(x.dtype)
        expected = x + (torch.bmm(weights, local) / counts).unflatten(1, (2, n))[:, 0] + (
            torch.bmm(weights, local) / counts
        ).unflatten(1, (2, n))[:, 1]
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

        # 校验 PackedInputs.expand 在目标图桶宽度 bn > n 时直接映射稀疏边，无偏差。
        b2, n2, bn2 = 2, 8, 16
        geometry = torch.randn((b2, n2, n2, 8), dtype=torch.bfloat16)
        coords = [(0, 1, 5), (0, 7, 2), (1, 0, 0), (1, 6, 7)]
        index = torch.tensor([(bi * n2 + ri) * n2 + ci for bi, ri, ci in coords], dtype=torch.long)
        features = torch.randn((len(coords), RELATION_WIDTH - 8), dtype=torch.bfloat16)
        dummy = (None,) * 7 + (geometry, index, features)
        ref = PackedInputs.expand(dummy)[7]
        out = torch.full((b2, bn2, bn2, RELATION_WIDTH), 99.0, dtype=torch.bfloat16)
        PackedInputs.expand(dummy, out)
        torch.testing.assert_close(out[:, :n2, :n2], ref, atol=0.0, rtol=0.0)

    def test_dual_state_graph_slot_eliminates_published_frozen_pingpong(self):
        from training.haojie.runtime.inference import Inference

        class FakeSlot:
            def __init__(self, model, max_graphs=64):
                self.model = model
                self.max_graphs = max_graphs
                self.stats = None
                self.publishes = 0
                self.evals = 0
                self.keys = []

            def publish(self, model):
                self.publishes += 1

            def evaluate(self, tensors, key, *, clone_context=True):
                self.evals += 1
                self.keys.append(key)
                b, n, m = tensors[0]
                return (
                    (torch.zeros((b, n, 66)), torch.zeros((b, m, 32))),
                    torch.zeros((b,)),
                    torch.zeros((b, 3)),
                )

            def mark_consumed(self):
                pass

        class DummyModel:
            def __init__(self, cfg):
                self.config = cfg
                self._frozen_head = SimpleNamespace(version=None)

            def policy_weights(self):
                return np.zeros(1, dtype=np.float32)

        class DummyInference(Inference):
            def __init__(self):
                self.device = torch.device("cpu")
                self.config = SimpleNamespace(
                    max_graphs=256, frozen_capacity=192, inference_batch=128, wave_slots=2
                )
                self.published = 10
                self.stats = {
                    "inference_roots": 0,
                    "inference_values": 0,
                    "inference_batches": 0,
                    "inference_seconds": 0.0,
                }
                from training.haojie.profiling import Profile
                self.profile = Profile()
                self.init_inference(training=True)
                self.graphs.runtime["graph_mode"] = "cuda-graph"
                self.models = {10: DummyModel("cfg"), 8: DummyModel("cfg")}
                for ver, m in self.models.items():
                    m._frozen_head = SimpleNamespace(version=ver)
                primary = self.graphs.primary
                primary.cache = FakeSlot(self.models[10], max_graphs=256)
                primary.cache.stats = primary.stats
                primary.version = 10
                self.packed_inputs = SimpleNamespace(
                    pack=lambda batch, compact=False: ((batch.count, batch.desc.n, batch.desc.m),) + (None,) * 7
                )
                self.outputs = [None, None]

            def inference_model(self, version):
                return self.models[version]

        from unittest.mock import patch
        inf = DummyInference()
        replies = []
        with patch("training.haojie.runtime.graph_router.StateGraphs", FakeSlot):
            for ver in (10, 8, 10, 8, 10, 8):
                batch = SimpleNamespace(
                    slot=0,
                    count=16,
                    desc=SimpleNamespace(
                        version=ver, n=16, m=0, graph_b=16, graph_n=16, graph_m=0,
                        roots=16, boundaries=0, entities=128, records=0, pairs=1024, links=0,
                    ),
                    reply=lambda arr, head, graphed: replies.append(graphed),
                )
                inf.infer(batch, asynchronous=False)
            # 高显存档下 frozen_small（b<=3）也并入 frozen_bucket_graphs 走分桶（graph_b=4），不另建精确小槽。
            small_batch = SimpleNamespace(
                slot=0,
                count=2,
                desc=SimpleNamespace(
                    version=8, n=40, m=48, graph_b=4, graph_n=48, graph_m=64,
                    roots=2, boundaries=0, entities=80, records=96, pairs=3200, links=0,
                ),
                reply=lambda arr, head, graphed: replies.append(graphed),
            )
            inf.infer(small_batch, asynchronous=False)
        # published(10) 与冻结批(8)交替，主图槽换权应始终为 0，冻结分桶槽仅初始化 1 次且不建第三套精确槽。
        self.assertEqual(inf.graphs.primary.switches, 0)
        self.assertEqual(inf.graphs.bucket.switches, 1)
        self.assertEqual(inf.graphs.primary.cache.evals, 3)
        self.assertEqual(inf.graphs.bucket.cache.evals, 4)
        self.assertEqual(inf.graphs.bucket.cache.max_graphs, 192)
        self.assertEqual(inf.graphs.bucket.cache.keys[-1], (4, 48, 64))
        self.assertIsNone(inf.graphs.exact.cache)
        self.assertTrue(all(replies))

        # 若独立冻结分桶槽创建失败（OOM），frozen_small 回退精确小槽，仍不污染主图槽。
        inf_oom = DummyInference()
        inf_oom.graphs.bucket.oom = True
        oom_replies = []
        with patch("training.haojie.runtime.graph_router.StateGraphs", FakeSlot):
            small_batch = SimpleNamespace(
                slot=0,
                count=2,
                desc=SimpleNamespace(
                    version=8, n=40, m=48, graph_b=4, graph_n=48, graph_m=64,
                    roots=2, boundaries=0, entities=80, records=96, pairs=3200, links=0,
                ),
                reply=lambda arr, head, graphed: oom_replies.append(graphed),
            )
            inf_oom.infer(small_batch, asynchronous=False)
        self.assertEqual(inf_oom.graphs.primary.switches, 0)
        self.assertIsNotNone(inf_oom.graphs.exact.cache)
        self.assertEqual(inf_oom.graphs.exact.cache.keys, [(2, 40, 48)])
        self.assertEqual(oom_replies, [False])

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

        # 验证全部 9 套硬件预设识别、参数合法性与主机内存封顶。
        from training.haojie.runtime.presets import (
            HARDWARE_PRESET_FIELDS,
            PROFILE_NAMES,
            infer_profile_name,
            preset_catalog,
        )

        samples = [
            (colab_launch.HardwareInfo("NVIDIA GeForce RTX 3060 Laptop GPU", 6.0, True, 8, 16.0), "home-6g"),
            (colab_launch.HardwareInfo("NVIDIA GeForce RTX 4070 Ti", 12.0, True, 16, 32.0), "home-12g"),
            (colab_launch.HardwareInfo("NVIDIA L4", 22.5, True, 12, 53.0), "l4"),
            (colab_launch.HardwareInfo("NVIDIA GeForce RTX 4090", 24.0, True, 16, 64.0), "rtx4090"),
            (colab_launch.HardwareInfo("NVIDIA GeForce RTX 5090", 32.0, True, 24, 96.0), "rtx5090"),
            (colab_launch.HardwareInfo("NVIDIA A100-SXM4-40GB", 40.0, True, 12, 83.5), "a100"),
            (colab_launch.HardwareInfo("NVIDIA A100-SXM4-80GB", 80.0, True, 24, 160.0), "a100-80g"),
            (colab_launch.HardwareInfo("NVIDIA L40S", 48.0, True, 24, 128.0), "a100-80g"),
            (colab_launch.HardwareInfo("NVIDIA H100 80GB HBM3", 80.0, True, 32, 200.0), "h100"),
            (colab_launch.HardwareInfo("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, True, 48, 176.9), "g4"),
        ]
        for hw_item, expected in samples:
            self.assertEqual(infer_profile_name(hw_item), expected)
            resolved, cfg_item = colab_launch.select_profile(hw_item, "auto")
            self.assertEqual(resolved, expected)
            validate(cfg_item)

        # 低内存主机强选旗舰档时自动回退回放压缩并封顶内存预算。
        low_ram = colab_launch.HardwareInfo("NVIDIA H100 80GB HBM3", 80.0, True, 8, 16.0)
        _, clamped = colab_launch.select_profile(low_ram, "h100")
        self.assertEqual(clamped["replay_compress"], 1)
        self.assertLessEqual(clamped["replay_mib"], int(16 * 1024 * 0.35))
        validate(clamped)

        # 无 CUDA 环境也能安全生成完整预设目录，且不误标推荐档位。
        no_gpu = colab_launch.HardwareInfo("", 0.0, False, 8, 32.0)
        cat = preset_catalog(no_gpu)
        self.assertIsNone(cat["recommended_preset"])
        self.assertEqual(tuple(p["id"] for p in cat["presets"]), PROFILE_NAMES)
        self.assertEqual(tuple(cat["hardware_fields"]), HARDWARE_PRESET_FIELDS)

        # 续训时默认注入当前硬件并发参数；传入 keep_saved_hardware=True 时保留检查点原并发。
        _, a100_args = colab_launch.select_profile(
            colab_launch.HardwareInfo("NVIDIA A100-SXM4-40GB", 40.0, True, 12, 83.5), "auto"
        )
        cmd_adapt = colab_launch.build_command(
            "python", Path("/tmp/w"), a100_args, resume=True, extra=[]
        )
        self.assertIn("--workers", cmd_adapt)
        self.assertIn("--inference-batch", cmd_adapt)
        self.assertNotIn("--width", cmd_adapt)
        self.assertNotIn("--afterstate-turn", cmd_adapt)
        self.assertNotIn("--horizon-depth", cmd_adapt)
        cmd_keep = colab_launch.build_command(
            "python", Path("/tmp/w"), a100_args, resume=True, extra=[], keep_saved_hardware=True
        )
        self.assertNotIn("--workers", cmd_keep)
        self.assertNotIn("--inference-batch", cmd_keep)
        self.assertIn("--save-seconds", cmd_keep)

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
