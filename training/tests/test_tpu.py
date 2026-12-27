"""TPU 拼批和 v9 兼容。安装 JAX 时也可在 CPU 上验证公式，不伪装设备探测。"""

from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.haojie.backends.jax_tpu import JaxExecutor, Pending, _dispatch
from training.haojie.backends.jax_tpu.batch import (
    InferenceInputs,
    entity_capacity,
    sparse_inputs,
    pad_states,
    prepare,
    participates,
)
from training.haojie.model import collate_states
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import validate_checkpoint_state
from training.haojie.runtime.gpu import Executor
from training.haojie.runtime.presets import detect_hardware, select_profile, tpu_generation
from training.haojie.runtime.storage import TrainingSample
from training.tests.helpers import empty_bundle, equal_tree, tiny_trainer_config


def sample(path=False, *, count=2):
    state = empty_bundle(4)
    state[4][:, 0] = [0, 1, 1, 2]
    state[0][1:3, 8] = np.array([1.0, 2.0]) / 256
    state[0][3, 12:15] = np.log1p([5.0, 2.0, 20.0]) / 8
    a = np.zeros((count, 32), np.float32)
    a[:2, 2:4] = np.array([[5.0, 2.0], [5.0, 12.0]]) / 13
    a[:, 6:8] = 1
    ids = np.zeros((count, 22), np.int32)
    ids[0, 7] = 3
    points = np.empty((0, 4), np.int32)
    if path:
        points = np.array([[0, 5, 2, 0], [1, 5, 12, 0]], np.int32)
        a[:, 26:28] = a[:, 2:4]
        a[:, 10], a[:, 28] = 1 / 256, 1
    target = np.zeros(count, np.float32)
    target[0] = 1.0
    return TrainingSample(
        state,
        [((a, ids, points), target, 1.0)],
        np.array([0.2, 0.6, 0.2]),
        1.0,
        np.ones(4),
        True,
        True,
        False,
    )


class TestTpu(unittest.TestCase):
    def test_native_padded_pack_matches_dense_with_reused_slot(self):
        from training.tests.test_pipeline import feedback

        cfg = tiny_trainer_config(device="tpu")
        plain = PackedInputs(torch.device("cpu"), 8)
        direct = InferenceInputs(8, 2)
        with NativePool(cfg) as pool:
            pool.assign(0, dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200))
            with pool.take_requests(8, wait_ms=3000, published=17) as batch:
                expected = pad_states(plain.pack(batch), 8)
                for _ in range(2):
                    direct.host[batch.slot].fill_(255)
                    ts = direct.prepare(batch)
                    compact = ts[:8] + (ts[8][: batch.desc.links].long(), ts[9][: batch.desc.links])
                    for src, dst in zip(expected, PackedInputs.expand(compact), strict=True):
                        torch.testing.assert_close(src, dst, rtol=0, atol=0)
                feedback(batch)

    def test_short_native_stride_fails_before_writing(self):
        with NativePool(tiny_trainer_config(device="tpu")) as pool:
            pool.assign(0, dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200))
            direct = InferenceInputs(8, 2)
            direct.host[0].fill_(93)
            with self.assertRaisesRegex(RuntimeError, "拼批跨度小于实际输入"):
                with pool.take_requests(8, wait_ms=3000, published=17) as batch:
                    direct._pack(batch, padded=(8, 1, 0))
            self.assertTrue(torch.all(direct.host[0] == 93))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_sparse_relations_reuse_padded_slot(self):
        from training.haojie.backends.jax_tpu.network import expand_relations, put

        self.assertEqual([entity_capacity(n) for n in (128, 129, 144, 145)], [128, 144, 144, 256])
        geom = torch.arange(2 * 8 * 8 * 8).view(2, 8, 8, 8).bfloat16()
        for positions in ([0, 9, 55, 64, 127], [1], []):
            idx = torch.tensor(positions, dtype=torch.long)
            links = torch.full((len(positions), 8), 0.25, dtype=torch.bfloat16)
            compact = (geom, idx, links)
            expected = PackedInputs.expand((None,) * 7 + compact)[-1]
            padded = (geom,) + sparse_inputs(idx, links, 2, 8)
            self.assertTrue(torch.all(torch.diff(padded[1]) > 0))
            result = expand_relations(*put(padded))
            np.testing.assert_array_equal(
                np.asarray(result).astype(np.float32), expected.float().numpy()
            )

    @patch("training.haojie.runtime.presets.tpu_generation", return_value="v5e")
    def test_detect_tpu_without_initializing_accelerator(self, _generation):
        with patch("training.haojie.runtime.presets.os.path.exists", return_value=True):
            hw = detect_hardware(device="tpu")
        profile, config = select_profile(hw)
        self.assertEqual((hw.backend, profile), ("tpu", "tpu-v5e"))
        self.assertEqual((config["batch"], config["inference_batch"]), (64, 48))
        self.assertEqual(config["games_per_worker"], 28)
        self.assertEqual(config["save_seconds"], 90)
        with patch("training.haojie.runtime.presets.os.path.exists", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "TPU"):
                select_profile(detect_hardware(device="tpu"))

    def test_v6e_host_detection_and_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp) / "device0"
            pci.mkdir()
            (pci / "vendor").write_text("0x1ae0\n", encoding="ascii")
            for device, tag in (("0x0042", ""), ("0x0063", "v5e"), ("0x006f", "v6e")):
                (pci / "device").write_text(device, encoding="ascii")
                self.assertEqual(tpu_generation(Path(tmp)), tag)
        with (
            patch("training.haojie.runtime.presets.tpu_generation", return_value="v6e"),
            patch("training.haojie.runtime.presets.os.path.exists", return_value=True),
        ):
            hw = detect_hardware(device="tpu")
        name, cfg = select_profile(replace(hw, vcpus=44, ram_gib=176))
        self.assertEqual((name, hw.gpu_name), ("tpu-v6e", "Cloud TPU v6e"))
        self.assertEqual((cfg["workers"], cfg["games_per_worker"]), (40, 24))
        self.assertGreaterEqual(cfg["replay_games"], cfg["workers"] * cfg["games_per_worker"])
        self.assertEqual(cfg["replay_mib"], 32768)
        self.assertEqual((cfg["inference_batch"], cfg["batch"]), (48, 64))

    def test_ragged_options_and_units(self):
        cfg = tiny_trainer_config(batch=2)
        rows = [sample(True), sample(True), sample(count=129)]
        (states, _, _, _, groups), enabled, stages = prepare(rows, cfg)
        self.assertEqual(stages, [3, 0, 0])
        self.assertEqual(states[0].shape[0], 3)
        self.assertEqual(groups[0][-1][:4, 0].tolist(), [0, 1, 16, 17])
        self.assertEqual(int(groups[-1][2][0].sum()), 129)
        self.assertTrue(participates("path.weight", enabled))
        self.assertTrue(participates("local_policy.neutral_readout", enabled))
        path = prepare(rows[:1], cfg)[1]
        self.assertFalse(participates("local_policy.spatial", path))
        self.assertFalse(participates("local_policy.neutral_readout", path))
        rows[0].decisions[0][0][1][0, 7] = -1
        with self.assertRaises(ValueError):
            prepare(rows, cfg)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_numerics_and_adamw_roundtrip(self):
        cfg = tiny_trainer_config(batch=2, width=32, value_heads=4, unit_width=16, inference_batch=4)
        initial = dict(
            stats={},
            history=[],
            published=0,
            model=None,
            weights={},
            optimizer=None,
            torch_rng=None,
            cuda_rng=[torch.tensor([3])],
            xpu_rng=[torch.tensor([5])],
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cpu = Executor(directory, cfg, initial)
            first = sample()
            first.unit_targets = np.full((4, 2), -1.0, np.float32)
            first.unit_targets[3] = [1.0, 0.25]
            cpu.update([first])
            start = cpu.snapshot()
            with patch("training.haojie.backends.jax_tpu.check_device", return_value={}):
                other = JaxExecutor(
                    directory, replace(cfg, device="tpu"), dict(start, history=[], published=0)
                )
            before = other.snapshot()
            equal_tree(before["optimizer"], start["optimizer"], exact=True)
            ts = collate_states([first.state], torch.device("cpu"))
            with torch.no_grad():
                published = other.inference_model(0)
                result, _ = _dispatch(published, pad_states(ts, 4))
                event = Pending(result)
                event.synchronize()
                self.assertTrue(event.query())
                out = np.asarray(result)[:1]
                (_, _), v, wdl = published.evaluate(*ts)
                np.testing.assert_allclose(
                    out[:, :4], torch.cat([v[:, None], wdl], 1).numpy(), atol=0.01
                )
            rows = [sample(True), replace(sample(True), value_weight=0, aux_valid=False)]
            other.update([replace(rows[1], decisions=[])])
            self.assertEqual(other.stats["updates"], 1)
            torch.set_rng_state(start["torch_rng"])
            cpu.update(rows)
            torch.set_rng_state(start["torch_rng"])
            other.update(rows)
            for field in ("policy", "value", "auxiliary", "units", "gradient_norm"):
                self.assertAlmostEqual(cpu.stats["loss"][field], other.stats["loss"][field], delta=0.025)
            other.publish(2)
            saved = other.snapshot()
            validate_checkpoint_state(saved)
            self.assertEqual(saved["stats"]["updates"], 2)
            for key in ("torch_rng", "cuda_rng", "xpu_rng"):
                equal_tree(saved[key], cpu.snapshot()[key], exact=True)
            for name, p in cpu.master.items():
                sub = other.master[name]
                self.assertEqual(
                    cpu.optimizer.state[p].get("step"), other.optimizer.state[sub].get("step"), name
                )
            for name in ("local_policy.neutral_readout", "local_policy.spatial", "unit_future.0.weight"):
                equal_tree(
                    start["optimizer"]["master"][name], saved["optimizer"]["master"][name], exact=True
                )
            # 模拟早期 TPU 返回的列主序张量。恢复后必须可交给 CUDA 融合优化器。
            adamw = saved["optimizer"]["adamw"]
            for state in adamw["state"].values():
                if state["exp_avg"].ndim == 2:
                    for key in ("exp_avg", "exp_avg_sq"):
                        self.assertTrue(state[key].is_contiguous())
                        state[key] = state[key].T.contiguous().T
            resumed = Executor(directory, cfg, dict(saved, history=[], published=2))
            for p, state in resumed.optimizer.state.items():
                self.assertEqual(state["exp_avg"].stride(), p.stride())
                self.assertEqual(state["exp_avg_sq"].stride(), p.stride())
            equal_tree(resumed.snapshot()["optimizer"], saved["optimizer"], exact=True)
            resumed.update([first])
            self.assertEqual(resumed.stats["updates"], 3)

            # 同一批混合普通动作、路径、负记录引用、两类价值来源与单位未来监督。
            row = sample(count=20)
            features, _, _, rel, ids, _ = empty_bundle(6)
            features[:4], ids[:4] = row.state[0], row.state[4]
            ids[4:, 0] = 2
            features[3:5, 2] = [1, -1]
            features[4:, 12:15] = np.log1p([[5, 3, 20], [4, 3, 20]]) / 8
            rel[3, 4, 7] = 1
            row.state = (
                features,
                np.ones((2, 128), dtype=np.float32) / 8,
                np.array([3, 4], dtype=np.int32),
                rel,
                ids,
                np.array([[4, 1, 0], [5, 2, 0]], dtype=np.int32),
            )
            row.decisions[0][0][1][0, 7:10] = [-1, -2, 5]
            row.unit_targets = np.full((6, 2), -1.0, np.float32)
            row.unit_targets[3:5] = [[1, 0.75], [0, 0]]
            mixture = [row, replace(sample(True), terminal=False, bootstrap=True, value_weight=0.2)]
            torch.set_rng_state(saved["torch_rng"])
            cpu.update(mixture)
            torch.set_rng_state(saved["torch_rng"])
            other.update(mixture)
            for field in (
                "policy",
                "value",
                "terminal",
                "bootstrap",
                "auxiliary",
                "units",
                "gradient_norm",
            ):
                self.assertAlmostEqual(cpu.stats["loss"][field], other.stats["loss"][field], delta=0.035)
            for name, p in cpu.master.items():
                self.assertEqual(other.learner.steps[name], int(cpu.optimizer.state[p]["step"]), name)
