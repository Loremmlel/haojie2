"""训练后端选择、跨框架控制队列与容器资源边界。"""

import io
import json
import os
from pathlib import Path
from queue import Empty
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.haojie.backends import DeviceQueue, cuda, pytorch, rocm, xpu
from training.haojie.runtime import memory_guard, presets
from training.haojie.runtime.config import Config
from training.haojie.runtime.pipeline import Coordinator
from training.haojie.runtime.trainer import Trainer
from training.haojie.web.settings import validate
from training.tests.helpers import equal_tree, tiny_trainer_config


class BackendTests(unittest.TestCase):
    def test_xpu_compatibility_is_explicit_and_never_claims_native_support(self):
        props = SimpleNamespace(name="Intel Arc", total_memory=16 << 30)
        with (
            patch.dict(os.environ, HAOJIE_BACKEND="xpu"),
            patch.object(torch, "xpu", create=True) as api,
            patch.object(pytorch, "_check_product") as verify,
        ):
            api.get_device_properties.return_value = props
            api.is_bf16_supported.side_effect = lambda including_emulation=True: including_emulation
            hw = presets.detect_hardware()
            self.assertEqual((hw.backend, hw.gpu_name), ("xpu", "Intel Arc"))
            self.assertFalse(hw.bf16_supported)
            self.assertIsNone(presets.preset_catalog(hw)["recommended_preset"])
            with self.assertRaisesRegex(RuntimeError, "原生 BF16"):
                presets.select_profile(hw)
            device = pytorch.device_for_bf16("xpu")
            verify.assert_called_once_with(device)
            info = pytorch.runtime_info(device)
            self.assertEqual((info["backend"], info["bf16_mode"], info["graph_mode"]),
                             ("xpu", "compatible", "eager"))
            self.assertEqual(validate({"device": "xpu"})["device"], "xpu")
            with self.assertRaisesRegex(RuntimeError, "不匹配"):
                pytorch.device_for_bf16("cuda")
            api.is_bf16_supported.side_effect = None
            api.is_bf16_supported.return_value = False
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                pytorch.device_for_bf16("xpu")
            api.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "设备不可用"):
                pytorch.device_for_bf16("xpu")

    def test_xpu_optional_sensors_and_device_loss(self):
        with patch.object(torch, "xpu", create=True) as api:
            api.utilization.return_value = 37.5
            api.power_draw.return_value = 9.2
            api.device_memory_used.side_effect = RuntimeError("no memory sensor")
            api.memory_usage.side_effect = RuntimeError("no bandwidth sensor")
            self.assertEqual(xpu.sample_gpu(), dict(gpu=37.5, gpu_watts=9.2))
            api.memory_usage.side_effect = None
            api.memory_usage.return_value = 62.25
            self.assertEqual(xpu.sample_gpu(), dict(gpu=37.5, gpu_watts=9.2, vram_bandwidth=62.25))
            api.utilization.side_effect = ImportError("pyzes")
            api.power_draw.side_effect = ImportError("pyzes")
            api.memory_usage.return_value = float("nan")
            self.assertEqual(xpu.sample_gpu(), {})
        for name in ("ZE_RESULT_ERROR_DEVICE_LOST", "UR_RESULT_ERROR_DEVICE_LOST"):
            self.assertTrue(memory_guard.cuda_fault(RuntimeError(name)))
        self.assertFalse(memory_guard.cuda_fault(RuntimeError("XPU out of memory")))

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "需要 Intel XPU")
    def test_xpu_clips_mixed_sizes_like_the_full_fp64_vector(self):
        for scale in (1., 0.001):
            originals = [torch.full((n,), scale * k) for n, k in ((16, .25), (4097, -.5), (3, 2.))]
            params = [torch.nn.Parameter(v.to("xpu")) for v in originals]
            for p in params:
                p.grad = p.detach().clone()
            unused = torch.nn.Parameter(torch.ones(1, device="xpu"))
            params.insert(1, unused)
            norm, parts = xpu.clip_gradients_(params, 1.)
            expected = torch.cat(originals).double().norm()
            torch.testing.assert_close(norm.cpu(), expected.float())
            expected_parts = torch.stack([v.double().norm() for v in originals]).float()
            torch.testing.assert_close(parts.cpu(), expected_parts)
            self.assertIsNone(unused.grad)
            clipped = torch.cat([p.grad.cpu() for p in params if p.grad is not None])
            factor = min(1., 1. / (expected.item() + 1e-6))
            torch.testing.assert_close(clipped, torch.cat(originals) * factor)

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "需要 Intel XPU")
    def test_xpu_learning_and_device_random_state_survive_resume(self):
        from training.haojie.runtime.gpu import Executor

        config = tiny_trainer_config(device="xpu", batch=1, updates=1, seconds=45,
                                     max_commands=4, warmup=0, games_per_worker=2)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, HAOJIE_BACKEND="xpu"),
            patch("sys.stdout", io.StringIO()),
        ):
            trainer = Trainer(directory, config)
            trainer.run()
            restored = Trainer(directory, config, resume=True)
            self.assertEqual(restored.stats["updates"], 1)
            self.assertEqual(restored.stats["backend"], "xpu")
            self.assertIsNone(restored.initial["cuda_rng"])
            self.assertTrue(restored.initial["xpu_rng"])
            # 用与建模不同的随机流，避免测试仅因两次初始化使用同一种子而通过。
            torch.xpu.manual_seed_all(987)
            expected = torch.xpu.get_rng_state_all()
            initial = dict(restored.initial, xpu_rng=expected, published=restored.published,
                           history=[row["version"] for row in restored.pool.entries], stats=restored.stats)
            executor = Executor(directory, config, initial)
            self.assertEqual(executor.device.type, "xpu")
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in executor.model.parameters()))
            snapshot = executor.snapshot()
            equal_tree(snapshot["xpu_rng"], expected, exact=True)
            equal_tree(snapshot["optimizer"], restored.initial["optimizer"], exact=True)
            equal_tree(snapshot["model"], restored.initial["model"], exact=True)

    def test_amd_detection_selects_its_own_backend_and_hardware_preset(self):
        props = SimpleNamespace(name="AMD Instinct MI300X", total_memory=192 << 30,
                                gcnArchName="gfx942:sramecc+:xnack-")
        with (
            patch.dict(os.environ, HAOJIE_BACKEND="auto", HAOJIE_CUDA_GRAPH="1"),
            patch.object(torch, "__version__", "2.12.0+rocm7.2.3"),
            patch.object(torch.version, "hip", "7.2.3"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            patch.object(presets, "cpu_limit", return_value=23),
            patch.object(presets, "system_ram_gib", return_value=200),
        ):
            hw = presets.detect_hardware()
            self.assertEqual(hw.backend, "rocm")
            self.assertIs(pytorch.accelerator(), rocm)
            catalog = presets.preset_catalog(hw)
            self.assertEqual(catalog["recommended_preset"], "mi300x")
            self.assertEqual(catalog["hardware"]["backend"], "rocm")
            props.name = " "
            for arch, label in (("gfx942:sramecc+:xnack-", "gfx942"), ("", "ROCm GPU")):
                with self.subTest(arch=arch):
                    props.gcnArchName = arch
                    hw = presets.detect_hardware()
                    self.assertEqual(hw.gpu_name, label)
                    profile, cfg = presets.select_profile(hw)
                    self.assertEqual(profile, "mi300x")
                    self.assertEqual(
                        (cfg["workers"], cfg["inference_batch"], cfg["batch"]),
                        (20, 256, 128),
                    )
                    self.assertEqual(
                        presets.preset_catalog(hw)["recommended_preset"], profile
                    )
            props.total_memory = 16 << 30
            self.assertEqual(presets.select_profile(presets.detect_hardware())[0], "home-12g")
            props.gcnArchName = "gfx900"
            self.assertFalse(presets.detect_hardware().bf16_supported)
            with patch.dict(os.environ, HAOJIE_BACKEND="cuda"):
                with self.assertRaisesRegex(RuntimeError, "不匹配"):
                    pytorch.accelerator()

    def test_host_presets_do_not_override_architecture_or_search(self):
        for hw, expected, limits in (
            (presets.HardwareInfo("NVIDIA A10", 22.5, True, 8, 32), "a10", (6, 24, 128, 64, 2)),
            (presets.HardwareInfo("AMD Instinct MI300X", 192, True, 23, 200, "rocm"),
             "mi300x", (20, 24, 256, 128, 3)),
        ):
            with self.subTest(profile=expected):
                profile, cfg = presets.select_profile(hw, include_session_defaults=False)
                self.assertEqual(profile, expected)
                self.assertEqual(set(cfg), set(presets.HARDWARE_PRESET_FIELDS))
                self.assertEqual(tuple(cfg[k] for k in (
                    "workers", "games_per_worker", "inference_batch", "batch", "wave_slots"
                )), limits)
                validate({**presets.MODEL_28M_PRESET, **presets.SEARCH_COLAB_PRESET, **cfg})
        self.assertEqual(presets.infer_profile_name(
            presets.HardwareInfo("AMD Instinct MI300X", 192, True, 48, 200, "rocm")
        ), "mi300x")

    def test_cuda_policy_uses_pool_only_with_the_legacy_native_allocator(self):
        with (
            patch.dict(os.environ, HAOJIE_BACKEND="auto", HAOJIE_CUDA_GRAPH="1",
                       TORCH_CUBLAS_WORKSPACE_CACHE="0"),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_allocator_backend", return_value="native"),
        ):
            device = torch.device("cuda")
            self.assertIs(pytorch.accelerator(), cuda)
            for version in ("2.12.0+cu130", "2.13.0", "2.14.1"):
                with patch.object(torch, "__version__", version):
                    self.assertEqual(pytorch.graph_mode(device), "cuda-graph-compat")
            with patch.object(torch, "__version__", "2.14.0"), patch.object(
                torch.cuda, "get_allocator_backend", return_value="cudaMallocAsync"
            ):
                self.assertEqual(pytorch.graph_mode(device), "eager")
            with patch.object(torch, "__version__", "2.15.0+cu132"):
                self.assertEqual(pytorch.graph_mode(device), "cuda-graph")
            with patch.object(torch, "__version__", "2.11.1"):
                with self.assertRaisesRegex(RuntimeError, "2.12"):
                    pytorch.torch_version()
            with patch.dict(os.environ, HAOJIE_BACKEND="rocm"):
                with self.assertRaisesRegex(RuntimeError, "不匹配"):
                    pytorch.accelerator()

    def test_cuda_read_write_activity_survives_missing_power_and_memory_size(self):
        with patch.object(cuda.subprocess, "run") as run:
            run.return_value.stdout = "90, 5120, 0, 61.2\n"
            self.assertEqual(cuda.sample_gpu(), dict(gpu=90, vram=5, vram_busy=0, gpu_watts=61.2))
            self.assertIn("utilization.memory", run.call_args.args[0][1])
            run.return_value.stdout = "[N/A], Not Supported, 23, [N/A]\n"
            self.assertEqual(cuda.sample_gpu(), dict(vram_busy=23))
            run.return_value.stdout = "inf, 256, 115, -1\n"
            self.assertEqual(cuda.sample_gpu(), dict(vram=.25))

    def test_rocm_smi_distinguishes_memory_allocation_and_activity(self):
        card = {
            "GPU use (%)": "100",
            "GPU Memory Allocated (VRAM%)": "90",
            "GPU Memory Read/Write Activity (%)": "13",
            "VRAM Total Used Memory (B)": 6 << 30,
            "Current Graphics Package Power (W)": "310.5",
        }
        with (
            patch.object(rocm, "Path", return_value=SimpleNamespace(glob=lambda _: [])),
            patch.object(rocm.subprocess, "run") as run,
        ):
            run.return_value.stdout = json.dumps({"card0": card})
            self.assertEqual(rocm.sample_gpu(), dict(gpu=100, vram=6, vram_busy=13, gpu_watts=310.5))
            self.assertIn("--showmemuse", run.call_args.args[0])
            del card["GPU Memory Read/Write Activity (%)"]
            card["Current Graphics Package Power (W)"] = "N/A"
            run.side_effect = [
                subprocess.CalledProcessError(1, "rocm-smi"),
                SimpleNamespace(stdout=json.dumps({"card0": card})),
            ]
            self.assertEqual(rocm.sample_gpu(), dict(gpu=100, vram=6))
            self.assertNotIn("--showmemuse", run.call_args.args[0])

    def test_rocm_sampler_converts_bytes_to_gib(self):
        with tempfile.TemporaryDirectory() as root:
            busy = Path(root) / "gpu_busy_percent"
            busy.write_text("64\n")
            busy.with_name("mem_info_vram_used").write_text(str(5 << 30))
            hwmon = busy.parent / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            with patch.object(rocm, "Path", return_value=SimpleNamespace(glob=lambda _: [busy])):
                self.assertEqual(rocm.sample_gpu(), dict(gpu=64, vram=5))
                busy.with_name("mem_busy_percent").write_text("33\n")
                busy.with_name("mem_info_vram_used").unlink()
                self.assertEqual(rocm.sample_gpu(), dict(gpu=64, vram_busy=33))
                busy.with_name("mem_busy_percent").write_text("unavailable")
                self.assertEqual(rocm.sample_gpu(), dict(gpu=64))
                (hwmon / "power1_input").write_text("321500000")
                (hwmon / "power1_average").write_text("unavailable")
                self.assertEqual(rocm.sample_gpu()["gpu_watts"], 321.5)
                (hwmon / "power1_average").write_text("300000000")
                self.assertEqual(rocm.sample_gpu()["gpu_watts"], 300)

    def test_container_quota_is_shared_by_presets_and_memory_guard(self):
        with (
            patch.object(memory_guard.sys, "platform", "linux"),
            patch.object(memory_guard.psutil, "virtual_memory", return_value=SimpleNamespace(total=512 << 30)),
            patch.object(Path, "read_text", return_value=str(32 << 30)),
        ):
            self.assertEqual(presets.system_ram_gib(), 32)
            self.assertEqual(memory_guard.MemoryGuard(".").limit, 24 << 30)

    def test_backend_factory_serves_the_coordinator_without_a_torch_executor(self):
        class TestExecution:
            def describe(self):
                return {"parameters": 17}

            def connect(self, pool, progress):
                self.queue = DeviceQueue(pool, progress)
                return self.queue

            def step(self):
                try:
                    op, _, future = self.queue.commands.get(timeout=0.05)
                except Empty:
                    return
                future.set_result(op)

            def diagnostic(self):
                return {}

            def close(self, stats):
                self.closed = True

        def run_control(coordinator):
            try:
                coordinator.trainer.stats["reply"] = coordinator.local.submit("stats").result(5)
            except Exception as error:
                coordinator.error = error
            finally:
                coordinator.finished.set()

        backend = TestExecution()
        with tempfile.TemporaryDirectory() as folder, patch.object(Coordinator, "run", run_control):
            trainer = Trainer(folder, Config(device="cpu", workers=1, games_per_worker=1))
            stats = trainer.run(backend_factory=lambda *_: backend)
        self.assertTrue(backend.closed)
        self.assertEqual((stats["parameters"], stats["reply"]), (17, "stats"))
