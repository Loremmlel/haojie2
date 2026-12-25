"""HIP 图的启动验收与失败回退。"""

from contextlib import nullcontext
from dataclasses import asdict
import json
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from training.haojie.backends import hip_probe, pytorch, rocm
from training.haojie.evaluation import FrozenNetworks
from training.haojie.model import ModelConfig, Network, collate_states
from training.haojie.runtime.presets import MODEL_28M_PRESET
from training.haojie.runtime.state_graph import StateGraphs
from training.tests.helpers import empty_bundle, tiny_config, tiny_trainer_config


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:1")
        self.config = ModelConfig(**MODEL_28M_PRESET)
        self.enterContext(patch.dict(os.environ, HAOJIE_BACKEND="auto", HAOJIE_HIP_GRAPH="1",
                                     HAOJIE_CUDA_GRAPH="1"))
        self.enterContext(patch.object(torch, "__version__", "2.12.0+rocm7.2.3"))
        self.enterContext(patch.object(torch.version, "hip", "7.2.3"))
        self.run_probe = self.enterContext(patch.object(subprocess, "run"))
        rocm._probe.cache_clear()
        self.addCleanup(rocm._probe.cache_clear)

    def test_probe_once_per_build_device_and_network(self):
        self.run_probe.return_value = subprocess.CompletedProcess([], 0, "HIP_GRAPH_OK\n", "")
        result = pytorch.runtime_info(self.device, self.config)
        self.assertEqual((result["backend"], result["graph_mode"], result["graph_probe"]),
                         ("rocm", "hip-graph", "passed"))
        self.assertEqual(pytorch.graph_mode(self.device, ModelConfig(**MODEL_28M_PRESET)), "hip-graph")
        self.run_probe.assert_called_once()
        command = self.run_probe.call_args.args[0]
        self.assertEqual(command[:-1], [sys.executable, "-B", "-m", hip_probe.__name__])
        self.assertEqual(json.loads(command[-1]), dict(
            index=1, torch="2.12.0+rocm7.2.3", hip="7.2.3", model=asdict(self.config),
        ))
        self.assertEqual(pytorch.graph_mode(torch.device("cuda:0"), self.config), "hip-graph")
        self.assertEqual(pytorch.graph_mode(self.device, tiny_config()), "hip-graph")
        with patch.object(torch, "__version__", "2.15.0"):
            self.assertEqual(pytorch.graph_mode(self.device, self.config), "hip-graph")
        self.assertEqual(self.run_probe.call_count, 4)

    def test_failed_validation_stays_eager_for_all_slots(self):
        for response, message in (
            (subprocess.CompletedProcess([], -11, "HIP_GRAPH_OK\n", ""), "-11"),
            (subprocess.CompletedProcess([], 1, "", "Traceback\nRuntimeError: 输出不一致"), "输出不一致"),
            (subprocess.CompletedProcess([], 0, "NOT_HIP_GRAPH_OK\n", ""), "成功标记"),
            (subprocess.TimeoutExpired("probe", 90), "90 秒"),
            (OSError("无法执行"), "无法执行"),
        ):
            with self.subTest(message=message):
                rocm._probe.cache_clear()
                self.run_probe.reset_mock()
                self.run_probe.side_effect = [response]
                result = pytorch.runtime_info(self.device, self.config)
                self.assertEqual((result["graph_mode"], result["graph_probe"]), ("eager", "failed"))
                self.assertIn(message, result["graph_fallback"])
                self.assertEqual(pytorch.graph_mode(self.device, self.config), "eager")
                self.run_probe.assert_called_once()

    def test_opt_out_cpu_and_missing_config_skip_probe(self):
        for key in ("HAOJIE_HIP_GRAPH", "HAOJIE_CUDA_GRAPH"):
            with patch.dict(os.environ, {key: "0"}):
                self.assertEqual(pytorch.runtime_info(self.device, self.config)["graph_probe"], "disabled")
        self.assertEqual(pytorch.graph_mode(torch.device("cpu"), self.config), "eager")
        self.assertEqual(pytorch.graph_mode(self.device), "eager")
        self.run_probe.assert_not_called()

    def test_child_rejects_different_build_before_device_initialization(self):
        with patch.object(torch.cuda, "set_device") as select:
            with self.assertRaisesRegex(RuntimeError, "不一致"):
                hip_probe.main(dict(hip="7.2.3", torch="2.13.0"))
            select.assert_not_called()


class ReplayTests(unittest.TestCase):
    def test_bucket_oom_does_not_retry_and_primary_oom_propagates(self):
        from training.haojie.profiling import GraphStats
        from training.haojie.runtime.graph_router import GraphRouter

        model = Network(tiny_config()).eval()
        router = GraphRouter(torch.device("cpu"), tiny_trainer_config(max_graphs=256), model, training=True)
        router.runtime["graph_mode"] = "hip-graph"
        desc = SimpleNamespace(version=2, n=8, m=0, graph_b=4, graph_n=8, graph_m=0,
                               entities=32, records=0, pairs=256)
        with patch("training.haojie.runtime.graph_router.StateGraphs") as factory:
            primary = factory.create.return_value = Mock(stats=GraphStats())
            router.initialize_published(3, model)
            frozen = factory.return_value = Mock(model=model)
            frozen.evaluate.side_effect = torch.cuda.OutOfMemoryError
            # 首次执行时槽失效，本批 Eager。后续大批复用主槽，不能再次申请失效的槽。
            self.assertIsNone(router.evaluate(model, (), desc, 4, "frozen_large"))
            primary.evaluate.assert_not_called()
            replay = router.evaluate(model, (), desc, 4, "frozen_large")
            self.assertIs(replay.owner, primary)
            self.assertTrue(replay.padded)
            factory.assert_called_once()
            primary.publish.assert_called_once_with(model)
            self.assertEqual(router.report()["frozen_bucket"]["fallback"], {"frozen_oom": 1})
            self.assertEqual(router.report()["state"]["shape"]["real_pairs"], 256)
            router.invalidate(2)
            primary.evaluate.side_effect = torch.cuda.OutOfMemoryError
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                router.evaluate(model, (), desc, 4, "published")
            self.assertEqual(primary.publish.call_count, 2)

    @torch.inference_mode()
    def test_new_shape_capture_failure_retries_current_batch_without_swallowing_device_faults(self):
        model = Network(tiny_config()).eval()
        runner = FrozenNetworks(tiny_trainer_config(), [model])
        runner.graphs.runtime.update(backend="rocm", graph_mode="hip-graph", graph_probe="passed")
        slot = runner.graphs.exact.cache = Mock(model=model)
        runner.graphs.exact.version = 0
        dense = collate_states([empty_bundle(8)], runner.device)
        packed = dense[:7] + (dense[7][..., :8], torch.empty(0, dtype=torch.long), torch.empty(0, 8))
        runner.packed_inputs = Mock()
        runner.packed_inputs.pack.side_effect = lambda batch, compact: packed if compact else dense
        desc = SimpleNamespace(version=0, n=8, m=0, graph_b=4, graph_n=8, graph_m=0,
                               entities=8, records=0, pairs=64, boundaries=0)
        batch = SimpleNamespace(count=1, slot=0, desc=desc, reply=Mock())
        for reason in ("HIP error: illegal memory access during graph replay", "输入尺寸不正确"):
            slot.evaluate.side_effect = RuntimeError(reason)
            with self.assertRaisesRegex(RuntimeError, reason):
                runner.infer(batch)
            self.assertTrue(runner.graphs.enabled)
        slot.evaluate.side_effect = RuntimeError("hipErrorStreamCaptureUnsupported")
        with (
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.cuda, "is_current_stream_capturing", side_effect=[True, False]),
            patch.object(torch.cuda, "synchronize") as sync,
        ):
            with self.assertRaisesRegex(RuntimeError, "CaptureUnsupported"):
                runner.infer(batch)
            batch.reply.assert_not_called()
            runner.infer(batch)
            sync.assert_called_once_with(runner.device)
        self.assertFalse(runner.graphs.enabled)
        self.assertIsNone(runner.graphs.exact.cache)
        self.assertEqual(runner.report()["graph_mode"], "eager")
        self.assertIn("CaptureUnsupported", runner.report()["graph_fallback"])
        runner.infer(batch)
        self.assertEqual(batch.reply.call_count, 2)
        (z, h), v, wdl = model.evaluate(*dense)
        expected = torch.cat((v[:, None], wdl, z.flatten(1), h.flatten(1)), 1)
        for reply in batch.reply.call_args_list:
            actual, _, padded = reply.args
            self.assertFalse(padded)
            torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=0, atol=0)

    def test_legacy_hip_workspace_primes_both_matrix_paths(self):
        with (
            patch.object(torch.version, "hip", "7.2.3"),
            patch.object(torch.cuda, "get_allocator_backend", return_value="native"),
            patch.object(torch.cuda, "MemPool"),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.cuda, "use_mem_pool", return_value=nullcontext()) as use_pool,
        ):
            workspace = pytorch.WorkspacePool(torch.device("cpu"), None)
            workspace.buffers[0].fill_(1)
            workspace.buffers[1].fill_(1)
            workspace.prime()
            self.assertEqual(use_pool.call_count, 2)
            use_pool.assert_called_with(workspace.pool)
        first, second = workspace.buffers[2]
        self.assertTrue((first == 65).all() and (second == 64).all())

    def test_probe_rejects_fallback_nonfinite_and_wrong_outputs(self):
        x = torch.ones(1)
        expected = ((x, x), x, x)
        for actual in (None, ((x, x), x, x * float("inf")), ((x, x * 2), x, x)):
            with self.assertRaises(RuntimeError):
                hip_probe._compare(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 GPU 运行图验收")
    def test_probe_exercises_real_replay_and_eviction(self):
        model = Network(tiny_config(32)).eval().to("cuda")
        graphs = StateGraphs.create(model, torch.device("cuda"), max_graphs=2)
        if graphs is None:
            self.skipTest("当前后端使用 Eager")
        hip_probe.verify_replay(model, graphs)
        self.assertEqual(graphs.captures, 4)
        self.assertEqual(graphs.stats.counts["reuse"], 4)
