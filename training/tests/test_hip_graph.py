"""HIP 图的启动验收与失败回退。"""

import unittest

import torch

from training.haojie.backends import hip_probe
from training.haojie.model import Network
from training.haojie.runtime.state_graph import StateGraphs
from training.tests.helpers import tiny_config


class ReplayTests(unittest.TestCase):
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
        self.assertEqual(graphs.stats.counts["reuse"], 3)
