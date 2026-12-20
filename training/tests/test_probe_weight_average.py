"""同一归档的四份均值、窗口内指数平均和镜像对计分。"""

from pathlib import Path
import tempfile
import unittest

import torch

from training.haojie.evaluation import average_recent_weights
from training.haojie.model import Network
from training.haojie.runtime.config import CHECKPOINT_FORMAT
from training.tests.helpers import tiny_config
from training.tests.probe_weight_average import candidates, metrics, summarize, windows


class WeightAverageTests(unittest.TestCase):
    def test_disjoint_windows_follow_checkpoint_pool(self):
        saved = dict(stats=dict(updates=20), pool=[dict(version=i) for i in (2, 4, 6, 3, 7, 8, 9, 11, 11, 20, 21)])
        self.assertEqual(windows(saved, 2), [(3, 4, 6, 7), (8, 9, 11, 20)])
        for count in (0, 3):
            with self.assertRaises(ValueError):
                windows(saved, count)

    def test_mean_matches_export_and_ema_rounds_once(self):
        network = Network(tiny_config(32))
        snapshots = []
        # 逐次舍入会得到 1.015625，FP32 累积后单次舍入为 1.0234375。
        for value in (1., 1.0078125, 1., 1.0390625):
            weights = network.state_dict()
            weights["norm.weight"] = torch.full_like(weights["norm.weight"], value)
            snapshots.append(weights)
        raw, mean, ema = candidates(snapshots)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            for i, weights in enumerate(snapshots[:-1], 1):
                torch.save(weights, root / "models" / f"model-{i:08d}.pt")
            torch.save(dict(format=CHECKPOINT_FORMAT, stats=dict(updates=4),
                            pool=[dict(version=i) for i in (1, 2, 3)], model=raw), root / "checkpoint.pt")
            self.assertEqual(average_recent_weights(root, root / "mean.pt"), [1, 2, 3, 4])
            torch.testing.assert_close(mean, torch.load(root / "mean.pt", weights_only=True), rtol=0, atol=0)
        values = [s["norm.weight"].float() for s in snapshots]
        expected = ((values[0] + values[1] + 2 * values[2] + 4 * values[3]) / 8).bfloat16()
        self.assertTrue(torch.equal(expected, ema["norm.weight"]))
        self.assertEqual(ema["norm.weight"][0].item(), 1.0234375)
        self.assertEqual(raw["norm.weight"][0].item(), 1.0390625)
        self.assertEqual(snapshots[0]["norm.weight"][0].item(), 1.)
        self.assertTrue(torch.equal(ema[Network.architecture_key], raw[Network.architecture_key]))
        snapshots[0][Network.architecture_key] = raw[Network.architecture_key] + 1
        with self.assertRaisesRegex(ValueError, "标记不同"):
            candidates(snapshots)

    def test_scores_and_paired_uncertainty(self):
        scores = torch.tensor([[20., 20.], [20., -20.], [-20., 20.]], dtype=torch.double)
        result = summarize(metrics(scores, torch.tensor([0, 2])))
        self.assertEqual(result["raw"]["accuracy"], .5)
        self.assertEqual(result["ema"]["wrong99"], 1.)
        self.assertAlmostEqual(result["mean4"]["delta_brier"], -.5)
        self.assertAlmostEqual(result["mean4"]["paired_se"], .5)
        self.assertLess(result["mean4"]["nll"], result["raw"]["nll"])
