"""同一归档的四份均值、窗口内指数平均和固定棋谱漂移计分。"""

import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training.haojie.evaluation import average_recent_weights
from training.haojie.model import Network
from training.haojie.runtime.config import CHECKPOINT_FORMAT
from training.tests.helpers import tiny_config
from training.tests.probe_value_head import PER_SIDE, replay
from training.tests.probe_weight_average import candidates, drift_report, metrics, summarize, windows


class WeightAverageTests(unittest.TestCase):
    def test_disjoint_windows_follow_checkpoint_pool(self):
        saved = dict(stats=dict(updates=20), pool=[dict(version=i) for i in (2, 4, 6, 3, 7, 8, 9, 11, 11, 20, 21)])
        self.assertEqual(windows(saved, 2), [(3, 4, 6, 7), (8, 9, 11, 20)])
        for count in (0, 3):
            with self.assertRaises(ValueError):
                windows(saved, count)
        self.assertEqual(windows(saved, 4, [6, 11]), [(2, 3, 4, 6), (7, 8, 9, 11)])
        for ends in ([], [4], [6, 7], [6, 6], [11, 6], [5], [21]):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                windows(saved, 4, ends)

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

    def test_drift_groups_positions_by_seed_before_window_delta(self):
        # 第一对有三个中盘位置，第二对只有一个，仍各占一半。两份权重仅在第一对判反。
        plies = torch.tensor([[20, 21, 22, 60], [20, 20, 60, 61]])
        scores = torch.full((2, 4, 2, 4), 40., dtype=torch.double)
        scores[1, :2, 0, 1:] = -40.
        scores[1, :, 1, 3] = -40.
        labels = torch.zeros_like(plies)
        values = metrics(scores, labels, drift=True)
        groups = [(1, 2, 3, 4), (5, 6, 7, 8)]
        initial, current = drift_report(groups, values, plies)
        self.assertEqual(current["versions"], groups[1])
        self.assertEqual(current["all"]["positions"], 8)
        self.assertEqual(current["ply1_20"]["positions"], 3)
        mid = current["ply21_60"]
        self.assertEqual((mid["pairs"], mid["positions"]), (2, 4))
        self.assertEqual(mid["brier_by_version"], [.5, .5, 0., 0.])
        self.assertEqual(mid["wrong99_counts"], [3, 3, 0, 0])
        self.assertEqual(mid["delta_brier"], .25)
        self.assertAlmostEqual(mid["paired_se"], .25)
        self.assertEqual(mid["wrong99"], .25)
        self.assertEqual(mid["saturated"], 1.)
        late = current["ply61_plus"]
        self.assertEqual((late["pairs"], late["positions"]), (1, 1))
        self.assertEqual(late["delta_brier"], 1.)
        self.assertIsNone(late["paired_se"])
        self.assertEqual(initial["all"]["brier"], 0.)
        no_late = drift_report(groups, values, plies.clamp_max(60))
        self.assertNotIn("ply61_plus", no_late[0])
        json.dumps(no_late, allow_nan=False)

    def test_replay_uses_turn_before_move_and_keeps_original_output(self):
        n = 2 * PER_SIDE
        states = [dict(actor=1 + i % 2, ply=20 + i, winner=1 if i == n else None)
                  for i in range(n + 1)]
        game = dict(seed=1, replay="sample.jsonl.gz", steps=n, winner=1)
        with tempfile.TemporaryDirectory() as temp, patch("training.tests.probe_value_head.Environment") as env:
            folder = Path(temp)
            with gzip.open(folder / game["replay"], "wt", encoding="utf-8") as writer:
                for i in range(n):
                    writer.write(json.dumps(dict(step=i + 1, actor=states[i]["actor"], command={},
                                                 after=states[i + 1])) + "\n")
            engine = env.return_value.__enter__.return_value
            engine.call.side_effect = states * 2
            engine.encode.return_value = None, "position"
            old = list(replay(folder, game))
            current = list(replay(folder, game, with_ply=True))
        self.assertEqual(old, [("position", 0), ("position", 2)] * PER_SIDE)
        self.assertEqual(current, [(*row, 20 + i) for i, row in enumerate(old)])
