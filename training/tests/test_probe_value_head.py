"""冻结主干读出探针的分组、抽样与计分边界。"""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from training.haojie.runtime.storage import GameBuffer
from training.tests.helpers import empty_bundle
from training.tests.probe_value_head import PER_SIDE, measure, paired_splits, score_logits, selfplay, side_features


class ValueHeadProbeTests(unittest.TestCase):
    def test_paired_splits_drop_incomplete_pairs_and_reject_seed_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for i in range(1, 5):
                folder = directory / f"round-{i}"
                folder.mkdir()
                (folder / "round.json").write_text(json.dumps(dict(version=i, round_index=i)))
                rows = [dict(version=i, difficulty="easy", seed=i % 3, pair=0, learner=p, winner=1)
                        for p in (1, 2)]
                rows.append(dict(rows[0], pair=1, seed=100 + i))
                (folder / "results.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(list(map(len, paired_splits(directory, 1, 2, 3))), [1, 1, 1])
            with self.assertRaisesRegex(ValueError, "种子重复"):
                paired_splits(directory, 1, 2, 4)

    def test_selfplay_balances_decision_owners_and_excludes_forks(self):
        writer = GameBuffer(dict(id=1, opponent="self"))
        for actor in [1] * (2 * PER_SIDE) + [2] * PER_SIDE:
            writer.sample(empty_bundle(), [], actor, 1)
            writer.transition(dict(ply=1, winner=None, metrics=[0.] * 4))
        data = writer.flush()
        data["metadata"].update(status="terminal", winner=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "game-000001.pt"
            torch.save(data, path)
            self.assertEqual([label for _, label in selfplay([path])], [2] * PER_SIDE + [0] * PER_SIDE)
            writer.game["endgame"] = True
            torch.save(data, path)
            self.assertEqual(list(selfplay([path])), [])

    def test_pooling_ignores_neutral_dead_snapshot_and_padding(self):
        x = torch.arange(1, 9).float().view(1, 8, 1)
        states = torch.zeros((1, 8, 128))
        states[0, :, 2] = torch.tensor([1, 1, -1, 0, 1, -1, 1, -1])
        states[0, :6, 14] = 1
        states[0, 4, 4] = 1
        ids = torch.tensor([2, 2, 3, 2, 2, 2, 2, 2]).view(1, 8, 1)
        mask = torch.ones(1, 8, dtype=torch.bool)
        mask[0, 5] = False
        self.assertEqual(side_features(x, states, mask, ids).tolist(), [[1.5, 3, 0, 0, 0, 0, 3, 3]])

    def test_temperature_uses_calibration_labels_only(self):
        logits = torch.tensor([[0., 0., 0.], [50., 3., -50.], [0., 1., 2.]])
        p = logits.double().softmax(1)
        torch.testing.assert_close(score_logits(logits).sigmoid(), p[:, 0] + .5 * p[:, 1])
        labels = torch.tensor([2, 0, 2])
        a, _ = measure(logits, logits, labels, labels)
        b, _ = measure(logits, logits, labels, 2 - labels)
        self.assertEqual(a["temperature"], b["temperature"])
        self.assertLess(a["nll"], b["nll"])
