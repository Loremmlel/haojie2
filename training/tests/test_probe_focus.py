"""多来源合法攻击、未来单位目标和留局统计。"""

import unittest

import torch

from training.haojie.runtime.storage import GameBuffer
from training.tests.helpers import empty_bundle
from training.tests.probe_focus import Units, features, fit, positions, summarize


def trajectory():
    writer = GameBuffer(dict(id=3, opponent="self"))
    state = empty_bundle(8)
    state[0][0, 13] = 1
    state[0][3:, 2] = (1, 1, -1, -1, 1)
    state[3][3:5, 5, 7] = 1
    state[3][3, 4, 7] = 1
    state[3][7, 6, 7] = 1
    for ply in (5, 5, 6):
        writer.sample(state, [], 1, ply, unit_ids=["a", "b", "x", "y", None])
        writer.transition(dict(ply=ply + 1, metrics=[0.] * 4,
                               unit_hp={"a": 1., "y": .5} if ply == 5 else {"y": 1.},
                               winner=1 if ply == 6 else None))
    return writer.flush()


class FocusTests(unittest.TestCase):
    def test_masked_attackers_and_unit_mass(self):
        class Encoder:
            def encode(self, board, *args, **kwargs):
                return (board, None), None, None

        data = features(Encoder(), [positions(trajectory())])
        self.assertEqual(data.incoming.tolist(), [0., 0., 2., 0.])
        self.assertAlmostEqual(data.sources[2, 2].item(), 2**.5)
        self.assertEqual(data.uniform.tolist(), [.25] * 4)
        self.assertEqual(data.directed.tolist(), [0., 0., 1., 0.])
        frozen = torch.nn.Linear(128, 2)
        previous = frozen.weight.detach().clone()
        head = fit(frozen, data, 7, extra=True, mix=1., edges=.5)
        self.assertTrue(torch.equal(frozen.weight, previous))
        self.assertGreater(head.weight[:, 128:].abs().sum().item(), 0.)

    def test_attack_sources_and_short_vs_response(self):
        data = trajectory()
        (_, valid, enemy, edges, labels, ply), = positions(data)
        self.assertEqual(ply, 5)
        self.assertEqual(valid.nonzero().flatten().tolist(), [3, 4, 5, 6])
        self.assertEqual(enemy.nonzero().flatten().tolist(), [5, 6])
        self.assertEqual(edges.nonzero().tolist(), [[3, 5], [4, 5]])
        self.assertEqual(labels[:, 0].tolist(), [[1., 1.], [0., 0.]])
        self.assertEqual(labels[:, 3].tolist(), [[1., .5], [1., 1.]])
        data["metadata"]["game"]["opponent"] = "hard"
        self.assertFalse(list(positions(data)))

    def test_partial_and_missing_boundary(self):
        data = trajectory()
        del data["metadata"]["unit_hp"][6]
        self.assertFalse(list(positions(data)))
        data["chunks"][0]["steps"][0] = 1
        with self.assertRaises(ValueError):
            list(positions(data))

    def test_pair_by_game_not_by_unit(self):
        games = torch.tensor([0, 0, 1])
        rows = Units(None, None, torch.ones(3, dtype=torch.bool), torch.full((3,), 2),
                     torch.zeros(3, 2), torch.ones(3, 2), games, torch.full((3,), 30), None, None)
        pred = games.expand(2, 2, 3).transpose(1, 2).float()
        report = summarize(rows, dict(t2=pred, t1=torch.zeros_like(pred)))
        self.assertEqual(report["focus"]["t2"]["brier"], .5)
        self.assertEqual(report["focus"]["t1"]["delta"], -.5)
        self.assertEqual(report["all_t2"]["t1"]["delta"], .5)
        self.assertNotIn("response", report)
