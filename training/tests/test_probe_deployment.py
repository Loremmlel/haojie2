"""同牌落点对照的公开分支、软目标和留出隔离。"""

import unittest

import numpy as np
import torch

from training.haojie.model import Network
from training.haojie.native import Environment
from training.tests.helpers import tiny_config
from training.tests.probe_deployment import (
    Position, choose_sites, collect, compare, paired_returns, perspective, targets,
)


class DeploymentProbeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_equal_values_do_not_move_prior_and_untried_sites_keep_odds(self):
        p = torch.tensor([[.05, .15, .1, .3, .25, .15]])
        ids = torch.tensor([[1, 4, 5, 0]])
        baseline = p.gather(1, ids)
        full, local = targets(p, ids, torch.full((1, 4), -.25))
        torch.testing.assert_close(full, p)
        torch.testing.assert_close(local, baseline / baseline.sum())
        full, local = targets(p, ids, torch.tensor([[.1, .4, -.3, .9]]))
        self.assertAlmostEqual(float(full[0, 3] / full[0, 2]), 3., places=5)
        torch.testing.assert_close(full.gather(1, ids) / full.gather(1, ids).sum(), local)
        self.assertGreater(float(full[0, 0]), .05)
        self.assertEqual(perspective(.75, 1, 2), -.75)
        self.assertEqual(perspective(.75, 2, 2), .75)

    def test_sibling_selection_and_truncation_leave_referee_alone(self):
        prior = np.arange(1, 10) / 45
        a = choose_sites(prior, np.random.default_rng(152))
        self.assertEqual(len(set(a)), 4)
        np.testing.assert_array_equal(a, choose_sites(prior, np.random.default_rng(152)))
        with Environment(88) as env:
            net = Network(tiny_config()).float().eval()
            initial = env.call("snapshot")
            pos = Position(env, env.call("info"))
            # 只给一条命令无法走到 t+2。该组不得把截断当作和棋或训练标签。
            self.assertIsNone(paired_returns(net, None, pos, [dict(type="summon", ultimate=False)],
                                             np.array([[122], [309]])))
            self.assertEqual(initial, env.call("snapshot"))

    def test_pilot_uses_one_row_per_game_and_preserves_frozen_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            model = Network(tiny_config()).float().eval()
            saved = {k: t.clone() for k, t in model.state_dict().items()}
            rows = collect(model, range(710, 718))
            self.assertGreaterEqual(len(rows), 4)
            self.assertLessEqual(len(rows), 8)
            self.assertTrue(all(r.scores.shape == (3, 4) for r in rows))
            self.assertTrue(all(np.isfinite(r.scores).all() and np.isfinite(r.short).all() for r in rows))
            report = compare(model, rows, 1)
            self.assertEqual(report["train"] + report["held_out"], len(rows))
            self.assertEqual(set(report["fit"]), {"full", "conditional", "combined"})
            self.assertEqual(report["fit"]["full"]["vs_full"], 0.)
            self.assertLessEqual(report["flips"], report["comparable"])
            for key, t in model.state_dict().items():
                self.assertTrue(torch.equal(t, saved[key]))


if __name__ == "__main__":
    unittest.main()
