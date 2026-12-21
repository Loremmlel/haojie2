"""同牌落点对照的公开分支、软目标和留出隔离。"""

import unittest

import numpy as np
import torch

from training.haojie.model import Network
from training.haojie.native import Environment
from training.tests.helpers import tiny_config
from training.tests.probe_deployment import (
    DeploymentReadout, Position, batch_data, choose_sites, collect, compare, paired_returns,
    perspective, supervision, targets,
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
        rng = np.random.default_rng(152)
        other = np.random.default_rng(152)
        a = choose_sites(prior, rng)
        b = choose_sites(prior, other, include_top=True)
        self.assertEqual(len(set(a)), 4)
        self.assertEqual(len(set(b)), 4)
        self.assertIn(prior.argmax(), b)
        np.testing.assert_array_equal(a[[0, 2, 3]], b[[0, 2, 3]])
        self.assertEqual(rng.bit_generator.state, other.bit_generator.state)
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
            defaults = compare(model, rows, 1)
            self.assertEqual(defaults["rollouts"], 2)
            self.assertEqual(set(defaults["fit"]), {"full", "conditional", "combined"})
            report = compare(model, rows, 1, ablation=True, rollouts=1)
            self.assertEqual(report["train"] + report["held_out"], len(rows))
            self.assertEqual(set(report["fit"]), {
                "full", "conditional", "combined", "sharp", "relative",
                "half_prior", "no_prior", "wide64", "cross",
            })
            self.assertEqual(report["fit"]["full"]["vs_full"], 0.)
            self.assertEqual(report["fit"]["combined"]["vs_combined"], 0.)
            self.assertLessEqual(report["top_compared"], len(rows))
            self.assertAlmostEqual(report["rollout_vs_prior"],
                                   report["rollout_advantage"] - report["prior_advantage"])
            self.assertTrue(all(np.isfinite(v) for fit in report["fit"].values() for v in fit.values()))
            self.assertLessEqual(report["flips"], report["comparable"])
            for key, t in model.state_dict().items():
                self.assertTrue(torch.equal(t, saved[key]))
            with self.assertRaises(ValueError):
                compare(model, rows, 1, rollouts=3)

            batch = batch_data(rows)
            baseline = model.decode(batch.context, *batch.options)
            rng = torch.get_rng_state()
            self.assertFalse(batch.entities.requires_grad)
            self.assertTrue(batch.padding.any())
            for mode in ("wide64", "cross"):
                head = DeploymentReadout(model, mode)
                self.assertTrue(torch.equal(head(batch), baseline))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            # 给新增通路非零读出，检查注意力不会使用填充实体。
            with torch.no_grad():
                head.readout.weight.fill_(1)
                before = head(batch)
                batch.entities[batch.padding] = 1000.
                torch.testing.assert_close(head(batch), before)

            # 只使用第一条随机带时，替换其余带不能改变训练损失。
            logits = batch.prior.clamp_min(1e-20).log().requires_grad_()
            for mode in ("sharp", "relative", "half_prior", "no_prior"):
                loss = supervision(batch, logits, mode, 1)
                batch.scores[:, 1:] *= -1
                torch.testing.assert_close(supervision(batch, logits, mode, 1), loss)
            batch.scores.zero_()
            for mode in ("sharp", "relative", "half_prior", "no_prior"):
                grad, = torch.autograd.grad(supervision(batch, logits, mode, 1), logits)
                torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
