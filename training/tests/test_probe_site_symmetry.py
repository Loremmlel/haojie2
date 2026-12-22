"""验证纵轴消融不改变真实坐标、相对位移和冻结权重。"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.haojie.local_policy import relative_index
from training.haojie.model import Network
from training.haojie.native import FrozenHead
from training.tests.helpers import tiny_config
from training.tests.probe_deployment import batch_data, collect
from training.tests.probe_site_symmetry import (
    collect_sites, diverse_sites, fit, reflected_head, reflected_inputs, summarize_candidates,
)


class SiteSymmetryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28)
            self.net = Network(tiny_config()).float().eval()

    def test_reflection_only_changes_absolute_projection(self):
        net = self.net
        original = net.policy_weights()
        rows = collect(net, range(331, 339), include_top=True)
        self.assertGreaterEqual(len(rows), 4)
        batch = batch_data(rows)
        other = reflected_inputs(batch)
        mirror = reflected_head(net)
        idx = relative_index(batch.options[0], batch.context[0][..., 64:66])
        after = relative_index(other.options[0], other.context[0][..., 64:66])
        valid = batch.options[1][..., None] & (batch.context[0][:, None, :, 64] > 0)
        torch.testing.assert_close(idx[valid], after[valid])
        with torch.no_grad():
            torch.testing.assert_close(mirror.decode(batch.context, *batch.options),
                                       net.decode(other.context, *other.options))
        restored = reflected_inputs(other)
        torch.testing.assert_close(batch.options[0], restored.options[0])
        torch.testing.assert_close(batch.context[0], restored.context[0])
        report = fit(net, rows)
        self.assertEqual(report["train"] + report["test"], len(rows))
        self.assertTrue(np.isfinite(report["delta_q"]))
        np.testing.assert_array_equal(net.policy_weights(), original)

    def test_identical_reader_never_spends_rollouts(self):
        head = FrozenHead(0, self.net.policy_weights())
        with patch("training.tests.probe_site_symmetry.paired_returns") as rollout:
            rows = collect_sites(self.net, (head, head), range(401, 417))
        rollout.assert_not_called()
        self.assertEqual({1, 2}, {r["side"] for r in rows})
        self.assertTrue(all(not r["switched"] and r["delta"] == 0.
                            and r["back"] == r["after_back"] and r["far8"] == r["after_far8"]
                            for r in rows))

    def test_second_seat_and_observations_keep_original_candidate(self):
        prior = np.array([.2, .4, .1, .1, .2])
        pairs = diverse_sites(prior, np.random.default_rng(13))
        self.assertEqual(list(pairs[:3]), [1, 0, 4])
        self.assertNotIn(pairs[0], pairs[1:])
        head = FrozenHead(0, self.net.policy_weights())
        rows = collect_sites(self.net, (head, head), range(377, 381), diverse=True)
        self.assertGreaterEqual(len(rows), 2)
        self.assertTrue(any(np.any(r["offered_kept"]) for r in rows))
        for r in rows:
            used = r["selected"]
            np.testing.assert_array_equal(r["q"][used], r["offered"][used])
            np.testing.assert_array_equal(r["kept"][used], r["offered_kept"][used])
            if not used.all():
                np.testing.assert_array_equal(r["q"][~used], r["q"][~used][0])
        self.assertTrue(np.isfinite(summarize_candidates(rows)["q"]["se"]).all())


if __name__ == "__main__":
    unittest.main()
