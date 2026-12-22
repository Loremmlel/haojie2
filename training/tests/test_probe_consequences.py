import unittest

import numpy as np
import torch

from training.haojie.runtime.compute import unit_objective
from training.haojie.runtime.storage import GameBuffer
from training.tests.helpers import empty_bundle
from training.tests.probe_consequences import combined_loss, observed_boundaries, original_loss, ownership


class ConsequenceTests(unittest.TestCase):
    def test_production_matches_selected_ablation_and_gradient(self):
        valid = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 0], [0]*4], dtype=torch.bool)
        sides = torch.tensor([[1, 1, -1, -1]]*3)
        links = torch.zeros(3, 4, 4)
        links[0, :2, 2] = links[0, 1, 3] = links[1, 0, 2] = 1
        error = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
        args = (error, valid, sides, links)
        actual = unit_objective(*args)
        reference = .5 * (original_loss(*args) + combined_loss(*args))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, error)[0],
                                   torch.autograd.grad(reference, error)[0], rtol=0, atol=0)

    @staticmethod
    def trajectory():
        writer = GameBuffer(dict(id=1, opponent="self"))
        for ply, actor, sides in [(5, 1, (1, -1)), (6, 2, (-1, 1)), (7, 1, (-1, -1))]:
            state = empty_bundle(5)
            state[0][3:, 2] = sides
            writer.sample(state, [], actor, ply, unit_ids=["u62", "u45"])
            writer.transition(dict(ply=ply+1, metrics=[0]*4, winner=2 if ply == 7 else None,
                                   unit_hp={"u62": .8, "u45": 1.}))
        return writer.flush()

    def test_reconstructs_only_observed_sides_without_mutating_old_game(self):
        raw = self.trajectory()
        new = ownership(observed_boundaries(raw))
        self.assertEqual(new["metadata"]["unit_hp"], {6: {1: .8, -2: 1.}, 7: {-1: .8, -2: 1.}})
        np.testing.assert_array_equal(new["chunks"][0]["units"].reshape(3, 5)[:, 3:],
                                      [[1, -2], [1, -2], [-1, -2]])
        self.assertIn(8, raw["metadata"]["unit_hp"])
        self.assertGreaterEqual(raw["chunks"][0]["units"].min(), 0)

    def test_rejects_gaps_and_bound_keys(self):
        raw = self.trajectory()
        raw["chunks"][0]["steps"][1] = 0
        with self.assertRaisesRegex(ValueError, "中间命令"):
            ownership(raw)
        raw["metadata"]["unit_keys"]["1:u62"] = 3
        with self.assertRaisesRegex(ValueError, "v9.10"):
            ownership(raw)
