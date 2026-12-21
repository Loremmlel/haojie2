"""验证离线对照的抽样切点、目标温度和 AdamW 分组边界。"""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from training.haojie.runtime.storage import _consistency_target
from training.tests.probe_stability import aligned_games, scale_value_steps, temper, tempered_games


class StabilityTests(unittest.TestCase):
    def test_spans_share_the_same_future(self):
        games = ([], list(range(26)))
        for span, n in ((0, 9), (6, 17), (8, 22)):
            _, done = aligned_games(games, span, 22)
            self.assertEqual(done[:n], list(range(n)))
            self.assertEqual(done[n:], [22, 23, 24, 25])
        with self.assertRaises(ValueError):
            aligned_games(games, 8, 18)

    def test_only_live_predictions_change_temperature(self):
        wdl = [.7, .2, .1]
        game = dict(metadata=dict(game={}, predictions={4: (2, wdl)}))
        games = ([game], [game])
        for t in (1.25, 1.5, 1.75, 2., "adaptive"):
            live, done = tempered_games(games, t)
            self.assertIs(done[0], game)
            meta = live[0]["metadata"]
            target, _, _ = _consistency_target(meta, 1, 2, .75)
            ratio = 7 ** (1 / (1.75 if t == "adaptive" else t))
            np.testing.assert_allclose(target, [.8/(1+ratio), .2, .8*ratio/(1+ratio)], rtol=1e-6)
        self.assertEqual(game["metadata"]["predictions"][4], (2, [.7, .2, .1]))
        self.assertEqual(temper([0., .1, .9], 1.25), [0., .1, .9])

    def test_scaled_step_preserves_moments_and_decay(self):
        params = {k: torch.nn.Parameter(torch.ones(1)) for k in
                  ("value.2.weight", "blocks.0.qkv.weight", "live_query.weight", "norm.bias")}
        opt = torch.optim.AdamW([dict(params=list(params.values())[:2], weight_decay=.01),
                                 dict(params=list(params.values())[2:], weight_decay=0.)])
        for p in params.values():
            p.grad = torch.ones_like(p)
        opt.step()
        slots = [opt.state[p] for p in params.values()]
        scale_value_steps(SimpleNamespace(master=params, optimizer=opt), .5)
        for lr in (.001, .002):
            for group in opt.param_groups:
                group["lr"] = lr
            before = torch.stack(list(params.values())).detach()
            opt.step()
            delta = before - torch.stack(list(params.values())).detach()
            torch.testing.assert_close(delta[::2], delta[1::2] * .5, atol=2e-7, rtol=0.)
        for p, old in zip(params.values(), slots, strict=True):
            self.assertIs(opt.state[p], old)
            self.assertEqual(old["step"], 3)
