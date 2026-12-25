"""学习观测按实际完成的更新计数，定期状态和保存共用同一批主机读数。"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie.runtime.compute import LearningMetrics
from training.haojie.runtime.gpu import Executor, Local
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample
from training.haojie.runtime.trainer import Trainer
from training.tests.helpers import empty_bundle, make_compute, tiny_trainer_config


def terminal(game):
    return TrainingSample(empty_bundle(), [], np.array([1., 0., 0.], np.float32), 1.,
                          np.zeros(4, np.float32), False, True, False, terminal_game=game)


class LearningMetricsTests(unittest.TestCase):
    def test_spike_uses_matching_step_instead_of_independent_interval_peaks(self):
        engine = make_compute(width=16)
        head = engine.model.value[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(head.bias.new_tensor([5., 0., 0.]))
        handle = head.bias.register_hook(lambda g: torch.full_like(g, 64.))
        engine.update([terminal(3), terminal(0)])
        handle.remove()
        step = engine.stats["updates"]
        first = engine.stats["loss"].copy()
        engine.update([replace(terminal(4), wdl=np.array([0., 0., 1.], np.float32))])
        report = engine.learning_metrics.report(advance=True)["interval"]
        peak = report["gradient_spike"]
        self.assertGreater(report["peak"]["terminal_raw"], first["terminal_raw"])
        self.assertEqual(peak["updates"], step)
        self.assertEqual(peak["terminal_games"], [0, 3])
        self.assertEqual(peak["loss"], first)
        self.assertGreater(peak["top_parameters"]["value.2.bias"], .99)
        self.assertNotIn("gradient_spike", engine.learning_metrics.report()["interval"])

    def test_gradient_probe_uses_one_dropout_draw_and_never_steps(self):
        self.check_gradient_probe("cpu", torch)

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "需要 Intel XPU")
    def test_gradient_probe_tracks_the_xpu_dropout_stream(self):
        self.check_gradient_probe("xpu", torch.xpu)

    def check_gradient_probe(self, device, rng):
        from training.tests.probe_gradients import gradients

        engine = make_compute(width=16, device=device)
        batch = [terminal(1), replace(terminal(2), terminal=False, consistency=True,
                                      value_weight=.05, aux_valid=True)]
        state = rng.get_rng_state()
        trace = dict(norms=[], spikes=[])
        joint, _, hard, future, policy, aux, *_ = gradients(engine, batch, trace=trace, threshold=1e-8)
        self.assertEqual(trace["spikes"][0]["norms"]["joint"], joint)
        self.assertEqual(trace["spikes"][0]["terminal_games"], [1])
        self.assertGreater(sum(trace["spikes"][0]["top_parameters"].values()), 0)
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertFalse(engine.optimizer.state)
        self.assertTrue(min(hard, future, aux) > 0)
        self.assertEqual(policy, 0.)
        rng.set_rng_state(state)
        engine.update(batch)
        self.assertAlmostEqual(joint, engine.stats["loss"]["gradient_norm"], delta=joint * 1e-4)

    def test_sparse_weight_changes_only_the_terminal_term_and_preserves_raw_ce(self):
        engine = make_compute(width=16)
        with torch.no_grad():
            engine.model.value[-1].weight.zero_()
            engine.model.value[-1].bias.zero_()
        hard = replace(terminal(1), value_weight=.25)
        soft = replace(hard, terminal=False, consistency=True, value_weight=.05)
        engine.update([hard] + [soft] * 31)
        loss = engine.stats["loss"]
        for field, coefficient in (("terminal_raw", 1.), ("terminal", .25), ("consistency", .05), ("value", .3)):
            self.assertAlmostEqual(loss[field], coefficient * np.log(3), places=5)
        self.assertEqual(loss["gradient_scale"], min(1., 1. / (loss["gradient_norm"] + 1.e-6)))
        self.assertEqual(engine.learning_metrics.report()["interval"]["peak"]["terminal_raw"], loss["terminal_raw"])

    def test_per_step_means_peaks_and_two_scopes_of_game_counts(self):
        metrics = LearningMetrics()
        a, b = terminal(0), terminal(3)
        metrics.add([a, a, b, replace(b, course=True), replace(a, value_weight=0.)],
                    dict(value=.875, terminal=.5, terminal_raw=.5, consistency=.25, bootstrap=.125,
                         gradient_norm=2., gradient_scale=.5))
        first = metrics.report()
        metrics.add([a, a], dict(value=1., terminal=1., terminal_raw=2., consistency=0., bootstrap=0.,
                                 gradient_norm=1., gradient_scale=1.))
        metrics.add([replace(b, terminal=False, bootstrap=True)],
                    dict(value=.5, terminal=0., terminal_raw=0., consistency=0., bootstrap=.5,
                         gradient_norm=.5, gradient_scale=1.))
        data = metrics.report(advance=True)
        self.assertEqual(first["sum"]["value"], .875)
        self.assertEqual(first["interval"]["peak"]["value"], .875)
        self.assertEqual(data["sum"], dict(value=2.375, terminal=1.5, terminal_raw=2.5, consistency=.25,
                                           bootstrap=.625, gradient_norm=3.5, gradient_scale=2.5))
        interval = data["interval"]
        self.assertEqual(interval["mean"], {k: v / 3 for k, v in data["sum"].items()})
        self.assertEqual(interval["peak"], dict(value=1., terminal=1., terminal_raw=2., consistency=.25,
                                                bootstrap=.5, gradient_norm=2., gradient_scale=1.))
        for k, v in dict(steps=3, clipped=1, terminal_samples=5, terminal_games=3,
                         terminal_steps=2, single_game_steps=1).items():
            self.assertEqual((data[k], interval[k]), (v, v))
        self.assertEqual(interval["unique_games"], 2)
        empty = metrics.report(advance=True)["interval"]
        self.assertEqual((empty["steps"], empty["unique_games"]), (0, 0))
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["peak"])
        # 旧夹具没有局号，不能据此将同批其余真值归为单一对局。
        metrics.add([a, terminal(None)], first["sum"])
        next_report = metrics.report()
        self.assertEqual(next_report["steps"], 4)
        self.assertEqual(next_report["interval"]["unique_games"], 1)
        self.assertEqual(next_report["interval"]["single_game_steps"], 0)

    def test_only_successful_steps_and_status_advance_the_interval(self):
        cfg = tiny_trainer_config()
        with tempfile.TemporaryDirectory() as folder, patch(
            "training.haojie.model.kind_attributes", return_value=np.zeros((128, 16), np.float32)
        ):
            trainer = Trainer(folder, cfg)
            initial = dict(trainer.initial, stats={"updates": 72, "learning": {"steps": 72}},
                           published=0, history=[])
            ex = Executor(folder, cfg, initial)
            local = Local(Mock())

            def call(op, **kwargs):
                future = local.submit(op, **kwargs)
                local.execute_one(ex)
                return future.result()

            writer = GameBuffer(dict(id=0, opponent="self"))
            writer.sample(empty_bundle(), [], 1, 1)
            writer.transition(dict(ply=1, winner=1, metrics=[0.] * 4))
            row, = Replay(games=[writer.flush()]).batch(1, np.random.default_rng(77))
            self.assertEqual(row.terminal_game, 0)
            ex.update([replace(row, terminal=False, value_weight=0.)])
            with self.assertRaises(FloatingPointError):
                ex.update([replace(row, wdl=np.full(3, np.nan, np.float32))])
            with patch.object(ex.optimizer, "step", side_effect=RuntimeError("更新失败")):
                with self.assertRaisesRegex(RuntimeError, "更新失败"):
                    ex.update([row])
            self.assertNotIn("learning", ex.report())
            self.assertEqual(call("stats")["learning"]["steps"], 0)
            first = call("learn", batch=[row])["stats"]
            self.assertNotIn("learning", first)
            self.assertEqual(call("snapshot")["stats"]["learning"]["steps"], 1)
            second = call("learn", batch=[replace(row, terminal=False, consistency=True, value_weight=.05)])["stats"]
            published = call("stats")["learning"]
            self.assertEqual(published["interval"]["steps"], 2)
            for key, total in published["sum"].items():
                self.assertEqual(total, first["loss"][key] + second["loss"][key])
            self.assertEqual(call("stats")["learning"]["interval"]["steps"], 0)

            call("learn", batch=[row])
            snapshot = call("snapshot")
            trainer.stats.update(snapshot["stats"])
            with patch("training.haojie.runtime.trainer.atomic_json") as output, patch("builtins.print"):
                trainer.status("saved", time.perf_counter(), trainer.stats.copy())
            saved = output.call_args.args[1]["learning"]
            self.assertEqual((saved["steps"], saved["interval"]["steps"]), (3, 1))
            log = Path(folder) / "learning.jsonl"
            entry = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual(entry["updates"], 75)
            self.assertEqual(entry["peak"], saved["interval"]["peak"])
            with patch("pathlib.Path.open", side_effect=OSError("只读")), patch(
                "training.haojie.runtime.trainer.atomic_json"
            ) as output, patch("builtins.print"):
                trainer.status("saved", time.perf_counter(), trainer.stats.copy())
                self.assertEqual(output.call_args.args[1]["learning_error"], "只读")
            payload = trainer.checkpoint_snapshot({}, snapshot)
            self.assertNotIn("learning", payload["stats"])
            payload["stats"]["learning"] = saved
            with patch.object(torch, "load", return_value=payload):
                resumed = Trainer(folder, cfg, resume=True)
            self.assertNotIn("learning", resumed.stats)
            self.assertEqual(resumed.stats["updates"], 75)
