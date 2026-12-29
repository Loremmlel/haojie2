"""监控只读冻结根。用可手算的小局面覆盖换手、空窗和跨保存点恢复。"""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from training.haojie.runtime.storage import GameBuffer, Replay
from training.tests.helpers import empty_bundle
from training.haojie.runtime.value_monitor import ValueMonitor, record_teacher


class ValueMonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.monitor = ValueMonitor(self.path)
        self.meta = GameBuffer(dict(id=7, opponent="self")).metadata

    def observe(self, actor, ply, v, q=None):
        row = dict(actor=actor, ply=ply, version=17, wdl=[(1+v)/2, 0, (1-v)/2])
        if q is not None:
            row.update(root_return_sum=q * 24, simulations=24)
        self.meta["steps"] += 1
        self.monitor.observe(self.meta, dict(sample=row, deep=q is not None, boundaries=8,
                                             steps=self.meta["steps"]))
        self.meta["predictions"].setdefault(ply, (actor, row["wdl"]))

    def finish(self, winner):
        self.meta["winner"] = winner
        self.monitor.finish(self.meta, 28)

    def test_policy_by_phase_uses_only_joint_measurements(self):
        from training.tests.probe_phases import analyze

        self.observe(1, 4, .5)
        for i, ply in enumerate([10, 10, 11, 21, 41, 61], 1):
            row = dict(actor=1, ply=ply, wdl=[.25, .5, .25], policy_target_entropy=.5 * i,
                       policy_kl=.125 * i)
            self.monitor.observe(self.meta, dict(sample=row, steps=i + 1))
        self.finish(None)
        record = json.loads((self.path / "value-monitor.jsonl").read_text(encoding="utf8"))
        policy = record["policy_by_phase"]
        self.assertEqual(list(policy), ["1-10", "11-20", "21-40", "41-60", "61+"])
        self.assertEqual(policy["1-10"], dict(positions=2, target_entropy_sum=1.5, kl_sum=.375))
        self.assertIsNone(record["brier"])
        report = analyze([record])["sources"]["full"]["1-10"]
        self.assertNotIn("v", report)
        self.assertEqual(report["truncated_positions"], 3)
        self.assertEqual(report["policy"]["cross_entropy"], .9375)

    def test_phase_calibration_weights_games_and_respects_actor(self):
        from training.tests.probe_phases import analyze

        self.observe(1, 2, 1., .5)
        self.observe(2, 2, -1., -.5)
        self.finish(1)
        self.meta = GameBuffer(dict(id=8, opponent="self")).metadata
        self.observe(2, 2, -1., 0.)
        self.finish(2)
        rows = list(map(json.loads, self.monitor.log.read_text(encoding="utf8").splitlines()))
        recent = analyze(rows, from_game=8)
        self.assertEqual(recent["excluded"], {"before_game": 1})
        opening = recent["sources"]["full"]["1-10"]
        self.assertEqual((opening["games"], opening["observed_p1"], opening["v"]["brier"]), (1, 0., 1.))
        phase = analyze(rows)["sources"]["full"]["1-10"]
        self.assertEqual((phase["games"], phase["roots"]), (2, 3))
        self.assertEqual(phase["v"]["brier"], .5)
        self.assertEqual(phase["v"]["ece"], .5)
        self.assertEqual(phase["q"]["brier"], (.25**2 + .5**2) / 2)
        self.assertEqual(phase["observed_p1"], .5)
        self.assertEqual(phase["v"]["mean_p1"], 1.)
        self.assertEqual(phase["q"]["mean_p1"], .625)
        self.assertNotIn("policy", phase)

    def test_actor_flip_and_paired_roots(self):
        self.observe(1, 9, -1., .5)
        self.observe(2, 9, -1., 0.)  # 反应换决策方，不是新的回合首根。
        self.observe(1, 10, 0.)
        self.observe(2, 10, 0., -.5)
        self.assertEqual(self.monitor.report()["games"], 0)
        self.finish(1)
        r = self.monitor.report()
        self.assertEqual(r["games"], 1)
        self.assertEqual(r["recent"][0]["p1"], .5)
        self.assertEqual(r["wrong99"], .25)
        self.assertEqual(r["saturated"], .5)
        self.assertEqual(r["brier"], .375)
        self.assertEqual(r["live"]["gap"], 1.)
        self.assertEqual(r["first"], dict(roots=1, games=1, before=1., after=.0625))
        self.assertAlmostEqual(r["deep"]["before"], 1.25/3)
        self.assertAlmostEqual(r["deep"]["after"], .375/3)
        detail = json.loads(self.monitor.log.read_text(encoding="utf-8"))
        self.assertEqual(detail["plies"], [[9, 2, .5], [10, 2, .5]])
        self.assertEqual([d["first"] for d in detail["returns"]], [True, False, False])
        self.assertEqual(detail["returns"][0]["simulations"], 24)
        self.assertNotIn("learner", detail)
        self.assertNotIn("opponent_version", detail)
        self.assertNotIn("value_monitor", self.meta)
        self.assertEqual(self.meta["predictions"][9], (1, [0., 0, 1.]))

    def test_unknown_result_and_no_comparison(self):
        self.observe(2, 1, -1., .5)
        self.finish(None)
        self.assertEqual(self.monitor.report()["games"], 0)
        self.assertIsNone(json.loads(self.monitor.log.read_text())["brier"])
        self.meta = GameBuffer(dict(id=9, opponent="history")).metadata
        self.observe(2, 2, .5)
        self.finish("draw")
        r = self.monitor.report()
        self.assertEqual(r["brier"], .0625)
        self.assertIsNone(r["wrong99"])
        self.assertIsNone(r["deep"]["before"])
        self.assertEqual(r["deep"]["roots"], 0)
        self.assertEqual(r["live"]["roots"], 1)
        legacy = json.loads(self.monitor.log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertIsNone(legacy["learner"])
        self.assertIsNone(legacy["opponent_version"])

    def test_history_log_separates_frozen_opponent_from_learning_root(self):
        for index, winner in enumerate((2, None)):
            game = dict(id=10 + index, opponent="history", learner=2, version=9)
            self.meta = GameBuffer(game).metadata
            self.observe(2, 1, .5, .25)
            self.finish(winner)
        rows = list(map(json.loads, self.monitor.log.read_text(encoding="utf-8").splitlines()))
        self.assertEqual([r["winner"] for r in rows], [2, None])
        for row in rows:
            self.assertEqual((row["learner"], row["opponent_version"]), (2, 9))
            self.assertEqual(row["returns"][0]["version"], 17)
        self.assertEqual(self.monitor.report()["games"], 1)

    def test_teachers_use_draw_time_values_and_equal_game_weight(self):
        self.observe(1, 3, .8, 0.)
        record_teacher(self.meta, 1, .8, .4)
        record_teacher(self.meta, 2, -.8, -.4)
        self.observe(2, 3, 0., -1.)
        self.finish(2)
        self.meta = GameBuffer(dict(id=8, opponent="self")).metadata
        self.observe(1, 1, 0.)
        record_teacher(self.meta, 1, 0., 0.)
        self.finish("draw")
        self.meta = GameBuffer(dict(id=9, opponent="self")).metadata
        self.observe(1, 1, 0.)
        record_teacher(self.meta, 1, 1., 1.)
        self.finish(None)
        data = ValueMonitor(self.path, self.monitor.snapshot()).report()["teacher"]
        self.assertEqual((data["games"], data["draws"]), (2, 3))
        self.assertAlmostEqual(data["before"], .81 / 2)
        self.assertAlmostEqual(data["after"], .49 / 2)

    def test_multistep_and_q_compare_separately_at_sample_time(self):
        self.observe(2, 1, 0.)
        writer = GameBuffer(self.meta["game"])
        writer.sample(empty_bundle(), [], 2, 1)
        writer.transition(dict(ply=1, winner=None, metrics=[0.] * 4))
        replay = Replay(games=[writer.flush()])
        writer.metadata["value_monitor"] = self.meta["value_monitor"]
        writer.sample(empty_bundle(), [], 1, 3, wdl=[1., 0., 0.])
        writer.sample(empty_bundle(), [], 2, 5, wdl=[1., 0., 0.], deep_q=-1.)
        rng = np.random.default_rng(37)
        # 一号方胜分只看 t+2 为 1。纯胜负端点保持不变，比较 Q 前后与校准前后。
        replay.batch(1, rng, deep_value_mix=1.)
        replay.batch(1, rng, deep_value_mix=0.)
        writer.sample(empty_bundle(), [], 2, 7, wdl=[1., 0., 0.], deep_q=1.)
        self.finish(2)
        data = ValueMonitor(self.path, self.monitor.snapshot()).report()
        self.assertEqual(data["consistency_target"], "uniform_1_6_conditional_t2")
        self.assertEqual(data["teacher"], dict(games=1, draws=1, before=.5**2, after=1.))
        self.assertEqual(data["multistep"], dict(
            games=1, draws=2, before=1., after=(1. + .5**2)/2))
        detail = json.loads(self.monitor.log.read_text(encoding="utf-8"))
        self.assertNotIn("shadow", detail)
        self.assertEqual(detail["calibration"], dict(
            draws=2, before=(1. + .5**2)/2, after=(1. + .5**2)/2))
        self.assertEqual((detail["training_version"], detail["search_version"]), ("v9.11", "v9.6"))
        self.assertEqual(detail["multistep"]["draws"], 2)

    def test_partial_game_survives_resume_and_is_weighted_once(self):
        self.meta["steps"] = 27
        self.meta["predictions"][2] = (2, [0., 0., 1.])
        self.observe(2, 2, .25, .5)
        self.monitor = ValueMonitor(self.path, self.monitor.snapshot())
        self.observe(1, 3, -.25, -.5)
        self.finish(2)
        self.meta = GameBuffer(dict(id=8, opponent="self")).metadata
        self.observe(1, 1, 1.)
        self.finish(2)
        r = self.monitor.report()
        self.assertEqual(r["brier"], (.375**2 + 1)/2)
        self.assertEqual(r["first"]["roots"], 1)
        self.assertEqual(r["live"]["roots"], 2)
        self.assertTrue(r["recent"][1]["partial"])
        self.assertEqual(r, ValueMonitor(self.path, self.monitor.snapshot()).report())

    def test_exclusions_bounded_windows_and_log_failure(self):
        for key in ("warmup", "course"):
            self.meta = GameBuffer(dict(id=1, opponent="self", **{key: True})).metadata
            self.observe(1, 1, 1., 0.)
            self.finish(1)
        self.assertEqual(self.monitor.report()["live"]["roots"], 0)
        self.assertFalse(self.monitor.log.exists())
        self.monitor.log = self.path  # 模拟诊断文件不可写，不中断正式计数。
        for i in range(65):
            self.meta = GameBuffer(dict(id=i, opponent="self")).metadata
            for j in range(16):
                self.observe(1, j, -1. if i > 60 else 1., .25)
            self.finish(1)
        r = self.monitor.report()
        self.assertEqual(r["games"], 64)
        self.assertEqual(r["live"]["roots"], 1024)
        self.assertEqual(r["recent"][-1]["game"], 1)
        self.assertEqual(r["top4_share"], 1.)
        self.assertTrue(r["error"])
