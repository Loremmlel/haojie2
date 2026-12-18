"""校准探针只比较同批根，整局留出。"""

import math
import unittest

from training.tests.probe_calibration import analyze, branch, scale


def root(ply=10, **changes):
    return dict(dict(ply=ply, actor=1, version=200, v=0., q=1., simulations=16), **changes)


def game(number, *roots, **changes):
    row = dict(game=number, training_version="v9.6", search_version="v9.6", value_temperature=1.5,
               updates=300, kind="full", winner=1, partial=False, start_step=1,
               returns=roots, deep=dict(roots=len(roots)))
    return dict(row, **changes)


def report(*rows):
    before = game(1, root(version=90), updates=100)
    return analyze([before, *rows], version="v9.6", holdout_updates=200, lanes=2)


class CalibrationTests(unittest.TestCase):
    def test_resume_discards_only_the_specified_failed_tail(self):
        rows = [game(1, updates=100), game(2, updates=109), game(3, updates=119),
                game(3, updates=102), game(2, updates=122)]
        self.assertEqual(list(branch(rows, "v9.6", 100)), [rows[0], *rows[3:]])
        for log, point in ((rows, None), (rows, 105), (rows[:2], 100),
                           (rows + [game(4, updates=104)], 100), (rows + [game(1)], 100)):
            with self.assertRaises(ValueError):
                list(branch(log, "v9.6", point))

    def test_fit_excludes_holdout_and_proxy_uses_each_future_phase(self):
        # 20 ply 的 V 和 21 ply 的 Q 各自反向。每段只有一根，最优温度在网格两端。
        fit = game(1, root(20, v=-.8, q=.8, version=90), root(21, v=.8, q=-.8, version=90),
                   updates=100)
        test = game(4, root(19, v=.8, q=.8), plies=[[19, 1, .5], [20, 1, .9], [21, 1, .9]],
                    calibration=dict(draws=2, before=.3, after=.1))
        opposite = game(5, root(20, v=.8), root(21, v=-.8), root(61, v=.8, q=.8),
                        calibration=dict(draws=1, before=.3, after=.3))
        args = dict(version="v9.6", holdout_updates=200, lanes=2)
        data = analyze([fit, test, opposite], **args)
        temps = data["fitted"]
        self.assertEqual(temps, analyze([fit, test], **args)["fitted"])
        self.assertEqual((temps["v"]["ply1_20"], temps["v"]["ply21_60"]), (6., 1.))
        self.assertEqual((temps["q"]["ply1_20"], temps["q"]["ply21_60"]), (1., 6.))
        late = data["holdout"]["ply61_plus"]
        self.assertEqual(late["v_phase"], late["v_global"])
        proxy = data["target_proxy"]["full"]["t2_vs_phase"]
        self.assertAlmostEqual(proxy["after"], (.5 - (scale(.8, 6) + .8) / 4) ** 2)
        actual = data["logged_calibration"]["full"]
        self.assertEqual((actual["games"], actual["draws"]), (2, 3))
        self.assertAlmostEqual(actual["delta"], -.1)
        self.assertAlmostEqual(actual["se"], .1)

    def test_future_proxy_uses_actual_actor_and_skips_missing_plies(self):
        data = report(game(4, root(ply=3, actor=2, q=-.2),
                           plies=[[1, 1, 0.], [3, 2, .9]]))
        series = data["target_proxy"]["full"]["brier"]
        self.assertAlmostEqual(series[0], (1 - (.25*.9 + .75*.6))**2)
        self.assertAlmostEqual(series[2], (1 - (.25*.75 + .75*.6))**2)

    def test_score_logit_and_protected_center(self):
        # 胜分 0.9 的赔率 9:1，温度 2 后为 3:1。
        self.assertAlmostEqual(scale(.8, 2), .5)
        self.assertAlmostEqual(scale(-.84, 2, .2), -.6)
        for value in (-1., -.2, 0., .1, 1.):
            self.assertEqual(scale(value, 1.5, .2), value)

    def test_actor_game_weight_and_draw(self):
        data = report(game(4, root(actor=2, v=.98, q=-1.)),
                      game(5, root(11), root(80), root(81)),
                      game(6, root(), winner="draw", kind="history"))["holdout"]
        full = data["full"]
        self.assertEqual((full["games"], full["roots"]), (2, 4))
        self.assertAlmostEqual(full["score_t1"]["brier"], (.99 ** 2 + .25) / 2)
        self.assertAlmostEqual(full["score_t1"]["nll"], -math.log(.01 * .5) / 2)
        self.assertEqual(full["score_t1"]["wrong99"], .5)
        self.assertEqual(full["center_t2"]["wrong99"], 0)
        self.assertEqual(full["q"]["brier"], 0)
        self.assertEqual((data["opening"]["roots"], data["late"]["roots"]), (1, 1))
        self.assertIsNone(data["history"]["q"]["wrong99"])
        self.assertAlmostEqual(data["history"]["q"]["nll"], -math.log(1e-8) / 2)

    def test_exclude_whole_games_across_cut_and_reject_mixed_logs(self):
        result = report(game(3, updates=199, winner=None), game(5, root()),
                        game(6, root(), root(version=199)), game(7, root(), partial=True),
                        game(8, root(), kind="endgame"), game(9, root()))
        self.assertEqual(result["excluded_through_game"], 5)
        self.assertEqual(result["excluded"]["overlap"], 2)
        self.assertEqual(result["holdout"]["full"]["roots"], 1)
        self.assertEqual(result["holdout"]["endgame"]["games"], 1)
        for invalid in (game(4, root()), game(5, root(), updates=299),
                        game(5, root(), value_temperature=2), game(5, root(q=1.1)),
                        game(5, root(), consistency_target="other")):
            with self.assertRaises(ValueError):
                report(game(4, root()), invalid)
