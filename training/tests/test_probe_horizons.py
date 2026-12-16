"""跨回合诊断只比较完整、可配对的自对弈记录。"""

import unittest

from training.tests.probe_horizons import WEIGHTS, analyze, paired_errors, series


def game(number, plies, score, **changes):
    row = dict(game=number, updates=100 * number, training_version="v9.5", kind="full",
               partial=False, start_step=1, winner=1, truncation=None, steps=plies, positions=plies,
               plies=[[i + 1, 1, score] for i in range(plies)], deep={"roots": 0}, returns=[])
    return dict(row, **changes)


class HorizonTests(unittest.TestCase):
    def test_horizon_and_paired_windows(self):
        for name, weights in WEIGHTS.items():
            self.assertAlmostEqual(sum(weights), 1.)
            self.assertAlmostEqual(sum(i * w for i, w in enumerate(weights, 1)),
                                   3.5 if name == "uniform" else 3.4)
        # 仅第 2 ply 为 1。t=1 时只有 t+1 命中它，t=2 时所有未来项都为零。
        errors = dict(paired_errors([0, 1] + [0] * 6, 0))
        self.assertEqual(errors["opening_odd"][0], 0)
        self.assertEqual(errors["opening_odd"][1], .125 ** 2)
        self.assertEqual(errors["opening_even"][1], 0)
        self.assertEqual(errors["opening_both"][1], .125 ** 2 / 2)

    def test_q_uses_actor_and_equal_root_weights(self):
        row = game(1, 7, .5, positions=8, steps=8, deep={"roots": 2}, returns=[
            dict(ply=3, step=3, actor=2, q=1., simulations=24),
            dict(ply=3, step=4, actor=1, q=0., simulations=16),
        ])
        row["plies"][2][1] = 2
        data = series(row, .75)
        self.assertEqual(data["mean_v"][2], .5)
        self.assertEqual(data["mean_vq"][2], .3125)
        self.assertEqual(data["mean_vq"][3], .5)
        row["returns"][0]["step"] = 2
        with self.assertRaises(ValueError):
            series(row, .75)

    def test_split_and_game_weighting_exclude_other_sources(self):
        rows = [game(1, 7, 0., teacher=dict(draws=11, before=.3, after=.2)),
                game(2, 19, 1., teacher=dict(draws=1, before=.1, after=.1)),
                game(3, 20, 0., winner="draw", shadow=dict(draws=2, before=.2, after=.15)),
                game(4, 10, 0., partial=True),
                game(5, 10, 0., kind="history"), game(6, 10, 0., kind="endgame"),
                game(7, 10, 0., winner=None), game(8, 10, 0., start_step=3)]
        result = analyze(rows, holdout_updates=300)
        self.assertEqual(result["games"], {"earlier": 2, "holdout": 1})
        self.assertEqual(result["proxy"]["earlier"]["mean_v"]["all_both"]["current"]["brier"], .5)
        self.assertEqual(result["proxy"]["holdout"]["mean_vq"]["opening_even"]["current"]["brier"], .25)
        self.assertEqual(result["logged_training_pairs"]["earlier"]["teacher"]["before"], .2)
        self.assertNotIn("shadow", result["logged_training_pairs"]["earlier"])
        self.assertEqual(result["logged_training_pairs"]["holdout"]["shadow"]["draws"], 2)
        with self.assertRaisesRegex(ValueError, "连续分支"):
            analyze(rows + rows[:1], holdout_updates=300)

    def test_single_version_pairs_separate_partial_games_and_even_only_rows(self):
        fields = dict(training_version="v9.6", consistency_target="uniform_1_6",
                      shadow=dict(draws=3, before=.25, after=.125))
        started = game(2, 10, .5, **fields, start_step=5, partial=True, steps=14)
        early = analyze([started], version="v9.6")
        self.assertFalse(early["proxy"] or early["logged_training_pairs"])
        self.assertEqual(early["logged_partial_pairs"]["shadow"]["draws"], 3)
        complete = game(3, 10, .5, **fields, shadow_even=dict(draws=7, before=.5, after=.5))
        result = analyze([game(1, 10, .5), started, complete], version="v9.6")
        self.assertEqual(result["consistency_target"], "uniform_1_6")
        self.assertEqual(result["games"], {"all": 1})
        pairs = result["logged_training_pairs"]["all"]
        self.assertEqual(pairs["shadow"], dict(games=1, draws=3, before=.25, after=.125, delta=-.125))
        self.assertEqual(pairs["shadow_even"]["draws"], 7)
        with self.assertRaisesRegex(ValueError, "两侧"):
            analyze([complete], version="v9.6", holdout_updates=300000)


if __name__ == "__main__":
    unittest.main()
