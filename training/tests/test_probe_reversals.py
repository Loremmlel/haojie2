"""高置信判反诊断按实际决策方、完整自然局和有效分支配对。"""

import unittest

from training.tests.probe_reversals import analyze


def root(step, ply, v, q, actor=1, version=100, first=False):
    return dict(step=step, ply=ply, actor=actor, version=version, first=first, simulations=16, v=v, q=q)


def game(number, *roots, **changes):
    return dict(dict(game=number, training_version="v9.8", search_version="v9.6",
                     updates=120, kind="full", value_temperature=1.5, winner=1,
                     start_step=1, partial=False, steps=12, plies=[[7, 4, .5], [10, 8, .5]],
                     deep=dict(roots=len(roots)), returns=roots, positions=12, p1=.5, wrong99=.25),
                **changes)


def report(*rows, **options):
    return analyze(rows, version="v9.8", start=100, end=120, lanes=2, **options)


class ReversalTests(unittest.TestCase):
    def test_same_root_actor_threshold_and_game_deduplication(self):
        row = game(8,
                   root(1, 7, .98, -.5, actor=2, first=True),
                   root(2, 7, -.98, .6),
                   root(3, 7, -.99, -.98),
                   root(4, 7, -.99, 0.),
                   root(5, 10, .98, -.7),
                   root(6, 10, .979, -.7),
                   root(7, 10, -.979, .8))
        data = report(row, game(9, root(1, 10, .999, -.5), winner=2, kind="endgame"), games=[8])
        all_roots = data["groups"]["all"]["overall"]
        self.assertEqual(all_roots["wrong99"], dict(roots=5, games=2))
        self.assertEqual(all_roots["corrected"], dict(roots=3, games=2))
        for key in ("still_wrong", "q_wrong99", "neutral", "spoiled", "corrected_first"):
            self.assertEqual(all_roots[key], dict(roots=1, games=1))
        self.assertEqual(data["groups"]["full"]["overall"]["corrected"], dict(roots=2, games=1))
        self.assertEqual(data["examples"][8]["returns"][0]["q"], -.5)

    def test_tail_uses_observed_ply_not_number_of_roots(self):
        row = game(8, root(1, 7, -.99, .2), root(5, 10, -.99, -.5),
                   plies=[[7, 4, .5], [10, 6, .5], [11, 2, .5]], kind="history")
        stats = report(row)["groups"]["history"]
        self.assertEqual(stats["overall"]["corrected"]["roots"], 1)
        self.assertEqual(stats["last4"]["corrected"]["roots"], 0)
        self.assertEqual(stats["last4"]["still_wrong"]["roots"], 1)

    def test_skip_cross_version_lanes_stale_models_and_unknown_outcomes(self):
        data = report(game(6, updates=100, training_version="v9.7"), game(8),
                      game(9, root(1, 7, -.99, .2, version=99)), game(10, winner="draw"),
                      game(11, winner=None), game(12, partial=True), game(13), game(14, updates=121))
        self.assertEqual(data["excluded_through_game"], 8)
        self.assertEqual(data["excluded"], dict(overlap=2, incomplete_or_not_decisive=3))
        self.assertEqual(data["groups"]["all"]["games"], 1)
        self.assertEqual(data["groups"]["all"]["overall"]["deep"], dict(games=0, roots=0))

    def test_reject_duplicate_games_steps_bad_scores_and_changed_search(self):
        for bad in (game(7), game(8, root(1, 7, -.99, .2), root(1, 7, -.9, .7)),
                    game(8, root(1, 7, 1.1, .2)), game(8, value_temperature=2.)):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                report(game(7), bad)
        with self.assertRaisesRegex(ValueError, "指定局号"):
            report(game(7), games=[8])
