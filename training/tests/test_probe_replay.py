"""用可手算的终局流验证抽局重放及监控代理。"""

import unittest

from training.tests.probe_replay import analyze


def game(number, step, value):
    return dict(game=number, updates=step, training_version="v9.6", positions=100,
                winner=None if value is None else 1, brier=value, wrong99=value)


class ReplayProbeTests(unittest.TestCase):
    def test_rotation_separates_two_games_without_scoring_truncations(self):
        rows = [game(1, 10, 0.), game(2, 10, 1.), game(3, 10, None)]
        report = analyze(rows, 10, 74)
        result = report["rotation"]
        self.assertEqual(report["natural"], 2)
        self.assertEqual(result["rows_per_batch"], {1: 64})
        self.assertEqual(result["pending_draws"], 192)
        self.assertEqual(result["adjacent_overlap"], 0)
        self.assertEqual(result["windows"][32]["largest_game_share"]["max"], .5)
        self.assertEqual(result["windows"][64]["effective_games"]["p50"], 2)
        self.assertEqual(result["windows"][64]["wrong99"]["p95"], .5)
        self.assertEqual(result["worst_brier_window"][64]["first_update"], 11)
        self.assertEqual(result["worst_brier_window"][64]["brier"], .5)
        self.assertGreater(report["baseline"]["duplicate_game_rate"], 0)

    def test_single_game_exhaustion_and_bad_branches(self):
        row = game(1, 2, .5)
        report = analyze([row], 0, 130)
        for key in ("rotation", "baseline"):
            self.assertEqual(report[key]["terminal_draws"], 128)
            self.assertEqual(report[key]["pending_draws"], 0)
        self.assertEqual(report["rotation"]["rows_per_batch"], {0: 2, 1: 128})
        self.assertLess(report["baseline"]["coverage"], .5)
        for bad in (row, game(2, 1, .5)):
            with self.assertRaisesRegex(ValueError, "连续分支"):
                analyze([row, bad], 0, 130)
