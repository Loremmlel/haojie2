"""用短序列验证回退、轮转权重和局内去重。"""

import unittest

from training.tests.probe_terminal_sampling import analyze


def game(number, step, kind="full", count=8):
    return dict(training_version="v9.7", game=number, updates=step, winner=1,
                kind=kind, positions=count, plies=[[1, count, .5]], partial=False)


class TerminalSamplingTests(unittest.TestCase):
    def test_spread_rotates_more_games_at_fixed_supply(self):
        rows = [game(i, 0, count=256) for i in range(17)]
        report = analyze(rows, 0, 32)
        four, six, eight = report["spread_rotation"]
        self.assertEqual([r["draws_per_batch"] for r in (four, six, eight)], [5, 3, 3])
        self.assertEqual(six["terminal_mass"], 3 / 16)
        self.assertEqual(six["largest_share_p95"], 6 / 96)
        self.assertEqual(six["pending"], 17 * 256 - 96)
        self.assertEqual(report["split_rotation"][-1]["draws_per_batch"], 6)

    def test_split_respects_distinct_games_and_never_wraps_positions(self):
        rows = [game(1, 0, count=6), game(2, 0, "endgame", count=3)]
        report = analyze(rows, 0, 6)
        for split in report["split_rotation"]:
            self.assertEqual(split["distinct_positions"], 9)
            self.assertEqual(split["endgame_repeats"], 0)
            self.assertEqual(split["draws_per_batch"], 1.5)
            self.assertEqual(split["single_rate"], .5)
            self.assertEqual(split["terminal_mass"], 1.5 / split["denominator_floor"])

    def test_arrivals_exclude_abandoned_and_truncated_games(self):
        rows = [game(1, 3), game(2, 8), game(2, 4), game(3, 4), dict(game(4, 5), winner=None)]
        report = analyze(rows, 4, 36, resume_at=3)
        self.assertEqual(report["games"], 2)
        baseline = report["rotation"][0]
        self.assertEqual(baseline["effective_games_p50"], 2)
        self.assertEqual(baseline["largest_share_p95"], .5)
        self.assertEqual(baseline["pending"], 2 * 128 - 32)
        sparse = report["rotation"][-1]
        self.assertEqual((baseline["terminal_mass"], sparse["terminal_mass"]), (1., .25))
        for key in ("pending", "draws_per_batch", "delay_p95", "effective_games_p50"):
            self.assertEqual(sparse[key], baseline[key])
        with self.assertRaises(ValueError):
            analyze(rows, 4, 36)

    def test_short_endgame_exhausts_without_second_pass(self):
        baseline, capped, *_ = analyze([game(2, 0, "endgame")], 0, 130)["rotation"]
        self.assertEqual((baseline["endgame_draws"], baseline["endgame_repeats"]), (128, 120))
        self.assertEqual((capped["endgame_draws"], capped["endgame_repeats"]), (8, 0))
        self.assertEqual(capped["coverage"], 8 / 130)

    def test_stage_fallback_uses_every_position_once(self):
        row = game(2, 0, count=256)
        row["plies"] = [[i, 1, .5] for i in range(1, 32)] + [[32, 225, .5]]
        report = analyze([row], 0, 256, lanes=1)
        self.assertEqual(report["coverage_games"], 1)
        for coverage in report["coverage"].values():
            self.assertEqual(coverage[256], dict(first10=10 / 256, first20=20 / 256,
                                                 last4=228 / 256, distinct_plies=32))
