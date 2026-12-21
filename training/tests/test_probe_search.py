"""离线同根搜索的换边、动作可比性与单位成本验收。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.tests.probe_search import compare, estimates, matched_positions, quality, seed_losses


def edge(kind, value, visits=1, **kwargs):
    return dict(command=dict(type=kind, **kwargs), visits=visits, total=value * visits)


class SearchProbeTests(unittest.TestCase):
    def test_reference_and_comparison_commands_must_both_match(self):
        a = dict(edges=[edge("end", -.25), edge("move", .1), edge("attack", .4, 0)])
        b = dict(edges=[edge("deploy", .4, charge=False), edge("move", .1)])
        self.assertIsNone(compare([a], [b]))
        b["edges"].append(edge("end", .3))
        result = compare([a], [b])
        self.assertEqual(result["shared"], 1)
        self.assertAlmostEqual(result["mean_abs_change"], .55)
        self.assertEqual(result["sign_flip"], 1)

    def test_same_cost_and_two_seats_per_seed(self):
        a = dict(command=1, edges=[edge("end", -.25, 4), edge("move", .5)],
                 cost=5000, encodes=3, visits=5, root_value=0., root_return_sum=5.)
        b = dict(a, command=2, edges=[edge("end", .25), edge("move", -.5), edge("attack", .7)])
        forced = dict(a, edges=[], visits=0, root_value=-1., root_return_sum=0.)
        rows = ([a, forced], [b, forced])
        result = quality(rows, [1., 0.], [set(estimates(a)), set()], seed_losses(rows, [1., 0.]))
        self.assertEqual(result["roots"], 2)
        self.assertEqual(result["comparable"], 1)
        self.assertEqual(result["flip"], 1)
        self.assertEqual(result["gap_mae"], 1.5)
        self.assertEqual(result["action_disagree"], .5)
        self.assertEqual(result["brier_q"], 0.)
        self.assertEqual(result["brier_v"], .125)
        self.assertEqual(result["gain_per_10000"], .25)
        self.assertEqual(result["delta_vs_16"], 0.)
        self.assertIsNone(result["paired_se"])
        with self.assertRaises(ValueError):
            seed_losses(([a], [b]), [1.])

    def test_skip_incomplete_mirrors_and_reject_version_mismatch(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            folder = directory / "evaluations" / "round-1"
            folder.mkdir(parents=True)
            (folder / "round.json").write_text(json.dumps(dict(round_index=1, version=7)), encoding="utf-8")
            ledger = folder / "results.jsonl"
            row = dict(seed=42, difficulty="hard", learner=1, version=7, winner=1, pair=0, replay="r.gz")
            ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(list(matched_positions(directory, 1, 1)), [])
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(row, learner=2, version=8)) + "\n")
            with self.assertRaisesRegex(ValueError, "权重版本"):
                list(matched_positions(directory, 1, 1))
