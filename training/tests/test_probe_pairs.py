"""冻结权重换边评测的计分和只读入口。"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training.haojie.model import Network
from training.tests.helpers import tiny_config
from training.tests.probe_pairs import main, summarize


class ProbePairsTests(unittest.TestCase):
    def test_only_complete_mirrors_contribute_to_seats_and_scores(self):
        rows = [dict(difficulty="reference", pair=i, learner=side, seed=i + 1, winner=winner)
                for i, pair in enumerate(((1, "draw"), (None, 2), (2, None)))
                for side, winner in enumerate(pair, 1)]
        rows[2]["truncation"] = "wall_clock"
        rows[5]["error"] = "native failed"
        summary = summarize(rows, 6)
        self.assertEqual(summary["pair_scores"], {1: .75})
        self.assertEqual(summary["seats"][1], dict(wins=1, draws=0, losses=0))
        self.assertEqual(summary["seats"][2], dict(wins=0, draws=1, losses=0))
        self.assertEqual((summary["pairs"], summary["unknown"], summary["errors"]), (1, 1, 1))
        self.assertEqual(summary["truncations"], {"wall_clock": 1})

    def test_same_seeds_native_cpu_and_no_output_files(self):
        self.check_mirrors("cpu")

    def test_tpu_routes_frozen_models_to_jax(self):
        with (
            patch("training.tests.probe_pairs.device_for_bf16", side_effect=AssertionError("TPU 不经 PyTorch")),
            patch("training.tests.probe_pairs.load") as load,
            patch("training.tests.probe_pairs.play_frozen_pairs", return_value=[]) as play,
            redirect_stdout(io.StringIO()),
        ):
            main(["--reference", "old.pt", "--candidates", "new.pt", "--seeds", "1", "2", "--device", "tpu"])
        self.assertEqual([c.args[1] for c in load.call_args_list], ["tpu", "tpu"])
        self.assertEqual(play.call_args.args[2], "tpu")

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "需要 Intel XPU")
    def test_xpu_mirrors_use_the_selected_device_without_writing_weights(self):
        self.check_mirrors("xpu")

    def check_mirrors(self, device):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            paths = [Path(folder) / name for name in ("reference.pt", "a.pt", "b.pt")]
            for path in paths:
                torch.save(Network(tiny_config()).state_dict(), path)
            with patch("torch.save", side_effect=AssertionError("评测不得回写权重")):
                main(["--reference", str(paths[0]), "--candidates", *map(str, paths[1:]),
                      "--seeds", "19", "71", "--device", device, "--max-commands", "1",
                      "--simulations", "1"])
            self.assertEqual(set(Path(folder).iterdir()), set(paths))
        rows = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual(rows[0]["device"], device)
        self.assertEqual(rows[0]["seconds"], 300)
        for path in paths[1:]:
            games = [r for r in rows if r.get("candidate") == str(path) and r["event"] == "game"]
            self.assertEqual(sorted((r["seed"], r["learner"]) for r in games),
                             [(19, 1), (19, 2), (71, 1), (71, 2)])
            self.assertTrue(all("commands" not in r and r["winner"] is None for r in games))
            summary = next(r for r in rows if r.get("candidate") == str(path) and r["event"] == "summary")
            self.assertEqual((summary["pairs"], summary["unknown"]), (0, 4))
            self.assertEqual(summary["truncations"], {"command_limit": 4})
            self.assertIsNone(rows[-1]["score_rate"][str(path)])
        self.assertEqual(rows[-1]["seeds"], [])
