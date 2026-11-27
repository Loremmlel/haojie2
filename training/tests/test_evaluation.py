"""镜像统计、独立调度与真实原生评测边界。"""

from concurrent.futures import Future
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import psutil
import torch
from training.haojie.diagnostics import forecast_scores, relative_b

from training.haojie.evaluation import (
    average_recent_weights,
    load,
    read_weights,
    evaluate_round,
    paired_games,
    paired_summary,
    history_summary,
    play_frozen_pairs,
)
from training.haojie.native import Environment
from training.haojie.legacy_model import LegacyNetwork, V5Network
from training.haojie.model import ModelConfig, Network, collate_options, collate_states
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.evaluation import (
    EvaluationSchedule,
    HistoryEvaluationSchedule,
    SharedRounds,
    read_evaluation,
)
from training.haojie.runtime.storage import atomic_json


class EvaluationTests(unittest.TestCase):
    def test_shared_round_hands_off_unfinished_pairs_and_resumes(self):
        torch.set_num_threads(1)
        net = Network(ModelConfig(width=32)).eval()
        calls = []

        def serve(op, **data):
            calls.append(op)
            if op == "round_models":
                return [net for _ in data["paths"]]
            return data["runner"].infer(data["jobs"])

        local = Mock()
        local.call.side_effect = serve
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "history-evaluations" / "round-shared"
            job.mkdir(parents=True)
            manifest = dict(
                kind="history",
                version=2,
                opponents=[1],
                started_at=time.time(),
                seed=71,
                games=2,
                simulations=1,
                depth=2,
                max_commands=4,
                device="cpu",
            )
            atomic_json(job / "round.json", manifest)
            rounds = SharedRounds(local)

            def interrupt_after_one(*args, **kwargs):
                for row in play_frozen_pairs(*args, **kwargs):
                    yield row
                    rounds.stopping.set()
                    break

            with patch(
                "training.haojie.evaluation.play_frozen_pairs",
                side_effect=interrupt_after_one,
            ), patch("training.haojie.runtime.evaluation.launch_round") as handoff:
                self.assertFalse(rounds.launch(job, manifest).future.result(timeout=30))
                rounds.close()
                handoff.assert_called_once_with(job, manifest, following=[])
            self.assertEqual(
                read_evaluation(directory, "history-evaluations")["completed"], 1
            )
            resumed = SharedRounds(local)
            try:
                self.assertTrue(resumed.launch(job, manifest).future.result(timeout=30))
            finally:
                resumed.close()
            status = read_evaluation(directory, "history-evaluations")
            self.assertEqual((status["state"], status["completed"]), ("completed", 2))
            self.assertEqual({r["learner"] for r in status["results"]}, {1, 2})
            self.assertIn("round_infer", calls)

    def test_average_uses_three_distinct_earlier_versions_and_keeps_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()

            def weights(value):
                return {
                    "w": torch.tensor([value], dtype=torch.bfloat16),
                    "mode": torch.tensor(1),
                }

            for step in (1, 2, 3, 4, 5, 6):
                torch.save(weights(step), root / "models" / f"model-{step:08}.pt")
            torch.save(
                dict(
                    format="haojie-classic-training-v4",
                    config={"recipe": "comparison"},
                    stats={"updates": 5},
                    model=weights(5),
                ),
                root / "checkpoint.pt",
            )
            out = root / "average.pt"
            self.assertEqual(average_recent_weights(root, out), [2, 3, 4, 5])
            result = torch.load(out, weights_only=True)
            self.assertEqual(result["w"].dtype, torch.bfloat16)
            self.assertEqual(result["w"].item(), 3.5)
            self.assertEqual(result["mode"].item(), 1)
            with self.assertRaises(FileExistsError):
                average_recent_weights(root, out)

    def test_scalar_checkpoints_are_evaluation_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            for version in (3, 4):
                net = LegacyNetwork(ModelConfig(width=32), relative_policy=version == 4)
                if version == 4:
                    net.enable_per_game_value()
                torch.save(
                    dict(
                        format=f"haojie-classic-training-v{version}",
                        model=net.state_dict(),
                    ),
                    path,
                )
                restored = load(path, "cpu")
                self.assertIsInstance(restored, LegacyNetwork)
                self.assertFalse(any(p.requires_grad for p in restored.parameters()))
                with self.assertRaisesRegex(ValueError, "v6"):
                    read_weights(path, training=True)

    def test_v5_v6_average_counts_and_single_bf16_rounding(self):
        for generation, network in [(5, V5Network), (6, Network)]:
            with self.subTest(generation=generation):
                self.check_average(generation, network)

    def check_average(self, generation, network):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            weights = network(ModelConfig(32, 1, 4, 2)).state_dict()
            values = [0.5, 1.0, 1.0078125, 1.0078125, 1.0078125]
            for step, value in enumerate(values, 1):
                weights["norm.weight"].fill_(value)
                torch.save(weights, root / "models" / f"model-{step:08}.pt")
            torch.save(
                dict(
                    format=f"haojie-selfplay-training-v{generation}",
                    config={},
                    stats={"updates": 5},
                    model=weights,
                ),
                root / "checkpoint.pt",
            )
            self.assertIs(type(load(root / "checkpoint.pt", "cpu")), network)
            if generation == 5:
                with self.assertRaisesRegex(ValueError, "v6"):
                    read_weights(root / "checkpoint.pt", training=True)
                with self.assertRaisesRegex(ValueError, "v6"):
                    read_weights(root / "models/model-00000001.pt", training=True)
            for count in (1, 2, 3, 4, 5):
                out = root / f"avg-{count}.pt"
                self.assertEqual(
                    average_recent_weights(root, out, count), list(range(6 - count, 6))
                )
                got = torch.load(out, weights_only=True)
                expected = torch.tensor(values[-count:]).mean().bfloat16().item()
                self.assertEqual(got["norm.weight"][0].item(), expected)
                self.assertTrue(
                    torch.equal(
                        got[network.architecture_key], weights[network.architecture_key]
                    )
                )
                self.assertFalse(load(out, "cpu").training)
            for invalid in (0, 6):
                with self.assertRaises(ValueError):
                    average_recent_weights(root, root / "unused.pt", invalid)

    def test_timed_pairs_preserve_real_commands_and_unfinished_results(self):
        torch.set_num_threads(1)
        net = Network(ModelConfig(width=32))
        rows = [
            dict(**r, left=0, right=1, search_seed=701)
            for r in paired_games(723, 2, ("reference",))
        ]
        observed = []

        def observe(row, moves, info):
            observed.append((row["learner"], len(moves), info["winner"]))

        results = list(
            play_frozen_pairs(
                [net, net],
                rows,
                "cpu",
                8,
                4,
                4,
                30,
                observe_position=observe,
                parallel_games=1,
            )
        )
        self.assertEqual(
            sorted(observed), [(seat, n, None) for seat in (1, 2) for n in (1, 2, 3)]
        )
        self.assertEqual({r["learner"] for r, _ in results}, {1, 2})
        for row, r in results:
            self.assertEqual(
                (r["steps"], r["winner"], r["truncation"]), (4, None, "command_limit")
            )
            with Environment(row["seed"]) as env:
                for command in r["commands"]:
                    self.assertFalse(env.call("apply", command=command).get("rejected"))
                self.assertEqual(env.call("info")["ply"], r["ply"])
        self.assertFalse(net.training)
        stopped = list(play_frozen_pairs([net, net], rows, "cpu", 8, 4, 100, 1e-8))
        self.assertTrue(
            all(
                r["winner"] is None and r["truncation"] == "wall_clock"
                for _, r in stopped
            )
        )

    def test_frozen_continuation_replays_from_the_forced_first_command(self):
        torch.set_num_threads(1)
        net = Network(ModelConfig(width=32)).eval()
        row = dict(
            difficulty="self",
            pair=0,
            learner=1,
            left=0,
            right=0,
            seed=137,
            search_seed=19,
        )
        with Environment(row["seed"]) as env:
            self.assertFalse(
                env.call("apply", command={"type": "summon", "ultimate": False}).get(
                    "rejected"
                )
            )
            start = env.call("snapshot")
            matches = list(
                play_frozen_pairs(
                    [net], [row], "cpu", 8, 4, 2, 30, start_position=lambda _: start
                )
            )
            suffix = matches[0][1]
            self.assertEqual(
                (len(suffix["commands"]), suffix["truncation"]), (2, "command_limit")
            )
            for move in suffix["commands"]:
                info = env.call("apply", command=move)
                self.assertFalse(info.get("rejected"))
            self.assertEqual(
                (info["ply"], info["winner"]), (suffix["ply"], suffix["winner"])
            )

    def test_relative_b_uses_policy_context_from_current_and_legacy_networks(self):
        with Environment(19) as env, torch.inference_mode():
            snapshot = env.call("snapshot")
            snapshot["state"]["heads"]["1"] = 2
            env.call("restore", snapshot=snapshot)
            a, b = (dict(type="summon", ultimate=flag) for flag in (False, True))
            prefix, first = env.call("trace", id=0, command=a)[-1]
            other_prefix, second = env.call("trace", id=0, command=b)[-1]
            self.assertEqual(prefix, other_prefix)
            _, state = env.encode()
            _, options = env.decode(0, prefix)
            for network in (LegacyNetwork, V5Network, Network):
                with self.subTest(network=network.__name__):
                    model = network(ModelConfig(32, 1, 4, 2)).eval()
                    context, _, _ = model.evaluate(*collate_states([state], "cpu"))
                    logits = model.decode(context, *collate_options([options], "cpu"))
                    expected = logits[0, [first, second]].float().softmax(0)[1].item()
                    self.assertAlmostEqual(
                        relative_b(env, model, a, b), expected, places=6
                    )

    def test_paired_forecasts_use_identical_positions_and_equal_game_weights(self):
        def p(prob, base=None):
            row = dict(actor=1, probability=prob)
            if base is not None:
                row["references"] = {"parent": base}
            return row

        result = forecast_scores(
            [
                dict(
                    game=1,
                    start_id=None,
                    winner=1,
                    forecasts={"early": p(0.9, 0.5), "late": p(0.6, 0.4)},
                ),
                dict(
                    game=2,
                    start_id=None,
                    winner=2,
                    forecasts={"middle": p(0.3, 0.8), "late": p(0.99)},
                ),
                dict(
                    game=3, start_id=None, winner=None, forecasts={"late": p(0.4, 0.9)}
                ),
            ]
        )
        paired = result["opening"]["paired"]
        self.assertEqual((paired["games"], paired["positions"]), (2, 3))
        self.assertAlmostEqual(
            paired["brier"]["behavior"], ((0.01 + 0.16) / 2 + 0.09) / 2
        )
        self.assertAlmostEqual(
            paired["brier"]["parent"], ((0.25 + 0.36) / 2 + 0.64) / 2
        )

    def test_prequential_brier_weights_games_equally_and_separates_unfinished(self):
        one = dict(actor=1, probability=0.9)
        two = dict(actor=2, probability=0.8)
        result = forecast_scores(
            [
                dict(start_id=None, winner=1, forecasts={"early": one, "late": two}),
                dict(start_id=None, winner=2, forecasts={"late": two}),
                dict(start_id=None, winner=None, forecasts={"early": one}),
                dict(start_id="8/64", winner="draw", forecasts={"late": two}),
            ]
        )
        self.assertAlmostEqual(
            result["opening"]["brier"], ((0.01 + 0.64) / 2 + 0.04) / 2
        )
        self.assertEqual(result["opening"]["unknown"], 1)
        self.assertAlmostEqual(result["curriculum"]["brier"], 0.09)

    def test_history_paired_scores_unknowns_and_conservative_interval(self):
        rows = [dict(**r, winner=r["learner"]) for r in paired_games(71, 32, ("16",))]
        score = history_summary(rows, [16], 32)["16"]
        self.assertEqual(
            (score["win_rate"], score["score_rate"], score["verdict"]), (1, 1, "ahead")
        )
        self.assertGreater(score["score_interval"][0], 0.5)
        for r in rows:
            r["winner"] = 1
        self.assertEqual(history_summary(rows, [16], 32)["16"]["verdict"], "uncertain")
        for r in rows:
            r["winner"] = "draw"
        score = history_summary(rows, [16], 32)["16"]
        self.assertEqual((score["win_rate"], score["score_rate"]), (0, 0.5))
        rows[0]["winner"] = None
        score = history_summary(rows, [16], 32)["16"]
        self.assertEqual(
            (score["pairs"], score["draws"], score["unknown"], score["verdict"]),
            (15, 30, 1, "incomplete"),
        )

    def test_history_queue_freezes_baseline_and_previous_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory) / "models"
            models.mkdir()
            for v in (16, 32, 48):
                (models / f"model-{v:08d}.pt").write_bytes(str(v).encode())
            config = Config(device="cpu", depth=7, simulations=3)
            schedule = HistoryEvaluationSchedule(directory, config)
            entries = [{"version": v} for v in (0, 16, 32, 48)]
            with patch(
                "training.haojie.runtime.evaluation.time.time_ns",
                return_value=1700000000000000000,
            ):
                schedule.enqueue(entries[:2])
                schedule.enqueue(entries[:3])
                schedule.enqueue(entries)
                for queued in schedule.preparing:
                    queued.result()
            process = Mock(pid=os.getpid())
            process.poll.return_value = None
            with patch(
                "training.haojie.runtime.evaluation.subprocess.Popen",
                return_value=process,
            ) as launch:
                schedule.close()
                launch.assert_called_once()
                current = read_evaluation(directory, "history-evaluations")
                self.assertEqual(
                    (current["version"], current["opponents"], current["pending"]),
                    (32, [16], 1),
                )
                self.assertEqual((current["simulations"], current["depth"]), (3, 7))
                # 训练源文件随后改变或被清理，冻结的队列仍可独立复现。
                for p in models.iterdir():
                    p.unlink()
                resumed = HistoryEvaluationSchedule(directory, config)
                resumed.tick()
                launch.assert_called_once()
                current["state"] = "completed"
                atomic_json(
                    Path(directory) / "history-evaluations" / "status.json", current
                )
                resumed.close()
                self.assertEqual(launch.call_count, 2)
                current = read_evaluation(directory, "history-evaluations")
                self.assertEqual(
                    (current["version"], current["opponents"]), (48, [16, 32])
                )
                job = Path(directory) / "history-evaluations" / current["round"]
                self.assertEqual((job / "model.pt").read_bytes(), b"48")
                self.assertEqual((job / "opponent-16.pt").read_bytes(), b"16")
                self.assertEqual((job / "opponent-32.pt").read_bytes(), b"32")
                process.wait.assert_not_called()

    def test_history_native_round_uses_both_networks_same_mcts_and_depth(self):
        from training.haojie.evaluation import infer
        from training.haojie.native_pool import NativePool

        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "history-evaluations" / "round-test"
            job.mkdir(parents=True)
            atomic_json(
                job / "round.json",
                dict(
                    kind="history",
                    version=32,
                    opponents=[16],
                    started_at=time.time(),
                    seed=71,
                    games=2,
                    simulations=2,
                    depth=3,
                    max_commands=4,
                    device="cpu",
                ),
            )
            networks = [Network(), Network(ModelConfig(width=256))]
            with patch("training.haojie.evaluation.load", side_effect=networks), patch(
                "training.haojie.evaluation.infer", wraps=infer
            ) as inference, patch(
                "training.haojie.evaluation.NativePool", wraps=NativePool
            ) as pools:
                evaluate_round(job)
            self.assertEqual(
                {id(c.args[0]) for c in inference.call_args_list},
                set(map(id, networks)),
            )
            for call in pools.call_args_list:
                config = call.args[0]
                self.assertEqual(
                    (
                        config.simulations,
                        config.depth,
                        config.temperature,
                    ),
                    (2, 3, 0),
                )
            status = read_evaluation(directory, "history-evaluations")
            self.assertEqual((status["completed"], status["total"]), (2, 2))
            self.assertEqual(status["summary"]["16"]["unknown"], 2)
            self.assertTrue(all(not r.get("error") for r in status["results"]))

    def test_weight_request_failure_keeps_training_control_alive(self):
        local = Local(Mock())
        executor = Mock(published=7)
        executor.weights.get.side_effect = RuntimeError("weights unavailable")
        request = local.submit("evaluation")
        local.execute_one(executor)
        with self.assertRaisesRegex(RuntimeError, "weights unavailable"):
            request.result()
        stats = local.submit("stats")
        local.execute_one(executor)
        self.assertEqual(stats.result(), executor.report.return_value)

    def test_balanced_seeds_and_complete_pairs_only(self):
        rows = list(paired_games(12345))
        self.assertEqual(rows, list(paired_games(12345)))
        self.assertEqual(len(rows), 12)
        for difficulty in ("easy", "medium", "hard"):
            level = [r for r in rows if r["difficulty"] == difficulty]
            self.assertEqual(len(level), 4)
            for pair in (0, 1):
                mirror = [r for r in level if r["pair"] == pair]
                self.assertEqual({r["learner"] for r in mirror}, {1, 2})
                self.assertEqual(len({r["seed"] for r in mirror}), 1)
        results = [{**r, "winner": r["learner"]} for r in rows]
        results[2]["winner"] = None
        results[4]["error"] = "native failed"
        results[8]["winner"] = "draw"
        score = paired_summary(results[:-1])
        self.assertEqual(
            score["easy"], dict(pairs=1, wins=2, losses=0, draws=0, unknown=1, errors=0)
        )
        self.assertEqual(score["medium"]["pairs"], 1)
        self.assertEqual(score["medium"]["errors"], 1)
        self.assertEqual(score["hard"]["pairs"], 1)
        self.assertEqual(score["hard"]["draws"], 1)

    def test_async_snapshot_no_overlap_and_failure_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=1))
            local = Mock()
            pending = Future()
            local.submit.return_value = pending
            schedule.next_at = 0
            schedule.tick(local)
            schedule.tick(local)
            local.submit.assert_called_once_with("evaluation")
            pending.set_exception(RuntimeError("snapshot failed"))
            schedule.tick(local)
            self.assertEqual(read_evaluation(directory)["error"], "snapshot failed")
            process = Mock()
            process.poll.return_value = None
            schedule.process = process
            schedule.next_at = 0
            schedule.tick(local)
            local.submit.assert_called_once()
            schedule.close()
            process.wait.assert_not_called()

    def test_resume_respects_live_evaluator_and_detects_dead_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "evaluations"
            job = root / "round-test"
            job.mkdir(parents=True)
            status = dict(
                state="starting",
                round=job.name,
                started_at=0,
                pid=os.getpid(),
                process_created=psutil.Process().create_time(),
            )
            atomic_json(root / "status.json", status)
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=1))
            local = Mock()
            schedule.tick(local)
            local.submit.assert_not_called()
            atomic_json(
                job / "process.json", {"pid": os.getpid(), "process_created": 0}
            )
            self.assertEqual(read_evaluation(directory)["state"], "failed")
            schedule.close()

    def test_native_round_twelve_games_and_small_weights_only(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "evaluations" / "round-test"
            job.mkdir(parents=True)
            weights = Network().state_dict()
            torch.save(weights, job / "model.pt")
            atomic_json(
                job / "round.json",
                dict(
                    version=17,
                    started_at=time.time(),
                    seed=12345,
                    games=4,
                    simulations=1,
                    max_commands=2,
                    device="cpu",
                ),
            )
            evaluate_round(job)
            status = read_evaluation(directory)
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["completed"], 12)
            self.assertEqual(len((job / "results.jsonl").read_text().splitlines()), 12)
            self.assertTrue(
                all(
                    r["winner"] is None and not r.get("error")
                    for r in status["results"]
                )
            )
            self.assertTrue(
                all(
                    s["unknown"] == 4 and s["pairs"] == 0
                    for s in status["summary"].values()
                )
            )
            # 冻结文件只需 BF16 权重和序列化头，不应带上优化器或题库。
            payload_bytes = 2 * sum(t.numel() for t in weights.values())
            self.assertLess(
                (job / "model.pt").stat().st_size, payload_bytes + 128 * 1024
            )
            self.assertFalse((job / "checkpoint.pt").exists())

    def test_failed_game_keeps_other_games_and_pair_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "evaluations" / "round-test"
            job.mkdir(parents=True)
            atomic_json(
                job / "round.json",
                dict(
                    version=17,
                    started_at=time.time(),
                    seed=12345,
                    games=4,
                    simulations=1,
                    max_commands=2,
                    device="cpu",
                ),
            )
            outcomes = [RuntimeError("native error")] + [dict(winner=1, steps=10)] * 11
            with patch("training.haojie.evaluation.load"), patch(
                "training.haojie.evaluation.play_game", side_effect=outcomes
            ):
                evaluate_round(job)
            status = read_evaluation(directory)
            self.assertEqual(status["completed"], 12)
            self.assertEqual(
                status["summary"]["easy"],
                dict(pairs=1, wins=1, losses=1, draws=0, unknown=0, errors=1),
            )
            self.assertEqual(status["summary"]["hard"]["pairs"], 2)


if __name__ == "__main__":
    unittest.main()
