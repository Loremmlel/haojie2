"""镜像统计、独立调度与真实原生评测边界。"""

from concurrent.futures import Future
import gzip
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
import torch

from training.haojie.evaluation import (
    FrozenNetworks,
    PairScores,
    average_recent_weights,
    evaluate,
    load,
    native_game,
    read_weights,
    evaluate_round,
    paired_games,
    paired_summary,
    history_summary,
    play_frozen_pairs,
)
from training.haojie.native import Environment
from training.haojie.model import Network
from training.haojie.runtime.config import Config, SEARCH_VERSION
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.evaluation import (
    EvaluationSchedule,
    HistoryEvaluationSchedule,
    SharedRounds,
    read_evaluation,
)
from training.haojie.runtime.storage import atomic_json
from training.tests.helpers import legacy_inputs, tiny_config


class EvaluationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证评测冻结图")
    @torch.inference_mode()
    def test_shared_and_offline_exact_graphs_keep_heads_and_shapes(self):
        from training.haojie.model import collate_states
        from training.tests.helpers import empty_bundle

        cfg = Config(device="cuda", inference_batch=16)
        models = [Network(tiny_config(width)).cuda().eval() for width in (32, 32, 16)]
        inputs = collate_states([empty_bundle(8)] * 5, torch.device("cuda"))
        for shared in (True, False):
            runner = FrozenNetworks(cfg, models, shared)
            if not runner.graphs_enabled:
                self.skipTest("已禁用 CUDA Graph")
            runner.packed_inputs = Mock()
            runner.packed_inputs.pack.return_value = inputs
            for version in (0, 1, 0, 2, 1):
                desc = SimpleNamespace(version=version, n=8, m=0, graph_b=8, graph_n=8,
                                       graph_m=0, entities=40, records=0, pairs=320, boundaries=0)
                batch = SimpleNamespace(count=5, slot=0, desc=desc, reply=Mock())
                model = models[version]
                (z, h), v, wdl = model.evaluate(*inputs)
                expected = torch.cat((v[:, None], wdl, z.flatten(1), h.flatten(1)), 1)
                runner.infer(batch)
                values, head, padded = batch.reply.call_args.args
                self.assertFalse(padded)
                self.assertIs(head, model._frozen_head)
                self.assertEqual(head.version, version)
                torch.testing.assert_close(torch.from_numpy(values), expected.cpu(), rtol=0, atol=0)
            self.assertEqual(runner.frozen_graphs.max_graphs, 48)
            self.assertEqual(list(runner.frozen_graphs.buckets), [(5, 8, 0)])
            graph = runner.report()["graphs"]
            self.assertEqual((graph["reuse"], graph["switches"]), (2, 4))
            self.assertEqual(graph["fallback"], {"cold": 1, "architecture": 1})
            with patch.object(runner.frozen_graphs, "evaluate", side_effect=torch.cuda.OutOfMemoryError):
                runner.infer(batch)
            self.assertIsNone(runner.frozen_graphs)
            self.assertEqual(runner.report()["graphs"]["fallback"]["frozen_oom"], 1)
            torch.testing.assert_close(torch.from_numpy(batch.reply.call_args.args[0]), expected.cpu(), rtol=0, atol=0)

    def test_shared_round_budget_counts_only_owner_service_and_yields_to_training(self):
        cfg = Config(evaluation_share=.1)
        local = Local(Mock())
        rounds = SharedRounds(local, cfg)
        ex = Mock()
        ex.device = torch.device("cpu")
        clock = [0.]
        waits = []

        def advance(seconds):
            clock[0] += seconds

        def wait(seconds):
            waits.append(seconds)
            advance(seconds)

        try:
            with patch("time.perf_counter", side_effect=lambda: clock[0]), patch.object(
                rounds.stopping, "wait", side_effect=wait
            ):
                runner = Mock()
                runner.infer.side_effect = lambda _: advance(.01)
                request = local.submit("round_infer", runner=runner, batch=None, rounds=rounds)
                advance(3.)  # 在队列里等待的时间不计入评测。
                local.execute_one(ex)
                request.result()
                self.assertAlmostEqual(rounds.owner_seconds, .01)
                self.assertEqual(rounds.batches, 1)
                # 还欠 90 毫秒，训练控制队列现在就可以继续服务。
                stats = local.submit("stats")
                local.execute_one(ex)
                self.assertIs(stats.result(), ex.report.return_value)
                advance(.03)
                self.assertTrue(rounds.wait_for_budget())
                self.assertAlmostEqual(sum(waits), .06)
                # 热调无需重新建线程；闲置后仍按实际执行时间记账。
                advance(90.)
                rounds.charge("round_models", clock[0] - .01)
                cfg.evaluation_share = .5
                self.assertTrue(rounds.wait_for_budget())
                self.assertAlmostEqual(sum(waits), .07)
                self.assertEqual(rounds.batches, 1)
                rounds.charge("round_infer", clock[0] - .01)
                cfg.evaluation_share = 1.
                self.assertTrue(rounds.wait_for_budget())
                self.assertAlmostEqual(sum(waits), .07)
        finally:
            rounds.close()

    def test_shared_round_stop_interrupts_a_long_budget_wait(self):
        rounds = SharedRounds(Mock(), Config(evaluation_share=.01))
        rounds.charge("round_infer", time.perf_counter() - 1.)
        with patch.object(rounds.stopping, "wait", side_effect=lambda _: rounds.stopping.set()):
            self.assertFalse(rounds.wait_for_budget())
        rounds.close()

    def test_budget_carries_only_recent_queue_slack(self):
        rounds = SharedRounds(Mock(), Config(evaluation_share=.1))
        self.addCleanup(rounds.close)
        with patch("time.perf_counter", return_value=1.) as now:
            rounds.charge("round_infer", .99)
            now.return_value = 1.12
            rounds.charge("round_infer", 1.11)
            self.assertAlmostEqual(rounds.budget_delay(), .07)
            now.return_value = 1.8
            rounds.charge("round_infer", 1.79)
            self.assertAlmostEqual(rounds.budget_delay(), .04)
            now.return_value = 5.
            rounds.charge("round_infer", 4.99)
            self.assertAlmostEqual(rounds.budget_delay(), .09)

    def test_teacher_only_turns_advance_while_device_has_no_budget(self):
        rounds = SharedRounds(Mock(), Config(evaluation_share=.01))
        self.addCleanup(rounds.close)
        rows = [dict(r, left=0, right=None) for r in paired_games(72, 2) if r["learner"] == 2]
        progress = []
        with patch.object(rounds, "budget_delay", return_value=60.):
            results = list(play_frozen_pairs(
                [Network(tiny_config())], rows, "cpu", 1, 2, 1, 5,
                shared=rounds, progress=progress.append,
            ))
        rounds.local.call.assert_not_called()
        self.assertEqual([r["steps"] for _, r in results], [1, 1, 1])
        self.assertEqual(len(progress[0]["active"]), 3)
        self.assertEqual(progress[-1]["active"], [])
        self.assertEqual(progress[-1]["commands"], 3)
        self.assertEqual(progress[-1]["encodes"], 0)
        self.assertNotIn("seed", json.dumps(progress))

    def test_extreme_is_a_standalone_teacher_without_loading_opponent_weights(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("training.haojie.evaluation.load") as load_model,
            patch("training.haojie.evaluation.device_for_bf16", return_value=torch.device("cpu")),
            patch("training.haojie.evaluation.play_frozen_pairs", return_value=[]) as play,
            patch("builtins.print"),
        ):
            load_model.return_value.state_dict.return_value = {}
            args = Mock(
                checkpoint="unused", opponent="extreme", games=2, seed=7,
                device="cpu", seconds=0, simulations=64, depth=2, max_commands=100, value_temperature=1.2,
                output=str(Path(directory) / "extreme.jsonl"),
            )
            evaluate(args)
            self.assertEqual(play.call_args.kwargs["value_temperature"], 1.2)
            load_model.assert_called_once_with(args.checkpoint, torch.device("cpu"))
            games = play.call_args.args[1]
            self.assertEqual([g["learner"] for g in games], [1, 2])
            self.assertEqual(games[0]["seed"], games[1]["seed"])
            for game in games:
                self.assertIsNone(game["right"])
                self.assertEqual(game["difficulty"], "extreme")

    def check_replays(self, job, results):
        self.assertEqual(len({r["replay"] for r in results}), len(results))
        self.assertFalse(list(job.glob("*.tmp")))
        for result in results:
            self.assertEqual(result["search_version"], SEARCH_VERSION)
            self.assertEqual(result["depth"], 2)
            self.assertNotIn("commands", result)
            self.assertEqual(result["truncation"], "command_limit")
            with gzip.open(job / result["replay"], "rt", encoding="utf-8") as stream:
                moves = [json.loads(line) for line in stream]
            self.assertEqual(len(moves), result["steps"])
            with Environment(result["seed"]) as env:
                info = env.call("info")
                for step, move in enumerate(moves, 1):
                    self.assertEqual((move["step"], move["actor"]), (step, info["actor"]))
                    self.assertEqual("search" in move, info["actor"] == result["learner"])
                    if "search" in move:
                        self.assertIn("stop", move["search"])
                        self.assertIn("review", move["search"])
                        self.assertIsInstance(move["search"]["charge_trials"], int)
                        candidates = move["search"]["edges"]
                        self.assertIn(move["command"], [e["command"] for e in candidates])
                    self.assertNotRegex(json.dumps(move), '"(rng_after|seed|environment|snapshot)"')
                    info = env.call("apply", command=move["command"])
                    self.assertFalse(info.get("rejected"))
                    after = move["after"]
                    for key in ("ply", "actor", "winner"):
                        self.assertEqual(after[key], info[key])
                    fields = ("base_hp_diff", "unit_count_diff", "unit_hp_diff", "heads_diff")
                    for k, scale, value in zip(fields, (40, 4, 80, 4), info["metrics"]):
                        self.assertAlmostEqual(after[k], scale * value)
                self.assertEqual((info["ply"], info["winner"]), (result["ply"], result["winner"]))

    def test_shared_teacher_round_keeps_complete_replays_after_stop(self):
        torch.set_num_threads(1)
        net = Network(tiny_config(16)).eval()
        local = Mock()

        def serve(op, **data):
            if op == "round_models":
                return [net]
            return data["runner"].infer(data["batch"])

        local.call.side_effect = serve
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "evaluations" / "round-test"
            job.mkdir(parents=True)
            atomic_json(job / "round.json", dict(
                version=17, started_at=time.time(), seed=71, games=2,
                simulations=2, depth=2, max_commands=5, device="cpu", value_temperature=1.25,
            ))
            shared = SharedRounds(local)
            try:
                def interrupt(*args, **kwargs):
                    yield next(play_frozen_pairs(*args, **kwargs))

                with patch("training.haojie.evaluation.play_frozen_pairs", side_effect=interrupt):
                    self.assertFalse(evaluate_round(job, shared))
                first = read_evaluation(directory)["results"]
                self.assertEqual(len(first), 1)
                self.assertEqual(first[0]["value_temperature"], 1.25)
                self.check_replays(job, first)
                self.assertEqual(read_evaluation(directory)["state"], "stopped")
                manifest = json.loads((job / "round.json").read_text(encoding="utf-8"))
                for changed in (dict(depth=3), dict(seed=9), dict(max_commands=4), dict(simulations=1)):
                    atomic_json(job / "round.json", {**manifest, **changed})
                    with self.assertRaisesRegex(ValueError, "清单不一致"):
                        evaluate_round(job, shared)
                atomic_json(job / "round.json", manifest)
                # 仅手动指定目录时才允许继续冻结局。
                self.assertTrue(evaluate_round(job, shared))
                results = read_evaluation(directory)["results"]
                self.assertEqual(len(results), 6)
                self.assertEqual(results[:1], first)
                self.check_replays(job, results)
            finally:
                shared.close()

    def test_round_owns_ledger_until_publish_and_empty_history_can_start(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "evaluations" / "round-test"
            job.mkdir(parents=True)
            manifest = dict(version=17, started_at=time.time(), seed=71, games=2,
                            simulations=2, depth=2, max_commands=5, device="cpu")
            shared = SharedRounds(Mock())
            self.addCleanup(shared.close)
            # 未开打的旧任务可用新搜索开始。写入第一行结果后不能再混用搜索版本。
            atomic_json(job / "round.json", dict(manifest, search_version="v9.6"))

            def while_running(*args, **kwargs):
                # 另一补赛入口不能重算相同镜像局或改写当前进度。
                before = (job / "status.json").read_bytes()
                self.assertEqual(json.loads(before)["search_version"], SEARCH_VERSION)
                shared.stopping.set()
                with self.assertRaisesRegex(RuntimeError, "占用"):
                    evaluate_round(job, shared)
                self.assertEqual((job / "status.json").read_bytes(), before)
                return []

            with patch("training.haojie.evaluation.play_frozen_pairs", side_effect=while_running):
                self.assertFalse(evaluate_round(job, shared))
            self.assertFalse(evaluate_round(job, shared))

    def test_finishing_an_older_round_preserves_newer_public_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "history-evaluations"
            older, newer = root / "round-1", root / "round-2"
            for index, job in enumerate((older, newer), 1):
                job.mkdir(parents=True)
                atomic_json(job / "round.json", dict(
                    kind="history", opponents=[1], version=10 * index, started_at=index,
                    seed=71, games=2, simulations=2, depth=2, max_commands=5, device="cpu",
                ))

            def play(models, rows, *args, **kwargs):
                for row in rows:
                    yield row, dict(winner=row["learner"], steps=2, seconds=1, truncation=None)

            def interleaved(models, rows, *args, **kwargs):
                # 旧轮取得写锁后才开始新轮。新轮先结束时，旧轮只应发布自己的分轮状态。
                with patch("training.haojie.evaluation.play_frozen_pairs", side_effect=play):
                    self.assertTrue(evaluate_round(newer))
                yield from play(models, rows)

            with patch("training.haojie.evaluation.load"), patch(
                "training.haojie.evaluation.play_frozen_pairs", side_effect=interleaved,
            ):
                self.assertTrue(evaluate_round(older))
            self.assertEqual(read_evaluation(directory, root.name)["round"], newer.name)
            for job in (older, newer):
                self.assertEqual(json.loads((job / "status.json").read_text(encoding="utf-8"))["completed"], 2)

    def test_supplement_distinguishes_valid_last_line_from_invalid_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "history-evaluations" / "round-1"
            job.mkdir(parents=True)
            manifest = dict(kind="history", opponents=[1], version=10, started_at=1,
                            seed=71, games=2, simulations=2, depth=2, max_commands=5, device="cpu")
            atomic_json(job / "round.json", manifest)
            a, b = paired_games(71, 2, ("1",))
            first = dict(a, version=10, simulations=2, winner=1, search_version=SEARCH_VERSION,
                         value_temperature=Config.value_temperature)
            ledger = job / "results.jsonl"
            with patch("training.haojie.evaluation.load"), patch(
                "training.haojie.evaluation.play_frozen_pairs", return_value=[(b, dict(winner=2))],
            ) as play:
                for fields in (dict(winner="unknown"), dict(winner=0), dict(winner=True),
                               dict(truncation="command_limit"), dict(error="failed")):
                    damaged = {**first, **fields}
                    raw = json.dumps(damaged).encode()
                    ledger.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, "胜负"):
                        evaluate_round(job)
                    self.assertEqual(ledger.read_bytes(), raw)
                    self.assertEqual(paired_summary([damaged, dict(b, winner=2)], ("1",))["1"]["pairs"], 0)
                play.assert_not_called()
                # 完整的末行可以没有换行，追加时仅补分隔符。
                raw = json.dumps(first).encode()
                ledger.write_bytes(raw)
                self.assertTrue(evaluate_round(job))
                self.assertTrue(ledger.read_bytes().startswith(raw))
                self.assertEqual([json.loads(line)["winner"] for line in ledger.read_bytes().splitlines()], [1, 2])
                self.assertTrue(evaluate_round(job))
                play.assert_called_once()

    def test_partial_v9_round_keeps_its_results_and_does_not_block_the_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "history-evaluations"
            old, new = root / "round-1", root / "round-2"
            for job, count in ((old, 1), (new, 0)):
                job.mkdir(parents=True)
                manifest = dict(kind="history", games=2, opponents=[1], version=2)
                atomic_json(job / "round.json", manifest)
                atomic_json(job / "status.json", dict(state="queued", completed=count))
            ledger = old / "results.jsonl"
            original = '{"difficulty":"1","pair":0,"learner":1}\n'
            ledger.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "旧搜索"):
                evaluate_round(old)
            self.assertEqual(ledger.read_text(encoding="utf-8"), original)
            self.assertIsNone(read_evaluation(directory, "history-evaluations"))
            shared = Mock()
            schedule = HistoryEvaluationSchedule(directory, Config(), shared)
            try:
                schedule.tick()
                shared.launch.assert_not_called()
            finally:
                schedule.close()

    def test_shared_round_stop_does_not_spawn_or_resume(self):
        torch.set_num_threads(1)
        net = Network(tiny_config(32)).eval()
        calls = []

        def serve(op, **data):
            calls.append(op)
            if op == "round_models":
                return [net for _ in data["paths"]]
            return data["runner"].infer(data["batch"])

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
            ), patch("subprocess.Popen") as spawn:
                self.assertFalse(rounds.launch(job).result(timeout=30))
                rounds.close()
                spawn.assert_not_called()
            status = read_evaluation(directory, "history-evaluations")
            self.assertEqual((status["state"], status["completed"]), ("stopped", 1))
            self.assertEqual(status["summary"]["1"]["pairs"], 0)
            self.assertIn("round_infer", calls)
            self.assertFalse(any("replay" in r for r in status["results"]))
            next_run = Mock()
            schedule = HistoryEvaluationSchedule(directory, Config(), next_run)
            schedule.tick()
            schedule.close()
            next_run.launch.assert_not_called()

    def test_v9_average_counts_and_single_bf16_rounding(self):
        self.check_average()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            for old in ("haojie-selfplay-training-v6", "haojie-selfplay-training-v7"):
                torch.save(dict(format=old, model={}), path)
                with self.assertRaisesRegex(ValueError, "v9"):
                    load(path, "cpu")
                with self.assertRaisesRegex(ValueError, "v9"):
                    read_weights(path)

    def test_average_migrates_both_checkpoint_and_archives_as_frozen_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            current = Network(tiny_config()).state_dict()
            old = legacy_inputs(current)
            # 老模型没有局部策略头。混合时它对每个新增参数的贡献都应为零。
            for name in current:
                if name.startswith("local_policy."):
                    current[name].fill_(.25)
            for i, (archive, latest) in enumerate(((old, current), (current, old))):
                torch.save(archive, root / "models" / "model-00000001.pt")
                torch.save(dict(format="haojie-selfplay-training-v9", stats={"updates": 2},
                                pool=[dict(version=1)], model=latest), root / "checkpoint.pt")
                out = root / f"mean-{i}.pt"
                before = torch.get_rng_state()
                self.assertEqual(average_recent_weights(root, out, 2), [1, 2])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                mean = torch.load(out, weights_only=True)
                for name, value in mean.items():
                    if name.startswith("local_policy."):
                        self.assertTrue(torch.equal(value, torch.full_like(value, .125)), name)

    def check_average(self):
        network = Network
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            weights = network(tiny_config(32)).state_dict()
            values = [0.5, 1.0, 1.0078125, 1.0078125, 1.0078125]
            for step, value in enumerate(values, 1):
                weights["norm.weight"].fill_(value)
                torch.save(weights, root / "models" / f"model-{step:08}.pt")
            torch.save(
                dict(
                    format="haojie-selfplay-training-v9",
                    config={},
                    stats={"updates": 5},
                    pool=[dict(version=v) for v in range(1, 6)],
                    model=weights,
                ),
                root / "checkpoint.pt",
            )
            self.assertIs(type(load(root / "checkpoint.pt", "cpu")), network)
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
            with self.assertRaises(FileExistsError):
                average_recent_weights(root, root / "avg-1.pt", 1)
            for invalid in (0, 6):
                with self.assertRaises(ValueError):
                    average_recent_weights(root, root / "unused.pt", invalid)
            # 模型 4 属于已回滚的分支；模型 3 缺失时也不能退回去读 4。
            saved = torch.load(root / "checkpoint.pt", weights_only=True)
            saved["pool"] = [dict(version=3)]
            torch.save(saved, root / "checkpoint.pt")
            self.assertEqual(average_recent_weights(root, root / "current.pt", 2), [3, 5])
            (root / "models" / "model-00000003.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                average_recent_weights(root, root / "missing.pt", 2)
            self.assertFalse((root / "missing.pt").exists())

    def test_invalid_budgets_fail_before_loading_or_freezing(self):
        base = dict(games=2, depth=2, simulations=16, max_commands=100, seconds=0, seed=7,
                    device="cpu", value_temperature=1.5)
        with patch("training.haojie.evaluation.device_for_bf16") as device:
            for field, value in (("games", 3), ("seconds", -1), ("seconds", float("nan")),
                                 ("simulations", 0), ("max_commands", 0), ("depth", 1)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    evaluate(SimpleNamespace(**{**base, field: value}))
            device.assert_not_called()
        with self.assertRaisesRegex(ValueError, "两个单方回合"):
            list(play_frozen_pairs([], [{}], "cpu", 1, 1, 2, 30))

    def test_timed_pairs_preserve_real_commands_and_unfinished_results(self):
        torch.set_num_threads(1)
        net = Network(tiny_config(32))
        rows = [
            dict(**r, left=0, right=1) for r in paired_games(723, 2, ("reference",))
        ]
        results = list(
            play_frozen_pairs([net, net], rows, "cpu", 2, 2, 4, 30, parallel_games=1)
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
        stopped = list(play_frozen_pairs([net, net], rows, "cpu", 2, 2, 100, 1e-8))
        self.assertTrue(
            all(
                r["winner"] is None and r["truncation"] == "wall_clock"
                for _, r in stopped
            )
        )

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

    def test_history_queue_freezes_baseline_and_previous_for_this_run_only(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory) / "models"
            models.mkdir()
            for v in (16, 32, 48):
                (models / f"model-{v:08d}.pt").write_bytes(str(v).encode())
            config = Config(
                device="cpu", depth=7, simulations=3, history_evaluation_games=32
            )
            shared = Mock()
            schedule = HistoryEvaluationSchedule(directory, config, shared)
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
            self.assertEqual(shared.launch.call_count, 2)
            current = read_evaluation(directory, "history-evaluations")
            self.assertEqual((current["version"], current["opponents"], current["pending"]), (32, [16], 2))
            self.assertEqual((current["simulations"], current["depth"]), (3, 7))
            schedule.publish({**current, "state": "running"})
            self.assertEqual(read_evaluation(directory, "history-evaluations")["pending"], 1)
            schedule.close()
            for path in models.iterdir():
                path.unlink()
            job = shared.launch.call_args.args[0]
            manifest = json.loads((job / "round.json").read_text("utf-8"))
            self.assertEqual((manifest["version"], manifest["opponents"]), (48, [16, 32]))
            self.assertEqual((job / "model.pt").read_bytes(), b"48")
            self.assertEqual((job / "opponent-16.pt").read_bytes(), b"16")
            resumed = HistoryEvaluationSchedule(directory, config, shared)
            resumed.tick()
            resumed.close()
            self.assertEqual(shared.launch.call_count, 2)

    def test_history_native_round_uses_both_networks_same_mcts_and_depth(self):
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
            networks = [Network(tiny_config(16)), Network(tiny_config(32))]
            with patch("training.haojie.evaluation.load", side_effect=networks), patch(
                "training.haojie.evaluation.NativePool", wraps=NativePool
            ) as pools:
                evaluate_round(job)
            self.assertEqual([net._frozen_head.version for net in networks], [0, 1])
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

    def test_scheduled_rounds_rotate_seeds_and_record_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            shared = Mock()
            shared.stopping.is_set.return_value = False
            schedule = EvaluationSchedule(directory, Config(simulations=16), shared)
            try:
                for _ in range(2):
                    schedule.start(dict(version=5, model={}))
                manifests = [json.loads((c.args[0] / "round.json").read_text("utf-8"))
                             for c in shared.launch.call_args_list]
                self.assertNotEqual(manifests[0]["seed"], manifests[1]["seed"])
                self.assertEqual([m["simulations"] for m in manifests], [16,16])
                self.assertTrue(all(m["search_version"] == SEARCH_VERSION for m in manifests))
            finally:
                schedule.close()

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

    def test_incremental_score_requires_exactly_one_valid_mirror(self):
        a, b = list(paired_games(136, 2, ("easy",)))
        first, second = dict(a, winner=1), dict(b, winner="draw")
        scores = PairScores(["easy"], [second])
        scores.add(first)
        self.assertEqual((scores.counts["easy"]["wins"], scores.counts["easy"]["draws"]), (1, 1))
        scores.add(first)
        self.assertEqual(scores.counts["easy"], dict(
            pairs=0, wins=0, losses=0, draws=0, errors=0, unknown=0))
        self.assertEqual(paired_summary([first, dict(second, seed=0)])["easy"]["pairs"], 0)

    def test_bad_status_does_not_reset_round_numbers_or_block_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "evaluations"
            for index in [3, 6, 7]:
                job = root / f"round-{index}"
                job.mkdir(parents=True)
                atomic_json(job / "round.json", dict(round_index=index))
            (job / "round.json").write_text("invalid", encoding="utf-8")
            (root / "status.json").write_text("{", encoding="utf-8")
            self.assertEqual(read_evaluation(directory)["state"], "failed")
            schedule = EvaluationSchedule(directory, Config(), Mock())
            self.addCleanup(schedule.close)
            self.assertEqual(schedule.round_index, 6)

    def test_running_history_status_reads_only_committed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "history-evaluations"
            job = root / "round-1"
            job.mkdir(parents=True)
            atomic_json(root / "status.json", dict(state="running", completed=1, round=job.name))
            (job / "results.jsonl").write_text('{"seed":71}\n{"seed":', encoding="utf-8")
            status = read_evaluation(directory, "history-evaluations")
            self.assertEqual(status["results"], [{"seed": 71}])
            # 解析异常只降级评测面板，不能让整个控制台无法输出严格 JSON。
            for invalid in ("NaN", "Infinity", "1e999"):
                (job / "results.jsonl").write_text('{"seconds":' + invalid + '}\n', encoding="utf-8")
                status = read_evaluation(directory, "history-evaluations")
                self.assertEqual(status["state"], "failed")
                json.dumps(status, allow_nan=False)

    def test_async_snapshot_no_overlap_and_failure_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            shared = Mock()
            shared.stopping.is_set.return_value = False
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=1), shared)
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
            schedule.running = Future()
            schedule.next_at = 0
            schedule.tick(local)
            local.submit.assert_called_once()
            schedule.close()

    def test_overrun_skips_busy_trigger_and_leaves_mirror_games_running(self):
        with tempfile.TemporaryDirectory() as directory, patch("time.monotonic", return_value=0.) as clock:
            shared, local = Mock(), Mock()
            shared.stopping.is_set.return_value = False
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=14400), shared)
            self.addCleanup(schedule.close)
            # 第 22 轮耗时 4 小时 4 分 31 秒。第二个触发点到达时仍在进行。
            schedule.running = active = Future()
            schedule.next_at = 28800.
            clock.return_value = 28800.5
            schedule.tick(local)
            self.assertFalse(active.done())
            self.assertEqual(schedule.next_at, 43200.)
            active.set_result(True)
            clock.return_value = 29071.
            schedule.tick(local)
            local.submit.assert_not_called()
            self.assertEqual(schedule.round_index, 0)
            clock.return_value = 43200.
            schedule.tick(local)
            local.submit.assert_called_once_with("evaluation")

    def test_long_snapshot_skips_multiple_intervals_without_catchup_or_seed_change(self):
        with tempfile.TemporaryDirectory() as directory, patch("time.monotonic", return_value=0.) as clock:
            shared, local = Mock(), Mock()
            shared.stopping.is_set.return_value = False
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=10), shared)
            self.addCleanup(schedule.close)
            local.submit.return_value = Future()
            clock.return_value = 10.
            schedule.tick(local)
            clock.return_value = 41.
            schedule.tick(local)
            self.assertEqual(schedule.next_at, 50.)
            self.assertEqual(schedule.round_index, 0)
            local.submit.assert_called_once_with("evaluation")

    def test_restart_waits_a_full_interval_and_preserves_seed_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "evaluations"
            root.mkdir()
            atomic_json(root / "status.json", dict(
                state="stopped", round_index=13, started_at=time.time() - 86400,
                completed=2, total=12,
            ))
            shared, local = Mock(), Mock()
            shared.stopping.is_set.return_value = False
            with patch("time.monotonic", return_value=100.) as clock:
                schedule = EvaluationSchedule(directory, Config(evaluation_seconds=14400), shared)
                self.addCleanup(schedule.close)
                self.assertEqual(schedule.round_index, 13)
                schedule.tick(local)
                clock.return_value = 14499.99
                schedule.tick(local)
                local.submit.assert_not_called()
                clock.return_value = 14500.
                schedule.tick(local)
                local.submit.assert_called_once_with("evaluation")
                shared.launch.assert_not_called()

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
            shared = Mock()
            shared.stopping.is_set.return_value = False
            schedule = EvaluationSchedule(directory, Config(evaluation_seconds=1), shared)
            local = Mock()
            schedule.next_at = 0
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
            weights = Network(tiny_config(32)).state_dict()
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
            self.check_replays(job, status["results"])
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
            def bad_difficulty(row, number, scripted):
                # 让真实 Rust 工作者在单局手工方行动时返回错误，其余局继续。
                game = native_game(row, number, scripted)
                if number == 1:
                    game["difficulty"] = "invalid"
                return game

            torch.save(Network(tiny_config(16)).state_dict(), job / "model.pt")
            with patch("training.haojie.evaluation.native_game", side_effect=bad_difficulty):
                evaluate_round(job)
            status = read_evaluation(directory)
            self.assertEqual(status["completed"], 12)
            self.assertEqual(
                status["summary"]["easy"],
                dict(pairs=0, wins=0, losses=0, draws=0, unknown=3, errors=1),
            )
            self.assertEqual(status["summary"]["hard"]["unknown"], 4)
            self.assertEqual(sum("error" in r for r in status["results"]), 1)
            self.assertFalse(list(job.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
