"""诊断开销开关、嵌套计时和无同步事件收割的 CPU 验收。"""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from training.haojie.profiling import Profile, TraceWindow
from training.haojie.runtime import pipeline
from training.haojie.runtime.profile_log import ProfileLog


class ProfilingTests(unittest.TestCase):
    def test_benchmark_without_nvidia_smi_still_collects_cpu(self):
        from training.tests import bench_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bench_pipeline.atomic_json(
                directory / "monitor.json",
                dict(full_at=bench_pipeline.time.perf_counter() - 10, live=1, capacity=1, backlog=1),
            )
            with (
                patch.object(bench_pipeline.shutil, "which", return_value=None),
                patch.object(bench_pipeline, "start_windows_gpu_memory", side_effect=OSError),
                patch.object(bench_pipeline.time, "sleep", lambda _: (directory / "STOP-MONITOR").touch()),
            ):
                bench_pipeline.sample(directory, "cuda")
            data = json.loads((directory / "utilization.json").read_text())
            self.assertEqual(data["steady_samples"], 1)
            self.assertEqual(data["gpu"]["active_percent"], bench_pipeline.summarize([]))

    def test_windows_gpu_memory_only_sums_training_pids_and_preserves_missing_counters(self):
        from training.tests.bench_pipeline import process_gpu_memory

        counters = [
            {"InstanceName": "pid_71_luid_a", "Path": r"\Shared Usage", "CookedValue": 30},
            {"InstanceName": "pid_71_luid_b", "Path": r"\shared usage", "CookedValue": 40},
            {"InstanceName": "pid_71_luid_a", "Path": r"\Dedicated Usage", "CookedValue": 0},
            {"InstanceName": "pid_712_luid_a", "Path": r"\Shared Usage", "CookedValue": 12},
        ]
        result = process_gpu_memory(counters, {71})
        self.assertEqual((result["shared_bytes"], result["dedicated_bytes"]), (70, 0))
        self.assertIsNone(process_gpu_memory(counters, {712})["dedicated_bytes"])
        self.assertIsNone(process_gpu_memory(None, {71}))

    def test_batch_costs_use_request_wait_and_separately_sampled_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = ProfileLog(Path(tmp), {"updates": 0})
            queues = {
                "published": {"sizes": {"8": 50, "64": 50}, "wait_ns": 90_000_000},
                "frozen_small": {"sizes": {"1": 2, "3": 8}, "wait_ns": 10_000_000},
            }
            streams = {
                "published": {"count": 4, "stream_elapsed_seconds": .008},
                "frozen_small": {"count": 1, "stream_elapsed_seconds": .005},
            }
            stats = dict(
                updates=10,
                inference_mix={"frozen_small": dict(batches=10, requests=26)},
                profile_native={"batching": {"groups": queues}},
                profile_gpu={
                    "sampling": {"state": {"every": 32}},
                    "inference_streams": streams,
                    "observations": {"state.service_us.frozen_small": {"count": 9, "sum": 20250}},
                },
            )
            first = log.snapshot(stats, 5, "running")["interval"]
            self.assertEqual(first["inference_every"], 32)
            published = first["batch"]["published"]
            self.assertEqual((published["p50"], published["p95"]), (8, 64))
            small = first["batch"]["frozen_small"]
            self.assertEqual((small["batches"], small["requests"]), (10, 26))
            self.assertEqual((small["timed_batches"], small["device_ms"]), (1, 5))
            self.assertEqual((small["delivered"], small["service_ms"]), (9, 20.25))
            self.assertEqual((small["device_share"], small["queue_share"]), (.2, .1))
            queues["published"]["sizes"]["64"] += 1
            queues["frozen_small"]["sizes"]["1"] += 1
            queues["frozen_small"]["wait_ns"] += 2_000_000
            streams["published"].update(count=5, stream_elapsed_seconds=.011)
            stats["profile_gpu"]["observations"]["state.service_us.frozen_small"].update(count=11, sum=24000)
            report = log.snapshot(stats, 35, "running")
            second = report["interval"]["batch"]
            self.assertEqual(second["frozen_small"]["delivered"], 2)
            self.assertEqual(second["frozen_small"]["service_ms"], 3.75)
            self.assertEqual(second["frozen_small"]["sizes"], {1: 1})
            self.assertEqual(second["frozen_small"]["queue_ms"], 2)
            self.assertEqual(second["published"]["device_ms"], 3)
            # 小批没有完成计时，不能填 0% 或把当前版标成占满设备。
            self.assertNotIn("device_share", second["published"])
            self.assertNotIn("device_share", second["frozen_small"])
            # 合并分布后第 51 批落到 64，不能平均两个区间的中位数。
            total = report["cumulative"]["batch"]
            self.assertEqual(total["published"]["p50"], 64)
            small = total["frozen_small"]
            self.assertEqual((small["batches"], small["requests"]), (11, 27))
            self.assertEqual((small["delivered"], small["service_ms"]), (11, 24))
            self.assertAlmostEqual(small["queue_share"], 12 / 102, places=6)
            self.assertAlmostEqual(small["device_share"], 55 / (55 + 101 * 11 / 5), places=6)

    def test_sampling_uses_each_groups_own_submission_index(self):
        with patch.dict(os.environ, HAOJIE_PROFILE="sample"):
            profile = Profile()
        for index in range(33):
            self.assertEqual(profile.select("state", profile.inference_every, index=index),
                             index in (0, 32))
        self.assertTrue(profile.select("state", profile.inference_every, index=0))
        self.assertEqual(profile.sampling["state"]["sample_calls"], 3)
        with patch.dict(os.environ, HAOJIE_PROFILE="1"):
            self.assertEqual(Profile().inference_every, 1)

    def test_interval_totals_events_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats = dict(updates=500, commands=3000, inference_queue_seconds=8.0)
            log = ProfileLog(root, stats)
            worker = {"phases": {"decoder": dict(calls=7, exclusive_ns=1500000)}}
            stats.update(
                updates=510, commands=3100, inference_queue_seconds=8.5,
                replay_terminal_queue=26,
                profile_native={"workers": [worker, worker], "every": 17, "batching": {"calls": 10}},
                profile_gpu={"stream_stages": {"forward": dict(count=2, stream_elapsed_seconds=.01)}},
                inference_mix={"published": dict(batches=5, requests=90)},
                cuda_graphs={"state": dict(batches=5, reuse=4, shape={"real_pairs": 21}),
                             "frozen": {"switches": 3}},
            )
            first = log.snapshot(stats, 5, "running")["interval"]
            self.assertEqual(first["rust_every"], 17)
            self.assertEqual(first["queue"]["calls"], 10)
            self.assertEqual(first["rust"]["decoder"], dict(count=14, ms=3))
            self.assertEqual(first["stream"]["forward"], dict(count=2, ms=10))
            self.assertEqual(first["graph"]["real_pairs"], 21)
            self.assertEqual(first["graph"]["switches"], 3)
            self.assertEqual(first["updates"], 10)
            self.assertEqual(first["inference_queue_seconds"], .5)
            self.assertEqual(first["replay"], dict(replay_terminal_queue=26))
            stats["replay_terminal_queue"] = 2
            with patch("time.perf_counter", return_value=2.5), patch("time.time", return_value=10):
                log.event("publish", 2, 511)
            self.assertIs(log.snapshot(stats, 10, "running")["interval"], first)
            stats["inference_mix"]["published"].update(batches=8, requests=120)
            second = log.snapshot(stats, 35, "running")
            self.assertEqual(second["interval"]["replay"], dict(replay_terminal_queue=2))
            self.assertEqual(second["interval"]["batch"]["published"], dict(batches=3, requests=30))
            self.assertEqual(second["interval"]["rust"], {})
            total = second["cumulative"]
            self.assertEqual((total["seconds"], total["updates"], total["commands"]), (35, 10, 100))
            self.assertEqual(total["batch"]["published"], dict(batches=8, requests=120))
            self.assertEqual(total["rust"], first["rust"])
            self.assertEqual(second["events"][0]["ms"], 500)
            self.assertEqual(second["events"][0]["time"], 9.5)
            log.snapshot(stats, 36, "saved")
            new = ProfileLog(root, dict(updates=510))
            restarted = new.snapshot({"updates": 513}, 3, "saved")
            self.assertFalse(restarted["events"])
            self.assertEqual(restarted["cumulative"]["updates"], 3)
            self.assertFalse(restarted["cumulative"]["batch"])
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertTrue(all("cumulative" not in row for row in rows))
            self.assertNotEqual(rows[0]["session"], rows[-1]["session"])
            self.assertEqual(rows[-1]["updates"], 3)
            self.assertEqual(rows[-2]["seconds"], 1)

    def test_replay_origin_and_small_masses_survive_log_rotation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = ProfileLog(root, {"updates": 10})
            phase = {"terminal": 1, "terminal_mass": 1 / 16, "terminal_game_mass_sq": 1 / 256}
            stats = dict(updates=11, run_first_game=11317, replay_by_phase={"1-10": phase})
            log.snapshot(stats, 5, "running")
            # 同局再次抽到后，平方和增量等于新旧累计值之差。
            phase.update(terminal=2, terminal_mass=2 / 16, terminal_game_mass_sq=4 / 256)
            stats["updates"] = 12
            log.snapshot(stats, 35, "saved")
            ProfileLog(root, {"updates": 12}).snapshot(
                dict(updates=13, run_first_game=11700), 1, "saved"
            )
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual([r["run_first_game"] for r in rows], [11317, 11317, 11700])
            self.assertEqual(rows[-1]["replay_by_phase"], {})
            first, second = [r["replay_by_phase"]["1-10"] for r in rows[:2]]
            self.assertEqual(first["terminal_game_mass_sq"], 1 / 256)
            self.assertEqual(second["terminal_game_mass_sq"], 3 / 256)
            self.assertEqual({k: first[k] + second[k] for k in phase}, phase)

    def test_profile_write_failure_is_visible_and_nonfatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = ProfileLog(Path(tmp), {})
            log.path.mkdir()
            report = log.snapshot({"updates": 1}, 5, "running")
            self.assertTrue(report["error"])
            self.assertEqual(report["interval"]["updates"], 1)

    def test_midgame_fixture_obeys_short_source_budget(self):
        from training.tests import bench_pipeline

        for saved in (False, True):
            with self.subTest(saved=saved), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "midgame.pkl"
                argv = ["bench_pipeline", "--checkpoint", "v9.pt", "--prepare-midgame", str(path),
                        "--commands", "1", "--simulations", "2", "--device", "cpu"]
                if saved:
                    argv.append("--saved-opponents")
                with (
                    patch("sys.argv", argv),
                    patch("torch.load", return_value={}),
                    patch.object(bench_pipeline, "starting_positions", return_value=([], [])) as prepare,
                ):
                    bench_pipeline.main()
                    prepare.assert_called_once_with({}, midgame=True, commands=1, simulations=2,
                                                    device="cpu", saved_opponents=saved)
                    self.assertTrue(path.is_file())

    def test_graph_reuse_excludes_captures_and_fallbacks(self):
        from training.haojie.profiling import GraphStats
        stats = GraphStats()
        for hit in (False, True, False):
            stats.executed((4, 16, 0), hit)
        stats.capture(.25)
        stats.capture(.5)
        stats.miss("shape")
        result = stats.report()
        self.assertEqual(result["reuse_rate"], 0.25)
        self.assertEqual(result["recapture"], 1)
        self.assertEqual(result["shape"]["bucket_pairs"], 3072)

        frozen = GraphStats()
        frozen.capture(.125)
        frozen.executed((1, 8, 0), False)
        frozen.executed((1, 8, 0), True)
        frozen.miss("shape")
        frozen.miss("cold")
        combined = stats.report(frozen)
        self.assertEqual(combined["batches"], 8)
        self.assertEqual(combined["reuse_rate"], 0.25)
        self.assertEqual(combined["shape"]["bucket_pairs"], 3200)
        self.assertEqual(combined["capture_attempts"], 3)
        self.assertEqual(combined["capture_wall_seconds"], .875)
        self.assertEqual(combined["max_capture_wall_seconds"], .5)
        self.assertEqual(combined["fallback"], {"shape": 2, "cold": 1})
        self.assertEqual(stats.report(), result)

    def test_bench_feedback_with_and_without_slots(self):
        import numpy as np
        from training.haojie.native import ENTITY_WIDTH, POLICY_WIDTH
        from training.tests.bench_pipeline import Feedback

        values = np.arange(4 + ENTITY_WIDTH + POLICY_WIDTH, dtype=np.float32).reshape(1, -1)

        class Stub:
            def infer(self, batch, *, asynchronous):
                def finish():
                    batch.reply(values[:, :4].copy() if batch.compact else values.copy(), None)

                if asynchronous:
                    return None, finish
                finish()

        def make(context, compact=False):
            row = SimpleNamespace(
                index=0, game=0, step=1, context=context, entities=1, records=1
            )
            return SimpleNamespace(
                rows=[row], desc=SimpleNamespace(n=1), count=1, reply=Mock(), compact=compact
            )

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                os.environ, {"HAOJIE_BENCH_FEEDBACK": str(Path(folder) / "f.pkl")}
            ),
        ):
            record = Feedback(Stub, True)
            expected = []
            for context in (7, 8, 7):
                values += 1
                expected.append(values.copy())
                with patch("training.tests.bench_pipeline.time.perf_counter", side_effect=[1, 1.125]):
                    _, finish = record.infer(Stub(), make(context, compact=context == 8), asynchronous=True)
                    self.assertEqual(len(record.service_ms), len(expected) - 1)
                    finish()
            record.finish(1)
            self.assertEqual(record.service_ms, [125.] * 3)
            values[:] = 3
            for asynchronous in (False, True):
                # 同轮预取的两条回应分批逆序到达，仍应逐位置匹配，并检查缺失的行。
                replay = Feedback(Stub, False)
                for context, index in ((8, 1), (7, 0), (7, 2)):
                    # 全边界行的回填可能从四列换为完整宽度，反向切换也须保留原价值。
                    batch = make(context, compact=index == 2)
                    send = batch.reply
                    result = replay.infer(Stub(), batch, asynchronous=asynchronous)
                    if asynchronous:
                        result[1]()
                    result_row = expected[index].copy()
                    if context == 8:
                        result_row[:, 4:] = values[:, 4:]
                    if batch.compact:
                        result_row = result_row[:, :4]
                    np.testing.assert_array_equal(send.call_args.args[0], result_row)
                    if context == 8:
                        with self.assertRaisesRegex(AssertionError, "数量不匹配"):
                            replay.finish(1)
                replay.finish(1)
                self.assertEqual(len(replay.service_ms), len(expected))
                with self.assertRaisesRegex(AssertionError, "多余"):
                    replay.infer(Stub(), make(8), asynchronous=False)

    def test_benchmark_keeps_saved_opponents_distinct_beyond_sixteen_lanes(self):
        import numpy as np
        from training.tests.bench_pipeline import Feedback, records, saved_matchups

        lanes = [
            dict(steps=i, environment={"state": {"serial": i}},
                 game=dict(seed=700+i, learner=1+i%2, opponent="history", version=i+5))
            for i in range(65)
        ]
        lanes[1]["game"] = dict(seed=701, learner=2, opponent="self")
        self.assertNotIn("version", saved_matchups(lanes)[1]["assignment"])
        self.assertEqual(len(saved_matchups(lanes)), 64)
        starts = saved_matchups(lanes[:17])
        self.assertEqual(starts[16]["assignment"], dict(learner=1, opponent="history", version=21))
        with self.assertRaisesRegex(ValueError, "历史对手"):
            saved_matchups([dict(game=dict(opponent="teacher", learner=1))])

        class Stub:
            def infer(self, batch, *, asynchronous):
                batch.reply(np.full((1, 4), batch.value, dtype=np.float32), None)

        def player(feedback, game, version, value, *, mixed=False):
            row = SimpleNamespace(index=0, game=game, step=1, context=3, entities=1, records=0)
            batch = SimpleNamespace(rows=[row], count=1, value=value, reply=Mock(),
                                    versions=[version] if mixed else None,
                                    desc=SimpleNamespace(n=1, version=-2 if mixed else version))
            send = batch.reply
            feedback.infer(Stub(), batch, asynchronous=False)
            return send.call_args.args[0][0, 0]

        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, {"HAOJIE_BENCH_FEEDBACK": str(Path(folder) / "f.pkl")}
        ):
            options = dict(cases=len(starts), check_version=True)
            record = Feedback(Stub, True, **options)
            for i in range(17):
                player(record, i, i + 5, i)
            record.finish(17)
            frozen = Feedback(Stub, False, **options)
            self.assertEqual(player(frozen, 16, 21, -1, mixed=True), 16)
            self.assertEqual(player(frozen, 17, 5, -1), 0)
            with self.assertRaisesRegex(AssertionError, "冻结请求分岔"):
                player(frozen, 0, 21, -1)

        games = {i: {"metadata": dict(winner=None, status="truncated", timeline=[i % 17]),
                     "chunks": []} for i in range(34)}
        self.assertEqual(len(records(34, games, cases_count=17)["cases"]), 17)
        games[33]["metadata"]["timeline"] = [0]
        with self.assertRaises(AssertionError):
            records(34, games, cases_count=17)

    def test_fixed_workload_ignores_live_comparisons_and_finishes_last_update(self):
        from training.haojie.runtime.storage import GameBuffer
        from training.haojie.runtime.trainer import Trainer
        from training.tests.bench_pipeline import fixed_learning
        from training.tests.helpers import empty_bundle, tiny_trainer_config

        with tempfile.TemporaryDirectory() as root:
            trainer = Trainer(root, tiny_trainer_config(batch=32, sample_reuse=0))
            writer = GameBuffer(dict(id=0))
            writer.sample(empty_bundle(), [], 1, 1)
            writer.transition(dict(ply=1, winner=1, metrics=[0.] * 4))
            source = [writer.flush()]
            fixed_learning(trainer, source, updates=2, paced=True)
            self.assertEqual(trainer.credit, 0)
            fixed_learning(trainer, source, updates=2)
            trainer.comparisons.append(dict(bundle=empty_bundle(), decisions=[]))
            for remaining in (32, 0):
                self.assertGreaterEqual(trainer.credit, trainer.config.batch)
                trainer.credit -= len(trainer.training_batch())
                self.assertEqual(trainer.credit, remaining)

    def test_disabled_never_reads_clock_or_creates_cuda_event(self):
        with (
            patch.dict(os.environ, {"HAOJIE_PROFILE": "0"}),
            patch(
                "training.haojie.profiling.time.perf_counter",
                side_effect=AssertionError("关闭诊断时读取了墙钟"),
            ),
            patch(
                "training.haojie.profiling.time.thread_time",
                side_effect=AssertionError("关闭诊断时读取了线程时钟"),
            ),
            patch(
                "training.haojie.profiling.torch.cuda.Event",
                side_effect=AssertionError("关闭诊断时创建了 CUDA Event"),
            ),
        ):
            profile = Profile()
            self.assertFalse(profile.select("encode", 32, 4))
            profile.observe("batch", 16)
            with profile.stage("encode", cuda=True, batch_group="frozen_small"):
                pass
            report = profile.report()
        self.assertEqual(report["host_stages"], {})
        self.assertEqual(report["stream_stages"], {})
        self.assertEqual(report["sampling"], {})
        self.assertEqual(report["pending_events"], 0)
        self.assertEqual(report["observations"], {})

    def test_nested_exclusive_times_and_observations(self):
        with (
            patch.dict(os.environ, {"HAOJIE_PROFILE": "1"}),
            patch(
                "training.haojie.profiling.time.perf_counter",
                side_effect=[0, 2, 3, 5, 8, 10],
            ),
            patch(
                "training.haojie.profiling.time.thread_time",
                side_effect=[0, 1, 2, 3, 5, 6],
            ),
        ):
            profile = Profile()
            for value in (2, 32, 33):
                profile.observe("batch", value)
            with profile.stage("outer"):
                with profile.stage("middle"):
                    with profile.stage("inner"):
                        pass
            report = profile.report()
        self.assertEqual(
            report["observations"]["batch"],
            {
                "count": 3,
                "sum": 67,
                "max": 33,
                "histogram": {"2": 1, "32": 1, "64": 1},
            },
        )
        stages = report["host_stages"]
        for name, wall, exclusive_wall, cpu, exclusive_cpu in (
            ("outer", 10, 4, 6, 2),
            ("middle", 6, 4, 4, 3),
            ("inner", 2, 2, 1, 1),
        ):
            self.assertEqual(
                stages[name],
                {
                    "count": 1,
                    "inclusive_wall_seconds": wall,
                    "exclusive_wall_seconds": exclusive_wall,
                    "inclusive_thread_cpu_seconds": cpu,
                    "exclusive_thread_cpu_seconds": exclusive_cpu,
                },
            )
        self.assertEqual(sum(s["exclusive_wall_seconds"] for s in stages.values()), 10)
        self.assertEqual(
            sum(s["exclusive_thread_cpu_seconds"] for s in stages.values()), 6
        )

    def test_cuda_events_wait_for_query_without_synchronizing(self):
        start, end = Mock(), Mock()
        start.elapsed_time.return_value = 12.5
        end.query.side_effect = [False, True]
        for event in (start, end):
            event.synchronize.side_effect = AssertionError("诊断调用了事件同步")
        with (
            patch.dict(os.environ, {"HAOJIE_PROFILE": "1"}),
            patch(
                "training.haojie.profiling.torch.cuda.Event", side_effect=[start, end]
            ),
            patch(
                "training.haojie.profiling.torch.cuda.synchronize",
                side_effect=AssertionError("诊断调用了设备同步"),
            ),
        ):
            profile = Profile()
            with profile.stage("encode", cuda=True, batch_group="frozen_small"):
                pass
            waiting = profile.report()
            self.assertEqual(waiting["pending_events"], 1)
            self.assertEqual(waiting["stream_stages"], {})
            self.assertEqual(waiting["inference_streams"], {})
            start.elapsed_time.assert_not_called()
            completed = profile.report()
            self.assertEqual(completed["pending_events"], 0)
            self.assertEqual(
                completed["stream_stages"]["encode"],
                {"count": 1, "stream_elapsed_seconds": 0.0125},
            )
            self.assertEqual(completed["inference_streams"]["frozen_small"],
                             completed["stream_stages"]["encode"])
            self.assertEqual(profile.report(), completed)
        start.record.assert_called_once_with()
        end.record.assert_called_once_with()
        self.assertEqual(end.query.call_count, 2)
        start.elapsed_time.assert_called_once_with(end)

    def test_trace_window_and_run_profile_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            delayed = Path(directory) / "delayed.json"
            with (
                patch.dict(
                    os.environ,
                    {"HAOJIE_TRACE": str(delayed), "HAOJIE_TRACE_START_SECONDS": "20"},
                ),
                patch(
                    "training.haojie.profiling.time.perf_counter",
                    side_effect=[0, 19, 20],
                ),
                patch("training.haojie.profiling.torch.profiler.profile"),
            ):
                trace = TraceWindow(Profile(), "cpu")
                trace.step({})
                trace.step({})
                self.assertIsNone(trace.profiler)
                trace.step({})
                trace.complete({"updates": 1})
                trace.close()
            meta = json.loads(
                delayed.with_suffix(".meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["start"]["iteration"], 3)
            self.assertEqual(meta["completed_loops"], 1)

            for complete_count in (0, 1, 32):
                with self.subTest(complete_count=complete_count):
                    path = Path(directory) / f"trace-{complete_count}.json"
                    with (
                        patch.dict(
                            os.environ,
                            {"HAOJIE_PROFILE": "0", "HAOJIE_TRACE": str(path)},
                        ),
                        patch("training.haojie.profiling.torch.profiler.profile"),
                    ):
                        trace = TraceWindow(Profile(), "cpu")
                        for _ in range(63):
                            trace.step({"updates": 0})
                        trace.step({"updates": 0})
                        for index in range(complete_count):
                            if index:
                                trace.step({"updates": index})
                            trace.complete({"updates": index + 1})
                        if complete_count == 32:
                            trace.step({"updates": 32})
                        else:
                            # 零个完整循环模拟首圈中途异常；最终计数也须保留。
                            trace.close({"updates": 7 if complete_count == 0 else 1})
                    metadata = json.loads(
                        path.with_suffix(".meta.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(metadata["completed_loops"], complete_count)
                    self.assertEqual(metadata["partial"], complete_count < 32)
                    self.assertEqual(
                        metadata["last_completed_iteration"],
                        63 + complete_count if complete_count else None,
                    )
                    self.assertEqual(
                        metadata["incomplete_iteration"],
                        64 if complete_count == 0 else None,
                    )
                    self.assertEqual(
                        metadata["end"]["stats"]["updates"],
                        7 if complete_count == 0 else complete_count,
                    )

        trainer = SimpleNamespace(
            stats={
                "updates": 9,
                "profile_gpu": {"old": True},
                "profile_native": {"old": True},
                "profile_coordinator": {"old": True},
            },
            initial={},
            saved_workers={},
            memory_guard=None,
            config=object(),
            published=9,
            pool=SimpleNamespace(entries=[]),
            directory="unused",
        )
        # 在创建 GPU 所有者前停止，只检查运行入口的恢复清理。
        with patch.object(
            pipeline, "Executor", side_effect=RuntimeError("检查到此为止")
        ):
            with self.assertRaisesRegex(RuntimeError, "检查到此为止"):
                pipeline.run(trainer)
        self.assertEqual(trainer.stats, {"updates": 9})


if __name__ == "__main__":
    unittest.main()
