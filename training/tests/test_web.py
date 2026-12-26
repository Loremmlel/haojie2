"""本机控制协议与配置约束；不启动训练或加载原生规则库。"""

from dataclasses import asdict
import io
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from training.haojie.runtime.config import CHECKPOINT_FORMAT, Config, HOT_FIELDS
from training.haojie.web.controller import Controller
from training.haojie.web.server import _open_existing, serve, server
from training.haojie.web.settings import defaults, schema, validate


class WebTests(unittest.TestCase):
    def test_close_during_startup_waits_for_the_child_to_own_the_directory(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            control.name = "run"
            path = control.directory(control.name)
            path.mkdir()
            stop = path / "STOP"
            process = control.process = Mock()
            process.poll.return_value = None
            control.state = "starting"
            # 模拟加载中关闭服务。子进程未取得锁时，目录可能仍属于另一位写者。
            control.close()
            self.assertFalse(stop.exists())
            process.stdin.write.assert_not_called()
            with self.assertRaisesRegex(ValueError, "关闭"):
                control.control("start", "late", revision=control.revision, session=control.session)
            process.stdout = io.StringIO(json.dumps(dict(event="writer_ready", pid=123)))
            process.wait.return_value = 0
            control._read(process)
            self.assertFalse(stop.exists())
            process.stdin.write.assert_called_once_with(json.dumps({"action": "stop"}) + "\n")

    def test_controls_only_target_the_original_child_and_failed_delivery_cannot_restart(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            control.name, control.state = "run", "running"
            path = control.directory(control.name)
            path.mkdir()
            child = control.process = Mock(stdout=io.StringIO())
            child.poll.return_value = None
            child.stdin.flush.side_effect = BrokenPipeError("closed")
            child.wait.return_value = 0
            args = dict(config={"batch": 64}, revision=0, session=control.session)
            with self.assertRaises((ValueError, OSError)):
                control.control("apply", **args)
            self.assertIsNone(control.restart)
            self.assertEqual((control.state, control.revision), ("running", 0))
            with self.assertRaises(BrokenPipeError):
                control.control("stop", revision=0, session=control.session)
            self.assertEqual((control.state, control.revision), ("running", 0))
            # 子进程退出到读线程完成收尾之间，目录可能已有新写者。
            child.poll.return_value = 0
            with self.assertRaisesRegex(ValueError, "退出"):
                control.control("apply", **args)
            control.control("stop", revision=0, session=control.session)
            self.assertEqual(control.state, "stopping")
            self.assertFalse((path / "STOP").exists())
            self.assertEqual(child.stdin.write.call_count, 2)
            with patch.object(control, "_launch") as launch:
                control._read(child)
                launch.assert_not_called()

    def test_late_configured_ack_during_close_does_not_reopen_controls(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            control.trainer_pid = 123
            control.state = "updating"
            child = control.process = Mock()
            child.poll.return_value = None
            child.wait.return_value = 0
            control.close()
            self.assertEqual(control.state, "stopping")

            def replies():
                yield json.dumps(dict(event="configured", config=dict(defaults(), temperature=.75)))
                self.assertEqual(control.state, "stopping")

            child.stdout = replies()
            control._read(child)
            self.assertEqual(control.config["temperature"], .75)
            self.assertEqual(control.state, "saved")
            child.stdin.write.assert_called_once()

    def test_failed_stop_marker_or_failed_restart_returns_control(self):
        for event in (None, {"event": "stop_error", "message": "STOP 无法写入"}):
            with self.subTest(event=event), tempfile.TemporaryDirectory() as folder, patch.object(
                Controller, "_sample_loop"
            ):
                control = Controller(folder)
                control.name, control.state = "run", "running"
                path = control.directory(control.name)
                path.mkdir()
                (path / "checkpoint.pt").touch()
                child = control.process = Mock(stdout=io.StringIO(json.dumps(event) if event else ""))
                child.poll.return_value = None
                child.wait.return_value = 0
                control.control("apply", config={"batch": 64}, revision=0, session=control.session)
                with patch.object(control, "_launch", side_effect=OSError("spawn failed")) as launch:
                    control._read(child)
                    self.assertEqual(launch.call_count, 0 if event else 1)
                self.assertIsNone(control.restart)
                self.assertEqual(control.state, "saved" if event else "error")
                self.assertIn("STOP" if event else "spawn failed", control.message)
                self.assertFalse(control.snapshot()["running"])
                with patch.object(control, "_launch") as launch:
                    control.control("resume", revision=control.revision, session=control.session)
                    launch.assert_called_once()
                control.close()

    def test_failed_creation_keeps_previous_run_and_history(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            control.name, control.state = "first", "saved"
            path = control.directory(control.name)
            path.mkdir()
            control.stats = {"updates": 17}
            control.logs.append("first")
            control._point({"cps": 41})
            with patch("subprocess.Popen", side_effect=OSError("spawn failed")):
                with self.assertRaisesRegex(OSError, "spawn failed"):
                    control.control("start", "second", revision=0, session=control.session)
            snap = control.snapshot()
            self.assertEqual((snap["run"], snap["state"], snap["revision"]), ("first", "saved", 0))
            self.assertEqual(snap["stats"], {"updates": 17})
            self.assertEqual(snap["logs"], ["first"])
            self.assertEqual(snap["history"][0]["cps"], 41)
            self.assertFalse((Path(folder) / "second").exists())

    def test_reselect_same_run_invalidates_old_history_without_reusing_sequence(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("same")
            path.mkdir()
            (path / "status.json").write_text(json.dumps(dict(config=defaults())), encoding="utf-8")
            selected = control.control("select", "same", revision=0, session=control.session)
            self.assertEqual(selected["state"], "error")
            self.assertFalse(selected["checkpoint"])
            self.assertIn("缺少完整恢复点", selected["message"])
            (path / "checkpoint.pt").touch()
            (path / "status.json").write_text(
                json.dumps(dict(config=defaults(), status="failed", error="old failure")),
                encoding="utf-8",
            )
            control._point({"cps": 41})
            before = control.snapshot()
            selected = control.control("select", "same", revision=1, session=control.session, since=1)
            self.assertEqual(selected["state"], "error")
            self.assertTrue(selected["checkpoint"])
            self.assertIn("old failure", selected["message"])
            self.assertEqual(selected["sequence"], before["sequence"])
            self.assertEqual(selected["history"], [])
            self.assertNotEqual(before["history_start"], selected["history_start"])
            control._point({"cps": 7})
            snap = control.snapshot(since=1)
            self.assertEqual(snap["history_start"], snap["history"][0]["id"])
            self.assertEqual(snap["history"][0]["cps"], 7)

    def test_invalid_observations_cannot_break_status_or_switch_runs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            control.name, control.state = "first", "saved"
            control.directory(control.name).mkdir()
            path = control.directory("second")
            path.mkdir()
            config = json.dumps(defaults())
            for invalid in ("NaN", "-Infinity", "1e999"):
                text = '{"config":' + config + ',"loss":{"policy":' + invalid + '}}'
                (path / "status.json").write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    control.control("select", "second", revision=0, session=control.session)
                self.assertEqual((control.name, control.revision), ("first", 0))
            lines = [
                "ordinary log",
                json.dumps({"event": "started", "config": defaults()}),
                '{"status":"running","updates":1,"loss":{"policy":NaN}}',
                '{"status":"running","updates":2}',
                '{"status":"running","updates":3,"loss":{"policy":1e999}}',
            ]
            child = control.process = Mock(stdout=io.StringIO("\n".join(lines)))
            child.wait.return_value = 0
            control._read(child)
            snap = control.snapshot()
            self.assertEqual(snap["stats"]["updates"], 2)
            self.assertIn("ordinary log", snap["logs"])
            self.assertEqual(sum("忽略异常训练上报" in line for line in snap["logs"]), 2)
            json.dumps(snap, allow_nan=False)

    def test_profile_sample_preserves_zero_gpu_and_omits_unknown_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(Controller, "_sample_loop"):
                control = Controller(folder)
                control.sampler.join()
            control.name = "probe"
            path = control.directory(control.name)
            path.mkdir()
            control.stats = {"runtime_profile": {"session": "probe-session"}, "commands": 87, "updates": 0}
            control.state = "running"
            control.last_status = reported = time.time()
            control.process = Mock(pid=123)
            control.process.poll.return_value = None
            with (
                patch.object(control.closing, "wait", side_effect=[False, True, False, True]),
                patch("psutil.Process", side_effect=OSError),
                patch("subprocess.run", return_value=Mock(stdout="0, [N/A], 0, 310")),
            ):
                control._sample_loop()
                control.last_status -= 60
                control._sample_loop()
            control.process = None
            control.close()
            row, stale = map(json.loads, (path / "profile-resources.jsonl").read_text().splitlines())
            self.assertEqual(row["session"], "probe-session")
            self.assertEqual((row["status_time"], row["commands"], row["updates"]), (reported, 87, 0))
            self.assertFalse({"status_time", "commands", "updates"}.intersection(stale))
            self.assertEqual(stale["gpu"], 0)
            self.assertEqual(row["gpu"], 0)
            self.assertEqual(row["gpu_watts"], 310)
            self.assertEqual(row["vram_busy"], 0)
            self.assertNotIn("vram", row)
            self.assertNotIn("cpu", row)

    def test_sample_in_flight_cannot_publish_to_replacement_process(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(Controller, "_sample_loop"):
                control = Controller(folder)
                control.sampler.join()
            control.process = Mock(pid=123)
            control.process.poll.return_value = None
            parent = Mock(pid=123)
            parent.children.return_value = []
            parent.memory_info.return_value.rss = 100

            def switch():
                # 模拟在读取进程 CPU 期间恰好重启，旧样本和进程缓存都不能回灌。
                control.process = Mock(pid=456)
                control.processes.clear()
                return 10

            parent.cpu_percent.side_effect = switch
            with (
                patch.object(control.closing, "wait", side_effect=[False, True]),
                patch("psutil.Process", return_value=parent),
                patch("subprocess.run", side_effect=OSError),
            ):
                control._sample_loop()
            self.assertEqual(control.process.pid, 456)
            self.assertFalse(control.history or control.processes)
            control.process = None
            control.close()

    def test_only_manual_launch_requests_stop_cleanup_in_training_process(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("run")
            path.mkdir()
            stop = path / "STOP"
            stop.touch()
            with patch("subprocess.Popen") as launch, patch.object(Controller, "_read"), patch.dict(os.environ):
                os.environ.pop("HAOJIE_PROFILE", None)
                for automatic in (False, True):
                    control._launch("run", defaults(), True, automatic=automatic)
                    control.reader.join()
                    self.assertEqual("--clear-stop" in launch.call_args.args[0], not automatic)
                    self.assertEqual(launch.call_args.kwargs["env"]["HAOJIE_PROFILE"],
                                     "0" if automatic else "sample")
                    os.environ["HAOJIE_PROFILE"] = "0"
                    self.assertTrue(stop.exists())
            control.process = None

    def test_training_version_migrates_old_mix_only_once(self):
        self.assertEqual(defaults()["deep_value_mix"], .75)
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("old")
            path.mkdir()
            for mix, version, expected in [(.5, None, .75), (0., None, 0.), (.4, None, .4),
                                           (.5, "v9.4.1", .5), (.75, "v9.4.1", .75)]:
                saved = dict(format=CHECKPOINT_FORMAT, search_version="v9.4",
                             config={**defaults(), "deep_value_mix": mix})
                if version:
                    saved["training_version"] = version
                self.assertEqual(Config.from_checkpoint(saved).deep_value_mix, expected)
                self.assertEqual(saved["config"]["deep_value_mix"], mix)
                (path / "status.json").write_text(json.dumps(saved), encoding="utf-8")
                control.control("select", name="old", revision=control.revision, session=control.session)
                self.assertEqual(control.config["deep_value_mix"], expected)

    def test_saved_defaults_migrate_for_both_resume_entries(self):
        self.assertEqual(defaults()["save_seconds"], 600)
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("old")
            path.mkdir()
            for field, cases in {
                "save_seconds": [(3600, None, 600), (0, None, 0), (1200, None, 1200), (3600, 600, 3600)],
                "inference_model_limit": [(16, None, 24), (6, None, 6), (32, None, 32), (16, 24, 16)],
            }.items():
                for value, previous, expected in cases:
                    saved = dict(format=CHECKPOINT_FORMAT, config={**defaults(), field: value})
                    if previous is not None:
                        saved[f"default_{field}"] = previous
                    self.assertEqual(getattr(Config.from_checkpoint(saved), field), expected)
                    (path / "status.json").write_text(json.dumps(saved), encoding="utf-8")
                    control.control("select", name="old", revision=control.revision, session=control.session)
                    self.assertEqual(control.config[field], expected)

    def test_v9_fields_and_invalid_controls(self):
        self.assertEqual({f["key"] for f in schema() if f["hot"]}, HOT_FIELDS)
        self.assertEqual(
            {f["key"] for f in schema()} | {"device"}, set(asdict(Config()))
        )
        self.assertEqual(validate({})["max_ply"], 200)
        self.assertEqual(validate({})["warmup"], 1)
        self.assertEqual(validate({})["evaluation_share"], .15)
        self.assertEqual(validate({})["width"], 256)
        self.assertEqual(validate({})["slow_search_fraction"], 0.25)
        self.assertEqual(validate({"endgame_fraction":0})["endgame_fraction"], 0)
        self.assertEqual(validate({"width": 384})["width"], 384)
        with self.assertRaises(ValueError):
            validate({"width": 255})
        with self.assertRaises(ValueError):
            validate({"heads": 4}, defaults())
        self.assertEqual(validate({"warmup": 0})["warmup"], 0)
        for changes in (
            {"batch": float("nan")},
            {"workers": True},
            {"inference_model_limit": 0},
            {"evaluation_share": 0},
            {"evaluation_share": 1.01},
            {"history_updates": 0},
            {"depth": 1},
            {"warmup": 2},
            {"slow_search_fraction":1.1},
            {"deep_fraction": 0.1, "deep_final_fraction": 0.05},
            {"deep_ramp_games": 0},
            {"critical_multiplier": 0.5},
            {"deep_floor": 1.1},
            {"deep_cost_limit": 0},
            {"fast_step_limit": 5, "local_step_limit": 4},
            {"fast_step_limit":97},
            {"fast_simulations":0},
            {"endgame_fraction":-1},
            {"course_fraction":0.51},
            {"history_evaluation_games": 3},
            {"teacher_fraction": 0.2},
            {"workers": 128, "games_per_worker": 128},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(changes)
        with self.assertRaisesRegex(ValueError, "仅能在新建"):
            validate({"seed": 99}, defaults())
        self.assertEqual(validate({})["inference_model_limit"], 24)
        self.assertEqual(
            validate({"inference_model_limit": 8})["inference_model_limit"], 8
        )

    def test_native_abort_stack_does_not_overwrite_device_error(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            detail = "CUDA error: an illegal memory access was encountered"
            process = Mock()
            process.wait.return_value = 3221226505
            process.stdout = io.StringIO(json.dumps(dict(status="failed", error=detail))
                                         + "\nCachingHostAllocator.cpp\nunknown frame\n")
            try:
                control._read(process)
                self.assertIn(detail, control.message)
                self.assertNotIn("unknown frame", control.message)
            finally:
                control.close()

    def test_guard_keeps_first_error_and_blocks_restart(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            process = Mock()
            process.wait.return_value = 15
            process.stdout = io.StringIO("\n".join(map(json.dumps, [
                dict(status="failed", error="原生线程响应超时", updates=7),
                dict(event="memory_guard", error="训练异常后线程收尾超时", memory={"private": 123}),
            ])))
            try:
                control.restart = defaults()
                control._read(process)
                self.assertEqual(control.state, "error")
                self.assertIsNone(control.restart)
                self.assertIn("原生线程响应超时", control.message)
                self.assertIn("收尾超时", control.message)
                self.assertIn("failed-memory.json", control.message)
                self.assertEqual(control.stats["updates"], 7)
                self.assertEqual(control.stats["memory"]["private"], 123)
            finally:
                control.close()

    def test_hot_update_uses_child_input_while_resize_requests_save(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            Controller, "_sample_loop"
        ):
            control = Controller(folder)
            try:
                control.name = "selfplay"
                path = control.directory(control.name)
                path.mkdir()
                control.state = "running"
                child = control.process = Mock()
                child.poll.return_value = None
                child.stdin = io.StringIO()
                control.control(
                    "apply",
                    config={"learning_rate": 0.001, "inference_model_limit": 8, "deep_fraction": 0.04,
                            "evaluation_share": .1},
                    revision=0,
                    session=control.session,
                )
                self.assertEqual(
                    json.loads(child.stdin.getvalue()),
                    {"learning_rate": 0.001, "inference_model_limit": 8, "deep_fraction": 0.04,
                     "evaluation_share": .1},
                )
                self.assertEqual(control.state, "updating")
                self.assertFalse((path / "STOP").exists())
                control.state = "running"
                control.control(
                    "apply", config={"batch": 64}, revision=1, session=control.session
                )
                self.assertEqual(control.state, "restarting")
                self.assertFalse((path / "STOP").exists())
                self.assertEqual(json.loads(child.stdin.getvalue().splitlines()[-1]), {"action": "stop"})
            finally:
                control.process = None
                control.close()

    def test_control_returns_only_new_samples_and_isolated_evaluation_errors(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            control.name = "run"
            path = control.directory(control.name)
            (path / "evaluations").mkdir(parents=True)
            (path / "evaluations" / "status.json").write_text("{", encoding="utf-8")
            control.state = "running"
            control.process = Mock(stdin=io.StringIO())
            control.process.poll.return_value = None
            for i in range(4):
                control._point(dict(cps=i))
            try:
                params = dict(config={"temperature": .5}, revision=0, session=control.session)
                with self.assertRaisesRegex(ValueError, "采样序号"):
                    control.control("apply", since=-1, **params)
                with patch("training.haojie.web.controller.read_evaluation") as read:
                    response = control.control("apply", since=2, **params)
                    read.assert_not_called()
                self.assertEqual([p["id"] for p in response["history"]], [3, 4])
                self.assertEqual(json.loads(control.process.stdin.getvalue()), params["config"])
                snap = control.snapshot(since=4)
                self.assertEqual(snap["history"], [])
                self.assertEqual(snap["evaluation"]["state"], "failed")
                self.assertIsNone(snap["history_evaluation"])
                self.assertEqual(snap["state"], "updating")
            finally:
                control.process = None

    def test_loopback_protocol_revision_and_path_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Controller(directory)
            http = server(control, 0)
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{http.server_port}"
            try:
                with urlopen(url + "/api/state") as response:
                    self.assertEqual(json.load(response)["state"], "idle")
                for origin, expected in (
                    ("https://untrusted.invalid", 403),
                    (url, 400),
                ):
                    request = Request(
                        url + "/api/control",
                        data=json.dumps(
                            {
                                "action": "start",
                                "name": "../escape",
                                "revision": 0,
                                "session": control.session,
                            }
                        ).encode(),
                        headers={
                            "Content-Type": "application/json",
                            "X-Haojie-Control": "1",
                            "Origin": origin,
                        },
                    )
                    with self.assertRaises(HTTPError) as error:
                        urlopen(request)
                    self.assertEqual(error.exception.code, expected)
                with self.assertRaisesRegex(ValueError, "其他页面"):
                    control.control(
                        "start", "run", revision=10, session=control.session
                    )
                with self.assertRaisesRegex(ValueError, "其他页面"):
                    control.control(
                        "start", "run", revision=0, session="previous-service"
                    )
                self.assertIsNone(control.process)
                # 同端口不能静默重复监听，防止旧控制台抢占本机请求。
                with self.assertRaises(OSError):
                    server(control, http.server_port)
                # 双击启动器只复用同版本同目录的训练台，不能修改原控制器。
                with patch("training.haojie.web.server.webbrowser.open") as opened:
                    serve(directory, http.server_port, open_browser=True)
                    opened.assert_called_once_with(url)
                    with self.assertRaisesRegex(SystemExit, "其他训练目录"):
                        serve(Path(directory) / "other", http.server_port, open_browser=True)
                    opened.assert_called_once()
                self.assertIsNone(control.process)
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

    def test_launcher_never_opens_stale_or_unidentified_loopback_service(self):
        with patch("training.haojie.web.server.HTTPConnection") as connect, patch(
            "training.haojie.web.server.webbrowser.open"
        ) as opened:
            response = connect.return_value.getresponse.return_value
            for status, body in (
                (200, b'{"training_version":"v9.6"}'),
                (200, b'{"name":"other"}'),
                (200, b"<html>unrelated</html>"),
                (302, b""),
            ):
                response.status = status
                response.read.return_value = body
                with self.assertRaises(SystemExit):
                    _open_existing(8765, Path.cwd())
            connect.return_value.request.assert_called_with("GET", "/api/schema")
            opened.assert_not_called()

    def test_deleted_selected_run_resets_controller_to_idle(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            Controller, "_sample_loop"
        ):
            control = Controller(folder)
            try:
                path = control.directory("old-run")
                path.mkdir()
                (path / "status.json").write_text(
                    json.dumps({"config": defaults(), "updates": 99}), encoding="utf-8"
                )
                control.control("select", name="old-run", revision=0, session=control.session)
                self.assertEqual(control.name, "old-run")
                (path / "status.json").unlink()
                path.rmdir()
                snap = control.snapshot()
                self.assertIsNone(snap["run"])
                self.assertEqual(snap["state"], "idle")
                self.assertEqual(snap["stats"], {})
                self.assertEqual(snap["history"], [])
            finally:
                control.close()


if __name__ == "__main__":
    unittest.main()
