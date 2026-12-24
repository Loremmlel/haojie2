"""本机控制协议与配置约束；不启动训练或加载原生规则库。"""

from dataclasses import asdict
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from training.haojie.runtime.config import CHECKPOINT_FORMAT, Config, HOT_FIELDS
from training.haojie.web.controller import Controller
from training.haojie.web.server import server
from training.haojie.web.settings import defaults, schema, validate


class WebTests(unittest.TestCase):
    def test_only_manual_launch_requests_stop_cleanup_in_training_process(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("run")
            path.mkdir()
            stop = path / "STOP"
            stop.touch()
            with patch("subprocess.Popen") as launch, patch.object(Controller, "_read"):
                for automatic in (False, True):
                    control._launch("run", defaults(), True, automatic=automatic)
                    control.reader.join()
                    self.assertEqual("--clear-stop" in launch.call_args.args[0], not automatic)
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
                self.assertTrue((path / "STOP").is_file())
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
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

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

    def test_colab_proxy_origin_whitelist_and_csp(self):
        colab_origin = "https://abc123-8765.colab.googleusercontent.com"
        payload = json.dumps(
            {"action": "start", "name": "../escape", "revision": 0, "session": "bad"}
        ).encode()
        with tempfile.TemporaryDirectory() as directory:
            # 默认未启用 colab_proxy 时，拒绝所有非本机 Origin 且禁止 iframe。
            control = Controller(directory)
            http = server(control, 0)
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{http.server_port}"
            try:
                with urlopen(url + "/") as resp:
                    self.assertIn("frame-ancestors 'none'", resp.headers["Content-Security-Policy"])
                req = Request(
                    url + "/api/control",
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Haojie-Control": "1",
                        "Origin": colab_origin,
                    },
                )
                with self.assertRaises(HTTPError) as err:
                    urlopen(req)
                self.assertEqual(err.exception.code, 403)
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

            # 启用 colab_proxy 后，仅放行严格匹配 *.colab.googleusercontent.com 的 HTTPS Origin。
            control = Controller(directory)
            http = server(control, 0, colab_proxy=True)
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{http.server_port}"
            try:
                with urlopen(url + "/") as resp:
                    self.assertIn(
                        "https://colab.research.google.com",
                        resp.headers["Content-Security-Policy"],
                    )
                for origin, host, header, expected in (
                    (colab_origin, None, "1", 400),
                    (colab_origin, "abc123-8765.colab.googleusercontent.com", "1", 400),
                    (colab_origin, None, "0", 403),
                    ("http://abc123-8765.colab.googleusercontent.com", None, "1", 403),
                    ("https://abc.colab.googleusercontent.com.evil.test", None, "1", 403),
                    ("https://untrusted.invalid", None, "1", 403),
                ):
                    headers = {
                        "Content-Type": "application/json",
                        "X-Haojie-Control": header,
                        "Origin": origin,
                    }
                    if host is not None:
                        headers["Host"] = host
                    req = Request(url + "/api/control", data=payload, headers=headers)
                    with self.subTest(origin=origin, host=host, header=header):
                        with self.assertRaises(HTTPError) as err:
                            urlopen(req)
                        self.assertEqual(err.exception.code, expected)
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

    def test_controller_default_overrides_and_backup_restore_mirror(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(Controller, "_sample_loop"):
            work_root = Path(tmp) / "work"
            backup_root = Path(tmp) / "drive"
            old_backup = backup_root / "past-28m"
            (old_backup / "models").mkdir(parents=True)
            (old_backup / "models" / "model-00000001.pt").write_bytes(b"m1")
            (old_backup / "status.json").write_text(
                json.dumps({"config": defaults(), "updates": 12}), encoding="utf-8"
            )
            (old_backup / "checkpoint.pt").write_bytes(b"ckpt-old")

            overrides = {
                "width": 512,
                "layers": 8,
                "heads": 16,
                "afterstate_turn": 1,
                "horizon_depth": 3,
                "inference_batch": 256,
            }
            control = Controller(
                work_root,
                default_overrides=overrides,
                backup_root=backup_root,
                backup_interval=60.0,
            )
            http = server(control, 0, colab_proxy=True)
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                # 启动时自动从备份根目录把历史运行拉到本地工作根目录。
                run_names = [r["name"] for r in control.runs()]
                self.assertIn("past-28m", run_names)
                self.assertTrue((work_root / "past-28m" / "checkpoint.pt").is_file())
                with urlopen(f"http://127.0.0.1:{http.server_port}/api/schema") as resp:
                    schema_data = json.load(resp)
                self.assertEqual(schema_data["defaults"]["width"], 512)
                self.assertEqual(schema_data["defaults"]["afterstate_turn"], 1)
                self.assertEqual(schema_data["defaults"]["inference_batch"], 256)

                # 新建运行启动镜像后，本地新文件可同步回备份根目录。
                new_dir = control.directory("fresh-run")
                new_dir.mkdir()
                (new_dir / "checkpoint.pt").write_bytes(b"ckpt-new")
                (new_dir / "status.json").write_text('{"updates":1}', encoding="utf-8")
                control._start_mirror("fresh-run")
                control._stop_mirror()
                self.assertEqual(
                    (backup_root / "fresh-run" / "checkpoint.pt").read_bytes(),
                    b"ckpt-new",
                )
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()


if __name__ == "__main__":
    unittest.main()
