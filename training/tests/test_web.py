"""本机控制协议与配置约束；不启动训练或加载原生规则库。"""

from dataclasses import asdict
import http.client
import io
import json
import os
from pathlib import Path
import socket
from unittest.mock import Mock, patch
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from training.haojie.runtime.config import CHECKPOINT_FORMAT, Config, HOT_FIELDS
from training.haojie.web.controller import Controller
from training.haojie.web.server import server
from training.haojie.web.settings import defaults, schema, validate


class WebTests(unittest.TestCase):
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
            control.gpu_sampler = lambda: {"gpu": 0, "gpu_watts": 310, "vram_busy": 0}
            control.process = Mock(pid=123)
            control.process.poll.return_value = None
            with (
                patch.object(control.closing, "wait", side_effect=[False, True, False, True]),
                patch("psutil.Process", side_effect=OSError),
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
            self.assertNotIn("vram_bandwidth", row)
            self.assertNotIn("cpu", row)

    def test_only_manual_launch_requests_stop_cleanup_in_training_process(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            self.addCleanup(control.close)
            path = control.directory("run")
            path.mkdir()
            stop = path / "STOP"
            stop.touch()
            with (
                patch("subprocess.Popen") as launch,
                patch.object(Controller, "_read"),
                patch.dict(os.environ),
            ):
                os.environ.pop("HAOJIE_PROFILE", None)
                for automatic in (False, True):
                    control._launch("run", defaults(), True, automatic=automatic)
                    control.reader.join()
                    self.assertEqual("--clear-stop" in launch.call_args.args[0], not automatic)
                    self.assertEqual(
                        launch.call_args.kwargs["env"]["HAOJIE_PROFILE"],
                        "0" if automatic else "sample",
                    )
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
        with self.assertRaisesRegex(ValueError, "先保存停止"):
            validate({"device": "xpu"}, defaults())
        self.assertEqual(validate({"device": "xpu"}, defaults(), resume=True)["device"], "xpu")
        with self.assertRaisesRegex(ValueError, "网络架构"):
            validate({"device": "xpu", "width": 512}, defaults(), resume=True)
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

    def test_hip_graph_fallback_is_logged_once_per_process(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            process = Mock()
            process.wait.return_value = 0
            detail = dict(graph_mode="eager", graph_fallback="HIP Graph 验证超时")
            process.stdout = io.StringIO("\n".join(map(json.dumps, [
                dict(event="started", backend="rocm", torch_version="2.12.0", config=defaults(), **detail),
                dict(status="running", **detail),
                dict(status="saved", **detail),
            ])))
            try:
                control._read(process)
                self.assertEqual(sum("已回退 Eager · HIP Graph 验证超时" in s for s in control.logs), 1)
                self.assertEqual(control.state, "saved")
            finally:
                control.close()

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

            # 启用 colab_proxy 后，放行真实 Colab 代理域名（含 -colab.googleusercontent.com 与 *.colab.dev）。
            control = Controller(directory)
            http = server(
                control,
                0,
                colab_proxy=True,
                allowed_origins=("https://custom-proxy.example.test/",),
            )
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{http.server_port}"
            hyphen_colab = "https://ncxdil8nuj-496ff2e9c6d22116-8765-colab.googleusercontent.com"
            prod_colab_dev = "https://8765-gpu-l4-s-abc123-a.asia-southeast1-1.prod.colab.dev"
            prod_r_colab_dev = "https://8765-m-s-abc123-a.us-central1-0.prod.r.colab.dev"
            prod_r_colab_ug = "https://8765-gpu-l4-s-ase1b1-1cz8gqsrevjks-b.asia-east1.prod.r.colab.usercontent.goog"
            prod_r_colab_google = "https://8765-gpu-l4-s-ase1b1-1cz8gqsrevjks-b.asia-east1.prod.r.colab.google"
            try:
                with urlopen(url + "/") as resp:
                    csp = resp.headers["Content-Security-Policy"]
                    self.assertIn("https://colab.research.google.com", csp)
                    self.assertIn("https://*.colab.dev", csp)
                    self.assertIn("https://*.usercontent.goog", csp)
                for origin, host, header, expected in (
                    (colab_origin, None, "1", 400),
                    (colab_origin, "abc123-8765.colab.googleusercontent.com", "1", 400),
                    (hyphen_colab, None, "1", 400),
                    (hyphen_colab, "ncxdil8nuj-496ff2e9c6d22116-8765-colab.googleusercontent.com", "1", 400),
                    (prod_colab_dev, "8765-gpu-l4-s-abc123-a.asia-southeast1-1.prod.colab.dev", "1", 400),
                    (prod_r_colab_dev, f"172.28.0.12:{http.server_port}", "1", 400),
                    (prod_r_colab_ug, "gpu-l4-s-ase1b1-internal", "1", 400),
                    (prod_r_colab_google, "gpu-l4-s-ase1b1-internal", "1", 400),
                    ("https://custom-proxy.example.test", "custom-proxy.example.test", "1", 400),
                    (None, "8765-gpu-l4-s-abc123-a.asia-southeast1-1.prod.r.colab.usercontent.goog", "1", 400),
                    (colab_origin, None, "0", 403),
                    ("http://ncxdil8nuj-8765-colab.googleusercontent.com", None, "1", 403),
                    ("https://evil-colab.dev", None, "1", 403),
                    ("https://evil.usercontent.goog", None, "1", 403),
                    ("https://abc.colab.googleusercontent.com.evil.test", None, "1", 403),
                    ("https://untrusted.invalid", "8765-gpu-l4-s-abc123-a.asia-southeast1-1.prod.colab.dev", "1", 403),
                ):
                    headers = {
                        "Content-Type": "application/json",
                        "X-Haojie-Control": header,
                    }
                    if origin is not None:
                        headers["Origin"] = origin
                    if host is not None:
                        headers["Host"] = host
                    req = Request(url + "/api/control", data=payload, headers=headers)
                    with self.subTest(origin=origin, host=host, header=header):
                        with self.assertRaises(HTTPError) as err:
                            urlopen(req)
                        self.assertEqual(err.exception.code, expected)
                with self.assertRaises(ValueError):
                    server(control, 0, allowed_origins=("http://not-https.example",))
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

    def test_http11_expect_continue_chunked_and_403_drain(self):
        large_payload = json.dumps(
            {
                "action": "start",
                "name": "../escape",
                "config": defaults(),
                "revision": 0,
                "session": "bad",
                "since": 0,
            }
        ).encode("utf-8")
        self.assertGreater(len(large_payload), 1200)
        colab_origin = "https://ncxdil8nuj-496ff2e9c6d22116-8765-colab.googleusercontent.com"
        with tempfile.TemporaryDirectory() as directory:
            control = Controller(directory)
            srv = server(control, 0, colab_proxy=True)
            thread = threading.Thread(target=srv.serve_forever)
            thread.start()
            port = srv.server_port
            try:
                # 1. Expect: 100-continue + 大请求体正常收到 100 Continue 并交由控制器校验返回 400。
                with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                    headers = (
                        f"POST /api/control HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        f"Origin: {colab_origin}\r\n"
                        f"X-Haojie-Control: 1\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Expect: 100-continue\r\n"
                        f"Content-Length: {len(large_payload)}\r\n"
                        f"\r\n"
                    ).encode("ascii")
                    sock.sendall(headers)
                    interim = sock.recv(1024)
                    self.assertTrue(interim.startswith(b"HTTP/1.1 100 Continue"))
                    sock.sendall(large_payload)
                    response = b""
                    while chunk := sock.recv(4096):
                        response += chunk
                    self.assertIn(b"HTTP/1.1 400 ", response)

                # 2. Transfer-Encoding: chunked 大请求体正常解析并交由控制器返回 400。
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.putrequest("POST", "/api/control")
                conn.putheader("Origin", colab_origin)
                conn.putheader("X-Haojie-Control", "1")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Transfer-Encoding", "chunked")
                conn.endheaders()
                mid = len(large_payload) // 2
                for part in (large_payload[:mid], large_payload[mid:]):
                    conn.send(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                conn.send(b"0\r\n\r\n")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 400)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertIn("其他页面", body["error"])
                conn.close()

                # 3. 403 拒绝大请求体时须先排空请求体，避免提前关连接导致反向代理收不到响应而超时。
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/api/control",
                    body=large_payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Haojie-Control": "1",
                        "Origin": "https://untrusted.invalid",
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 403)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertIn("本机控制台", body["error"])
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join()
                control.close()

    def test_mirror_flush_on_exit_does_not_block_controller_lock(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Controller, "_sample_loop"):
            control = Controller(folder)
            entered = threading.Event()
            release = threading.Event()
            fake_mirror = Mock()

            def slow_sync():
                entered.set()
                release.wait(5)

            fake_mirror.sync_once.side_effect = slow_sync
            control._mirror = fake_mirror
            process = Mock()
            process.wait.return_value = 0
            process.stdout = io.StringIO("")
            process.stdin = io.StringIO()
            try:
                control._read(process)
                self.assertTrue(entered.wait(2))
                # 即使镜像刷盘仍在进行，控制锁早已释放，snapshot 可立即返回。
                snap = control.snapshot()
                self.assertEqual(snap["state"], "saved")
            finally:
                release.set()
                control._mirror = None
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

    def test_web_cli_forwards_cloud_settings_and_initial_device(self):
        from training.haojie.__main__ import main

        for backend, device in (("tpu", "tpu"), ("rocm", "cuda"), ("xpu", "xpu")):
            with (
                self.subTest(backend=backend),
                patch.dict(os.environ),
                patch("sys.argv", ["haojie", "web", "--backend", backend, "--backup-root", "gs://test/runs"]),
                patch("training.haojie.web.server.serve") as serve,
            ):
                main()
                self.assertEqual(serve.call_args.kwargs["default_overrides"]["device"], device)
                self.assertEqual(serve.call_args.kwargs["backup_root"], "gs://test/runs")

    def test_cloud_tpu_resume_passes_original_uri_to_single_writer(self):
        from training.haojie.runtime.presets import HardwareInfo

        uri = "gs://test-private/runs"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, HAOJIE_BACKEND="tpu"),
            patch.object(Controller, "_sample_loop"),
            patch("training.haojie.web.controller.restore_root") as restore,
        ):
            hw = HardwareInfo("Cloud TPU", 0, True, 24, 47, "tpu")
            control = Controller(tmp, backup_root=uri, hardware_detector=lambda: hw)
            try:
                restore.assert_called_once_with(uri, Path(tmp).resolve())
                path = control.directory("cross-device")
                path.mkdir()
                (path / "checkpoint.pt").write_bytes(b"model")
                cfg = dict(defaults(), device="cuda", learning_rate=0.00015)
                with patch.dict(os.environ, HAOJIE_BACKEND="rocm"):
                    cross = dict(cfg, device="tpu")
                    (path / "status.json").write_text(json.dumps({"config": cross}), encoding="utf8")
                    control.control("select", name=path.name, revision=control.revision, session=control.session)
                    self.assertEqual(control.config["device"], "cuda")
                with (
                    patch.dict(os.environ, HAOJIE_BACKEND="auto"),
                    patch.object(control, "auto_adapt_hardware", True),
                    patch.object(control, "_hardware_detector",
                                 return_value=HardwareInfo("L4", 24, True, 8, 32, "cuda")),
                ):
                    control.control("select", name=path.name, revision=control.revision, session=control.session)
                    self.assertEqual(control.config["device"], "cuda")
                (path / "status.json").write_text(json.dumps({"config": cfg}), encoding="utf8")
                control.control("select", name=path.name, revision=control.revision, session=control.session)
                with patch("subprocess.Popen") as launch, patch.object(Controller, "_read"):
                    control.control("resume", hardware_preset="auto",
                                    revision=control.revision, session=control.session)
                    control.reader.join()
                cmd = launch.call_args.args[0]
                self.assertIn("--resume", cmd)
                self.assertEqual(cmd[cmd.index("--device") + 1], "tpu")
                self.assertEqual(cmd[cmd.index("--backup-root") + 1], uri)
                self.assertEqual(control.config["learning_rate"], cfg["learning_rate"])
                self.assertIsNone(control._mirror)
            finally:
                control.process = None
                control.close()

    def test_schema_presets_and_dynamic_hardware_switch_on_resume(self):
        from training.haojie.runtime.presets import HardwareInfo, PROFILE_NAMES

        a100_hw = HardwareInfo("NVIDIA A100-SXM4-40GB", 40.0, True, 12, 83.5)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Controller, "_sample_loop"):
            control = Controller(
                tmp,
                auto_adapt_hardware=True,
                hardware_detector=lambda: a100_hw,
            )
            http = server(control, 0)
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{http.server_port}/api/schema") as resp:
                    schema_data = json.load(resp)
                self.assertTrue(schema_data["auto_adapt_hardware"])
                self.assertEqual(schema_data["recommended_preset"], "a100")
                self.assertEqual(schema_data["hardware"]["gpu_name"], "NVIDIA A100-SXM4-40GB")
                self.assertEqual(tuple(p["id"] for p in schema_data["presets"]), PROFILE_NAMES)

                # 模拟一份原先在 L4 上跑的 28M 存档，现在切到 A100 上续训并动态适配硬件参数。
                run_dir = control.directory("cross-gpu")
                run_dir.mkdir()
                (run_dir / "checkpoint.pt").write_bytes(b"ckpt")
                saved_cfg = {
                    **defaults(),
                    "width": 512,
                    "layers": 8,
                    "heads": 16,
                    "workers": 8,
                    "games_per_worker": 28,
                    "inference_batch": 128,
                    "wave_slots": 2,
                    "learning_rate": 0.00015,
                    "afterstate_turn": 1,
                    "horizon_depth": 3,
                }
                (run_dir / "status.json").write_text(
                    json.dumps({"config": saved_cfg, "updates": 500}), encoding="utf-8"
                )
                control.control(
                    "select", name="cross-gpu", revision=control.revision, session=control.session
                )
                self.assertEqual(control.config["workers"], 8)
                self.assertEqual(control.config["inference_batch"], 128)

                with patch("subprocess.Popen") as launch, patch.object(Controller, "_read"):
                    control.control(
                        "resume",
                        config={"workers": 9},
                        hardware_preset="auto",
                        revision=control.revision,
                        session=control.session,
                    )
                    control.reader.join()
                # 实时按 A100 切换硬件并发参数，但保留用户手改的 workers=9 及旧档架构、学习率与搜索配置。
                self.assertEqual(control.config["workers"], 9)
                self.assertEqual(control.config["inference_batch"], 256)
                self.assertEqual(control.config["wave_slots"], 3)
                self.assertEqual(control.config["width"], 512)
                self.assertEqual(control.config["learning_rate"], 0.00015)
                self.assertEqual(control.config["afterstate_turn"], 1)
                self.assertEqual(control.config["horizon_depth"], 3)
                self.assertIn("--resume", launch.call_args.args[0])
                control.process = None
            finally:
                http.shutdown()
                http.server_close()
                thread.join()
                control.close()

    def test_cli_run_hardware_preset_overrides_and_explicit_priority(self):
        import argparse
        from training.haojie.__main__ import execute
        from training.haojie.runtime.presets import HardwareInfo

        hw = HardwareInfo("NVIDIA GeForce RTX 4090", 24.0, True, 16, 64.0)
        captured = {}

        class FakeTrainer:
            def __init__(self, directory, overrides, resume, initial_weights=None, checkpoint_ready=None):
                captured["directory"] = directory
                captured["overrides"] = dict(overrides)
                captured["resume"] = resume
                self.memory_guard = None
                self.control_input = None

            def run(self):
                captured["ran"] = True

        ns = argparse.Namespace(
            command="run",
            directory="dummy-dir",
            resume=True,
            init_weights=None,
            control_stdin=False,
            clear_stop=False,
            hardware_preset="auto",
            **{f.name: None for f in __import__("dataclasses").fields(Config)},
        )
        ns.workers = 12
        with (
            patch("training.haojie.runtime.trainer.Trainer", FakeTrainer),
            patch("training.haojie.runtime.presets.detect_hardware", return_value=hw),
        ):
            execute(argparse.ArgumentParser(), ns)

        self.assertTrue(captured.get("ran"))
        self.assertTrue(captured["resume"])
        # 显式传入的 --workers 12 优先于 rtx4090 预设默认值 14；其余硬件参数自动按 RTX 4090 填充。
        self.assertEqual(captured["overrides"]["workers"], 12)
        self.assertEqual(captured["overrides"]["inference_batch"], 192)
        self.assertEqual(captured["overrides"]["wave_slots"], 3)
        # --hardware-preset 严格只覆写硬件并发参数，不触碰模型架构与保存周期。
        self.assertNotIn("width", captured["overrides"])
        self.assertNotIn("save_seconds", captured["overrides"])


if __name__ == "__main__":
    unittest.main()
