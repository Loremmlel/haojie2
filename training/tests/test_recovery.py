"""控制台退出回执、自动续训权限与重试上限。无需 GPU。"""

import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from training.haojie.web import recovery
from training.haojie.web.controller import Controller
from training.haojie.web.settings import defaults


class ProbeTests(unittest.TestCase):
    def test_bad_checkpoint_and_timed_out_probe_leave_no_child(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            checkpoint = path / "checkpoint.pt"
            checkpoint.write_bytes(b"broken checkpoint")
            with self.assertRaises(RuntimeError):
                recovery.probe(path, defaults(), threading.Event())
            with patch.object(recovery, "PROBE_TIMEOUT", 0), self.assertRaises(TimeoutError):
                recovery.probe(path, defaults(), threading.Event())
            self.assertEqual(checkpoint.read_bytes(), b"broken checkpoint")
            self.assertFalse(any(p.name == "haojie-cuda-probe" for p in recovery.multiprocessing.active_children()))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "copy"
        self.path.mkdir()
        (self.path / "checkpoint.pt").write_bytes(b"last checkpoint")
        self.enterContext(patch.object(Controller, "_sample_loop"))
        self.enterContext(patch.object(recovery, "COOLDOWN", 0))
        self.probe = self.enterContext(patch.object(
            recovery, "probe", return_value=dict(updates=117, completed=8)))
        self.launch = self.enterContext(patch.object(Controller, "_launch"))
        self.controller = self.create()

    def create(self):
        c = Controller(self.root)
        self.addCleanup(c.close)
        c.name = self.path.name
        c.state = "running"
        c.config.update(device="cuda", updates=30, games=8)
        return c

    def simulate_exit(self, kind="cuda", *, controller=None, guard=None):
        c = controller or self.controller
        child = c.process = Mock()
        child.wait.return_value = 1
        lines = [dict(event="started", updates=100, completed=5, config=c.config)]
        if kind:
            lines.append(dict(status="failed", error="simulated", failure_kind=kind))
        if guard:
            lines.append(dict(event="memory_guard", memory={}, error="guard", failure_kind=guard))
        child.stdout = io.StringIO("\n".join(map(json.dumps, lines)))
        c._read(child)

    def test_recovery_preserves_budget_and_survives_controller_restart(self):
        self.simulate_exit()
        args = self.launch.call_args
        self.assertEqual(args.args[0], "copy")
        self.assertTrue(args.args[2] and args.kwargs["automatic"])
        self.assertEqual(args.args[1]["updates"], 13)
        self.assertEqual(args.args[1]["games"], 5)
        self.simulate_exit(None, guard="cuda_stall", controller=self.create())
        third = self.create()
        self.simulate_exit(controller=third)
        self.assertIn("一小时", third.message)
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.probe.call_count, 2)
        with patch.object(recovery.time, "time", return_value=time.time() + 3601):
            self.assertEqual(recovery.recent_restarts(self.path), 0)

    def test_no_retry_on_stop_memory_rule_error_or_unclassified_exit(self):
        (self.path / "failed-native.json").write_text('{"failure_kind":"cuda"}', encoding="utf-8")
        for kind in ("fatal", "stall", "memory", None):
            self.simulate_exit(kind)
        self.simulate_exit(guard="memory")
        self.controller.state = "stopping"
        self.simulate_exit()
        (self.path / "STOP").touch()
        self.simulate_exit()
        (self.path / "STOP").unlink()
        (self.path / "checkpoint.pt").unlink()
        self.simulate_exit()
        self.probe.assert_not_called()
        self.launch.assert_not_called()

    def test_probe_failure_and_expired_time_limit_stop_without_restart(self):
        self.probe.side_effect = TimeoutError("探测超时")
        self.simulate_exit()
        self.assertIn("探测超时", self.controller.message)
        self.controller.config["seconds"] = 60
        with patch.object(time, "monotonic", return_value=100) as clock:
            def delay(*args):
                clock.return_value += 61
                return dict(updates=105, completed=6)
            self.probe.side_effect = delay
            self.simulate_exit()
        self.assertIn("时限已到", self.controller.message)
        self.launch.assert_not_called()
        self.assertEqual(recovery.recent_restarts(self.path), 0)

    def test_stop_while_checking_prevents_even_a_successful_probe_from_launching(self):
        checking = threading.Event()

        def blocked(path, config, cancel):
            checking.set()
            cancel.wait(3)
            return dict(updates=110, completed=6)

        self.probe.side_effect = blocked
        c = self.controller
        reader = c.reader = threading.Thread(target=self.simulate_exit)
        reader.start()
        self.assertTrue(checking.wait(2))
        snap = c.snapshot()
        self.assertTrue(snap["running"])
        self.assertEqual(snap["state"], "recovering")
        with self.assertRaisesRegex(ValueError, "取消恢复"):
            c.control("resume", revision=snap["revision"], session=snap["session"])
        c.control("stop", revision=snap["revision"], session=snap["session"])
        reader.join(3)
        self.assertFalse(reader.is_alive())
        self.assertFalse(c.snapshot()["running"])
        self.assertIn("已取消", c.message)
        self.launch.assert_not_called()

    def test_cooldown_can_be_cancelled_from_web_stop_file_or_service_shutdown(self):
        for action in ("stop", "file", "close"):
            with self.subTest(action=action), patch.object(recovery, "COOLDOWN", 60):
                c = self.create()
                reader = c.reader = threading.Thread(target=self.simulate_exit, kwargs=dict(controller=c))
                reader.start()
                deadline = time.monotonic() + 2
                while c.state != "recovering" and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual(c.state, "recovering")
                if action == "stop":
                    c.control("stop", revision=c.revision, session=c.session)
                elif action == "file":
                    (self.path / "STOP").touch()
                else:
                    c.close()
                reader.join(2)
                self.assertFalse(reader.is_alive())
                self.assertIsNone(c.recovery_cancel)
                self.assertIn("已取消", c.message)
                (self.path / "STOP").unlink(missing_ok=True)
        self.probe.assert_not_called()
        self.launch.assert_not_called()
