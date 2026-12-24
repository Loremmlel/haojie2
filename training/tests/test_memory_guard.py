"""使用真实的隔离进程和低限额触发保护，不对主测试进程或机器施压。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from training.haojie.runtime.memory_guard import (
    FINISHING, LOADING, SAVING, TRAINING, Heartbeat, Progress, commit_free, cuda_fault,
    training_writer,
)


def run_child(directory, body):
    return subprocess.run(
        [sys.executable, "-B", "-c",
         "import os, sys, time\n"
         "from training.haojie.runtime.memory_guard import MemoryGuard, limit_process, sample\n"
         "root = sys.argv[1]\n" + body, str(directory)],
        capture_output=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class MemoryGuardTests(unittest.TestCase):
    def test_only_writer_can_clear_stop_and_exit_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            stop = Path(directory) / "STOP"
            stop.touch()
            child = (
                "from training.haojie.runtime.memory_guard import training_writer\n"
                "with training_writer(root, clear_stop=True):\n    os._exit(0)\n"
            )
            with training_writer(directory):
                result = run_child(directory, child)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"RuntimeError", result.stderr)
                self.assertTrue(stop.exists())
                with training_writer(Path(directory) / "independent"):
                    pass
            result = run_child(directory, child)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(stop.exists())
            with training_writer(directory):
                pass

    def test_loading_has_a_deadline_before_device_initialization(self):
        heartbeat = Heartbeat(180)
        progress = Progress(phase=LOADING)
        self.assertIsNone(heartbeat.check(progress, 0))
        self.assertEqual(heartbeat.check(progress, 600), "stall")
        with tempfile.TemporaryDirectory() as directory:
            result = run_child(directory,
                "with MemoryGuard(root) as guard:\n    print(guard.progress.phase)\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(int(result.stdout), LOADING)

    def check_exit(self, body, message):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"last-complete")
            result = run_child(root, "print(os.getpid(), flush=True)\n" + body)
            self.assertNotEqual(result.returncode, 0)
            report = json.loads((root / "failed-memory.json").read_text(encoding="utf-8"))
            self.assertEqual(report["pid"], int(result.stdout.splitlines()[0]))
            self.assertIn(message, report["error"])
            self.assertEqual(checkpoint.read_bytes(), b"last-complete")
            return report

    def test_private_limit_during_blocking_call(self):
        report = self.check_exit(
            "with MemoryGuard(root, limit=64 << 20, reserve=0):\n"
            "    data = bytearray(76 << 20)\n"
            "    time.sleep(4)\n", "超限")
        memory = report["memory"]
        self.assertGreaterEqual(memory["private"] or memory["rss"], report["limit"])

    def test_real_stalled_inference_is_interrupted(self):
        report = self.check_exit(
            "from training.haojie.runtime.memory_guard import TRAINING\n"
            "with MemoryGuard(root, timeout=.4) as guard:\n"
            "    p = guard.progress\n"
            "    p.phase, p.cuda, p.inference, p.waves = TRAINING, 1, 1, 7\n"
            "    time.sleep(4)\n", "GPU 任务长时间无进展")
        self.assertEqual(report["failure_kind"], "cuda_stall")
        self.assertEqual(report["progress"]["waves"], 7)

    def test_only_work_resets_heartbeat_and_only_device_stalls_can_resume(self):
        heartbeat = Heartbeat(180)
        p = Progress(phase=TRAINING, cuda=1)
        self.assertIsNone(heartbeat.check(p, 0))
        for i, name in enumerate(("waves", "commands", "updates", "evaluations"), 1):
            setattr(p, name, 1)
            self.assertIsNone(heartbeat.check(p, 170 * i))
        p.inference = 1
        self.assertIsNone(heartbeat.check(p, 859))
        self.assertEqual(heartbeat.check(p, 860), "cuda_stall")
        p.cuda = 0
        self.assertEqual(heartbeat.check(p, 860), "stall")
        p.cuda, p.inference = 1, 0
        self.assertEqual(heartbeat.check(p, 860), "stall")
        p.evaluating = 1
        self.assertIsNone(heartbeat.check(p, 861))
        p.evaluating, p.phase = 0, SAVING
        self.assertIsNone(heartbeat.check(p, 870))
        self.assertIsNone(heartbeat.check(p, 1100))
        p.phase, p.transfer = FINISHING, 1
        self.assertIsNone(heartbeat.check(p, 1200))
        self.assertEqual(heartbeat.check(p, 1800), "stall")

    def test_only_known_device_errors_are_recoverable(self):
        for message in ("HIP error: an illegal memory access was encountered", "hipErrorIllegalAddress"):
            self.assertTrue(cuda_fault(RuntimeError(message)))
        for message in ("HIP out of memory", "HIP error: device-side assert triggered"):
            self.assertFalse(cuda_fault(RuntimeError(message)))
        for message in ("the launch timed out and was terminated", "an illegal memory access was encountered",
                        "unspecified launch failure", "context is destroyed"):
            self.assertTrue(cuda_fault(RuntimeError("CUDA error: " + message)))
        for message in ("原生线程响应超时", "CUDA out of memory", "CUDA error: device-side assert triggered",
                        "invalid checkpoint", "CUDA error: invalid argument"):
            self.assertFalse(cuda_fault(RuntimeError(message)))

    def test_unfinished_update_is_not_masked_by_ongoing_inference(self):
        heartbeat = Heartbeat(180)
        p = Progress(phase=TRAINING, cuda=1, learning=1)
        self.assertIsNone(heartbeat.check(p, 0))
        p.updates += 1
        self.assertIsNone(heartbeat.check(p, 150))
        for t in (200, 275, 329):
            p.waves += 1
            self.assertIsNone(heartbeat.check(p, t))
        self.assertEqual(heartbeat.check(p, 330), "cuda_stall")

    @unittest.skipUnless(sys.platform == "win32", "Windows 作业及提交量")
    def test_system_reserve_and_hard_limit(self):
        self.assertGreater(commit_free(), 0)
        report = self.check_exit("with MemoryGuard(root, reserve=1 << 60):\n    time.sleep(4)\n",
                                 "系统剩余可提交")
        self.assertGreater(report["memory"]["commit_free"], 0)
        with tempfile.TemporaryDirectory() as root:
            result = run_child(root,
                "limit_process(sample()['private'] + (48 << 20))\n"
                "try:\n    data = bytearray(64 << 20)\n"
                "except MemoryError:\n    sys.exit(0)\n"
                "sys.exit(1)\n")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_stuck_failure_and_clean_resume(self):
        self.check_exit(
            "with MemoryGuard(root, grace=.25) as guard:\n"
            "    guard.failed.set()\n"
            "    time.sleep(4)\n", "收尾超时")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "failed-native.json").write_bytes(b"{}")
            result = run_child(root,
                "with MemoryGuard(root, grace=.25) as guard:\n"
                "    time.sleep(.65)\n"
                "    assert guard.monitor.is_alive()\n"
                "    guard.failed.set()\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / "failed-memory.json").exists())
