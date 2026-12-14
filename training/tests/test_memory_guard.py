"""使用真实的隔离进程和低限额触发保护，不对主测试进程或机器施压。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from training.haojie.runtime.memory_guard import commit_free


def run_child(directory, body):
    return subprocess.run(
        [sys.executable, "-B", "-c",
         "import os, sys, time\n"
         "from training.haojie.runtime.memory_guard import MemoryGuard, limit_process, sample\n"
         "root = sys.argv[1]\n" + body, str(directory)],
        capture_output=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class MemoryGuardTests(unittest.TestCase):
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
