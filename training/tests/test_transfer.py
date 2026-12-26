"""交接包发布与 Colab 续训入口。在临时目录执行笔记本单元，不联网、不训练。"""

from contextlib import chdir
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import torch

from training.haojie import transfer
from training.haojie.runtime.config import CHECKPOINT_FORMAT
from training.haojie.runtime.memory_guard import training_writer


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = Path(__file__).parents[1] / "colab/continue.ipynb"
        cls.cells = {
            cell["id"]: "".join(cell["source"])
            for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
            if cell["cell_type"] == "code"
        }
        for name, code in cls.cells.items():
            compile(code, name, "exec")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "run"
        (self.source / "models").mkdir(parents=True)
        self.bundle = self.root / "handoff.zip"

    def export(self, branch):
        saved = dict(
            format=CHECKPOINT_FORMAT, config={"device": "cpu"}, published=1,
            stats=dict(updates=4, commands=8), pool=[dict(version=1)], branch=branch,
        )
        torch.save(saved, self.source / "checkpoint.pt")
        (self.source / "models/model-00000001.pt").write_bytes(branch)
        return transfer.export_run(self.source, self.bundle)

    def select(self):
        code = self.cells["select"].replace(
            "'/content/drive/MyDrive/haojie/handoff.zip'", repr(str(self.bundle))
        ).replace(
            "'/content/drive/MyDrive/haojie/runs'", repr(str(self.root / "runs"))
        ).replace("'/content/haojie-training'", repr(str(self.root / "src")))
        self.assertNotIn("/content/", code.replace("'/content/drive'", ""))
        fake = SimpleNamespace(drive=SimpleNamespace(mount=lambda _: None))
        env = {"print": lambda *args: None}
        with chdir(self.root), patch.dict(sys.modules, {"google.colab": fake}):
            exec(code, env)
        return env

    def test_export_keeps_file_created_while_packing(self):
        load = torch.load

        def race(*args, **kwargs):
            self.bundle.write_bytes(b"first")
            return load(*args, **kwargs)

        with patch.object(torch, "load", race), self.assertRaises(FileExistsError):
            self.export(b"second")
        self.assertEqual(self.bundle.read_bytes(), b"first")
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_publish_without_hard_links_is_exclusive_and_cleans_failed_copy(self):
        partial = self.root / "new.partial"
        partial.write_bytes(b"second")
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(os, "link", side_effect=OSError(errno.EPERM, "no links")),
        ):
            with patch.object(transfer.shutil, "copyfileobj", side_effect=OSError("full")):
                with self.assertRaisesRegex(OSError, "full"):
                    transfer._publish(partial, self.bundle)
            self.assertFalse(self.bundle.exists())
            transfer._publish(partial, self.bundle)
            partial.write_bytes(b"third")
            with self.assertRaises(FileExistsError):
                transfer._publish(partial, self.bundle)
            self.assertEqual(self.bundle.read_bytes(), b"second")

            # 模拟复制失败后、清理之前另一个文件已占用同一路径。
            foreign = self.root / "foreign.zip"
            foreign.write_bytes(b"other")
            target = self.root / "failed.zip"
            lstat = Path.lstat

            def swap(path):
                foreign.replace(path)
                return lstat(path)

            with (
                patch.object(transfer.shutil, "copyfileobj", side_effect=OSError("full")),
                patch.object(Path, "lstat", swap),
                self.assertRaisesRegex(OSError, "full"),
            ):
                transfer._publish(partial, target)
            self.assertEqual(target.read_bytes(), b"other")

    def test_same_progress_branches_are_isolated_and_reconnect_keeps_progress(self):
        a = self.export(b"a")
        first = self.select()
        (first["root"] / "deleted.py").touch()
        (first["run"] / "checkpoint.pt").write_bytes(b"continued")
        self.assertEqual((self.select()["run"] / "checkpoint.pt").read_bytes(), b"continued")

        self.bundle = self.root / "other.zip"
        b = self.export(b"b")
        second = self.select()
        self.assertNotEqual(first["run"], second["run"])
        self.assertNotEqual(a["bundle_id"], b["bundle_id"])
        self.assertFalse((second["root"] / "deleted.py").exists())
        self.assertEqual((second["run"] / "models/model-00000001.pt").read_bytes(), b"b")
        self.assertEqual((second["run"] / "checkpoint.pt").read_bytes(),
                         (self.source / "checkpoint.pt").read_bytes())

    def legacy_bundle(self, *, member=None, cli=b"--clear-stop", **meta):
        with zipfile.ZipFile(self.bundle, "w") as archive:
            archive.writestr("transfer.json", json.dumps({"run": "run", "updates": 4, **meta}))
            archive.writestr("training/haojie/__main__.py", cli)
            archive.writestr("run/checkpoint.pt", b"legacy")
            if member:
                archive.writestr(member, b"extra")

    def test_legacy_keeps_persistent_path_but_uses_fresh_source(self):
        self.legacy_bundle()
        first, second = self.select(), self.select()
        self.assertEqual(second["run"], self.root / "runs/u4-c0/run")
        self.assertNotEqual(first["root"], second["root"])
        self.legacy_bundle(cli=b"--resume")
        with self.assertRaisesRegex(RuntimeError, "--clear-stop"):
            self.select()

    def test_invalid_paths_rejected_before_import(self):
        for bad in (dict(run=".."), dict(bundle_id="../x"), dict(commands="../x"),
                    dict(member="run/../out"), dict(member="/out"), dict(history=[1])):
            with self.subTest(bad=bad):
                self.legacy_bundle(**bad)
                with self.assertRaises(ValueError):
                    self.select()
                self.assertFalse((self.root / "runs").exists())

    def test_interrupted_import_publishes_checkpoint_last_and_can_retry(self):
        self.legacy_bundle(member="run/models/model-00000001.pt", history=[1])
        run = self.root / "runs/u4-c0/run"
        run.mkdir(parents=True)
        old = run / "checkpoint.pt.incoming"
        old.write_bytes(b"old")
        copy = transfer.shutil.copyfileobj

        def interrupt(src, dst, *args):
            if src.name == "run/checkpoint.pt":
                dst.write(src.read(1))
                raise OSError("full")
            copy(src, dst, *args)

        with patch.object(transfer.shutil, "copyfileobj", interrupt), self.assertRaisesRegex(OSError, "full"):
            self.select()
        self.assertTrue((run / "models/model-00000001.pt").exists())
        self.assertFalse((run / "checkpoint.pt").exists())
        self.assertEqual(list(run.glob("*.incoming")), [old])
        self.select()
        self.assertEqual((run / "checkpoint.pt").read_bytes(), b"legacy")
        self.assertEqual(old.read_bytes(), b"old")

    def test_run_respects_writer_and_fractional_budget(self):
        self.legacy_bundle()
        env = self.select()
        run = env["run"]
        calls = []

        def launch(command, **kwargs):
            calls.append((command, kwargs))
            with training_writer(run, clear_stop="--clear-stop" in command):
                pass

        env.update(python="unused", subprocess=SimpleNamespace(
            run=launch, check_output=lambda *args, **kwargs: "1"
        ))
        with training_writer(run):
            (run / "STOP").touch()
            with self.assertRaisesRegex(RuntimeError, "其他写者"):
                exec(self.cells["run"], env)
            self.assertTrue((run / "STOP").exists())
        with patch.dict(os.environ, HAOJIE_ENGINE="stale"):
            exec(self.cells["run"].replace("hours = 4.0", "hours = 0.0001"), env)
        command, kwargs = calls[-1]
        self.assertFalse((run / "STOP").exists())
        self.assertEqual(command[command.index("--device") + 1], "cuda")
        self.assertAlmostEqual(float(command[command.index("--seconds") + 1]), 0.36)
        self.assertNotIn("HAOJIE_ENGINE", kwargs["env"])
        with self.assertRaises(ValueError):
            exec(self.cells["run"].replace("hours = 4.0", "hours = 0"), env)
