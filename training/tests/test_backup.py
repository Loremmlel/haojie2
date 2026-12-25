"""跨实例恢复手工 AI 棋谱和历史模型评测，不启动训练。"""

import gzip
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from training.haojie.runtime.backup import DriveBackupMirror, atomic_copy
from training.haojie.runtime.evaluation import read_evaluation, round_results


class EvaluationBackupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.backup = self.root / "drive" / "selfplay"
        self.job = self.work / "evaluations/round-11"
        self.job.mkdir(parents=True)
        (self.work / "checkpoint.pt").write_bytes(b"saved")
        (self.job / "round.json").write_bytes(b'{"round_index":3}')
        self.replay = self.job / "easy-pair1-p2.jsonl.gz"
        self.replay.write_bytes(gzip.compress(b'{"step":1}\n'))
        (self.job / "results.jsonl").write_bytes(b'{"replay":"easy-pair1-p2.jsonl.gz"}\n')
        (self.job / "status.json").write_bytes(b'{"state":"stopped","completed":1}')
        (self.job.parent / "status.json").write_bytes(
            b'{"state":"stopped","round":"round-11","completed":1,"round_index":3}'
        )
        for name in ("process.json", "model.pt", "easy-pair2-p1.jsonl.gz.tmp", "status.json.incoming"):
            (self.job / name).write_bytes(b"local")
        self.history = self.work / "history-evaluations/round-12"
        self.history.mkdir(parents=True)
        (self.history / "round.json").write_bytes(b'{"kind":"history"}')
        (self.history / "opponent-7.pt").write_bytes(b"local")
        (self.history / "results.jsonl").write_bytes(b'{"seed":71}\n{"seed":')
        (self.history.parent / "status.json").write_bytes(
            b'{"state":"running","round":"round-12","completed":1}'
        )
        self.mirror = DriveBackupMirror(self.work, self.backup)

    def check_records(self, run):
        job = run / "evaluations/round-11"
        self.assertEqual({p.name for p in job.iterdir()},
                         {"round.json", "status.json", "results.jsonl", self.replay.name})
        status = read_evaluation(run)
        self.assertEqual(status["round_index"], 3)
        self.assertEqual(status["results"], round_results(job))
        replay = job / status["results"][0]["replay"]
        self.assertEqual(gzip.decompress(replay.read_bytes()), b'{"step":1}\n')
        history = run / "history-evaluations/round-12"
        self.assertEqual({p.name for p in history.iterdir()}, {"round.json", "results.jsonl"})
        self.assertEqual(round_results(history), [{"seed": 71}])
        self.assertEqual(read_evaluation(run, "history-evaluations")["results"], [{"seed": 71}])

    def test_incremental_backup_and_restore_with_or_without_checkpoint(self):
        self.assertTrue(self.mirror.sync_once())
        self.assertFalse(self.mirror.sync_once())
        fresh = self.root / "fresh"
        self.assertTrue(DriveBackupMirror.restore(self.backup, fresh))
        self.check_records(fresh)

        # 评测完成一局时，训练检查点没有变化。
        with (self.history / "results.jsonl").open("ab") as ledger:
            ledger.write(b"72}\n")
        (self.history.parent / "status.json").write_bytes(
            b'{"state":"completed","round":"round-12","completed":2}'
        )
        self.mirror.stop()
        local = self.root / "local/selfplay"
        (local / "evaluations").mkdir(parents=True)
        (local / "checkpoint.pt").write_bytes(b"newer")
        (local / "evaluations/status.json").write_bytes(b'{"state":"completed","round_index":4}')
        DriveBackupMirror.restore_root(self.backup.parent, local.parent)
        self.assertEqual((local / "checkpoint.pt").read_bytes(), b"newer")
        self.assertEqual(read_evaluation(local)["round_index"], 4)
        self.assertEqual((local / self.replay.relative_to(self.work)).read_bytes(), self.replay.read_bytes())
        self.assertEqual(read_evaluation(local, "history-evaluations")["results"],
                         [{"seed": 71}, {"seed": 72}])

    def test_result_published_during_copy_waits_for_its_replay(self):
        def copy(src, dst):
            if src == self.replay:
                (self.job / "hard-pair1-p1.jsonl.gz").write_bytes(self.replay.read_bytes())
                with (self.job / "results.jsonl").open("ab") as ledger:
                    ledger.write(b'{"replay":"hard-pair1-p1.jsonl.gz"}\n')
                (self.job.parent / "status.json").write_bytes(
                    b'{"state":"completed","round":"round-11","completed":2}'
                )
            atomic_copy(src, dst)

        with patch("training.haojie.runtime.backup.atomic_copy", side_effect=copy):
            self.mirror.sync_once()
        self.check_records(self.backup)
        self.assertTrue(self.mirror.sync_once())
        status = read_evaluation(self.backup)
        self.assertEqual(status["completed"], 2)
        self.assertTrue((self.backup / "evaluations/round-11" / status["results"][1]["replay"]).is_file())

    def test_failed_replay_is_retried_before_publishing_results(self):
        def copy(src, dst):
            if src == self.replay:
                raise OSError("棋谱写入失败")
            atomic_copy(src, dst)

        with patch("training.haojie.runtime.backup.atomic_copy", side_effect=copy), patch("sys.stderr"):
            self.mirror.sync_once()
        self.assertEqual(self.mirror.last_error, "棋谱写入失败")
        self.assertEqual((self.backup / "checkpoint.pt").read_bytes(), b"saved")
        self.assertFalse((self.backup / "evaluations/round-11/results.jsonl").exists())
        self.assertIsNone(read_evaluation(self.backup))
        self.assertTrue(self.mirror.sync_once())
        self.assertIsNone(self.mirror.last_error)
        self.check_records(self.backup)

    def test_modelscope_imports_export_and_drive_zip(self):
        import torch
        from training.haojie.runtime.config import CHECKPOINT_FORMAT
        from training.haojie.transfer import export_run

        torch.save(dict(format=CHECKPOINT_FORMAT, config={}, stats=dict(updates=5, commands=8),
                        pool=[], published=4), self.work / "checkpoint.pt")
        (self.work / "status.json").write_bytes(b'{"updates":5}')
        (self.work / "profile.jsonl").write_bytes(b'{"updates":5}\n')
        (self.work / "profile-resources.jsonl").write_bytes(b'{"gpu":0}\n')
        handoff = self.root / "handoff.zip"
        export_run(self.work, handoff)
        self.mirror.sync_once()
        drive = self.root / "drive.zip"
        with zipfile.ZipFile(drive, "w") as bundle:
            for path in self.backup.rglob("*"):
                if path.is_file():
                    bundle.write(path, "runs/selfplay/" + path.relative_to(self.backup).as_posix())
            bundle.writestr("runs/selfplay/evaluations/round-11/process.json", b"local")
            bundle.writestr("runs/selfplay/evaluations/round-11/../unexpected.jsonl.gz", b"bad")

        notebook = Path(__file__).resolve().parents[1] / "colab/modelscope.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        code = "".join(next(cell["source"] for cell in cells if cell["id"] == "transfer"))
        for archive in (handoff, drive):
            with self.subTest(archive=archive.name):
                scope = dict(Path=Path, json=json, re=re, shutil=shutil, tempfile=tempfile,
                             zipfile=zipfile, IMPORT_RUN=True, RUN_NAME=archive.stem,
                             BACKUP=self.root / "imports", ARCHIVE=archive)
                exec(code, scope)
                run = scope["BACKUP"] / archive.stem
                self.check_records(run)
                self.assertEqual((run / "profile.jsonl").read_bytes(), b'{"updates":5}\n')
                self.assertEqual((run / "profile-resources.jsonl").read_bytes(), b'{"gpu":0}\n')
                self.assertFalse((run / "evaluations/unexpected.jsonl.gz").exists())
