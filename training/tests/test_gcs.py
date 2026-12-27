"""用内存对象测试代际提交、失败保留和空目录恢复。"""

import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training.haojie.runtime.gcs import CloudBackup


class Bucket:
    name = "haojie-test"

    def __init__(self):
        self.data = {}
        self.number = 0
        self.fail = None
        self.lose_reply = False

    def get_blob(self, name):
        return self.blob(name) if name in self.data else None

    def list_blobs(self, *, prefix):
        return [self.blob(name) for name in self.data if name.startswith(prefix)]

    def blob(self, name):
        bucket = self

        class Blob:
            generation = bucket.data.get(name, (0, b""))[0]

            def upload_from_string(self, data, *, if_generation_match, **kwargs):
                if if_generation_match != bucket.data.get(name, (0, b""))[0]:
                    raise RuntimeError("并发修改")
                if bucket.fail and name.endswith(bucket.fail):
                    raise OSError("连接中断")
                bucket.number += 1
                self.generation = bucket.number
                bucket.data[name] = bucket.number, data.encode("utf8") if isinstance(data, str) else data
                if bucket.lose_reply and name.endswith("latest.json"):
                    raise TimeoutError("已提交但响应丢失")

            def upload_from_filename(self, path, **kw):
                self.upload_from_string(Path(path).read_bytes(), **kw)

            def download_as_bytes(self, **kw):
                return bucket.data[name][1]

            def download_to_filename(self, path):
                Path(path).write_bytes(self.download_as_bytes())

            def delete(self, *, if_generation_match=None):
                if if_generation_match is not None and if_generation_match != self.generation:
                    raise RuntimeError("快照代号不一致")
                del bucket.data[name]

        Blob.name = name
        return Blob()


class TestCloud(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bucket = Bucket()
        self.work = self.root / "local" / "test"
        (self.work / "models").mkdir(parents=True)
        (self.work / "models/model-00000001.pt").write_bytes(b"model")
        (self.work / "learning.jsonl").write_bytes(b'{"a":2}\nunfinished')
        self.save(b"one")

    def save(self, data):
        path = self.work / "checkpoint.tmp"
        path.write_bytes(data)
        path.replace(self.work / "checkpoint.pt")
        t = 1_750_000_000 + self.bucket.number
        os.utime(self.work / "checkpoint.pt", (t, t))

    def mirror(self, root="local"):
        return CloudBackup(
            "gs://haojie-test/runs", self.root / root / "test", bucket_info=(self.bucket, "runs")
        )

    def test_atomic_publish_and_restore(self):
        m = self.mirror()
        (self.work / "status.json").write_text('{"updates":99}', encoding="utf-8")
        m.capture(dict(stats={"updates": 18}, config={}, published=10, pool=[{"version": 1}]))
        m.sync()
        self.assertTrue(self.mirror("fresh").restore())
        dest = self.root / "fresh/test"
        self.assertEqual((dest / "checkpoint.pt").read_bytes(), b"one")
        self.assertEqual(json.loads((dest / "status.json").read_bytes())["updates"], 18)
        self.assertEqual((dest / "models/model-00000001.pt").read_bytes(), b"model")
        self.assertEqual((dest / "learning.jsonl").read_bytes(), b'{"a":2}\n')
        self.assertFalse(self.mirror("fresh").restore())
        marker = self.bucket.data["runs/test/latest.json"]
        self.mirror("fresh").sync()
        self.mirror().sync()
        self.assertEqual(marker, self.bucket.data["runs/test/latest.json"])
        self.bucket.fail = "latest.json"
        self.save(b"two")
        m.capture(dict(stats={"updates": 19}, config={}, published=10, pool=[{"version": 1}]))
        with self.assertRaises(OSError):
            m.sync()
        self.assertEqual(marker, self.bucket.data["runs/test/latest.json"])
        self.assertEqual(len([k for k in self.bucket.data if "/snapshots/" in k]), 1)
        self.assertTrue(self.mirror("recover").restore())
        self.assertEqual((self.root / "recover/test/checkpoint.pt").read_bytes(), b"one")
        self.bucket.fail = None
        m.sync()
        with self.assertRaisesRegex(RuntimeError, "来源"):
            self.mirror("recover")
        self.save(b"three")
        m.capture(dict(stats={"updates": 20}, config={}, published=10, pool=[{"version": 1}]))
        m.sync()
        self.assertEqual(len(m.head["snapshots"]), 2)
        self.assertTrue(self.mirror("last").restore())
        self.assertEqual((self.root / "last/test/checkpoint.pt").read_bytes(), b"three")
        self.assertEqual(len([x for x in self.bucket.data if "models/" in x]), 1)

    @patch("training.haojie.runtime.gcs.tpu_generation", return_value="v5e")
    def test_cache_is_optional_and_local_to_the_run(self, generation):
        m = self.mirror()
        with patch.dict(os.environ, JAX_COMPILATION_CACHE_DIR="shared"):
            m.prepare_jax_cache()
            self.assertIsNone(m.cache)
        with patch.dict(os.environ, JAX_COMPILATION_CACHE_DIR=""):
            m.prepare_jax_cache()
            (m.cache / "jit__step-123-cache").write_bytes(b"jit")
            (m.cache / "unrelated").write_bytes(b"other")
            m.sync()
        with patch.dict(os.environ, JAX_COMPILATION_CACHE_DIR=""):
            other = self.mirror("other")
            self.assertTrue(other.restore())
            other.prepare_jax_cache()
            self.assertEqual((other.cache / "jit__step-123-cache").read_bytes(), b"jit")
            self.assertFalse((other.cache / "unrelated").exists())
            self.assertEqual(str(other.cache), os.environ["JAX_COMPILATION_CACHE_DIR"])
        generation.return_value = "v6e"
        with patch.dict(os.environ, JAX_COMPILATION_CACHE_DIR=""):
            new = self.mirror("v6")
            new.restore()
            new.prepare_jax_cache()
            self.assertFalse((new.cache / "jit__step-123-cache").exists())
            (new.cache / "jit__step-456-cache").write_bytes(b"v6")
            new._save_jax_cache()
        with patch.dict(os.environ, JAX_COMPILATION_CACHE_DIR=""):
            replica = self.mirror("v6-restart")
            replica.prepare_jax_cache()
            self.assertEqual((replica.cache / "jit__step-456-cache").read_bytes(), b"v6")

    def test_missing_archive_is_never_published(self):
        m = self.mirror()
        m.capture(dict(stats={}, config={}, published=10, pool=[{"version": 2}]))
        with self.assertRaisesRegex(FileNotFoundError, "model-00000002"):
            m.sync()
        self.assertFalse(self.bucket.data)

    def test_lost_commit_reply_keeps_archive_and_evaluation(self):
        folder = Path("history-evaluations/round-20261227")
        (self.work / folder).mkdir(parents=True)
        (self.work / folder / "results.jsonl").write_bytes(b'{"winner":null}\npartial')
        (self.work / folder / "model-1-pair1-p2.jsonl.gz").write_bytes(b"replay")
        self.bucket.lose_reply = True
        m = self.mirror()
        m.sync()
        self.assertEqual(self.mirror().generation, m.generation)
        replica = self.mirror("fresh")
        self.assertTrue(replica.restore())
        self.assertEqual(replica.checkpoint.read_bytes(), b"one")
        dest = replica.directory / folder
        self.assertEqual((dest / "results.jsonl").read_bytes(), b'{"winner":null}\n')
        self.assertEqual((dest / "model-1-pair1-p2.jsonl.gz").read_bytes(), b"replay")

    def test_save_wakes_upload_before_poll_timeout(self):
        published = threading.Event()
        m = self.mirror()
        m.poll = 600
        mark = m._mark

        def complete(stamp):
            mark(stamp)
            published.set()

        with patch.object(m, "_mark", complete), m:
            m.capture(dict(stats={"updates": 1}, config={}, published=0, pool=[]))
            self.assertTrue(published.wait(8))
            self.save(b"last")
            m.capture(dict(stats={"updates": 2}, config={}, published=0, pool=[]))
        self.assertTrue(self.mirror("after").restore())
        self.assertEqual((self.root / "after/test/checkpoint.pt").read_bytes(), b"last")

    def test_legacy_zip_and_fast_checkpoint(self):
        from training.haojie.runtime import gcs

        m = self.mirror()
        with patch.object(gcs, "zstd", None):
            m.sync()
        self.mirror("legacy").restore()
        self.assertEqual((self.root / "legacy/test/checkpoint.pt").read_bytes(), b"one")
        if gcs.zstd is not None:
            self.save(b"two" * 4096)
            m.sync()
            with patch.object(gcs, "zstd", None), self.assertRaisesRegex(RuntimeError, "Zstandard"):
                self.mirror("new").restore()
            self.assertFalse((self.root / "new/test/checkpoint.pt").exists())
            self.mirror("new").restore()
            self.assertEqual((self.root / "new/test/checkpoint.pt").read_bytes(), b"two" * 4096)

    def test_concurrent_and_invalid_data(self):
        other = self.mirror("concurrent")
        other.directory.mkdir(parents=True)
        other.checkpoint.write_bytes(b"other")
        m = self.mirror()
        m.sync()
        with self.assertRaisesRegex(RuntimeError, "并发修改"):
            other.sync()
        original = self.bucket.data["runs/test/latest.json"]
        self.assertEqual(json.loads(original[1]), m.head)
        with io.BytesIO() as stream:
            with ZipFile(stream, "w") as z:
                z.writestr("checkpoint.pt", b"wrong")
                z.writestr("../wrong", b"bad")
            self.bucket.data[f"runs/test/snapshots/{m.head['snapshots'][0]}.zip"] = 5, stream.getvalue()
        target = self.mirror("unsafe")
        with self.assertRaises(ValueError):
            target.restore()
        self.assertFalse(target.checkpoint.exists())
        self.assertFalse((target.directory / "wrong").exists())
