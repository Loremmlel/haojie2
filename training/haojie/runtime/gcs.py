"""Cloud Storage 备份。只发布已经写完的本地快照，读者按同一代清单恢复。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
from uuid import uuid4
import zipfile

from .backup import DriveBackupMirror, checkpoint_status, evaluation_files
from .presets import tpu_generation

try:
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd
except ImportError:
    zstd = None

COMPRESSED = "checkpoint.pt.zst"
MODEL = re.compile(r"model-\d+\.pt")
SNAPSHOT = re.compile(r"[0-9a-f]{32}")
JAX_CACHE = re.compile(r"jit_[\w.-]+-cache")
EVALUATION = re.compile(
    r"(?:history-)?evaluations/(?:status\.json|round-[\w.-]+/(?:round\.json|results\.jsonl|status\.json|[\w.-]+\.jsonl\.gz))"
)


def is_gcs(root):
    return isinstance(root, str) and root.startswith("gs://")


def _bucket(root):
    try:
        from google.cloud import storage
    except ImportError as exc:
        raise RuntimeError(
            "启用 Cloud Storage 需要安装 google-cloud-storage，详见 training/README.md"
        ) from exc

    name, _, prefix = root[5:].rstrip("/").partition("/")
    if not is_gcs(root) or not name or any(p in ("", ".", "..") for p in prefix.split("/")):
        raise ValueError("Cloud Storage 根目录应为 gs://桶名/前缀")
    return storage.Client().bucket(name), prefix


def restore_root(root, directory):
    """训练台仅在空目录恢复。已有目录由启动器核对云端基线后续写。"""
    from .memory_guard import training_writer

    bucket, prefix = _bucket(root)
    for item in bucket.list_blobs(prefix=prefix + "/", match_glob=prefix + "/*/latest.json"):
        name = item.name[len(prefix) + 1 :].split("/")[0]
        path = directory / name
        if not _safe_name(name) or path.is_symlink() or (path / "checkpoint.pt").exists():
            continue
        with training_writer(path):
            CloudBackup(root, path, bucket_info=(bucket, prefix)).restore()


def _safe_name(name):
    return bool(re.fullmatch(r"[\w .-]+", name)) and not name.startswith(".") and name == name.strip()


def unpack_snapshot(source, stage):
    """在独立的临时目录恢复检查点，兼容原有的直接 ZIP 压缩。"""
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if (
            ("checkpoint.pt" in names) == (COMPRESSED in names)
            or len(names) != len(set(names))
            or any(
                n not in ("checkpoint.pt", COMPRESSED)
                and n not in DriveBackupMirror.LOGS
                and not EVALUATION.fullmatch(n)
                for n in names
            )
        ):
            raise ValueError("云端保存包检查点数量不符或含非法路径")
        if COMPRESSED in names:
            if zstd is None:
                raise RuntimeError("此云端快照使用 Zstandard，请安装 backports.zstd 或使用 Python 3.14+")
            names.remove(COMPRESSED)
            with (
                archive.open(COMPRESSED) as raw,
                zstd.open(raw, "rb") as src,
                (stage / "checkpoint.pt").open("xb") as dest,
            ):
                shutil.copyfileobj(src, dest, 4 * 1024**2)
        archive.extractall(stage, names)
        if "checkpoint.pt" not in names:
            names.append("checkpoint.pt")
        return names


class CloudBackup:
    def __init__(self, root, directory, *, poll_seconds=30, bucket_info=None):
        self.directory = Path(directory).resolve()
        name = self.directory.name
        if not _safe_name(name):
            raise ValueError("云端训练目录名无效")
        self.bucket, prefix = bucket_info or _bucket(root)
        self.prefix = f"{prefix}/{name}/"
        self.source = f"gs://{self.bucket.name}/{self.prefix}"
        self.marker = self.directory / ".gcs-source.json"
        self.checkpoint = self.directory / "checkpoint.pt"
        if self.marker.is_symlink() or self.checkpoint.is_symlink():
            raise OSError("不允许将符号链接作为恢复标记或检查点")
        self.poll = max(1.0, float(poll_seconds))
        self.stop_event = threading.Event()
        self.changed = threading.Event()
        self.worker = None
        self.synced = None
        self.captured = None
        self.cache = None
        self.cache_prefix = self.prefix + "jax-cache/"
        self.cached = set()
        blob = self.bucket.get_blob(self.prefix + "latest.json")
        self.generation = int(blob.generation) if blob else 0
        self.head = (
            json.loads(blob.download_as_bytes(if_generation_match=self.generation)) if blob else {}
        )
        if blob:
            ids = self.head.get("snapshots")
            if (
                self.head.get("format") != "haojie-gcs-v1"
                or not isinstance(ids, list)
                or not 1 <= len(ids) <= 2
                or not all(isinstance(i, str) and SNAPSHOT.fullmatch(i) for i in ids)
                or not isinstance(self.head.get("models"), dict)
                or any(
                    not MODEL.fullmatch(k) or not isinstance(v, str) or not SNAPSHOT.fullmatch(v)
                    for k, v in self.head["models"].items()
                )
            ):
                raise ValueError("云端备份清单无效")
            if self.checkpoint.exists():
                marker = json.loads(self.marker.read_bytes()) if self.marker.is_file() else {}
                self.synced = marker.pop("checkpoint_mtime_ns", None)
                if marker != self._origin():
                    raise RuntimeError(
                        "本地与云端恢复点来源不一致，请在空工作根目录恢复或选择独立备份前缀"
                    )

    def _origin(self):
        return dict(source=self.source, generation=self.generation)

    def _mark(self, stamp):
        from .storage import atomic_json

        atomic_json(self.marker, dict(self._origin(), checkpoint_mtime_ns=stamp))
        self.synced = stamp

    def _zip(self, ident):
        return self.bucket.blob(self.prefix + "snapshots/" + ident + ".zip")

    def _model(self, ident, name):
        return self.bucket.blob(self.prefix + "models/" + ident + "/" + name)

    def restore(self):
        if self.checkpoint.is_file() or not self.head:
            return False
        self.directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.directory, prefix=".gcs-") as tmp:
            stage = Path(tmp)
            source = stage / "download.zip"
            # 检查点和历史权重互不依赖，并发下载到临时目录，失败时不发布任何文件。
            models = self.head["models"]
            if models:
                (stage / "models").mkdir()
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending = [
                    pool.submit(
                        self._model(ident, name).download_to_filename, str(stage / "models" / name)
                    )
                    for name, ident in models.items()
                ]
                self._zip(self.head["snapshots"][0]).download_to_filename(str(source))
                for job in pending:
                    job.result()
            names = unpack_snapshot(source, stage)
            names.extend("models/" + name for name in models)
            # 同盘临时目录，全部对象成功后再发布；检查点始终最后出现。
            for name in names:
                path = self.directory / name
                if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != self.directory):
                    raise OSError("恢复目标不能经过符号链接")
                if path.exists():
                    raise FileExistsError(f"恢复需要空目录，已有文件 {name}")
            for name in names:
                if name != "checkpoint.pt":
                    dest = self.directory / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    (stage / name).replace(dest)
            self._mark((stage / "checkpoint.pt").stat().st_mtime_ns)
            (stage / "checkpoint.pt").replace(self.checkpoint)
        print(f"[GCS] 已恢复 {self.source} 第 {self.generation} 代", flush=True)
        return True

    def capture(self, saved):
        # 只借用已验证的 CPU 快照构造小型状态，压缩和网络请求仍交给后台线程。
        history = {f"model-{entry['version']:08d}.pt" for entry in saved["pool"]}
        self.captured = self.checkpoint.stat().st_mtime_ns, checkpoint_status(saved), history
        self.changed.set()

    def prepare_jax_cache(self):
        """只镜像本次训练专用的编译缓存。用户已指定的共享缓存完全由用户管理。"""
        if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
            return
        path = self.directory / ".jax-cache"
        if path.is_symlink():
            raise OSError("编译缓存目录不能是符号链接")
        # v5e 保留既有路径。v6e 单独归档，跨代续训无需下载另一种芯片的可执行文件。
        if tpu_generation() == "v6e":
            path = path / "v6e"
            self.cache_prefix = self.prefix + "jax-cache/v6e/"
            if path.is_symlink():
                raise OSError("编译缓存目录不能是符号链接")
        path.mkdir(parents=True, exist_ok=True)
        self.cache = path
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(path)
        prefix = self.cache_prefix
        try:
            with tempfile.TemporaryDirectory(dir=path) as tmp, ThreadPoolExecutor(max_workers=4) as pool:

                def fetch(blob):
                    name = blob.name[len(prefix) :]
                    dest = path / name
                    if not dest.exists():
                        part = Path(tmp) / name
                        blob.download_to_filename(str(part))
                        part.replace(dest)
                    return name

                objects = (
                    blob
                    for blob in self.bucket.list_blobs(prefix=prefix)
                    if JAX_CACHE.fullmatch(blob.name[len(prefix) :])
                )
                self.cached.update(pool.map(fetch, objects))
            print(f"[GCS] 已复用 {len(self.cached)} 个 JAX 编译缓存文件", flush=True)
        except Exception as exc:
            print(
                f"[GCS] 编译缓存读取失败，缺失形状将在本机重新编译：{exc}", file=sys.stderr, flush=True
            )

    def _save_jax_cache(self):
        if self.cache is None:
            return

        def upload(path):
            key = self.cache_prefix + path.name
            if not self.bucket.get_blob(key):
                self.bucket.blob(key).upload_from_filename(str(path), if_generation_match=0)
            return path.name

        try:
            files = (
                p
                for p in self.cache.iterdir()
                if p.name not in self.cached
                and JAX_CACHE.fullmatch(p.name)
                and not p.is_symlink()
                and p.is_file()
            )
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.cached.update(pool.map(upload, files))
        except Exception as exc:
            print(f"[GCS] 编译缓存备份失败，训练保存点已发布：{exc}", file=sys.stderr, flush=True)

    def sync(self):
        if not self.checkpoint.exists():
            return
        stamp = self.checkpoint.stat().st_mtime_ns
        if stamp == self.synced:
            return
        # 先排除已知的过期写者，发布时仍需代号条件防止上传过程中的竞争。
        current = self.bucket.get_blob(self.prefix + "latest.json")
        if (int(current.generation) if current else 0) != self.generation:
            raise RuntimeError("云端发生并发修改，保留本地存档，请从新目录恢复")
        ident = uuid4().hex
        models = dict(self.head.get("models", {}))
        previous = self.head.get("snapshots", [])
        folder = self.directory / "models"
        if folder.is_symlink():
            raise OSError("冻结权重目录不能是符号链接")
        # 在打开的文件句柄上读取，后续原子替换不会令一次上传混入另一份检查点。
        with tempfile.TemporaryDirectory(dir=self.directory, prefix=".upload-") as tmp:
            path = Path(tmp) / "save.zip"
            with (
                self.checkpoint.open("rb") as src,
                zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z,
            ):
                stamp = os.fstat(src.fileno()).st_mtime_ns
                captured = self.captured
                if captured and captured[0] != stamp:
                    return
                # 先读取日志，减少后台压缩期间训练继续前进造成的偏差。
                for name in DriveBackupMirror.LOGS:
                    if name == "status.json" and captured:
                        z.writestr(name, json.dumps(captured[1], ensure_ascii=False, allow_nan=False))
                        continue
                    log = self.directory / name
                    if log.is_file() and not log.is_symlink():
                        if name.endswith(".jsonl"):
                            data = log.read_bytes()
                            z.writestr(name, data[: data.rfind(b"\n") + 1])
                        else:
                            z.write(log, name)
                for name, source, _ in evaluation_files(self.directory):
                    if isinstance(source, bytes):
                        z.writestr(name, source)
                    else:
                        z.write(source, name)
                if zstd is None:
                    with z.open("checkpoint.pt", "w", force_zip64=True) as out:
                        shutil.copyfileobj(src, out, 4 * 1024**2)
                else:
                    # 外层只存储已压缩的检查点，避免耗时的二次压缩。日志仍使用普通 ZIP。
                    with (
                        z.open(zipfile.ZipInfo(COMPRESSED), "w", force_zip64=True) as raw,
                        zstd.open(raw, "wb", level=1) as out,
                    ):
                        shutil.copyfileobj(src, out, 4 * 1024**2)
            files = {p.name: p for p in folder.glob("model-*.pt")}
            if captured and (missing := captured[2] - models.keys() - files.keys()):
                raise FileNotFoundError(f"检查点引用的历史模型缺失：{sorted(missing)}")
            for model in sorted(files.values()):
                if not MODEL.fullmatch(model.name) or model.is_symlink():
                    raise ValueError("冻结模型名称或类型无效")
                if model.name not in models:
                    self._model(ident, model.name).upload_from_filename(
                        str(model), if_generation_match=0
                    )
                    models[model.name] = ident
            snapshot = self._zip(ident)
            snapshot.upload_from_filename(str(path), if_generation_match=0)

        head = dict(format="haojie-gcs-v1", snapshots=[ident, *previous[:1]], models=models)
        blob = self.bucket.blob(self.prefix + "latest.json")
        try:
            blob.upload_from_string(
                json.dumps(head), content_type="application/json", if_generation_match=self.generation
            )
        except Exception:
            # 上传应答中断时先查清单。只移除确认未被引用的本次快照，避免误删已成功提交的数据。
            current = self.bucket.get_blob(blob.name)
            live = (
                json.loads(current.download_as_bytes(if_generation_match=current.generation))
                if current
                else {}
            )
            if live != head:
                if ident not in live.get("snapshots", []):
                    snapshot.delete(if_generation_match=snapshot.generation)
                raise
            blob = current
        self.head = head
        self.generation = int(blob.generation)
        self._mark(stamp)
        print(f"[GCS] 已发布 {self.source} 第 {self.generation} 代", flush=True)
        for old in previous[1:]:
            try:
                self._zip(old).delete()
            except Exception as exc:
                print(f"[GCS] 旧快照清理失败：{exc}", file=sys.stderr, flush=True)
        self._save_jax_cache()

    def _loop(self):
        while True:
            # 本地原子替换完成即可开传，轮询只兜底漏通知和上一次上传失败。
            self.changed.wait(self.poll)
            self.changed.clear()
            if self.stop_event.is_set():
                return
            try:
                self.sync()
            except Exception as exc:
                print(f"[GCS] 同步失败，保留本地保存点并稍后重试：{exc}", file=sys.stderr, flush=True)

    def __enter__(self):
        self.worker = threading.Thread(target=self._loop, name="haojie-gcs", daemon=True)
        self.worker.start()
        return self

    def __exit__(self, kind, value, tb):
        self.stop_event.set()
        self.changed.set()
        self.worker.join()
        try:
            self.sync()
        except Exception as exc:
            if kind is None:
                raise
            print(f"[GCS] 收尾备份失败：{exc}", file=sys.stderr, flush=True)
