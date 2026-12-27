"""将本地高速盘训练产物异步原子镜像至持久目录（如 Google Drive），避免 FUSE 阻塞热读写。"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import sys
import threading

from .profile_log import PROFILE_FILES


def checkpoint_status(saved):
    """备份与交接包展示同一保存点的数据，避免拿到更晚的运行中状态。"""
    status = dict(saved["stats"], status="saved", config=saved["config"], published=saved["published"])
    for key in ("training_version", "search_version", "default_save_seconds", "default_inference_model_limit"):
        if key in saved:
            status[key] = saved[key]
    return status


def atomic_copy(src: Path | bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".incoming")
    if isinstance(src, bytes):
        tmp.write_bytes(src)
    else:
        with src.open("rb") as fin, tmp.open("wb") as fout:
            shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
    os.replace(tmp, dst)


def evaluation_files(directory: Path, synced=None, *, missing_at=None):
    """按棋谱、账本、轮次状态、总状态的顺序交付评测记录。冻结权重和进程文件留在本机。"""

    def snapshot(path):
        try:
            st = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        name = path.relative_to(directory).as_posix()
        if missing_at is not None and (missing_at / name).exists():
            return None
        signature = (st.st_mtime_ns, st.st_size)
        if synced is not None and synced.get(name) == signature:
            return None
        source = path
        if path.name == "status.json":
            source = path.read_bytes()
        elif path.name == "results.jsonl":
            data = path.read_bytes()
            # 每局追加一行并刷新，只备份已写完的行。
            source = data[: data.rfind(b"\n") + 1]
        return name, source, signature

    for folder in ("evaluations", "history-evaluations"):
        root = directory / folder
        if root.is_symlink() or not root.is_dir():
            continue
        # 评测先发布棋谱，再追加账本，最后更新状态。逆序取快照，避免状态引用尚未备份的结果。
        latest = snapshot(root / "status.json")
        for job in sorted(root.glob("round-*")):
            if job.is_symlink() or not job.is_dir():
                continue
            status = snapshot(job / "status.json")
            results = snapshot(job / "results.jsonl")
            for path in (job / "round.json", *job.glob("*.jsonl.gz")):
                if entry := snapshot(path):
                    yield entry
            if results:
                yield results
            if status:
                yield status
        if latest:
            yield latest


def _copy_evaluations(src, dst, synced=None, *, missing_only=False):
    if src == dst:
        return False
    changed = False
    for name, source, signature in evaluation_files(src, synced, missing_at=dst if missing_only else None):
        target = dst / name
        if target.parent.is_symlink() or target.parent.parent.is_symlink():
            raise OSError(f"评测目录不能是符号链接：{target}")
        # 已发布的棋谱和清单不再变动，重新开训时不重复上传。
        if isinstance(source, bytes) or not target.is_file():
            atomic_copy(source, target)
            changed = True
        if synced is not None:
            synced[name] = signature
    return changed


class DriveBackupMirror:
    """将本地 NVMe 上的检查点、归档权重、日志和评测记录异步镜像回持久目录。"""

    LOGS = ("status.json", "learning.jsonl", "value-monitor.jsonl", *PROFILE_FILES)

    def __init__(
        self, work_dir: Path, backup_dir: Path, *, poll_seconds: float = 30.0
    ):
        self.work_dir = Path(work_dir)
        self.backup_dir = Path(backup_dir)
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._sync_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._synced_ckpt_mtime: int = -1
        self._synced_models: set[str] = set()
        self._synced_logs: dict[str, tuple[int, int]] = {}
        self.sync_count = 0
        self.last_error: str | None = None

    @staticmethod
    def restore(backup_dir: Path, work_dir: Path) -> bool:
        """从持久目录拉取最近完整保存点到本地 NVMe；先拷归档模型，最后发布 checkpoint.pt。"""
        backup_dir = Path(backup_dir)
        work_dir = Path(work_dir)
        src_ckpt = backup_dir / "checkpoint.pt"
        src_status = backup_dir / "status.json"
        if not src_ckpt.exists() and not src_status.exists():
            return False
        dst_ckpt = work_dir / "checkpoint.pt"
        if (
            src_ckpt.exists()
            and dst_ckpt.exists()
            and dst_ckpt.stat().st_mtime_ns >= src_ckpt.stat().st_mtime_ns
        ):
            _copy_evaluations(backup_dir, work_dir, missing_only=True)
            return True
        work_dir.mkdir(parents=True, exist_ok=True)
        src_models = backup_dir / "models"
        if src_models.is_dir():
            dst_models = work_dir / "models"
            dst_models.mkdir(parents=True, exist_ok=True)
            for model_file in sorted(src_models.glob("model-*.pt")):
                target = dst_models / model_file.name
                if not target.exists():
                    atomic_copy(model_file, target)
        for name in DriveBackupMirror.LOGS:
            src_log = backup_dir / name
            if src_log.exists():
                atomic_copy(src_log, work_dir / name)
        _copy_evaluations(backup_dir, work_dir)
        if src_ckpt.exists():
            atomic_copy(src_ckpt, dst_ckpt)
            return True
        return src_status.exists()

    @staticmethod
    def restore_root(backup_root: Path, work_root: Path) -> list[str]:
        """启动控制台前，将持久根目录中的已有训练目录增量拉回本地工作根目录。"""
        backup_root = Path(backup_root)
        work_root = Path(work_root)
        if not backup_root.is_dir():
            return []
        restored = []
        for entry in sorted(backup_root.iterdir()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            if not ((entry / "checkpoint.pt").is_file() or (entry / "status.json").is_file()):
                continue
            target = work_root / entry.name
            if target.is_symlink():
                continue
            if (target / "checkpoint.pt").is_file():
                _copy_evaluations(entry, target, missing_only=True)
            elif DriveBackupMirror.restore(entry, target):
                restored.append(entry.name)
        return restored

    def sync_once(self) -> bool:
        with self._sync_lock:
            return self._sync_once_locked()

    def _sync_once_locked(self) -> bool:
        changed = False
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            work_models = self.work_dir / "models"
            if work_models.is_dir():
                for model_file in sorted(work_models.glob("model-*.pt")):
                    if model_file.name in self._synced_models:
                        continue
                    dst = self.backup_dir / "models" / model_file.name
                    if not dst.exists():
                        atomic_copy(model_file, dst)
                        changed = True
                    self._synced_models.add(model_file.name)
            for name in self.LOGS:
                src = self.work_dir / name
                if not src.exists():
                    continue
                st = src.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if self._synced_logs.get(name) != sig:
                    atomic_copy(src, self.backup_dir / name)
                    self._synced_logs[name] = sig
                    changed = True
            ckpt = self.work_dir / "checkpoint.pt"
            if ckpt.exists():
                mtime = ckpt.stat().st_mtime_ns
                if mtime != self._synced_ckpt_mtime:
                    atomic_copy(ckpt, self.backup_dir / "checkpoint.pt")
                    self._synced_ckpt_mtime = mtime
                    changed = True
            if _copy_evaluations(self.work_dir, self.backup_dir, self._synced_logs):
                changed = True
            if changed:
                self.sync_count += 1
            self.last_error = None
        except OSError as error:
            self.last_error = str(error)
            print(
                f"[colab-backup] 异步备份失败（不影响本地训练）：{error}",
                file=sys.stderr,
                flush=True,
            )
        return changed

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            self.sync_once()

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="haojie-colab-backup", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=120)
        self.sync_once()
