"""将本地高速盘训练产物异步原子镜像至持久目录（如 Google Drive），避免 FUSE 阻塞热读写。"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import threading


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".incoming")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
    os.replace(tmp, dst)


class DriveBackupMirror:
    """将本地 NVMe 上的完整检查点、归档权重与日志异步镜像回持久目录。"""

    LOGS = ("status.json", "learning.jsonl", "value-monitor.jsonl")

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
            if not (target / "checkpoint.pt").is_file() and DriveBackupMirror.restore(entry, target):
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
