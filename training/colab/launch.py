"""Colab 高并发启动器：自动识别 L4/G4 硬件档位，本地 NVMe 运行并异步备份至 Drive。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.haojie.runtime.config import cpu_limit


@dataclass(frozen=True)
class HardwareInfo:
    gpu_name: str
    vram_gib: float
    bf16_supported: bool
    vcpus: int
    ram_gib: float


def _system_ram_gib() -> float:
    try:
        import psutil

        return psutil.virtual_memory().total / (1024**3)
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024**2)
    return 16.0


def detect_hardware() -> HardwareInfo:
    import torch

    vcpus = cpu_limit()
    ram_gib = _system_ram_gib()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU；请在 Colab 中选择 L4 或 G4 运行时。")
    props = torch.cuda.get_device_properties(0)
    return HardwareInfo(
        gpu_name=props.name,
        vram_gib=props.total_memory / (1024**3),
        bf16_supported=bool(torch.cuda.is_bf16_supported(including_emulation=False)),
        vcpus=vcpus,
        ram_gib=ram_gib,
    )


def _infer_profile_name(hw: HardwareInfo) -> str:
    upper = hw.gpu_name.upper()
    if "PRO 6000" in upper or (hw.vram_gib >= 85.0 and hw.vcpus >= 32):
        return "g4"
    if "A100" in upper or hw.vram_gib >= 36.0:
        return "a100"
    if "L4" in upper or hw.vram_gib >= 20.0:
        return "l4"
    return "l4"


def select_profile(hw: HardwareInfo, profile: str = "auto") -> tuple[str, dict]:
    if not hw.bf16_supported:
        raise RuntimeError(
            f"当前 GPU ({hw.gpu_name}) 不支持硬件原生 BF16（例如 T4）；"
            "请切换到 L4 或 G4 运行时。"
        )
    resolved = _infer_profile_name(hw) if profile == "auto" else profile.lower()
    if resolved not in ("l4", "g4", "a100"):
        raise ValueError(f"不支持的 Colab 硬件档位：{resolved}")

    if resolved == "g4":
        workers = max(1, min(40, hw.vcpus - 6 if hw.vcpus >= 12 else hw.vcpus))
        target_games = 640
        games_per_worker = max(8, (target_games + workers - 1) // workers)
        while workers * games_per_worker > 1024 and games_per_worker > 1:
            games_per_worker -= 1
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=128,
            wave_slots=4,
            record_window=8,
            max_graphs=256,
            frozen_capacity=384,
            inference_model_limit=64,
            weights_cache_mib=16384,
            replay_games=1024,
            replay_mib=49152,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "a100":
        workers = max(1, min(10, hw.vcpus - 2 if hw.vcpus >= 4 else hw.vcpus))
        games_per_worker = max(8, (256 + workers - 1) // workers)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=128,
            batch=64,
            wave_slots=3,
            record_window=4,
            max_graphs=256,
            frozen_capacity=256,
            inference_model_limit=48,
            weights_cache_mib=8192,
            replay_games=768,
            replay_mib=24576,
            replay_compress=0,
            opponent_window=4,
        )
    else:
        workers = max(1, min(10, hw.vcpus - 2 if hw.vcpus >= 4 else hw.vcpus))
        games_per_worker = max(8, (192 + workers - 1) // workers)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=128,
            batch=64,
            wave_slots=3,
            record_window=4,
            max_graphs=192,
            frozen_capacity=256,
            inference_model_limit=48,
            weights_cache_mib=4096,
            replay_games=512,
            replay_mib=12288,
            replay_compress=0,
            opponent_window=4,
        )

    # 按实际宿主机内存封顶，避免低内存环境因无压缩回放触发 OOM。
    ram_mib = max(2048, int(hw.ram_gib * 1024))
    if hw.ram_gib < 28.0:
        base["replay_compress"] = 1
    base["replay_mib"] = max(1024, min(base["replay_mib"], int(ram_mib * 0.35)))
    base["weights_cache_mib"] = max(
        256, min(base["weights_cache_mib"], int(ram_mib * 0.15))
    )
    base.update(
        save_seconds=600,
        evaluation_seconds=0,
        history_evaluation_games=0,
    )
    return resolved, base


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".incoming")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
    os.replace(tmp, dst)


class DriveBackupMirror:
    """将本地 NVMe 上的完整检查点与归档权重异步镜像回持久目录，避免 Drive FUSE 阻塞训练。"""

    LOGS = ("status.json", "learning.jsonl", "value-monitor.jsonl")

    def __init__(
        self, work_dir: Path, backup_dir: Path, *, poll_seconds: float = 30.0
    ):
        self.work_dir = Path(work_dir)
        self.backup_dir = Path(backup_dir)
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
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
        if not src_ckpt.exists():
            return False
        dst_ckpt = work_dir / "checkpoint.pt"
        if dst_ckpt.exists() and dst_ckpt.stat().st_mtime_ns >= src_ckpt.stat().st_mtime_ns:
            return True
        work_dir.mkdir(parents=True, exist_ok=True)
        src_models = backup_dir / "models"
        if src_models.is_dir():
            dst_models = work_dir / "models"
            dst_models.mkdir(parents=True, exist_ok=True)
            for model_file in sorted(src_models.glob("model-*.pt")):
                target = dst_models / model_file.name
                if not target.exists():
                    _atomic_copy(model_file, target)
        for name in DriveBackupMirror.LOGS:
            src_log = backup_dir / name
            if src_log.exists():
                _atomic_copy(src_log, work_dir / name)
        _atomic_copy(src_ckpt, dst_ckpt)
        return True

    def sync_once(self) -> bool:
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
                        _atomic_copy(model_file, dst)
                        changed = True
                    self._synced_models.add(model_file.name)
            for name in self.LOGS:
                src = self.work_dir / name
                if not src.exists():
                    continue
                st = src.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if self._synced_logs.get(name) != sig:
                    _atomic_copy(src, self.backup_dir / name)
                    self._synced_logs[name] = sig
                    changed = True
            ckpt = self.work_dir / "checkpoint.pt"
            if ckpt.exists():
                mtime = ckpt.stat().st_mtime_ns
                if mtime != self._synced_ckpt_mtime:
                    _atomic_copy(ckpt, self.backup_dir / "checkpoint.pt")
                    self._synced_ckpt_mtime = mtime
                    changed = True
            if changed:
                self.sync_count += 1
            self.last_error = None
        except OSError as error:
            self.last_error = str(error)
            print(f"[colab-backup] 异步备份失败（不影响本地训练）：{error}", file=sys.stderr, flush=True)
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


MODEL_28M_PRESET = dict(
    width=512,
    layers=8,
    heads=16,
    expansion=4,
    relation_width=64,
    value_width=512,
    value_heads=4,
    aux_width=256,
    unit_width=128,
)


SEARCH_COLAB_PRESET = dict(
    afterstate_turn=1,
    horizon_depth=3,
    horizon_candidates=4,
    horizon_scenarios=2,
)


def build_command(
    python_exe: str,
    work_dir: Path,
    profile_args: dict,
    *,
    resume: bool,
    extra: list[str],
    model_preset: str = "28m",
    search_mode: str = "colab",
) -> list[str]:
    cmd = [python_exe, "-B", "-u", "-m", "training.haojie", "run", "--directory", str(work_dir)]
    if resume:
        cmd.append("--resume")
    explicit = {token.split("=", 1)[0] for token in extra if token.startswith("--")}
    merged = dict(profile_args)
    if search_mode == "colab":
        merged = {**SEARCH_COLAB_PRESET, **merged}
    # 仅在全新开训时注入固定 28M 模型架构，避免续训旧架构检查点时触发架构冲突。
    if not resume and model_preset == "28m":
        merged = {**MODEL_28M_PRESET, **merged}
    for key, value in merged.items():
        flag = "--" + key.replace("_", "-")
        if flag not in explicit:
            cmd.extend([flag, str(value)])
    cmd.extend(extra)
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="浩劫 Colab 高并发启动器")
    parser.add_argument("--run-name", default="colab-run", help="运行目录名")
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("/content/haojie-work"),
        help="本地高速盘工作根目录（避免直写 Drive FUSE）",
    )
    parser.add_argument(
        "--backup-root",
        type=Path,
        default=None,
        help="可选持久备份根目录（如 /content/drive/MyDrive/haojie/runs）",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "l4", "g4", "a100"),
        default="auto",
        help="硬件档位预设",
    )
    parser.add_argument(
        "--model-preset",
        choices=("28m", "default"),
        default="28m",
        help="新训练默认模型规格：28m 为固定 27.24M 架构，default 沿用主线 5M",
    )
    parser.add_argument(
        "--search-mode",
        choices=("colab", "classic"),
        default="colab",
        help="搜索模式：colab 启用 S1a 回合末 Afterstate + S2 3-ply 批推，classic 沿用主线 v9.6",
    )
    parser.add_argument("--resume", action="store_true", help="从本地或备份目录继续")
    parser.add_argument(
        "--backup-interval",
        type=float,
        default=30.0,
        help="后台轮询新检查点同步至备份目录的间隔秒数",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="仅打印检测到的硬件档位与命令行，不启动训练"
    )
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    hw = detect_hardware()
    profile_name, profile_args = select_profile(hw, args.profile)
    work_dir = args.work_root / args.run_name
    backup_dir = (args.backup_root / args.run_name) if args.backup_root else None

    if args.resume and backup_dir is not None and not args.dry_run:
        restored = DriveBackupMirror.restore(backup_dir, work_dir)
        print(f"[colab-launch] 从备份恢复状态：{restored} ({backup_dir} -> {work_dir})", flush=True)

    resume_flag = args.resume and (work_dir / "checkpoint.pt").exists()
    cmd = build_command(
        sys.executable,
        work_dir,
        profile_args,
        resume=resume_flag,
        extra=extra,
        model_preset=args.model_preset,
        search_mode=args.search_mode,
    )
    print(
        json.dumps(
            dict(
                hardware=hw.__dict__,
                profile=profile_name,
                work_dir=str(work_dir),
                backup_dir=str(backup_dir) if backup_dir else None,
                command=cmd,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.dry_run:
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    # 取消过时 cuBLAS 缓存环境变量，避免多 CUDA Graph 回放误写。
    env = dict(os.environ)
    env.pop("TORCH_CUBLAS_WORKSPACE_CACHE", None)

    mirror = (
        DriveBackupMirror(work_dir, backup_dir, poll_seconds=args.backup_interval)
        if backup_dir is not None
        else None
    )
    if mirror is not None:
        mirror.start()
    try:
        completed = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
        return completed.returncode
    finally:
        if mirror is not None:
            mirror.stop()


if __name__ == "__main__":
    raise SystemExit(main())
