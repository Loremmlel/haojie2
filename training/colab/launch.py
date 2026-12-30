"""Colab / 多显卡通用高并发启动器：自动识别显卡档位，本地高速盘运行并异步备份。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.haojie.runtime.backup import DriveBackupMirror, atomic_copy as _atomic_copy
from training.haojie.runtime.gcs import is_gcs
from training.haojie.runtime.presets import (
    ALL_HARDWARE_PRESET_FIELDS,
    MODEL_28M_PRESET,
    PROFILE_CHOICES,
    PROFILE_NAMES,
    SEARCH_COLAB_PRESET,
    HardwareInfo,
    detect_hardware,
    infer_profile_name as _infer_profile_name,
    select_profile,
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
    keep_saved_hardware: bool = False,
) -> list[str]:
    cmd = [python_exe, "-B", "-u", "-m", "training.haojie", "run", "--directory", str(work_dir)]
    if resume:
        cmd.append("--resume")
    explicit = {token.split("=", 1)[0] for token in extra if token.startswith("--")}
    merged = (
        {k: v for k, v in profile_args.items() if k not in ALL_HARDWARE_PRESET_FIELDS}
        if (resume and keep_saved_hardware)
        else dict(profile_args)
    )
    if not resume and search_mode == "colab":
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
    parser = argparse.ArgumentParser(description="浩劫多显卡高并发启动器")
    parser.add_argument("--backend", choices=("auto", "cuda", "rocm", "xpu", "tpu"),
                        help="GPU 默认按镜像识别，tpu 使用单芯片 JAX 后端")
    parser.add_argument("--run-name", default="colab-run", help="运行目录名")
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("/content/haojie-work"),
        help="本地高速盘工作根目录（避免直写 Drive FUSE）",
    )
    parser.add_argument(
        "--backup-root",
        default=None,
        help="持久备份根目录或 gs://桶名/前缀",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILE_CHOICES,
        default="auto",
        help="硬件档位预设（auto 按当前显卡自动选择）",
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
        help="新建时 colab 启用 S1a + S2，classic 沿用主线 v9.6，续训保留保存点搜索参数",
    )
    parser.add_argument("--resume", action="store_true", help="从本地或备份目录继续")
    parser.add_argument(
        "--keep-saved-hardware",
        action="store_true",
        help="续训时保留检查点原并发与显存参数，不按当前显卡档位自动覆盖",
    )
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

    if args.backend:
        os.environ["HAOJIE_BACKEND"] = args.backend
    hw = detect_hardware()
    profile_name, profile_args = select_profile(hw, args.profile)
    work_dir = args.work_root / args.run_name
    cloud = is_gcs(args.backup_root)
    backup_dir = Path(args.backup_root) / args.run_name if args.backup_root and not cloud else None
    if cloud:
        extra.extend(["--backup-root", args.backup_root, "--backup-interval", str(args.backup_interval)])
    if args.resume and not any(x.split("=", 1)[0] == "--device" for x in extra):
        extra.extend(["--device", hw.backend if hw.backend in ("xpu", "tpu") else "cuda"])

    if args.resume and backup_dir is not None and not args.dry_run:
        restored = DriveBackupMirror.restore(backup_dir, work_dir)
        print(f"[colab-launch] 从备份恢复状态：{restored} ({backup_dir} -> {work_dir})", flush=True)

    if args.resume and not cloud and not args.dry_run and not (work_dir / "checkpoint.pt").is_file():
        parser.error("续训目录缺少 checkpoint.pt，请核对工作目录和备份")
    cmd = build_command(
        sys.executable,
        work_dir,
        profile_args,
        resume=args.resume,
        extra=extra,
        model_preset=args.model_preset,
        search_mode=args.search_mode,
        keep_saved_hardware=args.keep_saved_hardware,
    )
    print(
        json.dumps(
            dict(
                hardware=hw.__dict__,
                profile=profile_name,
                work_dir=str(work_dir),
                backup_dir=f"{args.backup_root.rstrip('/')}/{args.run_name}" if cloud else str(backup_dir) if backup_dir else None,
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

    def _request_stop(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            (work_dir / "STOP").touch()
        except OSError:
            pass

    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env)
    previous_sigterm = None
    if hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum, _frame):
            raise KeyboardInterrupt
        previous_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            print(
                "[colab-launch] 收到停止信号，已写入 STOP 等待训练进程保存完整检查点...",
                flush=True,
            )
            _request_stop(proc)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            return 0
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        if mirror is not None:
            mirror.stop()


if __name__ == "__main__":
    raise SystemExit(main())
