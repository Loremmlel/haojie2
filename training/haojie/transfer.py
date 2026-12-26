"""把一次完整恢复点、它引用的历史模型及可在 Linux 构建的当前训练源码放入同一交接包。"""

from contextlib import suppress
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

import numpy as np
import torch

from .runtime.config import Config
from .runtime.profile_log import PROFILE_FILES


def _publish(temporary, output):
    # 打包期间可能已有其他导出完成，发布本身也必须拒绝同名文件。
    if sys.platform == "win32":
        temporary.rename(output)
        return
    try:
        os.link(temporary, output)
        return
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV):
            raise

    # Drive 等不支持硬链接的卷只能独占新建并复制。复制完成前不可取用，
    # 写入期间由同一台机器独占该路径，失败时只清理本次打开的文件。
    owner = None
    try:
        with temporary.open("rb") as src, output.open("xb") as dst:
            owner = os.fstat(dst.fileno())
            shutil.copyfileobj(src, dst, 1024 * 1024)
    except BaseException:
        if owner is not None:
            with suppress(FileNotFoundError):
                if os.path.samestat(owner, output.lstat()):
                    output.unlink()
        raise


def export_run(directory, output):
    root = Path(__file__).resolve().parents[2]
    directory, output = Path(directory).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("交接包需要新的文件名")
    output.parent.mkdir(parents=True, exist_ok=True)
    native = root / "native/engine"
    source = [
        native / n
        for n in ("Cargo.toml", "Cargo.lock", "build.rs", "NUMPY-LICENSE.txt")
    ]
    source += sorted((native / "src").rglob("*.rs"))
    source += sorted(p for p in (native / "data").rglob("*") if p.is_file())
    source += sorted((root / "training/haojie").rglob("*.py"))
    source += [
        root / n
        for n in (
            "training/requirements.txt",
            "training/haojie/web/index.html",
            "training/colab/continue.ipynb",
            "rust-toolchain.toml",
            "training/README.md",
            "docs/ai/TRAINING.md",
        )
    ]
    # 临时包与目标同卷。失败只清理本次新建的临时文件，先前交接包仍可用。
    with tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".partial", delete=False
    ) as f:
        temporary = Path(f.name)
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            with (directory / "checkpoint.pt").open("rb") as stream:
                saved = torch.load(stream, map_location="cpu", weights_only=False)
                Config.from_checkpoint(saved)
                stream.seek(0)
                with archive.open("run/checkpoint.pt", "w", force_zip64=True) as dest:
                    shutil.copyfileobj(stream, dest, 1024 * 1024)
            # 导出的状态与同一次保存严格对应，运行中的 status.json 可能已领先多个更新。
            status = dict(saved["stats"], status="saved", config=saved["config"], published=saved["published"])
            for key in ("training_version", "search_version", "default_save_seconds", "default_inference_model_limit"):
                if key in saved:
                    status[key] = saved[key]
            archive.writestr("run/status.json", json.dumps(status, ensure_ascii=False, allow_nan=False))
            for name in PROFILE_FILES:
                profile = directory / name
                if profile.is_symlink() or not profile.is_file():
                    continue
                with profile.open("rb") as src, archive.open("run/" + name, "w") as dst:
                    for line in src:
                        if line.endswith(b"\n"):
                            dst.write(line)
            for item in saved["pool"]:
                name = f"models/model-{item['version']:08d}.pt"
                archive.write(directory / name, "run/" + name)
            for path in source:
                archive.write(
                    path,
                    path.relative_to(root).as_posix(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
            info = dict(
                bundle_id=uuid.uuid4().hex,
                format=saved["format"],
                updates=saved["stats"]["updates"],
                commands=saved["stats"]["commands"],
                run=directory.name,
                history=[e["version"] for e in saved["pool"]],
                numpy=np.__version__,
                torch=torch.__version__,
            )
            archive.writestr(
                "transfer.json", json.dumps(info, ensure_ascii=False, indent=2)
            )
        _publish(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return info
