"""把一次完整恢复点、它引用的历史模型及可在 Linux 构建的当前训练源码放入同一交接包。"""

import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch

from .runtime.backup import evaluation_files
from .runtime.config import Config
from .runtime.profile_log import PROFILE_FILES


def export_run(directory, output):
    root = Path(__file__).resolve().parents[2]
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.exists():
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
            "training/colab/modelscope.ipynb",
            "training/colab/launch.py",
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
            for name, record, _ in evaluation_files(directory):
                if isinstance(record, bytes):
                    archive.writestr("run/" + name, record)
                else:
                    archive.write(record, "run/" + name)
            for path in source:
                archive.write(
                    path,
                    path.relative_to(root).as_posix(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
            info = dict(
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
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return info
