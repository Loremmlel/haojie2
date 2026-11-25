"""把一次完整恢复点、它引用的历史模型及可在 Linux 构建的当前训练源码放入同一交接包。"""

import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch

from .runtime.config import Config
from .runtime.storage import AUDIT_FILES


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
            "training/README.md",
            "docs/ai/SELFPLAY-COMPARISON.md",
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
                config = Config.from_checkpoint(saved)
                stream.seek(0)
                with archive.open("run/checkpoint.pt", "w", force_zip64=True) as dest:
                    shutil.copyfileobj(stream, dest, 1024 * 1024)
            for item in saved["pool"]:
                name = f"models/model-{item['version']:08d}.pt"
                archive.write(directory / name, "run/" + name)
            for name in AUDIT_FILES:
                path = directory / name
                if path.is_file():
                    with path.open("rb") as stream:
                        size = saved.get("audit_offsets", {}).get(
                            name, 0 if name == "search-preferences.jsonl" else -1
                        )
                        data = stream.read(size)
                    archive.writestr(
                        "run/" + name, data, compress_type=zipfile.ZIP_DEFLATED
                    )
            for path in source:
                archive.write(
                    path,
                    path.relative_to(root).as_posix(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
            info = dict(
                format=saved["format"],
                recipe=config.recipe,
                updates=saved["stats"]["updates"],
                commands=saved["stats"]["commands"],
                phase=saved["phase"],
                run=saved.get("run_name", directory.name),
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
