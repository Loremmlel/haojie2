"""AMD ROCm 策略。PyTorch 用 HIP 实现同一套设备执行接口。"""

from dataclasses import asdict
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

NAME = "rocm"


def sample_gpu():
    # 单卡容器优先从内核直接读数，避免每个采样周期启动管理工具。
    cards = list(Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent"))
    if len(cards) == 1:
        used = cards[0].with_name("mem_info_vram_used")
        sample = dict(gpu=float(cards[0].read_text()), vram=int(used.read_text()) / 1024**3)
        # 容器可能只挂载利用率节点。功率读数缺失时保留原始采样。
        for hwmon in (cards[0].parent / "hwmon").glob("hwmon*"):
            for sensor in ("power1_average", "power1_input"):
                try:
                    sample["gpu_watts"] = int((hwmon / sensor).read_text()) / 1e6
                    return sample
                except (OSError, ValueError):
                    continue
        return sample
    result = subprocess.run(
        ["rocm-smi", "-d", "0", "--showuse", "--showmeminfo", "vram", "--json"],
        capture_output=True, text=True, timeout=3, check=True,
    )
    card = json.loads(result.stdout)["card0"]
    return dict(gpu=float(card["GPU use (%)"]), vram=int(card["VRAM Total Used Memory (B)"]) / 1024**3)


def supports_bf16(torch):
    # 旧版 HIP 的 is_bf16_supported 会无条件返回 True，排除无原生 BF16 的旧架构。
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = (getattr(props, "gcnArchName", "") or "").lower().split(":")[0]
    if arch and not arch.startswith(("gfx908", "gfx90a", "gfx94", "gfx95", "gfx11", "gfx12")):
        return False
    return torch.cuda.is_bf16_supported(including_emulation=False)


@lru_cache(maxsize=16)
def _probe(spec):
    """每个训练进程按设备、构建和模型结构缓存验收结果，包括失败。"""
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "training.haojie.backends.hip_probe", spec],
            cwd=Path(__file__).resolve().parents[3],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return "HIP Graph 验证超过 90 秒"
    except OSError as error:
        return f"无法启动 HIP Graph 验证进程：{error}"
    # 回放或退出时的异步设备故障可能导致进程在打印成功后崩溃。
    if result.returncode:
        lines = result.stderr.strip().splitlines()
        detail = f"：{lines[-1][:240]}" if lines else ""
        return f"HIP Graph 验证进程退出码 {result.returncode}{detail}"
    if "HIP_GRAPH_OK" not in result.stdout.splitlines():
        return "HIP Graph 验证进程缺少成功标记"
    return None


def graph_policy(torch, device, config):
    if os.environ.get("HAOJIE_HIP_GRAPH") == "0" or os.environ.get("HAOJIE_CUDA_GRAPH") == "0":
        return dict(graph_mode="eager", graph_probe="disabled")
    if config is None:
        return dict(graph_mode="eager", graph_probe="unverified")
    index = device.index if device.index is not None else torch.cuda.current_device()
    spec = json.dumps(dict(
        index=index, torch=str(torch.__version__), hip=torch.version.hip, model=asdict(config),
    ), sort_keys=True)
    reason = _probe(spec)
    if reason:
        return dict(graph_mode="eager", graph_probe="failed", graph_fallback=reason)
    return dict(graph_mode="hip-graph", graph_probe="passed")
