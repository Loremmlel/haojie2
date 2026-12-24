"""AMD ROCm 策略。PyTorch 用 HIP 实现同一套设备执行接口。"""

import json
from pathlib import Path
import subprocess

NAME = "rocm"


def sample_gpu():
    # 单卡容器优先从内核直接读数，避免每个采样周期启动管理工具。
    cards = list(Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent"))
    if len(cards) == 1:
        used = cards[0].with_name("mem_info_vram_used")
        return dict(gpu=float(cards[0].read_text()), vram=int(used.read_text()) / 1024**3)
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


def graph_mode(torch, version):
    # HIP 使用独立的 BLAS 工作区管理。保留异步流与锁页传输，暂不共用 NVIDIA 捕获路径。
    return "eager"
