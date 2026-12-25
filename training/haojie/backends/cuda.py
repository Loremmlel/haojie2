"""NVIDIA CUDA 的图回放策略。控制台导入时不初始化设备。"""

import os
import subprocess

from .sensors import add_reading

NAME = "cuda"


def sample_gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,utilization.memory,power.draw",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, timeout=3, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    # utilization.memory 是采样期内显存发生读写的时间比例，不能按峰值带宽解释。
    fields = ("gpu", "vram", "vram_busy", "gpu_watts")
    sample = {}
    for key, value in zip(fields, result.stdout.strip().split(",")):
        add_reading(sample, key, value, 1024 if key == "vram" else 1)
    return sample


def supports_bf16(torch):
    return torch.cuda.is_bf16_supported(including_emulation=False)


def graph_mode(torch, version):
    if os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE") == "1":
        raise ValueError("CUDA Graph 不支持共享工作区，请取消 TORCH_CUBLAS_WORKSPACE_CACHE=1")
    if version >= (2, 15):
        return "cuda-graph"
    if (not hasattr(torch.cuda, "MemPool") or not hasattr(torch.cuda, "use_mem_pool")
            or not hasattr(torch.cuda, "get_allocator_backend")
            or torch.cuda.get_allocator_backend() != "native"):
        return "eager"
    return "cuda-graph-compat"
