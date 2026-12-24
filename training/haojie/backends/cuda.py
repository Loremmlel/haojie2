"""NVIDIA CUDA 的图回放与旧版 cuBLAS 工作区。控制台导入时不初始化设备。"""

import os
import subprocess

NAME = "cuda"


def sample_gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, timeout=3, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    gpu, used = map(float, result.stdout.strip().split(","))
    return dict(gpu=gpu, vram=used / 1024)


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


class WorkspacePool:
    """2.12～2.14 每条捕获流独占一个池，删除图后抢先恢复同一工作区地址。"""

    def __init__(self, torch, device, stream):
        self.torch, self.device, self.stream = torch, device, stream
        # 预热张量也要在捕获流分配，不能抢占主流尚未消费完的权重地址。
        with torch.cuda.device(device), torch.cuda.stream(stream):
            self.pool = torch.cuda.MemPool()
            self.buffers = [torch.zeros((16, 16), device=device, dtype=torch.bfloat16)
                            for _ in range(3)]
        self.prime()

    def prime(self):
        torch = self.torch
        with (
            torch.inference_mode(),
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
            torch.cuda.use_mem_pool(self.pool),
        ):
            a, b, out = self.buffers
            torch.mm(a, b, out=out)
