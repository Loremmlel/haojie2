"""PyTorch 的设备选择和运行策略。HIP 版沿用 torch.cuda 的设备、流和随机状态接口。"""

import os
import re

import torch

from ..runtime.memory_guard import cuda_fault


def torch_version():
    match = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    version = tuple(map(int, match.groups())) if match else ()
    if version < (2, 12):
        raise RuntimeError(f"需要 PyTorch 2.12 或更高版本，当前为 {torch.__version__}")
    return version


def accelerator(device_type="cuda"):
    # 以实际加载的 PyTorch 构建为准，显卡型号与硬件预设只决定资源分配。
    if device_type == "xpu":
        from . import xpu as driver
    elif torch.version.hip:
        from . import rocm as driver
    else:
        from . import cuda as driver
    requested = os.environ.get("HAOJIE_BACKEND", "auto").lower()
    if requested not in ("auto", driver.NAME):
        raise RuntimeError(
            f"指定后端 {requested} 与当前 PyTorch 构建不匹配（{torch.__version__}），"
            "请使用对应的 GPU 镜像或选择 auto"
        )
    return driver


def device_for_bf16(name):
    torch_version()
    device = torch.device(name)
    if device.type in ("cuda", "xpu"):
        driver = accelerator(device.type)
        api = getattr(torch, device.type, None)
        if api is None or not api.is_available():
            raise RuntimeError(f"{driver.NAME.upper()} 设备不可用，CPU 验收可选择 --device cpu")
        with api.device(device):
            if device.type == "xpu":
                # 部分核显能执行 BF16，但驱动没有报告原生转换指令。只接受实际 BF16 运算。
                if not api.is_bf16_supported():
                    raise RuntimeError("当前 Intel XPU 无法执行 BF16")
                _check_product(device)
            elif not driver.supports_bf16(torch):
                raise RuntimeError("训练与推理要求硬件原生 BF16")
    elif device.type != "cpu":
        raise ValueError(f"不支持的训练设备 {name}")
    return device


def runtime_info(device, config=None):
    info = dict(backend="cpu", torch_version=str(torch.__version__), graph_mode="eager")
    if device.type in ("cuda", "xpu"):
        driver = accelerator(device.type)
        version = torch_version()
        info["backend"] = driver.NAME
        if driver.NAME == "xpu":
            info["bf16_mode"] = "native" if driver.supports_bf16(torch) else "compatible"
        elif driver.NAME == "rocm":
            info.update(hip_version=torch.version.hip, **driver.graph_policy(torch, device, config))
        elif os.environ.get("HAOJIE_CUDA_GRAPH") != "0":
            info["graph_mode"] = driver.graph_mode(torch, version)
    return info


def graph_mode(device, config=None):
    return runtime_info(device, config)["graph_mode"]


def graph_fallback_reason(mode, device, error, stream):
    """设备故障沿用原有保护。图接口不兼容时，确认捕获结束和同步成功后才允许重算。"""
    if mode != "hip-graph" or cuda_fault(error):
        return None
    message = str(error).lower()
    if "device-side assert" in message or not (
        isinstance(error, (NotImplementedError, torch.cuda.OutOfMemoryError))
        or "graph" in message or "captur" in message
    ):
        return None
    if stream is not None:
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                return None
    torch.cuda.synchronize(device)
    return f"HIP Graph 执行失败：{str(error)[:240]}"


class WorkspacePool:
    """2.12～2.14 每条捕获流独占一个池，删除图后抢先恢复同一工作区地址。"""

    def __init__(self, device, stream):
        self.device, self.stream = device, stream
        if torch.cuda.get_allocator_backend() != "native":
            raise RuntimeError("旧版图回放保护需要 PyTorch 原生显存分配器")
        # 预热张量也要在捕获流分配，不能抢占主流尚未消费完的权重地址。
        with torch.cuda.device(device), torch.cuda.stream(stream):
            self.pool = torch.cuda.MemPool()
            shape = (2, 64, 64) if torch.version.hip else (16, 16)
            self.buffers = [torch.zeros(shape, device=device, dtype=torch.bfloat16)
                            for _ in range(3)]
        self.prime()

    def prime(self):
        with (
            torch.inference_mode(),
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
            torch.cuda.use_mem_pool(self.pool),
        ):
            a, b, out = self.buffers
            if torch.version.hip:
                # HIP 的 BLAS 和 BLASLt 工作区分开缓存，覆盖批量乘与带偏置的线性层。
                torch.bmm(a, b, out=out)
                torch.addmm(a[0, 0], a[0], b[0], out=out[0])
            else:
                torch.mm(a, b, out=out)


def _check_product(device):
    x = torch.ones((32, 32), device=device, dtype=torch.bfloat16)
    product = x @ x
    torch.get_device_module(device).synchronize(device)
    if product.dtype != torch.bfloat16 or not (product == 32).all().item():
        raise RuntimeError("BF16 矩阵乘法结果异常")


def check_device(name="cuda"):
    if name == "tpu":
        from .jax_tpu import check_device as check_tpu

        return check_tpu()
    device = device_for_bf16(name)
    if device.type == "cuda":
        _check_product(device)
