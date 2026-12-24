"""PyTorch 的设备选择和运行策略。HIP 版沿用 torch.cuda 的设备、流和随机状态接口。"""

import os
import re

import torch


def torch_version():
    match = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    version = tuple(map(int, match.groups())) if match else ()
    if version < (2, 12):
        raise RuntimeError(f"需要 PyTorch 2.12 或更高版本，当前为 {torch.__version__}")
    return version


def accelerator():
    # 以实际加载的 PyTorch 构建为准，显卡型号与硬件预设只决定资源分配。
    if torch.version.hip:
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
    if device.type == "cuda":
        driver = accelerator()
        if not torch.cuda.is_available():
            raise RuntimeError(f"{driver.NAME.upper()} 设备不可用，CPU 验收可选择 --device cpu")
        with torch.cuda.device(device):
            if not driver.supports_bf16(torch):
                raise RuntimeError("训练与推理要求硬件原生 BF16")
    return device


def runtime_info(device, config=None):
    info = dict(backend="cpu", torch_version=str(torch.__version__), graph_mode="eager")
    if device.type == "cuda":
        driver = accelerator()
        version = torch_version()
        info["backend"] = driver.NAME
        if driver.NAME == "rocm":
            info.update(hip_version=torch.version.hip, **driver.graph_policy(torch, device, config))
        elif os.environ.get("HAOJIE_CUDA_GRAPH") != "0":
            info["graph_mode"] = driver.graph_mode(torch, version)
    return info


def graph_mode(device, config=None):
    return runtime_info(device, config)["graph_mode"]


def check_device():
    device = device_for_bf16("cuda")
    x = torch.ones((32, 32), device=device, dtype=torch.bfloat16)
    product = x @ x
    torch.cuda.synchronize(device)
    if not (product == 32).all().item():
        raise RuntimeError("BF16 矩阵乘法结果异常")
