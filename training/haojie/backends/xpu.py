"""Intel XPU 的精度能力检查。控制台加载模块时不初始化设备。"""

NAME = "xpu"


def supports_bf16(torch):
    return torch.xpu.is_bf16_supported(including_emulation=False)


def sample_gpu():
    """仅在独立监控线程或进程读取。核显可能仅提供利用率和功耗。"""
    import torch

    result = {}
    for key, sensor, scale in (
        ("gpu", "utilization", 1),
        ("gpu_watts", "power_draw", 1),
        ("vram", "device_memory_used", 1024**3),
    ):
        try:
            value = getattr(torch.xpu, sensor)()
        except (ImportError, AttributeError, OSError, RuntimeError):
            continue
        if value >= 0:
            result[key] = value / scale
    return result
