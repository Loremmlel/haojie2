"""Intel XPU 的精度检查、梯度裁剪和监控。控制台加载模块时不初始化设备。"""

from .sensors import add_reading

NAME = "xpu"


def supports_bf16(torch):
    return torch.xpu.is_bf16_supported(including_emulation=False)


def clip_gradients_(parameters, limit):
    """有监督梯度的学习步按主权重顺序裁剪，返回裁剪前的全局和逐参数范数。"""
    import torch

    # Arc 130T 上 PyTorch 2.14 的 foreach_norm 对部分尺寸会返回错误范数。
    # 逐张量归约仍在设备上完成，统一缩放只提交一次批量操作。
    active = [p for p in parameters if p.grad is not None]
    norms = torch.stack([torch.linalg.vector_norm(p.grad) for p in active])
    total = torch.linalg.vector_norm(norms)
    torch.nn.utils.clip_grads_with_norm_(active, limit, total)
    return total, norms


def sample_gpu():
    """仅在独立监控线程或进程读取。核显可能仅提供利用率和功耗。"""
    import torch

    result = {}
    for key, sensor, scale in (
        ("gpu", "utilization", 1),
        ("gpu_watts", "power_draw", 1),
        ("vram", "device_memory_used", 1024**3),
        # XPU 按传输字节和设备峰值算带宽占比，单独保存，不能混进读写忙碌率。
        ("vram_bandwidth", "memory_usage", 1),
    ):
        try:
            value = getattr(torch.xpu, sensor)()
        except (ImportError, AttributeError, OSError, RuntimeError):
            continue
        add_reading(result, key, value, scale)
    return result
