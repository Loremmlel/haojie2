"""控制台和基准共用的驱动读数校验。缺测不补零，也不连带丢弃其他传感器。"""

import math


def add_reading(sample, key, raw, divisor=1):
    try:
        value = float(raw) / divisor
    except (ValueError, TypeError, OverflowError):
        return
    if not math.isfinite(value) or value < 0:
        return
    if key in ("gpu", "vram_busy", "vram_bandwidth") and value > 100:
        return
    sample[key] = value
