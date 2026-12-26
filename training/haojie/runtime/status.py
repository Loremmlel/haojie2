"""训练台与评测共用的状态读取。仅接受能按严格 JSON 原样发回的对象。"""

import json
import math


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"状态含非有限值 {text}")
    return value


def parse_status(text):
    # parse_constant 处理显式 NaN 和 Infinity，parse_float 同时拦截指数上溢。
    value = json.loads(text, parse_constant=_finite, parse_float=_finite)
    if not isinstance(value, dict):
        raise ValueError("状态应为 JSON 对象")
    return value
