"""Rust 规则库的进程内桥；热路径张量通过连续内存传输。"""

import ctypes
import json
import os
from pathlib import Path

import numpy as np

from .features import (
    POLICY_WIDTH, ENTITY_WIDTH, STATE_WIDTH, ACTION_FEATURES, ACTION_IDS, RELATION_WIDTH,
    check_kind_table,
)

_library = None


def library():
    global _library
    if _library is None:
        root = Path(__file__).resolve().parents[2]
        name = "haojie_native.dll" if os.name == "nt" else "libhaojie_native.so"
        path = Path(
            os.environ.get(
                "HAOJIE_ENGINE", root / "artifacts/native-target/release" / name
            )
        )
        lib = ctypes.CDLL(str(path))
        lib.hc_new.argtypes = [ctypes.c_uint32]
        lib.hc_new.restype = ctypes.c_void_p
        lib.hc_call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.hc_call.restype = ctypes.c_void_p
        lib.hc_length.argtypes = [ctypes.c_void_p]
        lib.hc_length.restype = ctypes.c_size_t
        lib.hc_tensor.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.hc_tensor.restype = ctypes.c_size_t
        lib.hc_close.argtypes = [ctypes.c_void_p]
        lib.hc_close.restype = None
        # 只在接入规则库时校验一次。尚未验证的句柄不进入进程缓存。
        with Environment(1, _lib=lib) as env:
            check_kind_table(env.call("kind-table"))
        _library = lib
    return _library


class Environment:
    def __init__(self, seed, *, _lib=None):
        self.lib = library() if _lib is None else _lib
        self.handle = self.lib.hc_new(seed)
        if not self.handle:
            raise RuntimeError("Rust 环境初始化失败")

    def call(self, op, **args):
        data = json.dumps(
            {"op": op, **args}, separators=(",", ":"), ensure_ascii=False
        ).encode()
        pointer = self.lib.hc_call(self.handle, data, len(data))
        if not pointer:
            raise RuntimeError("原生环境未返回控制结果")
        value = json.loads(ctypes.string_at(pointer, self.lib.hc_length(self.handle)))
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(value["error"])
        return value

    def tensor(self, count):
        data = np.empty(count, np.float32)
        actual = self.lib.hc_tensor(self.handle, data.ctypes.data, data.size)
        if actual != data.size:
            raise RuntimeError(f"原生张量长度不符，预期 {data.size}，实际 {actual}")
        return data

    def encode(self, position=0):
        info = self.call("encode", id=position)
        data = self.tensor(info["floats"])
        n, m = info["entities"], info["records"]
        first = n * STATE_WIDTH
        second = first + m * STATE_WIDTH
        third = second + m
        geom = third + n * n * RELATION_WIDTH
        return info, (
            data[:first].reshape(n, STATE_WIDTH),
            data[first:second].reshape(m, STATE_WIDTH),
            data[second:third].view(np.int32),
            data[third:geom].reshape(n, n, RELATION_WIDTH),
            data[geom : geom + n * 3].view(np.int32).reshape(n, 3),
            data[geom + n * 3 :].view(np.int32).reshape(m, 3),
        )

    def decode(self, position, prefix=0):
        front = self.call("decode", id=position, prefix=prefix)
        if front["leaf"]:
            return front, None
        n = front["count"]
        data = self.tensor(front["floats"])
        i, j = n * ACTION_FEATURES, n * (ACTION_FEATURES + ACTION_IDS)
        return front, (
            data[:i].reshape(n, ACTION_FEATURES),
            data[i:j].view(np.int32).reshape(n, ACTION_IDS),
            data[j:].view(np.int32).reshape(-1, 4),
        )

    def close(self):
        if self.handle:
            self.lib.hc_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FrozenHead:
    """原生只读权重按版本持有。已交给线程池的上下文拥有独立 Arc。"""

    def __init__(self, version, weights):
        lib = self.lib = library()
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        lib.hc_head_new.argtypes = [ctypes.c_int64, ptr, size]
        lib.hc_head_new.restype = ptr
        lib.hc_head_close.argtypes = [ptr]
        lib.hc_head_close.restype = None
        lib.hc_head_score.argtypes = [
            ptr,
            ptr,
            size,
            size,
            ptr,
            ptr,
            size,
            ptr,
            size,
            ptr,
        ]
        raw = np.ascontiguousarray(weights, dtype=np.float32)
        self.handle = lib.hc_head_new(version, raw.ctypes.data, raw.size)
        if not self.handle:
            raise ValueError("v9 冻结策略头无效")
        self.version = version

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.hc_head_close(self.handle)

    def score(self, entities, records, options):
        table = np.ascontiguousarray(np.concatenate((entities.ravel(), records.ravel())), np.float32)
        a, ids, paths = (
            np.ascontiguousarray(x, dtype)
            for x, dtype in zip(options, (np.float32, np.int32, np.int32), strict=True)
        )
        if (
            entities.shape != (len(entities), ENTITY_WIDTH)
            or records.shape != (len(records), POLICY_WIDTH)
            or a.shape != (len(a), ACTION_FEATURES)
            or ids.shape != (len(a), ACTION_IDS)
            or paths.shape != (len(paths), 4)
        ):
            raise ValueError("策略张量形状无效")
        out = np.empty(len(a), np.float32)
        if not self.lib.hc_head_score(
            self.handle,
            table.ctypes.data,
            len(entities),
            len(records),
            a.ctypes.data,
            ids.ctypes.data,
            len(a),
            paths.ctypes.data,
            paths.size,
            out.ctypes.data,
        ):
            raise ValueError("策略候选无效")
        return out
