"""单进程原生线程池桥；神经请求借用 Rust 连续数组，记录转为 Python 所有。"""

import ctypes as C
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import cached_property
import json
import threading
import math
import weakref

import numpy as np

from .native import library


@dataclass
class Request:
    op: str
    context: object
    arrays: tuple


def search_values(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def rng_transport(state, to_native):
    def convert(v):
        if to_native:
            return [v & ((1 << 64) - 1), v >> 64]
        return (v[1] << 64) | v[0] if isinstance(v, list) else int(v)

    return {**state, "state": {k: convert(v) for k, v in state["state"].items()}}


class ArrayView(C.Structure):
    _fields_ = [
        ("data", C.POINTER(C.c_float)),
        ("length", C.c_size_t),
        ("ndim", C.c_size_t),
        ("shape", C.c_size_t * 3),
    ]

    def array(self, copy_array=False):
        shape = tuple(self.shape[: self.ndim])
        value = (
            np.frombuffer(
                (C.c_float * self.length).from_address(C.addressof(self.data.contents)),
                dtype=np.float32,
            )
            if self.length
            else np.empty(0, np.float32)
        )
        value = value.reshape(shape)
        if copy_array:
            return value.copy()
        # 借用视图只读使用；PyTorch 的 from_numpy 不支持 NumPy 只读标记。
        return value


class RequestView(C.Structure):
    _fields_ = [
        ("id", C.c_uint64),
        ("lane", C.c_uint64),
        ("game_id", C.c_uint64),
        ("step", C.c_uint64),
        ("context", C.c_uint64),
        ("model", C.c_int64),
        ("kind", C.c_uint32),
        ("array_count", C.c_uint32),
        ("key", C.c_void_p),
        ("key_len", C.c_size_t),
        ("arrays", ArrayView * 4),
    ]


class ReplyView(C.Structure):
    _fields_ = [
        ("id", C.c_uint64),
        ("data", C.POINTER(C.c_uint16)),
        ("length", C.c_size_t),
        ("version", C.c_int64),
    ]


class BatchView(C.Structure):
    _fields_ = [
        ("request", RequestView),
        ("token", C.c_uint64 * 2),
        ("retained", C.POINTER(C.c_uint64 * 2)),
        ("retained_len", C.c_size_t),
    ]


class Buffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("len", C.c_size_t)]


class PackedInputs:
    """双锁页缓冲交替拼批，复制流完成后才允许复用主机内存。"""

    def __init__(self, device):
        import torch

        self.device = device
        self.stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.host = [None, None]
        self.events = [None, None]
        self.slot = 0

    def pack(self, requests):
        import torch

        b = len(requests)
        op = requests[0].op
        n = max(len(r.arrays[0]) for r in requests)
        if self.stream is not None:
            n = (n + 7) // 8 * 8
        m = w = 0
        bf, mask, ids = torch.bfloat16, torch.bool, torch.int64
        if op == "decode":
            w = max(r.arrays[0].shape[1] for r in requests)
            layout = [(bf, (b, n, w)), (mask, (b, n)), (ids, (b, n, 3))]
        elif op == "value":
            w = 49
            layout = [
                (bf, (b, n, w)),
                (mask, (b, n)),
                (ids, (b, n, 2)),
                (bf, (b, n, 3, 4)),
            ]
        else:
            m = max(len(r.arrays[1]) for r in requests)
            layout = [
                (bf, (b, n, 128)),
                (mask, (b, n)),
                (bf, (b, m, 128)),
                (mask, (b, m)),
                (ids, (b, m)),
                (ids, (b, n, 2)),
                (ids, (b, m, 2)),
                (bf, (b, n, n, 8)),
            ]
        spans = []
        size = 0
        for dtype, shape in layout:
            offset = (size + 7) // 8 * 8
            size = offset + math.prod(shape) * dtype.itemsize
            spans.append((offset, size, dtype, shape))
        slot = self.slot
        self.slot ^= 1
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        host = self.host[slot]
        if host is None or host.numel() < size:
            host = self.host[slot] = torch.empty(
                size, dtype=torch.uint8, pin_memory=self.stream is not None
            )
        host = host[:size].zero_()
        buffers = (Buffer * len(spans))(
            *[
                Buffer(host.data_ptr() + lo, math.prod(shape))
                for lo, _, _, shape in spans
            ]
        )
        indices = (C.c_size_t * b)(*[r._index for r in requests])
        batch = requests[0]._batch()
        pool = batch.pool
        pool.select_requests(batch.slot)
        pool.check(
            pool.lib.hc_pool_pack(
                pool.handle, indices, b, n, m, w, buffers, len(buffers)
            )
        )
        if self.stream is None:
            device = host.clone()
        else:
            compute = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.stream):
                device = host.to(self.device, non_blocking=True)
                event = self.events[slot] or torch.cuda.Event()
                event.record(self.stream)
                self.events[slot] = event
            compute.wait_event(event)
            device.record_stream(compute)
        return tuple(
            device[lo:hi].view(dtype).reshape(shape) for lo, hi, dtype, shape in spans
        )


@dataclass
class PoolRequest(Request):
    id: int
    lane: int
    game_id: int
    step: int
    model: int
    _batch: object
    _index: int
    token: tuple
    retained: tuple

    @cached_property
    def key(self):
        batch = self._batch()
        if batch is None or batch.pool is None:
            raise RuntimeError("请求批次已释放")
        pool = batch.pool
        view = RequestView()
        pool.select_requests(batch.slot)
        pool.check(
            pool.lib.hc_pool_request_view(pool.handle, self._index, C.byref(view))
        )
        return C.string_at(view.key, view.key_len).decode()


class RequestBatch:
    def __init__(self, pool, count):
        self.pool = pool
        self.slot = pool.request_slot
        self.requests = []
        views = (BatchView * count)()
        pool.check(pool.lib.hc_pool_request_views(pool.handle, views, count))
        for index, item in enumerate(views):
            view = item.request
            self.requests.append(
                PoolRequest(
                    ("encode", "decode", "value")[view.kind],
                    view.context,
                    tuple(a.array() for a in view.arrays[: view.array_count]),
                    view.id,
                    view.lane,
                    view.game_id,
                    view.step,
                    view.model,
                    weakref.ref(self),
                    index,
                    tuple(item.token),
                    tuple(tuple(item.retained[i]) for i in range(item.retained_len)),
                )
            )

    def reply(self, outputs, versions):
        self.pool.select_requests(self.slot)
        if len(outputs) != len(self.requests) or len(versions) != len(outputs):
            raise ValueError("神经回复数量与请求不一致")
        buffers = [
            np.ascontiguousarray(value, dtype=np.uint16).reshape(-1)
            for value in outputs
        ]
        views = (ReplyView * len(buffers))(
            *[
                ReplyView(
                    request.id,
                    value.ctypes.data_as(C.POINTER(C.c_uint16)),
                    value.size,
                    version,
                )
                for request, value, version in zip(self.requests, buffers, versions)
            ]
        )
        self.pool.check(
            self.pool.lib.hc_pool_reply(self.pool.handle, views, len(views))
        )

    def close(self):
        if self.pool is not None:
            self.pool.select_requests(self.slot)
            self.pool.check(self.pool.lib.hc_pool_release_requests(self.pool.handle))
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except RuntimeError as cleanup_error:
            if exc is None:
                raise
            if str(cleanup_error) != str(exc):
                exc.add_note(f"释放原生请求时: {cleanup_error}")


class NativePool:
    def __init__(self, config, audit=False, *, lazy_value=False, record_window=1):
        self.lib = library()
        self.lock = threading.Lock()
        signatures = {
            "new": ([C.c_char_p, C.c_size_t], C.c_void_p),
            "control": ([C.c_void_p, C.c_char_p, C.c_size_t], C.c_void_p),
            "response_len": ([C.c_void_p], C.c_size_t),
            "take_requests": ([C.c_void_p, C.c_size_t, C.c_uint64], C.c_size_t),
            "take_wave": ([C.c_void_p, C.c_size_t, C.c_uint64, C.c_int64], C.c_size_t),
            "request_count": ([C.c_void_p], C.c_size_t),
            "prefetch_wave": ([C.c_void_p, C.c_size_t, C.c_int64], C.c_size_t),
            "select_requests": ([C.c_void_p, C.c_size_t], C.c_int32),
            "request_view": (
                [C.c_void_p, C.c_size_t, C.POINTER(RequestView)],
                C.c_int32,
            ),
            "request_views": (
                [C.c_void_p, C.POINTER(BatchView), C.c_size_t],
                C.c_int32,
            ),
            "pack": (
                [
                    C.c_void_p,
                    C.POINTER(C.c_size_t),
                    C.c_size_t,
                    C.c_size_t,
                    C.c_size_t,
                    C.c_size_t,
                    C.POINTER(Buffer),
                    C.c_size_t,
                ],
                C.c_int32,
            ),
            "reply": ([C.c_void_p, C.POINTER(ReplyView), C.c_size_t], C.c_int32),
            "release_requests": ([C.c_void_p], C.c_int32),
            "take_records": ([C.c_void_p, C.c_size_t, C.c_uint64], C.c_size_t),
            "records_meta": ([C.c_void_p], C.c_void_p),
            "records_len": ([C.c_void_p], C.c_size_t),
            "record_array": ([C.c_void_p, C.c_size_t, C.POINTER(ArrayView)], C.c_int32),
            "ack_records": ([C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t], C.c_int32),
            "release_records": ([C.c_void_p], None),
            "wake": ([C.c_void_p], None),
            "close": ([C.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.lib, "hc_pool_" + name)
            function.argtypes, function.restype = args, result
        values = asdict(config) if not isinstance(config, dict) else dict(config)
        values.update(audit=audit, lazy_value=lazy_value, record_window=record_window)
        data = json.dumps(values, separators=(",", ":")).encode()
        self.handle = self.lib.hc_pool_new(data, len(data))
        self.request_slot = 0
        if not self.handle:
            raise RuntimeError("原生线程池初始化失败")
        if values.get("turn_pairs") or values.get("trajectory_fraction"):
            try:
                actual = self.status()
                expected = dict(
                    turn_pairs=values["turn_pairs"],
                    turn_screen=values.get("turn_screen", 0),
                    turn_candidates=values.get("turn_candidates", 4),
                    trajectory_fraction=values.get("trajectory_fraction", 0),
                )
                if values.get("prefix_pair_fraction"):
                    expected["prefix_pair_fraction"] = values["prefix_pair_fraction"]
                if any(actual.get(name) != wanted for name, wanted in expected.items()):
                    raise RuntimeError(
                        "本机原生库未启用指定跨回合搜索设置，请重新构建训练库"
                    )
            except BaseException:
                self.close()
                raise

    def control(self, op, **args):
        data = json.dumps(
            {"op": op, **args}, separators=(",", ":"), ensure_ascii=False
        ).encode()
        with self.lock:
            pointer = self.lib.hc_pool_control(self.handle, data, len(data))
            result = json.loads(
                C.string_at(pointer, self.lib.hc_pool_response_len(self.handle))
            )
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])
        return result

    def check(self, result):
        if result != 1:
            status = self.control("status")
            raise RuntimeError(f"原生线程池操作失败: {status}")

    def assign(self, lane, game, restored=None, rng=None):
        # 回放缓冲只属于 Python；不得复制数组或将其送入原生 JSON 控制协议。
        previous = (
            {k: v for k, v in restored.items() if k != "buffer"} if restored else None
        )
        rng = (
            rng
            if rng is not None
            else (previous or {}).get(
                "rng",
                np.random.default_rng(
                    game.get("search_seed", game["seed"] ^ 0xA53113)
                ).bit_generator.state,
            )
        )
        rng = rng_transport(rng, True)
        if previous is not None:
            previous["rng"] = rng
        return self.control("assign", lane=lane, game=game, rng=rng, restored=previous)

    def select_requests(self, slot):
        if self.request_slot != slot:
            self.check(self.lib.hc_pool_select_requests(self.handle, slot))
            self.request_slot = slot

    def take_requests(
        self,
        max_batch=32,
        wait_ms=2,
        profile=None,
        *,
        published=None,
        slot=0,
        prefetch=False,
    ):
        self.select_requests(slot)
        with profile.stage("bridge.request_wait") if profile else nullcontext():
            if prefetch:
                count = self.lib.hc_pool_prefetch_wave(
                    self.handle, max_batch, published
                )
            elif published is None:
                count = self.lib.hc_pool_take_requests(self.handle, max_batch, wait_ms)
            else:
                count = self.lib.hc_pool_take_wave(
                    self.handle, max_batch, wait_ms, published
                )
        if count == C.c_size_t(-1).value:
            self.check(0)
        if not count:
            return None
        with profile.stage("bridge.request_views") if profile else nullcontext():
            return RequestBatch(self, count)

    def take_records(self, max_records=64, wait_ms=0):
        count = self.lib.hc_pool_take_records(self.handle, max_records, wait_ms)
        if count == C.c_size_t(-1).value:
            self.check(0)
        if not count:
            return []
        try:
            records = json.loads(
                C.string_at(
                    self.lib.hc_pool_records_meta(self.handle),
                    self.lib.hc_pool_records_len(self.handle),
                )
            )

            def array(index):
                view = ArrayView()
                self.check(
                    self.lib.hc_pool_record_array(self.handle, index, C.byref(view))
                )
                return view.array(copy_array=True)

            for record in records:
                sample = record.get("sample")
                if sample:
                    sample["bundle"] = tuple(array(i) for i in sample["bundle"])
                    sample["decisions"] = [
                        (array(d["options"]), array(d["target"]), d["weight"])
                        for d in sample["decisions"]
                    ]
                audit = record.get("audit")
                if audit and audit.get("rng_after"):
                    audit["rng_after"] = rng_transport(audit["rng_after"], False)
            return records
        finally:
            self.lib.hc_pool_release_records(self.handle)

    def ack_records(self, lanes):
        if lanes:
            values = (C.c_uint64 * len(lanes))(*lanes)
            self.check(self.lib.hc_pool_ack_records(self.handle, values, len(lanes)))

    def snapshot(self):
        result = self.control("snapshot")
        lanes = result["lanes"] if isinstance(result, dict) else result
        for lane in lanes:
            lane["rng"] = rng_transport(lane["rng"], False)
        return lanes

    def status(self):
        return self.control("status")

    def pause(self):
        return self.control("pause")

    def barrier(self):
        return self.control("barrier")

    def resume(self):
        return self.control("resume")

    def wake(self):
        self.lib.hc_pool_wake(self.handle)

    def close(self):
        if self.handle:
            self.lib.hc_pool_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
