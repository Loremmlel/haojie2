"""单进程原生线程池桥；神经请求借用 Rust 连续数组，记录转为 Python 所有。"""

import ctypes as C
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import threading
import math
import weakref

import numpy as np

from .native import ACTION_FEATURES, ACTION_IDS, check_state_indices, check_option_indices, library


def rng_transport(state, to_native):
    def convert(v):
        if to_native:
            return [v & ((1 << 64) - 1), v >> 64]
        return (v[1] << 64) | v[0]

    return {**state, "state": {k: convert(v) for k, v in state["state"].items()}}


class ArrayView(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("integer", C.c_size_t),
        ("length", C.c_size_t),
        ("ndim", C.c_size_t),
        ("shape", C.c_size_t * 3),
    ]

    def array(self, copy_array=False):
        shape = tuple(self.shape[: self.ndim])
        kind = C.c_int32 if self.integer else C.c_float
        value = (
            np.ctypeslib.as_array((kind * self.length).from_address(self.data))
            if self.length
            else np.empty(0, np.int32 if self.integer else np.float32)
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
        ("arrays", ArrayView * 6),
    ]


class ReplyView(C.Structure):
    _fields_ = [
        ("id", C.c_uint64),
        ("data", C.c_void_p),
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
        n = max(r.sizes[0] for r in requests)
        n = (n + 7) // 8 * 8
        m = 0
        bf, mask, ids = torch.bfloat16, torch.bool, torch.int64
        if op == "decode":
            m = sum(r.sizes[2] for r in requests)
            layout = [
                (bf, (b, n, ACTION_FEATURES)),
                (mask, (b, n)),
                (ids, (b, n, 22)),
                (ids, (m, 4)),
            ]
        else:
            m = (max(r.sizes[1] for r in requests) + 7) // 8 * 8
            layout = [
                (bf, (b, n, 128)),
                (mask, (b, n)),
                (bf, (b, m, 128)),
                (mask, (b, m)),
                (ids, (b, m)),
                (ids, (b, n, 3)),
                (ids, (b, m, 3)),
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
        if self.events[slot] is not None and not self.events[slot].query():
            self.events[slot].synchronize()
        host = self.host[slot]
        if host is None or host.numel() < size:
            host = self.host[slot] = torch.zeros(
                size, dtype=torch.uint8, pin_memory=self.stream is not None
            )
        host = host[:size]
        buffers = (Buffer * len(spans))(
            *[
                Buffer(host.data_ptr() + lo, math.prod(shape))
                for lo, _, _, shape in spans
            ]
        )
        indices = (C.c_size_t * b)(*[r._index for r in requests])
        batch = requests[0]._batch()
        if (
            batch is None
            or batch.pool is None
            or any(r._batch() is not batch for r in requests)
        ):
            raise ValueError("拼批请求必须来自同一个存活的借用槽")
        pool = batch.pool
        pool.check(
            pool.lib.hc_pool_pack(
                pool.handle, batch.slot, indices, b, n, m, buffers, len(buffers)
            )
        )
        if op != "decode":
            def integers(index):
                lo, hi, dtype, shape = spans[index]
                return host[lo:hi].view(dtype).view(shape).numpy()

            check_state_indices(integers(4), integers(5), integers(6), [r.sizes[0] for r in requests])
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

    def pack_decode_packed(self, requests, bases, *, bounds=None):
        import torch

        b = len(requests)
        sizes = [r.sizes[0] for r in requests]
        total_opts = sum(sizes)
        total_paths = sum(r.sizes[2] for r in requests)
        layout = (
            (torch.bfloat16, (total_opts, ACTION_FEATURES)),
            (torch.int64, (total_opts, 22)),
            (torch.int64, (total_paths, 4)),
            (torch.int64, (total_opts,)),
        )
        spans = []
        size = 0
        for dtype, shape in layout:
            offset = (size + 7) // 8 * 8
            size = offset + math.prod(shape) * dtype.itemsize
            spans.append((offset, size, dtype, shape))
        slot = self.slot
        self.slot ^= 1
        if self.events[slot] is not None and not self.events[slot].query():
            self.events[slot].synchronize()
        host = self.host[slot]
        if host is None or host.numel() < size:
            host = self.host[slot] = torch.zeros(
                size, dtype=torch.uint8, pin_memory=self.stream is not None
            )
        host = host[:size]
        buffers = (Buffer * 3)(
            Buffer(host.data_ptr() + spans[0][0], total_opts * ACTION_FEATURES),
            Buffer(host.data_ptr() + spans[1][0], total_opts * 22),
            Buffer(host.data_ptr() + spans[2][0], total_paths * 4),
        )
        indices = (C.c_size_t * b)(*[r._index for r in requests])
        batch = requests[0]._batch()
        if batch is None or batch.pool is None or any(r._batch() is not batch for r in requests):
            raise ValueError("拼批请求必须来自同一个存活的借用槽")
        pool = batch.pool
        pool.check(
            pool.lib.hc_pool_pack(
                pool.handle, batch.slot, indices, b, total_opts, total_paths, buffers, 3
            )
        )
        # 将每条选项的上下文表基准偏移直接写入同一锁页缓冲，与选项特征一次完成 H2D。
        lo, hi, _, _ = spans[3]
        base_out = host[lo:hi].view(torch.int64).numpy()
        if bounds is not None:
            lo, hi, _, _ = spans[1]
            ids = host[lo:hi].view(torch.int64).view(total_opts, ACTION_IDS).numpy()
            lo, hi, _, _ = spans[2]
            paths = host[lo:hi].view(torch.int64).view(total_paths, 4).numpy()
            if paths.size and (paths[:, 0].min() < 0 or paths[:, 0].max() >= total_opts):
                raise ValueError("紧凑路径所属候选索引越界")
        off = 0
        for i, (base, sz) in enumerate(zip(bases, sizes, strict=True)):
            end = off + sz
            if bounds is not None:
                check_option_indices(ids[off:end], *bounds[i])
            base_out[off:end] = base
            off = end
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


@dataclass(slots=True)
class PoolRequest:
    op: str
    context: int
    sizes: tuple
    id: int
    lane: int
    game_id: int
    step: int
    model: int
    _batch: object
    _index: int
    token: tuple
    retained: tuple

    _arrays: tuple | None = None

    def batch(self):
        batch = self._batch()
        if batch is None or batch.pool is None:
            raise RuntimeError("请求批次已释放")
        return batch

    @property
    def arrays(self):
        batch = self.batch()
        if self._arrays is None:
            view = batch.views[self._index].request
            self._arrays = tuple(a.array() for a in view.arrays[: view.array_count])
        return self._arrays


_OP_NAMES = ("encode", "decode", "value")


class RequestBatch:
    def __init__(self, pool, slot, count):
        self.pool = pool
        self.slot = slot
        self.replied = False
        self.requests = []
        views = pool._batch_views[slot]
        if views is None or len(views) < count:
            views = pool._batch_views[slot] = (BatchView * max(count, 64))()
        self.views = views
        pool.check(pool.lib.hc_pool_request_views(pool.handle, slot, views, count))
        batch_ref = weakref.ref(self)
        append = self.requests.append
        for index in range(count):
            item = views[index]
            view = item.request
            rlen = item.retained_len
            retained = (
                tuple((item.retained[j][0], item.retained[j][1]) for j in range(rlen))
                if rlen
                else ()
            )
            append(
                PoolRequest(
                    _OP_NAMES[view.kind],
                    view.context,
                    (
                        view.arrays[0].shape[0],
                        view.arrays[1].shape[0],
                        view.arrays[2].shape[0],
                    ),
                    view.id,
                    view.lane,
                    view.game_id,
                    view.step,
                    view.model,
                    batch_ref,
                    index,
                    (item.token[0], item.token[1]),
                    retained,
                )
            )

    def reply(self, outputs, versions):
        if len(outputs) != len(self.requests) or len(versions) != len(outputs):
            raise ValueError("神经回复数量与请求不一致")
        buffers = [
            np.ascontiguousarray(value, dtype=np.float32).reshape(-1)
            for value in outputs
        ]
        count = len(buffers)
        views = self.pool._reply_views[self.slot]
        if views is None or len(views) < count:
            views = self.pool._reply_views[self.slot] = (ReplyView * max(count, 64))()
        for idx, (request, value, version) in enumerate(
            zip(self.requests, buffers, versions)
        ):
            row = views[idx]
            row.id = request.id
            row.data = value.ctypes.data
            row.length = value.size
            row.version = version
        self.pool.check(
            self.pool.lib.hc_pool_reply(self.pool.handle, self.slot, views, count)
        )
        self.replied = True

    def reply_flat(self, pointers, lengths, versions, keep_alive=()):
        count = len(self.requests)
        if len(pointers) != count or len(lengths) != count or len(versions) != count:
            raise ValueError("神经回复数量与请求不一致")
        views = self.pool._reply_views[self.slot]
        if views is None or len(views) < count:
            views = self.pool._reply_views[self.slot] = (ReplyView * max(count, 64))()
        for idx, request in enumerate(self.requests):
            row = views[idx]
            row.id = request.id
            row.data = pointers[idx]
            row.length = lengths[idx]
            row.version = versions[idx]
        # keep_alive 确保底层锁页数组与缓存数组在同步复制回 Rust 期间保持存活。
        _ = keep_alive
        self.pool.check(
            self.pool.lib.hc_pool_reply(self.pool.handle, self.slot, views, count)
        )
        self.replied = True

    def close(self):
        if self.pool is not None:
            self.pool.check(
                self.pool.lib.hc_pool_release_requests(self.pool.handle, self.slot)
            )
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None and not self.replied:
            # 失败批次没有可提交的结果。保留原生借用直至池关闭，避免释放失败覆盖首错。
            self.pool = None
            return
        try:
            self.close()
        except RuntimeError as cleanup_error:
            if exc is None:
                raise
            if str(cleanup_error) != str(exc):
                exc.add_note(f"释放原生请求时: {cleanup_error}")


class NativePool:
    def __init__(self, config, audit=False, *, record_window=1):
        self.lib = library()
        self.lock = threading.Lock()
        self._batch_views = [None, None]
        self._reply_views = [None, None]
        signatures = {
            "new": ([C.c_char_p, C.c_size_t], C.c_void_p),
            "control": ([C.c_void_p, C.c_char_p, C.c_size_t], C.c_void_p),
            "response_len": ([C.c_void_p], C.c_size_t),
            "take_slot": (
                [C.c_void_p, C.c_size_t, C.c_size_t, C.c_uint64, C.c_int64, C.c_uint32],
                C.c_size_t,
            ),
            "request_views": (
                [C.c_void_p, C.c_size_t, C.POINTER(BatchView), C.c_size_t],
                C.c_int32,
            ),
            "pack": (
                [
                    C.c_void_p,
                    C.c_size_t,
                    C.POINTER(C.c_size_t),
                    C.c_size_t,
                    C.c_size_t,
                    C.c_size_t,
                    C.POINTER(Buffer),
                    C.c_size_t,
                ],
                C.c_int32,
            ),
            "reply": (
                [C.c_void_p, C.c_size_t, C.POINTER(ReplyView), C.c_size_t],
                C.c_int32,
            ),
            "release_requests": ([C.c_void_p, C.c_size_t], C.c_int32),
            "take_records": ([C.c_void_p, C.c_size_t, C.c_uint64], C.c_size_t),
            "records_meta": ([C.c_void_p], C.c_void_p),
            "records_len": ([C.c_void_p], C.c_size_t),
            "record_array": ([C.c_void_p, C.c_size_t, C.POINTER(ArrayView)], C.c_int32),
            "ack_records": ([C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t], C.c_int32),
            "release_records": ([C.c_void_p], None),
            "wake_records": ([C.c_void_p], None),
            "wake": ([C.c_void_p], None),
            "close": ([C.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.lib, "hc_pool_" + name)
            function.argtypes, function.restype = args, result
        values = asdict(config) if not isinstance(config, dict) else dict(config)
        values.update(audit=audit, record_window=record_window)
        data = json.dumps(values, separators=(",", ":")).encode()
        self.handle = self.lib.hc_pool_new(data, len(data))
        if not self.handle:
            raise RuntimeError("原生线程池初始化失败")

    def control(self, op, **args):
        data = json.dumps(
            {"op": op, **args}, separators=(",", ":"), ensure_ascii=False
        ).encode()
        with self.lock:
            pointer = self.lib.hc_pool_control(self.handle, data, len(data))
            if not pointer:
                raise RuntimeError("原生池控制未返回结果")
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

    def assign(self, lane, game, restored=None, rng=None, *, opening=None):
        # 回放缓冲只属于 Python；不得复制数组或将其送入原生 JSON 控制协议。
        previous = (
            {k: v for k, v in restored.items() if k != "buffer"} if restored else None
        )
        rng = (
            rng
            if rng is not None
            else (previous or {}).get(
                "rng",
                np.random.default_rng(game["seed"] ^ 0xA53113).bit_generator.state,
            )
        )
        rng = rng_transport(rng, True)
        if previous is not None:
            previous["rng"] = rng
        return self.control("assign", lane=lane, game=game, rng=rng, restored=previous, opening=opening)

    def take_requests(
        self,
        max_batch=32,
        wait_ms=2,
        profile=None,
        *,
        published=None,
        slot=0,
        prefetch=False,
        drain=False,
    ):
        with profile.stage("bridge.request_wait") if profile else nullcontext():
            count = self.lib.hc_pool_take_slot(
                self.handle,
                slot,
                max_batch,
                wait_ms,
                -1 if published is None else published,
                2 if drain else 1 if prefetch else 0,
            )
        if count == C.c_size_t(-1).value:
            self.check(0)
        if not count:
            return None
        with profile.stage("bridge.request_views") if profile else nullcontext():
            return RequestBatch(self, slot, count)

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
                for field in ("sample", "comparison"):
                    sample = record.get(field)
                    if not sample:
                        continue
                    sample["bundle"] = tuple(array(i) for i in sample["bundle"])
                    sample["decisions"] = [
                        (
                            tuple(array(i) for i in d["options"]),
                            array(d["target"]),
                            d["weight"],
                        )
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
        lanes = self.control("snapshot")["lanes"]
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

    def wake_records(self):
        self.lib.hc_pool_wake_records(self.handle)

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
