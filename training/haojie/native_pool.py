"""单进程原生线程池桥；状态批通过锁页缓冲交付，记录转为 Python 所有。"""

import ctypes as C
from contextlib import nullcontext
from dataclasses import asdict
import json
import threading
import math

import numpy as np

from .native import ENTITY_WIDTH, POLICY_WIDTH, RELATION_WIDTH, library
from .runtime.config import SEARCH_VERSION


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

    def array(self):
        shape = tuple(self.shape[: self.ndim])
        kind = C.c_int32 if self.integer else C.c_float
        value = (
            np.ctypeslib.as_array((kind * self.length).from_address(self.data))
            if self.length
            else np.empty(0, np.int32 if self.integer else np.float32)
        )
        return value.reshape(shape).copy()

    def replay_array(self):
        # 独立的只读字节保留到入池拼接。释放原生批次或其他局压缩时不再引用它的内存。
        dtype = (np.float32, np.int32, np.uint16)[self.integer]
        data = C.string_at(self.data, self.length * np.dtype(dtype).itemsize)
        return np.frombuffer(data, dtype).reshape(tuple(self.shape[: self.ndim]))


class BatchDescription(C.Structure):
    _fields_ = [("version", C.c_int64)] + [
        (key, C.c_size_t)
        for key in (
            "n",
            "m",
            "graph_b",
            "graph_n",
            "graph_m",
            "roots",
            "boundaries",
            "entities",
            "records",
            "pairs",
            "links",
        )
    ]


class BatchRow(C.Structure):
    _fields_ = [
        (key, C.c_uint64)
        for key in (
            "lane",
            "game",
            "step",
            "context",
            "entities",
            "records",
            "index",
        )
    ]


class Buffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("len", C.c_size_t)]


class PackedInputs:
    """每槽预分配一段连续内存。槽在 D2H 完成后交还，前一次 H2D 同样已完成。"""

    def __init__(self, device, capacity=64, slots=2, *, borrow_host=False):
        import torch

        self.device = device
        self.pinned = device.type != "cpu"
        self.borrow_host = borrow_host and not self.pinned
        self.host = [
            torch.zeros(capacity * 65536, dtype=torch.uint8, pin_memory=self.pinned)
            for _ in range(slots)
        ]
        self.layout = {}
        self.device_slots = [None] * slots
        self.views = [{} for _ in range(slots)]

    @staticmethod
    def expand(tensors, out=None):
        # 稀疏下标按原批次的 N×N 跨度排列；目标槽宽度 bn >= n 时直接映射写入，免去临时整块拷贝。
        if len(tensors) == 8:
            return tensors
        geometry, index, features = tensors[7:]
        n = geometry.shape[1]
        if out is None:
            out = geometry.new_empty((*geometry.shape[:-1], RELATION_WIDTH))
        bn = out.shape[1]
        if n == bn:
            out[..., :8].copy_(geometry)
            out[..., 8:].zero_()
            if index.numel():
                out.view(-1, RELATION_WIDTH)[:, 8:].index_copy_(0, index, features)
        else:
            out[:, :n, :n, :8].copy_(geometry)
            out[:, :n, :n, 8:].zero_()
            if index.numel():
                nn = n * n
                bi = index // nn
                rem = index - bi * nn
                ri = rem // n
                ci = rem - ri * n
                dst_index = (bi * bn + ri) * bn + ci
                out.view(-1, RELATION_WIDTH)[:, 8:].index_copy_(0, dst_index, features)
        return tensors[:7] + (out,)

    def pack(self, batch, *, compact=False):
        rows, _ = self._pack(batch)
        return rows if compact else self.expand(rows)

    def pack_with_board(self, batch, *, spatial):
        """在同一锁页槽尾部填写前向只读特征，沿用原来的一次 H2D。"""
        rows, board = self._pack(batch, with_board=True, spatial=spatial)
        return self.expand(rows), board

    def _pack(self, batch, *, with_board=False, spatial=True):
        b, d, slot = batch.count, batch.desc, batch.slot
        links = 1 << max(0, d.links - 1).bit_length() if d.links else 0
        key = (b, d.n, d.m, links, with_board)
        pool = batch.owner()
        cached = self.views[slot].get(key)
        if cached is None:
            cached = self._allocate(slot, key)
            if self.pinned or self.borrow_host:
                if len(self.views[slot]) >= 512:
                    self.views[slot].pop(next(iter(self.views[slot])))
                self.views[slot][key] = cached
        host, buffers, device, tensors, source, board = cached
        pool.check(pool.lib.hc_pool_pack(pool.handle, slot, buffers, len(buffers)))
        if source is not None:
            states, ids, mask, features = source
            features.fill(states, ids, mask, spatial=spatial)
        if device is not host:
            device.copy_(host, non_blocking=self.pinned)
        rows = tensors[:8] + (tensors[8][:d.links], tensors[9][:d.links])
        return rows, board

    def _allocate(self, slot, key, *, index_dtype=None):
        import torch

        b, n, m, links, with_board = key
        key = (*key, index_dtype)
        if key not in self.layout:
            bf, mask, ids = torch.bfloat16, torch.bool, index_dtype or torch.long
            layout = (
                (bf, (b, n, 128)),
                (mask, (b, n)),
                (bf, (b, m, 128)),
                (mask, (b, m)),
                (ids, (b, m)),
                (ids, (b, n, 3)),
                (ids, (b, m, 3)),
                (bf, (b, n, n, 8)),
                (ids, (links,)),
                (bf, (links, RELATION_WIDTH - 8)),
            )
            native_count = len(layout)
            if with_board:
                layout += ((mask, (b, n)), (mask, (b, n)), (bf, (b, n, 2)))
            size, spans = 0, []
            for dtype, shape in layout:
                count = math.prod(shape)
                start = (size + 7) // 8 * 8
                size = start + count * dtype.itemsize
                spans.append((start, size, dtype, shape, count))
            self.layout[key] = size, spans, native_count
        size, spans, native_count = self.layout[key]
        if self.host[slot].numel() < size:
            self.views[slot].clear()
            self.host[slot] = torch.zeros(
                size, dtype=torch.uint8, pin_memory=self.pinned
            )
        host = self.host[slot][:size]
        addr = host.data_ptr()
        buffers = (Buffer * native_count)(
            *(Buffer(addr + lo, count) for lo, _, _, _, count in spans[:native_count])
        )
        if self.pinned:
            # 设备缓冲与锁页区共用双波槽的借用期，换大缓冲后旧地址的视图一并失效。
            buf = self.device_slots[slot]
            if buf is None or buf.numel() < size:
                buf = self.device_slots[slot] = torch.empty_like(self.host[slot], device=self.device)
            device = buf[:size]
        elif self.borrow_host:
            # 只供保证同一槽回填完才能再次拼批的执行器使用。
            device = host
        else:
            device = torch.empty_like(host)

        def view(storage, span):
            lo, hi, dtype, shape, _ = span
            return storage[lo:hi].view(dtype).reshape(shape)

        tensors = tuple(view(device, span) for span in spans[:native_count])
        source = board = None
        if with_board:
            from .entity_features import BoardFeatures

            extra = spans[native_count:]
            source = (
                view(host, spans[0]), view(host, spans[5]), view(host, spans[1]),
                BoardFeatures(*(view(host, span) for span in extra)),
            )
            board = BoardFeatures(*(view(device, span) for span in extra))
        return host, buffers, device, tensors, source, board


class StateBatch:
    def __init__(self, pool, slot, count):
        self.pool, self.slot, self.count = pool, slot, count
        self.desc = BatchDescription()
        rows = pool._rows[slot]
        if rows is None or len(rows) < count:
            rows = pool._rows[slot] = (BatchRow * max(count, 64))()
        self.rows = rows
        pool.check(
            pool.lib.hc_pool_describe(
                pool.handle, slot, C.byref(self.desc), rows, count
            )
        )

    def owner(self):
        if self.pool is None:
            raise RuntimeError("推理批次已释放")
        return self.pool

    @property
    def shape(self):
        return self.count, 4 + self.desc.n * ENTITY_WIDTH + self.desc.m * POLICY_WIDTH

    def reply(self, values, head, graphed=False, *, padded=None):
        pool = self.owner()
        if head.version != self.desc.version:
            raise ValueError("策略版本与请求不符")
        if padded is not None:
            n, m = padded
            if graphed or n < self.desc.n or m < self.desc.m:
                raise ValueError("推理回复跨度无效")
            shape = (self.count, 4 + n * ENTITY_WIDTH + m * POLICY_WIDTH)
        else:
            shape = self.shape
        if (
            values.dtype != np.float32
            or not values.flags.c_contiguous
            or values.shape != shape
        ):
            raise ValueError("推理回复须为连续 FP32 矩阵")
        args = pool.handle, self.slot, head.handle, values.ctypes.data, values.size
        if padded is None:
            pool.check(pool.lib.hc_pool_reply_states(*args, graphed))
        else:
            pool.check(pool.lib.hc_pool_reply_padded(*args, n, m))

    def reply_values(self, values, head, graphed=False):
        pool = self.owner()
        if head.version != self.desc.version:
            raise ValueError("策略版本与请求不符")
        if self.desc.boundaries != self.count:
            raise ValueError("纯价值回应仅适用于全边界批次")
        if (
            values.dtype != np.float32
            or not values.flags.c_contiguous
            or values.shape != (self.count, 4)
        ):
            raise ValueError("纯价值回复须为连续 [B, 4] FP32 矩阵")
        pool.check(
            pool.lib.hc_pool_reply_values(
                pool.handle,
                self.slot,
                head.handle,
                values.ctypes.data,
                values.size,
                graphed,
            )
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        pool, self.pool = self.owner(), None
        if exc is None:
            pool.check(pool.lib.hc_pool_release_requests(pool.handle, self.slot))


class NativePool:
    def __init__(self, config, audit=False, *, record_window=1, wave_slots=2):
        self.lib = library()
        self.lock = threading.Lock()
        self._rows = [None] * wave_slots
        signatures = {
            "new": ([C.c_char_p, C.c_size_t], C.c_void_p),
            "control": ([C.c_void_p, C.c_char_p, C.c_size_t], C.c_void_p),
            "response_len": ([C.c_void_p], C.c_size_t),
            "take_slot": (
                [C.c_void_p, C.c_size_t, C.c_size_t, C.c_uint64, C.c_int64, C.c_uint32],
                C.c_size_t,
            ),
            "describe": (
                [
                    C.c_void_p,
                    C.c_size_t,
                    C.POINTER(BatchDescription),
                    C.POINTER(BatchRow),
                    C.c_size_t,
                ],
                C.c_int32,
            ),
            "pack": (
                [C.c_void_p, C.c_size_t, C.POINTER(Buffer), C.c_size_t],
                C.c_int32,
            ),
            "reply_states": (
                [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t, C.c_bool],
                C.c_int32,
            ),
            "reply_values": (
                [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t, C.c_bool],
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
        values = asdict(config) if not isinstance(config, dict) else dict(config)
        self.replay_views = False
        if values.get("device") == "tpu":
            if not hasattr(self.lib, "hc_pool_pack_tpu") or not hasattr(self.lib, "hc_pool_reply_padded"):
                raise RuntimeError("当前原生库缺少 TPU 定长拼批或回填接口，请重建 Rust 原生库")
            signatures["pack_tpu"] = (signatures["pack"][0] + [C.c_size_t] * 3, C.c_int32)
            signatures["reply_padded"] = (signatures["reply_states"][0][:-1] + [C.c_size_t, C.c_size_t], C.c_int32)
            if values.get("training_batches") and not audit and hasattr(self.lib, "hc_pool_replay_views"):
                self.replay_views = True
                signatures["replay_views"] = ([C.c_void_p, C.POINTER(ArrayView), C.c_size_t], C.c_int32)
        for name, (args, result) in signatures.items():
            function = getattr(self.lib, "hc_pool_" + name)
            function.argtypes, function.restype = args, result
        values.update(audit=audit, record_window=record_window, wave_slots=wave_slots)
        data = json.dumps(values, separators=(",", ":")).encode()
        self.handle = self.lib.hc_pool_new(data, len(data))
        if not self.handle:
            raise RuntimeError("原生线程池初始化失败")
        try:
            status = self.control("status")
            if status.get("search_version") != SEARCH_VERSION:
                raise RuntimeError(f"原生搜索版本不匹配，请重建 {SEARCH_VERSION} 原生库")
            if values.get("training_batches") and not status.get("training_batches"):
                raise RuntimeError("当前原生库不支持训练合批与同轮预取，请重建原生库")
        except BaseException:
            self.close()
            raise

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
        return self.control(
            "assign", lane=lane, game=game, rng=rng, restored=previous, opening=opening
        )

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
        with profile.stage("bridge.describe") if profile else nullcontext():
            return StateBatch(self, slot, count)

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

            views = None
            if self.replay_views:
                # 每行六个状态数组，每个前缀另有特征、索引、路径和目标。一次交接整个记录批。
                size = sum(6 + 4 * len(sample["decisions"]) for r in records
                           for key in ("sample", "comparison") if (sample := r.get(key)))
                views = (ArrayView * size)()
                self.check(self.lib.hc_pool_replay_views(self.handle, views, size))

            def array(index):
                if views is not None:
                    return views[index].replay_array()
                view = ArrayView()
                self.check(
                    self.lib.hc_pool_record_array(self.handle, index, C.byref(view))
                )
                return view.array()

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
