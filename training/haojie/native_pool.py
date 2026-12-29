"""单进程原生线程池桥；状态批通过锁页缓冲交付，记录转为 Python 所有。"""

import ctypes as C
from contextlib import nullcontext
from dataclasses import asdict
import json
import threading
import math

import numpy as np

from .features import ENTITY_WIDTH, POLICY_WIDTH, RELATION_WIDTH, STATE_WIDTH
from .native import library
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

    def __init__(self, device, capacity=64):
        import torch

        self.device = device
        self.pinned = device.type == "cuda"
        self.host = [
            torch.zeros(capacity * 65536, dtype=torch.uint8, pin_memory=self.pinned)
            for _ in range(2)
        ]
        self.layout = {}
        self.device_slots = [None, None]
        self.views = [{}, {}]

    @staticmethod
    def expand(tensors, out=None):
        if len(tensors) == 8:
            return tensors
        geometry, index, features = tensors[7:10]
        n = geometry.shape[1]
        if out is None:
            out = geometry.new_empty((*geometry.shape[:-1], RELATION_WIDTH))
        elif n != out.shape[1]:
            # 保留原始下标供冷启动和显存不足时使用，跨宽度写图槽用 Rust 预先算好的下标。
            width, index = tensors[10]
            if width != out.shape[1]:
                raise ValueError("关系下标与图桶宽度不符")
        region = out if n == out.shape[1] else out[:, :n, :n]
        region[..., :8].copy_(geometry)
        region[..., 8:].zero_()
        if index.numel():
            out.view(-1, RELATION_WIDTH)[:, 8:].index_copy_(0, index, features)
        return tensors[:7] + (out,)

    def pack(self, batch, *, compact=False):
        desc = batch.desc
        padded = compact and desc.graph_b > 0 and desc.graph_n != desc.n and batch.owner().graph_indices
        tensors = self._pack(batch, padded)
        links = desc.links
        rows = tensors[:8] + (tensors[8][:links], tensors[9][:links])
        if padded:
            rows += ((desc.graph_n, tensors[10][:links]),)
        return rows if compact else self.expand(rows)

    def _pack(self, batch, padded):
        import torch

        b, d, slot = batch.count, batch.desc, batch.slot
        n, m = d.n, d.m
        links = 1 << max(0, d.links - 1).bit_length() if d.links else 0
        key = b, n, m, links, padded
        pool = batch.owner()
        cached = self.views[slot].get(key)
        if cached is not None:
            host, buffers, device, tensors = cached
            pool.check(pool.lib.hc_pool_pack(pool.handle, slot, buffers, len(buffers)))
            device.copy_(host, non_blocking=True)
            return tensors
        if key not in self.layout:
            bf, mask, ids = torch.bfloat16, torch.bool, torch.long
            layout = (
                (bf, (b, n, STATE_WIDTH)),
                (mask, (b, n)),
                (bf, (b, m, STATE_WIDTH)),
                (mask, (b, m)),
                (ids, (b, m)),
                (ids, (b, n, 3)),
                (ids, (b, m, 3)),
                (bf, (b, n, n, 8)),
                (ids, (links,)),
                (bf, (links, RELATION_WIDTH - 8)),
            )
            if padded:
                layout += ((ids, (links,)),)
            size, spans = 0, []
            for dtype, shape in layout:
                count = math.prod(shape)
                start = (size + 7) // 8 * 8
                size = start + count * dtype.itemsize
                spans.append((start, size, dtype, shape, count))
            self.layout[key] = size, spans
        size, spans = self.layout[key]
        if self.host[slot].numel() < size:
            self.views[slot].clear()
            self.host[slot] = torch.zeros(
                size, dtype=torch.uint8, pin_memory=self.pinned
            )
        host = self.host[slot][:size]
        addr = host.data_ptr()
        buffers = (Buffer * len(spans))(
            *(Buffer(addr + lo, count) for lo, _, _, _, count in spans)
        )
        pool.check(pool.lib.hc_pool_pack(pool.handle, slot, buffers, len(buffers)))
        if self.pinned:
            # 设备缓冲与锁页区共用双波槽的借用期，换大缓冲后旧地址的视图一并失效。
            buf = self.device_slots[slot]
            if buf is None or buf.numel() < size:
                buf = self.device_slots[slot] = torch.empty_like(self.host[slot], device=self.device)
            device = buf[:size]
            device.copy_(host, non_blocking=True)
        else:
            device = host.clone()
        tensors = tuple(
            device[lo:hi].view(dtype).reshape(shape)
            for lo, hi, dtype, shape, _ in spans
        )
        if self.pinned:
            if len(self.views[slot]) >= 512:
                self.views[slot].pop(next(iter(self.views[slot])))
            self.views[slot][key] = host, buffers, device, tensors
        return tensors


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
        self.values_only = pool.compact_values and self.desc.boundaries == count
        self.versions = None
        if self.desc.version == -2:
            # 根描述集中在 rows 前部，冻结权重和回包则始终按原矩阵行号。
            self.versions = (C.c_int64 * count)()
            pool.check(pool.lib.hc_pool_frozen_versions(pool.handle, slot, self.versions, count))

    def owner(self):
        if self.pool is None:
            raise RuntimeError("推理批次已释放")
        return self.pool

    @property
    def shape(self):
        return self.count, 4 + self.desc.n * ENTITY_WIDTH + self.desc.m * POLICY_WIDTH

    def reply(self, values, head, graphed=False):
        pool = self.owner()
        if self.versions is None and head.version != self.desc.version:
            raise ValueError("策略版本与请求不符")
        if (
            values.dtype != np.float32
            or not values.flags.c_contiguous
            or (values.shape != self.shape and not (
                self.values_only and values.shape == (self.count, 4)
            ))
        ):
            raise ValueError("推理回复须为连续 FP32 矩阵")
        if self.versions is not None:
            if len(head) != self.count or any(h.version != v for h, v in zip(head, self.versions)):
                raise ValueError("冻结策略版本与请求行不符")
            handles = (C.c_void_p * self.count)(*(h.handle for h in head))
            pool.check(pool.lib.hc_pool_reply_versions(
                pool.handle, self.slot, handles, self.count, values.ctypes.data, values.size, graphed
            ))
            return
        pool.check(
            pool.lib.hc_pool_reply_states(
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
    def __init__(self, config, audit=False, *, record_window=1):
        self.lib = library()
        self.lock = threading.Lock()
        self._rows = [None, None]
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
        self.replay_views = (
            bool(values.get("training_batches")) and not audit and hasattr(self.lib, "hc_pool_replay_views")
        )
        if self.replay_views:
            signatures["replay_views"] = ([C.c_void_p, C.POINTER(ArrayView), C.c_size_t], C.c_int32)
        if hasattr(self.lib, "hc_pool_frozen_versions"):
            signatures["frozen_versions"] = (
                [C.c_void_p, C.c_size_t, C.POINTER(C.c_int64), C.c_size_t], C.c_int32
            )
            signatures["reply_versions"] = (
                [C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.c_size_t,
                 C.c_void_p, C.c_size_t, C.c_bool], C.c_int32
            )
        for name, (args, result) in signatures.items():
            function = getattr(self.lib, "hc_pool_" + name)
            function.argtypes, function.restype = args, result
        values.update(audit=audit, record_window=record_window)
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
            self.unit_retention = status.get("unit_retention")
            if values.get("training_batches"):
                self._check_training_samples()
            self.compact_values = status.get("compact_values", False)
            self.graph_indices = status.get("graph_indices", False)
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

    def _check_training_samples(self):
        # v9.10 和 v9.11 的搜索版本相同，旧库只认棋子 ID，会把策反后的生命算给原阵营。
        if self.unit_retention != "side-id":
            raise RuntimeError("原生库缺少按阵营和棋子身份匹配的留存标签，请重建原生库")

    def assign(self, lane, game, restored=None, rng=None, *, opening=None):
        if game.get("evaluation") is not True:
            self._check_training_samples()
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
