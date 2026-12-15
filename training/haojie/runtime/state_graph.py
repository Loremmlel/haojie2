"""状态编码图按执行形状缓存，每个权重槽有独立的捕获流和显存池。"""

from collections import OrderedDict
import copy
import os
import time

import torch
from ..profiling import GraphStats
from ..native import RELATION_WIDTH
from ..native_pool import PackedInputs
from .storage import weight_storage


@torch.inference_mode()
def frozen_slot(model, *, initialized):
    """冻结参数和图槽共享相同的连续布局。原地换版时不改变图内参数地址。"""
    params = tuple(model.parameters())
    flat, views = weight_storage(params, params[0].device)
    if initialized:
        torch._foreach_copy_(views, params)
    # 复制模块骨架时直接绑定新槽视图。空槽不读学习参数，也不复制来源的 Rust 句柄。
    memo = {id(value): None for name in ("_frozen_head", "_flat", "_frozen_parameters")
            if (value := getattr(model, name, None)) is not None}
    memo.update({id(p): torch.nn.Parameter(view, requires_grad=False)
                 for p, view in zip(params, views, strict=True)})
    slot = copy.deepcopy(model, memo).eval()
    slot._flat = flat
    slot._frozen_parameters = tuple(slot.parameters())
    return slot


class _WorkspacePool:
    """为单条捕获流锁定独立 cuBLAS 工作区池，避免销毁单张图时释放同流存活图共用的工作区。"""

    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        # 预热张量在捕获流上分配和使用。否则分配器可能复用设备主流上
        # 尚在异步拼接的旧权重地址，预热矩阵乘会提前覆盖该段参数。
        with torch.cuda.device(device), torch.cuda.stream(stream):
            self.pool = torch.cuda.MemPool()
            self._a = torch.zeros((16, 16), device=device, dtype=torch.bfloat16)
            self._b = torch.zeros((16, 16), device=device, dtype=torch.bfloat16)
            self._out = torch.zeros((16, 16), device=device, dtype=torch.bfloat16)
        self.prime()

    @torch.inference_mode()
    def prime(self):
        # PyTorch 销毁任一张 CUDA Graph 会清空其 capture_stream 的 cuBLAS 工作区；
        # 放进独立 MemPool 并在删图后立即重新触发，保证同流所有图始终复用同一固定地址。
        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
            torch.cuda.use_mem_pool(self.pool),
        ):
            torch.mm(self._a, self._b, out=self._out)


class StateGraphs:
    """同一槽内的图共用固定参数地址，切换权重不需要重新捕获。"""

    @staticmethod
    def enabled(device):
        return device.type == "cuda" and os.environ.get("HAOJIE_CUDA_GRAPH") != "0"

    @classmethod
    def create(cls, model, device, *, max_graphs=72):
        if not cls.enabled(device):
            return None
        return cls(model, max_graphs=max_graphs)

    @torch.inference_mode()
    def __init__(self, model, *, max_graphs=72):
        self.model = frozen_slot(model, initialized=True)
        self.parameters = self.model._frozen_parameters
        self.device = next(self.model.parameters()).device
        self.max_graphs = max(1, int(max_graphs))
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream(device=self.device)
        self._workspace = _WorkspacePool(self.device, self.capture_stream)
        self.buckets = OrderedDict()
        self.disabled = set()
        self.stats = GraphStats()
        self.captures = 0
        current = torch.cuda.current_stream(self.device)
        self.weights_ready = torch.cuda.Event()
        self.weights_ready.record(current)
        self.consumed = torch.cuda.Event()
        self.consumed.record(current)

    @torch.inference_mode()
    def publish(self, model):
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.consumed)
        # 冻结模型可能每批轮换，参数地址在驻留期间不变。
        flat = getattr(model, "_flat", None)
        if flat is not None:
            self.model._flat.copy_(flat, non_blocking=True)
        else:
            torch._foreach_copy_(self.parameters, tuple(model.parameters()))
        self.weights_ready.record(stream)

    def mark_consumed(self, stream=None):
        self.consumed.record(stream or torch.cuda.current_stream(self.device))

    @torch.inference_mode()
    def _capture(self, key):
        bb, bn, bm = key
        # 共享私有显存池与静态输入槽前，先确保先前使用图的流已经消费完毕。
        self.capture_stream.wait_event(self.weights_ready)
        self.capture_stream.wait_event(self.consumed)
        if len(self.buckets) >= self.max_graphs:
            self.capture_stream.synchronize()
            _, evicted = self.buckets.popitem(last=False)
            del evicted
            self._workspace.prime()
            self.stats.counts["eviction"] += 1
        bf, mask, ids = torch.bfloat16, torch.bool, torch.long
        layout = (
            ((bb, bn, 128), bf),
            ((bb, bn), mask),
            ((bb, bm, 128), bf),
            ((bb, bm), mask),
            ((bb, bm), ids),
            ((bb, bn, 3), ids),
            ((bb, bm, 3), ids),
            ((bb, bn, bn, RELATION_WIDTH), bf),
        )
        inputs = graph = outputs = None
        try:
            with torch.cuda.stream(self.capture_stream):
                inputs = tuple(
                    torch.zeros(shape, device=self.device, dtype=dtype)
                    for shape, dtype in layout
                )
                inputs[1][:, 0].fill_(True)
                for _ in range(2):
                    self.model.evaluate(*inputs)
                self.capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=self.pool,
                    stream=self.capture_stream,
                    capture_error_mode="thread_local",
                ):
                    outputs = self.model.evaluate(*inputs)
                self.capture_stream.synchronize()
            self.buckets[key] = (inputs, graph, outputs)
            self.captures += 1
            return self.buckets[key]
        except torch.cuda.OutOfMemoryError:
            if graph is not None:
                graph.reset()
                graph = None
            inputs = outputs = None
            self.disabled.add(key)
            self._workspace.prime()
            torch.cuda.empty_cache()
            return None

    @torch.inference_mode()
    def evaluate(self, tensors, key, *, clone_context=True):
        b, n = tensors[0].shape[:2]
        m = tensors[2].shape[1]
        if key is not None and any(x > y for x, y in zip((b, n, m), key, strict=True)):
            raise ValueError("状态图小于实际批次")
        if key is None or key in self.disabled:
            self.stats.miss("shape" if key is None else "disabled_oom")
            return None
        bucket = self.buckets.get(key)
        reused = bucket is not None
        if bucket is None:
            if not self.stats.warmed(key):
                return None
            # 计入预热、淘汰和显存不足回退的设备线程停顿，不为统计增加同步。
            start = time.perf_counter()
            try:
                bucket = self._capture(key)
            finally:
                self.stats.capture(time.perf_counter() - start)
            if bucket is None:
                self.stats.miss("oom")
                return None
        else:
            self.buckets.move_to_end(key)
        bb, bn, bm = key
        inputs, graph, (context, values, aux) = bucket
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.weights_ready)
        stream.wait_event(self.consumed)
        if b < bb or n < bn:
            inputs[1].fill_(False)
        dsts = [
            inputs[0][:b, :n],
            inputs[1][:b, :n],
            inputs[5][:b, :n],
        ]
        srcs = [tensors[0], tensors[1], tensors[5]]
        if len(tensors) == 10 and n == bn:
            PackedInputs.expand(tensors, inputs[7][:b])
        else:
            dsts.append(inputs[7][:b, :n, :n])
            srcs.append(PackedInputs.expand(tensors)[7])
        if m:
            if b < bb or m < bm:
                inputs[3].fill_(False)
            dsts.extend(
                (
                    inputs[2][:b, :m],
                    inputs[3][:b, :m],
                    inputs[4][:b, :m],
                    inputs[6][:b, :m],
                )
            )
            srcs.extend((tensors[2], tensors[3], tensors[4], tensors[6]))
        elif bm:
            inputs[3].fill_(False)
        torch._foreach_copy_(dsts, srcs)
        # 多余 batch 槽保留第 0 列有效，避免整行全 -inf 的 softmax 产生 NaN。
        if b < bb:
            inputs[1][b:, 0].fill_(True)
        graph.replay()
        result = ((context[0][:b, :n], context[1][:b, :m]), values[:b], aux[:b])
        if clone_context:
            result = (
                tuple(v.clone() for v in result[0]),
                result[1].clone(),
                result[2].clone(),
            )
            self.mark_consumed()
        self.stats.executed(key, reused)
        return result
