"""活跃发布版本的状态评估自动分桶 CUDA Graph；共享中间显存池并按 LRU 有界缓存。"""

from collections import OrderedDict
import copy
import os

import torch

_BATCH_BUCKETS = (8, 16, 24, 32, 48, 64)
_RECORD_BUCKETS = (16, 32, 64, 128, 192, 256, 384, 512)
_MAX_ENTITIES = 128


def _bucket_size(value, buckets):
    for limit in buckets:
        if value <= limit:
            return limit
    return None


def bucket_shape(b, n, m):
    if b <= 0 or n <= 0 or n > _MAX_ENTITIES or m < 0:
        return None
    bb = _bucket_size(b, _BATCH_BUCKETS)
    if bb is None:
        return None
    bn = ((n + 15) // 16) * 16
    if bn > _MAX_ENTITIES:
        return None
    bm = 0 if m == 0 else _bucket_size(m, _RECORD_BUCKETS)
    if bm is None:
        return None
    return bb, bn, bm


class StateGraphs:
    """为当前活跃发布版本按 (B, N, M) 分桶懒捕获 CUDA Graph，消除 Python Eager 逐算子发射开销。"""

    @classmethod
    def create(cls, model, device, *, max_graphs=16):
        if device.type != "cuda" or os.environ.get("HAOJIE_CUDA_GRAPH") == "0":
            return None
        return cls(model, max_graphs=max_graphs)

    @torch.inference_mode()
    def __init__(self, model, *, max_graphs=16):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.max_graphs = max(1, int(max_graphs))
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream(device=self.device)
        self.buckets = OrderedDict()
        self.disabled = set()
        self.hits = 0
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
        # 图直接绑定这组参数显存地址；原地更新后无需重捕任何 CUDA Graph。
        torch._foreach_copy_(list(self.model.parameters()), list(model.parameters()))
        self.weights_ready.record(stream)

    @torch.inference_mode()
    def _capture(self, key):
        bb, bn, bm = key
        # 共享私有显存池与静态输入槽前，先确保先前使用图的流已经消费完毕。
        self.capture_stream.wait_event(self.weights_ready)
        self.capture_stream.wait_event(self.consumed)
        if len(self.buckets) >= self.max_graphs:
            self.capture_stream.synchronize()
            self.buckets.popitem(last=False)
        bf, mask, ids = torch.bfloat16, torch.bool, torch.long
        layout = (
            ((bb, bn, 128), bf),
            ((bb, bn), mask),
            ((bb, bm, 128), bf),
            ((bb, bm), mask),
            ((bb, bm), ids),
            ((bb, bn, 3), ids),
            ((bb, bm, 3), ids),
            ((bb, bn, bn, 8), bf),
        )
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
            self.disabled.add(key)
            torch.cuda.empty_cache()
            return None

    @torch.inference_mode()
    def evaluate(self, tensors, roots):
        b, n = tensors[0].shape[:2]
        m = tensors[2].shape[1]
        key = bucket_shape(b, n, m)
        if key is None or key in self.disabled:
            return None
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = self._capture(key)
            if bucket is None:
                return None
        else:
            self.buckets.move_to_end(key)
        bb, _, _ = key
        inputs, graph, (context, values, aux) = bucket
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.weights_ready)
        stream.wait_event(self.consumed)
        inputs[0][:b, :n].copy_(tensors[0])
        inputs[1].fill_(False)
        inputs[1][:b, :n].copy_(tensors[1])
        # 多余 batch 槽保留第 0 列有效，避免整行全 -inf 的 softmax 产生 NaN。
        if b < bb:
            inputs[1][b:, 0].fill_(True)
        if m:
            inputs[2][:b, :m].copy_(tensors[2])
            inputs[3].fill_(False)
            inputs[3][:b, :m].copy_(tensors[3])
            inputs[4][:b, :m].copy_(tensors[4])
            inputs[6][:b, :m].copy_(tensors[6])
        inputs[5][:b, :n].copy_(tensors[5])
        inputs[7][:b, :n, :n].copy_(tensors[7])
        graph.replay()
        result_ctx = (
            (context[0][:roots, :n].clone(), context[1][:roots, :m].clone())
            if roots
            else (context[0][:0, :n], context[1][:0, :m])
        )
        result_values = values[:b].clone()
        result_aux = aux[:roots].clone() if roots else aux[:0]
        self.consumed.record(stream)
        self.hits += 1
        return result_ctx, result_values, result_aux
