"""活跃发布版本的状态评估与紧凑解码自动分桶 CUDA Graph；按 LRU 有界缓存并共享只读权重。"""

from collections import OrderedDict
import copy
import os

import torch
from ..native import ACTION_FEATURES
from ..profiling import GraphStats

_BATCH_BUCKETS = (4, 8, 12, 16, 20, 24, 32, 48, 64)
_RECORD_BUCKETS = (16, 32, 64, 128, 192, 256, 384, 512)
_DECODE_BUCKETS = (32, 64, 128, 192, 256, 384, 512, 768, 1024)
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


def decode_bucket_size(total_options):
    if total_options <= 0:
        return None
    return _bucket_size(total_options, _DECODE_BUCKETS)


class _WorkspacePool:
    """为单条捕获流锁定独立 cuBLAS 工作区池，避免销毁单张图时释放同流存活图共用的工作区。"""

    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        with torch.cuda.device(device):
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
    """为当前活跃发布版本按 (B, N, M) 分桶懒捕获 CUDA Graph，消除 Python Eager 逐算子发射开销。"""

    @classmethod
    def create(cls, model, device, *, max_graphs=24):
        if device.type != "cuda" or os.environ.get("HAOJIE_CUDA_GRAPH") == "0":
            return None
        return cls(model, max_graphs=max_graphs)

    @torch.inference_mode()
    def __init__(self, model, *, max_graphs=24):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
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
        self._consumers = [self.consumed]

    def register_consumer(self, event):
        self._consumers.append(event)

    @torch.inference_mode()
    def publish(self, model):
        stream = torch.cuda.current_stream(self.device)
        for event in self._consumers:
            stream.wait_event(event)
        # 状态图与解码图共享这组只读参数显存地址；原地更新后无需重捕任何 CUDA Graph。
        torch._foreach_copy_(list(self.model.parameters()), list(model.parameters()))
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
            ((bb, bn, bn, 8), bf),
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
    def evaluate(self, tensors, roots, *, clone_context=True):
        b, n = tensors[0].shape[:2]
        m = tensors[2].shape[1]
        key = bucket_shape(b, n, m)
        if key is None or key in self.disabled:
            self.stats.miss("shape" if key is None else "disabled_oom")
            return None
        bucket = self.buckets.get(key)
        reused = bucket is not None
        if bucket is None:
            if not self.stats.warmed(key):
                return None
            bucket = self._capture(key)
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
            inputs[7][:b, :n, :n],
        ]
        srcs = [tensors[0], tensors[1], tensors[5], tensors[7]]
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
        if clone_context:
            result_ctx = (
                (context[0][:roots, :n].clone(), context[1][:roots, :m].clone())
                if roots
                else (context[0][:0, :n], context[1][:0, :m])
            )
        else:
            result_ctx = (context[0][:roots, :n], context[1][:roots, :m])
        result_values = values[:b].clone()
        result_aux = aux[:roots].clone() if roots else aux[:0]
        if clone_context:
            self.consumed.record(stream)
        self.stats.executed(key, reused)
        return result_ctx, result_values, result_aux


class DecodeGraphs:
    """紧凑 1D 策略解码的自动分桶 CUDA Graph；独立显存池支持与状态图双流并发，共享只读权重。"""

    @classmethod
    def create(cls, state_graphs, *, max_table_rows=8192):
        if state_graphs is None:
            return None
        return cls(state_graphs, max_table_rows=max_table_rows)

    @torch.inference_mode()
    def __init__(self, state_graphs, *, max_table_rows=8192):
        self.model = state_graphs.model
        self.device = state_graphs.device
        self.weights_ready = state_graphs.weights_ready
        self.max_table_rows = int(max_table_rows)
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream(device=self.device)
        self._workspace = _WorkspacePool(self.device, self.capture_stream)
        width = self.model.config.width
        self.flat_table = torch.zeros(
            (self.max_table_rows, width), device=self.device, dtype=torch.bfloat16
        )
        self.empty_paths = torch.empty((0, 4), device=self.device, dtype=torch.long)
        self.buckets = {}
        self.disabled = set()
        self.stats = GraphStats()
        self.captures = 0
        current = torch.cuda.current_stream(self.device)
        self.consumed = torch.cuda.Event()
        self.consumed.record(current)
        state_graphs.register_consumer(self.consumed)

    @torch.inference_mode()
    def _capture(self, bt):
        self.capture_stream.wait_event(self.weights_ready)
        self.capture_stream.wait_event(self.consumed)
        opt_base = actions = ids = graph = logits = None
        try:
            with torch.cuda.stream(self.capture_stream):
                opt_base = torch.zeros((bt,), device=self.device, dtype=torch.long)
                actions = torch.zeros(
                    (bt, ACTION_FEATURES), device=self.device, dtype=torch.bfloat16
                )
                ids = torch.zeros((bt, 22), device=self.device, dtype=torch.long)
                for _ in range(2):
                    self.model.decode_packed(
                        self.flat_table, opt_base, actions, ids, self.empty_paths
                    )
                self.capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=self.pool,
                    stream=self.capture_stream,
                    capture_error_mode="thread_local",
                ):
                    logits = self.model.decode_packed(
                        self.flat_table, opt_base, actions, ids, self.empty_paths
                    )
                self.capture_stream.synchronize()
            self.buckets[bt] = ((opt_base, actions, ids), graph, logits)
            self.captures += 1
            return self.buckets[bt]
        except torch.cuda.OutOfMemoryError:
            if graph is not None:
                graph.reset()
                graph = None
            opt_base = actions = ids = logits = None
            self.disabled.add(bt)
            self._workspace.prime()
            torch.cuda.empty_cache()
            return None

    @torch.inference_mode()
    def decode(self, tables, total_rows, opt_base, actions, ids, paths):
        t = actions.shape[0]
        if paths.shape[0] or total_rows > self.max_table_rows:
            self.stats.miss("paths" if paths.shape[0] else "table")
            return None
        bt = decode_bucket_size(t)
        if bt is None or bt in self.disabled:
            self.stats.miss("shape" if bt is None else "disabled_oom")
            return None
        bucket = self.buckets.get(bt)
        reused = bucket is not None
        if bucket is None:
            if not self.stats.warmed(bt):
                return None
            bucket = self._capture(bt)
            if bucket is None:
                self.stats.miss("oom")
                return None
        (buf_base, buf_actions, buf_ids), graph, logits = bucket
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.weights_ready)
        stream.wait_event(self.consumed)
        torch.cat(tables, dim=0, out=self.flat_table[:total_rows])
        torch._foreach_copy_(
            (buf_base[:t], buf_actions[:t], buf_ids[:t]),
            (opt_base, actions, ids),
        )
        # 清理多余尾槽的索引，防止上一批的大偏移在图内查表越界。
        if t < bt:
            buf_base[t:].zero_()
            buf_ids[t:].zero_()
        graph.replay()
        result = logits[:t].clone()
        self.consumed.record(stream)
        self.stats.executed(bt, reused)
        return result
