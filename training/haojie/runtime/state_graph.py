"""状态编码图按执行形状缓存，每个权重槽有独立的捕获流和显存池。"""

from collections import OrderedDict
from contextlib import nullcontext
import copy
import os
import time

import torch
from ..profiling import GraphStats
from ..features import RELATION_WIDTH, STATE_WIDTH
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
        # 同流多图共用旧版 cuBLAS 工作区时，淘汰一张图会让存活图写入已回收的地址。
        if torch.__version__ < (2, 15):
            raise ValueError("CUDA Graph 需要 PyTorch 2.15 或更高版本，请升级或设置 HAOJIE_CUDA_GRAPH=0")
        if os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE") == "1":
            raise ValueError("CUDA Graph 不支持共享工作区，请取消 TORCH_CUBLAS_WORKSPACE_CACHE=1")
        self.model = frozen_slot(model, initialized=True)
        self.parameters = self.model._frozen_parameters
        self.device = next(self.model.parameters()).device
        self.max_graphs = max(1, int(max_graphs))
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream(device=self.device)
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

    def forward(self, *inputs):
        return self.model.evaluate(*inputs)

    @torch.inference_mode()
    def _capture(self, key):
        bb, bn, bm = key
        # 共享私有显存池与静态输入槽前，先确保先前使用图的流已经消费完毕。
        self.capture_stream.wait_event(self.weights_ready)
        self.capture_stream.wait_event(self.consumed)
        if len(self.buckets) >= self.max_graphs:
            self.capture_stream.synchronize()
            self.buckets.popitem(last=False)
            self.stats.counts["eviction"] += 1
        bf, mask, ids = torch.bfloat16, torch.bool, torch.long
        layout = (
            ((bb, bn, STATE_WIDTH), bf),
            ((bb, bn), mask),
            ((bb, bm, STATE_WIDTH), bf),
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
                    self.forward(*inputs)
                self.capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=self.pool,
                    stream=self.capture_stream,
                    capture_error_mode="thread_local",
                ):
                    outputs = self.forward(*inputs)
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
            torch.cuda.empty_cache()
            return None

    @torch.inference_mode()
    def evaluate(self, tensors, key, *, clone_context=True, capture_guard=nullcontext()):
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
                # 只有新图捕获需要与学习互斥。已捕获图的重放可与独立学习流并行。
                with capture_guard:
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
        if len(tensors) > 8 and (n == bn or (len(tensors) == 11 and tensors[10][0] == bn)):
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


class FrozenRows(StateGraphs):
    """每行权重、棋盘和输出一一对应，只在冻结小批并行时使用。"""

    @torch.inference_mode()
    def __init__(self, model):
        super().__init__(model, max_graphs=48)
        # 每行保留原网络的 BF16 算子和舍入顺序。填充行也必须有完整、有限的权重。
        self.models = [self.model] + [frozen_slot(self.model, initialized=True) for _ in range(7)]
        self.streams = [torch.cuda.Stream(device=self.device) for _ in self.models]
        self.heads = [None] * len(self.models)
        self.switches = 0

    def bind(self, row, version, load):
        # 行槽已持有独立权重和只读头，命中时不必再把已淘汰的版本装回公共驻留槽。
        head = self.heads[row]
        if head is None or head.version != version:
            model, head = load(version)
            if head.version != version:
                raise ValueError("冻结行与策略头版本不符")
            self.models[row]._flat.copy_(model._flat, non_blocking=True)
            self.heads[row] = head
            self.switches += 1
        return head

    def forward(self, *inputs):
        # 用事件把分叉和汇合一并捕获进同一张图，不让子流越过上载或读回边界。
        current = torch.cuda.current_stream(self.device)
        streams = self.streams[:inputs[0].shape[0]]
        outputs = []
        try:
            for i, stream in enumerate(streams):
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    outputs.append(self.models[i].evaluate(*(x[i:i+1] for x in inputs)))
        finally:
            for stream in streams:
                current.wait_stream(stream)
        entities = torch.cat([r[0][0] for r in outputs])
        records = torch.cat([r[0][1] for r in outputs])
        return (entities, records), torch.cat([r[1] for r in outputs]), torch.cat([r[2] for r in outputs])
