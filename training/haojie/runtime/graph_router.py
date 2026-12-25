"""选择推理图槽并管理权重版本。设备线程独占，主发布槽与两类冻结槽各自计费。"""

from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from ..backends.pytorch import graph_fallback_reason, runtime_info
from ..profiling import GraphStats
from .state_graph import StateGraphs


@dataclass
class GraphSlot:
    capacity: int
    cache: StateGraphs | None = None
    version: int | None = None
    switches: int = 0
    oom: bool = False
    stats: GraphStats = field(default_factory=GraphStats)

    def switch(self, version, model):
        if self.version != version:
            self.cache.publish(model)
            self.version = version
            self.switches += 1

    def report(self):
        return dict(**self.stats.report(), switches=self.switches)


class GraphReplay(NamedTuple):
    outputs: tuple
    owner: StateGraphs
    padded: bool


class GraphRouter:
    def __init__(self, device, config, model=None, *, training):
        # 共享评测线程只读模型元数据，不切换当前 GPU 或另建设备上下文。
        self.device = device
        self.architecture = model.config if model is not None else None
        self.runtime = runtime_info(
            next(model.parameters()).device if model is not None else device, self.architecture
        )
        limit = getattr(config, "max_graphs", 72)
        self.primary = GraphSlot(limit)
        self.bucket = GraphSlot(max(64, limit // 2, getattr(config, "frozen_capacity", 0)))
        self.exact = GraphSlot(getattr(config, "frozen_capacity", 144) if training else 48)

    @property
    def enabled(self):
        return self.runtime["graph_mode"] != "eager"

    def _fallback(self, error, graphs=None):
        stream = graphs.capture_stream if graphs is not None else None
        reason = graph_fallback_reason(self.runtime["graph_mode"], self.device, error, stream)
        if reason is None:
            return False
        for slot in (self.primary, self.bucket, self.exact):
            slot.cache = None
        self.runtime.update(graph_mode="eager", graph_fallback=reason)
        return True

    def initialize_published(self, version, model):
        # 续训时学习器可能领先发布版。初始权重不算换版。
        slot = self.primary
        try:
            slot.cache = StateGraphs.create(model, self.device, max_graphs=slot.capacity)
        except RuntimeError as error:
            if not self._fallback(error):
                raise
        if slot.cache is not None:
            slot.version = version
            slot.stats = slot.cache.stats

    def invalidate(self, version):
        # 旧根还在排队，等下一批按根版本换权。
        for slot in (self.primary, self.bucket):
            if slot.version == version:
                slot.version = None

    def _bind_frozen(self, slot, version, model):
        if slot is self.exact and self.architecture is not None and model.config != self.architecture:
            # 独立评测允许不同架构，图捕获只覆盖通过探测的一方。
            slot.stats.miss("architecture")
            return False
        if slot.cache is None and not slot.oom:
            try:
                slot.cache = StateGraphs(model, max_graphs=slot.capacity)
                slot.cache.stats = slot.stats
                slot.version = version
                slot.switches += 1
            except torch.cuda.OutOfMemoryError:
                slot.oom = True
            except RuntimeError as error:
                if not self._fallback(error):
                    raise
                return False
        if slot.cache is None:
            if slot is self.exact:
                slot.stats.miss("frozen_oom")
            return False
        if slot is self.bucket and model.config != slot.cache.model.config:
            return False
        slot.switch(version, model)
        return True

    def evaluate(self, model, tensors, desc, count, group):
        """返回仍借用槽输出的回放。调用方把结果写入独立缓冲后须调用 owner.mark_consumed。"""
        if not self.enabled:
            return None
        small = group == "frozen_small"
        if group is None or self.primary.cache is None:
            slot = self.exact
        elif group != "published" and self.primary.capacity >= 128:
            slot = self.bucket
        else:
            slot = self.exact if small else self.primary
        if not desc.graph_b:
            slot.stats.miss("shape")
            return None

        version = desc.version
        if slot is self.bucket and not self._bind_frozen(slot, version, model):
            if not self.enabled:
                return None
            # 独立冻结槽建槽失败时，小批回到精确槽，大批复用发布槽。
            slot = self.exact if small else self.primary
        if slot is self.exact and not self._bind_frozen(slot, version, model):
            return None
        if slot is self.primary:
            slot.switch(version, model)

        padded = slot is not self.exact
        key = (desc.graph_b, desc.graph_n, desc.graph_m) if padded else (count, desc.n, desc.m)
        try:
            result = slot.cache.evaluate(tensors, key, clone_context=False)
        except torch.cuda.OutOfMemoryError:
            if slot is self.primary:
                raise
            slot.cache = None
            slot.oom = True
            slot.stats.miss("frozen_oom")
            return None
        except RuntimeError as error:
            if not self._fallback(error, slot.cache):
                raise
            return None
        if result is None:
            return None
        slot.stats.add_shape(
            real_entities=desc.entities, real_records=desc.records, real_pairs=desc.pairs
        )
        return GraphReplay(result, slot.cache, padded)

    def report(self):
        report = dict(
            state=self.primary.stats.report(self.bucket.stats, self.exact.stats),
            bucket_switches=self.primary.switches,
            frozen_bucket_switches=self.bucket.switches,
            frozen=self.exact.report(),
        )
        if self.bucket.cache is not None or self.bucket.switches:
            report["frozen_bucket"] = self.bucket.report()
        return report
