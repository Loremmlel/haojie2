"""设备线程独占的冻结模型库。发布、换根、槽位回收与可恢复权重在这里对齐。"""

from dataclasses import astuple
import time

import torch

from ..model import Network
from .state_graph import frozen_slot
from .storage import weight_storage


class FrozenVersions:
    """一份发布权重可驻留在设备、CPU 或已提交的归档中。学习器只在发布时提供参数。"""

    def __init__(self, template, weights, *, limit, published, pending):
        self.cpu = weights
        self.limit = limit
        self.published = published
        self.pending = dict(pending)
        self.bindings = {}
        self.resident = {}
        self.cache = dict(requests=0, misses=0, evictions=0, builds=0, build_seconds=0.,
                          reload_seconds=0., peak_active=0)
        # 此后从已有冻结槽克隆骨架，不保留对可训练模型的引用。
        self.spare = [self._build(template)]
        self.packed = {}
        self.heads = {}
        self.sizes = {}
        self.cache_bytes = 256 * 1024**2

    def _active(self):
        return {self.published, *self.bindings.values()}

    def _live(self):
        # 等待恢复的局仍需保留冻结权重，真正绑定到运行槽后才占用发布限额。
        return self._active().union(self.pending.values())

    def bind(self, batch):
        # Rust 只在根请求真正出队时绑定。内节点沿用根版本，不创建逐行 Python 对象。
        if batch.desc.roots:
            versions = getattr(batch, "versions", None)
            for i in range(batch.desc.roots):
                row = batch.rows[i]
                self.bindings[row.lane] = batch.desc.version if versions is None else versions[row.index]
                self.pending.pop(row.game, None)
            self._prune()

    def release(self, lanes):
        for lane in lanes:
            self.bindings.pop(lane, None)
        self._prune()

    def _cpu_state(self, version):
        if version not in self.cpu.states and version in self.resident:
            self.cpu.states[version] = {
                k: v.detach().to("cpu", copy=True) for k, v in self.resident[version].state_dict().items()
            }
        return self.cpu.get(version)

    def freeze(self):
        # 只交付不可变的 CPU 快照。设备槽换版、缓存淘汰不会修改已交付的张量。
        return {"version": self.published, "model": self._cpu_state(self.published)}

    def archived(self, version):
        if version != self.published:
            raise RuntimeError("归档与当前发布版本不一致")
        self.cpu.history.add(version)

    def snapshot(self):
        return {v: self._cpu_state(v) for v in self._live() if v not in self.cpu.history}

    def _build(self, template):
        start = time.perf_counter()
        slot = frozen_slot(template, initialized=False)
        self.cache["builds"] += 1
        self.cache["build_seconds"] += time.perf_counter() - start
        return slot

    def _retire(self, version, live):
        # 活跃的临时版没有归档可回读，覆盖参数之前先留一份 CPU 权重。
        if version in live and version not in self.cpu.history:
            self._cpu_state(version)
        slot = self.resident.pop(version)
        head = getattr(slot, "_frozen_head", None)
        if head is not None and version in self.cpu.states:
            self.heads[version] = head
        slot._frozen_head = None
        self.spare.append(slot)

    def _evict(self, live):
        # 优先淘汰闲置版本。全活跃时轮换最近载入的历史槽，避免按版本轮询时逐一挤掉旧槽。
        victim = next((v for v in self.resident if v not in live), None)
        if victim is None:
            victim = next((v for v in reversed(self.resident)
                           if v != self.published and v in self.cpu.history), next(iter(self.resident)))
        self._retire(victim, live)
        self.cache["evictions"] += 1

    def resize(self, limit):
        live = self._live()
        while len(self.resident) > limit:
            self._evict(live)
        del self.spare[limit - len(self.resident):]
        self.limit = limit

    def _slot(self):
        if len(self.resident) >= self.limit:
            self._evict(self._live())
        if self.spare:
            return self.spare.pop()
        return self._build(next(iter(self.resident.values())))

    def _forget(self, version):
        del self.cpu.states[version]
        self.packed.pop(version, None)
        self.heads.pop(version, None)
        self.sizes.pop(version, None)

    def _prune_cpu(self, live):
        states = self.cpu.states
        for version in list(states):
            if version not in live and version not in self.cpu.history:
                self._forget(version)
        if states.keys() <= live:
            return
        for key, state in states.items():
            if key not in self.sizes:
                self.sizes[key] = sum(v.numel() * v.element_size() for v in state.values())
        size = sum(self.sizes.values())
        for version in list(states):
            if size <= self.cache_bytes:
                break
            if version not in live:
                size -= self.sizes[version]
                self._forget(version)

    def _prune(self):
        live = self._live()
        self.cache["peak_active"] = max(self.cache["peak_active"], len(live))
        self._prune_cpu(live)
        for version in list(self.resident):
            if version not in live and version not in self.cpu.history:
                self._retire(version, live)

    def _prepare(self, version):
        """先验证并按连续 BF16 槽的布局打包，再决定淘汰哪个设备版本。"""
        state = self.cpu.get(version)
        if version in self.packed:
            return self.packed[version]
        state = Network.upgrade_weights(state, frozen=True)
        template = self.spare[-1] if self.spare else next(iter(self.resident.values()))
        marker = Network.architecture_key
        params = dict(template.named_parameters())
        if (state.keys() != params.keys() | {marker}
                or tuple(state[marker].tolist()) != astuple(template.config)
                or any(state[k].shape != v.shape for k, v in params.items())):
            raise ValueError("冻结权重与当前网络布局不符")
        flat, tensors = weight_storage(params.values(), "cpu", pinned=template.state.weight.is_cuda)
        # 重复换入只传一段连续内存。历史版只在内存升级，保留各版本独立的只读存储。
        views = {marker: state[marker]}
        for name, tensor in zip(params, tensors, strict=True):
            views[name] = tensor.copy_(state[name])
        self.cpu.states[version] = views
        self.sizes[version] = flat.nbytes + state[marker].nbytes
        self.packed[version] = flat
        return flat

    @torch.inference_mode()
    def __getitem__(self, version):
        self.cache["requests"] += 1
        model = self.resident.pop(version, None)
        if model is None:
            start = time.perf_counter()
            self.cache["misses"] += 1
            packed = self._prepare(version)
            model = self._slot()
            # 同一推理流严格排序。已提交的回复独立持有原版本 Rust 头及输出缓冲。
            model._flat.copy_(packed, non_blocking=True)
            model._frozen_head = self.heads.pop(version, None)
            self._prune_cpu(self._live() | {version})
            self.cache["reload_seconds"] += time.perf_counter() - start
        self.resident[version] = model
        return model

    @torch.inference_mode()
    def publish(self, version, learner):
        self.published = version
        slot = self._slot()
        torch._foreach_copy_(slot._frozen_parameters, tuple(learner.parameters()))
        self.resident[version] = slot
        self._prune()

    def report(self):
        return {
            "cpu_weight_versions": len(self.cpu.states),
            "model_cache": dict(self.cache, resident=len(self.resident), active=len(self._live()),
                                disk_reads=self.cpu.disk_reads),
            "live_temp_versions": len(self._active() - self.cpu.history),
        }
