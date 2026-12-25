"""单进程 GPU 所有者与本地控制队列；原生线程池直接供给神经请求。"""

import time
from queue import Empty
from pathlib import Path

import torch

from ..model import Network
from ..backends import DeviceQueue
from ..profiling import TraceWindow
from .compute import Compute, validate_weights
from .memory_guard import Progress, cuda_fault
from .state_graph import StateGraphs, frozen_slot
from .storage import Weights

GPU_KEYS = (
    "updates",
    "trained_samples",
    "supervised_samples",
    "value_samples",
    "course_value_samples",
    "soft_value_samples",
    "weighted_value_samples",
    "consistency_samples",
    "mixed_samples",
    "t4_samples",
    "t6_samples",
    "source_labels",
    "action_labels",
    "parameter_labels",
    "effective_lr",
    "inference_roots",
    "inference_values",
    "inference_batches",
    "overlapped_waves",
    "inference_seconds",
    "learning_seconds",
    "loss",
)


class Executor(Compute):
    def __init__(self, directory, config, initial):
        self.config = config
        self.models = Path(directory) / "models"
        if initial["optimizer"] is not None:
            validate_weights(initial["model"])
            for weights in initial["weights"].values():
                validate_weights(weights)
        self.initialize_network(config.device, initial["model"])
        if initial["optimizer"] is not None:
            self.restore_optimizer(initial["optimizer"], legacy=Network.legacy_key(initial["model"]))
        if initial["torch_rng"] is not None:
            torch.set_rng_state(initial["torch_rng"])
        # 两类设备的随机状态格式不同，跨设备续训不能互相加载。
        self.device_rng = {key: initial.get(key) for key in ("cuda_rng", "xpu_rng")}
        rng = self.device_rng.get(f"{self.device.type}_rng")
        if rng is not None:
            self.device_api.set_rng_state_all(rng)
        self.stats = {k: initial["stats"].get(k, 0) for k in GPU_KEYS if k != "loss"}
        self.inference_models, self.bindings = {}, {}
        self.spare = []
        self.cache = dict(requests=0, misses=0, evictions=0, builds=0, build_seconds=0.,
                          reload_seconds=0., peak_active=0)
        self.published = initial["published"]
        self.pending_versions = initial.get("pending_versions", {})
        self.weights = Weights(
            self.models,
            initial["weights"],
            initial["history"],
            cache_bytes=config.weights_cache_mib * 1024**2,
            resident=self.inference_models,
        )
        self.init_graphs(self.model, training=True)
        if initial["optimizer"] is None:
            self.publish(self.published)
        # 续训时发布版可能落后于学习器，图槽从实际发布权重初始化。
        published_model = self.inference_model(self.published)
        try:
            self.state_graphs = StateGraphs.create(
                published_model, self.device, max_graphs=config.max_graphs,
            )
        except RuntimeError as error:
            if not self.fallback_graph(error):
                raise
        if self.state_graphs is not None:
            self.bucket_version = self.published
        self.queued_requests = initial["stats"].get("inference_queue_requests", 0)

    def active_versions(self):
        return {self.published, *(v for _, v in self.bindings.values())}

    def live_versions(self):
        # 等待恢复的局仍需保留冻结权重，真正绑定到运行槽后才占用发布限额。
        return self.active_versions().union(self.pending_versions.values())

    def _retire(self, version, live):
        # 活跃的临时版没有归档可回读，覆盖参数之前先留一份 CPU 权重。
        if version in live and version not in self.weights.history:
            self.weights.get(version)
        slot = self.inference_models.pop(version)
        head = getattr(slot, "_frozen_head", None)
        if head is not None and version in self.weights.states:
            self.weights.heads[version] = head
        slot._frozen_head = None
        self.spare.append(slot)

    def trim_inference_models(self, limit):
        live = self.live_versions()
        while len(self.inference_models) > limit:
            self._retire(self._victim(live), live)
            self.cache["evictions"] += 1
        del self.spare[limit - len(self.inference_models):]

    def _victim(self, live):
        # 先回收没有根引用的版本。全部活跃时仅轮换最近载入的历史槽，
        # 避免按版本轮询 17 组请求时，把 16 个槽按相同次序逐一挤掉。
        for version in self.inference_models:
            if version not in live:
                return version
        for version in reversed(self.inference_models):
            if version != self.published and version in self.weights.history:
                return version
        return next(iter(self.inference_models))

    def prune_models(self):
        live = self.live_versions()
        self.cache["peak_active"] = max(self.cache["peak_active"], len(live))
        self.weights.prune(live)
        for version in list(self.inference_models):
            if version not in live and version not in self.weights.history:
                self._retire(version, live)

    def _slot(self):
        if len(self.inference_models) >= self.config.inference_model_limit:
            live = self.live_versions()
            self._retire(self._victim(live), live)
            self.cache["evictions"] += 1
        if self.spare:
            return self.spare.pop()
        start = time.perf_counter()
        slot = frozen_slot(self.model, initialized=False)
        self.cache["builds"] += 1
        self.cache["build_seconds"] += time.perf_counter() - start
        return slot

    @torch.inference_mode()
    def inference_model(self, version):
        self.cache["requests"] += 1
        model = self.inference_models.pop(version, None)
        if model is None:
            start = time.perf_counter()
            self.cache["misses"] += 1
            packed = self.weights.prepare(version, self.model)
            model = self._slot()
            # 同一推理流严格排序。已提交的回复独立持有原版本 Rust 头及输出缓冲。
            model._flat.copy_(packed, non_blocking=True)
            model._frozen_head = self.weights.heads.pop(version, None)
            self.weights.prune(self.live_versions() | {version})
            self.cache["reload_seconds"] += time.perf_counter() - start
        self.inference_models[version] = model
        return model

    def bind(self, batch):
        # 首次请求已由原生取批锁定版本。内节点随根推进，不再为其构造 Python 对象。
        if batch.desc.roots:
            for i in range(batch.desc.roots):
                row = batch.rows[i]
                self.bindings[row.lane] = ((row.game, row.step), batch.desc.version)
                self.pending_versions.pop(row.game, None)
            self.prune_models()
        self.queued_requests += batch.count

    def release(self, lane):
        self.bindings.pop(lane, None)
        self.prune_models()

    @torch.inference_mode()
    def publish(self, version):
        self.published = version
        slot = self._slot()
        torch._foreach_copy_(slot._frozen_parameters, tuple(self.model.parameters()))
        self.inference_models[version] = slot
        # 下一批再按根版本切换，发布时可能仍有旧根排队。
        if self.bucket_version == version:
            self.bucket_version = None
        if self.frozen_bucket_version == version:
            self.frozen_bucket_version = None
        self.prune_models()

    def report(self, *, include_learning=False, advance_interval=False):
        api = self.device_api
        host_stats = (
            api.memory.host_memory_stats()
            if api is not None and hasattr(api.memory, "host_memory_stats")
            else {}
        )
        result = {
            **self.stats,
            **self.runtime,
            "inference_queue_requests": self.queued_requests,
            "inference_mix": {k: dict(v) for k, v in self.batch_mix.items()},
            "cuda_peak_bytes": (
                api.max_memory_allocated(self.device) if api is not None else 0
            ),
            "cuda_peak_reserved_bytes": (
                api.max_memory_reserved(self.device) if api is not None else 0
            ),
            "pinned_host_bytes": host_stats.get("allocated_bytes.current"),
            "pinned_host_peak_bytes": host_stats.get("allocated_bytes.peak"),
            "cpu_weight_versions": len(self.weights.states),
            "model_cache": dict(self.cache, resident=len(self.inference_models), active=len(self.live_versions()),
                                disk_reads=self.weights.disk_reads),
            "live_temp_versions": len(self.active_versions() - self.weights.history),
        }
        if self.device.type == "xpu":
            result["xpu_allocated_bytes"] = api.memory_allocated(self.device)
        if include_learning or advance_interval:
            result["learning"] = self.learning_metrics.report(advance=advance_interval)
        if self.state_graphs is not None:
            frozen = self.frozen_stats
            result["cuda_graphs"] = dict(
                state=self.state_graphs.stats.report(self.frozen_bucket_stats, frozen),
                bucket_switches=self.bucket_switches,
                frozen_bucket_switches=self.frozen_bucket_switches,
            )
            result["cuda_graphs"]["frozen"] = dict(**frozen.report(), switches=self.frozen_switches)
            if self.frozen_bucket_graphs is not None or self.frozen_bucket_switches:
                result["cuda_graphs"]["frozen_bucket"] = dict(
                    **self.frozen_bucket_stats.report(),
                    switches=self.frozen_bucket_switches,
                )
        if self.profile.enabled and (include_learning or advance_interval):
            result["profile_gpu"] = self.profile.report()
        return result

    def snapshot(self):
        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().to(device="cpu", copy=True)
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu(v) for v in value]
            return value

        if self.device_api is not None:
            self.device_rng[f"{self.device.type}_rng"] = self.device_api.get_rng_state_all()
        return {
            "model": cpu(self.model.state_dict()),
            "optimizer": cpu(self.optimizer_snapshot()),
            "torch_rng": torch.get_rng_state(),
            **self.device_rng,
            "stats": self.report(include_learning=True),
            "weights": self.weights.snapshot(self.live_versions()),
        }


class InferenceWaves:
    """多槽异步推理流水线，共享同一推理流。D2H 完成后原槽才能复用。"""

    def __init__(self, executor, pool, progress=None, *, slots=None):
        self.executor, self.pool = executor, pool
        self.progress = progress if progress is not None else Progress()
        configured = getattr(getattr(executor, "config", None), "wave_slots", 2)
        default_slots = configured if isinstance(configured, int) else 2
        self.slots = max(2, int(slots if slots is not None else default_slots))
        self.pending = {}
        self.submitting = None

    def diagnostic(self):
        batches = [item[2] for item in self.pending.values()]
        if self.submitting is not None:
            batches.append(self.submitting)
        return [
            dict(
                slot=b.slot,
                version=b.desc.version,
                count=b.count,
                n=b.desc.n,
                m=b.desc.m,
            )
            for b in batches
        ]

    def finish(self, slot):
        event, complete, batch = self.pending[slot]
        with batch:
            if event is not None and not event.query():
                with self.executor.profile.stage("inference.wait_ready"):
                    event.synchronize()
            with self.executor.profile.stage("inference.reply"):
                complete()
        del self.pending[slot]
        self.progress.waves += 1
        self.progress.inference = bool(self.pending)

    def drain(self):
        for slot in list(self.pending):
            self.finish(slot)

    def step(self, wait_ms):
        for slot, (event, *_) in list(self.pending.items()):
            if event is None or event.query():
                self.finish(slot)
        if len(self.pending) == self.slots:
            self.finish(next(iter(self.pending)))
        slot = next(i for i in range(self.slots) if i not in self.pending)
        ex = self.executor
        batch = self.pool.take_requests(
            ex.config.inference_batch,
            0 if self.pending else wait_ms,
            profile=ex.profile,
            published=ex.published,
            slot=slot,
            prefetch=bool(self.pending),
        )
        if batch is None:
            if self.pending:
                self.finish(next(iter(self.pending)))
            return
        self.submitting = batch
        with ex.profile.stage("runtime.inference"):
            ex.bind(batch)
            if self.pending:
                ex.stats["overlapped_waves"] += 1
            self.progress.inference = 1
            event, complete = ex.infer(batch, asynchronous=True)
            self.pending[slot] = event, complete, batch
            self.submitting = None


class Local(DeviceQueue):
    """协调线程只提交直接数组引用，GPU 主线程在批次边界执行。"""

    def __init__(self, pool, progress=None):
        super().__init__(pool, progress)
        self.updating = None
        self.learn_stream = None
        self.eval_stream = None

    def fail(self, error):
        super().fail(error)
        if self.updating is not None:
            # 挂起生成器持有锁页张量。先唤醒协调器提交错误记录，避免清理时再次触碰失效的 CUDA。
            _, _, future, _ = self.updating
            future.set_exception(error)

    def execute_one(self, executor, waves=None):
        if self.updating is not None:
            steps, ready, future, size = self.updating
            if not ready.query():
                return
            try:
                with executor.device_api.stream(self.learn_stream):
                    ready = next(steps, None)
                if ready is None:
                    self.updating = None
                    self.progress.updates += 1
                    self.progress.learning = 0
                    future.set_result({"stats": executor.report(), "samples": size})
                    self.pool.wake_records()
                else:
                    self.updating = steps, ready, future, size
            except BaseException as error:
                self.updating = None
                future.set_exception(error)
                raise
            return
        try:
            op, payload, future = self.commands.get_nowait()
        except Empty:
            return
        try:
            self.progress.evaluating = op in ("round_infer", "round_models")
            rounds = payload.get("rounds")
            if rounds is not None:
                started = time.perf_counter()
            self.progress.transfer = op in ("publish", "snapshot", "bootstrap")
            # 发布创建独立的冻结副本，评测持有独立的模型与上下文，均不影响已提交的推理波。
            if waves is not None and op not in (
                "learn",
                "stats",
                "evaluation",
                "archive",
                "publish",
                "round_models",
                "round_infer",
            ):
                waves.drain()
            if op == "learn":
                self.progress.learning = 1
                if executor.device_api is not None:
                    api = executor.device_api
                    if self.learn_stream is None:
                        self.learn_stream = api.Stream(device=executor.device)
                    self.learn_stream.wait_stream(api.current_stream(executor.device))
                    steps = executor.update_steps(payload["batch"])
                    with api.stream(self.learn_stream):
                        ready = next(steps, None)
                    if ready is not None:
                        self.updating = steps, ready, future, len(payload["batch"])
                        return
                else:
                    executor.update(payload["batch"])
                result = {"stats": executor.report(), "samples": len(payload["batch"])}
            elif op == "inference_model_limit":
                executor.trim_inference_models(payload["value"])
                executor.config.inference_model_limit = payload["value"]
                result = None
            elif op == "learning_rate":
                executor.config.learning_rate = payload["value"]
                for group in executor.optimizer.param_groups:
                    group["lr"] = executor.scheduled_lr()
                result = None
            elif op == "bootstrap":
                from ..model import collate_states

                with torch.inference_mode():
                    model = executor.inference_model(executor.published)
                    _, logits, _ = model.encode(
                        *collate_states([payload["state"]], executor.device)
                    )
                    result = logits.softmax(-1)[0].tolist()
            elif op == "publish":
                executor.publish(payload["version"])
                result = None
            elif op == "archive":
                executor.weights.archive(payload["version"])
                result = None
            elif op == "release":
                for lane in payload["lanes"]:
                    executor.release(lane)
                result = None
            elif op == "drain":
                while (
                    batch := self.pool.take_requests(
                        executor.config.inference_batch,
                        0,
                        profile=executor.profile,
                        published=executor.published,
                        drain=True,
                    )
                ) is not None:
                    with batch:
                        executor.bind(batch)
                        self.progress.inference = 1
                        executor.infer(batch)
                        self.progress.inference = 0
                        self.progress.waves += 1
                result = None
            elif op == "snapshot":
                result = executor.snapshot()
            elif op == "evaluation":
                # 已发布的 CPU 权重不可变；评测持有引用，不暂停原生池或复制回放。
                result = {
                    "version": executor.published,
                    "model": executor.weights.get(executor.published),
                }
            elif op == "round_models":
                from ..evaluation import load

                api = executor.device_api
                with torch.random.fork_rng(
                    devices=[executor.device] if api is not None else [],
                    device_type=executor.device.type,
                ):
                    result = [
                        load(path, executor.device) for _, path in payload["paths"]
                    ]
                if api is not None:
                    if self.eval_stream is None:
                        self.eval_stream = api.Stream(device=executor.device)
                    self.eval_stream.wait_stream(api.current_stream(executor.device))
            elif op == "round_infer":
                api = executor.device_api
                if api is not None:
                    if self.eval_stream is None:
                        self.eval_stream = api.Stream(device=executor.device)
                    with api.stream(self.eval_stream):
                        result = payload["runner"].infer(payload["batch"])
                else:
                    result = payload["runner"].infer(payload["batch"])
            elif op == "stats":
                # 只有定期状态刷新才切分区间。学习回执跳过统计，保存快照只读取。
                result = executor.report(advance_interval=True)
            else:
                raise ValueError(f"未知 GPU 控制: {op}")
            if rounds is not None:
                rounds.charge(op, started)
            future.set_result(result)
            if op == "learn":
                self.progress.updates += 1
                self.progress.learning = 0
                self.pool.wake_records()
            elif op == "round_infer":
                self.progress.evaluations += 1
        except BaseException as error:
            future.set_exception(error)
            # 评测取权重失败由调度器报告，不终止训练执行循环。
            if op not in (
                "evaluation",
                "round_models",
                "round_infer",
            ) or not isinstance(error, Exception) or cuda_fault(error):
                raise
        finally:
            self.progress.evaluating = self.progress.transfer = 0


class TorchExecution:
    """PyTorch 独占设备，统一服务 CUDA、ROCm、XPU 和 CPU 的推理波与学习控制。"""

    def __init__(self, directory, config, initial):
        self.executor = Executor(directory, config, initial)
        self.trace = None

    def describe(self):
        return {**self.executor.model.description(), **self.executor.runtime}

    def connect(self, pool, progress):
        self.local = Local(pool, progress)
        self.waves = InferenceWaves(self.executor, pool, self.local.progress)
        self.trace = TraceWindow(self.executor.profile, self.executor.device)
        return self.local

    def step(self):
        ex = self.executor
        self.trace.step(ex.stats)
        with ex.profile.stage("runtime.loop"):
            wait_ms = 1 if self.local.updating is not None else 1000
            self.waves.step(wait_ms if self.local.commands.empty() else 0)
            with ex.profile.stage("runtime.control"):
                self.local.execute_one(ex, self.waves)
        self.trace.complete(ex.stats)

    def diagnostic(self):
        return dict(
            learning=self.local.updating is not None,
            graphs=self.executor.state_graphs is not None,
            batches=self.waves.diagnostic(),
        )

    def close(self, stats):
        if self.trace is not None:
            self.trace.close(self.executor.stats)
        if self.executor.profile.enabled:
            stats["profile_gpu"] = self.executor.profile.report()
