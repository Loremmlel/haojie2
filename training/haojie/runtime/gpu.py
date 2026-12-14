"""单进程 GPU 所有者与本地控制队列；原生线程池直接供给神经请求。"""

import copy
from collections import deque
from concurrent.futures import Future
from queue import Queue, Empty
from pathlib import Path

import torch

from ..model import Network
from .compute import Compute
from .memory_guard import Progress, cuda_fault
from .state_graph import StateGraphs
from .storage import Weights

GPU_KEYS = (
    "updates",
    "trained_samples",
    "value_samples",
    "course_value_samples",
    "soft_value_samples",
    "weighted_value_samples",
    "consistency_samples",
    "mixed_samples",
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
        self.initialize_network(config.device, initial["model"])
        if initial["optimizer"] is not None:
            self.restore_optimizer(initial["optimizer"], legacy=Network.legacy_key(initial["model"]))
        if initial["torch_rng"] is not None:
            torch.set_rng_state(initial["torch_rng"])
        if self.device.type == "cuda" and initial["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(initial["cuda_rng"])
        self.stats = {k: initial["stats"].get(k, 0) for k in GPU_KEYS if k != "loss"}
        self.inference_models, self.bindings = {}, {}
        self.published = initial["published"]
        self.pending_versions = initial.get("pending_versions", {})
        self.weights = Weights(
            self.models,
            initial["weights"],
            initial["history"],
            resident=self.inference_models,
        )
        self.state_graphs = None
        self.frozen_graphs = None
        self.frozen_version = None
        self.frozen_switches = 0
        self.frozen_oom = False
        if initial["optimizer"] is None:
            self.publish(self.published)
        self.state_graphs = StateGraphs.create(
            self.inference_model(self.published), self.device
        )
        self.queued_requests = initial["stats"].get("inference_queue_requests", 0)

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

    def publish(self, version):
        self.published = version
        self.trim_inference_models(self.config.inference_model_limit - 1)
        self.inference_models[version] = copy.deepcopy(self.model).eval()
        if self.state_graphs is not None:
            self.state_graphs.publish(self.model)
        self.prune_models()

    def bind_frozen_graphs(self, version, model, count):
        # 历史对手和跨发布的在途根共用一个槽。只复制参数，策略头始终取自原冻结网络。
        if self.frozen_graphs is None and not self.frozen_oom:
            try:
                # 发布图的骨架没有绑定 Rust 句柄，不能深拷贝带句柄的冻结网络。
                self.frozen_graphs = StateGraphs(self.state_graphs.model, max_graphs=96)
            except torch.cuda.OutOfMemoryError:
                self.frozen_oom = True
        if self.frozen_graphs is None:
            self.state_graphs.stats.miss("frozen_oom")
            return None
        # 1～3 条的历史批最常复用。发布切换期的较大批量按原形状直接跑，
        # 避免短暂出现的 (B, N, M) 组合挤掉常用图，也不为它们切换槽内权重。
        if count > 3:
            self.frozen_graphs.stats.miss("large_batch")
            return None
        if version != self.frozen_version:
            if not hasattr(model, "_frozen_parameters"):
                model._frozen_parameters = tuple(model.parameters())
            self.frozen_graphs.publish(model)
            self.frozen_version = version
            self.frozen_switches += 1
        return self.frozen_graphs

    def report(self):
        host_stats = (
            torch.cuda.memory.host_memory_stats()
            if self.device.type == "cuda"
            and hasattr(torch.cuda.memory, "host_memory_stats")
            else {}
        )
        result = {
            **self.stats,
            "inference_queue_requests": self.queued_requests,
            "cuda_peak_bytes": (
                torch.cuda.max_memory_allocated() if self.device.type == "cuda" else 0
            ),
            "cuda_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved() if self.device.type == "cuda" else 0
            ),
            "pinned_host_bytes": host_stats.get("allocated_bytes.current"),
            "pinned_host_peak_bytes": host_stats.get("allocated_bytes.peak"),
            "cpu_weight_versions": len(self.weights.states),
            "live_temp_versions": len(self.live_versions() - self.weights.history),
        }
        if self.state_graphs is not None:
            frozen = self.frozen_graphs.stats if self.frozen_graphs is not None else None
            result["cuda_graphs"] = dict(state=self.state_graphs.stats.report(frozen))
            if frozen is not None:
                result["cuda_graphs"]["frozen"] = dict(
                    **frozen.report(), switches=self.frozen_switches
                )
        if self.profile.enabled:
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

        return {
            "model": cpu(self.model.state_dict()),
            "optimizer": cpu(self.optimizer_snapshot()),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None
            ),
            "stats": self.report(),
            "weights": self.weights.snapshot(self.live_versions()),
        }


class InferenceWaves:
    """两个借用槽共享同一推理流。D2H 完成后原槽才能复用。"""

    def __init__(self, executor, pool, progress=None):
        self.executor, self.pool = executor, pool
        self.progress = progress if progress is not None else Progress()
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
        if len(self.pending) == 2:
            self.finish(next(iter(self.pending)))
        slot = int(0 in self.pending)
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


class Local:
    """协调线程只提交直接数组引用，GPU 主线程在批次边界执行。"""

    def __init__(self, pool, progress=None):
        self.pool = pool
        self.progress = progress if progress is not None else Progress()
        self.commands = Queue(maxsize=4)
        self.pending = None
        self.completed = deque()
        self.error = None
        self.updating = None
        self.learn_stream = None
        self.eval_stream = None

    @property
    def learning(self):
        return self.pending is not None

    def submit(self, op, **payload):
        if self.error is not None:
            raise RuntimeError("GPU 执行已停止") from self.error
        future = Future()
        self.commands.put((op, payload, future))
        if self.error is not None:
            raise RuntimeError("GPU 执行已停止") from self.error
        self.pool.wake()
        return future

    def call(self, op, **payload):
        return self.submit(op, **payload).result()

    def learn(self, batch):
        if self.pending is not None:
            raise RuntimeError("上一学习批次尚未确认")
        self.pending = self.submit("learn", batch=batch)

    def collect(self, block=False):
        if self.pending is not None and (block or self.pending.done()):
            self.completed.append(self.pending.result())
            self.pending = None

    def publish(self, version):
        self.call("publish", version=version)

    def fail(self, error):
        self.error = error
        if self.updating is not None:
            # 挂起生成器持有锁页张量。先唤醒协调器提交错误记录，避免清理时再次触碰失效的 CUDA。
            _, _, future, _ = self.updating
            future.set_exception(error)
        while True:
            try:
                _, _, future = self.commands.get_nowait()
            except Empty:
                break
            future.set_exception(error)

    def execute_one(self, executor, waves=None):
        if self.updating is not None:
            steps, ready, future, size = self.updating
            if not ready.query():
                return
            try:
                with torch.cuda.stream(self.learn_stream):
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
                if executor.device.type == "cuda":
                    if self.learn_stream is None:
                        self.learn_stream = torch.cuda.Stream(device=executor.device)
                    self.learn_stream.wait_stream(
                        torch.cuda.current_stream(executor.device)
                    )
                    steps = executor.update_steps(payload["batch"])
                    with torch.cuda.stream(self.learn_stream):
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

                with torch.random.fork_rng(
                    devices=[executor.device] if executor.device.type == "cuda" else []
                ):
                    result = [
                        load(path, executor.device) for _, path in payload["paths"]
                    ]
                if executor.device.type == "cuda":
                    if self.eval_stream is None:
                        self.eval_stream = torch.cuda.Stream(device=executor.device)
                    self.eval_stream.wait_stream(
                        torch.cuda.current_stream(executor.device)
                    )
            elif op == "round_infer":
                if executor.device.type == "cuda":
                    if self.eval_stream is None:
                        self.eval_stream = torch.cuda.Stream(device=executor.device)
                    with torch.cuda.stream(self.eval_stream):
                        result = payload["runner"].infer(payload["batch"])
                else:
                    result = payload["runner"].infer(payload["batch"])
            elif op == "stats":
                result = executor.report()
            else:
                raise ValueError(f"未知 GPU 控制: {op}")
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
