"""单进程 GPU 所有者与本地控制队列；原生线程池直接供给神经请求。"""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue, Empty
from pathlib import Path
from threading import get_native_id

import torch

from ..model import Network
from ..profiling import Profile
from .compute import Compute, validate_weights
from .memory_guard import Progress, cuda_fault
from .state_graph import FrozenRows, StateGraphs
from .storage import Weights
from .versions import FrozenVersions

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
        # 恢复参数组时就需要已完成步数。用户可能在第一次更新之前立即保存。
        self.stats = {k: initial["stats"].get(k, 0) for k in GPU_KEYS if k != "loss"}
        if initial["optimizer"] is not None:
            validate_weights(initial["model"], master=initial["optimizer"]["master"])
            for weights in initial["weights"].values():
                validate_weights(weights)
        self.initialize_network(config.device, initial["model"])
        if self.device.type == "cuda":
            self.learn_profile = Profile()
        if initial["optimizer"] is not None:
            self.restore_optimizer(initial["optimizer"], legacy=Network.legacy_key(initial["model"]))
        if initial["torch_rng"] is not None:
            torch.set_rng_state(initial["torch_rng"])
        if self.device.type == "cuda" and initial["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(initial["cuda_rng"])
        self.models = FrozenVersions(
            self.model, Weights(Path(directory) / "models", initial["weights"], initial["history"]),
            limit=config.inference_model_limit, published=initial["published"],
            pending=initial.get("pending_versions", {}),
        )
        self.init_graphs(training=True)
        if initial["optimizer"] is None:
            self.models.publish(self.models.published, self.model)
        # 续训时发布版可能落后于学习器，图槽从实际发布权重初始化。
        self.state_graphs = StateGraphs.create(self.models[self.models.published], self.device)
        if self.state_graphs is not None:
            self.bucket_version = self.models.published
            if config.inference_batch >= 4:
                try:
                    self.row_graphs = FrozenRows(self.state_graphs.model)
                except torch.cuda.OutOfMemoryError:
                    # 建池前确定可用的合批方式。显存不足时保持原来的单版本调度。
                    self.row_graphs = None
        self.queued_requests = initial["stats"].get("inference_queue_requests", 0)

    def bind(self, batch):
        self.models.bind(batch)
        self.queued_requests += batch.count

    def publish(self, expected):
        # 完成学习回执后才可发布，协调器不能替学习器指定版本。
        version = self.stats["updates"]
        if expected != version:
            raise RuntimeError(f"发布回执为第 {expected} 步，设备已完成第 {version} 步")
        self.models.publish(version, self.model)
        # 下一批再按根版本切换，发布时可能仍有旧根排队。
        if self.bucket_version == version:
            self.bucket_version = None

    def report(self, *, include_learning=False, advance_interval=False):
        host_stats = (
            torch.cuda.memory.host_memory_stats()
            if self.device.type == "cuda"
            and hasattr(torch.cuda.memory, "host_memory_stats")
            else {}
        )
        result = {
            **self.stats,
            "inference_queue_requests": self.queued_requests,
            "inference_mix": {k: dict(v) for k, v in self.batch_mix.items()},
            "cuda_peak_bytes": (
                torch.cuda.max_memory_allocated() if self.device.type == "cuda" else 0
            ),
            "cuda_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved() if self.device.type == "cuda" else 0
            ),
            "pinned_host_bytes": host_stats.get("allocated_bytes.current"),
            "pinned_host_peak_bytes": host_stats.get("allocated_bytes.peak"),
            **self.models.report(),
        }
        if include_learning or advance_interval:
            result["learning"] = self.learning_metrics.report(advance=advance_interval)
        if self.state_graphs is not None:
            frozen = self.frozen_stats
            rows = (self.row_graphs.stats,) if self.row_graphs is not None else ()
            result["cuda_graphs"] = dict(
                state=self.state_graphs.stats.report(frozen, *rows),
                bucket_switches=self.bucket_switches,
            )
            switches = self.row_graphs.switches if self.row_graphs is not None else 0
            result["cuda_graphs"]["frozen"] = dict(
                **frozen.report(*rows), switches=self.frozen_switches + switches
            )
            if rows:
                result["cuda_graphs"]["mixed"] = dict(**rows[0].report(), switches=switches)
        if self.profile.enabled and (include_learning or advance_interval):
            result["backend"] = self.device.type
            result["graph_mode"] = "cuda-graph" if self.state_graphs is not None else "eager"
            result["profile_gpu"] = self.profile_report()
        return result

    def profile_report(self):
        # 仅在学习线程完成后合并。两条线程的阶段名、采样序列和事件栈相互独立。
        report = self.profile.report()
        if self.learn_profile is not self.profile:
            learn = self.learn_profile.report()
            for field in ("host_stages", "stream_stages", "sampling", "observations"):
                report[field].update(learn[field])
            report["pending_events"] += learn["pending_events"]
        return report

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
            "stats": self.report(include_learning=True),
            "weights": self.models.snapshot(),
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
                version=list(b.versions) if getattr(b, "versions", None) is not None else b.desc.version,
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
        if len(self.pending) == 2:
            self.finish(next(iter(self.pending)))
        slot = int(0 in self.pending)
        ex = self.executor
        batch = self.pool.take_requests(
            ex.config.inference_batch,
            0 if self.pending else wait_ms,
            profile=ex.profile,
            published=ex.models.published,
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
    """CUDA 学习独占一个线程与流。一次只允许一个更新在途，期间主线程只推进冻结推理。"""

    def __init__(self, pool, progress=None):
        self.pool = pool
        self.progress = progress if progress is not None else Progress()
        self.commands = Queue(maxsize=4)
        self.pending = None
        self.error = None
        self.updating = None
        self.learner = None
        self.learn_thread_id = None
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
            result = self.pending.result()
            self.pending = None
            return result

    def fail(self, error):
        self.error = error
        if self.updating is not None:
            # 先唤醒协调器，故障收尾时再等学习线程退出。
            _, future, _ = self.updating
            future.set_exception(error)
        while True:
            try:
                _, _, future = self.commands.get_nowait()
            except Empty:
                break
            future.set_exception(error)

    def close(self):
        if self.learner is not None:
            self.learner.shutdown()
            if self.updating is not None:
                self.updating[0].result()

    def _update(self, executor, batch):
        self.learn_thread_id = get_native_id()
        with torch.cuda.stream(self.learn_stream), executor.capture_guard:
            executor.update(batch)

    def execute_one(self, executor, waves=None):
        if self.updating is not None:
            work, future, size = self.updating
            if not work.done():
                return
            self.updating = None
            try:
                work.result()
                result = {"stats": executor.report(), "samples": size}
            except BaseException as error:
                future.set_exception(error)
                raise
            self.progress.updates += 1
            self.progress.learning = 0
            future.set_result(result)
            self.pool.wake_records()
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
                "freeze",
                "archived",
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
                        self.learner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haojie-learn")
                    # 上次发布可能还在从学习器复制权重。覆盖学习参数前等它读完。
                    self.learn_stream.wait_stream(
                        torch.cuda.current_stream(executor.device)
                    )
                    executor.learn_profile.annotate = executor.profile.annotate
                    work = self.learner.submit(self._update, executor, payload["batch"])
                    self.updating = work, future, len(payload["batch"])
                    return
                executor.update(payload["batch"])
                result = {"stats": executor.report(), "samples": len(payload["batch"])}
            elif op == "inference_model_limit":
                executor.models.resize(payload["value"])
                result = None
            elif op == "learning_rate":
                executor.config.learning_rate = payload["value"]
                for group in executor.optimizer.param_groups:
                    group["lr"] = executor.scheduled_lr()
                result = None
            elif op == "bootstrap":
                from ..model import collate_states

                with torch.inference_mode():
                    model = executor.models[executor.models.published]
                    _, logits, _ = model.encode(
                        *collate_states([payload["state"]], executor.device)
                    )
                    result = logits.softmax(-1)[0].tolist()
            elif op == "publish":
                executor.publish(payload["version"])
                result = None
            elif op == "archived":
                executor.models.archived(payload["version"])
                result = None
            elif op == "release":
                executor.models.release(payload["lanes"])
                result = None
            elif op == "drain":
                while (
                    batch := self.pool.take_requests(
                        executor.config.inference_batch,
                        0,
                        profile=executor.profile,
                        published=executor.models.published,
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
            elif op == "freeze":
                result = executor.models.freeze()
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
            # 评测取权重失败由调度器报告。归档同步等待 freeze，失败时由协调器停止训练。
            if op not in (
                "freeze",
                "round_models",
                "round_infer",
            ) or not isinstance(error, Exception) or cuda_fault(error):
                raise
        finally:
            self.progress.evaluating = self.progress.transfer = 0
