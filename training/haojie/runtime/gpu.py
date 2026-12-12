"""单进程 GPU 所有者与本地控制队列；原生线程池直接供给神经请求。"""

import copy
from collections import deque
from concurrent.futures import Future
from queue import Queue, Empty
from pathlib import Path

import torch

from .compute import Compute
from .state_graph import DecodeGraphs, StateGraphs
from .storage import Weights

GPU_KEYS = (
    "updates",
    "trained_samples",
    "value_samples",
    "course_value_samples",
    "soft_value_samples",
    "weighted_value_samples",
    "consistency_samples",
    "source_labels",
    "action_labels",
    "parameter_labels",
    "effective_lr",
    "inference_roots",
    "inference_values",
    "inference_decodes",
    "inference_batches",
    "inference_waves",
    "overlapped_waves",
    "reused_encodes",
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
            self.restore_optimizer(initial["optimizer"])
        if initial["torch_rng"] is not None:
            torch.set_rng_state(initial["torch_rng"])
        if self.device.type == "cuda" and initial["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(initial["cuda_rng"])
        self.stats = {k: initial["stats"].get(k, 0) for k in GPU_KEYS if k != "loss"}
        self.contexts, self.inference_models, self.bindings = {}, {}, {}
        self.current_encodings = {}
        self.published = initial["published"]
        self.pending_versions = initial.get("pending_versions", {})
        self.weights = Weights(
            self.models,
            initial["weights"],
            initial["history"],
            resident=self.inference_models,
        )
        self.state_graphs = None
        self.decode_graphs = None
        if initial["optimizer"] is None:
            self.publish(self.published)
        self.state_graphs = StateGraphs.create(
            self.inference_model(self.published), self.device
        )
        self.decode_graphs = DecodeGraphs.create(self.state_graphs)
        self.queued_requests = initial["stats"].get("inference_queue_requests", 0)

    def resolve(self, owner, message):
        previous = self.bindings.get(owner)
        if message["model"] != "current":
            version = int(message["model"])
        elif previous is not None and previous[0] == message["root"]:
            version = previous[1]
        else:
            version = self.published
        if previous is not None and previous[0] != message["root"]:
            self.contexts.pop(owner, None)
            last = self.current_encodings.pop(owner, {})
            older = self.previous_encodings.pop(owner, {})
            self.encoding_bytes.pop(owner, None)
            retained = message.get("retained", ())
            if previous[0][0] == message["root"][0] and previous[1] == version:
                self.previous_encodings[owner] = {
                    (key, version): item
                    for key in retained
                    if (item := last.get((key, version), older.get((key, version))))
                    is not None
                }
                self.encoding_bytes[owner] = sum(
                    item[0][0].nbytes for item in self.previous_encodings[owner].values()
                )
                self.profile.observe("cache.retained_same_version", len(retained))
                self.profile.observe(
                    "cache.retained_encoded", len(self.previous_encodings[owner])
                )
            elif self.profile.enabled and previous[0][0] == message["root"][0]:
                self.profile.observe("cache.retained_other_version", len(retained))
                self.profile.observe(
                    "cache.encoded_other_version",
                    sum(
                        (key, previous[1]) in last or (key, previous[1]) in older
                        for key in retained
                    ),
                )
        self.bindings[owner] = message["root"], version
        self.pending_versions.pop(message["root"][0], None)
        if previous != self.bindings[owner]:
            self.prune_models()
        return version

    def release(self, owner):
        self.bindings.pop(owner, None)
        self.contexts.pop(owner, None)
        self.previous_encodings.pop(owner, None)
        self.current_encodings.pop(owner, None)
        self.encoding_bytes.pop(owner, None)
        self.prune_models()

    def publish(self, version):
        self.published = version
        self.trim_inference_models(self.config.inference_model_limit - 1)
        self.inference_models[version] = copy.deepcopy(self.model).eval()
        if self.state_graphs is not None:
            self.state_graphs.publish(self.model)
        self.prune_models()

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
            "peak_root_tables": self.peak_root_tables,
            "encoding_cache_bytes": sum(self.encoding_bytes.values()),
            "encoding_cache_skips": self.cache_skips,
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
            result["cuda_graphs"] = dict(state=self.state_graphs.stats.report(), decode=self.decode_graphs.stats.report())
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


def resolve_batch(executor, batch):
    with executor.profile.stage("inference.resolve"):
        jobs, versions = [], []
        for request in batch.requests:
            owner = (0, request.lane)
            version = executor.resolve(
                owner,
                {
                    "root": (request.game_id, request.step),
                    "retained": request.retained,
                    "model": "current" if request.model == -1 else request.model,
                },
            )
            jobs.append((version, request, owner))
            versions.append(version)
    return jobs, versions


def infer_batch(executor, batch):
    jobs, versions = resolve_batch(executor, batch)
    outputs = executor.infer(jobs)
    with executor.profile.stage("inference.reply"):
        batch.reply(outputs, versions)
    executor.queued_requests += len(jobs)


class InferenceWaves:
    """两个独立请求槽各占一个 CUDA 流，事件完成才归还该槽的数组和模型引用。"""

    def __init__(self, executor, pool):
        self.executor, self.pool = executor, pool
        self.streams = (
            (
                torch.cuda.current_stream(executor.device),
                torch.cuda.Stream(device=executor.device),
            )
            if executor.device.type == "cuda"
            else ()
        )
        self.pending = {}
        self.submitting = None

    def diagnostic(self):
        # 异步故障只能定位到候选批次。只读请求描述，不再查询已故障的设备或借用数组。
        batches = [item[2] for item in self.pending.values()]
        if self.submitting is not None:
            batches.append(self.submitting)
        return [
            dict(
                slot=batch.slot,
                requests=[
                    dict(op=r.op, sizes=r.sizes, lane=r.lane, game=r.game_id,
                         step=r.step, context=r.context, model=r.model)
                    for r in batch.requests
                ],
            )
            for batch in batches
        ]

    def finish(self, slot):
        event, complete, batch, versions, _models = self.pending[slot]
        with batch:
            if event is not None and not event.query():
                event.synchronize()
            with self.executor.profile.stage("inference.reply"):
                complete(batch, versions)
        del self.pending[slot]
        self.executor.queued_requests += len(versions)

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
            if not self.streams:
                with batch:
                    infer_batch(ex, batch)
                self.submitting = None
                return
            jobs, versions = resolve_batch(ex, batch)
            # 权重在主流上加载和发布。两波可同时借用同一冻结版本。
            models = {v: ex.inference_model(v) for v in dict.fromkeys(versions)}
            # 借用槽按空闲次序轮换，图与静态缓冲始终在各自的流上使用。
            decode = jobs[0][1].op == "decode"
            stream = self.streams[int(decode)]
            if self.pending:
                ex.stats["overlapped_waves"] = ex.stats.get("overlapped_waves", 0) + 1
            for model in models.values():
                if not hasattr(model, "_weights_ready"):
                    model._weights_ready = self.streams[0].record_event()
                ready = model._weights_ready
                if ready is not None:
                    if ready.query():
                        model._weights_ready = None
                    elif decode:
                        stream.wait_event(ready)
            with torch.cuda.stream(stream):
                event, complete = ex.infer(jobs, slot=slot, models=models)
            self.pending[slot] = (event, complete, batch, versions, models)
            self.submitting = None


class Local:
    """协调线程只提交直接数组引用，GPU 主线程在批次边界执行。"""

    def __init__(self, pool):
        self.pool = pool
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
                    executor.release((0, lane))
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
                        infer_batch(executor, batch)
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
                        result = payload["runner"].infer(payload["jobs"])
                else:
                    result = payload["runner"].infer(payload["jobs"])
            elif op == "stats":
                result = executor.report()
            else:
                raise ValueError(f"未知 GPU 控制: {op}")
            future.set_result(result)
            if op == "learn":
                self.pool.wake_records()
        except BaseException as error:
            future.set_exception(error)
            # 评测取权重失败由调度器报告，不终止训练执行循环。
            if op not in (
                "evaluation",
                "round_models",
                "round_infer",
            ) or not isinstance(error, Exception):
                raise
