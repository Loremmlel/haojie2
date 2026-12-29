"""单芯片 JAX TPU 设备执行。主机保留 PyTorch v9 状态和冻结槽，复用同一个 Rust 线程池。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, replace
from functools import lru_cache
import time

import numpy as np
import torch

from ...model import ModelConfig, collate_states
from ...native import FrozenHead
from ...runtime.gpu import Executor, TorchExecution
from .batch import CPU, InferenceInputs, pad_states


def check_device():
    try:
        import jax
        import jax.numpy as jnp

        devices = jax.local_devices(backend="tpu")
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(f"无法初始化 JAX TPU，请检查 TPU 分配及 jax[tpu] 安装：{exc}") from exc
    if len(devices) != 1 or jax.device_count("tpu") != 1 or jax.default_backend() != "tpu":
        raise RuntimeError("当前 JAX 后端要求单芯片 TPU，不能降级到 CPU 或忽略其他芯片")
    x = jnp.ones((32, 32), dtype=jnp.bfloat16)
    result = x @ x
    if result.dtype != jnp.bfloat16 or not np.all(np.asarray(result) == 32):
        raise RuntimeError("TPU BF16 矩阵乘法验证失败")
    return dict(
        backend="tpu",
        graph_mode="jax-jit",
        jax_version=jax.__version__,
        tpu_kind=devices[0].device_kind,
        bf16_mode="native",
    )


@lru_cache(maxsize=8)
def _compiled(architecture):
    import jax
    from .network import infer, unpack_inputs

    config = ModelConfig(*architecture)
    return jax.jit(
        lambda params, ts, layout: infer(config, params, unpack_inputs(ts, layout) if layout else ts),
        static_argnums=(2,),
    )


def _parameters(model):
    from .network import put

    if getattr(model, "_jax_params", None) is None:
        model._jax_params = put(dict(model.named_parameters(), kind_table=model.kind_table))
    return model._jax_params


def _dispatch(model, ts):
    from .network import as_np

    result = _compiled(astuple(model.config))(_parameters(model), tuple(map(as_np, ts)), None)
    result.copy_to_host_async()
    return result, ts[0].shape[1]


class Pending:
    """把 JAX 结果接入推理和学习共用的完成事件接口。"""

    def __init__(self, result):
        self.query = result.is_ready
        self.synchronize = result.block_until_ready


class PendingDispatch:
    """拼批线程完成提交后，仍要等待设备执行。提交异常交给设备主线程处理。"""

    def __init__(self, future):
        self.future = future

    def query(self):
        return self.future.done() and self.future.result()[0].is_ready()

    def synchronize(self):
        self.future.result()[0].block_until_ready()


@torch.no_grad()
def infer_batch(owner, batch, *, asynchronous=False):
    start = time.perf_counter()
    d, b = batch.desc, batch.count
    model = owner.inference_model(d.version)
    head = getattr(model, "_frozen_head", None)
    if head is None or head.version != d.version:
        head = model._frozen_head = FrozenHead(d.version, model.policy_weights())
    if not hasattr(owner, "packed_inputs"):
        owner.packed_inputs = InferenceInputs(owner.config.inference_batch, owner.config.wave_slots)
    # 主线程固定参数与策略头。即使等待拼批时模型槽被淘汰，任务也不再查询或读取该槽。
    params = _parameters(model)
    forward = _compiled(astuple(model.config))
    submitted = time.perf_counter()

    def submit():
        begin = time.perf_counter()
        tensors, layout = owner.packed_inputs.prepare(batch)
        packed = time.perf_counter()
        result = forward(params, tensors, layout)
        result.copy_to_host_async()
        return result, layout[0][1][:2], layout[2][1][1], begin, packed, time.perf_counter()

    workers = getattr(owner, "dispatchers", None)
    future = workers.submit(submit) if asynchronous and workers is not None else None
    ready = None if future is not None else submit()
    group, _ = owner._count_batch(d.version, b)
    if owner.profile.enabled:
        owner.profile.observe("state.batch", b)
        owner.profile.observe("state.elements", d.entities)
        owner.profile.observe("state.records", d.records)
        owner.profile.observe("state.attention_pairs", d.pairs)
    owner.stats["inference_roots"] += b - d.boundaries
    owner.stats["inference_values"] += d.boundaries
    owner.stats["inference_batches"] += 1

    def finish():
        result, (rows, n), m, begin, packed, sent = future.result() if future else ready
        if owner.profile.enabled:
            # 并行阶段按每批耗时统计，不累计到主线程的互斥时间。
            owner.profile.observe("state.padded_rows", rows)
            owner.profile.observe("state.padded_pairs", rows * n * n)
            owner.profile.observe("state.dispatch_wait_us", round((begin - submitted) * 1e6))
            owner.profile.observe("state.pack_us", round((packed - begin) * 1e6))
            owner.profile.observe("state.submit_us", round((sent - packed) * 1e6))
        with owner.profile.stage("inference.state.return"):
            # Rust 直接按设备跨度读取有效列，跳过填充和纯价值行的策略上下文。
            batch.reply(np.asarray(result)[:b], head, padded=(n, m))
        elapsed = time.perf_counter() - start
        if owner.profile.enabled and group:
            owner.profile.observe(f"state.service_us.{group}", round(elapsed * 1e6))
        owner.stats["inference_seconds"] += elapsed

    if asynchronous:
        return (PendingDispatch(future) if future else Pending(ready[0])), finish
    finish()


class JaxExecutor(Executor):
    def __init__(self, directory, config, initial):
        runtime = check_device()
        from .learner import Learner

        # 只在 CPU 构造规范的 BF16/FP32 状态、完成旧版升级和 AdamW 参数名校验。
        super().__init__(directory, replace(config, device="cpu"), initial)
        self.config = config
        self.graphs.runtime.update(runtime)
        self.learner = Learner(self)

    infer = infer_batch

    def _retire(self, version, live):
        slot = self.inference_models[version]
        if getattr(slot, "_jax_params", None) is not None:
            import jax

            # 确认异步上传已经读完主机参数，之后才可覆盖这个冻结槽。
            jax.block_until_ready(slot._jax_params)
            slot._jax_params = None
        super()._retire(version, live)

    def update_steps(self, batch):
        return self.learner.update_steps(batch)

    def bootstrap(self, state):
        out, _ = _dispatch(
            self.inference_model(self.published),
            pad_states(collate_states([state], CPU), min(4, self.config.inference_batch)),
        )
        return np.asarray(out)[0, 1:4].tolist()

    def publish(self, version):
        if hasattr(self, "learner"):
            self.learner.download(optimizer=False)
        super().publish(version)

    def snapshot(self):
        self.learner.download(optimizer=True)
        return super().snapshot()


class JaxExecution(TorchExecution):
    executor_type = JaxExecutor

    def connect(self, pool, progress):
        local = super().connect(pool, progress)
        self.executor.dispatchers = ThreadPoolExecutor(
            max_workers=min(3, self.waves.slots), thread_name_prefix="haojie-tpu"
        )
        self.executor.learn_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haojie-learn")
        return local

    def close(self, stats):
        for name in ("dispatchers", "learn_worker"):
            workers = getattr(self.executor, name, None)
            if workers is not None:
                workers.shutdown(wait=True, cancel_futures=True)
        super().close(stats)
