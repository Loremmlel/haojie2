"""单芯片 JAX TPU 设备执行。主机保留 PyTorch v9 状态和冻结槽，复用同一个 Rust 线程池。"""

from dataclasses import astuple, replace
from functools import lru_cache
import time

import numpy as np
import torch

from ...model import ModelConfig, collate_states
from ...native import ENTITY_WIDTH, POLICY_WIDTH, FrozenHead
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
    from .network import infer

    config = ModelConfig(*architecture)
    return jax.jit(lambda params, ts: infer(config, params, ts))


def _dispatch(model, ts):
    from .network import put

    if getattr(model, "_jax_params", None) is None:
        model._jax_params = put(dict(model.named_parameters(), kind_table=model.kind_table))
    result = _compiled(astuple(model.config))(model._jax_params, put(ts))
    result.copy_to_host_async()
    return result, ts[0].shape[1]


class Pending:
    """让原有多槽队列在 TPU 计算期间准备下一批。结果和冻结策略头一直借到回填结束。"""

    def __init__(self, result):
        self.query = result.is_ready
        self.synchronize = result.block_until_ready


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
    with owner.profile.stage("inference.state.native_pack"):
        tensors = owner.packed_inputs.prepare(batch)
    group, _ = owner._count_batch(d.version, b)
    if owner.profile.enabled:
        owner.profile.observe("state.batch", b)
        owner.profile.observe("state.elements", d.entities)
        owner.profile.observe("state.records", d.records)
        owner.profile.observe("state.attention_pairs", d.pairs)
        owner.profile.observe("state.padded_rows", tensors[0].shape[0])
        owner.profile.observe("state.padded_pairs", tensors[0].shape[0] * tensors[0].shape[1] ** 2)
    with owner.profile.stage("inference.state.network_submit"):
        result, n = _dispatch(model, tensors)
    owner.stats["inference_roots"] += b - d.boundaries
    owner.stats["inference_values"] += d.boundaries
    owner.stats["inference_batches"] += 1

    def finish():
        with owner.profile.stage("inference.state.return"):
            data = np.asarray(result)[:b]
            if d.boundaries == b:
                batch.reply_values(np.ascontiguousarray(data[:, :4]), head)
            else:
                offset = 4 + n * ENTITY_WIDTH
                out = np.empty(batch.shape, dtype=np.float32)
                split = 4 + d.n * ENTITY_WIDTH
                out[:, :split] = data[:, :split]
                out[:, split:] = data[:, offset : offset + d.m * POLICY_WIDTH]
                batch.reply(out, head)
        elapsed = time.perf_counter() - start
        if owner.profile.enabled and group:
            owner.profile.observe(f"state.service_us.{group}", round(elapsed * 1e6))
        owner.stats["inference_seconds"] += elapsed

    if asynchronous:
        return Pending(result), finish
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

    def update(self, batch):
        self.learner.update(batch)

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
