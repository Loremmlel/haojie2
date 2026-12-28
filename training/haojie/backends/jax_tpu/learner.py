"""在 TPU 上保留 FP32 主权重和 AdamW 动量，以 v9 参数名与 PyTorch 往返。"""

import math
import time
import jax
import jax.numpy as jnp
import numpy as np
import torch

from . import Pending, PendingDispatch
from ...runtime.compute import GRADIENT_LIMIT, SPIKE_NORM
from .batch import participates, prepare
from .network import losses, put


class Learner:
    def __init__(self, executor):
        self.executor = executor
        self.names = tuple(executor.master)
        names = {id(p): name for name, p in executor.master.items()}
        self.options = {}
        for group in executor.optimizer.param_groups:
            if group.get("amsgrad") or group.get("maximize"):
                raise ValueError("TPU 只支持训练器使用的标准 AdamW")
            for p in group["params"]:
                self.options[names[id(p)]] = group
        self.steps = {}
        first, second = {}, {}
        for name, p in executor.master.items():
            old = executor.optimizer.state.get(p)
            self.steps[name] = int(old["step"]) if old else 0
            first[name] = old["exp_avg"] if old else torch.zeros_like(p)
            second[name] = old["exp_avg_sq"] if old else torch.zeros_like(p)
        self.state = put((executor.master, first, second))
        self.table = put(executor.model.kind_table)
        self.step = jax.jit(self._step)

    def _step(self, state, batch, settings, table):
        master, m, v = state
        weights = {k: w.astype(jnp.bfloat16) for k, w in master.items()}

        def objective(p):
            return losses(self.executor.model.config, p, batch, table)

        (_, report), grads = jax.value_and_grad(objective, has_aux=True)(weights)
        active = settings[:, 0] > 0
        squared = jnp.stack([jnp.square(grads[k].astype(jnp.float32)).sum() for k in self.names])
        squared = jnp.where(active, squared, 0.0)
        norm = jnp.sqrt(squared.sum())
        scale = jnp.minimum(1.0, GRADIENT_LIMIT / (norm + 1e-6))
        params, mu, nu = {}, {}, {}
        for i, k in enumerate(self.names):
            b1, b2 = self.options[k]["betas"]
            eps = self.options[k]["eps"]
            g = grads[k].astype(jnp.float32) * scale
            mu[k] = jnp.where(active[i], b1 * m[k] + (1.0 - b1) * g, m[k])
            nu[k] = jnp.where(active[i], b2 * v[k] + (1.0 - b2) * g * g, v[k])
            # 学习率、偏差修正与参与标志是动态输入，热调和稀疏标签不会引起重新编译。
            updated = master[k] * settings[i, 3] - settings[i, 1] * mu[k] / (
                jnp.sqrt(nu[k]) / settings[i, 2] + eps
            )
            params[k] = jnp.where(active[i], updated, master[k])
        return (params, mu, nu), jnp.concatenate((report, norm[None], squared))

    def _submit(self, rows, lr):
        start = time.perf_counter()
        batch, enabled, stages = prepare(rows, self.executor.config)
        settings = np.empty((len(self.names), 4), np.float32)
        for i, k in enumerate(self.names):
            group = self.options[k]
            b1, b2 = group["betas"]
            step = self.steps[k] + 1
            settings[i] = (
                participates(k, enabled),
                lr / (1.0 - b1**step),
                math.sqrt(1.0 - b2**step),
                1.0 - lr * group["weight_decay"],
            )
        prepared = time.perf_counter()
        new, info = self.step(self.state, put(batch), jax.device_put(settings), self.table)
        info.copy_to_host_async()
        return info, new, settings, enabled, stages, prepared - start, time.perf_counter() - prepared

    def update_steps(self, rows):
        if not any(r.supervised() for r in rows):
            return
        start = time.perf_counter()
        ex = self.executor
        lr = ex.scheduled_lr()
        # 仍只有一次更新在途。拼批和上传期间设备主线程继续分发推理，发布和保存等待确认。
        worker = getattr(ex, "learn_worker", None)
        if worker is None:
            submitted = self._submit(rows, lr)
            yield Pending(submitted[0])
        else:
            future = worker.submit(self._submit, rows, lr)
            yield PendingDispatch(future)
            submitted = future.result()
        info, new, settings, enabled, stages, packed, sent = submitted
        if ex.profile.enabled:
            ex.profile.observe("training.prepare_us", round(packed * 1e6))
            ex.profile.observe("training.submit_us", round(sent * 1e6))
        with ex.profile.stage("training.jax_result"):
            metrics = np.asarray(info)
            if not np.isfinite(metrics).all():
                raise FloatingPointError("TPU 损失或梯度非有限")
            self.state = jax.block_until_ready(new)
        for i, k in enumerate(self.names):
            if settings[i, 0]:
                self.steps[k] += 1
        for group in ex.optimizer.param_groups:
            group["lr"] = lr
        fields = (
            "policy",
            "value",
            "auxiliary",
            "terminal",
            "bootstrap",
            "consistency",
            "units",
            "policy_entropy",
        )
        total, gradient = float(metrics[0]), float(metrics[9])
        terms = dict(zip(fields, metrics[1:9].tolist(), strict=True))
        shares = None
        active = []
        if gradient > max(SPIKE_NORM, ex.learning_metrics.peaks.get("gradient_norm", 0.0)):
            active = [k for k in self.names if participates(k, enabled)]
            shares = metrics[10:][settings[:, 0] > 0]
        ex.record_update(rows, lr, stages, total, gradient, terms, active, shares)
        ex.stats["learning_seconds"] += time.perf_counter() - start

    @torch.no_grad()
    def download(self, *, optimizer):
        # 短期发布仅回传主权重；保存时才同步两份较大的动量。
        ex = self.executor
        state = jax.device_get(self.state if optimizer else self.state[:1])
        for name, p in ex.master.items():
            p.copy_(torch.from_numpy(np.array(state[0][name], copy=True)))
            if not optimizer or not self.steps[name]:
                continue
            ex.optimizer.state[p] = dict(
                step=torch.tensor(float(self.steps[name]), dtype=torch.float32),
                # XLA 可按列导出矩阵，CUDA 融合 AdamW 要求动量和主权重布局一致。
                exp_avg=torch.from_numpy(np.array(state[1][name], copy=True, order="C")),
                exp_avg_sq=torch.from_numpy(np.array(state[2][name], copy=True, order="C")),
            )
        ex.sync_compute_weights()
