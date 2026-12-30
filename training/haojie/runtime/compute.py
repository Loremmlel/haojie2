"""学习侧的网络初始化、监督目标、优化器与检查点数值约束。"""

import time
import math
from itertools import chain

import torch
from torch.nn import functional as F

from ..backends import xpu
from ..model import (
    ModelConfig,
    Network,
    collate_states,
    collate_options,
    device_for_bf16,
)
from ..native import check_option_indices
from ..profiling import Profile
from .config import default_qkv_grad_limit
from .inference import Inference

# 只对普通策略行施加轻量熵正则，根胜招和内部证明均保持原监督。
POLICY_ENTROPY = 0.002
GRADIENT_LIMIT = 1.0
# 只在裁剪后保留不足十分之一、且刷新本区间峰值时查看参数分布。
SPIKE_NORM = GRADIENT_LIMIT * 10


def unit_objective(errors, valid, sides, attacks):
    """等权合并逐单位均值和单位、可攻击关系的联合均值。"""
    base = (errors * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    # 只计有未来标签的在场来源和目标，排除友疗、基地、中立单位和反应快照。
    sources = valid & (sides > 0)
    hits = ((attacks != 0) & sources.unsqueeze(-1)).sum(1, dtype=torch.float32)
    # 每条边只追加一次目标单位的真实误差，局面内归一。孤立的一条边不会独占半份梯度。
    weights = valid + hits * (valid & (sides < 0))
    combined = (errors * weights).sum(-1) / weights.sum(-1).clamp_min(1)
    count = valid.any(-1).sum().clamp_min(1)
    return (base.sum() / count + combined.sum() / count) * .5


class LearningMetrics:
    """设备线程按完成的更新累计。只保留本次状态区间见到的终局编号。"""

    def __init__(self):
        self.counts = dict(steps=0, clipped=0, terminal_samples=0, terminal_games=0,
                           terminal_steps=0, single_game_steps=0)
        self.sums = dict.fromkeys(("value", "terminal", "terminal_raw", "consistency", "bootstrap",
                                   "gradient_norm", "gradient_scale"), 0.)
        self._start_interval()

    def _start_interval(self):
        self.start = self.counts.copy()
        self.subtotals = dict.fromkeys(self.sums, 0.)
        self.peaks = {}
        self.spike = None
        self.games = set()

    def add(self, batch, loss, *, spike=None):
        # 缺失局号仍计样本，不能据此认定整批真值都来自同一局。
        terminal = [s.terminal_game for s in batch if s.terminal and not s.course and s.value_weight > 0]
        games = set(terminal)
        counts = self.counts
        counts["steps"] += 1
        counts["clipped"] += int(loss["gradient_norm"] > GRADIENT_LIMIT)
        counts["terminal_samples"] += len(terminal)
        counts["terminal_steps"] += int(bool(terminal))
        counts["single_game_steps"] += int(len(games) == 1 and None not in games)
        games.discard(None)
        counts["terminal_games"] += len(games)
        self.games.update(games)
        if spike is not None:
            self.spike = dict(spike, loss=loss.copy(), terminal_games=sorted(games))
        for key in self.sums:
            value = loss[key]
            self.sums[key] += value
            self.subtotals[key] += value
            self.peaks[key] = max(value, self.peaks.get(key, value))

    def report(self, *, advance=False):
        interval = {k: v - self.start[k] for k, v in self.counts.items()}
        steps = interval["steps"]
        interval.update(unique_games=len(self.games),
                        mean={k: v / steps for k, v in self.subtotals.items()} if steps else None,
                        peak=self.peaks.copy() if steps else None)
        if self.spike is not None:
            interval["gradient_spike"] = self.spike
        result = dict(self.counts, sum=self.sums.copy(), interval=interval)
        if advance:
            self._start_interval()
        return result


def _validate_optimizer(state, expected_groups=None):
    """在 AdamW 按顺序配对和自动转换精度之前，检查原始参数与已存在的状态。"""
    master, adamw = state["master"], state["adamw"]
    groups, slots = adamw["param_groups"], adamw["state"]
    if expected_groups is not None and len(groups) != len(expected_groups):
        raise ValueError("AdamW 参数组数量不符")
    seen = set()
    for index, group in enumerate(groups):
        ids = group["params"]
        names = group.get("param_names")
        if expected_groups is not None:
            if names is not None and names != expected_groups[index]:
                raise ValueError("AdamW 参数名称或顺序不符")
            names = expected_groups[index]
        if (names is None or len(names) != len(ids) or any(type(i) is not int for i in ids)
                or ids != list(range(len(seen), len(seen) + len(ids)))):
            raise ValueError("AdamW 参数编号或分组无效")
        for key, name in zip(ids, names, strict=True):
            if name not in master or name in seen:
                raise ValueError(f"AdamW 参数名称无效 {name}")
            seen.add(name)
            param = master[name]
            if (not isinstance(param, torch.Tensor) or param.dtype != torch.float32
                    or not torch.isfinite(param).all()):
                raise ValueError(f"FP32 主权重精度或数值无效 {name}")
            # 未参与学习的分支没有状态，首次出现梯度时才由 AdamW 建立。
            if key not in slots:
                continue
            slot = slots[key]
            step = slot.get("step")
            if (not isinstance(step, torch.Tensor) or step.ndim != 0 or not step.is_floating_point()
                    or not float(step).is_integer() or step < 0):
                raise ValueError(f"AdamW 步数无效 {name}")
            fields = ["exp_avg", "exp_avg_sq"]
            if group.get("amsgrad") or "max_exp_avg_sq" in slot:
                fields.append("max_exp_avg_sq")
            for field in fields:
                value = slot.get(field)
                if (not isinstance(value, torch.Tensor) or value.shape != param.shape
                        or value.dtype != torch.float32 or not torch.isfinite(value).all()
                        or field != "exp_avg" and (value < 0).any()):
                    raise ValueError(f"AdamW 动量无效 {name}.{field}")
    if len(seen) != len(master) or any(type(i) is not int or not 0 <= i < len(master) for i in slots):
        raise ValueError("AdamW 参数编号无效")


def validate_weights(weights):
    marker = Network.any_marker(weights)
    if marker is None:
        raise ValueError("缺少 v9 网络标记")
    for name, value in weights.items():
        if name != marker and (not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16
                               or not torch.isfinite(value).all()):
            raise ValueError(f"BF16 权重精度或数值无效 {name}")


def validate_checkpoint_state(payload):
    """在独立的 CPU 快照上检查写盘数据，失败时保留上一个保存点。"""
    model, optimizer = payload["model"], payload["optimizer"]
    if optimizer is None:
        raise ValueError("检查点缺少 AdamW 学习状态")
    _validate_optimizer(optimizer)
    master = optimizer["master"]
    marker = Network.current_marker(model)
    if (marker is None or set(model) != master.keys() | {marker}
            or any(model[k].shape != p.shape for k, p in master.items())):
        raise ValueError("主权重与模型结构不符")
    for weights in (model, *payload["weights"].values()):
        validate_weights(weights)


class Compute(Inference):
    def scheduled_lr(self):
        steps = self.stats.get("updates", 0)
        divisor = (10 if steps >= 300000 else 3 if steps >= 100000 else 1) if self.config.lr_decay else 1
        return self.config.learning_rate / divisor

    def initialize_network(self, device, weights=None):
        self.profile = Profile()
        self.learning_metrics = LearningMetrics()
        torch.set_num_threads(1)
        torch.manual_seed(self.config.seed)
        self.device = device_for_bf16(device)
        self.model = (
            Network(
                ModelConfig(
                    self.config.width,
                    self.config.layers,
                    self.config.heads,
                    self.config.expansion,
                    self.config.relation_width,
                    self.config.value_width,
                    self.config.value_heads,
                    self.config.aux_width,
                    self.config.unit_width,
                ),
                dtype=torch.float32,
            ).to(self.device)
            if weights is None
            else Network.from_weights(weights, self.device)
        )
        self.master = {
            name: torch.nn.Parameter(p.detach().to(torch.float32, copy=True))
            for name, p in self.model.named_parameters()
        }
        self.model.bfloat16()
        # 记录池与首层注意力在少数位置联合放大反向信号。先按样本限幅，后续仍全局裁剪。
        self.model.blocks[0].qkv_grad_limit = default_qkv_grad_limit(self.model.config.width)
        self.grad_buffers = {}
        embeddings = {
            module.weight
            for module in self.model.modules()
            if isinstance(module, torch.nn.Embedding)
        }
        decay, exempt = [], []
        for name, param in self.model.named_parameters():
            group = exempt if param.ndim <= 1 or param in embeddings else decay
            group.append(self.master[name])
        self.optimizer = torch.optim.AdamW(
            [
                dict(params=decay, weight_decay=0.0001),
                dict(params=exempt, weight_decay=0.0),
            ],
            lr=self.config.learning_rate,
            fused=self.device_api is not None,
        )

    def optimizer_snapshot(self):
        adamw = self.optimizer.state_dict()
        for group, names in zip(adamw["param_groups"], self._optimizer_names(), strict=True):
            group["param_names"] = names
        return {
            "master": {k: v.detach() for k, v in self.master.items()},
            "adamw": adamw,
        }

    def _optimizer_names(self):
        names = {p: k for k, p in self.master.items()}
        return [[names[p] for p in g["params"]] for g in self.optimizer.param_groups]

    @torch.no_grad()
    def restore_optimizer(self, state, *, legacy=None):
        expected = [k for k in self.master
                    if not (legacy and k in Network.additions)
                    and not (legacy == "architecture_v9" and k.startswith("local_policy."))]
        if expected != list(state["master"]):
            raise ValueError("FP32 主权重与网络结构不符")
        names = self._optimizer_names()
        previous = [[n for n in group if n in state["master"]] for group in names]
        _validate_optimizer(state, previous)
        restored = {}
        for name, saved in state["master"].items():
            if legacy:
                saved = Network.migrate_tensor(name, saved)
            if saved.shape != self.master[name].shape:
                raise ValueError(f"主权重形状无效 {name}")
            restored[name] = saved
        adamw = dict(state["adamw"])
        adamw["param_groups"] = [
            dict(g, fused=self.device_api is not None, lr=self.config.learning_rate, param_names=group)
            for g, group in zip(adamw["param_groups"], names, strict=True)
        ]
        if legacy:
            # AdamW 按组而非按名字编号。每组末尾新增的参数都会移动后续组的编号。
            old_names = list(chain.from_iterable(previous))
            mapping = {n: i for i, n in enumerate(chain.from_iterable(names))}
            for group in adamw["param_groups"]:
                group["params"] = [mapping[n] for n in group["param_names"]]
            moments = {}
            for key, slots in adamw["state"].items():
                name = old_names[key]
                moments[mapping[name]] = {
                    field: Network.migrate_tensor(name, v) if field != "step" else v
                    for field, v in slots.items()
                }
            adamw["state"] = moments
        self.optimizer.load_state_dict(adamw)
        for name, saved in restored.items():
            p = self.master[name]
            p.copy_(saved)
            # 早期 TPU 存档可能保存列主序动量，融合 AdamW 要求与当前主权重同布局。
            for key, value in self.optimizer.state.get(p, {}).items():
                if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") and value.stride() != p.stride():
                    self.optimizer.state[p][key] = torch.empty_like(p).copy_(value)
        self.sync_compute_weights()

    @torch.no_grad()
    def sync_compute_weights(self):
        torch._foreach_copy_(list(self.model.parameters()), list(self.master.values()))

    def copy_gradients(self):
        # 未走到的分支必须保留 None，AdamW 才会跳过权衰、动量和步数。
        targets, sources = [], []
        for (name, master), param in zip(
            self.master.items(), self.model.parameters(), strict=True
        ):
            if param.grad is None:
                master.grad = None
                continue
            if name not in self.grad_buffers:
                self.grad_buffers[name] = torch.empty_like(master)
            master.grad = self.grad_buffers[name]
            targets.append(master.grad)
            sources.append(param.grad)
        if targets:
            torch._foreach_copy_(targets, sources)

    def update(self, batch):
        for ready in self.update_steps(batch):
            ready.synchronize()

    def batch_losses(self, batch, *, sample_stream=None):
        """正式更新和离线梯度诊断共享同一次前向的各分项。"""
        with self.profile.stage("training.prepare"):
            tensors = collate_states(
                [b.state for b in batch],
                self.device,
                pinned=self.device_api is not None,
                profile=self.profile,
                scope="training.prepare.states",
            )
            pinned = self.device_api is not None
            # WDL、价值权重、辅助目标与有效位复用锁页缓冲一次上传，减少每步锁页分配。
            labels_buf = getattr(self, "_labels_host", None)
            if labels_buf is None or labels_buf.shape[0] < len(batch) or labels_buf.is_pinned() != pinned:
                labels_buf = self._labels_host = torch.empty(
                    (len(batch), 12), dtype=torch.float32, pin_memory=pinned
                )
            host = labels_buf[: len(batch)]
            host_rows = host.numpy()
            for i, sample in enumerate(batch):
                host_rows[i, :3] = sample.wdl
                host_rows[i, 3] = sample.value_weight
                host_rows[i, 4:8] = sample.auxiliary
                host_rows[i, 8] = sample.aux_valid
                host_rows[i, 9] = 2 if sample.consistency else 1 if sample.bootstrap else 0
                host_rows[i, 10] = sample.policy_weight
                host_rows[i, 11] = not sample.proven
            labels = host.to(self.device, non_blocking=pinned)
            unit_labels = None
            if any(s.unit_targets is not None for s in batch):
                unit_shape = (*tensors[0].shape[:2], 2)
                unit_need = unit_shape[0] * unit_shape[1] * 2
                unit_buf = getattr(self, "_unit_host", None)
                if unit_buf is None or unit_buf.numel() < unit_need or unit_buf.is_pinned() != pinned:
                    unit_buf = self._unit_host = torch.empty(
                        unit_need, dtype=torch.float32, pin_memory=pinned
                    )
                unit_host = unit_buf[:unit_need].view(unit_shape)
                unit_host.fill_(-1.0)
                rows = unit_host.numpy()
                for i, sample in enumerate(batch):
                    if sample.unit_targets is not None:
                        rows[i, :len(sample.unit_targets)] = sample.unit_targets
                unit_labels = unit_host.to(self.device, non_blocking=pinned)
            returns, value_weight, auxiliary, aux_mask = (
                labels[:, :3],
                labels[:, 3],
                labels[:, 4:8],
                labels[:, 8].bool(),
            )
            self.model.train()
        with self.profile.stage("training.forward_loss", device_api=sample_stream):
            context, values, predicted_aux = self.model.encode(*tensors)
            groups = {}
            points = set()
            neutral = set()
            stages = [0, 0, 0]
            for sample, row in enumerate(batch):
                for options, target, weight in row.decisions:
                    check_option_indices(options[1], len(row.state[0]), len(row.state[1]), options[2])
                    stages[int(options[1][0, 6])] += 1
                    # 路径端点使用独立读出，即使同一候选也带坐标，仍不训练普通空间和中立读出。
                    coords = options[0][:, 6:10]
                    paths = bool(options[2].size)
                    spatial = paths or bool(coords.any())
                    if (spatial and sample not in points
                            and (not paths or coords[options[0][:, 28] == 0].any())):
                        points.add(sample)
                        s, ids = row.state[0], row.state[4]
                        if ((ids[:, 0] == 2) & (s[:, 2] == 0) & (s[:, 4] == 0) & (s[:, 14] != 0)).any():
                            neutral.add(sample)
                    # 常见小前缀共用一次前反向。极宽候选仍按二次幂分开，限制补齐开销。
                    size = (max(32, len(options[0])) - 1).bit_length()
                    groups.setdefault((size, spatial), []).append(
                        (sample, options, target, weight)
                    )
            policy_losses = torch.zeros(
                len(batch), dtype=torch.float32, device=self.device
            )
            policy_weights = torch.zeros_like(policy_losses)
            entropies = torch.zeros_like(policy_losses)
            if groups:
                policy_context = self.model.policy_context(
                    context, tensors, spatial=any(spatial for _, spatial in groups)
                )
            for (_, spatial), decisions in groups.items():
                options = collate_options(
                    [d[1] for d in decisions],
                    self.device,
                    pinned=pinned,
                )
                indices = torch.tensor(
                    [d[0] for d in decisions], dtype=torch.long, pin_memory=pinned
                ).to(self.device, non_blocking=pinned)
                # 访问分布先在主机拼齐，避免每个条件前缀单独回等 CUDA。
                host_target = torch.zeros(
                    options[1].shape, dtype=torch.float32, pin_memory=pinned
                )
                # 直接填入可写缓冲，避免把只读的原生目标包装成可写张量。
                target_rows = host_target.numpy()
                for i, (_, _, visits, _) in enumerate(decisions):
                    target_rows[i, : len(visits)] = visits
                target = host_target.to(self.device, non_blocking=pinned)
                weight = torch.tensor(
                    [d[3] for d in decisions], dtype=torch.float32, pin_memory=pinned
                ).to(self.device, non_blocking=pinned)
                logits = self.model.decode(
                    tuple(t.index_select(0, indices) for t in policy_context), *options,
                    spatial=spatial, points=any(d[0] in points for d in decisions),
                    neutral=any(d[0] in neutral for d in decisions),
                )
                logp = F.log_softmax(logits, -1).masked_fill(~options[1], 0)
                selected_logp = (target * logp).sum(-1)
                policy_losses = policy_losses.index_add(
                    0, indices, -selected_logp * weight
                )
                # 无效位已在归一前屏蔽，logp 归零后不参与熵和梯度。
                entropy = -(logp.exp() * logp).sum(-1)
                entropies = entropies.index_add(0, indices, entropy * weight)
                policy_weights.index_add_(0, indices, weight)
            # 档位权重必须乘在步内前缀归一之后，否则会被同一分母抵消。
            scale = labels[:, 10] / policy_weights.clamp_min(1e-12)
            count = (policy_weights > 0).sum().clamp_min(1)
            policy_loss = (scale * policy_losses).sum() / count
            policy_entropy = (scale * labels[:, 11] * entropies).sum() / count
            # 三种来源共享交叉熵，但各自按有效行数归一，距离折扣只作用于分子。
            # 无监督头不进入反向图，保留 grad=None，避免 AdamW 空转或沿用旧动量。
            has_value = bool((host_rows[:, 3] > 0).any())
            ce = (F.cross_entropy(values, returns, reduction="none") * value_weight
                  if has_value else torch.zeros_like(value_weight))
            def value_term(kind):
                active = (labels[:, 9] == kind) & (value_weight > 0)
                return (ce * active).sum() / active.sum().clamp_min(1)
            true_loss, soft_loss, consistency_loss = (value_term(k) for k in range(3))
            value_loss = true_loss + soft_loss + consistency_loss
            aux_loss = (
                F.smooth_l1_loss(predicted_aux, auxiliary, reduction="none").mean(-1)
                * aux_mask
            ).sum() / aux_mask.sum().clamp_min(1).to(torch.float32) if host_rows[:, 8].any() else ce.new_zeros(())
            unit_loss = ce.new_zeros(())
            if unit_labels is not None:
                valid = unit_labels[..., 0] >= 0
                pred = self.model.unit_future(context[0])
                survival = F.binary_cross_entropy_with_logits(
                    pred[..., 0], unit_labels[..., 0].clamp_min(0), reduction="none")
                hp = F.smooth_l1_loss(pred[..., 1].sigmoid(), unit_labels[..., 1], reduction="none")
                unit_loss = unit_objective(survival + hp, valid, tensors[0][..., 2], tensors[7][..., 7])
            loss = policy_loss - POLICY_ENTROPY * policy_entropy + value_loss + 0.2 * aux_loss + 0.1 * unit_loss
        return loss, dict(
            policy=policy_loss, value=value_loss, auxiliary=aux_loss, terminal=true_loss,
            bootstrap=soft_loss, consistency=consistency_loss, units=unit_loss,
            policy_entropy=policy_entropy,
        ), stages

    def update_steps(self, batch):
        started = time.perf_counter()
        sampled = self.profile.select("training", 8, len(batch))
        stream_api = self.device_api if sampled else None
        self.optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)
        loss, terms, stages = self.batch_losses(batch, sample_stream=stream_api)
        if not loss.requires_grad:
            return
        self.profile.collect()
        with self.profile.stage("training.backward", device_api=stream_api):
            loss.backward()
            self.copy_gradients()
        with self.profile.stage("training.clip_grad", device_api=stream_api):
            parameter_norms = None
            if self.device.type == "xpu":
                norm, parameter_norms = xpu.clip_gradients_(self.master.values(), GRADIENT_LIMIT)
            else:
                norm = torch.nn.utils.clip_grad_norm_(
                    self.master.values(), GRADIENT_LIMIT, error_if_nonfinite=False
                )
        scalars = torch.stack([loss.detach(), norm.detach(), *(v.detach() for v in terms.values())])
        if self.device_api is not None:
            host = torch.empty_like(scalars, device="cpu", pin_memory=True)
            host.copy_(scalars, non_blocking=True)
            yield self.device_api.current_stream(self.device).record_event()
        else:
            host = scalars
        total, gradient, *values = host.tolist()
        if not math.isfinite(total) or not math.isfinite(gradient):
            raise FloatingPointError("非有限损失或梯度")
        # 全局裁剪是等比缩放，张量的平方范数占比不变。复用优化器已有的完成事件。
        shares = None
        if gradient > max(SPIKE_NORM, self.learning_metrics.peaks.get("gradient_norm", 0.)):
            active = {k: p.grad for k, p in self.master.items() if p.grad is not None}
            if parameter_norms is None:
                parameter_norms = torch.stack(torch._foreach_norm(list(active.values())))
            squared = parameter_norms.square()
            shares = torch.empty_like(squared, device="cpu", pin_memory=self.device_api is not None)
            shares.copy_(squared, non_blocking=True)
        with self.profile.stage("training.optimizer", device_api=stream_api):
            lr = self.scheduled_lr()
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            self.sync_compute_weights()
        if self.device_api is not None:
            yield self.device_api.current_stream(self.device).record_event()
        with self.profile.stage("training.report_sync"):
            self.record_update(
                batch, lr, stages, total, gradient, dict(zip(terms, values, strict=True)),
                active if shares is not None else (), shares,
            )
        self.profile.collect()
        self.stats["learning_seconds"] += time.perf_counter() - started

    def record_update(self, batch, lr, stages, total, gradient, terms, active, shares):
        self.stats["updates"] += 1
        self.stats["trained_samples"] += len(batch)
        self.stats["supervised_samples"] = self.stats.get("supervised_samples", 0) + sum(
            int(s.supervised()) for s in batch
        )
        self.stats["effective_lr"] = lr
        for k, count in zip(("source_labels", "action_labels", "parameter_labels"), stages):
            self.stats[k] = self.stats.get(k, 0) + count
        self.stats["consistency_samples"] = self.stats.get("consistency_samples", 0) + sum(b.consistency for b in batch)
        self.stats["mixed_samples"] = self.stats.get("mixed_samples", 0) + sum(b.mixed for b in batch)
        for offset in (4, 6):
            key = f"t{offset}_samples"
            self.stats[key] = self.stats.get(key, 0) + sum(offset in b.horizons for b in batch)
        self.stats["value_samples"] += sum(b.terminal and not b.course for b in batch)
        self.stats["course_value_samples"] += sum(b.terminal and b.course for b in batch)
        self.stats["soft_value_samples"] += sum(b.bootstrap for b in batch)
        self.stats["weighted_value_samples"] += sum(
            int(b.value_weight > 0) for b in batch
        )
        # 自然真值同批同权，课程期不作稀疏缩放。用主机读数还原旧口径，不再回读设备。
        weight = next((s.value_weight for s in batch if s.terminal and not s.course and s.value_weight > 0), 1.)
        metrics = dict(terms, gradient_norm=gradient)
        metrics["terminal_raw"] = metrics["terminal"] / weight
        metrics["gradient_scale"] = min(1., GRADIENT_LIMIT / (gradient + 1e-6))
        self.stats["loss"] = metrics
        spike = None
        if shares is not None:
            ranked = sorted(zip(active, shares.tolist(), strict=True), key=lambda pair: -pair[1])
            mass = sum(v for _, v in ranked)
            spike = dict(updates=self.stats["updates"], total=total,
                         top_parameters={k: v / mass for k, v in ranked[:5]})
        self.learning_metrics.add(batch, metrics, spike=spike)
