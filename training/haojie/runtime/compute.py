"""GPU 计算所有者；共用推理与学习数学，协调端仅持有 CPU 恢复状态。"""

import time
import math

import torch
from torch.nn import functional as F

from ..model import (
    ModelConfig,
    Network,
    collate_states,
    collate_options,
    device_for_bf16,
)
from ..profiling import GraphStats, Profile
from .state_graph import StateGraphs
from ..native import FrozenHead, check_option_indices
from ..native_pool import PackedInputs

# 只对普通策略行施加轻量熵正则，根胜招和内部证明均保持原监督。
POLICY_ENTROPY = 0.002
# 训练发布槽最小图桶是四行。更小的跨版本请求留在等形状槽。
SMALL_FROZEN_BATCH = 3


class Inference:
    """一次整批编码，按行回传 WDL、实体和记录投影。调用者管理借用槽。"""

    def init_graphs(self, *, training=False):
        self.graphs_enabled = StateGraphs.enabled(self.device)
        self.state_graphs = self.frozen_graphs = None
        self.frozen_stats = GraphStats()
        self.frozen_version = None
        self.frozen_switches = 0
        self.frozen_oom = False
        # 训练大批共用一套桶与固定参数地址。独立评测始终按实际形状执行。
        self.bucket_version = None
        self.bucket_switches = 0
        # 统计每个进程实际提交的小批与请求数，避免把换权次数误作缓存未命中。
        self.batch_mix = {
            key: dict(batches=0, requests=0)
            for key in ("published", "frozen_small", "frozen_large")
        } if training else None
        self.frozen_capacity = 96 if training else 48

    def bind_frozen_graphs(self, version, model):
        if self.frozen_graphs is None and not self.frozen_oom:
            try:
                # 必须在执行推理的设备线程首次建图，评测线程不接触 CUDA。
                self.frozen_graphs = StateGraphs(model, max_graphs=self.frozen_capacity)
                self.frozen_graphs.stats = self.frozen_stats
                self.frozen_version = version
                self.frozen_switches += 1
            except torch.cuda.OutOfMemoryError:
                self.frozen_oom = True
        if self.frozen_graphs is None:
            self.frozen_stats.miss("frozen_oom")
            return None
        if model.config != self.frozen_graphs.model.config:
            # 独立评测允许双方宽深不同，不能将不同架构装入同一槽。
            self.frozen_stats.miss("architecture")
            return None
        if version != self.frozen_version:
            self.frozen_graphs.publish(model)
            self.frozen_version = version
            self.frozen_switches += 1
        return self.frozen_graphs

    @torch.inference_mode()
    def infer(self, batch, *, asynchronous=False):
        start = time.perf_counter()
        d, b = batch.desc, batch.count
        with self.profile.stage("inference.model_lookup"):
            model = self.inference_model(d.version)
            head = getattr(model, "_frozen_head", None)
            if head is None or head.version != d.version:
                head = model._frozen_head = FrozenHead(
                    d.version, model.policy_weights()
                )
        if not hasattr(self, "packed_inputs"):
            self.packed_inputs = PackedInputs(self.device, self.config.inference_batch)
            self.outputs = [None, None]
        with self.profile.stage("inference.state.native_pack"):
            tensors = self.packed_inputs.pack(batch)
        self.profile.observe("state.batch", b)
        self.profile.observe("state.elements", d.entities)
        self.profile.observe("state.records", d.records)
        self.profile.observe("state.attention_pairs", d.pairs)
        sampled = self.profile.select("state", 32, b)
        # 提交时固定计费形状。异步回填前可能已有新版本发布。
        use_bucket = False
        if self.batch_mix is not None:
            group = ("published" if d.version == self.published else
                     "frozen_small" if b <= SMALL_FROZEN_BATCH else "frozen_large")
            counts = self.batch_mix[group]
            counts["batches"] += 1
            counts["requests"] += b
            use_bucket = group != "frozen_small" and self.state_graphs is not None
        result = None
        with self.profile.stage(
            "inference.state.network_submit",
            cuda=sampled and self.device.type == "cuda",
        ):
            if self.graphs_enabled and not d.graph_b:
                (self.state_graphs.stats if use_bucket else self.frozen_stats).miss("shape")
            elif self.graphs_enabled:
                if use_bucket:
                    graphs = self.state_graphs
                    # 在途根仍绑定旧头。只改图槽内的 BF16 参数，不改变发布版本或根引用。
                    if self.bucket_version != d.version:
                        graphs.publish(model)
                        self.bucket_version = d.version
                        self.bucket_switches += 1
                    key = d.graph_b, d.graph_n, d.graph_m
                else:
                    graphs = self.bind_frozen_graphs(d.version, model)
                    key = b, d.n, d.m
                if graphs is not None:
                    try:
                        result = graphs.evaluate(tensors, key, clone_context=False)
                    except torch.cuda.OutOfMemoryError:
                        # 图淘汰后的工作区重建也可能失败。只释放该冻结槽，其余异常上抛。
                        if use_bucket:
                            raise
                        self.frozen_graphs = graphs = None
                        self.frozen_oom = True
                        self.frozen_stats.miss("frozen_oom")
            graphed = result is not None
            if graphed:
                graphs.stats.add_shape(
                    real_entities=d.entities, real_records=d.records, real_pairs=d.pairs
                )
            else:
                result = model.evaluate(*tensors)
        (entities, records), values, wdl = result
        with self.profile.stage("inference.state.return"):
            # 一次连续 D2H。编码表由 Rust 按行裁掉填充，边界行不保留策略表示。
            flat = torch.cat(
                (values[:, None], wdl, entities.flatten(1), records.flatten(1)), dim=1
            )
            if graphed:
                graphs.mark_consumed()
            ready = None
            if asynchronous and self.device.type == "cuda":
                host = self.outputs[batch.slot]
                if host is None or host.numel() < flat.numel():
                    host = self.outputs[batch.slot] = torch.empty(
                        flat.numel(), pin_memory=True
                    )
                view = host[: flat.numel()].view(flat.shape)
                view.copy_(flat, non_blocking=True)
                ready = torch.cuda.current_stream(self.device).record_event()
                array = view.numpy()
            else:
                array = flat.cpu().numpy()
        self.stats["inference_roots"] += b - d.boundaries
        self.stats["inference_values"] += d.boundaries
        self.stats["inference_batches"] += 1
        self.stats["inference_seconds"] += time.perf_counter() - start
        self.profile.collect()

        def finish():
            # 只按本次实际提交的图桶或原批尺寸计费，回填时不重新判断发布版本。
            batch.reply(array, head, graphed and use_bucket)

        if asynchronous:
            return ready, finish
        finish()


class Compute(Inference):
    def scheduled_lr(self):
        steps = self.stats.get("updates", 0)
        divisor = (10 if steps >= 300000 else 3 if steps >= 100000 else 1) if self.config.lr_decay else 1
        return self.config.learning_rate / divisor

    def initialize_network(self, device, weights=None):
        self.profile = Profile()
        torch.set_num_threads(1)
        torch.manual_seed(self.config.seed)
        self.device = device_for_bf16(device)
        self.model = (
            Network(ModelConfig(self.config.width, self.config.layers, self.config.heads),
                    dtype=torch.float32).to(self.device)
            if weights is None
            else Network.from_weights(weights, self.device)
        )
        self.master = {
            name: torch.nn.Parameter(p.detach().to(torch.float32, copy=True))
            for name, p in self.model.named_parameters()
        }
        self.model.bfloat16()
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
            fused=self.device.type == "cuda",
        )

    def optimizer_snapshot(self):
        return {
            "master": {k: v.detach() for k, v in self.master.items()},
            "adamw": self.optimizer.state_dict(),
        }

    @torch.no_grad()
    def restore_optimizer(self, state, *, legacy=None):
        expected = [k for k in self.master
                    if not (legacy and k in Network.additions)
                    and not (legacy == "architecture_v9" and k.startswith("local_policy."))]
        if expected != list(state["master"]):
            raise ValueError("FP32 主权重与网络结构不符")
        for name, saved in state["master"].items():
            param = self.master[name]
            if legacy:
                saved = Network.migrate_tensor(name, saved)
            if saved.dtype != torch.float32 or saved.shape != param.shape:
                raise ValueError(f"主权重精度或形状无效 {name}")
            param.copy_(saved)
        self.sync_compute_weights()
        adamw = dict(state["adamw"])
        adamw["param_groups"] = [
            dict(g, fused=self.device.type == "cuda", lr=self.config.learning_rate)
            for g in adamw["param_groups"]
        ]
        if legacy:
            # AdamW 按组而非按名字编号。每组末尾新增的参数都会移动后续组的编号。
            old = {self.master[name]: name for name in expected}
            mapping = {}
            names = {}
            for saved, live, current in zip(
                adamw["param_groups"], self.optimizer.param_groups,
                self.optimizer.state_dict()["param_groups"], strict=True,
            ):
                group = [(i, old[p]) for i, p in zip(current["params"], live["params"], strict=True) if p in old]
                ids = [i for i, _ in group]
                names.update(group)
                mapping.update(zip(saved["params"], ids, strict=True))
                saved["params"] = current["params"]
            if len(mapping) != len(old) or not adamw["state"].keys() <= mapping.keys():
                raise ValueError("v9 优化器参数编号无效")
            moment = {}
            for key, slots in adamw["state"].items():
                i = mapping[key]
                name = names[i]
                moment[i] = dict(slots)
                for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if field not in slots:
                        continue
                    v = Network.migrate_tensor(name, slots[field])
                    if v.shape != self.master[name].shape or v.dtype != torch.float32:
                        raise ValueError(f"旧 AdamW 动量形状或精度错误 {name}")
                    moment[i][field] = v
            adamw["state"] = moment
        self.optimizer.load_state_dict(adamw)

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

    def update_steps(self, batch):
        started = time.perf_counter()
        sampled = self.profile.select("training", 8, len(batch))
        cuda = sampled and self.device.type == "cuda"
        with self.profile.stage("training.prepare"):
            tensors = collate_states(
                [b.state for b in batch],
                self.device,
                pinned=self.device.type == "cuda",
                profile=self.profile,
                scope="training.prepare.states",
            )
            pinned = self.device.type == "cuda"
            # WDL、价值权重、辅助目标与有效位一次上传，CPU 路径复用同一布局。
            host = torch.empty((len(batch), 12), dtype=torch.float32, pin_memory=pinned)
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
                unit_host = torch.full((*tensors[0].shape[:2], 2), -1., pin_memory=pinned)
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
            self.optimizer.zero_grad(set_to_none=True)
            self.model.zero_grad(set_to_none=True)
        with self.profile.stage("training.forward_loss", cuda=cuda):
            context, values, predicted_aux = self.model.encode(*tensors)
            groups = {}
            neutral = set()
            stages = [0, 0, 0]
            for sample, row in enumerate(batch):
                for options, target, weight in row.decisions:
                    check_option_indices(options[1], len(row.state[0]), len(row.state[1]), options[2])
                    stages[int(options[1][0, 6])] += 1
                    spatial = bool(options[0][:, 6:10].any() or options[2].size)
                    if spatial and sample not in neutral:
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
                    pinned=self.device.type == "cuda",
                )
                indices = torch.tensor(
                    [d[0] for d in decisions], dtype=torch.long, pin_memory=pinned
                ).to(self.device, non_blocking=pinned)
                # 访问分布先在主机拼齐，避免每个条件前缀单独回等 CUDA。
                host_target = torch.zeros(
                    options[1].shape, dtype=torch.float32, pin_memory=pinned
                )
                for i, d in enumerate(decisions):
                    host_target[i, : len(d[2])].copy_(torch.from_numpy(d[2]))
                target = host_target.to(self.device, non_blocking=pinned)
                weight = torch.tensor(
                    [d[3] for d in decisions], dtype=torch.float32, pin_memory=pinned
                ).to(self.device, non_blocking=pinned)
                logits = self.model.decode(
                    tuple(t.index_select(0, indices) for t in policy_context), *options,
                    spatial=spatial, neutral=any(i in neutral for i, *_ in decisions)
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
                # 先在局面内归一，克隆军团等高密度局面不额外放大整批梯度。
                per_row = ((survival + hp) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
                unit_loss = per_row.sum() / valid.any(-1).sum().clamp_min(1)
            loss = policy_loss - POLICY_ENTROPY * policy_entropy + value_loss + 0.2 * aux_loss + 0.1 * unit_loss
        if not loss.requires_grad:
            return
        self.profile.collect()
        with self.profile.stage("training.backward", cuda=cuda):
            loss.backward()
            self.copy_gradients()
        with self.profile.stage("training.clip_grad", cuda=cuda):
            norm = torch.nn.utils.clip_grad_norm_(
                self.master.values(), 1.0, error_if_nonfinite=False
            )
        scalars = torch.stack(
            (
                loss.detach(),
                norm.detach(),
                policy_loss.detach(),
                value_loss.detach(),
                aux_loss.detach(),
                true_loss.detach(),
                soft_loss.detach(),
                consistency_loss.detach(),
                unit_loss.detach(),
                policy_entropy.detach(),
            )
        )
        if self.device.type == "cuda":
            host = torch.empty_like(scalars, device="cpu", pin_memory=True)
            host.copy_(scalars, non_blocking=True)
            yield torch.cuda.current_stream(self.device).record_event()
        else:
            host = scalars
        total, gradient, policy_value, value_value, aux_value, true, soft, consistency, units, entropy_value = host.tolist()
        if not math.isfinite(total) or not math.isfinite(gradient):
            raise FloatingPointError("非有限损失或梯度")
        with self.profile.stage("training.optimizer", cuda=cuda):
            lr = self.scheduled_lr()
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            self.sync_compute_weights()
        if self.device.type == "cuda":
            yield torch.cuda.current_stream(self.device).record_event()
        with self.profile.stage("training.report_sync"):
            self.stats["updates"] += 1
            self.stats["trained_samples"] += len(batch)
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
            self.stats["loss"] = {
                "policy": policy_value,
                "policy_entropy": entropy_value,
                "value": value_value,
                "terminal": true,
                "bootstrap": soft,
                "consistency": consistency,
                "auxiliary": aux_value,
                "units": units,
                "gradient_norm": gradient,
            }
        self.profile.collect()
        self.stats["learning_seconds"] += time.perf_counter() - started
