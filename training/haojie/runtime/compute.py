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
    collate_options_packed,
    device_for_bf16,
)
from ..profiling import Profile
from ..native import check_option_indices
from ..native_pool import PackedInputs


def compact_tables(entities, records, entity_lens, record_lens):
    # 直接预拼单样本查找表 [records.flip(0), entities]，消除每次解码时的二次打包与翻转。
    d = entities.shape[-1]
    max_m = records.shape[1]
    flipped = records.flip(1) if max_m else None
    tables, sources, targets = [], [], []
    for i, (n, m) in enumerate(zip(entity_lens, record_lens)):
        table = entities.new_empty((m + n, d))
        if m:
            sources.append(flipped[i, max_m - m :])
            targets.append(table[:m])
        if n:
            sources.append(entities[i, :n])
            targets.append(table[m:])
        tables.append((table, m))
    if targets:
        torch._foreach_copy_(targets, sources)
    return tables


class Inference:
    # 活跃根的解码依赖由 contexts 单独持有。这里仅限制跨根缓存，旧表和新表共用一份预算。
    encoding_limit = 64
    peak_root_tables = 0

    def bind_context(self, owner, context, version, entry):
        active = self.contexts.setdefault(owner, {})
        active[context, version] = entry
        self.peak_root_tables = max(self.peak_root_tables, len(active))

    def remember_encoding(self, owner, key, item):
        current = self.current_encodings.setdefault(owner, {})
        previous = self.previous_encodings.get(owner, {})
        if key in current or key in previous:
            return
        size = self.encoding_bytes.get(owner, 0) + item[0][0].nbytes
        if len(current) + len(previous) >= self.encoding_limit or size > self.encoding_byte_limit:
            self.cache_skips += 1
            return
        current[key] = item
        self.encoding_bytes[owner] = size

    def infer(self, jobs, *, slot=None, models=None):
        with self.profile.stage("inference.group"):
            output = [None] * len(jobs)
            # 各组在同一 CUDA 流上依次提交，整轮共用一次设备到主机回传。
            parts = []
            layouts = []
            grouped = {}
            for i, (version, request, owner) in enumerate(jobs):
                if (
                    request.op == "encode"
                    and hasattr(self, "previous_encodings")
                    and hasattr(request, "token")
                ):
                    item = self.previous_encodings.get(owner, {}).get(
                        (request.token, version)
                    )
                    if item is not None:
                        context, output[i] = item
                        self.bind_context(owner, request.context, version, context)
                        self.stats["inference_roots"] += 1
                        self.stats["reused_encodes"] = (
                            self.stats.get("reused_encodes", 0) + 1
                        )
                        continue
                grouped.setdefault(
                    (version, "decode" if request.op == "decode" else "state"), []
                ).append(i)
            self.profile.observe("inference.input_batch", len(jobs))
            self.profile.observe("inference.groups", len(grouped))
        start = time.perf_counter()
        with torch.inference_mode():
            for (version, op), indices in grouped.items():
                if op == "state":
                    with self.profile.stage("inference.group_sort"):
                        indices.sort(key=lambda i: jobs[i][1].sizes[0])
                with self.profile.stage("inference.model_lookup"):
                    model = (
                        models[version]
                        if models is not None
                        else self.inference_model(version)
                    )
                for offset in range(0, len(indices), self.config.inference_batch):
                    selection = indices[offset : offset + self.config.inference_batch]
                    if op == "state":
                        # 微批按长度选定后，完整编码排在前面，价值行只回传一个标量。
                        selection.sort(key=lambda i: jobs[i][1].op == "value")
                        roots = sum(jobs[i][1].op == "encode" for i in selection)
                    if self.profile.enabled:
                        requests = [jobs[i][1] for i in selection]
                        self.profile.observe(op + ".batch", len(selection))
                        sizes = [r.sizes[0] for r in requests]
                        self.profile.observe(op + ".elements", sum(sizes))
                        if op == "state":
                            padded = (max(sizes) + 7) // 8 * 8
                            self.profile.observe(
                                "state.padded_elements", len(sizes) * padded
                            )
                            self.profile.observe("state.encode_rows", roots)
                            self.profile.observe(
                                "state.value_rows", len(selection) - roots
                            )
                            self.profile.observe(
                                "state.attention_pairs", sum(n * n for n in sizes)
                            )
                            self.profile.observe(
                                "state.padded_attention_pairs",
                                len(sizes) * padded**2,
                            )
                            records = [r.sizes[1] for r in requests]
                            self.profile.observe("state.records", sum(records))
                            self.profile.observe(
                                "state.padded_records",
                                len(records) * ((max(records) + 7) // 8 * 8),
                            )
                        else:
                            self.profile.observe("decode.padded_elements", sum(sizes))
                    sampled = self.profile.select(op, 32, len(selection))
                    cuda = sampled and self.device.type == "cuda"
                    native = self.device.type == "cuda" and hasattr(
                        jobs[selection[0]][1], "_batch"
                    )
                    if op == "state":
                        if native:
                            if not hasattr(self, "packed_inputs"):
                                self.packed_inputs = PackedInputs(self.device)
                            with self.profile.stage("inference.state.native_pack"):
                                tensors = self.packed_inputs.pack(
                                    [jobs[i][1] for i in selection]
                                )
                        else:
                            tensors = collate_states(
                                [jobs[i][1].arrays for i in selection],
                                self.device,
                                pinned=self.device.type == "cuda",
                                profile=self.profile,
                                scope="inference.state",
                            )
                        graphs = getattr(self, "state_graphs", None)
                        with self.profile.stage(
                            "inference.state.network_submit", cuda=cuda
                        ):
                            graphed = (
                                graphs.evaluate(tensors, roots, clone_context=False)
                                if graphs is not None
                                and version == getattr(self, "published", None)
                                else None
                            )
                            if graphed is not None:
                                context, values, wdl = graphed
                            else:
                                context, values, wdl = model.evaluate(*tensors)
                        if graphs is not None:
                            if version != self.published:
                                graphs.stats.miss("other_version")
                            elif graphed is not None:
                                ns = [jobs[i][1].sizes[0] for i in selection]
                                graphs.stats.add_shape(real_entities=sum(ns),
                                    real_records=sum(jobs[i][1].sizes[1] for i in selection),
                                    real_pairs=sum(n*n for n in ns))
                        try:
                            with self.profile.stage(
                                "inference.state.pack_submit", cuda=cuda
                            ):
                                if roots:
                                    parts.append(
                                        torch.cat(
                                            (values[:roots, None], wdl[:roots]), 1
                                        ).reshape(-1)
                                    )
                                    layouts.append((selection[:roots], 4))
                                if roots < len(selection):
                                    parts.append(values[roots:])
                                    layouts.append((selection[roots:], 1))
                            with self.profile.stage(
                                "inference.state.scatter_cache", cuda=cuda
                            ):
                                encoded = selection[:roots]
                                if encoded:
                                    rows = compact_tables(
                                        context[0],
                                        context[1],
                                        [jobs[i][1].sizes[0] for i in encoded],
                                        [jobs[i][1].sizes[1] for i in encoded],
                                    )
                                    for i, entry in zip(encoded, rows):
                                        _, request, owner = jobs[i]
                                        self.bind_context(owner, request.context, version, entry)
                        finally:
                            if graphed is not None:
                                graphs.mark_consumed()
                        self.stats["inference_roots"] += roots
                        self.stats["inference_values"] += len(selection) - roots
                    else:
                        with self.profile.stage(
                            "inference.decode.context_pack", cuda=cuda
                        ):
                            tables, bases, bounds = [], [], []
                            total_rows = 0
                            stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
                            for i in selection:
                                table, rec_len = self.contexts[jobs[i][2]][
                                    (jobs[i][1].context, version)
                                ]
                                if stream is not None:
                                    # 编码表在状态流分配，解码流读完之前不得被缓存分配器回收。
                                    table.record_stream(stream)
                                tables.append(table)
                                bounds.append((table.shape[0] - rec_len, rec_len))
                                bases.append(total_rows + rec_len)
                                total_rows += table.shape[0]
                        if native:
                            if not hasattr(self, "packed_inputs"):
                                self.packed_inputs = PackedInputs(self.device)
                            with self.profile.stage("inference.decode.native_pack"):
                                actions, ids, paths, opt_base = (
                                    self.packed_inputs.pack_decode_packed(
                                        [jobs[i][1] for i in selection], bases, bounds=bounds
                                    )
                                )
                        else:
                            actions, ids, paths, opt_base = collate_options_packed(
                                [jobs[i][1].arrays for i in selection],
                                bases,
                                self.device,
                                pinned=self.device.type == "cuda",
                                bounds=bounds,
                            )
                        decode_graphs = getattr(self, "decode_graphs", None)
                        with self.profile.stage(
                            "inference.decode.network_submit", cuda=cuda
                        ):
                            graphed_logits = (
                                decode_graphs.decode(
                                    tables, total_rows, opt_base, actions, ids, paths
                                )
                                if decode_graphs is not None
                                and version == getattr(self, "published", None)
                                else None
                            )
                            if graphed_logits is not None:
                                packed_logits = graphed_logits
                            else:
                                flat_table = (
                                    tables[0]
                                    if len(tables) == 1
                                    else torch.cat(tables, dim=0)
                                )
                                packed_logits = model.decode_packed(
                                    flat_table, opt_base, actions, ids, paths
                                )
                        if decode_graphs is not None:
                            if version != self.published:
                                decode_graphs.stats.miss("other_version")
                            elif graphed_logits is not None:
                                decode_graphs.stats.add_shape(real_options=actions.shape[0])
                        self.stats["inference_decodes"] += len(selection)
                        parts.append(packed_logits)
                        layouts.append((selection, None))
                    self.stats["inference_batches"] += 1
            ready = None
            flat = None
            if parts:
                values = parts[0] if len(parts) == 1 else torch.cat(parts)
                if slot is None:
                    with self.profile.stage("inference.wave.d2h_wait"):
                        flat = values.cpu().numpy()
                else:
                    with self.profile.stage("inference.wave.d2h_submit"):
                        if not hasattr(self, "outputs"):
                            self.outputs = [None, None]
                        host = self.outputs[slot]
                        if host is None or host.numel() < values.numel():
                            host = self.outputs[slot] = torch.empty(
                                values.numel(), dtype=torch.float32, pin_memory=True
                            )
                        host = host[: values.numel()]
                        host.copy_(values, non_blocking=True)
                        flat = host.numpy()
                        ready = torch.cuda.current_stream(self.device).record_event()

        if slot is None:
            if parts:
                self.stats["inference_waves"] += 1
                self.profile.collect()
                offset = 0
                for selection, stride in layouts:
                    for i in selection:
                        version, req, owner = jobs[i]
                        size = req.sizes[0] if stride is None else stride
                        output[i] = flat[offset : offset + size].copy()
                        if (
                            req.op == "encode"
                            and hasattr(self, "current_encodings")
                            and hasattr(req, "token")
                        ):
                            self.remember_encoding(owner, (req.token, version),
                                                   (self.contexts[owner][req.context, version], output[i]))
                        offset += size
            self.stats["inference_seconds"] += time.perf_counter() - start
            return output

        def finish(batch, versions):
            n_jobs = len(jobs)
            pointers = [0] * n_jobs
            lengths = [0] * n_jobs
            keep_alive = [flat] if flat is not None else []
            for i, cached in enumerate(output):
                if cached is not None:
                    pointers[i] = cached.ctypes.data
                    lengths[i] = cached.size
                    keep_alive.append(cached)
            if parts:
                self.stats["inference_waves"] += 1
                self.profile.collect()
                base_addr = flat.ctypes.data
                has_cache = hasattr(self, "current_encodings")
                offset = 0
                for selection, stride in layouts:
                    if stride is None:
                        for i in selection:
                            size = jobs[i][1].sizes[0]
                            pointers[i] = base_addr + offset * 4
                            lengths[i] = size
                            offset += size
                    else:
                        for i in selection:
                            pointers[i] = base_addr + offset * 4
                            lengths[i] = stride
                            if has_cache:
                                version, req, owner = jobs[i]
                                if req.op == "encode" and hasattr(req, "token"):
                                    self.remember_encoding(
                                        owner, (req.token, version),
                                        (self.contexts[owner][req.context, version],
                                         flat[offset : offset + stride].copy()),
                                    )
                            offset += stride
            self.stats["inference_seconds"] += time.perf_counter() - start
            batch.reply_flat(pointers, lengths, versions, keep_alive)

        return ready, finish


class Compute(Inference):
    def scheduled_lr(self):
        steps = self.stats.get("updates", 0)
        divisor = (10 if steps >= 300000 else 3 if steps >= 100000 else 1) if self.config.lr_decay else 1
        return self.config.learning_rate / divisor

    def initialize_network(self, device, weights=None):
        self.profile = Profile()
        self.previous_encodings, self.encoding_bytes = {}, {}
        self.cache_skips = 0
        lanes = self.config.workers * self.config.games_per_worker
        self.encoding_byte_limit = min(8 << 20, (384 << 20) // lanes)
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
    def restore_optimizer(self, state):
        if self.master.keys() != state["master"].keys():
            raise ValueError("FP32 主权重与网络结构不符")
        for name, saved in state["master"].items():
            param = self.master[name]
            if saved.dtype != torch.float32 or saved.shape != param.shape:
                raise ValueError(f"主权重精度或形状无效 {name}")
            param.copy_(saved)
        self.sync_compute_weights()
        adamw = dict(state["adamw"])
        adamw["param_groups"] = [
            dict(g, fused=self.device.type == "cuda", lr=self.config.learning_rate)
            for g in adamw["param_groups"]
        ]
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

    def trim_inference_models(self, limit):
        while len(self.inference_models) > limit:
            version = next(iter(self.inference_models))
            if version in self.live_versions() and version not in self.weights.history:
                self.weights.get(version)
            del self.inference_models[version]

    def inference_model(self, version):
        if version not in self.inference_models:
            self.trim_inference_models(self.config.inference_model_limit - 1)
            network = Network.from_weights(self.weights.get(version), self.device)
            self.inference_models[version] = network.eval()
            self.weights.prune(self.live_versions())
        network = self.inference_models.pop(version)
        self.inference_models[version] = network
        return network

    def live_versions(self):
        return (
            {self.published}
            | {v for _, v in self.bindings.values()}
            | set(self.pending_versions.values())
        )

    def prune_models(self):
        live = self.live_versions()
        self.weights.prune(live)
        for version in list(self.inference_models):
            if version not in live and version not in self.weights.history:
                del self.inference_models[version]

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
            host = torch.empty((len(batch), 11), dtype=torch.float32, pin_memory=pinned)
            host_rows = host.numpy()
            for i, sample in enumerate(batch):
                host_rows[i, :3] = sample.wdl
                host_rows[i, 3] = sample.value_weight
                host_rows[i, 4:8] = sample.auxiliary
                host_rows[i, 8] = sample.aux_valid
                host_rows[i, 9] = 2 if sample.consistency else 1 if sample.bootstrap else 0
                host_rows[i, 10] = sample.policy_weight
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
            stages = [0, 0, 0]
            for sample, row in enumerate(batch):
                for options, target, weight in row.decisions:
                    check_option_indices(options[1], len(row.state[0]), len(row.state[1]), options[2])
                    stages[int(options[1][0, 6])] += 1
                    groups.setdefault(max(1, len(options[0])).bit_length(), []).append(
                        (sample, options, target, weight)
                    )
            policy_losses = torch.zeros(
                len(batch), dtype=torch.float32, device=self.device
            )
            policy_weights = torch.zeros_like(policy_losses)
            for decisions in groups.values():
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
                    tuple(t.index_select(0, indices) for t in context), *options
                )
                logp = F.log_softmax(logits, -1).masked_fill(~options[1], 0)
                selected_logp = (target * logp).sum(-1)
                policy_losses = policy_losses.index_add(
                    0, indices, -selected_logp * weight
                )
                policy_weights.index_add_(0, indices, weight)
            # 档位权重必须乘在步内前缀归一之后，否则会被同一分母抵消。
            policy_loss = (labels[:, 10] * policy_losses / policy_weights.clamp_min(1e-12)).sum() / (
                policy_weights > 0
            ).sum().clamp_min(1)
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
            loss = policy_loss + value_loss + 0.2 * aux_loss + 0.1 * unit_loss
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
            )
        )
        if self.device.type == "cuda":
            host = torch.empty_like(scalars, device="cpu", pin_memory=True)
            host.copy_(scalars, non_blocking=True)
            yield torch.cuda.current_stream(self.device).record_event()
        else:
            host = scalars
        total, gradient, policy_value, value_value, aux_value, true, soft, consistency, units = host.tolist()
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
            self.stats["value_samples"] += sum(b.terminal and not b.course for b in batch)
            self.stats["course_value_samples"] += sum(b.terminal and b.course for b in batch)
            self.stats["soft_value_samples"] += sum(b.bootstrap for b in batch)
            self.stats["weighted_value_samples"] += sum(
                int(b.value_weight > 0) for b in batch
            )
            self.stats["loss"] = {
                "policy": policy_value,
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
