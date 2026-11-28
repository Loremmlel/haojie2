"""GPU 计算所有者；共用推理与学习数学，协调端仅持有 CPU 恢复状态。"""

import time
import math

import torch
from torch.nn import functional as F

from ..model import (
    Network,
    collate_states,
    collate_options,
    device_for_bf16,
)
from ..profiling import Profile
from ..native_pool import PackedInputs


def compact_rows(tensor, lengths):
    # 每行独立持有，少数长搜索不会钉住整批显存。非空行共用一次批量复制。
    empty = tensor.new_empty((0, tensor.shape[-1]))
    rows, sources, targets = [], [], []
    for i, n in enumerate(lengths):
        if n:
            source = tensor[i, :n]
            row = torch.empty_like(source)
            sources.append(source)
            targets.append(row)
        else:
            row = empty
        rows.append(row)
    if targets:
        torch._foreach_copy_(targets, sources)
    return rows


def pack_context(rows):
    width = max(row.shape[0] for row in rows)
    if all(row.shape[0] == width for row in rows):
        return torch.stack(rows)
    result = rows[0].new_zeros((len(rows), width, rows[0].shape[-1]))
    sources, targets = [], []
    for i, row in enumerate(rows):
        if row.shape[0]:
            sources.append(row)
            targets.append(result[i, : row.shape[0]])
    torch._foreach_copy_(targets, sources)
    return result


class Inference:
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
                        self.contexts.setdefault(owner, {})[
                            request.context, version
                        ] = context
                        self.current_encodings.setdefault(owner, {})[
                            request.token, version
                        ] = item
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
                        padded = (max(sizes) + 7) // 8 * 8
                        self.profile.observe(op + ".elements", sum(sizes))
                        self.profile.observe(
                            op + ".padded_elements", len(sizes) * padded
                        )
                        if op == "state":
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
                    sampled = self.profile.select(op, 32, len(selection))
                    cuda = sampled and self.device.type == "cuda"
                    native = self.device.type == "cuda" and hasattr(
                        jobs[selection[0]][1], "_batch"
                    )
                    if native:
                        if not hasattr(self, "packed_inputs"):
                            self.packed_inputs = PackedInputs(self.device)
                        with self.profile.stage("inference." + op + ".native_pack"):
                            native_tensors = self.packed_inputs.pack(
                                [jobs[i][1] for i in selection]
                            )
                    else:
                        native_tensors = None
                    if op == "state":
                        tensors = native_tensors or collate_states(
                            [jobs[i][1].arrays for i in selection],
                            self.device,
                            pinned=self.device.type == "cuda",
                            profile=self.profile,
                            scope="inference.state",
                        )
                        with self.profile.stage(
                            "inference.state.network_submit", cuda=cuda
                        ):
                            graphs = getattr(self, "state_graphs", None)
                            graphed = (
                                graphs.evaluate(tensors, roots)
                                if graphs is not None
                                and version == getattr(self, "published", None)
                                else None
                            )
                            if graphed is not None:
                                context, values, aux = graphed
                            else:
                                context, values, aux = model.evaluate(*tensors)
                        if self.profile.enabled:
                            self.profile.observe("state.graph_hit", int(graphed is not None))
                        with self.profile.stage(
                            "inference.state.pack_submit", cuda=cuda
                        ):
                            if roots:
                                parts.append(
                                    torch.cat(
                                        (values[:roots, None], aux[:roots]), 1
                                    ).reshape(-1)
                                )
                                layouts.append((selection[:roots], 5))
                            if roots < len(selection):
                                parts.append(values[roots:])
                                layouts.append((selection[roots:], 1))
                        with self.profile.stage(
                            "inference.state.scatter_cache", cuda=cuda
                        ):
                            encoded = selection[:roots]
                            if encoded:
                                columns = [
                                    compact_rows(
                                        t, [jobs[i][1].sizes[axis] for i in encoded]
                                    )
                                    for axis, t in enumerate(context)
                                ]
                                for i, row_context in zip(encoded, zip(*columns)):
                                    _, request, owner = jobs[i]
                                    self.contexts.setdefault(owner, {})[
                                        request.context, version
                                    ] = row_context
                        self.stats["inference_roots"] += roots
                        self.stats["inference_values"] += len(selection) - roots
                    else:
                        with self.profile.stage(
                            "inference.decode.context_pack", cuda=cuda
                        ):
                            contexts = [
                                self.contexts[jobs[i][2]][(jobs[i][1].context, version)]
                                for i in selection
                            ]
                            context = tuple(
                                pack_context(rows) for rows in zip(*contexts)
                            )
                        tensors = native_tensors or collate_options(
                            [jobs[i][1].arrays for i in selection],
                            self.device,
                            pinned=self.device.type == "cuda",
                        )
                        with self.profile.stage(
                            "inference.decode.network_submit", cuda=cuda
                        ):
                            packed_tensor = model.decode(context, *tensors)
                        self.stats["inference_decodes"] += len(selection)
                        parts.append(packed_tensor.reshape(-1))
                        layouts.append((selection, packed_tensor.shape[1]))
                    self.stats["inference_batches"] += 1
            ready = None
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

        def finish():
            if parts:
                self.stats["inference_waves"] += 1
                self.profile.collect()
                offset = 0
                for selection, stride in layouts:
                    for i in selection:
                        version, req, owner = jobs[i]
                        size = req.sizes[0] if req.op == "decode" else stride
                        output[i] = flat[offset : offset + size].copy()
                        if (
                            req.op == "encode"
                            and hasattr(self, "current_encodings")
                            and hasattr(req, "token")
                        ):
                            self.current_encodings.setdefault(owner, {})[
                                req.token, version
                            ] = (self.contexts[owner][req.context, version], output[i])
                        offset += stride
            self.stats["inference_seconds"] += time.perf_counter() - start
            return output

        return finish() if slot is None else (ready, finish)


class Compute(Inference):
    def initialize_network(self, device, weights=None):
        self.profile = Profile()
        torch.set_num_threads(1)
        torch.manual_seed(self.config.seed)
        self.device = device_for_bf16(device)
        self.model = (
            Network(dtype=torch.float32).to(self.device)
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
            host = torch.empty((len(batch), 9), dtype=torch.float32, pin_memory=pinned)
            host_rows = host.numpy()
            for i, sample in enumerate(batch):
                host_rows[i, :3] = sample.wdl
                host_rows[i, 3] = sample.value_weight
                host_rows[i, 4:8] = sample.auxiliary
                host_rows[i, 8] = sample.aux_valid
            labels = host.to(self.device, non_blocking=pinned)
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
            for sample, row in enumerate(batch):
                for options, target, weight in row.decisions:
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
            policy_loss = (policy_losses / policy_weights.clamp_min(1e-12)).sum() / (
                policy_weights > 0
            ).sum().clamp_min(1)
            value_loss = (
                F.cross_entropy(values, returns, reduction="none") * value_weight
            ).sum() / (value_weight > 0).sum().clamp_min(1)
            aux_loss = (
                F.smooth_l1_loss(predicted_aux, auxiliary, reduction="none").mean(-1)
                * aux_mask
            ).sum() / aux_mask.sum().clamp_min(1).to(torch.float32)
            loss = policy_loss + value_loss + 0.1 * aux_loss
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
            )
        )
        if self.device.type == "cuda":
            host = torch.empty_like(scalars, device="cpu", pin_memory=True)
            host.copy_(scalars, non_blocking=True)
            yield torch.cuda.current_stream(self.device).record_event()
        else:
            host = scalars
        total, gradient, policy_value, value_value, aux_value = host.tolist()
        if not math.isfinite(total) or not math.isfinite(gradient):
            raise FloatingPointError("非有限损失或梯度")
        with self.profile.stage("training.optimizer", cuda=cuda):
            self.optimizer.step()
            self.sync_compute_weights()
        if self.device.type == "cuda":
            yield torch.cuda.current_stream(self.device).record_event()
        with self.profile.stage("training.report_sync"):
            self.stats["updates"] += 1
            self.stats["trained_samples"] += len(batch)
            self.stats["value_samples"] += sum(b.terminal for b in batch)
            self.stats["soft_value_samples"] += sum(b.bootstrap for b in batch)
            self.stats["weighted_value_samples"] += sum(
                int(b.value_weight > 0) for b in batch
            )
            self.stats["loss"] = {
                "policy": policy_value,
                "value": value_value,
                "auxiliary": aux_value,
                "gradient_norm": gradient,
            }
        self.profile.collect()
        self.stats["learning_seconds"] += time.perf_counter() - started
