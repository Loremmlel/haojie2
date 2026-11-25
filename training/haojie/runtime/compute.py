"""GPU 计算所有者；共用推理与学习数学，协调端仅持有 CPU 恢复状态。"""

import time
import math

import numpy as np
import torch
from torch.nn import functional as F

from ..model import Network, collate_states, collate_options, device_for_bf16
from ..profiling import Profile
from ..native_pool import PackedInputs
from .optimizer import CompensatedAdamW


class Compute:
    # 384 宽模型自对弈可同时用到二十余版；按需装载和发布共用这些槽位。
    inference_model_limit = 32

    def initialize_network(self, device, weights=None):
        self.profile = Profile()
        torch.set_num_threads(1)
        torch.manual_seed(self.config.seed)
        self.device = torch.device(device)
        self.model = (
            Network(relative_policy=self.config.comparison).to(self.device)
            if weights is None
            else Network.from_weights(weights, self.device)
        )
        if self.config.comparison:
            self.model.enable_relative_policy()
            if self.config.value_game_budget:
                self.model.enable_per_game_value()
            elif "per_game_value_v1" in self.model._buffers:
                raise ValueError("逐局价值权重需要正的 value_game_budget")
            if self.config.freeze_board_value:
                if not hasattr(self.model, "board_value"):
                    raise ValueError("所载入的棋手缺少独立棋盘价值头")
                self.model.board_value.requires_grad_(False)
            self.optimizer = CompensatedAdamW(
                self.model.parameters(), self.config.learning_rate, 0.0001
            )
            return
        if "relative_policy_v1" in self.model._buffers:
            raise ValueError("相对打分权重须用于 comparison 训练")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=0.0001,
            foreach=False,
        )
        for parameter in self.model.parameters():
            # 更新次数使用整数；参数和两组动量均保留 BF16。
            self.optimizer.state[parameter] = {
                "step": torch.tensor(0, dtype=torch.int64),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }

    def activate(self):
        device = device_for_bf16(self.config.device)
        if device == self.device:
            return
        self.model.to(device)
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if key != "step":
                    state[key] = value.to(device)
        self.device = device

    def restore_optimizer(self, state):
        self.optimizer.load_state_dict(state)
        if not self.config.comparison:
            for group in self.optimizer.param_groups:
                group["foreach"] = False
        for value in self.optimizer.state.values():
            value["step"] = value["step"].to(device="cpu", dtype=torch.int64)

    def inference_model(self, version):
        if version not in self.inference_models:
            if len(self.inference_models) >= self.inference_model_limit:
                self.inference_models.pop(next(iter(self.inference_models)))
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

    def infer(self, jobs, *, slot=None, models=None):
        with self.profile.stage("inference.activate"):
            self.activate()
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
                grouped.setdefault((version, request.op), []).append(i)
            self.profile.observe("inference.input_batch", len(jobs))
            self.profile.observe("inference.groups", len(grouped))
        start = time.perf_counter()
        with torch.inference_mode():
            for (version, op), indices in grouped.items():
                with self.profile.stage("inference.group_sort"):
                    indices.sort(key=lambda i: len(jobs[i][1].arrays[0]))
                with self.profile.stage("inference.model_lookup"):
                    model = (
                        models[version]
                        if models is not None
                        else self.inference_model(version)
                    )
                for offset in range(0, len(indices), self.config.inference_batch):
                    selection = indices[offset : offset + self.config.inference_batch]
                    if self.profile.enabled:
                        arrays = [jobs[i][1].arrays for i in selection]
                        self.profile.observe(op + ".batch", len(selection))
                        sizes = [len(a[0]) for a in arrays]
                        self.profile.observe(op + ".elements", sum(sizes))
                        self.profile.observe(
                            op + ".padded_elements", len(sizes) * max(sizes)
                        )
                        if op == "encode":
                            self.profile.observe(
                                "encode.attention_pairs", sum(n * n for n in sizes)
                            )
                            self.profile.observe(
                                "encode.padded_attention_pairs",
                                len(sizes) * max(sizes) ** 2,
                            )
                            records = [len(a[1]) for a in arrays]
                            self.profile.observe("encode.records", sum(records))
                            self.profile.observe(
                                "encode.padded_records", len(records) * max(records)
                            )
                    sampled = self.profile.select(op, 32, len(selection))
                    cuda = sampled and self.device.type == "cuda"
                    native = self.device.type == "cuda" and hasattr(
                        jobs[selection[0]][1], "_batch"
                    )
                    if native and (op != "value" or hasattr(model, "board_value")):
                        if not hasattr(self, "packed_inputs"):
                            self.packed_inputs = PackedInputs(self.device)
                        with self.profile.stage("inference." + op + ".native_pack"):
                            native_tensors = self.packed_inputs.pack(
                                [jobs[i][1] for i in selection]
                            )
                    else:
                        native_tensors = None
                    if op == "encode":
                        tensors = native_tensors or collate_states(
                            [jobs[i][1].arrays for i in selection],
                            self.device,
                            pinned=self.device.type == "cuda",
                            profile=self.profile,
                            scope="inference.encode",
                            cuda=cuda,
                        )
                        with self.profile.stage(
                            "inference.encode.network_submit", cuda=cuda
                        ):
                            context, values, aux = model.encode(*tensors)
                        with self.profile.stage(
                            "inference.encode.pack_submit", cuda=cuda
                        ):
                            packed_tensor = torch.cat((values[:, None], aux), 1).view(
                                torch.uint16
                            )
                        with self.profile.stage(
                            "inference.encode.scatter_cache", cuda=cuda
                        ):
                            for row, i in enumerate(selection):
                                _, request, owner = jobs[i]
                                cache = self.contexts.setdefault(owner, {})
                                cache[request.context, version] = context[
                                    row, : len(request.arrays[0])
                                ].clone()
                        self.stats["inference_roots"] += len(selection)
                    elif op == "value":
                        values = (
                            model.board_score(*native_tensors)
                            if native_tensors is not None
                            else model.leaf_value(
                                [jobs[i][1].arrays for i in selection],
                                self.device,
                                pinned=self.device.type == "cuda",
                            )
                        )
                        packed_tensor = values[:, None].view(torch.uint16)
                        self.stats["inference_values"] += len(selection)
                    else:
                        with self.profile.stage(
                            "inference.decode.context_pack", cuda=cuda
                        ):
                            contexts = [
                                self.contexts[jobs[i][2]][(jobs[i][1].context, version)]
                                for i in selection
                            ]
                            context = torch.nn.utils.rnn.pad_sequence(
                                contexts, batch_first=True
                            )
                        tensors = native_tensors or collate_options(
                            [jobs[i][1].arrays[0] for i in selection],
                            self.device,
                            pinned=self.device.type == "cuda",
                            profile=self.profile,
                            scope="inference.decode",
                            cuda=cuda,
                        )
                        with self.profile.stage(
                            "inference.decode.network_submit", cuda=cuda
                        ):
                            packed_tensor = model.decode(context, *tensors).view(
                                torch.uint16
                            )
                        self.stats["inference_decodes"] += len(selection)
                    parts.append(packed_tensor.reshape(-1))
                    layouts.append((selection, packed_tensor.shape[1], op))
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
                                values.numel(), dtype=torch.uint16, pin_memory=True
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
                for selection, stride, op in layouts:
                    for i in selection:
                        size = len(jobs[i][1].arrays[0]) if op == "decode" else stride
                        output[i] = flat[offset : offset + size].copy()
                        version, req, owner = jobs[i]
                        if (
                            op == "encode"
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

    def update(self, batch):
        for ready in self.update_steps(batch):
            ready.synchronize()

    def update_steps(self, batch):
        with self.profile.stage("training.activate"):
            self.activate()
        started = time.perf_counter()
        sampled = self.profile.select("training", 8, len(batch))
        cuda = sampled and self.device.type == "cuda"
        with self.profile.stage("training.prepare"):
            tensors = collate_states(
                [b[0] for b in batch],
                self.device,
                pinned=self.device.type == "cuda",
                profile=self.profile,
                scope="training.prepare.states",
                cuda=cuda,
            )
            returns = torch.tensor(
                [b[2] for b in batch], device=self.device, dtype=torch.bfloat16
            )
            value_weight = torch.tensor(
                [b[3] for b in batch], device=self.device, dtype=torch.bfloat16
            )
            auxiliary = torch.tensor(
                np.stack([b[4] for b in batch]),
                device=self.device,
                dtype=torch.bfloat16,
            )
            aux_mask = torch.tensor(
                [b[5] for b in batch], device=self.device, dtype=torch.bool
            )
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
        with self.profile.stage("training.forward_loss", cuda=cuda):
            context, values, predicted_aux = self.model.encode(*tensors)
            groups = {}
            for sample, row in enumerate(batch):
                for options, target, weight in row[1]:
                    groups.setdefault(max(1, len(options)).bit_length(), []).append(
                        (sample, options, target, weight)
                    )
            policy_losses = torch.zeros(
                len(batch), dtype=torch.bfloat16, device=self.device
            )
            feedback = [r[11] if len(r) > 11 else None for r in batch]
            terminal_indices = [i for i, f in enumerate(feedback) if f is not None]
            if terminal_indices:
                trajectory_logp = torch.zeros_like(policy_losses)
            for decisions in groups.values():
                options = collate_options(
                    [d[1] for d in decisions],
                    self.device,
                    pinned=self.device.type == "cuda",
                    profile=self.profile,
                    scope="training.forward_loss.options",
                    cuda=cuda,
                )
                indices = torch.tensor(
                    [d[0] for d in decisions], dtype=torch.int64, device=self.device
                )
                # 访问分布先在主机拼齐，避免每个条件前缀单独回等 CUDA。
                pinned = self.device.type == "cuda"
                host_target = torch.zeros(
                    options[1].shape, dtype=torch.bfloat16, pin_memory=pinned
                )
                for i, d in enumerate(decisions):
                    host_target[i, : len(d[2])].copy_(torch.from_numpy(d[2]))
                target = host_target.to(self.device, non_blocking=pinned)
                weight = torch.tensor(
                    [d[3] for d in decisions], dtype=torch.bfloat16, device=self.device
                )
                logits = self.model.decode(context.index_select(0, indices), *options)
                logp = F.log_softmax(logits, -1).masked_fill(~options[1], 0)
                selected_logp = (target * logp).sum(-1)
                if terminal_indices:
                    mix = weight.new_tensor(
                        [
                            feedback[d[0]][2] if feedback[d[0]] is not None else 0.0
                            for d in decisions
                        ]
                    )
                    # 当时按同一混合分布逐前缀抽样。完整路径的对数概率是各层之和。
                    legal_count = options[1].sum(-1).to(mix.dtype)
                    probability = (1 - mix) * selected_logp.exp() + mix / legal_count
                    trajectory_logp = trajectory_logp.index_add(
                        0, indices, probability.clamp_min(1e-30).log() * (mix > 0)
                    )
                    weight = weight * (mix == 0)
                policy_losses = policy_losses.index_add(
                    0, indices, -selected_logp * weight
                )
            if terminal_indices:
                idx = torch.tensor(terminal_indices, device=self.device)
                old = policy_losses.new_tensor(
                    [feedback[i][0] for i in terminal_indices]
                )
                advantage = policy_losses.new_tensor(
                    [feedback[i][1] for i in terminal_indices]
                )
                ratio = (
                    (trajectory_logp.index_select(0, idx) - old).clamp(-16, 16).exp()
                )
                surrogate = torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                )
                policy_losses = policy_losses.index_add(0, idx, -surrogate)
            policy_loss = policy_losses.mean()
            denominator = (
                len(batch)
                if self.config.comparison
                else (value_weight > 0).sum().clamp_min(1).to(torch.bfloat16)
            )
            value_loss = (
                (values - returns).square() * value_weight
            ).sum() / denominator
            aux_loss = policy_loss.new_zeros(())
            if not self.config.trajectory_fraction:
                aux_loss = (
                    F.smooth_l1_loss(predicted_aux, auxiliary, reduction="none").mean(
                        -1
                    )
                    * aux_mask
                ).sum() / aux_mask.sum().clamp_min(1).to(torch.bfloat16)
            loss = policy_loss + value_loss + 0.1 * aux_loss
            if self.config.value_game_budget and not hasattr(self.model, "board_value"):
                # 共享主干残差在真终局少时约束幅度；独立读出只用已知胜负学习。
                support = (
                    self.stats.get("opening_value_samples", 0)
                    / self.config.value_game_budget
                )
                prior = self.model.public_value_logit(
                    tensors[0], tensors[1], tensors[5]
                ).tanh()
                prior_loss = (values - prior).square().mean() / (
                    len(batch) * (1 + support / 32)
                )
                loss = loss + prior_loss
        self.profile.collect()
        with self.profile.stage("training.backward", cuda=cuda):
            loss.backward()
            if hasattr(self.model, "board_value") and not any(row[3] for row in batch):
                # 纯策略批次也跳过这个参数的 AdamW 动量和衰减。
                self.model.board_value.weight.grad = None
        with self.profile.stage("training.clip_grad", cuda=cuda):
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 1.0, error_if_nonfinite=False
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
        if self.device.type == "cuda":
            yield torch.cuda.current_stream(self.device).record_event()
        with self.profile.stage("training.report_sync"):
            self.stats["updates"] += 1
            self.stats["trained_samples"] += len(batch)
            if terminal_indices:
                self.stats["trained_trajectory_positions"] = self.stats.get(
                    "trained_trajectory_positions", 0
                ) + len(terminal_indices)
            self.stats["value_samples"] += sum(b[6] for b in batch)
            for key in ("opening", "curriculum"):
                name = key + "_value_samples"
                self.stats[name] = self.stats.get(name, 0) + sum(
                    len(b) > 10 and b[10] == key and b[6] for b in batch
                )
            self.stats["soft_value_samples"] += sum(b[7] for b in batch)
            self.stats["trained_teacher_positions"] += sum(b[8] for b in batch)
            self.stats["demo_value_samples"] = self.stats.get(
                "demo_value_samples", 0
            ) + sum(len(b) > 9 and b[9] for b in batch)
            self.stats["loss"] = {
                "policy": policy_value,
                "value": value_value,
                "auxiliary": aux_value,
                "gradient_norm": gradient,
            }
        self.profile.collect()
        self.stats["learning_seconds"] += time.perf_counter() - started
