"""训练和独立评测共用的推理交付。请求持有根版本，输出槽借用至调用方完成回填。"""

from functools import cached_property
import time

import torch

from ..native import FrozenHead
from ..native_pool import PackedInputs
from .graph_router import GraphRouter

# 与原生队列分组一致，最小发布图桶为四行。
SMALL_FROZEN_BATCH = 3


class Inference:
    @cached_property
    def device_api(self):
        # 执行器从初始化到销毁只绑定一个设备，CPU 路径不创建流和事件。
        return None if self.device.type == "cpu" else torch.get_device_module(self.device)

    def init_inference(self, model=None, *, training=False):
        self.graphs = GraphRouter(self.device, self.config, model, training=training)
        self.batch_mix = {
            key: dict(batches=0, requests=0)
            for key in ("published", "frozen_small", "frozen_large")
        } if training else None

    def _count_batch(self, version, count):
        if self.batch_mix is None:
            return None, None
        if version == self.published:
            group = "published"
        else:
            group = "frozen_small" if count <= SMALL_FROZEN_BATCH else "frozen_large"
        row = self.batch_mix[group]
        index = row["batches"]
        row["batches"] += 1
        row["requests"] += count
        return group, index

    def _copy_outputs(self, flat, slot, asynchronous):
        if not asynchronous or self.device_api is None:
            return None, flat.cpu().numpy()
        host = self.outputs[slot]
        if host is None or host.numel() < flat.numel():
            host = self.outputs[slot] = torch.empty(flat.numel(), pin_memory=True)
        view = host[: flat.numel()].view(flat.shape)
        view.copy_(flat, non_blocking=True)
        ready = self.device_api.current_stream(self.device).record_event()
        return ready, view.numpy()

    @torch.inference_mode()
    def infer(self, batch, *, asynchronous=False):
        start = time.perf_counter()
        d, b = batch.desc, batch.count
        with self.profile.stage("inference.model_lookup"):
            model = self.inference_model(d.version)
            head = getattr(model, "_frozen_head", None)
            if head is None or head.version != d.version:
                head = model._frozen_head = FrozenHead(d.version, model.policy_weights())
        if not hasattr(self, "packed_inputs"):
            slots = getattr(self.config, "wave_slots", 2)
            self.packed_inputs = PackedInputs(self.device, self.config.inference_batch, slots=slots)
            self.outputs = [None] * slots
        values_only = d.boundaries == b and hasattr(batch, "reply_values")
        board = None
        with self.profile.stage("inference.state.native_pack"):
            if self.device.type == "xpu" and not self.graphs.enabled:
                tensors, board = self.packed_inputs.pack_with_board(batch, spatial=not values_only)
            else:
                tensors = self.packed_inputs.pack(batch, compact=self.graphs.enabled)
        self.profile.observe("state.batch", b)
        self.profile.observe("state.elements", d.entities)
        self.profile.observe("state.records", d.records)
        self.profile.observe("state.attention_pairs", d.pairs)
        # 分组和采样序号由提交时的版本决定。异步回填时可能已经发布下一版。
        group, index = self._count_batch(d.version, b)
        sampled = self.profile.select("state", self.profile.inference_every, b, index=index)
        with self.profile.stage(
            "inference.state.network_submit",
            device_api=self.device_api if sampled else None,
            batch_group=group,
        ):
            replay = self.graphs.evaluate(model, tensors, d, b, group)
            if replay is not None:
                (entities, records), values, wdl = replay.outputs
            elif values_only:
                values, wdl = model.evaluate_values(*PackedInputs.expand(tensors), board=board)
            else:
                (entities, records), values, wdl = model.evaluate(
                    *PackedInputs.expand(tensors), board=board
                )
        with self.profile.stage("inference.state.return"):
            # 全边界叶节点只回传 [B, 4]，跳过无用的策略上下文拷贝。
            fields = (values[:, None], wdl)
            if not values_only:
                fields += (entities.flatten(1), records.flatten(1))
            flat = torch.cat(fields, dim=1)
            padded = replay is not None and replay.padded
            if replay is not None:
                replay.owner.mark_consumed()
            ready, array = self._copy_outputs(flat, batch.slot, asynchronous)
        self.stats["inference_roots"] += b - d.boundaries
        self.stats["inference_values"] += d.boundaries
        self.stats["inference_batches"] += 1
        self.stats["inference_seconds"] += time.perf_counter() - start
        self.profile.collect()

        def finish():
            if self.profile.enabled and group is not None:
                # 异步批在回填前才算结果就绪。不同波次可以重叠，不能作为设备占用相加。
                elapsed_us = round((time.perf_counter() - start) * 1e6)
                self.profile.observe(f"state.service_us.{group}", elapsed_us)
            if values_only:
                batch.reply_values(array, head, padded)
            else:
                batch.reply(array, head, padded)

        if asynchronous:
            return ready, finish
        finish()
