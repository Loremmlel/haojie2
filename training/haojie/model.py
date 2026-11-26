"""实体主干只前向一次；局部记录池、几何注意力和条件参数头共享状态表示。"""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STATE_WIDTH = 128
ACTION_FEATURES = 11
ACTION_IDS = 22
RELATION_WIDTH = 8


def device_for_bf16(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用；CPU 验收可选择 --device cpu")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("训练与推理要求硬件原生 BF16")
    return device


@dataclass
class ModelConfig:
    width: int = 384
    layers: int = 6
    heads: int = 8
    expansion: int = 4


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.heads = config.heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.output = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * config.expansion),
            nn.GELU(),
            nn.Linear(d * config.expansion, d),
        )

    def forward(self, x, bias):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.output(attention.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.norm2(x))


class ScalarLinear(nn.Linear):
    def forward(self, x):
        return F.linear(
            x.float(),
            self.weight.float(),
            None if self.bias is None else self.bias.float(),
        )


def expectation(logits):
    probabilities = logits.float().softmax(-1)
    return probabilities[:, 0] - probabilities[:, 2]


def wdl_target(value):
    return torch.stack((value.clamp_min(0), 1 - value.abs(), (-value).clamp_min(0)), -1)


def masked_mean(values, mask):
    return (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class Network(nn.Module):
    @classmethod
    def from_weights(cls, weights, device, *, upgrade_slots=False):
        if "architecture_v5" not in weights:
            raise ValueError("当前训练只接受 v5 权重，历史权重可用于独立评测")
        # 加载冻结棋手不消耗学习器的 Dropout 随机流。
        with torch.random.fork_rng(devices=[]):
            model = cls(ModelConfig(*weights["architecture_v5"].tolist())).to(device)
        if "slot_roles.weight" not in weights:
            if upgrade_slots:
                weights = {
                    **weights,
                    "slot_roles.weight": model.slot_roles.weight.detach(),
                }
            else:
                model.slot_roles = None
        model.load_state_dict(weights)
        return model.eval()

    def __init__(self, config=None, *, dtype=torch.bfloat16):
        super().__init__()
        self.config = config or ModelConfig()
        d = self.config.width
        self.register_buffer(
            "architecture_v5", torch.tensor(list(asdict(self.config).values()))
        )
        self.state = nn.Linear(STATE_WIDTH - 2, d)
        self.roles = nn.Embedding(32, d)
        self.kinds = nn.Embedding(128, d)
        self.records = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.relations = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, self.config.layers * self.config.heads),
        )
        self.blocks = nn.ModuleList(
            Block(self.config) for _ in range(self.config.layers)
        )
        self.norm = nn.LayerNorm(d)
        self.value = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Linear(d * 3, 128)),
                    ("1", nn.GELU()),
                    ("dropout", nn.Dropout(0.1)),
                    ("2", ScalarLinear(128, 3)),
                ]
            )
        )
        self.auxiliary = nn.Sequential(nn.Linear(d, 64), nn.GELU(), ScalarLinear(64, 4))
        self.action = nn.Linear(ACTION_FEATURES, d)
        self.categories = nn.Embedding(7 * 128, d)
        self.register_buffer(
            "category_offsets", torch.arange(7) * 128, persistent=False
        )
        self.path = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d))
        self.policy = nn.Sequential(
            nn.Linear(d * 5, d), nn.GELU(), ScalarLinear(d, 1, bias=False)
        )
        # 追加在已有参数之后，早期 v5 的 AdamW 参数序号仍然有效。
        self.slot_roles = nn.Embedding(7, d)
        nn.init.normal_(self.slot_roles.weight, mean=1.0, std=0.1)
        self.register_buffer(
            "aux_roles",
            torch.tensor([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6]),
            persistent=False,
        )
        self.to(dtype=dtype)

    def embed(self, features, ids):
        return (
            self.state(features[..., 2:])
            + self.roles(ids[..., 0])
            + self.kinds(ids[..., 1])
        )

    def encode(
        self,
        states,
        mask,
        records,
        record_mask,
        owners,
        state_ids,
        record_ids,
        relations,
    ):
        x = self.embed(states, state_ids)
        local = self.records(self.embed(records, record_ids))
        if records.shape[1]:
            # 墓地单独归约，活跃全局机制与实体附属记录按各自归属汇总。
            grave = record_ids[..., 0] == 4
            for selected in (record_mask & grave, record_mask & ~grave):
                pooled = torch.zeros_like(x).scatter_add_(
                    1, owners[..., None].expand_as(local), local * selected[..., None]
                )
                counts = x.new_zeros(x.shape[:2]).scatter_add_(
                    1, owners, selected.to(x.dtype)
                )
                x = x + pooled / counts.clamp_min(1).sqrt()[..., None]
        bias = self.relations(relations).unflatten(
            -1, (self.config.layers, self.config.heads)
        )
        bias = bias.permute(3, 0, 4, 1, 2).masked_fill(
            ~mask[None, :, None, None, :], -torch.inf
        )
        for block, layer_bias in zip(self.blocks, bias.unbind()):
            x = block(x, layer_bias)
        x = self.norm(x)
        live = (
            mask
            & (state_ids[..., 0] == 2)
            & (states[..., 4] == 0)
            & (states[..., 14] > 0)
        )
        hands = mask & (state_ids[..., 0] == 3)
        pooled = torch.cat((x[:, 0], masked_mean(x, live), masked_mean(x, hands)), -1)
        return (x, local), self.value(pooled), self.auxiliary(x[:, 0])

    def evaluate(self, *inputs):
        context, logits, aux = self.encode(*inputs)
        return context, expectation(logits), aux

    def leaf_value(self, items, device, pinned=False):
        return self.evaluate(*collate_states(items, device, pinned))[1]

    def decode(self, context, actions, mask, ids, paths):
        entities, records = context
        b, k, _ = actions.shape
        d = entities.shape[-1]
        refs = ids[..., 7:]
        # 实体从零递增，局部记录从负一递减，拼成同一段连续下标。
        if records.shape[1]:
            table = torch.cat((records.flip(1), entities), 1)
            positions = refs + records.shape[1]
        else:
            table, positions = entities, refs
        tokens = table.gather(
            1, positions.flatten(1)[..., None].expand(-1, -1, d)
        ).reshape(b, k, -1, d)
        valid = refs[..., 2:] != 0
        auxiliary = tokens[:, :, 2:]
        if self.slot_roles is None:
            selected = (auxiliary * valid[..., None]).sum(2)
        else:
            # 单槽分别学习各特征的权重，同一材料列表内保持排列不变。
            auxiliary.masked_fill_(~valid[..., None], 0)
            auxiliary.mul_(self.slot_roles(self.aux_roles))
            counts = valid.sum(-1, keepdim=True, dtype=actions.dtype).clamp_min_(1)
            selected = auxiliary.sum(2) / counts
        a = self.action(actions) + self.categories(
            ids[..., :7] + self.category_offsets
        ).sum(2)
        if paths.shape[0]:
            coords = paths[:, 1:].to(a.dtype) / a.new_tensor([9, 13, 256])
            points = self.path(coords)
            total = a.new_zeros((b * k, d)).index_add_(0, paths[:, 0], points)
            a = a + total.reshape_as(a) / (actions[..., 10:] * 256).clamp_min(1)
        features = torch.cat(
            (
                a,
                tokens[:, :, 0],
                tokens[:, :, 1],
                selected,
                entities[:, :1].expand_as(a),
            ),
            -1,
        )
        return self.policy(features).squeeze(-1).masked_fill(~mask, -torch.inf)

    def description(self):
        return dict(
            architecture=asdict(self.config),
            parameters=sum(p.numel() for p in self.parameters()),
            state_width=STATE_WIDTH,
            action_features=ACTION_FEATURES,
            dtype="bfloat16",
            format="entity-wdl-v5",
        )


def _batch(arrays, device, pinned):
    result = []
    for array, dtype in arrays:
        t = torch.from_numpy(array)
        if pinned:
            t = torch.empty(t.shape, dtype=dtype, pin_memory=True).copy_(t)
        result.append(t.to(device=device, dtype=dtype, non_blocking=pinned))
    return tuple(result)


def _aligned(size):
    return ((int(size) + 7) // 8) * 8


def collate_states(
    items, device, pinned=False, profile=None, scope="states", cuda=False
):
    with profile.stage(scope + ".collate_cpu") if profile else nullcontext():
        b = len(items)
        ns = np.array([len(item[0]) for item in items])
        ms = np.array([len(item[1]) for item in items])
        n, m = _aligned(ns.max()), _aligned(ms.max())
        states, records = (
            np.zeros((b, size, STATE_WIDTH), np.float32) for size in (n, m)
        )
        entity_ids, record_ids = (np.zeros((b, size, 3), np.int32) for size in (n, m))
        owners = np.zeros((b, m), np.int32)
        relations = np.zeros((b, n, n, 8), np.float32)
        for i, (s, r, o, g, si, ri) in enumerate(items):
            states[i, : len(s)], records[i, : len(r)], owners[i, : len(o)] = s, r, o
            relations[i, : len(s), : len(s)] = g
            entity_ids[i, : len(s)], record_ids[i, : len(r)] = si, ri
    return _batch(
        (
            (states, torch.bfloat16),
            (np.arange(n) < ns[:, None], torch.bool),
            (records, torch.bfloat16),
            (np.arange(m) < ms[:, None], torch.bool),
            (owners, torch.long),
            (entity_ids, torch.long),
            (record_ids, torch.long),
            (relations, torch.bfloat16),
        ),
        device,
        pinned,
    )


def collate_options(
    items, device, pinned=False, profile=None, scope="options", cuda=False
):
    sizes = np.array([len(item[0]) for item in items])
    k = _aligned(sizes.max())
    features = np.zeros((len(items), k, ACTION_FEATURES), np.float32)
    ids = np.zeros((len(items), k, ACTION_IDS), np.int32)
    paths = np.empty((sum(len(item[2]) for item in items), 4), np.int64)
    offset = 0
    for i, (f, index, points) in enumerate(items):
        features[i, : len(f)], ids[i, : len(f)] = f, index
        part = paths[offset : offset + len(points)]
        part[:] = points
        part[:, 0] += i * k
        offset += len(points)
    return _batch(
        (
            (features, torch.bfloat16),
            (np.arange(k) < sizes[:, None], torch.bool),
            (ids, torch.long),
            (paths, torch.long),
        ),
        device,
        pinned,
    )
