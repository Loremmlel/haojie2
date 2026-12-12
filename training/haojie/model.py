"""实体主干只前向一次；局部记录池、几何注意力和条件参数头共享状态表示。"""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .native import (
    STATE_WIDTH, ACTION_FEATURES, ACTION_IDS, RELATION_WIDTH, ROLE_COUNT, KIND_COUNT,
    check_state_indices, check_option_indices, kind_attributes,
)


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
    width: int = 256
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


def masked_mean(values, mask):
    return (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class EntityWDLNetwork(nn.Module):
    architecture_key = "architecture_v8"
    format = "entity-wdl-v8"

    def __init__(self, config=None, *, dtype=torch.bfloat16):
        super().__init__()
        self.config = config or ModelConfig()
        d = self.config.width
        self.register_buffer(
            self.architecture_key, torch.tensor(list(asdict(self.config).values()))
        )
        self.state = nn.Linear(STATE_WIDTH - 2, d)
        self.roles = nn.Embedding(ROLE_COUNT, d)
        self.kinds = nn.Embedding(KIND_COUNT, d)
        self.attributes = nn.Linear(16, d, bias=False)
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
        self.live_query = nn.Linear(d, 1, bias=False)
        self.value = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Linear(d * 4, 128)),
                    ("1", nn.GELU()),
                    ("dropout", nn.Dropout(0.1)),
                    ("2", ScalarLinear(128, 3)),
                ]
            )
        )
        self.auxiliary = nn.Sequential(nn.Linear(d, 64), nn.GELU(), ScalarLinear(64, 4))
        self.unit_future = ScalarLinear(d, 2)
        self.action = nn.Linear(ACTION_FEATURES, d)
        self.categories = nn.Embedding(7 * KIND_COUNT, d)
        self.path = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d))
        self.policy = nn.Sequential(
            nn.Linear(d * 5, d), nn.GELU(), ScalarLinear(d, 1, bias=False)
        )
        self.slot_roles = nn.Embedding(7, d)
        nn.init.normal_(self.slot_roles.weight, mean=1.0, std=0.1)
        self._init_static_buffers(dtype=dtype)
        self.to(dtype=dtype)

    def _init_static_buffers(self, *, device=None, dtype=torch.bfloat16):
        self.register_buffer("kind_table", torch.tensor(kind_attributes(), device=device, dtype=dtype),
                             persistent=False)
        self.register_buffer(
            "category_offsets",
            torch.arange(7, device=device) * KIND_COUNT,
            persistent=False,
        )
        self.register_buffer(
            "path_scale",
            torch.tensor([9.0, 13.0, 256.0], device=device, dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "aux_roles",
            torch.tensor([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6], device=device),
            persistent=False,
        )

    def embed(self, features, ids, kinds):
        return (
            self.state(features[..., 2:])
            + self.roles(ids[..., 0])
            + F.embedding(ids[..., 1], kinds)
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
        kinds = self.kinds.weight + self.attributes(self.kind_table)
        x = self.embed(states, state_ids, kinds)
        if records.shape[1] or torch.is_grad_enabled():
            local = self.records(self.embed(records, record_ids, kinds))
        else:
            # 无记录推理保留空局部表。反向路径仍能区分零梯度与未参与参数。
            local = x[:, :0]
        if records.shape[1]:
            x = self.pool_records(x, local, record_mask, owners, record_ids)
        bias = self.relations(relations).unflatten(
            -1, (self.config.layers, self.config.heads)
        )
        bias = bias.permute(3, 0, 4, 1, 2).masked_fill(
            ~mask[None, :, None, None, :], -torch.inf
        )
        for block, layer_bias in zip(self.blocks, bias.unbind()):
            x = block(x, layer_bias)
        x = self.norm(x)
        pooled = self.value_features(x, states, mask, state_ids)
        return (x, local), self.value(pooled), self.auxiliary(x[:, 0])

    def pool_records(self, x, local, record_mask, owners, record_ids):
        # 标准拼批的全空记录轴长度为零。外部填充的 CPU 批次也可直接判空。
        if record_mask.device.type == "cpu" and not record_mask.any():
            return x + local[:, :0].sum() if torch.is_grad_enabled() else x
        grave = record_ids[..., 0] == 4
        n = x.shape[1]
        # 用稠密归约矩阵走单次 TensorCore bmm 替代 scatter_add_：
        # 既消除大量墓地集中归约到全局槽 0 的原子锁拥堵，又保持确定性与精确计数。
        one_hot = F.one_hot(owners, n).to(local.dtype)
        weights = torch.cat(
            (
                one_hot * (record_mask & grave)[..., None],
                one_hot * (record_mask & ~grave)[..., None],
            ),
            dim=2,
        ).transpose(1, 2)
        counts = (
            weights.float().sum(-1, keepdim=True).clamp_min_(1).sqrt_().to(x.dtype)
        )
        pooled = (torch.bmm(weights, local) / counts).unflatten(1, (2, n))
        return x + pooled[:, 0] + pooled[:, 1]

    def value_features(self, x, states, mask, state_ids):
        live = (
            mask
            & (state_ids[..., 0] == 2)
            & (states[..., 2] != 0)
            & (states[..., 4] == 0)
            & (states[..., 14] > 0)
        )
        hands = mask & (state_ids[..., 0] == 3)
        # 无存活单位时用有限下界，掩码清零后读出全零向量。
        scores = self.live_query(x).squeeze(-1).float()
        weights = scores.masked_fill(~live, torch.finfo(scores.dtype).min).softmax(-1)
        focused = ((weights * live).to(x.dtype)[..., None] * x).sum(1)
        return torch.cat((x[:, 0], masked_mean(x, live), masked_mean(x, hands), focused), -1)

    def evaluate(self, *inputs):
        context, logits, _ = self.encode(*inputs)
        probabilities = logits.float().softmax(-1)
        return context, probabilities[:, 0] - probabilities[:, 2], probabilities

    def leaf_value(self, items, device, pinned=False):
        return self.evaluate(*collate_states(items, device, pinned))[1]

    def pool_slots(self, auxiliary, valid):
        # 单槽分别学习各特征的权重，同一材料列表内保持排列不变；兼容 4D 批与 3D 紧凑批。
        auxiliary.masked_fill_(~valid[..., None], 0)
        auxiliary.mul_(self.slot_roles(self.aux_roles))
        counts = valid.sum(-1, keepdim=True, dtype=auxiliary.dtype).clamp_min_(1)
        return auxiliary.sum(-2) / counts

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
        selected = self.pool_slots(auxiliary, valid)
        a = self.action(actions) + self.categories(
            ids[..., :7] + self.category_offsets
        ).sum(2)
        if paths.shape[0]:
            coords = paths[:, 1:].to(a.dtype) / self.path_scale
            points = self.path(coords)
            total = a.new_zeros((b * k, d)).index_add_(0, paths[:, 0], points)
            a = a + total.reshape_as(a) / (actions[..., 10:11] * 256).clamp_min(1)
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

    def decode_packed(self, flat_table, opt_base, actions, ids, paths):
        # 紧凑 1D 选项批：消除 (B, K) 矩形填充，直接按每条选项的基准偏移查各自上下文表。
        refs = ids[:, 7:]
        positions = refs + opt_base[:, None]
        tokens = flat_table[positions]
        valid = refs[:, 2:] != 0
        selected = self.pool_slots(tokens[:, 2:], valid)
        a = self.action(actions) + self.categories(
            ids[:, :7] + self.category_offsets
        ).sum(1)
        if paths.shape[0]:
            coords = paths[:, 1:].to(a.dtype) / self.path_scale
            points = self.path(coords)
            total = a.new_zeros(a.shape).index_add_(0, paths[:, 0], points)
            a = a + total / (actions[:, 10:11] * 256).clamp_min(1)
        features = torch.cat(
            (
                a,
                tokens[:, 0],
                tokens[:, 1],
                selected,
                flat_table[opt_base],
            ),
            -1,
        )
        return self.policy(features).squeeze(-1)

    def description(self):
        return dict(
            architecture=asdict(self.config),
            parameters=sum(p.numel() for p in self.parameters()),
            state_width=STATE_WIDTH,
            action_features=ACTION_FEATURES,
            dtype="bfloat16",
            format=self.format,
        )

    @classmethod
    def from_weights(cls, weights, device):
        if cls.architecture_key not in weights:
            raise ValueError("仅支持 v8 权重")
        target = torch.device(device)
        # 在 meta 设备建骨架再直接按目标设备分配，跳过无用 CPU 随机初始化且不消耗 RNG。
        with torch.device("meta"):
            model = cls(ModelConfig(*weights[cls.architecture_key].tolist()))
        model = model.to_empty(device=target)
        model._init_static_buffers(device=target, dtype=torch.bfloat16)
        model.load_state_dict(weights)
        return model.eval()


Network = EntityWDLNetwork


def _batch(arrays, device, pinned):
    result = []
    for array, dtype in arrays:
        t = torch.from_numpy(array)
        if array.dtype == np.uint16 and dtype == torch.bfloat16:
            t = t.view(torch.bfloat16)
        if pinned:
            t = torch.empty(t.shape, dtype=dtype, pin_memory=True).copy_(t)
        result.append(t.to(device=device, dtype=dtype, non_blocking=pinned))
    return tuple(result)


def _feature_rows(array, dtype):
    # 混合批只把普通浮点行舍入一次，回放的 BF16 位直接复制。
    if dtype == np.uint16 and array.dtype != np.uint16:
        return torch.from_numpy(array).to(torch.bfloat16).view(torch.uint16).numpy()
    return array


def _aligned(size):
    return ((int(size) + 7) // 8) * 8


def collate_states(items, device, pinned=False, profile=None, scope="states"):
    with profile.stage(scope + ".collate_cpu") if profile else nullcontext():
        b = len(items)
        ns = np.array([len(item[0]) for item in items])
        ms = np.array([len(item[1]) for item in items])
        n, m = _aligned(ns.max()), _aligned(ms.max())
        dtype = (
            np.uint16
            if any(item[j].dtype == np.uint16 for item in items for j in (0, 1, 3))
            else np.float32
        )
        states, records = (np.zeros((b, size, STATE_WIDTH), dtype) for size in (n, m))
        entity_ids, record_ids = (np.zeros((b, size, 3), np.int32) for size in (n, m))
        owners = np.zeros((b, m), np.int32)
        relations = np.zeros((b, n, n, 8), dtype)
        for i, (s, r, o, g, si, ri) in enumerate(items):
            states[i, : len(s)] = _feature_rows(s, dtype)
            records[i, : len(r)] = _feature_rows(r, dtype)
            owners[i, : len(o)] = o
            relations[i, : len(s), : len(s)] = _feature_rows(g, dtype)
            entity_ids[i, : len(s)], record_ids[i, : len(r)] = si, ri
        check_state_indices(owners, entity_ids, record_ids, ns)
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


def collate_options(items, device, pinned=False):
    sizes = np.array([len(item[0]) for item in items])
    k = _aligned(sizes.max())
    dtype = (
        np.uint16 if any(item[0].dtype == np.uint16 for item in items) else np.float32
    )
    features = np.zeros((len(items), k, ACTION_FEATURES), dtype)
    ids = np.zeros((len(items), k, ACTION_IDS), np.int32)
    paths = np.empty((sum(len(item[2]) for item in items), 4), np.int64)
    offset = 0
    for i, (f, index, points) in enumerate(items):
        features[i, : len(f)], ids[i, : len(f)] = _feature_rows(f, dtype), index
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


def collate_options_packed(items, bases, device, pinned=False, *, bounds=None):
    sizes = np.array([len(item[0]) for item in items], dtype=np.int64)
    total = int(sizes.sum())
    dtype = (
        np.uint16 if any(item[0].dtype == np.uint16 for item in items) else np.float32
    )
    features = np.empty((total, ACTION_FEATURES), dtype)
    ids = np.empty((total, ACTION_IDS), np.int32)
    paths = np.empty((sum(len(item[2]) for item in items), 4), np.int64)
    opt_offset = 0
    path_offset = 0
    for i, (f, index, points) in enumerate(items):
        if bounds is not None:
            check_option_indices(index, *bounds[i], points)
        count = len(f)
        features[opt_offset : opt_offset + count] = _feature_rows(f, dtype)
        ids[opt_offset : opt_offset + count] = index
        if len(points):
            part = paths[path_offset : path_offset + len(points)]
            part[:] = points
            part[:, 0] += opt_offset
            path_offset += len(points)
        opt_offset += count
    opt_base = np.repeat(np.asarray(bases, dtype=np.int64), sizes)
    return _batch(
        (
            (features, torch.bfloat16),
            (ids, torch.long),
            (paths, torch.long),
            (opt_base, torch.long),
        ),
        device,
        pinned,
    )
