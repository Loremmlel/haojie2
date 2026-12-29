"""实体主干只前向一次；局部记录池、几何注意力和条件参数头共享状态表示。"""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .backends.pytorch import device_for_bf16
from .entity_features import board_coordinates, value_masks
from .local_policy import LocalPolicy
from .native import (
    STATE_WIDTH, ACTION_FEATURES, ACTION_IDS, ROLE_COUNT, KIND_COUNT,
    check_state_indices, kind_attributes, POLICY_WIDTH, RELATION_WIDTH,
)


@dataclass
class ModelConfig:
    width: int = 256
    layers: int = 6
    heads: int = 8
    expansion: int = 4
    relation_width: int = 32
    value_width: int = 128
    value_heads: int = 1
    aux_width: int = 64
    unit_width: int = 0

    def is_v93_heads(self):
        return (
            self.relation_width,
            self.value_width,
            self.value_heads,
            self.aux_width,
            self.unit_width,
        ) == (32, 128, 1, 64, 0)


def limit_qkv_gradient(gradient, limit):
    # 按局面独立限幅，保留其余样本和残差支路的梯度。只在反向归约时用 FP32。
    norm = torch.linalg.vector_norm(gradient, dim=(1, 2), keepdim=True, dtype=torch.float32)
    return gradient * (limit / norm.clamp_min(limit)).to(gradient.dtype)


class Block(nn.Module):
    qkv_grad_limit = None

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
        projected = self.qkv(self.norm1(x))
        limit = self.qkv_grad_limit
        if limit is not None and self.training and projected.requires_grad:
            projected.register_hook(lambda g: limit_qkv_gradient(g, limit))
        q, k, v = (
            projected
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
    architecture_key = "architecture_v93"
    extended_architecture_key = "architecture_v94"
    format = "entity-wdl-v9.3"
    extended_format = "entity-wdl-v9.4"
    additions = {
        "local_policy.modes": (2, 16),
        "local_policy.path_readout": (8,),
        "local_policy.neutral_readout": (8,),
    }

    @classmethod
    def marker_key_for(cls, config):
        return cls.architecture_key if config.is_v93_heads() else cls.extended_architecture_key

    @classmethod
    def format_for(cls, config):
        return cls.format if config.is_v93_heads() else cls.extended_format

    @classmethod
    def current_marker(cls, weights):
        for key in (cls.extended_architecture_key, cls.architecture_key):
            if key in weights:
                return key
        return None

    @classmethod
    def any_marker(cls, weights):
        return cls.current_marker(weights) or cls.legacy_key(weights)

    @classmethod
    def config_from_weights(cls, weights):
        marker = cls.any_marker(weights)
        if marker is None:
            raise ValueError("仅支持 v9 权重")
        return ModelConfig(*weights[marker].tolist())

    def __init__(self, config=None, *, dtype=torch.bfloat16):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        d = c.width
        if (
            min(d, c.layers, c.heads, c.expansion, c.relation_width, c.value_width, c.value_heads, c.aux_width) < 1
            or c.unit_width < 0
            or d % c.heads
            or d % c.value_heads
        ):
            raise ValueError("模型架构参数无效")
        self._marker_key = self.marker_key_for(c)
        self._format = self.format_for(c)
        arch_values = (
            [c.width, c.layers, c.heads, c.expansion]
            if c.is_v93_heads()
            else list(asdict(c).values())
        )
        self.register_buffer(self._marker_key, torch.tensor(arch_values))
        self.state = nn.Linear(STATE_WIDTH - 2, d)
        self.roles = nn.Embedding(ROLE_COUNT, d)
        self.kinds = nn.Embedding(KIND_COUNT, d)
        self.attributes = nn.Linear(16, d, bias=False)
        self.records = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.relations = nn.Sequential(
            nn.Linear(RELATION_WIDTH, c.relation_width),
            nn.GELU(),
            nn.Linear(c.relation_width, c.layers * c.heads),
        )
        self.blocks = nn.ModuleList(
            Block(c) for _ in range(c.layers)
        )
        self.norm = nn.LayerNorm(d)
        self.live_query = nn.Linear(d, c.value_heads, bias=False)
        self.value = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Linear(d * 4, c.value_width)),
                    ("1", nn.GELU()),
                    ("dropout", nn.Dropout(0.1)),
                    ("2", ScalarLinear(c.value_width, 3)),
                ]
            )
        )
        self.auxiliary = nn.Sequential(
            nn.Linear(d, c.aux_width), nn.GELU(), ScalarLinear(c.aux_width, 4)
        )
        self.unit_future = (
            ScalarLinear(d, 2)
            if c.unit_width == 0
            else nn.Sequential(
                nn.Linear(d, c.unit_width), nn.GELU(), ScalarLinear(c.unit_width, 2)
            )
        )
        p = POLICY_WIDTH
        self.projection = nn.Linear(d, p)
        self.action = ScalarLinear(ACTION_FEATURES, p)
        self.categories = nn.Embedding(7 * KIND_COUNT, p)
        nn.init.normal_(self.categories.weight, std=0.18)
        self.path = ScalarLinear(3, p)
        self.policy = ScalarLinear(p, 1, bias=False)
        self.gates = nn.Parameter(torch.tensor([1., -.6, .5, .25])[:, None].repeat(1, p))
        self.slot_roles = nn.Embedding(7, p)
        nn.init.normal_(self.slot_roles.weight, mean=1.0, std=0.1)
        self.local_policy = LocalPolicy(d)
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
        if features.device.type == "xpu" and features.shape[1] == 0:
            # XPU 的空索引嵌入反向会访问末元素。空切片仍让两张表参与反向，保留零梯度。
            return self.state(features[..., 2:]) + self.roles.weight[:0] + kinds[:0]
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
        *,
        auxiliary=True,
        board=None,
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
        pooled = self.value_features(x, states, mask, state_ids, board=board)
        return (x, local), self.value(pooled), self.auxiliary(x[:, 0]) if auxiliary else None

    def pool_records(self, x, local, record_mask, owners, record_ids):
        # 标准拼批的全空记录轴长度为零。外部填充的 CPU 批次也可直接判空。
        if record_mask.device.type == "cpu" and not record_mask.any():
            return x + local[:, :0].sum() if torch.is_grad_enabled() else x
        b, n = x.shape[:2]
        m = local.shape[1]
        grave = record_ids[..., 0] == 4
        # 直接在 BF16 权重矩阵中按 (墓地/普通) × 归属实体写入稀疏掩码，避免分配 int64 one_hot 与双份拼接张量；
        # 归约仍走单次 TensorCore bmm，计数在 FP32 寄存器内累加，与原式逐位等价。
        slot_idx = owners + (~grave).to(owners.dtype) * n
        weights = local.new_zeros((b, 2 * n, m))
        weights.scatter_(1, slot_idx.unsqueeze(1), record_mask.to(local.dtype).unsqueeze(1))
        counts = (
            weights.sum(-1, keepdim=True, dtype=torch.float32)
            .clamp_min_(1)
            .sqrt_()
            .to(x.dtype)
        )
        pooled = (torch.bmm(weights, local) / counts).unflatten(1, (2, n))
        return x + pooled[:, 0] + pooled[:, 1]

    def value_features(self, x, states, mask, state_ids, *, board=None):
        if board is None:
            live, hands = value_masks(states, state_ids, mask)
        else:
            live, hands = board.live, board.hands
        # 无存活单位时用有限下界，掩码清零后读出全零向量。多头按通道分片聚合，保持 4d 读出宽度。
        b, n, d = x.shape
        heads = self.config.value_heads
        scores = self.live_query(x).float()
        weights = scores.masked_fill(~live[..., None], torch.finfo(scores.dtype).min).softmax(dim=1)
        focused = (
            (weights * live[..., None]).to(x.dtype)[..., None]
            * x.view(b, n, heads, d // heads)
        ).sum(1).reshape(b, d)
        return torch.cat((x[:, 0], masked_mean(x, live), masked_mean(x, hands), focused), -1)

    def evaluate(self, *inputs, board=None):
        context, logits, _ = self.encode(*inputs, auxiliary=False, board=board)
        probabilities = logits.float().softmax(-1)
        return (
            self.policy_context(context, inputs, board=board),
            probabilities[:, 0] - probabilities[:, 2],
            probabilities,
        )

    def evaluate_values(self, *inputs, board=None):
        """全边界叶节点只计算 WDL 与期望价值，跳过策略上下文投影。"""
        _, logits, _ = self.encode(*inputs, auxiliary=False, board=board)
        probabilities = logits.float().softmax(-1)
        return probabilities[:, 0] - probabilities[:, 2], probabilities

    def policy_context(self, context, inputs, *, spatial=True, board=None):
        x, records = context
        extra = self.local_policy
        # 复用主干牌种嵌入，区分站在同一位置的不同单位。全局槽与基地不加牌种。
        kind = inputs[5][..., 1]
        mixed = x + self.kinds(kind) * (kind != 0)[..., None]
        parts = [self.projection(x), extra.condition(mixed)]
        if spatial:
            # 限制局部键值的幅度，避免空间分支在小样本上压过来源与全局信息。
            xy = board.xy if board is not None else board_coordinates(inputs[0], inputs[5], inputs[1])
            parts.extend((extra.kv(mixed).tanh() * 0.25, xy))
        return torch.cat(parts, -1), self.projection(records)

    @torch.no_grad()
    def policy_weights(self):
        # 与 Rust 的 Head 布局相同。按输入行连续排列，发布时仅拷贝一次。
        return (
            torch.cat(
                [
                    p.reshape(-1)
                    for p in (
                        self.action.weight.T,
                        self.action.bias,
                        self.categories.weight,
                        self.slot_roles.weight,
                        self.gates,
                        self.path.weight.T,
                        self.path.bias,
                        self.policy.weight,
                        *self.local_policy.export(),
                    )
                ]
            )
            .float()
            .cpu()
            .numpy()
        )

    def pool_slots(self, auxiliary, valid):
        weights = self.slot_roles(self.aux_roles).float()
        return (auxiliary.float() * valid[..., None] * weights).sum(-2) / (
            valid.sum(-1, keepdim=True).clamp_min(1)
        )

    def decode(self, context, actions, mask, ids, paths, *, spatial=True, points=True, neutral=True):
        all_entities, records = context
        entities = all_entities[..., :POLICY_WIDTH]
        categories = ids[..., :7] + self.category_offsets
        b, k, _ = actions.shape
        refs = ids[..., 7:]
        table = torch.cat((records.flip(1), entities), 1)
        pos = refs + records.shape[1]
        tokens = (
            table.gather(1, pos.flatten(1)[..., None].expand(-1, -1, POLICY_WIDTH))
            .reshape(b, k, -1, POLICY_WIDTH)
            .float()
        )
        source, target = tokens[:, :, 0], tokens[:, :, 1]
        u, v, g, pair = self.gates.float().unbind()
        z = (
            self.action(actions)
            + self.categories(categories).float().sum(2)
            + u * source
            + v * target
            + g * entities[:, :1].float()
            + pair * source * target
            + self.pool_slots(tokens[:, :, 2:], refs[..., 2:] != 0)
        )
        if paths.shape[0]:
            path_features = self.path(paths[:, 1:].float() / self.path_scale.float()).relu()
            total = z.new_zeros((b * k, POLICY_WIDTH)).index_add_(
                0, paths[:, 0], path_features
            )
            z = z + total.reshape_as(z) / (actions[..., 10:11].float() * 256).clamp_min(
                1
            )
        residual = self.local_policy(all_entities, actions, ids, categories, spatial,
                                     has_paths=bool(paths.shape[0]), has_points=points, has_neutral=neutral)
        return (self.policy(z.relu()).squeeze(-1) + residual).masked_fill(~mask, -torch.inf)

    def description(self):
        return dict(
            architecture=asdict(self.config),
            parameters=sum(p.numel() for p in self.parameters()),
            state_width=STATE_WIDTH,
            action_features=ACTION_FEATURES,
            dtype="bfloat16",
            format=self._format,
        )

    @staticmethod
    def migrate_tensor(name, value):
        # 同一变换作用于 BF16、FP32 主权重及两组动量。前两列由类别嵌入处理。
        if name == "state.weight":
            result = value.clone()
            result[:, 120 - 2:] = 0
            return result
        if name in ("relations.0.weight", "action.weight", "local_policy.action.weight"):
            old, new = (8, RELATION_WIDTH) if name.startswith("relations.") else (26, ACTION_FEATURES)
            if value.ndim != 2 or value.shape[1] != old:
                raise ValueError(f"旧输入投影宽度不匹配 {name}")
            return F.pad(value, (0, new - old))
        return value

    @classmethod
    def legacy_key(cls, weights):
        return next((k for k in ("architecture_v9", "architecture_v92") if k in weights), None)

    @classmethod
    def upgrade_weights(cls, weights, *, frozen=False):
        marker = cls.legacy_key(weights)
        if marker is None:
            return weights
        if (
            cls.architecture_key in weights
            or cls.extended_architecture_key in weights
            or cls.additions.keys() & weights.keys()
        ):
            raise ValueError("v9 归档混入新版策略参数")
        result = {name: cls.migrate_tensor(name, value) for name, value in weights.items()}
        arch = result[cls.architecture_key] = result.pop(marker)
        if marker == "architecture_v92":
            for name, shape in cls.additions.items():
                result[name] = result["local_policy.spatial"].new_zeros(shape)
            return result
        if "architecture_v92" in weights or any(k.startswith("local_policy.") for k in weights):
            raise ValueError("v9 归档混入新版策略参数")
        # 迁移不推进行动、学习或 CUDA 随机流。只读归档的整条旁路保持为零。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(92017)
            branch = LocalPolicy(int(arch[0])).bfloat16()
        for name, param in branch.state_dict().items():
            result["local_policy." + name] = torch.zeros_like(param) if frozen else param
        return result

    @classmethod
    def from_weights(cls, weights, device, *, frozen=False):
        weights = cls.upgrade_weights(weights, frozen=frozen)
        marker = cls.current_marker(weights)
        if marker is None:
            raise ValueError("仅支持 v9 权重")
        target = torch.device(device)
        # 在 meta 设备建骨架再直接按目标设备分配，跳过无用 CPU 随机初始化且不消耗 RNG。
        with torch.device("meta"):
            model = cls(ModelConfig(*weights[marker].tolist()))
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


def collate_states(items, device, pinned=False, profile=None, scope="states", *, shape=None, index_dtype=torch.long):
    with profile.stage(scope + ".collate_cpu") if profile else nullcontext():
        b = len(items)
        ns = np.array([len(item[0]) for item in items])
        ms = np.array([len(item[1]) for item in items])
        if shape is None:
            n, m = _aligned(ns.max()), _aligned(ms.max())
        else:
            b, n, m = shape
            if b < len(items) or n < ns.max() or m < ms.max():
                raise ValueError("状态批容量小于实际输入")
            # 定长空行只开放全局槽，索引仍按每条真实记录自己的长度检查。
            ns = np.pad(ns, (0, b - len(items)), constant_values=1)
            ms = np.pad(ms, (0, b - len(items)))
        dtype = (
            np.uint16
            if any(item[j].dtype == np.uint16 for item in items for j in (0, 1, 3))
            else np.float32
        )
        states, records = (np.zeros((b, size, STATE_WIDTH), dtype) for size in (n, m))
        entity_ids, record_ids = (np.zeros((b, size, 3), np.int32) for size in (n, m))
        owners = np.zeros((b, m), np.int32)
        relations = np.zeros((b, n, n, RELATION_WIDTH), dtype)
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
            (owners, index_dtype),
            (entity_ids, index_dtype),
            (record_ids, index_dtype),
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
