"""实体主干只前向一次；局部记录池、几何注意力和条件参数头共享状态表示。"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STATE_WIDTH = 128
ACTION_WIDTH = 704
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


class BoardValue(nn.Linear):
    """按局学习的公开局面读出；策略主干的更新不会改变这些输入。"""

    def __init__(self, device):
        super().__init__(8, 1, bias=False, device=device, dtype=torch.bfloat16)
        nn.init.zeros_(self.weight)

    @staticmethod
    def piece_counts(states, mask, state_ids):
        # 同一棋种的在场数量按操作者分正负，反应附带的旧快照不另算一枚。
        live = mask & (state_ids[..., 0] == 2) & (states[..., 4] == 0)
        counts = states.new_zeros((states.shape[0], 128))
        return counts.scatter_add_(
            1, state_ids[..., 1], states[..., 2].masked_fill(~live, 0)
        )

    @staticmethod
    def features(states, mask, state_ids, relations):
        roles, owner = state_ids[..., 0], states[..., 2]
        base = owner.masked_fill(~((roles == 1) & mask), 0)
        # 反应里附带的单位快照有父实体，棋盘兵力只计当前在场单位。
        unit = owner.masked_fill(~((roles == 2) & (states[..., 4] == 0) & mask), 0)
        hand = owner.masked_fill(~((roles == 3) & mask), 0)
        facts = (states[..., 12:15] * 8).expm1()
        attack = (states[..., 48] * 8).expm1().clamp(0, 150)
        # 公开编码的前两座基地依次属于观察方与对手。距离、射程都用已有规则几何。
        target = torch.where(unit > 0, relations[:, :, 2, 2], relations[:, :, 1, 2])
        reach = relations[:, :, 1, 3] * 100
        pressure = attack / (1 + (target * 22 - reach).clamp_min(0) * 0.5)
        return torch.stack(
            [
                (base * facts[..., 0]).sum(-1) / 300,
                unit.sum(-1) / 8,
                3 - 2 * states[:, 1, 8],
                (base * facts[..., 1]).sum(-1) / 4,
                (unit * facts[..., 2]).sum(-1) / 300,
                (unit * attack).sum(-1) / 100,
                (unit * pressure).sum(-1) / 50,
                hand.sum(-1) / 4,
            ],
            dim=-1,
        ).clamp(-4, 4)


class Network(nn.Module):
    @classmethod
    def from_weights(cls, weights, device):
        # v3 恢复点与独立历史权重都保留状态投影；先按实际宽度建网，再严格加载。
        model = cls(
            ModelConfig(width=weights["state.weight"].shape[0]),
            relative_policy="relative_policy_v1" in weights,
        ).to(device)
        if "per_game_value_v1" in weights:
            model.enable_per_game_value()
        if "board_value.weight" in weights:
            model.enable_board_value()
        if "material_value_projection" in weights:
            model.enable_material_value(weights["material_value_projection"])
        model.load_state_dict(weights)
        return model

    def __init__(self, config=None, *, relative_policy=False):
        super().__init__()
        self.config = config or ModelConfig()
        d = self.config.width
        self.state = nn.Linear(STATE_WIDTH, d)
        self.roles = nn.Embedding(32, d)
        self.kinds = nn.Embedding(128, d)
        self.records = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.relations = nn.Linear(RELATION_WIDTH, self.config.heads, bias=False)
        self.blocks = nn.ModuleList(
            Block(self.config) for _ in range(self.config.layers)
        )
        self.norm = nn.LayerNorm(d)
        self.action = nn.Sequential(
            nn.Linear(ACTION_WIDTH, d), nn.GELU(), nn.Linear(d, d)
        )
        self.policy = nn.Sequential(nn.Linear(d * 4, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(
            nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1), nn.Tanh()
        )
        self.auxiliary = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 4))
        if relative_policy:
            self.enable_relative_policy()
        self.bfloat16()

    def enable_relative_policy(self):
        # 标记随独立历史权重一起保存，评测旧模型仍采用其原打分方式。
        if "relative_policy_v1" not in self._buffers:
            self.register_buffer(
                "relative_policy_v1", self.state.weight.new_ones((), dtype=torch.int64)
            )

    def embed(self, features, ids):
        scaled = features.clone()
        scaled[..., :11].div_(256)
        return self.state(scaled) + self.roles(ids[..., 0]) + self.kinds(ids[..., 1])

    @torch.no_grad()
    def enable_per_game_value(self):
        if "per_game_value_v1" not in self._buffers:
            self.register_buffer(
                "per_game_value_v1", self.state.weight.new_ones((), dtype=torch.int64)
            )
            # 新支线只重置残差的最终投影，策略、共享主干和价值特征层保留。
            self.value[2].weight.zero_()
            self.value[2].bias.zero_()

    def enable_board_value(self):
        self.enable_per_game_value()
        if not hasattr(self, "board_value"):
            self.board_value = BoardValue(self.state.weight.device)

    def enable_material_value(self, projection):
        self.enable_board_value()
        if projection.shape != (6, 8 + self.kinds.num_embeddings):
            raise ValueError("棋种价值投影需要六项公开评分和对应的实体列")
        # 教师投影在发布前拟合并冻结；后续真终局只更新八项胜负读出。
        self.register_buffer(
            "material_value_projection",
            projection.detach().to(self.state.weight).clone(),
        )

    @staticmethod
    def public_value_logit(states, mask, state_ids):
        # 两项均来自现有公开实体编码，所属方以当前操作者为正。基地生命槽是 log1p(hp)/8。
        roles = state_ids[..., 0]
        owners = states[..., 2]
        base_hp = (states[..., 12].masked_fill(~((roles == 1) & mask), 0) * 8).expm1()
        base_gap = (base_hp * owners).sum(-1) / 300
        unit_gap = owners.masked_fill(~((roles == 2) & mask), 0).sum(-1) / 32
        return (0.5 * (base_gap + unit_gap)).clamp(-1, 1)

    def board_score(self, states, mask, state_ids, relations):
        facts = BoardValue.features(states, mask, state_ids, relations)
        if "material_value_projection" in self._buffers:
            counts = BoardValue.piece_counts(states, mask, state_ids)
            # 教师分数按双方差值拟合，投影不使用绝对先后手。
            inputs = torch.cat(
                (
                    facts[:, :2],
                    torch.zeros_like(facts[:, 2:3]),
                    facts[:, 3:],
                    (counts / 2).clamp(-4, 4),
                ),
                -1,
            )
            material = F.linear(inputs, self.material_value_projection).clamp(-3, 3)
            facts = torch.cat((facts[:, :2], material), -1)
        prior = self.public_value_logit(states, mask, state_ids)
        return (prior + self.board_value(facts).squeeze(-1)).tanh()

    def leaf_value(self, items, device, pinned=False):
        if hasattr(self, "board_value"):
            return self.board_score(*collate_board(items, device, pinned))
        return self.encode(*collate_states(items, device, pinned))[1]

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
        if records.shape[1]:
            local = (
                self.records(self.embed(records, record_ids)) * record_mask[..., None]
            )
            pooled = torch.zeros_like(x)
            pooled.scatter_add_(1, owners[..., None].expand_as(local), local)
            counts = torch.zeros(x.shape[:2], dtype=x.dtype, device=x.device)
            counts.scatter_add_(1, owners, record_mask.to(x.dtype))
            x = x + pooled / counts.clamp_min(1).sqrt()[..., None]
        bias = (
            self.relations(relations)
            .permute(0, 3, 1, 2)
            .masked_fill(~mask[:, None, None, :], -torch.inf)
        )
        for block in self.blocks:
            x = block(x, bias)
        x = self.norm(x)
        if hasattr(self, "board_value"):
            value = self.board_score(states, mask, state_ids, relations)
        elif "per_game_value_v1" in self._buffers:
            residual = self.value[2](self.value[1](self.value[0](x[:, 0]))).squeeze(-1)
            value = (self.public_value_logit(states, mask, state_ids) + residual).tanh()
        else:
            value = self.value(x[:, 0]).squeeze(-1)
        return x, value, self.auxiliary(x[:, 0])

    def decode(self, context, actions, mask, indices):
        scaled = actions.clone()
        scaled[..., :16].div_(256)
        # 附带的死亡对象描述和状态行采用相同数值尺度。
        scaled[..., 576:587].div_(256)
        scaled[..., 42] = 0
        focus = context.gather(
            1, indices[..., 2, None].expand(-1, -1, context.shape[-1])
        )
        a = self.action(scaled) + focus + self.kinds(actions[..., 12].long())
        source = context.gather(
            1, indices[..., 0, None].expand(-1, -1, context.shape[-1])
        )
        target = context.gather(
            1, indices[..., 1, None].expand(-1, -1, context.shape[-1])
        )
        features = torch.cat((a, source, target, context[:, 0, None].expand_as(a)), -1)
        if "relative_policy_v1" in self._buffers:
            # 第零项是每组首个合法候选。先抵消公共量，避免大绝对分数落入同一 BF16 档。
            hidden = self.policy[1](self.policy[0](features))
            scores = F.linear(hidden - hidden[:, :1], self.policy[2].weight)
        else:
            scores = self.policy(features)
        logits = scores.squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf)

    def description(self):
        return {
            "architecture": asdict(self.config),
            "parameters": sum(p.numel() for p in self.parameters()),
            "state_width": STATE_WIDTH,
            "action_width": ACTION_WIDTH,
            "dtype": "bfloat16",
            "format": "entity-autoregressive-v2",
            "policy_scoring": (
                "relative" if "relative_policy_v1" in self._buffers else "absolute"
            ),
        }


def _host_tensor(array, dtype, pinned):
    source = torch.from_numpy(array)
    if not pinned:
        return source.to(dtype=dtype)
    return torch.empty(array.shape, dtype=dtype, pin_memory=True).copy_(source)


def collate_board(items, device, pinned=False):
    # 独立读出只用实体的前 49 列和到两座基地的几何，不传效果记录或全体实体间的方阵。
    sizes = np.array([len(item[0]) for item in items])
    n = sizes.max()
    states = np.zeros((len(items), n, 49), np.float32)
    relations = np.zeros((len(items), n, 3, 4), np.float32)
    for i, (s, _, _, g) in enumerate(items):
        states[i, : len(s)] = s[:, :49]
        columns = min(3, g.shape[1])
        relations[i, : len(s), :columns] = g[:, :columns, :4]
    arrays = (
        (states, torch.bfloat16),
        (np.arange(n) < sizes[:, None], torch.bool),
        (states[..., :2], torch.int64),
        (relations, torch.bfloat16),
    )
    return tuple(
        _host_tensor(a, dtype, pinned).to(device, non_blocking=pinned)
        for a, dtype in arrays
    )


def collate_states(
    items, device, pinned=False, profile=None, scope="states", cuda=False
):
    with profile.stage(scope + ".collate_cpu") if profile else nullcontext():
        b = len(items)
        ns = np.array([len(v[0]) for v in items])
        ms = np.array([len(v[1]) for v in items])
        n, m = ns.max(), ms.max()
        states = np.zeros((b, n, STATE_WIDTH), np.float32)
        records = np.zeros((b, m, STATE_WIDTH), np.float32)
        owners = np.zeros((b, m), np.int64)
        relations = np.zeros((b, n, n, RELATION_WIDTH), np.float32)
        for i, (s, r, o, g) in enumerate(items):
            states[i, : len(s)] = s
            records[i, : len(r)] = r
            owners[i, : len(o)] = o
            relations[i, : len(s), : len(s)] = g
        # 先按行拼原始数组，再整批转换；索引从未舍入的输入读取。
        batch = (
            _host_tensor(states, torch.bfloat16, pinned),
            _host_tensor(np.arange(n) < ns[:, None], torch.bool, pinned),
            _host_tensor(records, torch.bfloat16, pinned),
            _host_tensor(np.arange(m) < ms[:, None], torch.bool, pinned),
            _host_tensor(owners, torch.int64, pinned),
            _host_tensor(states[..., :2], torch.int64, pinned),
            _host_tensor(records[..., :2], torch.int64, pinned),
            _host_tensor(relations, torch.bfloat16, pinned),
        )
    with profile.stage(scope + ".h2d_submit", cuda=cuda) if profile else nullcontext():
        return tuple(t.to(device, non_blocking=pinned) for t in batch)


def collate_options(
    items, device, pinned=False, profile=None, scope="options", cuda=False
):
    with profile.stage(scope + ".collate_cpu") if profile else nullcontext():
        sizes = np.array([len(a) for a in items])
        k = sizes.max()
        actions = torch.zeros(
            (len(items), k, ACTION_WIDTH), dtype=torch.bfloat16, pin_memory=pinned
        )
        # 动作数相差很大；只转换有效行，用原始 BF16 位填入已经补零的目标。
        packed = (
            torch.from_numpy(np.concatenate(items))
            .bfloat16()
            .view(torch.uint16)
            .numpy()
        )
        output = actions.view(torch.uint16).numpy()
        raw_ids = np.zeros((len(items), k, 3), np.int64)
        offset = 0
        for i, a in enumerate(items):
            output[i, : len(a)] = packed[offset : offset + len(a)]
            raw_ids[i, : len(a), :2] = a[:, 1:3]
            raw_ids[i, : len(a), 2] = a[:, 42]
            offset += len(a)
        mask = _host_tensor(np.arange(k) < sizes[:, None], torch.bool, pinned)
        ids = _host_tensor(raw_ids, torch.int64, pinned)
    with profile.stage(scope + ".h2d_submit", cuda=cuda) if profile else nullcontext():
        return tuple(t.to(device, non_blocking=pinned) for t in (actions, mask, ids))
