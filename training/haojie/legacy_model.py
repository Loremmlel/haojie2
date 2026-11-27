"""历史 v3、v4 和 v5 冻结权重的只读推理与输入布局还原。"""

import torch
from torch import nn
from torch.nn import functional as F

from .model import (
    Block,
    ModelConfig,
    EntityWDLNetwork,
    RELATION_WIDTH,
    STATE_WIDTH,
    collate_states,
)

ACTION_WIDTH = 704


def v5_layout(states, records, relations):
    """还原旧版角色、棋种、来源玩家的缩放，以及同来源关系；保留共享的 v6 输入。"""

    def rows(features):
        old = features.clone()
        old[..., :2] /= 256
        old[..., 2] = features[..., 11] / 256
        old[..., 11] = 0
        return old

    owners = states[..., 11]
    old_relations = relations.clone()
    old_relations[..., 6] = (owners[:, :, None] != 0) & (
        owners[:, :, None] == owners[:, None, :]
    )
    return rows(states), rows(records), old_relations


class V5Network(EntityWDLNetwork):
    architecture_key = "architecture_v5"
    format = "entity-wdl-v5"

    @classmethod
    def from_weights(cls, weights, device):
        with torch.random.fork_rng(devices=[]):
            model = cls(ModelConfig(*weights[cls.architecture_key].tolist())).to(device)
        if "slot_roles.weight" not in weights:
            model.slot_roles = None
        model.load_state_dict(weights)
        return model.requires_grad_(False).eval()

    def pool_slots(self, auxiliary, valid):
        if self.slot_roles is None:
            return (auxiliary * valid[..., None]).sum(2)
        return super().pool_slots(auxiliary, valid)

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
        states, records, relations = v5_layout(states, records, relations)
        return super().encode(
            states, mask, records, record_mask, owners, state_ids, record_ids, relations
        )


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


class LegacyNetwork(nn.Module):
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
        return model.requires_grad_(False).eval()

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

    def _encode(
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

    def _decode(self, context, actions, mask, indices):
        scaled = actions.clone()
        scaled[..., :16].div_(256)
        # 附带的死亡对象描述和状态行采用相同数值尺度。
        scaled[..., 576:587].div_(256)
        scaled[..., 42] = 0
        focus = context.gather(
            1, indices[..., 2, None].expand(-1, -1, context.shape[-1])
        )
        first = self.action[0]
        projected = F.linear(scaled, first.weight[:, : scaled.shape[-1]], first.bias)
        a = (
            self.action[2](self.action[1](projected))
            + focus
            + self.kinds(actions[..., 12].long())
        )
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

    def evaluate(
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
        def raw(s):
            return torch.cat((s[..., :11] * 256, s[..., 11:]), -1)

        states, records, relations = v5_layout(states, records, relations)
        raw_states, raw_records = raw(states), raw(records)
        x, v, aux = self._encode(
            raw_states,
            mask,
            raw_records,
            record_mask,
            owners,
            state_ids,
            record_ids,
            relations,
        )
        # 额外元数据只用于精确还原历史评分器的实体顺序及墓地附带行。
        entities = torch.cat(
            (x.float(), raw_states.float(), state_ids[..., 2:3].float()), -1
        )
        local = torch.cat(
            (
                raw_records.float(),
                owners[..., None].float(),
                record_ids[..., 2:3].float(),
            ),
            -1,
        )
        return (entities, local), v.float(), aux.float()

    def leaf_value(self, items, device, pinned=False):
        return self.evaluate(*collate_states(items, device, pinned))[1]

    def decode(self, context, actions, mask, ids, paths):
        entities, records = context
        width = self.config.width
        x = entities[..., :width].to(torch.bfloat16)
        refs = ids[..., 7:]
        b, k, _ = actions.shape
        raw = actions.new_zeros((b, k, ACTION_WIDTH))
        owners = torch.cat(
            (
                torch.arange(x.shape[1], device=x.device).expand(b, -1),
                records[..., 128],
            ),
            1,
        )
        positions = torch.where(refs < 0, x.shape[1] - 1 - refs, refs)
        mapped = owners.gather(1, positions.flatten(1)).reshape_as(refs).long()
        raw[..., 0] = ids[..., 0]
        raw[..., 1:6] = mapped[..., :5]
        raw[..., 6:10] = ids[..., 1:5]
        raw[..., 10:12] = actions[..., :2]
        raw[..., 12] = ids[..., 5]
        detailed = torch.cat((entities[..., -1], records[..., -1]), 1)
        lists = (
            detailed.gather(1, positions[..., 6:].reshape(b, -1)).reshape(b, k, 9) / 256
        )
        for i, start in enumerate((16, 20, 24)):
            raw[..., start : start + 3] = lists[..., 3 * i : 3 * i + 3]
        raw[..., 32:41] = actions[..., 2:]
        raw[..., 41] = ids[..., 6]
        if paths.shape[0]:
            f = raw.flatten(0, 1)
            f[paths[:, 0], 64 + 2 * paths[:, 3]] = (paths[:, 1].float() / 9).to(f.dtype)
            f[paths[:, 0], 65 + 2 * paths[:, 3]] = (paths[:, 2].float() / 13).to(
                f.dtype
            )
        death = refs[..., 3]
        descriptions = torch.cat(
            (entities[..., width : width + 128], records[..., :128]), 1
        )
        raw[..., 576:] = (
            descriptions.gather(1, positions[..., 3, None].expand(-1, -1, 128))
            * (death != 0)[..., None]
        )
        return self._decode(x, raw, mask, mapped[..., [0, 1, 5]]).float()
