"""v9.2 动作旁路。主干只投影一次，局部注意力按坐标前缀计算。"""

import torch
from torch import nn

from .native import ACTION_FEATURES, KIND_COUNT


def board_coordinates(states, ids, mask):
    # 状态行的坐标为 log1p(x)/8。第一座基地始终属于观察方。
    base = ids[..., 0] == 1
    unit = (ids[..., 0] == 2) & (states[..., 2] != 0) & (states[..., 4] == 0) & (states[..., 14] > 0)
    xy = (states[..., 12:14].float().clamp(0, 0.5) * 8).expm1().round()
    bases = torch.stack((torch.full_like(states[..., 8], 5), torch.where(states[..., 8] > 1.5 / 256, 13., 1.)), -1)
    xy = torch.where(base[..., None], bases.float(), xy)
    return torch.where(((base | unit) & mask)[..., None], xy, 0).to(states.dtype)


class LocalPolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.condition = nn.Linear(width, 16)
        self.kv = nn.Linear(width, 16)
        self.action = nn.Linear(ACTION_FEATURES, 16)
        self.categories = nn.Embedding(7 * KIND_COUNT, 16)
        nn.init.normal_(self.categories.weight, std=0.15)
        self.gates = nn.Parameter(torch.full((2, 16), 0.5))
        self.relative = nn.Embedding(17 * 25, 9)
        nn.init.normal_(self.relative.weight, std=0.08)
        # 对称的局部初始化，后续由策略梯度学习每种相对位移。
        with torch.no_grad():
            i = torch.arange(17 * 25)
            self.relative.weight[:, 0] = -1.5 * torch.log1p(((i % 17 - 8)**2 + (i // 17 - 12)**2).float())
        self.interaction = nn.Parameter(torch.zeros(16))
        self.spatial = nn.Parameter(torch.zeros(8))

    def export(self):
        return (self.action.weight.T, self.action.bias, self.categories.weight, self.gates,
                self.interaction, self.relative.weight, self.spatial)

    def forward(self, entities, features, ids, categories, spatial):
        # 负引用指向局部记录，由原主路处理。旁路仅索引实体表。
        refs = ids[..., 7:9].clamp_min(0)
        b, k = refs.shape[:2]
        tokens = entities[..., 32:48].gather(
            1, refs.reshape(b, -1, 1).expand(-1, -1, 16)
        ).view(b, k, 2, 16).float()
        s, t = tokens.unbind(2)
        g, v = self.gates.float().unbind()
        cat = self.categories(categories).float().sum(2)
        query = (s + g * entities[:, :1, 32:48].float() + v * t + cat).tanh()
        action = torch.nn.functional.linear(
            features.float(), self.action.weight.float(), self.action.bias.float()
        )
        score = ((action + cat) * query * self.interaction.float()).sum(-1)
        if not spatial:
            return score
        delta = relative_index(features, entities[..., 64:66])
        rel = self.relative(delta).float()
        keys, values = entities[..., 48:64].float().chunk(2, -1)
        q, gate = query.chunk(2, -1)
        logits = (q @ keys.transpose(1, 2) + (gate[:, :, None] * rel[..., 1:]).sum(-1)) * (8**-0.5)
        visible = entities[:, None, :, 64] > 0
        logits = (logits + rel[..., 0]).masked_fill(~visible, torch.finfo(torch.float32).min)
        weights = logits.softmax(-1) * visible
        local = (weights @ values) * (1 + gate)
        active = (features[..., 6:10] > 0.5).any(-1)
        return score + (local * self.spatial.float()).sum(-1) * active


def relative_index(features, xy):
    coords = (features[..., 2:6].float() * 13).round().long()
    valid = features[..., 6:10] > 0.5
    x = torch.where(valid[..., 0], coords[..., 0], coords[..., 3])
    y = torch.where(valid[..., 1], coords[..., 1], coords[..., 2])
    dx = (xy[:, None, :, 0].long() - x[..., None]) * (valid[..., 0] | valid[..., 3])[..., None]
    dy = (xy[:, None, :, 1].long() - y[..., None]) * (valid[..., 1] | valid[..., 2])[..., None]
    # 观察方基地在第 13 行时反转纵轴。行列动作忽略未指定的轴。
    flip = (xy[:, 1:2, 1] == 13).any(1)
    dy = torch.where(flip[:, None, None], -dy, dy)
    return dx.clamp(-8, 8) + 8 + 17 * (dy.clamp(-12, 12) + 12)
