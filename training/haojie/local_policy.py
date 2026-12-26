"""v9.3 动作旁路。模式参与查询，路径端点与中立占位共享实体键值。"""

import torch
from torch import nn

from .features import ACTION_FEATURES, KIND_COUNT


def board_coordinates(states, ids, mask):
    # 状态行的坐标为 log1p(x)/8。第一座基地始终属于观察方。
    base = ids[..., 0] == 1
    unit = (ids[..., 0] == 2) & (states[..., 4] == 0) & (states[..., 14] > 0)
    xy = (states[..., 12:14].float().clamp(0, 0.5) * 8).expm1().round()
    bases = torch.stack((torch.full_like(states[..., 8], 5), torch.where(states[..., 8] > 1.5 / 256, 13., 1.)), -1)
    xy = torch.where(base[..., None], bases.float(), xy)
    # 仅在传输中以负纵坐标标记中立占位。取位移时还原绝对坐标。
    xy[..., 1] = torch.where(unit & (states[..., 2] == 0), -xy[..., 1], xy[..., 1])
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
        self.modes = nn.Parameter(torch.zeros(2, 16))
        self.path_readout = nn.Parameter(torch.zeros(8))
        self.neutral_readout = nn.Parameter(torch.zeros(8))

    def export(self):
        return (self.action.weight.T, self.action.bias, self.categories.weight, self.gates,
                self.interaction, self.modes, self.relative.weight, self.spatial,
                self.path_readout, self.neutral_readout)

    def forward(self, entities, features, ids, categories, spatial, *, has_paths, has_points, has_neutral):
        # 负引用指向局部记录，由原主路处理。旁路仅索引实体表。
        refs = ids[..., 7:9].clamp_min(0)
        b, k = refs.shape[:2]
        tokens = entities[..., 32:48].gather(
            1, refs.reshape(b, -1, 1).expand(-1, -1, 16)
        ).view(b, k, 2, 16).float()
        s, t = tokens.unbind(2)
        g, v = self.gates.float().unbind()
        cat = self.categories(categories).float().sum(2)
        mode = features[..., :2].float() @ self.modes.float()
        query = (s + g * entities[:, :1, 32:48].float() + v * t + cat + mode).tanh()
        action = torch.nn.functional.linear(
            features.float(), self.action.weight.float(), self.action.bias.float()
        )
        score = ((action + cat) * query * self.interaction.float()).sum(-1)
        if not spatial:
            return score
        delta = relative_index(features, entities[..., 64:66], has_paths)
        rel = self.relative(delta).float()
        keys, values = entities[..., 48:64].float().chunk(2, -1)
        q, gate = query.chunk(2, -1)
        logits = (q @ keys.transpose(1, 2) + (gate[:, :, None] * rel[..., 1:]).sum(-1)) * (8**-0.5)
        logits = logits + rel[..., 0]
        active = (features[..., 6:10] > 0.5).any(-1)
        occupied = entities[:, None, :, 64] > 0
        neutral = occupied & (entities[:, None, :, 65] < 0)
        visible = occupied & ~neutral
        if has_paths:
            path = features[..., 28] > 0.5
            active = active | path
            visible = visible | (neutral & path[..., None])
            out = self.path_readout.float()
            if has_points:
                out = torch.where(path[..., None], out, self.spatial.float())
        else:
            out = self.spatial.float()
        low = torch.finfo(torch.float32).min
        weights = logits.masked_fill(~visible, low).softmax(-1) * visible
        local = (weights @ values) * (1 + gate)
        score = score + (local * out).sum(-1) * active
        if not has_neutral:
            return score
        # 独立中立残差保留空位，既能表达单座墓地的距离，也不改旧注意力的分母。
        other = torch.nn.functional.pad(logits.masked_fill(~neutral, low), (0, 1))
        extra = (other.softmax(-1)[..., :-1] @ values) * (1 + gate)
        if has_paths:
            active = active & ~path
        return score + (extra * self.neutral_readout.float()).sum(-1) * active


def relative_index(features, xy, has_paths=True):
    coords = (features[..., 2:6].float() * 13).round().long()
    valid = features[..., 6:10] > 0.5
    x = torch.where(valid[..., 0], coords[..., 0], coords[..., 3])
    y = torch.where(valid[..., 1], coords[..., 1], coords[..., 2])
    use_x, use_y = valid[..., 0] | valid[..., 3], valid[..., 1] | valid[..., 2]
    if has_paths:
        path = features[..., 28] > 0.5
        endpoint = (features[..., 26:28].float() * 13).round().long()
        x = torch.where(path, endpoint[..., 0], x)
        y = torch.where(path, endpoint[..., 1], y)
        use_x, use_y = use_x | path, use_y | path
    dx = (xy[:, None, :, 0].long() - x[..., None]) * use_x[..., None]
    dy = (xy[:, None, :, 1].abs().long() - y[..., None]) * use_y[..., None]
    # 观察方基地在第 13 行时反转纵轴。行列动作忽略未指定的轴。
    flip = (xy[:, 1:2, 1] == 13).any(1)
    dy = torch.where(flip[:, None, None], -dy, dy)
    return dx.clamp(-8, 8) + 8 + 17 * (dy.clamp(-12, 12) + 12)
