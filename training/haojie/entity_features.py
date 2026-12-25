"""只依赖公开实体行的价值掩码和棋盘坐标，主机打包与设备前向共用。"""

from typing import NamedTuple

import torch


def value_masks(states, ids, mask):
    live = (
        mask
        & (ids[..., 0] == 2)
        & (states[..., 2] != 0)
        & (states[..., 4] == 0)
        & (states[..., 14] > 0)
    )
    return live, mask & (ids[..., 0] == 3)


def board_coordinates(states, ids, mask):
    # 状态行的坐标为 log1p(x)/8。第一座基地始终属于观察方。
    base = ids[..., 0] == 1
    unit = (ids[..., 0] == 2) & (states[..., 4] == 0) & (states[..., 14] > 0)
    xy = (states[..., 12:14].float().clamp(0, 0.5) * 8).expm1().round()
    bases = torch.stack((
        torch.full_like(states[..., 8], 5),
        torch.where(states[..., 8] > 1.5 / 256, 13., 1.),
    ), -1)
    xy = torch.where(base[..., None], bases.float(), xy)
    # 仅在传输中以负纵坐标标记中立占位。取位移时还原绝对坐标。
    xy[..., 1] = torch.where(unit & (states[..., 2] == 0), -xy[..., 1], xy[..., 1])
    return torch.where(((base | unit) & mask)[..., None], xy, 0).to(states.dtype)


class BoardFeatures(NamedTuple):
    live: torch.Tensor
    hands: torch.Tensor
    xy: torch.Tensor

    def fill(self, states, ids, mask, *, spatial):
        live, hands = value_masks(states, ids, mask)
        self.live.copy_(live)
        self.hands.copy_(hands)
        if spatial:
            self.xy.copy_(board_coordinates(states, ids, mask))
