"""历史 v5 冻结权重的只读推理与输入布局还原。"""

import torch

from .model import EntityWDLNetwork, ModelConfig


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
            return (auxiliary * valid[..., None]).sum(-2)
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
