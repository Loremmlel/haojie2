"""模型、回放和原生桥共用的输入布局。独立构造网络不需要游戏环境。"""

import numpy as np

from .kinds_v9 import ROWS

POLICY_WIDTH = 32
ENTITY_WIDTH = 66
STATE_WIDTH = 128
ACTION_FEATURES = 32
ACTION_IDS = 22
RELATION_WIDTH = 16
ROLE_COUNT = 32
KIND_COUNT = 128

KIND_IDS = {row[0]: i for i, row in enumerate(ROWS, 1)}
KIND_ATTRIBUTES = np.zeros((KIND_COUNT, 16), np.float32)
KIND_ATTRIBUTES[1:len(ROWS) + 1] = [row[1:] for row in ROWS]
KIND_ATTRIBUTES.setflags(write=False)


def check_kind_table(table):
    # 嵌入按行解释，形状相同仍可能映射到不同棋子。属性在转成 BF16 前核对。
    if table.get("features") != ACTION_FEATURES or table.get("kinds") != KIND_IDS:
        raise RuntimeError("经典种类编号或动作宽度与 v9 不匹配，请核对原生库和模型版本")
    attrs = np.asarray(table.get("attributes"), np.float32)
    if not np.array_equal(attrs, KIND_ATTRIBUTES[:len(ROWS) + 1]):
        raise RuntimeError("经典种类属性与 v9 不匹配，请核对原生库和模型版本")


def check_state_indices(owners, entity_ids, record_ids, lengths):
    # 嵌入和记录归属索引在掩码之前使用，填充行也必须可寻址。
    for ids in (entity_ids, record_ids):
        if ids.size and (
            ids[..., :2].min() < 0
            or ids[..., 0].max() >= ROLE_COUNT
            or ids[..., 1].max() >= KIND_COUNT
        ):
            raise ValueError("状态角色或种类索引越界")
    if owners.size and (owners.min() < 0 or (owners.max(axis=1) >= lengths).any()):
        raise ValueError("局部记录所属实体索引越界")


def check_option_indices(ids, n, m, paths=None):
    # 逐请求限制到自己的表，负引用不得绕到前一个局面的尾部。
    categories, refs = ids[:, :7], ids[:, 7:]
    if categories.size and (categories.min() < 0 or categories.max() >= KIND_COUNT):
        raise ValueError("候选类别索引越界")
    if refs.size and (refs.min() < -m or refs.max() >= n):
        raise ValueError(f"候选引用越界，合法范围 [{-m}, {n})，实际 [{refs.min()}, {refs.max()}]")
    if paths is not None and paths.size and (paths[:, 0].min() < 0 or paths[:, 0].max() >= len(ids)):
        raise ValueError("路径所属候选索引越界")
