"""TPU 固定形状拼批。扩容只增加填充，不截断公开实体、动作、路径或比较样本。"""

import numpy as np
import torch
from torch.nn import functional as F

from ...model import collate_states, collate_options
from ...native import check_option_indices
from ...native_pool import PackedInputs

CPU = torch.device("cpu")


def capacity(count, minimum):
    return minimum if count <= minimum else 1 << (count - 1).bit_length()


def padded(t, *shape):
    if t.dtype == torch.long:
        t = t.int()
    if t.shape == shape:
        return t
    out = t.new_zeros(shape)
    out[tuple(slice(0, s) for s in t.shape)] = t
    return out


def entity_capacity(count):
    # 真实长局会略超 128，直接扩到 256 会放大整批关系矩阵和注意力。
    return 144 if 128 < count <= 144 else capacity(count, 32)


def pad_states(ts, batch):
    b = max(batch, len(ts[0]))
    n = entity_capacity(ts[0].shape[1])
    # 长局的大实体批通常同时有几十至数百条记录，合并常见的记录跨度以减少编译。
    m = record_capacity(ts[2].shape[1], n)
    shapes = (
        (b, n, ts[0].shape[2]),
        (b, n),
        (b, m, ts[2].shape[2]),
        (b, m),
        (b, m),
        (b, n, 3),
        (b, m, 3),
        (b, n, n, ts[7].shape[3]),
    )
    out = tuple(padded(t, *shape) for t, shape in zip(ts, shapes, strict=True))
    # 空行只开放全局槽，防止 softmax 的整行负无穷污染反向。
    out[1][len(ts[0]) :, 0] = True
    return out


def record_capacity(count, n):
    return capacity(count, 256 if n >= 128 else 48)


def inference_shape(entities, records):
    # 与 Rust 取队逻辑保持一致。中等长度推理只增加一种尺寸，学习批维持原来的编译缓存。
    if 64 < entities <= 96 and records <= 128:
        return 96, 128
    n = entity_capacity(entities)
    return n, record_capacity(records, n)


def segmented_inputs(host, arrays):
    # 主机保持原始位。最大的一块几何矩阵独立上传，以免触发整块设备重排。
    def segment(x):
        words = x.view(np.int32)
        return words.reshape(-1, 128) if words.size % 128 == 0 else words

    raw = host.numpy()
    offset = raw.ctypes.data
    layout = []
    for x in arrays:
        if x.ctypes.data != offset or x.nbytes % 4:
            raise ValueError("TPU 输入在波槽内须紧邻且按 32 位对齐")
        layout.append((x.dtype, x.shape, x.nbytes // 4))
        offset += x.nbytes
    geometry = arrays[7]
    start = geometry.ctypes.data - raw.ctypes.data
    end = start + geometry.nbytes
    return (segment(raw[:start]), geometry, segment(raw[end:])), tuple(layout)


class InferenceInputs(PackedInputs):
    """原生输入按波槽借用，回包完成前不覆盖。"""

    def __init__(self, limit, slots):
        super().__init__(CPU, limit, slots, borrow_host=True)
        self.limit = limit

    def prepare(self, batch):
        from .network import as_np

        b = next((s for s in (8, 24, 48, 64, 96) if batch.count <= s < self.limit), self.limit)
        n, m = inference_shape(batch.desc.n, batch.desc.m)
        count = batch.desc.links
        links = capacity(count, b * 128)
        key = b, n, m, links
        slot = batch.slot
        views = self.views[slot]
        if key not in views:
            # 扩容时 _allocate 会清空这个槽的所有旧视图。固定形状不再逐批转换十个张量。
            host, buffers, _, tensors, _, _ = self._allocate(slot, (*key, False), index_dtype=torch.int32)
            arrays = tuple(map(as_np, tensors))
            views[key] = buffers, segmented_inputs(host, arrays)
        buffers, args = views[key]
        pool = batch.owner()
        pool.check(pool.lib.hc_pool_pack_tpu(pool.handle, slot, buffers, len(buffers), b, n, m))
        return args


def spatial_blocks(act, minimum):
    # 只跳过整块都不参与空间读出的候选。补位取互异的空块，回写不需要原子累加。
    active = ((act[..., 6:10] > 0.5).any(-1) | (act[..., 28] > 0.5)).numpy()
    used = active.reshape(-1, 16).any(1)
    size = min(len(used), capacity(int(used.sum()), minimum))
    used[np.flatnonzero(~used)[: size - used.sum()]] = True
    return torch.from_numpy(np.flatnonzero(used).astype(np.int32))


def _options(rows, count, width):
    # 空组和空前缀保留一个无损失的合法占位。路径末列只用于索引，不经过 BF16。
    ix = np.zeros(count, np.int32)
    target = np.zeros((count, width), np.float32)
    coeff = np.zeros((count, 2), np.float32)
    if rows:
        act, ok, ids, path = collate_options([r[1] for r in rows], CPU)
        if len(path):
            stride = act.shape[1]
            path[:, 0] = (path[:, 0] // stride) * width + path[:, 0] % stride
        for i, (index, _, labels, weight, regular) in enumerate(rows):
            ix[i] = index
            target[i, : len(labels)] = labels
            coeff[i] = weight, weight * regular
    else:
        from ...native import ACTION_IDS, ACTION_FEATURES

        act = torch.empty((0, 0, ACTION_FEATURES), dtype=torch.bfloat16)
        ids = torch.empty((0, 0, ACTION_IDS), dtype=torch.int32)
        ok = torch.empty((0, 0), dtype=torch.bool)
        path = torch.empty((0, 4), dtype=torch.int32)
    mask = padded(ok, count, width)
    mask[len(rows) :, 0] = True
    paths = padded(path, capacity(len(path), max(128, count) if width == 16 else 128), 4)
    paths[len(path) :, 0] = -1
    act = padded(act, count, width, act.shape[-1])
    return (
        torch.from_numpy(ix),
        act,
        mask,
        padded(ids, count, width, ids.shape[-1]),
        torch.from_numpy(target),
        torch.from_numpy(coeff),
        spatial_blocks(act, max(1, count // 4) if width == 16 else 2 * count),
        paths,
    )


def prepare(rows, cfg):
    # 对内部证明额外预留 1/8，不让这些比较改变原价值监督。
    b = max(len(rows), cfg.batch + cfg.batch // 8)
    # 一次写入学习桶。避免先填实际尺寸的关系矩阵，再清零、复制整个定长批。
    states = [r.state for r in rows]
    n = entity_capacity(max(len(s[0]) for s in states))
    records = max(len(s[1]) for s in states)
    m = record_capacity(records, n)
    ts = collate_states(states, CPU, shape=(b, n, m), index_dtype=torch.int32)
    dropout = F.dropout(torch.ones((len(rows), cfg.value_width), dtype=torch.bfloat16), 0.1)
    labels = np.zeros((b, 10), np.float32)
    units = np.full((b, n, 3), -1.0, np.float32)
    enabled = set()
    stages = [0, 0, 0]
    norm = [sum(w for _, _, w in r.decisions) for r in rows]
    count = max(1, sum(s > 0 for s in norm))
    groups = {16: [], 128: []}
    for i, r in enumerate(rows):
        labels[i, :3] = r.wdl
        labels[i, 3] = r.value_weight
        labels[i, 4:8] = r.auxiliary
        labels[i, 8] = r.aux_valid
        labels[i, 9] = 2 if r.consistency else 1 if r.bootstrap else 0
        if r.unit_targets is not None:
            units[i, : len(r.unit_targets), :2] = r.unit_targets
            enabled.add("unit")
        for options, target, weight in r.decisions:
            features, ids, paths = options
            check_option_indices(ids, len(r.state[0]), len(r.state[1]), paths)
            stages[int(ids[0, 6])] += 1
            enabled.add("policy")
            if len(paths):
                enabled.update(("path", "coordinates"))
            if features[features[:, 28] == 0, 6:10].any():
                enabled.update(("spatial", "coordinates"))
                s, state_ids = r.state[0], r.state[4]
                if ((state_ids[:, 0] == 2) & (s[:, 2] == 0) & (s[:, 4] == 0) & (s[:, 14] != 0)).any():
                    enabled.add("neutral")
            k = len(features)
            width = 16 if k <= 16 else capacity(k, 128)
            scale = r.policy_weight / max(norm[i], 1e-12) / count
            groups.setdefault(width, []).append((i, options, target, weight * scale, not r.proven))
    if records or "policy" in enabled:
        enabled.add("records")
    if (labels[:, 3] > 0).any():
        enabled.add("value")
    if labels[:, 8].any():
        enabled.add("auxiliary")
    for kind in range(3):
        active = (labels[:, 9] == kind) & (labels[:, 3] > 0)
        labels[active, 3] /= max(1, active.sum())
    labels[:, 8] /= max(1, labels[:, 8].sum())
    # 与 unit_objective 共用含义，预先归一化两部分权重后只传一个系数。
    valid = units[:, :, 0] >= 0
    side = ts[0][..., 2].float().numpy()
    hits = ((ts[7][..., 7].float().numpy() != 0) & (valid & (side > 0))[:, :, None]).sum(1)
    combined = valid.astype(np.float32) + hits * (valid & (side < 0))

    def normalize(w):
        return w / np.maximum(1, w.sum(1, keepdims=True))

    units[:, :, 2] = 0.5 * (normalize(valid) + normalize(combined)) / max(1, valid.any(1).sum())
    packed = []
    for width, group in sorted(groups.items()):
        # 高频短动作与路径统一预留四倍批量，少量额外比较不再触发整步重新编译。
        size = 4 * cfg.batch if width == 16 else max(1, cfg.batch) if width == 128 else 1
        packed.append(_options(group, capacity(len(group), size), width))
    return (
        (
            ts,
            padded(dropout, b, cfg.value_width),
            torch.from_numpy(labels),
            torch.from_numpy(units),
            tuple(packed),
        ),
        enabled,
        stages,
    )


def participates(name, enabled):
    # JAX 会为未参与项返回零梯度。按原版 grad=None 语义跳过步数、权衰和动量。
    if name.startswith(("value.", "live_query.")):
        return "value" in enabled
    if name.startswith("unit_future."):
        return "unit" in enabled
    if name.startswith("auxiliary."):
        return "auxiliary" in enabled
    if name.startswith("records."):
        return "records" in enabled
    if name.startswith("path.") or name == "local_policy.path_readout":
        return "path" in enabled
    if name == "local_policy.neutral_readout":
        return "neutral" in enabled
    if name == "local_policy.spatial":
        return "spatial" in enabled
    if name.startswith(("local_policy.kv.", "local_policy.relative.")):
        return "coordinates" in enabled
    if name.startswith(
        ("projection.", "local_policy.", "action.", "categories.", "slot_roles.", "policy.", "gates")
    ):
        return "policy" in enabled
    return True
