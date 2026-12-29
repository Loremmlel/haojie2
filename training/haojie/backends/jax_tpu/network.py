"""复用 PyTorch 参数名的实体网络、逐样本反向限幅与局部动作监督。"""

import torch
import ml_dtypes
import jax
import jax.numpy as j
from jax import lax
from ...runtime.config import default_qkv_grad_limit
from ...runtime.compute import POLICY_ENTROPY
from ...native import KIND_COUNT

bf = j.bfloat16
fp = j.float32


def as_np(t):
    x = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return x.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return x.numpy()


def put(tree):
    return jax.device_put(jax.tree.map(as_np, tree))


def layer(x, p, k):
    z = j.matmul(x, p[k + ".weight"].T, precision=lax.Precision.HIGHEST if x.dtype == fp else None)
    return z + p[k + ".bias"] if k + ".bias" in p else z


def scalar(x, p, k):
    z = j.matmul(x.astype(fp), p[k + ".weight"].T.astype(fp), precision=lax.Precision.HIGHEST)
    return z + p[k + ".bias"].astype(fp) if k + ".bias" in p else z


def norm(x, p, k):
    u = x.astype(fp)
    v = u - u.mean(-1, keepdims=True)
    s = lax.rsqrt(j.mean(j.square(v), -1, keepdims=True) + 1e-5)
    return (v * s * p[k + ".weight"] + p[k + ".bias"]).astype(bf)


def gelu(x):
    return jax.nn.gelu(x.astype(fp), approximate=False).astype(x.dtype)


def mlp(x, p, k):
    return layer(gelu(layer(x, p, k + ".0")), p, k + ".2")


@jax.custom_vjp
def clip(x):
    return x


def clip_bwd(_, g):
    lim = default_qkv_grad_limit(g.shape[-1] // 3)
    size = j.sqrt(j.sum(g.astype(fp) ** 2, axis=(1, 2), keepdims=True))
    return (g * (lim / j.maximum(size, lim)).astype(g.dtype),)


clip.defvjp(lambda x: (x, None), clip_bwd)


def encode(c, p, ts, drop=None):
    states, mask, records, rmask, owners, ids, rids, relations = ts
    b, n = mask.shape
    d, h = c.width, c.heads
    kinds = p["kinds.weight"] + layer(p["kind_table"], p, "attributes")

    def embed(t, i):
        return layer(t[..., 2:], p, "state") + p["roles.weight"][i[..., 0]] + kinds[i[..., 1]]

    x = embed(states, ids)
    local = mlp(embed(records, rids), p, "records") if records.shape[1] else x[:, :0]
    if records.shape[1]:
        idx = owners + (rids[..., 0] != 4) * n
        w = ((j.arange(2 * n)[None, :, None] == idx[:, None, :]) & rmask[:, None, :]).astype(bf)
        count = j.sqrt(j.maximum(w.sum(-1, keepdims=True, dtype=fp), 1)).astype(bf)
        pool = (w @ local) / count
        x = x + pool[:, :n] + pool[:, n:]
    bias = mlp(relations, p, "relations").reshape(b, n, n, c.layers, h).transpose(3, 0, 4, 1, 2)
    valid_keys = mask[:, None, None, :]
    for i in range(c.layers):
        k = f"blocks.{i}."
        a = layer(norm(x, p, k + "norm1"), p, k + "qkv")
        if drop is not None and i == 0:
            a = clip(a)
        q, key, v = a.reshape(b, n, 3, h, d // h).transpose(2, 0, 3, 1, 4)
        scores = j.matmul(q, j.swapaxes(key, -1, -2), preferred_element_type=fp) * ((d // h) ** -0.5)
        attn = jax.nn.softmax(j.where(valid_keys, scores + bias[i], -j.inf), axis=-1).astype(bf)
        x = x + layer((attn @ v).transpose(0, 2, 1, 3).reshape(b, n, d), p, k + "output")
        x = x + mlp(norm(x, p, k + "norm2"), p, k + "ffn")
    x = norm(x, p, "norm")
    live = (
        mask & (ids[..., 0] == 2) & (states[..., 2] != 0) & (states[..., 4] == 0) & (states[..., 14] > 0)
    )
    hand = mask & (ids[..., 0] == 3)

    def mean(a):
        return (x * a[..., None]).sum(1) / j.maximum(a.sum(1, keepdims=True), 1).astype(bf)

    scores = layer(x, p, "live_query").astype(fp)
    weights = jax.nn.softmax(j.where(live[..., None], scores, j.finfo(fp).min), axis=1)
    focus = (
        ((weights * live[..., None]).astype(bf)[..., None] * x.reshape(b, n, c.value_heads, -1))
        .sum(1)
        .reshape(b, d)
    )
    pooled = j.concatenate([x[:, 0], mean(live), mean(hand), focus], -1)
    hidden = gelu(layer(pooled, p, "value.0"))
    if drop is not None:
        hidden = hidden * drop
    return x, local, scalar(hidden, p, "value.2")


def context(p, x, local, ts):
    states, mask, _, _, _, ids, _, _ = ts
    kind = ids[..., 1]
    mixed = x + p["kinds.weight"][kind] * (kind != 0)[..., None]
    base = ids[..., 0] == 1
    unit = (ids[..., 0] == 2) & (states[..., 4] == 0) & (states[..., 14] > 0)
    xy = j.round(j.expm1(j.clip(states[..., 12:14].astype(fp), 0, 0.5) * 8))
    xx = j.where(base, 5, xy[..., 0])
    yy = j.where(base, j.where(states[..., 8] > 1.5 / 256, 13, 1), xy[..., 1])
    yy = j.where(unit & (states[..., 2] == 0), -yy, yy)
    coords = j.where(((base | unit) & mask)[..., None], j.stack([xx, yy], -1), 0).astype(bf)
    ent = j.concatenate(
        [
            layer(x, p, "projection"),
            layer(mixed, p, "local_policy.condition"),
            j.tanh(layer(mixed, p, "local_policy.kv")) * 0.25,
            coords,
        ],
        -1,
    )
    return ent, layer(local, p, "projection")


def expand_relations(geometry, indices, links):
    b, n, _, _ = geometry.shape
    # 原生层每个非空实体对只发一条关系，主机补齐的越界下标不会写入有效行。
    sparse = j.zeros((b * n * n, links.shape[-1]), dtype=links.dtype)
    sparse = sparse.at[indices].set(links, mode="drop", indices_are_sorted=True, unique_indices=True)
    return j.concatenate((geometry, sparse.reshape(b, n, n, -1)), axis=-1)


def unpack_inputs(ts, layout):
    # 索引和 BF16 均按位恢复。
    head, geometry, tail = ts
    x = head.ravel()
    offset = 0
    arrays = []
    for i, (dtype, shape, words) in enumerate(layout):
        if i == 7:
            x = tail.ravel()
            offset = 0
            arrays.append(geometry)
            continue
        end = offset + words
        v = x[offset:end]
        if dtype == j.bool_:
            v = lax.bitcast_convert_type(v, j.uint8) != 0
        elif dtype == ml_dtypes.bfloat16:
            v = lax.bitcast_convert_type(v, j.bfloat16)
        elif dtype != j.int32:
            raise ValueError(f"TPU 输入包含意外的类型 {dtype}")
        arrays.append(v.reshape(shape))
        offset = end
    return tuple(arrays)


def infer(c, p, ts):
    if len(ts) == 10:
        ts = ts[:7] + (expand_relations(*ts[7:]),)
    x, local, logits = encode(c, p, ts)
    w = jax.nn.softmax(logits, axis=-1)
    out = [w[:, 0:1] - w[:, 2:3], w]
    e, r = context(p, x, local, ts)
    out.extend([e.reshape(len(e), -1).astype(fp), r.reshape(len(r), -1).astype(fp)])
    return j.concatenate(out, 1)


def mm(a, b):
    return j.matmul(a, b, precision=lax.Precision.HIGHEST)


def decode(p, ctx, g):
    ix, act, ok, ids, target, coef, blocks, paths = g
    entities, records = ctx[0][ix], ctx[1][ix]
    a = act.astype(fp)
    ids = ids.astype(j.int32)
    cat = ids[..., :7] + KIND_COUNT * j.arange(7)
    ref = ids[..., 7:]
    table = j.concatenate((records[:, ::-1], entities[..., :32]), 1)
    row = j.arange(len(ix))[:, None, None]
    tokens = table[row, ref + records.shape[1]].astype(fp)
    s, t = tokens[:, :, 0], tokens[:, :, 1]
    u, v, h, pair = p["gates"].astype(fp)
    roles = p["slot_roles.weight"][j.array([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6])].astype(fp)
    valid = ref[..., 2:] != 0
    aux = (tokens[:, :, 2:] * valid[..., None] * roles).sum(-2) / j.maximum(
        valid.sum(-1, keepdims=True), 1
    )
    z = (
        scalar(a, p, "action")
        + p["categories.weight"][cat].astype(fp).sum(2)
        + u * s
        + v * t
        + h * entities[:, :1, :32].astype(fp)
        + pair * s * t
        + aux
    )
    # 行号按打包后的实际候选跨度重排。负号为填充路径，投影偏置也必须屏蔽。
    path_features = jax.nn.relu(scalar(paths[:, 1:].astype(fp) / j.array([9.0, 13.0, 256.0]), p, "path"))
    path_sum = (
        j.zeros((a.shape[0] * a.shape[1], z.shape[-1]), fp)
        .at[j.maximum(paths[:, 0], 0)]
        .add(path_features * (paths[:, 0:1] >= 0))
    )
    z = z + path_sum.reshape(z.shape) / j.maximum(1.0, a[..., 10:11] * 256)
    score = scalar(jax.nn.relu(z), p, "policy")[..., 0]
    local = "local_policy."
    idx = j.maximum(ref[..., :2], 0)
    # 先切到 16 个通道再做小矩阵乘法，避免反向向 66 列实体表逐行散写。
    sel = jax.nn.one_hot(idx.reshape(len(ix), -1), entities.shape[1], dtype=bf)
    pair_token = (sel @ entities[..., 32:48]).reshape(*idx.shape, 16).astype(fp)
    s, t = pair_token[:, :, 0], pair_token[:, :, 1]
    g, v = p[local + "gates"].astype(fp)
    code = p[local + "categories.weight"][cat].astype(fp).sum(2)
    mode = mm(a[..., :2], p[local + "modes"].astype(fp))
    query = j.tanh(s + g * entities[:, :1, 32:48].astype(fp) + v * t + code + mode)
    extra = ((scalar(a, p, local + "action") + code) * query * p[local + "interaction"].astype(fp)).sum(
        -1
    )
    # 空间注意力与候选逐项独立。恢复原位置后再按完整前缀做 softmax 和熵监督。
    block_rows = blocks // (a.shape[1] // 16)
    extra = extra.reshape(-1, 16)
    spatial = spatial_score(
        p, entities[..., 48:66].astype(fp)[block_rows], a.reshape(-1, 16, a.shape[-1])[blocks],
        query.reshape(-1, 16, query.shape[-1])[blocks], extra[blocks],
    )
    extra = extra.at[blocks].set(
        spatial, indices_are_sorted=True, unique_indices=True
    ).reshape(score.shape)
    lp = j.where(ok, jax.nn.log_softmax(j.where(ok, score + extra, -j.inf), -1), 0)
    return -((target * lp).sum(-1) * coef[:, 0]).sum(), -((j.exp(lp) * lp).sum(-1) * coef[:, 1]).sum()


def spatial_score(p, entities, a, query, extra):
    local = "local_policy."
    coord = j.round(a[..., 2:6] * 13).astype(j.int32)
    use = a[..., 6:10] > 0.5
    x = j.where(use[..., 0], coord[..., 0], coord[..., 3])
    y = j.where(use[..., 1], coord[..., 1], coord[..., 2])
    path = a[..., 28] > 0.5
    end = j.round(a[..., 26:28] * 13).astype(j.int32)
    x = j.where(path, end[..., 0], x)
    y = j.where(path, end[..., 1], y)
    xy = entities[..., 16:18].astype(j.int32)
    dx = (xy[:, None, :, 0] - x[..., None]) * (use[..., 0] | use[..., 3] | path)[..., None]
    dy = (j.abs(xy[:, None, :, 1]) - y[..., None]) * (use[..., 1] | use[..., 2] | path)[..., None]
    dy = j.where((xy[:, 1, 1] == 13)[:, None, None], -dy, dy)
    delta = j.clip(dx, -8, 8) + 8 + 17 * (j.clip(dy, -12, 12) + 12)
    rel = p[local + "relative.weight"][delta].astype(fp)
    keys, values = j.split(entities[..., :16], 2, -1)
    q, gate = j.split(query, 2, -1)
    logits = (mm(q, keys.transpose(0, 2, 1)) + (gate[:, :, None] * rel[..., 1:]).sum(-1)) * (
        8**-0.5
    ) + rel[..., 0]
    active = (a[..., 6:10] > 0.5).any(-1)
    occupied = entities[:, None, :, 16] > 0
    neutral = occupied & (entities[:, None, :, 17] < 0)
    visible = occupied & (~neutral | path[..., None])
    low = j.finfo(fp).min
    weights = jax.nn.softmax(j.where(visible, logits, low), -1) * visible
    context = mm(weights, values) * (1 + gate)
    readout = j.where(path[..., None], p[local + "path_readout"], p[local + "spatial"]).astype(fp)
    extra = extra + (context * readout).sum(-1) * (active | path)
    other = j.pad(j.where(neutral, logits, low), ((0, 0), (0, 0), (0, 1)))
    across = mm(jax.nn.softmax(other, -1)[..., :-1], values) * (1 + gate)
    return extra + (across * p[local + "neutral_readout"].astype(fp)).sum(-1) * (active & ~path)


def huber(d):
    return j.where(j.abs(d) < 1, 0.5 * d * d, j.abs(d) - 0.5)


def losses(c, p, batch, table):
    p = dict(p, kind_table=table)
    ts, mask, y, u, groups = batch
    x, r, logits = encode(c, p, ts, mask)
    aux = scalar(gelu(layer(x[:, 0], p, "auxiliary.0")), p, "auxiliary.2")
    pred = (
        scalar(gelu(layer(x, p, "unit_future.0")), p, "unit_future.2")
        if c.unit_width
        else scalar(x, p, "unit_future")
    )
    ctx = context(p, x, r, ts)
    policy, entropy = 0.0, 0.0
    for g in groups:
        policy_term, entropy_term = decode(p, ctx, g)
        policy += policy_term
        entropy += entropy_term
    ce = -(jax.nn.log_softmax(logits, axis=-1) * y[:, :3]).sum(-1) * y[:, 3]
    terms = [j.where(y[:, 9] == i, ce, 0.0).sum() for i in range(3)]
    val = sum(terms)
    aloss = (huber(aux - y[:, 4:8]).mean(-1) * y[:, 8]).sum()
    surv = jax.nn.softplus(pred[..., 0]) - pred[..., 0] * j.maximum(u[..., 0], 0)
    hp = huber(jax.nn.sigmoid(pred[..., 1]) - u[..., 1])
    uloss = ((surv + hp) * u[..., 2]).sum()
    loss = policy - POLICY_ENTROPY * entropy + val + 0.2 * aloss + 0.1 * uloss
    return loss, j.stack([loss, policy, val, aloss, *terms, uloss, entropy])
