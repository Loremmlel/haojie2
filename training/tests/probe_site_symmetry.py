"""自对弈同牌落点的纵轴消融。只在冻结副本上改变一个部署前缀的读出。"""

import argparse
import copy
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from training.haojie.evaluation import load
from training.haojie.native import Environment, FrozenHead
from training.tests.probe_deployment import (
    Position, action, batch_data, collect, forward, paired_returns, supervision,
)


@torch.no_grad()
def reflected_head(net):
    # 将两条线性投影的 y/13 换成 (14-y)/13。只用在带纵坐标的部署末级，
    # 保留绝对棋盘、相对位置注意力、路径、手牌来源和合法域。
    branch = copy.deepcopy(net)
    for layer in (branch.action, branch.local_policy.action):
        column = layer.weight[:, 3]
        layer.bias.add_(column, alpha=14 / 13)
        column.neg_()
    return branch


def reflected_inputs(batch):
    # 只扰动两条线性投影的纵坐标。实体坐标同步反向，保持空间旁路的相对位移。
    # 这是对已有候选特征的消融，绝不把变换后的锚点作为规则命令提交。
    entities, records = batch.context
    features, mask, ids, paths = batch.options
    if len(paths) or not ((ids[..., 0] == 5) & (features[..., 7] == 1))[mask].all():
        raise ValueError("只允许同牌部署落点")
    mirror = entities.clone()
    y = entities[..., 65]
    mirror[..., 65] = y.sign() * (14 - y.abs())
    alt = features.clone()
    alt[..., 3] = torch.where(mask, 14 / 13 - alt[..., 3], 0.)
    return replace(batch, context=(mirror, records), options=(alt, mask, ids, paths))


def fit(net, rows):
    # 各组前 2/3 局拟合，第三条随机带只用于其余整局上的配对验收。
    cut = len(rows) * 2 // 3
    if cut < 1 or len(rows) - cut < 2:
        raise ValueError("留出局数不足")
    train = [batch_data(rows[i:min(cut, i + 16)]) for i in range(0, cut, 16)]
    test = batch_data(rows[cut:])
    logits = []
    for augment in (False, True):
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
        groups = [(b, reflected_inputs(b)) if augment else (b,) for b in train]
        for _ in range(8):
            for group in groups:
                losses = [supervision(b, model.decode(b.context, *b.options), "combined", 1)
                          for b in group]
                opt.zero_grad(set_to_none=True)
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            logits.append(model.decode(test.context, *test.options))
    baseline, augmented = logits
    drift = (augmented.softmax(1) - baseline.softmax(1)).abs().sum(1) / 2
    p, q = (z.gather(1, test.sites).softmax(1) for z in logits)
    delta = ((q - p) * test.scores[:, 2]).sum(1)
    return dict(train=cut, test=len(delta), delta_q=delta.mean().item(),
                delta_se=delta.std().item() / len(delta)**.5,
                switched=int((baseline.argmax(1) != augmented.argmax(1)).sum()),
                tv=drift.mean().item())


def summarize(rows):
    if len(rows) < 2:
        raise ValueError("每个席位至少要有两局")
    change = np.array([r["delta"] for r in rows])
    return dict(games=len(rows), switched=sum(r["switched"] for r in rows),
                delta_q=change.mean().item(), delta_se=float(change.std(ddof=1) / np.sqrt(len(change))),
                improved=int((change > 0).sum()), worse=int((change < 0).sum()),
                **{key: sum(r[key] for r in rows)
                   for key in ("back", "after_back", "far8", "after_far8")})


def compare_position(net, heads, pos, context, point, scenario, command):
    prefixes, options, prior = point
    side = pos.info["actor"]
    ids = options[1]
    if not (np.all(ids[:, 0] == 5) and np.all(options[0][:, 7] == 1)):
        raise ValueError("只能比较同一部署前缀的合法纵坐标")
    # 这里比较提议的首选及前八格。真正搜索还要与其他动作竞争席位。
    alt = heads[1].score(*(t.numpy() for t in context), options) if side == 2 else prior
    before, after = (np.argsort(-p, kind="stable")[:8] for p in (prior, alt))
    switched = bool(before[0] != after[0])
    delta = 0.
    if switched:
        commands = [pos.env.call("decode", prefix=prefixes[i])["command"]
                    for i in (before[0], after[0])]
        if any(c.get(k) != command.get(k) for c in commands for k in ("type", "cardId", "charge")):
            raise ValueError("比较改变了手牌或冲锋模式")
        # 只改第一手。之后双方都由原网选择，保留真实规则效果和配对随机带。
        result = paired_returns(net, heads[0], pos, commands, scenario.integers(1, 2**32, (3, 96)))
        if result is None:
            return None
        scores, _ = result
        delta = float((scores[:, 1] - scores[:, 0]).mean())
    y = np.rint(options[0][:, 3] * 13)
    depth = y if side == 1 else 14 - y
    return dict(side=side, delta=delta, switched=switched,
                back=bool(depth[before[0]] <= 3), after_back=bool(depth[after[0]] <= 3),
                far8=bool((depth[before] >= 6).any()), after_far8=bool((depth[after] >= 6).any()))


def diverse_sites(prior, rng):
    # 第二席分别取次选、沿原合法顺序从首选概率区间中点走半圈、剩余格均匀抽样。
    top, second = np.argsort(-prior, kind="stable")[:2]
    rest = np.delete(np.arange(len(prior)), top)
    mass = prior[rest].cumsum()
    # 去掉首选区间后，沿剩余概率环从缺口走半圈，刚好落在原中点的对面。
    gap = mass[top - 1] if top else 0.
    opposite = gap - mass[-1] / 2
    spaced = rest[np.searchsorted(mass, opposite % mass[-1])] if mass[-1] else second
    return np.array([top, second, spaced, rng.choice(rest)])


def compare_candidates(net, head, pos, point, seed, scenario):
    prefixes, _, prior = point
    site_rng = np.random.default_rng(np.random.SeedSequence([seed, 431]))
    indices = diverse_sites(prior, site_rng)
    commands = [pos.env.call("decode", prefix=prefixes[i])["command"] for i in indices]
    side = pos.info["actor"]
    occupants = {u["id"] for u in pos.env.call("observe")["units"]}
    retained = np.zeros((2, len(indices)), dtype=bool)

    def observe(key, first, last):
        after = first.env.call("observe", id=first.info["id"])
        new = [u["id"] for u in after["units"] if u["id"] not in occupants and u["owner"] == side]
        if len(new) > 1:
            raise ValueError("无法唯一识别部署单位")
        final = last.env.call("observe", id=last.info["id"])
        retained[key] = any(u["id"] in new and u["owner"] == side and u["hp"] > 0
                            for u in final["units"])

    result = paired_returns(net, head, pos, commands, scenario.integers(1, 2**32, (2, 96)),
                            on_boundary=observe)
    if result is None:
        return None
    scores, _ = result
    strength = np.log(np.maximum(prior[indices], np.finfo(float).tiny)) + 4 * scores[0]
    choices = np.where(strength[1:] > strength[0], np.arange(1, 4), 0)
    return dict(side=side, q=scores[1, choices], kept=retained[1, choices],
                selected=choices > 0, offered=scores[1, 1:], offered_kept=retained[1, 1:])


def summarize_candidates(rows):
    if len(rows) < 2:
        raise ValueError("候选验收至少需要两局")
    out = dict(games=len(rows), side2=sum(r["side"] == 2 for r in rows))
    for key in ("q", "kept", "offered", "offered_kept", "selected"):
        x = np.array([r[key] for r in rows], dtype=float)
        delta = x[:, 1:] - x[:, :1]
        out[key] = dict(mean=x.mean(0).tolist(),
                        se=(delta.std(0, ddof=1) / len(rows)**.5).tolist())
    return out


def collect_sites(net, heads, seeds, *, diverse=False):
    rows = []
    with ExitStack() as stack:
        positions = {}
        for seed in seeds:
            env = stack.enter_context(Environment(seed))
            select, play, scenario = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
            positions[seed] = (Position(env, env.call("info")), int(select.integers(1, 11)), play, scenario)
        for _ in range(240):
            if not positions:
                break
            following = {}
            batch = [v[0] for v in positions.values()]
            for (seed, (pos, start, play, scenario)), (context, _, _) in zip(
                    positions.items(), forward(net, batch), strict=True):
                cmd, point, _ = action(heads[0], pos, context, play)
                if (pos.info["ply"] >= start and cmd["type"] == "deploy"
                        and point is not None and len(point[0]) >= 8):
                    result = (compare_candidates(net, heads[0], pos, point, seed, scenario)
                              if diverse else compare_position(net, heads, pos, context, point, scenario, cmd))
                    if result is not None:
                        rows.append(result)
                    continue
                nxt = pos.advance(cmd)
                if nxt.info["winner"] is None and nxt.info["ply"] <= 10:
                    following[seed] = nxt, start, play, scenario
            positions = following
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[201637, 501637, 801637])
    parser.add_argument("--games", type=int, default=128)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true", help="用原输入和扰动输入各半做同牌部署监督对照")
    mode.add_argument("--diverse", action="store_true", help="对照次选、间隔采样与均匀探索的第二席")
    args = parser.parse_args()
    if args.games < 4 or min(args.seed) < 1 or max(args.seed) + args.games > 2**32:
        parser.error("每组至少 4 局且种子在有效范围内")
    torch.set_num_threads(1)
    net = load(args.weights, "cpu").float().eval()
    if not args.fit:
        heads = (FrozenHead(0, net.policy_weights()),
                 None if args.diverse else FrozenHead(1, reflected_head(net).policy_weights()))
    for seed in args.seed:
        rows = []
        for start in range(seed, seed + args.games, 16):
            seeds = range(start, min(start + 16, seed + args.games))
            rows.extend(collect(net, seeds, include_top=True) if args.fit else
                        collect_sites(net, heads, seeds, diverse=args.diverse))
        report = dict(seed=seed, requested=args.games)
        if args.fit:
            report["fit"] = fit(net, rows)
        elif args.diverse:
            report["candidates"] = summarize_candidates(rows)
        else:
            report["sides"] = {str(s): summarize([r for r in rows if r["side"] == s]) for s in (1, 2)}
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
