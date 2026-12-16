"""用独立的自对弈公开分支测量落点监督，不读手工对局，不写模型或训练目录。"""

import argparse
import copy
import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training.haojie.evaluation import load
from training.haojie.model import collate_options, collate_states
from training.haojie.native import Environment, FrozenHead


@dataclass
class Position:
    env: Environment
    info: dict

    def advance(self, command, seed=None):
        if seed is None:
            result = self.env.call("apply", command=command)
        else:
            result = self.env.call("sample-command", id=self.info["id"], command=command, seed=int(seed))
        if result.get("rejected"):
            raise ValueError(result["message"])
        return Position(self.env, result)


def fp32(tensors):
    return tuple(t.float() if t.dtype == torch.bfloat16 else t for t in tensors)


@torch.no_grad()
def forward(net, positions):
    # 单线程 CPU 探针采用 FP32 计算。输入仍通过正式的公开状态与张量编码。
    if not positions:
        return
    states = [p.env.encode(p.info["id"])[1] for p in positions]
    context, values, _ = net.evaluate(*fp32(collate_states(states, "cpu")))
    for i, state in enumerate(states):
        yield tuple(t[i, :len(state[j])].contiguous() for j, t in enumerate(context)), float(values[i])


def action(head, pos, context, rng=None):
    """按冻结网络的条件分布逐前缀走到合法叶，保留实际选中的落点集合。"""
    table = [t.numpy() for t in context]
    prefix, point, choice = 0, None, False
    while True:
        front, options = pos.env.decode(pos.info["id"], prefix)
        if front["leaf"]:
            return front["command"], point, choice
        choice |= front["count"] > 1
        logits = head.score(*table, options).astype(np.float64)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        if front["focus"] == "point":
            point = front["next"], options, p
        i = int(p.argmax() if rng is None else rng.choice(len(p), p=p))
        prefix = front["next"][i]


def choose_sites(prior, rng):
    # 相同手牌、相同冲锋模式。两个按先验抽，其余按可选格等概率补齐，不重复。
    if len(prior) < 4:
        raise ValueError("不足四个可比较落点")
    main = rng.choice(len(prior), 2, replace=False, p=prior)
    other = rng.choice(np.delete(np.arange(len(prior)), main), 2, replace=False)
    return np.concatenate((main, other))


def perspective(value, actor, viewer):
    return value if actor == viewer else -value


def fork_value(value):
    # 与原生默认叶温度 1.5 对齐，不重复校准已回传值。
    if not .2 < abs(value) < 1:
        return value
    return math.copysign(.2 + .8 * math.tanh(math.atanh((abs(value) - .2) / .8) / 1.5), value)


@torch.no_grad()
def paired_returns(net, head, root, commands, tapes):
    """从同一公开根走到下一己方回合。每个情景各落点共用同序命令的模拟种子。"""
    actor, boundary = root.info["actor"], root.info["ply"] + 2
    paths = {(j, i): root.advance(c, tape[0])
             for j, tape in enumerate(tapes) for i, c in enumerate(commands)}
    scores = np.empty((len(tapes), len(commands)))
    short = np.full_like(scores, np.nan)
    decisions = np.ones_like(scores, dtype=np.int32)
    for step in range(1, tapes.shape[1] + 1):
        pending = {}
        for key, pos in paths.items():
            winner = pos.info["winner"]
            if winner is None:
                pending[key] = pos
            else:
                scores[key] = 0. if winner == "draw" else (1. if winner == actor else -1.)
        paths = {}
        for (key, pos), (context, v) in zip(pending.items(), forward(net, pending.values()), strict=True):
            if pos.info["ply"] >= boundary:
                scores[key] = perspective(fork_value(v), actor, pos.info["actor"])
            elif step == tapes.shape[1]:
                return None
            else:
                cmd, _, choice = action(head, pos, context)
                # 与局部预算一样沿唯一后继及反应继续走。短、长对照共享整条轨迹。
                if choice and cmd["type"] != "react":
                    if decisions[key] == 4:
                        short[key] = perspective(fork_value(v), actor, pos.info["actor"])
                    decisions[key] += 1
                paths[key] = pos.advance(cmd, tapes[key[0], step])
        if not paths:
            return scores, np.where(np.isnan(short), scores, short)


@dataclass
class Sample:
    context: tuple
    options: tuple
    sites: np.ndarray
    scores: np.ndarray
    prior: np.ndarray
    actor: int
    short: np.ndarray


def collect(net, seeds):
    head = FrozenHead(0, net.policy_weights())
    samples = []
    # 每局只取一处。开局、走子、抽比较格、模拟互不消耗对方的随机数。
    with ExitStack() as stack:
        positions = {}
        for seed in seeds:
            env = stack.enter_context(Environment(int(seed)))
            select, play, sites, scenario = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
            positions[seed] = (Position(env, env.call("info")), int(select.integers(1, 11)), play, sites, scenario)
        for _ in range(240):
            if not positions:
                break
            pending = {}
            batch = [v[0] for v in positions.values()]
            for (seed, (pos, start, play, sites, scenario)), (context, _) in zip(
                    positions.items(), forward(net, batch), strict=True):
                cmd, point, _ = action(head, pos, context, play)
                if (pos.info["ply"] >= start and cmd["type"] == "deploy"
                        and point is not None and len(point[0]) >= 4):
                    prefixes, opts, p = point
                    ids = choose_sites(p, sites)
                    commands = [pos.env.call("decode", prefix=prefixes[i])["command"] for i in ids]
                    for c in commands:
                        if any(c.get(k) != cmd.get(k) for k in ("type", "cardId", "charge")):
                            raise ValueError("落点分支改变了牌或模式")
                    tapes = scenario.integers(1, 2**32, (3, 96))
                    result = paired_returns(net, head, pos, commands, tapes)
                    if result is not None:
                        scores, short = result
                        samples.append(Sample(context, opts, ids, scores, p, pos.info["actor"], short))
                    continue
                nxt = pos.advance(cmd)
                if nxt.info["winner"] is None and nxt.info["ply"] <= 10:
                    pending[seed] = nxt, start, play, sites, scenario
            positions = pending
    return samples


def targets(prior, sites, scores):
    """实测格按同一软改善率回投。未访问格以实测先验加权均值补全，不引入树的继承统计。"""
    tested = prior.gather(1, sites)
    mean = (tested * scores).sum(1, keepdim=True) / tested.sum(1, keepdim=True)
    gains = torch.exp(4 * (scores - mean))
    mass = tested * gains
    full = prior.scatter(1, sites, mass)
    return full / full.sum(1, keepdim=True), mass / mass.sum(1, keepdim=True)


def batch_data(rows):
    pad = torch.nn.utils.rnn.pad_sequence
    context = tuple(pad(xs, batch_first=True) for xs in zip(*(r.context for r in rows)))
    options = fp32(collate_options([r.options for r in rows], "cpu"))
    # 四个落点的牌与模式相同，其余合法点只出现在全域对照里。
    prior = torch.zeros_like(options[1], dtype=torch.float32)
    for i, row in enumerate(rows):
        prior[i, :len(row.prior)] = torch.as_tensor(row.prior)
    sites = torch.from_numpy(np.stack([x.sites for x in rows])).long()
    scores = torch.from_numpy(np.stack([x.scores for x in rows])).float()
    return context, options, prior, sites, scores


def compare(net, samples, epochs):
    """冻结编码器与上下文，只拟合原有读出。末三分之一整局留出，第三条随机带独立验收。"""
    cut = len(samples) * 2 // 3
    if len(samples) - cut < 2:
        raise ValueError("缺少足够的完整部署比较")
    train = [batch_data(samples[i:min(i + 16, cut)]) for i in range(0, cut, 16)]
    test = batch_data(samples[cut:])
    context, options, prior, sites, scores = test
    with torch.no_grad():
        original = net.decode(context, *options)
        base = original.gather(1, sites)
        _, expected = targets(prior, sites, scores[:, 2])
    report = {}
    reference = None
    for mode in ("full", "conditional", "combined"):
        model = copy.deepcopy(net)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
        for _ in range(epochs):
            for ctx, opts, p, ids, q in train:
                logits = model.decode(ctx, *opts)
                full, local = targets(p, ids, q[:, :2].mean(1))
                a = -(full * logits.log_softmax(1).masked_fill(~opts[1], 0)).sum(1)
                b = -(local * logits.gather(1, ids).log_softmax(1)).sum(1)
                loss = {"full": a, "conditional": b, "combined": (a + b) / 2}[mode].mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        with torch.no_grad():
            output = model.decode(context, *options)
            logits = output.gather(1, sites)
            q = scores[:, 2]
            gain = ((logits.softmax(1) - base.softmax(1)) * q).sum(1)
            delta = ((base.log_softmax(1) - logits.log_softmax(1)) * expected).sum(1)
            drift = (output.softmax(1) - original.softmax(1)).abs().sum(1) / 2
            if reference is None:
                reference = gain
            paired = gain - reference
            report[mode] = dict(delta_ce=delta.mean().item(), delta_q=gain.mean().item(),
                                legal_tv=drift.mean().item(),
                                vs_full=paired.mean().item(),
                                vs_full_se=paired.std().item() / math.sqrt(len(paired)),
                                gain_se=gain.std().item() / math.sqrt(len(gain)),
                                improved=int((gain > 0).sum()))
    raw = np.stack([s.scores for s in samples])
    a, b = np.triu_indices(raw.shape[-1], 1)
    diff = raw[:, :, a] - raw[:, :, b]
    # 两条模拟带合成训练信号，第三条只用于独立比较。平局不投票。
    agreement = diff[:, :2].mean(1) * diff[:, 2]
    selected = raw[:, :2].mean(1).argmax(1)
    short = np.stack([s.short for s in samples])[:, :2].mean(1)
    priors = np.stack([s.prior[s.sites] for s in samples])
    def advantage(indices):
        return float(np.mean(raw[np.arange(len(samples)), 2, indices] - raw[:, 2].mean(1)))

    return dict(train=cut, held_out=len(samples) - cut, actor1=sum(s.actor == 1 for s in samples),
                comparable=int(np.count_nonzero(agreement)), flips=int((agreement < 0).sum()),
                tested_mass=float(priors.sum(1).mean()), prior_advantage=advantage(priors.argmax(1)),
                short_advantage=advantage(short.argmax(1)),
                rollout_advantage=advantage(selected),
                median_abs_gap=float(np.median(np.abs(diff))), fit=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=110500)
    parser.add_argument("--games", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.games < 6 or args.epochs < 1 or args.seed < 1 or args.seed + args.games > 2**32:
        parser.error("至少需要 6 局、1 轮及有效的非零 32 位种子")
    torch.set_num_threads(1)
    net = load(args.weights, torch.device("cpu")).float().eval()
    samples = []
    for i in range(0, args.games, 16):
        samples.extend(collect(net, range(args.seed + i, args.seed + min(args.games, i + 16))))
    result = compare(net, samples, args.epochs)
    print(json.dumps(dict(seed=args.seed, games=args.games, epochs=args.epochs, **result), allow_nan=False))


if __name__ == "__main__":
    main()
