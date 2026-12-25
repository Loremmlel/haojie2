"""从完整自对弈提取阵营留存和集火标签。相同 AdamW、抽样和随机流下配对更新。"""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from itertools import batched
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.haojie.model import collate_states
from training.haojie.runtime import compute
from training.haojie.runtime.config import Config, DEVICES
from training.haojie.runtime.storage import Replay, _unpack_bf16_step, unpack_state
from training.tests.probe_gradients import batches, learner, load_games, read_game, replay_games
from training.tests.probe_value_ablation import evaluate, report, validation
from training.tests.probe_value_head import paired_splits, replay


def side_keys(keys, sides, actor):
    # 仅在诊断副本中把一号方编码为正键、二号方编码为负键。第 2 列为相对实际观察者的阵营。
    if np.any((keys != 0) & (sides == 0)):
        raise ValueError("非中立身份缺少公开阵营")
    return np.where((sides > 0) == (actor == 1), keys, -keys)


def observed_boundaries(game):
    # 回合开始效果可能直接结束对局。旧档没有该时点的阵营观察，两组同步屏蔽末次单位标签。
    meta = game["metadata"]
    last = int(game["chunks"][-1]["plies"][-1])
    if last + 1 in meta["unit_hp"] and meta["timeline"][-1][0] == last + 1:
        health = meta["unit_hp"].copy()
        del health[last + 1]
        return dict(game, metadata=dict(meta, unit_hp=health))
    return game


def ownership(game):
    """从完整的 v9.10 冻结轨迹重建所属方。历史席缺行或片段缺失时拒绝推断。"""
    meta = game["metadata"]
    if meta["game"]["opponent"] != "self" or meta["steps"] != meta["samples"]:
        raise ValueError("需要双方全程留存的自对弈")
    if any(uid.startswith(("1:", "2:")) for uid in meta["unit_keys"]):
        raise ValueError("重建旧对照需要未绑定阵营的 v9.10 轨迹")
    health = meta["unit_hp"]
    owners, chunks = {}, []
    offset = 0
    for c in game["chunks"]:
        keys = c["units"].copy()
        for i, ply in enumerate(c["plies"]):
            if c["steps"][i] != offset:
                raise ValueError("自对弈缺少中间命令")
            offset += 1
            a, b = c["state_offsets"][i:i+2]
            features = _unpack_bf16_step(c["states"], c["state_blob_offsets"], i, (b-a, 128))
            signed = side_keys(keys[a:b], features[:, 2].view(np.int16), c["actors"][i])
            keys[a:b] = signed
            if ply in health and ply not in owners:
                # 仅用回合首条命令之前的阵营，忽略更晚发生的转化。
                ids = {abs(k): k for k in signed.tolist() if k}
                owners[int(ply)] = {ids[k]: hp for k, hp in health[ply].items()}
        chunks.append(dict(c, units=keys))
    if offset != meta["steps"] or set(health) - owners.keys():
        raise ValueError("轨迹缺少换回合观察")
    return dict(game, chunks=chunks, metadata=dict(meta, unit_hp=owners))


def unit_cases(directory, split):
    # 每个有 t+2 边界的 ply 取最后一条行动前观察，可见本回合已部署的单位。
    # 有策略监督的时点每回合另取第一个可集火场景，减少连续同根的重复计数。
    for key, path in load_games(directory):
        if key != split:
            continue
        game = ownership(observed_boundaries(read_game(path)))
        meta = game["metadata"]
        number = meta["game"]["id"]
        health = meta["unit_hp"]
        last = {}
        for c in game["chunks"]:
            for i, p in enumerate(c["plies"]):
                p = int(p)
                if p + 2 not in health:
                    continue
                last[p] = (c, i)
        for p, (c, i) in last.items():
            state = unpack_state(c, i)
            a, b = c["state_offsets"][i:i+2]
            ids = c["units"][a:b]
            deployed = (state[0][:, 126] != 0) & (ids != 0)
            yield number, state, ids, health[p+2], deployed, "deployed"
        seen = set()
        for c in game["chunks"]:
            for i in c["policy_rows"]:
                p = int(c["plies"][i])
                if p + 2 not in health or p in seen:
                    continue
                state = unpack_state(c, i)
                a, b = c["state_offsets"][i:i+2]
                ids = c["units"][a:b]
                ally = ids * (3 - 2 * int(c["actors"][i])) > 0
                hits = (state[3][ally, :, 7] != 0).sum(0)
                active = (hits >= 2) & ~ally & (ids != 0)
                if active.any():
                    seen.add(p)
                    yield number, state, ids, health[p+2], active, "focus"


@torch.no_grad()
def unit_report(engine, examples):
    engine.model.eval()
    totals = defaultdict(lambda: defaultdict(list))
    for group in batched(examples, 32):
        inputs = collate_states([r[1] for r in group], engine.device)
        ctx, _, _ = engine.model.encode(*inputs, auxiliary=False)
        predictions = engine.model.unit_future(ctx[0]).float().sigmoid().cpu().numpy()
        for (number, _, ids, hp, mask, kind), probs in zip(group, predictions, strict=True):
            for i in np.flatnonzero(ids):
                k = int(ids[i])
                score = float(probs[i, 0])
                error = ((score - (k in hp))**2, (float(probs[i, 1]) - hp.get(k, 0.))**2)
                if mask[i]:
                    totals[kind][number].append(error)
                if kind == "deployed":
                    totals["all"][number].append(error)
                    if -k in hp:
                        totals["changed"][number].append(error)
    return {label: dict(games=len(rows), units=sum(map(len, rows.values())),
                        mse=np.mean([np.mean(x, axis=0) for x in rows.values()], axis=0).tolist())
            for label, rows in totals.items()}


def original_loss(errors, valid, sides, attacks):
    per_row = (errors * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return per_row.sum() / valid.any(-1).sum().clamp_min(1)


def incoming(valid, sides, attacks):
    sources = valid & (sides > 0)
    hits = ((attacks != 0) & sources.unsqueeze(-1)).sum(1, dtype=torch.float32)
    return hits * (valid & (sides < 0))


def combined_loss(errors, valid, sides, attacks):
    # 对照组按单位和有向边合并归约，稀疏接触时单条边的权重更低。
    weights = valid + incoming(valid, sides, attacks)
    per_row = (errors * weights).sum(-1) / weights.sum(-1).clamp_min(1)
    return per_row.sum() / valid.any(-1).sum().clamp_min(1)


def focus_loss(errors, valid, sides, attacks):
    # 仅按攻击关系单独归约的半份损失在稀疏接触时会集中在极少单位上。
    base = (errors * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    hits = incoming(valid, sides, attacks)
    total = hits.sum(-1)
    focused = (errors * hits).sum(-1) / total.clamp_min(1)
    per_row = torch.where(total > 0, (base + focused) * .5, base)
    return per_row.sum() / valid.any(-1).sum().clamp_min(1)


def external_validation(directory, first, last):
    # 手工棋谱只读验收，同种子两席合并为一个统计单元。
    states, labels = [], []
    for number, (folder, pair) in enumerate(paired_splits(directory, 0, first-1, last)[2]):
        for game in pair:
            for state, label, ply in replay(folder, game, with_ply=True):
                states.append(state)
                labels.append((number, ply, float(label == 0)))
    if not states:
        raise ValueError("选定评测范围内没有可用换边对")
    return states, np.asarray(labels).T


def experiment(args):
    external = (external_validation(args.evaluations, *args.rounds)
                if args.evaluations else None)
    held = validation(args.directory, args.split)
    cases = list(unit_cases(args.directory, args.split))
    games = tuple([observed_boundaries(g) for g in group]
                  for group in replay_games(args.directory, args.data_seed))
    retained = tuple([ownership(g) for g in group] for group in games)
    print(json.dumps(dict(games=list(map(len, games)), held=len(held[0]), cases=len(cases))),
          flush=True)
    for seed in args.seeds:
        ref = external_ref = None
        for variant in args.variants:
            engine = learner(args.checkpoint, args.device, seed)
            norms = []
            source = games if variant == "base" else retained
            alternative = {"base": original_loss, "retain": original_loss,
                           "combined": combined_loss, "focus": focus_loss}.get(variant)
            with patch.object(compute, "unit_objective", alternative) if alternative else nullcontext():
                for batch in batches(source, seed, args.batches, Replay(), args.stock, arrival=70):
                    engine.update(batch)
                    norms.append(engine.stats["loss"]["gradient_norm"])
            errors = evaluate(engine, held)
            if ref is None:
                ref = errors
            check = {}
            if external:
                extra = evaluate(engine, external)
                if external_ref is None:
                    external_ref = extra
                check = report(extra, external_ref)
            print(json.dumps(dict(seed=seed, variant=variant, steps=len(norms),
                                  clip=float((np.array(norms) > 1).mean()),
                                  p99=float(np.percentile(norms, 99)), peak=max(norms),
                                  units=unit_report(engine, cases), value=report(errors, ref),
                                  external=check)),
                  flush=True)
            del engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--batches", type=int, default=384)
    parser.add_argument("--seeds", nargs="+", type=int, default=[301])
    parser.add_argument("--data-seed", type=int, default=301)
    parser.add_argument("--stock", type=int, default=12)
    parser.add_argument("--evaluations", type=Path)
    parser.add_argument("--rounds", type=int, nargs=2, default=(30, 32))
    variants = ["base", "retain", "focus", "combined", "mild"]
    parser.add_argument("--variants", nargs="+", choices=variants, default=variants)
    parser.add_argument("--device", choices=DEVICES, default=Config.device)
    args = parser.parse_args()
    if (args.batches < 1 or args.stock < 1 or args.variants[0] != "base"
            or not 1 <= args.rounds[0] <= args.rounds[1]):
        parser.error("对照须从 base 开始，更新次数和库存须为正，评测轮次须为正且有序")
    experiment(args)
