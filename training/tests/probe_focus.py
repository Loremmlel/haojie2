"""纯自对弈留局对照。冻结主干，测量多来源可攻击单位的短期后果预测。"""

import argparse
import json
from itertools import batched
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from training.haojie.evaluation import load
from training.haojie.model import collate_states
from training.haojie.runtime.storage import unpack_state
from training.tests.probe_gradients import load_games, read_game


class Units(NamedTuple):
    entities: torch.Tensor
    sources: torch.Tensor
    enemy: torch.Tensor
    incoming: torch.Tensor
    short: torch.Tensor
    full: torch.Tensor
    game: torch.Tensor
    ply: torch.Tensor
    uniform: torch.Tensor
    directed: torch.Tensor


def positions(data):
    meta = data["metadata"]
    game = meta["game"]
    if (game["opponent"] != "self" or game.get("endgame") or game.get("course")
            or meta["status"] != "terminal" or meta.get("truncation")):
        return
    hp = meta["unit_hp"]
    steps = last = 0
    for chunk in data["chunks"]:
        for i, ply in enumerate(chunk["plies"]):
            if chunk["steps"][i] != steps:
                raise ValueError("需要从标准开局开始的完整轨迹")
            steps += 1
            if ply > 60 or ply == last or ply + 1 not in hp or ply + 2 not in hp:
                continue
            state = unpack_state(chunk, i)
            live = chunk["units"][slice(*chunk["state_offsets"][i:i + 2])]
            board = torch.from_numpy(state[0]).view(torch.bfloat16)
            if board[0, 13] <= 0:
                continue
            # 第 7 通道是编码器给出的当前有向攻击关系。忽略友疗、基地及反应快照。
            ally = (board[:, 2] > 0) & torch.from_numpy(live != 0)
            enemy = (board[:, 2] < 0) & torch.from_numpy(live != 0)
            edges = torch.from_numpy(state[3][:, :, 7] != 0) & ally[:, None] & enemy
            if not edges.any():
                continue
            if (ally | enemy).sum() != (live != 0).sum():
                raise ValueError("非中立单位缺少完整阵营")
            last = ply
            keys = live[live != 0]
            labels = torch.tensor([[[k in table, table.get(k, 0.)] for k in keys]
                                   for table in (hp[ply + 1], hp[ply + 2])], dtype=torch.float32)
            yield state, ally | enemy, enemy, edges, labels, int(ply)
    if steps != meta["steps"]:
        raise ValueError("轨迹尾部缺失")


@torch.no_grad()
def features(net, games):
    result = []
    for game, rows in enumerate(games):
        for group in batched(rows, 16):
            inputs = tuple(t.float() if t.dtype == torch.bfloat16 else t
                           for t in collate_states([r[0] for r in group], "cpu"))
            (encoded, _), _, _ = net.encode(*inputs, auxiliary=False)
            for x, (_, valid, enemy, edges, labels, ply) in zip(encoded, group):
                raw = x[:len(valid)]
                links = edges[:, valid].T.float()
                n = links.sum(1)
                sources = (links @ raw) / n.clamp_min(1).sqrt()[:, None]
                result.append((raw[valid], sources, enemy[valid], n, *labels,
                               torch.full_like(n, game), torch.full_like(n, ply),
                               torch.full_like(n, 1 / len(n)), n / n.sum()))
    if not result:
        raise ValueError("分段内没有可攻击的自对弈位置")
    return Units(*(torch.cat(t) for t in zip(*result)))


def fit(head, data, seed, *, extra=False, mix=0., edges=0.):
    weight = torch.lerp(data.uniform, data.directed, edges)
    y = torch.lerp(data.full, data.short, mix * data.enemy[:, None])
    x = torch.cat((data.entities, data.sources), 1) if extra else data.entities
    readout = torch.nn.Linear(x.shape[1], 2)
    with torch.no_grad():
        readout.weight.zero_()
        readout.weight[:, :head.in_features].copy_(head.weight)
        readout.bias.copy_(head.bias)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(readout.parameters(), lr=.001)
    for _ in range(6):
        for idx in torch.randperm(len(x), generator=rng).split(1024):
            logits = readout(x[idx])
            loss = F.binary_cross_entropy_with_logits(logits[:, 0], y[idx, 0], reduction="none")
            loss = loss + F.smooth_l1_loss(logits[:, 1].sigmoid(), y[idx, 1], reduction="none")
            opt.zero_grad(set_to_none=True)
            torch.sum(loss * weight[idx]).div(weight[idx].sum()).backward()
            opt.step()
    return readout


def summarize(data, predictions):
    n = data.incoming
    result = {}
    for group, mask, target in (
        ("focus", n >= 2, data.short),
        ("middle_focus", (n >= 2) & (data.ply > 20), data.short),
        ("attack", n >= 1, data.short),
        ("response", ~data.enemy, data.full),
        ("all_t2", n >= 0, data.full),
    ):
        ids = data.game[mask]
        games = ids.unique()
        if not len(games):
            continue
        stats = dict(games=len(games), units=len(ids), lost=int((target[mask, 0] == 0).sum()))
        grouped = {}
        for name, pred in predictions.items():
            # 每个优化种子先算误差，逐局平均后再做配对，重复更新不充作独立样本。
            err = (pred[:, mask] - target[mask]).square().mean(0)
            grouped[name] = torch.stack([err[ids == i].mean(0) for i in games])
        for name, scores in grouped.items():
            diff = scores - grouped["t2"]
            stats[name] = dict(brier=float(scores[:, 0].mean()), hp_mse=float(scores[:, 1].mean()),
                               delta=float(diff[:, 0].mean()),
                               se=float(diff[:, 0].std() / len(games)**.5) if len(games) > 1 else None,
                               hp_se=float(diff[:, 1].std() / len(games)**.5) if len(games) > 1 else None)
        result[group] = stats
    return result


def compare(net, train, test):
    predictions = {}
    for name, extra, mix, edges in (("t2", False, 0., 0.), ("blend", False, .5, 0.),
                                    ("t1", False, 1., 0.), ("links", True, 0., 0.),
                                    ("both", True, 1., 0.), ("edges", False, 0., .5),
                                    ("edges_t1", False, 1., .5)):
        x = torch.cat((test.entities, test.sources), 1) if extra else test.entities
        predictions[name] = torch.stack([
            fit(net.unit_future, train, seed, extra=extra, mix=mix, edges=edges)(x).detach().sigmoid()
            for seed in (51, 52, 53)])
    return dict(train_games=len(train.game.unique()), train_samples=len(train.entities),
                test=summarize(test, predictions))


def analyze(net, directory, split):
    def games(group):
        for label, path in sorted(load_games(directory)):
            if label == group:
                data = read_game(path)
                if path.name != f"game-{data['metadata']['game']['id']:06d}.pt":
                    raise ValueError("局号与文件名不符")
                yield positions(data)
    return compare(net, *(features(net, games(flag)) for flag in ("fit", split)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("selfplay", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    torch.set_num_threads(2)
    net = load(args.checkpoint, "cpu").float().eval()
    print(json.dumps(analyze(net, args.selfplay, args.split), indent=2))


if __name__ == "__main__":
    main()
