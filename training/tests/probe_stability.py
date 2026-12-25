"""从同一 AdamW 状态对照终局跨度、价值头步长与在途目标温度。只在内存学习。"""

import argparse
import json
from pathlib import Path

import numpy as np

from training.haojie.runtime.compute import GRADIENT_LIMIT
from training.haojie.runtime.config import Config, DEVICES
from training.tests.probe_gradients import batches, learner, replay_games
from training.tests.probe_value_ablation import Trial, evaluate, report, validation


# 以正式日志的 32 步有效局数中位数近似初始库存。均为 256 行单遍、分母 16。
STOCK = {0: 9, 4: 12, 6: 17, 8: 22}


def aligned_games(games, span, maximum):
    # 同一个历史切点。第 0 项剩余额度最多，最老的一项剩余额度最少。
    live, done = games
    if not STOCK[span] <= maximum <= len(done):
        raise ValueError("终局库存不足")
    return live, done[:STOCK[span]] + done[maximum:]


def temper(wdl, temperature):
    # 正式路径会再开一次方。预变换只用于副本，保持和棋概率和零概率端点。
    win, draw, loss = wdl
    if temperature == 2 or min(win, loss) <= 0:
        return wdl
    if temperature == "adaptive":
        temperature = 1 + abs(win - loss) / (win + loss)
    w, l = float(win) ** (2 / temperature), float(loss) ** (2 / temperature)
    unit = (win + loss) / (w + l)
    return w * unit, draw, l * unit


def tempered_games(games, temperature):
    live, done = games
    if temperature == 2:
        return games
    changed = []
    for game in live:
        meta = game["metadata"]
        predictions = {ply: (actor, temper(wdl, temperature))
                       for ply, (actor, wdl) in meta["predictions"].items()}
        changed.append(dict(game, metadata=dict(meta, predictions=predictions)))
    return changed, done


def scale_value_steps(engine, factor):
    # 仅在恢复后拆分探针的 AdamW 组，不动参数、主权重和动量。正式调度在每次 step 前重设学习率。
    if factor == 1:
        return
    value = {p for name, p in engine.master.items() if name.startswith(("value.", "live_query."))}
    groups = []
    for group in engine.optimizer.param_groups:
        group.pop("param_names", None)
        head = [p for p in group["params"] if p in value]
        group["params"] = [p for p in group["params"] if p not in value]
        if head:
            groups.append(dict(group, params=head))
    engine.optimizer.param_groups.extend(groups)

    def apply(optimizer, args, kwargs):
        for group in groups:
            group["lr"] *= factor

    engine.optimizer.register_step_pre_hook(apply)


def run_trial(checkpoint, device, games, seed, count, arrival, maximum, *, span=0,
              temperature=2., value_lr=1., lr=1.):
    engine = learner(checkpoint, device, seed)
    engine.config.learning_rate *= lr
    scale_value_steps(engine, value_lr)
    source = tempered_games(aligned_games(games, span, maximum), temperature)
    replay = Trial("GCLG", 256, 256, None, spread=span)
    norms, rows, windows = [], [], []
    window = {}
    for step, batch in enumerate(batches(source, seed, count, replay, STOCK[span], arrival=arrival), 1):
        labels = [s for s in batch if s.terminal]
        for sample in labels:
            sample.value_weight = len(labels) / 16
            key = sample.terminal_game
            window[key] = window.get(key, 0) + 1
        if step % 32 == 0:
            windows.append(sum(window.values()) ** 2 / sum(n*n for n in window.values()))
            window.clear()
        engine.update(batch)
        norms.append(engine.stats["loss"]["gradient_norm"])
        rows.append(len(labels))
    return engine, dict(rows=float(np.mean(rows)), effective_games=float(np.median(windows)),
                        clip=float((np.asarray(norms) > GRADIENT_LIMIT).mean()),
                        p99=float(np.percentile(norms, 99)), peak=max(norms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--batches", type=int, default=384)
    parser.add_argument("--arrival", type=int, default=74)
    parser.add_argument("--device", choices=DEVICES, default=Config.device)
    parser.add_argument("--split", choices=("dev", "test", "held"), default="dev")
    parser.add_argument("--spans", type=int, choices=tuple(STOCK), nargs="+", default=[0, 6, 8],
                        help="0 使用 v9.9 双席，其他值为每席对应的终局数")
    parser.add_argument("--stock", type=int, default=22, help="预热用历史局总数，各对照从同一处开始到达新局")
    parser.add_argument("--value-lr", type=float, default=1.)
    parser.add_argument("--lr", type=float, default=1.)
    parser.add_argument("--temperature", choices=("1.25", "1.5", "1.75", "2", "adaptive"), default="2")
    args = parser.parse_args()
    if (args.batches < 32 or args.arrival < 1 or args.seed < 0
            or not all(0 < x < float("inf") for x in (args.lr, args.value_lr))):
        parser.error("至少需要 32 步，种子非负，到达间隔和步长倍率必须为正且有限")
    held = validation(args.directory, args.split)
    games = replay_games(args.directory, args.seed)
    if args.stock < max(STOCK[s] for s in args.spans) or args.stock + (args.batches - 1) // args.arrival > len(games[1]):
        parser.error("预热库存不足或采集局数不足以覆盖全部更新")
    temperature = args.temperature if args.temperature == "adaptive" else float(args.temperature)
    start = learner(args.checkpoint, args.device, args.seed)
    ref = evaluate(start, held)
    del start
    print(json.dumps(dict(positions=len(held[0]), start=report(ref, ref))), flush=True)
    for span in args.spans:
        engine, metrics = run_trial(args.checkpoint, args.device, games, args.seed, args.batches,
                                    args.arrival, args.stock, span=span, temperature=temperature,
                                    value_lr=args.value_lr, lr=args.lr)
        print(json.dumps(dict(span=span, temperature=temperature, lr=args.lr, value_lr=args.value_lr,
                              **metrics, **report(evaluate(engine, held), ref)), allow_nan=False), flush=True)
        del engine
