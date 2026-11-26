"""冻结权重、配对换边评测；超限与失败不计作平局。"""

import json
import math
import os
from pathlib import Path
import time
from collections import Counter, deque

import numpy as np
import psutil
import torch

from .model import Network, collate_states, collate_options, device_for_bf16
from .native_pool import NativePool
from .profiling import Profile
from .runtime.compute import Compute
from .runtime.config import Config
from .runtime.storage import atomic_json


def read_weights(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "format" in saved:
        if saved["format"] not in (
            "haojie-classic-training-v3",
            "haojie-classic-training-v4",
        ):
            Config.from_checkpoint(saved)
        return saved["model"]
    return saved


def load(path, device):
    weights = read_weights(path)
    if "architecture_v5" in weights:
        return Network.from_weights(weights, device).eval()
    from .legacy_model import LegacyNetwork

    return LegacyNetwork.from_weights(weights, device)


def average_recent_weights(directory, output):
    """用保存点与此前最近三个历史版本生成单个冻结评测权重。"""
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError("平均版权重需要新的文件名")
    saved = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    Config.from_checkpoint(saved)
    latest = saved["stats"]["updates"]
    history = []
    for path in (directory / "models").glob("model-*.pt"):
        version = path.stem.removeprefix("model-")
        if version.isdigit() and int(version) < latest:
            history.append((int(version), path))
    history = sorted(history)[-3:]
    if len(history) != 3:
        raise ValueError("平均四份权重需要当前保存点之前的三个历史版本")
    weights = [read_weights(path) for _, path in history] + [saved["model"]]
    del saved
    if any(w.keys() != weights[-1].keys() for w in weights[:-1]):
        raise ValueError("所选历史版本的模型结构不同")
    result = {}
    for name, current in weights[-1].items():
        first, second, third = (w[name] for w in weights[:-1])
        if current.is_floating_point() and name != "material_value_projection":
            # 成对在 BF16 中取平均，与清晨实打使用的冻结权重完全对应。
            earlier = first * 0.5 + second * 0.5
            later = third * 0.5 + current * 0.5
            result[name] = earlier * 0.5 + later * 0.5
        else:
            if not all(torch.equal(t, current) for t in (first, second, third)):
                raise ValueError("所选历史版本的模型标记或冻结投影不同")
            result[name] = current
    output.parent.mkdir(parents=True, exist_ok=True)
    destination = output.open("xb")
    try:
        with destination:
            torch.save(result, destination)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return [v for v, _ in history] + [latest]


def infer(network, request, device, contexts):
    with torch.inference_mode():
        if request.op == "encode":
            context, value, aux = network.evaluate(
                *collate_states([request.arrays], device)
            )
            contexts[request.context] = context
            output = torch.cat((value[:, None], aux), 1)[0]
        elif request.op == "value":
            output = network.leaf_value([request.arrays], device)
        else:
            output = network.decode(
                contexts[request.context], *collate_options([request.arrays], device)
            )[0, : len(request.arrays[0])]
        return output.float().cpu().numpy()


def paired_games(seed, games=4, difficulties=("easy", "medium", "hard")):
    if games <= 0 or games % 2:
        raise ValueError("评测局数须为正偶数，保证配对换边")
    rng = np.random.default_rng(seed)
    for difficulty in difficulties:
        for pair in range(games // 2):
            game_seed = int(rng.integers(1, 2**32))
            for learner in (1, 2):
                yield dict(
                    difficulty=difficulty, pair=pair, seed=game_seed, learner=learner
                )


def paired_summary(results, opponents=("easy", "medium", "hard")):
    summary = {}
    for difficulty in opponents:
        rows = [r for r in results if r["difficulty"] == difficulty]
        counts = dict(
            pairs=0,
            wins=0,
            losses=0,
            draws=0,
            unknown=sum(r.get("winner") is None and not r.get("error") for r in rows),
            errors=sum(bool(r.get("error")) for r in rows),
        )
        for pair in {r["pair"] for r in rows}:
            mirror = [r for r in rows if r["pair"] == pair]
            if (
                len(mirror) != 2
                or {r["learner"] for r in mirror} != {1, 2}
                or len({r["seed"] for r in mirror}) != 1
                or any(r.get("winner") is None or r.get("error") for r in mirror)
            ):
                continue
            counts["pairs"] += 1
            for row in mirror:
                counts[
                    (
                        "draws"
                        if row["winner"] == "draw"
                        else "wins" if row["winner"] == row["learner"] else "losses"
                    )
                ] += 1
        summary[difficulty] = counts
    return summary


def history_summary(results, opponents, games):
    summary = paired_summary(results, [str(v) for v in opponents])
    for score in summary.values():
        n = score["pairs"] * 2
        rate = (score["wins"] + score["draws"] / 2) / n if n else None
        # 同种子的两局作为一个独立样本；Hoeffding 界允许镜像局相关及平局。
        radius = math.sqrt(math.log(40) / (2 * score["pairs"])) if n else 1
        interval = [max(0, rate - radius), min(1, rate + radius)] if n else [0, 1]
        complete = n == games
        score.update(
            win_rate=score["wins"] / n if n else None,
            score_rate=rate,
            score_interval=interval,
            verdict=(
                "ahead"
                if complete and interval[0] > 0.5
                else (
                    "behind"
                    if complete and interval[1] < 0.5
                    else "uncertain" if complete else "incomplete"
                )
            ),
        )
    return summary


def native_game(row, number, scripted=True):
    game = dict(
        id=number,
        seed=row["seed"],
        learner=row["learner"],
        opponent="teacher" if scripted else "history",
        difficulty=row["difficulty"] if scripted else "easy",
        evaluation=True,
        ply_limit=0,
    )
    if not scripted:
        game["version"] = 1
    return game


def play_game(
    model,
    other,
    device,
    game,
    simulations,
    max_commands,
    progress=None,
    depth=16,
    turn_pairs=0,
    turn_screen=0,
    turn_candidates=4,
    prefix_pair_fraction=0,
):
    started = time.perf_counter()
    last_progress = started
    config = Config(
        recipe="comparison" if "relative_policy_v1" in model._buffers else "classic",
        workers=1,
        games_per_worker=1,
        warmup_games=0,
        simulations=simulations,
        fast_simulations=simulations,
        depth=depth,
        temperature=0,
        max_commands=max_commands,
        device=str(device),
        evaluation_seconds=0,
        turn_pairs=turn_pairs,
        turn_screen=turn_screen,
        turn_candidates=turn_candidates,
        prefix_pair_fraction=prefix_pair_fraction,
    )
    if turn_pairs or turn_screen or prefix_pair_fraction:
        config.validate()
    with NativePool(
        config,
        lazy_value=bool(turn_pairs)
        and hasattr(model, "board_value")
        and (other is None or hasattr(other, "board_value")),
    ) as pool:
        pool.assign(
            0,
            game,
            rng=np.random.default_rng(game["seed"] ^ 0x98AA).bit_generator.state,
        )
        contexts = {}
        current_root = None
        while True:
            batch = pool.take_requests(1, wait_ms=10)
            if batch is not None:
                with batch:
                    outputs, versions = [], []
                    for request in batch.requests:
                        root = request.game_id, request.step
                        if current_root != root:
                            contexts.clear()
                            current_root = root
                        version = 1 if request.model == 1 else 0
                        outputs.append(
                            infer(
                                other if version == 1 else model,
                                request,
                                device,
                                contexts,
                            )
                        )
                        versions.append(version)
                    batch.reply(outputs, versions)
            records = pool.take_records()
            ended = next((r for r in records if r["done"]), None)
            pool.ack_records([r["lane"] for r in records])
            if ended is not None:
                return dict(
                    winner=ended["info"]["winner"],
                    steps=ended["steps"],
                    ply=ended["info"]["ply"],
                    seconds=time.perf_counter() - started,
                )
            if progress and records and time.perf_counter() - last_progress >= 10:
                progress(records[-1]["steps"])
                last_progress = time.perf_counter()


class FrozenNetworks(Compute):
    def __init__(self, config, models, shared=False):
        self.config = config
        self.device = (
            torch.device(config.device) if shared else device_for_bf16(config.device)
        )
        self.profile = Profile()
        self.contexts, self.stats, self.models = {}, Counter(), models

    def inference_model(self, version):
        return self.models[version]


def play_frozen_pairs(
    models,
    fixtures,
    device,
    simulations,
    depth,
    max_commands,
    seconds,
    progress=None,
    observe_position=None,
    parallel_games=16,
    start_position=None,
    turn_pairs=0,
    turn_screen=0,
    turn_candidates=4,
    prefix_pair_fraction=0,
    shared=None,
):
    """并行推进固定镜像局。同一公开局面的两边共用预算，截止时逐局保留棋谱与未知结果。"""
    if (
        not fixtures
        or min(seconds, max_commands, simulations, depth, parallel_games) <= 0
    ):
        raise ValueError("限时换边验收需要正的局数、时间、深度与预算")
    waiting = deque(enumerate(fixtures))
    slots = min(parallel_games, len(fixtures))
    workers = min(8, slots)
    config = Config(
        recipe=(
            "comparison"
            if any("relative_policy_v1" in m._buffers for m in models)
            else "classic"
        ),
        device=str(device),
        workers=workers,
        games_per_worker=math.ceil(slots / workers),
        simulations=simulations,
        fast_simulations=simulations,
        depth=depth,
        temperature=0,
        max_commands=max_commands,
        teacher_label_interval=0,
        reply_interval=0,
        turn_pairs=turn_pairs,
        turn_screen=turn_screen,
        turn_candidates=turn_candidates,
        prefix_pair_fraction=prefix_pair_fraction,
    )
    if turn_pairs or turn_screen or prefix_pair_fraction:
        config.validate()
    inference = FrozenNetworks(config, models, shared is not None)
    active, steps, done = {}, {}, 0
    start = last_progress = time.monotonic()
    deadline = start + seconds
    with NativePool(
        config,
        lazy_value=bool(turn_pairs) and all(hasattr(m, "board_value") for m in models),
    ) as pool:

        def fill(lane):
            if not waiting:
                return
            number, row = waiting.popleft()
            game = native_game(row, number, scripted=row["right"] is None)
            game["actor_version"] = row["left"]
            if row["right"] is not None:
                game["version"] = row["right"]
            restored = {"environment": start_position(row)} if start_position else None
            pool.assign(
                lane,
                game,
                restored,
                rng=np.random.default_rng(
                    row.get("search_seed", row["seed"] ^ 0x98AA)
                ).bit_generator.state,
            )
            active[lane] = (row, [], 0.0)

        for lane in range(slots):
            fill(lane)
        while active and time.monotonic() < deadline:
            if shared is not None and shared.stopping.is_set():
                return
            batch = pool.take_requests(
                min(config.inference_batch, len(active)), wait_ms=2
            )
            if batch is not None:
                with batch:
                    jobs = []
                    for req in batch.requests:
                        if steps.get(req.lane) != req.step:
                            inference.contexts.pop(req.lane, None)
                            steps[req.lane] = req.step
                        jobs.append((req.model, req, req.lane))
                    outputs = (
                        shared.local.call("round_infer", runner=inference, jobs=jobs)
                        if shared is not None
                        else inference.infer(jobs)
                    )
                    batch.reply(outputs, [job[0] for job in jobs])
            records = pool.take_records()
            ended = []
            for record in records:
                lane = record["lane"]
                row, moves, _ = active[lane]
                moves.append(record["command"])
                info = record["info"]
                active[lane] = row, moves, info["ply"]
                if observe_position is not None and not record["done"]:
                    observe_position(row, moves, info)
                if record["done"]:
                    ended.append(
                        (
                            lane,
                            row,
                            dict(
                                winner=info["winner"],
                                steps=len(moves),
                                ply=info["ply"],
                                commands=moves,
                                truncation=record["truncation"],
                                seconds=time.monotonic() - start,
                            ),
                        )
                    )
            pool.ack_records([r["lane"] for r in records])
            for lane, row, result in ended:
                del active[lane]
                inference.contexts.pop(lane, None)
                steps.pop(lane, None)
                done += 1
                yield row, result
                if time.monotonic() < deadline:
                    fill(lane)
            if progress and time.monotonic() - last_progress >= 15:
                current = next(iter(active.values()), None)
                progress(
                    dict(
                        finished=done,
                        active={str(lane): len(v[1]) for lane, v in active.items()},
                        current=(
                            {**current[0], "steps": len(current[1])}
                            if current
                            else None
                        ),
                        elapsed=round(time.monotonic() - start, 1),
                    )
                )
                last_progress = time.monotonic()
    for row, moves, ply in active.values():
        yield row, dict(
            winner=None,
            steps=len(moves),
            ply=ply,
            commands=moves,
            truncation="wall_clock",
            seconds=time.monotonic() - start,
        )
    for _, row in waiting:
        yield row, dict(
            winner=None,
            steps=0,
            ply=0,
            commands=[],
            truncation="not_started",
            seconds=time.monotonic() - start,
        )


def evaluate_round(directory, shared=None):
    from .runtime.evaluation import round_results

    directory = Path(directory)
    manifest = json.loads((directory / "round.json").read_text(encoding="utf-8"))
    history = manifest.get("kind") == "history"
    opponents = manifest["opponents"] if history else ("easy", "medium", "hard")
    status = dict(
        **manifest,
        state="running",
        round=directory.name,
        pid=os.getpid(),
        process_created=psutil.Process().create_time(),
        completed=0,
        total=manifest["games"] * len(opponents),
        results=[],
    )
    ledger = directory / "results.jsonl"
    status["results"] = round_results(directory)
    status["completed"] = len(status["results"])
    finished = {(r["difficulty"], r["pair"], r["learner"]) for r in status["results"]}

    def report():
        status["summary"] = (
            history_summary(status["results"], opponents, manifest["games"])
            if history
            else paired_summary(status["results"])
        )
        atomic_json(directory / "status.json", status)
        atomic_json(directory.parent / "status.json", status)

    try:
        atomic_json(
            directory / "process.json",
            {k: status[k] for k in ("pid", "process_created")},
        )
        report()
        if shared is None:
            torch.set_num_threads(1)
        device = (
            torch.device(manifest["device"])
            if shared is not None
            else device_for_bf16(manifest["device"])
        )
        if shared is not None or device.type == "cuda":
            rows = [
                r
                for r in paired_games(
                    manifest["seed"], manifest["games"], tuple(map(str, opponents))
                )
                if (r["difficulty"], r["pair"], r["learner"]) not in finished
            ]
            if rows and (shared is None or not shared.stopping.is_set()):
                paths = [(manifest["version"], directory / "model.pt")]
                if history:
                    paths += [(v, directory / f"opponent-{v}.pt") for v in opponents]
                models = (
                    shared.local.call("round_models", paths=paths)
                    if shared is not None
                    else [load(path, device) for _, path in paths]
                )
                fixtures = [
                    dict(
                        r,
                        left=0,
                        right=(
                            list(map(str, opponents)).index(r["difficulty"]) + 1
                            if history
                            else None
                        ),
                    )
                    for r in rows
                ]

                def progress_batch(progress):
                    status["current"] = progress["current"]
                    report()

                with ledger.open("a", encoding="utf-8") as output:
                    for row, result in play_frozen_pairs(
                        models,
                        fixtures,
                        device,
                        manifest["simulations"],
                        manifest.get("depth", 16),
                        manifest["max_commands"],
                        float("inf"),
                        progress=progress_batch,
                        shared=shared,
                    ):
                        result.pop("commands", None)
                        record = {
                            k: v for k, v in row.items() if k not in ("left", "right")
                        }
                        record.update(result, version=manifest["version"])
                        output.write(json.dumps(record) + "\n")
                        output.flush()
                        status["results"].append(record)
                        status["completed"] += 1
                        report()
            complete = status["completed"] == status["total"]
            status.update(state="completed" if complete else "queued", current=None)
            if complete:
                status["finished_at"] = time.time()
            report()
            return complete
        model = load(directory / "model.pt", device)
        other = None
        previous_opponent = None
        with ledger.open("a", encoding="utf-8") as output:
            for number, row in enumerate(
                paired_games(
                    manifest["seed"], manifest["games"], tuple(map(str, opponents))
                )
            ):
                if (row["difficulty"], row["pair"], row["learner"]) in finished:
                    continue
                if history and previous_opponent != row["difficulty"]:
                    other = load(directory / f"opponent-{row['difficulty']}.pt", device)
                    previous_opponent = row["difficulty"]
                status["current"] = {**row, "steps": 0}
                report()

                def progress(steps):
                    status["current"]["steps"] = steps
                    report()

                try:
                    result = play_game(
                        model,
                        other,
                        device,
                        native_game(row, number, scripted=not history),
                        manifest["simulations"],
                        manifest["max_commands"],
                        progress,
                        depth=manifest.get("depth", 16),
                    )
                except Exception as error:
                    result = {"winner": None, "error": str(error)}
                record = {**row, **result, "version": manifest["version"]}
                output.write(json.dumps(record) + "\n")
                output.flush()
                status["results"].append(record)
                status["completed"] += 1
                report()
        status.update(state="completed", current=None, finished_at=time.time())
        report()
        return True
    except Exception as error:
        status.update(state="failed", error=str(error), finished_at=time.time())
        report()
        raise


def evaluate(args):
    if args.games <= 0 or args.games % 2:
        raise ValueError("评测局数须为正偶数，保证配对换边")
    torch.set_num_threads(1)
    device = device_for_bf16(args.device)
    model = load(args.checkpoint, device)
    scripted = args.opponent in ("easy", "medium", "hard")
    other = None if scripted else load(args.opponent, device)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = path.with_suffix(".model.pt")
    frozen_other = path.with_suffix(".opponent.pt")
    if (
        path.exists()
        or frozen.exists()
        or (other is not None and frozen_other.exists())
    ):
        raise FileExistsError("评测输出与冻结模型需要新的文件名")
    with frozen.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    if other is not None:
        with frozen_other.open("xb") as stream:
            torch.save(other.state_dict(), stream)
    summary = {"wins": 0, "losses": 0, "draws": 0, "unknown": 0}
    rows = list(paired_games(args.seed, args.games, (args.opponent,)))
    seconds = getattr(args, "seconds", 0)
    if seconds or device.type == "cuda":
        fixtures = [dict(**row, left=0, right=None if scripted else 1) for row in rows]
        matches = play_frozen_pairs(
            [model] if scripted else [model, other],
            fixtures,
            device,
            args.simulations,
            args.depth,
            args.max_commands,
            seconds or float("inf"),
            turn_pairs=getattr(args, "turn_pairs", 0),
            turn_screen=getattr(args, "turn_screen", 0),
            turn_candidates=getattr(args, "turn_candidates", 4),
            prefix_pair_fraction=getattr(args, "prefix_pair_fraction", 0),
        )
    else:
        matches = (
            (
                row,
                play_game(
                    model,
                    other,
                    device,
                    native_game(row, number, scripted),
                    args.simulations,
                    args.max_commands,
                    depth=args.depth,
                    turn_pairs=getattr(args, "turn_pairs", 0),
                    turn_screen=getattr(args, "turn_screen", 0),
                    turn_candidates=getattr(args, "turn_candidates", 4),
                    prefix_pair_fraction=getattr(args, "prefix_pair_fraction", 0),
                ),
            )
            for number, row in enumerate(rows)
        )
    with path.open("x", encoding="utf-8") as output:
        for row, result in matches:
            winner = result["winner"]
            category = (
                "unknown"
                if winner is None
                else (
                    "draws"
                    if winner == "draw"
                    else "wins" if winner == row["learner"] else "losses"
                )
            )
            summary[category] += 1
            record = {
                **row,
                **result,
                "simulations": args.simulations,
                "depth": args.depth,
                "turn_pairs": getattr(args, "turn_pairs", 0),
                "turn_screen": getattr(args, "turn_screen", 0),
                "turn_candidates": getattr(args, "turn_candidates", 4),
                "prefix_pair_fraction": getattr(args, "prefix_pair_fraction", 0),
                "checkpoint": str(frozen),
                "source_checkpoint": args.checkpoint,
                "opponent": args.opponent if scripted else str(frozen_other),
                "dtype": "bfloat16",
            }
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(
                json.dumps({k: v for k, v in record.items() if k != "commands"}),
                flush=True,
            )
    print(json.dumps(summary), flush=True)
