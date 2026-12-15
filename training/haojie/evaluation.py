"""冻结权重、配对换边评测；超限与失败不计作平局。"""

import gzip
import json
import math
from pathlib import Path
import time
from collections import Counter, deque

import numpy as np
import torch

from .model import Network, device_for_bf16
from .native_pool import NativePool
from .profiling import Profile
from .runtime.compute import Inference
from .runtime.config import CHECKPOINT_FORMAT, SEARCH_VERSION, Config
from .runtime.evaluation import SCHEDULED_OPPONENTS, round_status
from .runtime.storage import atomic_json, replace_saved_file


def checkpoint_weights(saved, *, frozen=False):
    fmt = saved.get("format")
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(f"仅支持 v9 评测检查点格式: {fmt}")
    weights = Network.upgrade_weights(saved["model"], frozen=frozen)
    if Network.architecture_key not in weights:
        raise ValueError(f"检查点格式与权重架构不符 {fmt}")
    return weights


def read_weights(path, *, frozen=False):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    weights = (checkpoint_weights(saved, frozen=frozen) if "format" in saved
               else Network.upgrade_weights(saved, frozen=frozen))
    if Network.architecture_key not in weights:
        raise ValueError("仅支持 v9 权重")
    return weights


def load(path, device):
    return Network.from_weights(read_weights(path, frozen=True), device)


def average_recent_weights(directory, output, count=4):
    """平均当前保存点及此前不同步数的历史权重。"""
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError("平均版权重需要新的文件名")
    saved = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    current = checkpoint_weights(saved)
    if type(count) is not int or count < 1:
        raise ValueError("平均份数须为正整数")
    latest = saved["stats"]["updates"]
    history = {}
    for path in sorted((directory / "models").glob("model-*.pt")):
        version = path.stem.removeprefix("model-")
        if version.isdigit() and int(version) < latest:
            history.setdefault(int(version), path)
    versions = [*sorted(history), latest][-count:]
    if len(versions) != count:
        raise ValueError(f"平均 {count} 份权重需要此前 {count - 1} 个历史版本")
    del saved

    def snapshots():
        for version in versions:
            weights = current if version == latest else read_weights(history[version])
            if weights.keys() != current.keys():
                raise ValueError("所选历史版本的模型结构不同")
            for name, value in weights.items():
                target = current[name]
                if value.shape != target.shape or value.dtype != target.dtype:
                    raise ValueError(f"历史权重形状或精度不同 {name}")
                if not value.is_floating_point() and not torch.equal(value, target):
                    raise ValueError("所选历史版本的模型标记不同")
            yield weights

    result = dict(current)
    totals = {
        k: torch.zeros_like(v, dtype=torch.float32)
        for k, v in current.items()
        if v.is_floating_point()
    }
    for weights in snapshots():
        for name, total in totals.items():
            total.add_(weights[name])
    result.update({k: v.div_(count).bfloat16() for k, v in totals.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    destination = output.open("xb")
    try:
        with destination:
            torch.save(result, destination)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return versions


def paired_games(seed, games=4, difficulties=SCHEDULED_OPPONENTS):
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


def paired_summary(results, opponents=SCHEDULED_OPPONENTS):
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


class FrozenNetworks(Inference):
    def __init__(self, config, models, shared=False):
        self.config = config
        self.device = (
            torch.device(config.device) if shared else device_for_bf16(config.device)
        )
        self.profile = Profile()
        self.stats = Counter()
        self.models = [model.eval() for model in models]
        self.init_graphs()

    def inference_model(self, version):
        return self.models[version]

    def report(self):
        return dict(
            batches=self.stats["inference_batches"],
            encodes=self.stats["inference_roots"] + self.stats["inference_values"],
            inference_seconds=self.stats["inference_seconds"],
            graphs=(dict(**self.frozen_stats.report(), switches=self.frozen_switches)
                    if self.graphs_enabled else None),
        )


def play_frozen_pairs(
    models,
    fixtures,
    device,
    simulations,
    depth,
    max_commands,
    seconds,
    progress=None,
    parallel_games=16,
    shared=None,
    on_move=None,
    value_temperature=Config.value_temperature,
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
        device=str(device),
        workers=workers,
        games_per_worker=math.ceil(slots / workers),
        simulations=simulations,
        depth=depth,
        temperature=0,
        value_temperature=value_temperature,
        max_commands=max_commands,
    )

    inference = FrozenNetworks(config, models, shared is not None)
    active, done = {}, 0
    start = last_progress = time.monotonic()
    deadline = start + seconds
    initial_owner = shared.owner_seconds if shared else 0.
    budget_wait = queue_wait = 0.
    commands = 0

    def publish_progress():
        if progress is None:
            return
        live = [
            dict(difficulty=r["difficulty"], pair=r["pair"], learner=r["learner"],
                 steps=len(moves), ply=ply)
            for r, moves, ply in active.values()
        ]
        progress(dict(
            finished=done, active=live, current=live[0] if live else None,
            elapsed=time.monotonic() - start, commands=commands,
            owner_seconds=shared.owner_seconds - initial_owner if shared else None,
            budget_wait=budget_wait, queue_wait=queue_wait, **inference.report(),
        ))

    with NativePool(config, audit=on_move is not None, record_window=2) as pool:

        def fill(lane):
            if not waiting:
                return
            number, row = waiting.popleft()
            game = native_game(row, number, scripted=row["right"] is None)
            game["actor_version"] = row["left"]
            if row["right"] is not None:
                game["version"] = row["right"]
            pool.assign(
                lane,
                game,
                rng=np.random.default_rng(row["seed"] ^ 0x98AA).bit_generator.state,
            )
            active[lane] = (row, [], 0)

        for lane in range(slots):
            fill(lane)
        publish_progress()
        while active and time.monotonic() < deadline:
            if shared is not None and shared.stopping.is_set():
                publish_progress()
                return
            delay = shared.budget_delay() if shared is not None else 0.
            if delay >= 1e-6:
                # 限制设备服务，等待期间仍收取、确认手工方命令。不得占着请求槽睡眠。
                before = time.monotonic()
                records = pool.take_records(wait_ms=min(20, math.ceil(1000 * delay)))
                budget_wait += time.monotonic() - before
            else:
                batch = pool.take_requests(
                    min(config.inference_batch, len(active)), wait_ms=5, published=0,
                )
                if batch is not None:
                    with batch:
                        if shared is not None:
                            before, owner = time.monotonic(), shared.owner_seconds
                            shared.local.call("round_infer", runner=inference, batch=batch, rounds=shared)
                            queue_wait += max(0., time.monotonic() - before - (shared.owner_seconds - owner))
                        else:
                            inference.infer(batch)
                records = pool.take_records()
            ended = []
            for record in records:
                lane = record["lane"]
                row, moves, _ = active[lane]
                if "error" in record:
                    ended.append((lane, row, dict(
                        winner=None, error=record["error"], steps=record["steps"],
                        seconds=time.monotonic() - start,
                    )))
                    continue
                if on_move is not None:
                    on_move(row, record)
                commands += 1
                moves.append(record["command"])
                info = record["info"]
                active[lane] = row, moves, info["ply"]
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
                done += 1
                publish_progress()
                yield row, result
                if time.monotonic() < deadline and not (shared and shared.stopping.is_set()):
                    fill(lane)
            if progress and time.monotonic() - last_progress >= 5:
                publish_progress()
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


def _review_move(record):
    """仅摘录正式命令、执行后的公开局势和模型根搜索，不转存环境或随机流。"""
    info, audit = record["info"], record["audit"]
    learner = record["game"]["learner"]
    # 只有模型走子才有根估值。反应可能临时换边，不能按回合奇偶推断行动方。
    model_move = "root_value" in audit
    base, units, hp, heads = info["metrics"]
    move = dict(
        step=record["steps"],
        actor=learner if model_move else 3 - learner,
        command=record["command"],
        after=dict(
            ply=info["ply"],
            actor=info["actor"],
            winner=info["winner"],
            base_hp_diff=base * 40,
            unit_count_diff=units * 4,
            unit_hp_diff=hp * 80,
            heads_diff=heads * 4,
        ),
    )
    if model_move:
        move["search"] = {
            key: audit[key]
            for key in (
                "root_value", "root_return_sum", "visits", "depth_sum", "boundaries", "cutoffs", "cycles",
                "inherited", "max_depth", "proven", "proposed", "edges",
            )
        }
        move["search"]["stop"] = audit["stop"]
        move["search"]["charge_trials"] = audit["charge_trials"]
        move["search"]["review"] = audit["review"]
        move["search"]["encodes"] = record["encodes"]
        move["search"]["cost"] = record["cost"]
    return move


def evaluate_round(directory, shared=None):
    directory = Path(directory)
    manifest = json.loads((directory / "round.json").read_text(encoding="utf-8"))
    history = manifest.get("kind") == "history"
    opponents = manifest["opponents"] if history else SCHEDULED_OPPONENTS
    status = round_status(directory, manifest, "running")
    temperature = manifest.get("value_temperature", Config.value_temperature)
    ledger = directory / "results.jsonl"
    if any(r.get("search_version") != SEARCH_VERSION or r.get("value_temperature") != temperature
           for r in status["results"]):
        if status["completed"] == status["total"]:
            return True
        raise ValueError("不能向旧搜索轮次补写新算法的对局，请另开一轮")
    status["search_version"] = SEARCH_VERSION
    status["value_temperature"] = temperature

    def game_key(row):
        return row["difficulty"], row["pair"], row["learner"]

    finished = {game_key(r) for r in status["results"]}
    logs = {}

    def log_move(row, record):
        key = game_key(row)
        if key not in logs:
            difficulty, pair, learner = key
            path = directory / f"{difficulty}-pair{pair + 1}-p{learner}.jsonl.gz"
            temp = path.with_suffix(".gz.tmp")
            stream = gzip.open(temp, "wt", compresslevel=1, encoding="utf-8")
            logs[key] = path, temp, stream
        stream = logs[key][2]
        line = json.dumps(_review_move(record), ensure_ascii=False, separators=(",", ":"))
        stream.write(line + "\n")

    def report():
        status["summary"] = (
            history_summary(status["results"], opponents, manifest["games"])
            if history
            else paired_summary(status["results"])
        )
        atomic_json(directory / "status.json", status)
        atomic_json(directory.parent / "status.json", status)

    def write_result(output, row, result):
        record = {k: v for k, v in row.items() if k not in ("left", "right")}
        record.update(
            result, version=manifest["version"], simulations=manifest["simulations"],
            value_temperature=temperature,
            search_version=SEARCH_VERSION,
        )
        record.pop("commands", None)
        key = game_key(row)
        if key in logs:
            path, temp, stream = logs.pop(key)
            stream.close()
            if result.get("error"):
                temp.unlink(missing_ok=True)
            else:
                replace_saved_file(temp, path)
                record["replay"] = path.name
        output.write(json.dumps(record) + "\n")
        output.flush()
        status["results"].append(record)
        status["completed"] += 1
        report()

    try:
        if shared is not None and shared.stopping.is_set():
            status.update(state="stopped", current=None, finished_at=time.time())
            report()
            return False
        atomic_json(
            directory / "process.json",
            {k: status[k] for k in ("pid", "process_created")},
        )
        report()
        index = {str(v): i + 1 for i, v in enumerate(opponents)}
        rows = [
            dict(r, left=0, right=index[r["difficulty"]] if history else None)
            for r in paired_games(manifest["seed"], manifest["games"], tuple(map(str, opponents)))
            if game_key(r) not in finished
        ]
        if rows and (shared is None or shared.wait_for_budget()):
            paths = [(manifest["version"], directory / "model.pt")]
            if history:
                paths += [(v, directory / f"opponent-{v}.pt") for v in opponents]
            if shared is None:
                torch.set_num_threads(1)
                device = device_for_bf16(manifest["device"])
                models = [load(path, device) for _, path in paths]
            else:
                device = torch.device(manifest["device"])
                models = shared.local.call("round_models", paths=paths, rounds=shared)

            def progress_batch(progress):
                status["current"] = progress["current"]
                status["progress"] = progress
                report()

            with ledger.open("a", encoding="utf-8") as output:
                for row, result in play_frozen_pairs(
                    models, rows, device, manifest["simulations"], manifest.get("depth", 2),
                    manifest["max_commands"], float("inf"), progress=progress_batch, shared=shared,
                    value_temperature=temperature, on_move=None if history else log_move,
                ):
                    write_result(output, row, result)
        complete = status["completed"] == status["total"]
        status.update(state="completed" if complete else "stopped", current=None,
                      finished_at=time.time())
        report()
        return complete
    except Exception as error:
        status.update(state="failed", error=str(error), finished_at=time.time())
        report()
        raise
    finally:
        # 停训只保留已结束对局，未完成的局不进入账本和镜像对统计。
        for _, temp, stream in logs.values():
            stream.close()
            temp.unlink(missing_ok=True)


def evaluate(args):
    if args.games <= 0 or args.games % 2:
        raise ValueError("评测局数须为正偶数，保证配对换边")
    if not 1 <= args.value_temperature <= 2:
        raise ValueError("叶估值温度须在 1 到 2 内")
    torch.set_num_threads(1)
    device = device_for_bf16(args.device)
    model = load(args.checkpoint, device)
    scripted = args.opponent in (*SCHEDULED_OPPONENTS, "extreme")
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
    results = []
    rows = list(paired_games(args.seed, args.games, (args.opponent,)))
    seconds = getattr(args, "seconds", 0)
    fixtures = [dict(**row, left=0, right=None if scripted else 1) for row in rows]
    matches = play_frozen_pairs(
        [model] if scripted else [model, other], fixtures, device, args.simulations,
        args.depth, args.max_commands, seconds or float("inf"),
        value_temperature=args.value_temperature,
    )
    with path.open("x", encoding="utf-8") as output:
        for row, result in matches:
            results.append(dict(row, winner=result.get("winner"), error=result.get("error")))
            record = {
                **row,
                **result,
                "simulations": args.simulations,
                "depth": args.depth,
                "value_temperature": args.value_temperature,
                "checkpoint": str(frozen),
                "source_checkpoint": args.checkpoint,
                "opponent": args.opponent if scripted else str(frozen_other),
                "dtype": "bfloat16",
                "search_version": SEARCH_VERSION,
            }
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(
                json.dumps({k: v for k, v in record.items() if k != "commands"}),
                flush=True,
            )
    summary = paired_summary(results, (args.opponent,))[args.opponent]
    print(json.dumps(dict(summary, simulations=args.simulations, depth=args.depth)), flush=True)
