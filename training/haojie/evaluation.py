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
from .runtime.compute import Inference, validate_weights
from .runtime.config import CHECKPOINT_FORMAT, SEARCH_VERSION, Config
from .runtime.evaluation import SCHEDULED_OPPONENTS, publish_round, round_status
from .runtime.memory_guard import writer_lock
from .runtime.storage import atomic_json, replace_saved_file


def checkpoint_weights(saved, *, frozen=False):
    fmt = saved.get("format")
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(f"仅支持 v9 评测检查点格式: {fmt}")
    if saved.get("optimizer") is not None:
        validate_weights(saved["model"], master=saved["optimizer"]["master"])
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
    # 平均的是各冻结对手的实际参数。早期 v9 没有的局部策略头按冻结语义补零。
    current = checkpoint_weights(saved, frozen=True)
    if type(count) is not int or count < 1:
        raise ValueError("平均份数须为正整数")
    latest = saved["stats"]["updates"]
    # 故障回退后磁盘可能保留未提交分支的归档，只沿当前检查点的对手池选取。
    history = {e["version"] for e in saved.get("pool", ()) if e["version"] < latest}
    versions = [*sorted(history), latest][-count:]
    if len(versions) != count:
        raise ValueError(f"平均 {count} 份权重需要此前 {count - 1} 个历史版本")
    del saved

    def snapshots():
        for version in versions:
            weights = current if version == latest else read_weights(
                directory / "models" / f"model-{version:08d}.pt", frozen=True
            )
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


def _check_games(games):
    if type(games) is not int or games <= 0 or games % 2:
        raise ValueError("评测局数须为正偶数，保证配对换边")


def paired_games(seed, games=4, difficulties=SCHEDULED_OPPONENTS):
    _check_games(games)
    rng = np.random.default_rng(seed)
    for difficulty in difficulties:
        for pair in range(games // 2):
            game_seed = int(rng.integers(1, 2**32))
            for learner in (1, 2):
                yield dict(
                    difficulty=difficulty, pair=pair, seed=game_seed, learner=learner
                )


def _decided(row):
    winner = row.get("winner")
    return (not row.get("error") and row.get("truncation") is None
            and (winner == "draw" or type(winner) is int and winner in (1, 2)))


def _check_outcome(row):
    if "winner" not in row or (row["winner"] is not None and not _decided(row)):
        raise ValueError("评测账本胜负无效或与截断、错误标记冲突")


class PairScores:
    """每收到一局只更新所在镜像对。第三条重复记录使原来的完整对失效。"""

    def __init__(self, opponents, results):
        self.counts = {d: dict(pairs=0, wins=0, losses=0, draws=0, unknown=0, errors=0)
                       for d in opponents}
        self.mirrors = {}
        for row in results:
            self.add(row)

    def add(self, row):
        difficulty = row["difficulty"]
        if difficulty not in self.counts:
            return
        counts = self.counts[difficulty]
        if row.get("error"):
            counts["errors"] += 1
        elif not _decided(row):
            counts["unknown"] += 1
        pair = self.mirrors.setdefault((difficulty, row["pair"]), [])
        pair.append(row)
        if len(pair) not in (2, 3):
            return
        left, right = pair[:2]
        if ({left["learner"], right["learner"]} != {1, 2}
                or left["seed"] != right["seed"]
                or not _decided(left) or not _decided(right)):
            return
        delta = 1 if len(pair) == 2 else -1
        counts["pairs"] += delta
        for game in (left, right):
            winner = game["winner"]
            key = "draws" if winner == "draw" else "wins" if winner == game["learner"] else "losses"
            counts[key] += delta


def paired_summary(results, opponents=SCHEDULED_OPPONENTS):
    return PairScores(opponents, results).counts


def history_summary(results, opponents, games):
    return _history_scores(paired_summary(results, map(str, opponents)), games)


def _history_scores(summary, games):
    summary = {key: dict(score) for key, score in summary.items()}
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
    if not fixtures or not seconds > 0 or type(parallel_games) is not int or parallel_games <= 0:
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
    config.validate()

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


def evaluate_round(directory, shared=None, publish=None):
    directory = Path(directory)
    # 定时评测与手工补赛可能指向同一轮。先独占，再读取已完成集合和创建棋谱。
    with writer_lock(directory / ".evaluation.lock"):
        return _evaluate_round(directory, shared, publish)


def _evaluate_round(directory, shared, publish):
    manifest = json.loads((directory / "round.json").read_text(encoding="utf-8"))
    history = manifest.get("kind") == "history"
    opponents = manifest["opponents"] if history else SCHEDULED_OPPONENTS
    status = round_status(directory, manifest, "running")
    temperature = manifest.get("value_temperature", Config.value_temperature)
    ledger = directory / "results.jsonl"
    # 未开打的历史任务可沿用冻结权重。首条已提交结果决定补赛的搜索协议。
    if any(r.get("search_version") != SEARCH_VERSION or r.get("value_temperature") != temperature
           for r in status["results"]):
        if status["completed"] == status["total"]:
            return True
        raise ValueError("不能向旧搜索轮次补写新算法的对局，请另开一轮")
    status["search_version"] = SEARCH_VERSION
    status["value_temperature"] = temperature

    def game_key(row):
        return row["difficulty"], row["pair"], row["learner"]

    # 先核对既有账本，避免把不同预算、对手或种子的单局合成完整镜像对。
    depth = manifest.get("depth", Config.depth)
    _check_games(manifest["games"])
    Config(device=manifest["device"], seed=manifest["seed"], depth=depth,
           simulations=manifest["simulations"], max_commands=manifest["max_commands"],
           value_temperature=temperature).validate()
    fixtures = list(paired_games(manifest["seed"], manifest["games"], tuple(map(str, opponents))))
    seeds = {game_key(row): row["seed"] for row in fixtures}
    finished = set()
    for result in status["results"]:
        _check_outcome(result)
        key = game_key(result)
        if (key in finished or key not in seeds or result["seed"] != seeds[key]
                or result["version"] != manifest["version"]
                or result["simulations"] != manifest["simulations"]
                or result.get("depth", depth) != depth
                or result.get("max_commands", manifest["max_commands"]) != manifest["max_commands"]):
            raise ValueError("评测账本与本轮清单不一致，不能补写对局")
        finished.add(key)
    scores = PairScores(map(str, opponents), status["results"])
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
            _history_scores(scores.counts, manifest["games"]) if history else scores.counts
        )
        # 历史评测可能有上千局。运行中只发布账本已提交行数，结束后保留完整快照。
        snapshot = ({k: v for k, v in status.items() if k != "results"}
                    if history and status["state"] == "running" else status)
        atomic_json(directory / "status.json", snapshot)
        if publish is not None:
            publish(snapshot)
        else:
            publish_round(directory.parent, snapshot)

    def write_result(output, row, result):
        _check_outcome(result)
        record = {k: v for k, v in row.items() if k not in ("left", "right")}
        record.update(
            result, version=manifest["version"], simulations=manifest["simulations"],
            depth=depth, max_commands=manifest["max_commands"],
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
        line = (json.dumps(record, allow_nan=False) + "\n").encode("utf-8")
        # 旧账本末行可缺少换行，只有实际追加第一条时才补。残缺 JSON 已在读账时拒绝。
        if status["completed"] == len(finished) and output.tell():
            output.seek(-1, 2)
            if output.read(1) not in (b"\r", b"\n"):
                line = b"\n" + line
        output.write(line)
        output.flush()
        status["results"].append(record)
        scores.add(record)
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
            for r in fixtures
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
                progress["finished"] += len(finished)
                status["current"] = progress["current"]
                status["progress"] = progress
                # 局末的进度先于结果交付，等对应账本行写好后一起发布。
                if progress["finished"] == status["completed"]:
                    report()

            with ledger.open("a+b") as output:
                for row, result in play_frozen_pairs(
                    models, rows, device, manifest["simulations"], depth,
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
    # 冻结文件只能在全部预算校验通过后创建，限时 0 表示不设截止时间。
    _check_games(args.games)
    seconds = getattr(args, "seconds", 0)
    Config(device=args.device, seed=args.seed, seconds=seconds, depth=args.depth,
           simulations=args.simulations, max_commands=args.max_commands,
           value_temperature=args.value_temperature).validate()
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
                "max_commands": args.max_commands,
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
