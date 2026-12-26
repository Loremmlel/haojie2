"""最终统一验收：正式运行时、同量连续作业、冻结反馈、外部 CPU/GPU 采样。"""

import argparse
import copy
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import pickle
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from unittest.mock import patch

import numpy as np
from training.haojie.runtime.storage import atomic_json
from training.tests.helpers import equal_tree


def saved_matchups(lanes):
    """保留真实中盘的双方角色与历史对手，重建搜索树与根预算。"""
    starts = []
    for lane in lanes[:64]:
        game = lane["game"]
        opponent = game["opponent"]
        if opponent not in ("self", "history") or game["learner"] not in (1, 2):
            raise ValueError("中盘基准只支持训练自博弈与历史对手")
        assignment = dict(opponent=opponent, learner=game["learner"])
        if opponent == "history":
            assignment["version"] = game["version"]
        starts.append(dict(source_game=game["seed"], source_step=lane["steps"],
                           environment=lane["environment"], assignment=assignment))
    return starts


def starting_positions(saved, *, midgame=False, commands=8, simulations=4, device=None, saved_opponents=False):
    import torch
    from training.haojie.native import Environment
    from training.haojie.evaluation import FrozenNetworks
    from training.haojie.model import Network, collate_states
    from training.haojie.native_pool import NativePool
    from training.haojie.runtime.config import Config
    from training.haojie.runtime.storage import GameBuffer

    original = Config.from_checkpoint(saved)
    config = Config(
        workers=1,
        games_per_worker=16,
        device=device or original.device,
        simulations=simulations,
        slow_search_fraction=1,
        course_fraction=0,
        endgame_fraction=0,
        max_commands=commands,
    )
    network = Network.from_weights(saved["model"], config.device).eval()
    runner = FrozenNetworks(config, [network])
    lanes = sorted(
        (lane for group in saved.get("workers", {}).values() for lane in group),
        key=lambda x: x["game"]["id"],
    )
    if midgame:
        lanes = [lane for lane in lanes if lane["environment"]["state"]["ply"] >= 4]
        if len(lanes) < 16:
            raise ValueError("中盘基准需要至少 16 个已到第 4 ply 的真实在途局面")
    positions, games = [], {}
    boundaries = []
    with NativePool(config) as pool, torch.inference_mode():
        for i in range(16):
            seed = 910001 + i
            with Environment(seed) as env:
                step = 0
                if i < len(lanes):
                    lane = lanes[i]
                    env.call("restore", snapshot=lane["environment"])
                    seed, step = lane["game"]["seed"], lane["steps"]
                else:
                    first = env.call("snapshot")
                    rng = np.random.default_rng(seed)
                    for _ in range(8 + 2 * i):
                        prefix = 0
                        while True:
                            front, _ = env.decode(0, prefix)
                            if front["leaf"]:
                                break
                            prefix = front["next"][int(rng.integers(front["count"]))]
                        if (
                            env.call("apply", command=front["command"])["winner"]
                            is not None
                        ):
                            env.call("restore", snapshot=first)
                            break
                        step += 1
                initial = env.call("snapshot")
            positions.append(
                dict(source_game=seed, source_step=step, environment=initial)
            )
            game = dict(id=i, seed=seed, learner=1, opponent="self")
            games[i] = GameBuffer(game)
            pool.assign(i, game, {"environment": initial})
        done = 0
        while done < 16:
            batch = pool.take_requests(16, wait_ms=2)
            if batch:
                with batch:
                    runner.infer(batch)
            records = pool.take_records()
            for r in records:
                writer = games[r["lane"]]
                a = r["sample"]
                writer.sample(a["bundle"], a["decisions"], a["actor"], a["ply"],
                              version=a["version"], slow=a["slow"], decision=a["decision"], wdl=a["wdl"],
                              unit_ids=a["unit_ids"], proven=a["proven"], policy_weight=a["policy_weight"])
                writer.transition(r["info"])
                if r["done"] and r["info"]["winner"] is None:
                    with Environment(writer.game["seed"]) as env:
                        env.call("restore", snapshot=r["environment"])
                        info, state = env.encode()
                    boundaries.append((writer, info, state))
                done += int(r["done"])
            pool.ack_records([r["lane"] for r in records])
        if boundaries:
            _, logits, _ = network.encode(
                *collate_states([item[2] for item in boundaries], config.device)
            )
            for (writer, info, _), wdl in zip(boundaries, logits.softmax(-1).tolist()):
                writer.metadata["status"] = "truncated"
                writer.metadata["soft_target"] = dict(
                    actor=info["actor"],
                    ply=info["ply"],
                    wdl=wdl,
                    weight=config.bootstrap_weight,
                )
    replay = [games[i].flush() for i in range(16)]
    if not any(len(c["weights"]) for g in replay for c in g["chunks"]):
        raise ValueError("固定基准起点未产生策略监督")
    # 仅替换自博弈起点。固定学习源仍取相同的 16 局，便于单独比较调度差异。
    if saved_opponents:
        positions = saved_matchups(lanes)
    return positions, replay


def read_json(path):
    for attempt in range(20):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.001)


def role(name, tid=None):
    directory = Path(os.environ["HAOJIE_BENCH_OUTPUT"]) / "roles"
    directory.mkdir(exist_ok=True)
    atomic_json(
        directory / (name + ".json"),
        {
            "name": name,
            "pid": os.getpid(),
            "tid": threading.get_native_id() if tid is None else tid,
        },
    )


def starting_lane(game, starts):
    case = game["id"] % len(starts)
    return {
        "game": game,
        "environment": starts[case]["environment"],
        "rng": np.random.default_rng(game["seed"] ^ 0xA53113).bit_generator.state,
        "root_version": None,
        "steps": 0,
    }


class Feedback:
    def __init__(self, executor_class, record, *, cases=16, check_version=False):
        self.cases = cases
        self.path = Path(os.environ["HAOJIE_BENCH_FEEDBACK"])
        self.captured = {} if record else None
        self.values = {}
        # 同轮两路可跨批逆序到达。按局内位置及该位置的第几次请求匹配，不依赖回包次序。
        if not record:
            with self.path.open("rb") as stream:
                for (case, step, _), value in pickle.load(stream).items():
                    self.values.setdefault((case, step, value[0][2]), []).append(value)
        self.positions = Counter()
        self.received = Counter()
        self.service_ms = []
        offsets = Counter()
        original = executor_class.infer

        def controlled(executor, batch, *, asynchronous=False):
            def apply_feedback(send, outputs, head, graphed=False):
                # 原始 D2H 已就绪，尚未查表替换反馈。异步批在回填时结算，不能只量提交。
                self.service_ms.append((time.perf_counter() - submitted) * 1000)
                from training.haojie.native import ENTITY_WIDTH, POLICY_WIDTH

                for row in batch.rows[: batch.count]:
                    game, step = row.game, row.step
                    pos = game, step, row.context
                    cursor = self.positions[pos]
                    self.positions[pos] += 1
                    self.received[game] += 1
                    case = game % cases
                    key = case, step, row.context
                    desc = row.entities, row.records, row.context
                    if check_version:
                        versions = getattr(batch, "versions", None)
                        desc += (batch.desc.version if versions is None else versions[row.index],)
                    out = outputs[row.index]
                    ent = out[: 4 + row.entities * ENTITY_WIDTH]
                    offset = 4 + batch.desc.n * ENTITY_WIDTH
                    rec = out[offset : offset + row.records * POLICY_WIDTH]
                    entries = self.values.setdefault(key, [])
                    if record and cursor == len(entries):
                        # 保留旧版文件布局，逐根编号只用于存储。
                        value = desc, ent.copy(), rec.copy()
                        self.captured[case, step, offsets[case, step]] = value
                        offsets[case, step] += 1
                        entries.append(value)
                    else:
                        if cursor >= len(entries):
                            raise AssertionError(f"多余冻结请求 {key} 第 {cursor + 1} 次")
                        saved, a, b = entries[cursor]
                        if saved != desc:
                            raise AssertionError(
                                f"冻结请求分岔 {key}: {saved} != {desc}"
                            )
                        # 边界行可能分别出现在混合批和纯价值批，只有前四列会被消费。
                        if len(ent) == 4 or len(a) == 4:
                            ent[:4] = a[:4]
                        else:
                            ent[:], rec[:] = a, b
                send(outputs, head, graphed)

            batch.reply = partial(apply_feedback, batch.reply)
            submitted = time.perf_counter()
            return original(executor, batch, asynchronous=asynchronous)

        self.infer = controlled

    def finish(self, tasks):
        counts = Counter()
        for (case, _, _), entries in self.values.items():
            counts[case] += len(entries)
        for game in range(tasks):
            if not self.received[game] or self.received[game] != counts[game % self.cases]:
                raise AssertionError(f"冻结请求数量不匹配，局号 {game}")
        if self.captured is not None:
            with self.path.open("xb") as stream:
                pickle.dump(self.captured, stream)


def records(count, buffered, *, cases_count=16, exact=False):
    cases = {}
    for number in range(count):
        game = buffered[number]
        meta, chunks = game["metadata"], game["chunks"]
        case = {
            "winner": meta["winner"],
            "status": meta["status"],
            "timeline": meta["timeline"],
            "chunks": chunks,
        }
        index = number % cases_count
        if index in cases:
            equal_tree(case, cases[index], f"repeated-case-{number}", exact=exact)
        else:
            cases[index] = case
    return {"cases": cases}


def fixed_learning(trainer, replay, updates, *, paced=False):
    from training.haojie.runtime.storage import Replay

    class FixedReplay(Replay):
        # 基准固定使用这批源位置，工作量可能超过训练回放的释放上限。
        split_terminals = False
        terminal_reuse = truncated_reuse = updates * trainer.config.batch + 1

        def add(self, game):
            pass

    trainer.replay = FixedReplay(games=replay)
    # 在线比较随搜索完成次序到达，不能改变冻结源学习内容或占用固定预算。
    trainer.comparisons = deque(maxlen=0)
    trainer.replay_rng = np.random.default_rng(818031)
    trainer.credit = 0 if paced else updates * trainer.config.batch


def execute(args):
    import torch
    from training.haojie.runtime.config import Config

    numerical = args.save_numerics or args.compare_numerics
    if numerical:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HAOJIE_BENCH_OUTPUT=str(output),
        HAOJIE_BENCH_FEEDBACK=str(Path(args.feedback).resolve()),
    )
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    original_config = Config.from_checkpoint(saved)
    if args.midgame:
        fixture = pickle.loads(Path(args.midgame).read_bytes())
        starts, replay = fixture["starts"], fixture["replay"]
    else:
        starts, replay = starting_positions(saved, device=args.device)
    updates = args.tasks * args.commands // args.batch
    config = Config(
        width=original_config.width,
        layers=original_config.layers,
        heads=original_config.heads,
        device=args.device or original_config.device,
        seed=original_config.seed,
        value_temperature=original_config.value_temperature,
        temperature=original_config.temperature,
        simulations=args.simulations or original_config.simulations,
        slow_search_fraction=1,
        course_fraction=0,
        endgame_fraction=0,
        depth=original_config.depth,
        workers=args.workers,
        games_per_worker=args.games_per_worker or 64 // args.workers,
        inference_batch=args.inference_batch,
        batch=args.batch,
        history_fraction=0,
        max_commands=args.commands,
        sample_reuse=0,
        save_seconds=0,
        evaluation_seconds=0,
        history_evaluation_games=0,
        publish_updates=updates + 1,
    )
    capacity = config.workers * config.games_per_worker
    state = {"assigned": 0, "completed": 0, "full_at": None, "last_write": 0.0}
    sampler = None
    with tempfile.TemporaryDirectory(
        prefix="haojie-steady-workload-"
    ) as directory, ExitStack() as patches:
        from training.haojie.runtime.trainer import Trainer
        from training.haojie.runtime import pipeline, gpu
        from training.haojie.native_pool import NativePool

        assign = NativePool.assign
        status = NativePool.status

        def seeded(self, lane, game, restored=None, **kwargs):
            return assign(self, lane, game, starting_lane(game, starts), **kwargs)

        def tracked_status(self):
            result = status(self)
            learner = getattr(getattr(trainer, "remote", None), "learn_thread_id", None)
            if learner:
                role("learner", learner)
            for index, tid in enumerate(result.get("threads", [])):
                if tid:
                    role(f"rust-{index}", tid)
            return result

        run_coordinator = pipeline.Coordinator.run

        def coordinated(self):
            role("coordinator")
            return run_coordinator(self)

        patches.enter_context(patch.object(NativePool, "assign", seeded))
        patches.enter_context(patch.object(NativePool, "status", tracked_status))
        patches.enter_context(patch.object(pipeline.Coordinator, "run", coordinated))
        commands = {}
        if numerical:
            consume = pipeline.Coordinator.consume
            init = NativePool.__init__

            def audited(pool, config, **kwargs):
                init(pool, config, **{**kwargs, "audit": True})

            def observe_commands(coordinator, rows):
                for row in rows:
                    sample = row.get("sample")
                    commands.setdefault(row["game"]["id"], []).append(
                        (row["command"], sample["version"] if sample else None,
                         row["audit"]["rng_after"])
                    )
                return consume(coordinator, rows)

            patches.enter_context(patch.object(NativePool, "__init__", audited))
            patches.enter_context(
                patch.object(pipeline.Coordinator, "consume", observe_commands)
            )
        matches = "assignment" in starts[0]
        if matches and args.tasks < len(starts):
            raise ValueError("固定任务数须覆盖全部中盘对手")
        feedback = Feedback(gpu.Executor, args.capture, cases=len(starts), check_version=matches)
        patches.enter_context(patch.object(gpu.Executor, "infer", feedback.infer))
        trainer = Trainer(directory, config, initial_weights=saved["model"])
        role("gpu")
        trainer.initial["optimizer"] = saved["optimizer"]
        trainer.initial["weights"] = {0: saved["model"]}
        history = None
        if args.midgame:
            from training.haojie.runtime.storage import Weights

            source_models = Path(args.checkpoint).parent / "models"
            weights = Weights(
                source_models, saved["weights"], (e["version"] for e in saved["pool"])
            )
            trainer.published = saved["published"]
            trainer.initial["weights"] = {
                trainer.published: weights.get(trainer.published)
            }
            archives = {e["version"]: e for e in saved["pool"]}
            if matches:
                versions = sorted({s["assignment"]["version"] for s in starts
                                   if s["assignment"]["opponent"] == "history"})
            else:
                history = next((v for v in archives if v != trainer.published), None)
                versions = [] if history is None else [history]
            for version in versions:
                if version not in archives:
                    raise ValueError(f"固定中盘引用了检查点未收录的历史版本 {version}")
                filename = f"model-{version:08d}.pt"
                shutil.copyfile(source_models / filename, trainer.models / filename)
                trainer.pool.entries.append(archives[version].copy())

        fixed_learning(trainer, replay, updates, paced=args.pace_learning)
        last_progress = None
        changed_at = time.perf_counter()

        def progress(force=False):
            nonlocal last_progress, changed_at
            now = time.perf_counter()
            counts = state["completed"], trainer.stats["updates"], trainer.stats["commands"]
            if counts != last_progress:
                last_progress, changed_at = counts, now
            elif now - changed_at >= 180:
                raise TimeoutError(f"固定作业无进展，完成局数、更新、命令 {counts}，剩余信用 {trainer.credit}")
            if force or now - state["last_write"] >= 0.5:
                state["last_write"] = now
                atomic_json(
                    output / "monitor.json",
                    {
                        "time": now,
                        "assigned": state["assigned"],
                        "completed": state["completed"],
                        "live": state["assigned"] - state["completed"],
                        "capacity": capacity,
                        "backlog": args.tasks - state["assigned"],
                        "full_at": state["full_at"],
                    },
                )
            if state["completed"] == args.tasks and trainer.stats["updates"] >= updates:
                trainer.stop_requested = True

        class Stats(dict):
            def __missing__(self, key):
                return 0

            def __reduce__(self):
                # 检查点只保存普通统计字典，采样进度回调不落盘。
                return dict, (dict(self),)

            def update(self, *values, **keywords):
                super().update(*values, **keywords)
                progress()

        trainer.stats = Stats(trainer.stats)

        assigned_at, game_seconds = {}, []

        def game():
            if state["assigned"] == args.tasks:
                return None
            number = state["assigned"]
            assigned_at[number] = time.perf_counter()
            state["assigned"] += 1
            trainer.next_game = state["assigned"]
            if state["assigned"] == capacity:
                state["full_at"] = time.perf_counter()
            # 完成事件可能刚记录短暂空位；补满后立即发布真实供给状态。
            progress(
                state["assigned"] - state["completed"] == capacity
                or state["assigned"] == args.tasks
            )
            case = number % len(starts)
            assignment = {
                "id": number,
                "seed": 910001 + case,
                "learner": 1,
                "opponent": "self",
                "ply_limit": 0,
            }
            if matches:
                assignment.update(starts[case]["assignment"])
            elif history is not None and case % 5 == 0:
                assignment.update(opponent="history", version=history)
            return assignment

        finish_game = trainer.finish_game
        buffered = {}
        window = []

        def finished(data, environment=None):
            credit = trainer.credit
            finish_game(data, environment)
            now = time.perf_counter()
            game_id = data["metadata"]["game"]["id"]
            game_seconds.append(now - assigned_at.pop(game_id))
            buffered[game_id] = copy.deepcopy(data)
            # 即使提前自然结束，仍按任务预算释放信用，保持总更新数和冻结学习源不变。
            trainer.credit = credit + (args.commands if args.pace_learning else 0)
            state["completed"] += 1
            # 去掉一轮并发量的预热和收尾。只在协调线程记边界，不干预补局次序。
            if args.tasks >= 3 * capacity and state["completed"] in (capacity, args.tasks - capacity):
                window.append((
                    now, trainer.stats["commands"], len(feedback.service_ms),
                    trainer.stats["updates"], trainer.stats["supervised_samples"],
                ))
            progress(state["completed"] == args.tasks)

        trainer.game, trainer.finish_game = game, finished
        progress(True)
        if not args.capture:
            sampler = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "training.tests.bench_pipeline",
                    "--sample",
                    str(output),
                    "--sample-backend",
                    config.device,
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        started = time.perf_counter()
        try:
            trainer.run()
            elapsed = time.perf_counter() - started
            if trainer.stats["updates"] != updates:
                raise AssertionError("学习更新数量改变")
            if trainer.credit:
                raise AssertionError(f"固定作业剩余学习信用 {trainer.credit}")
            feedback.finish(args.tasks)
            signature = records(args.tasks, buffered, cases_count=len(starts), exact=bool(numerical))
            if matches:
                signature["matchups"] = [s["assignment"] for s in starts]
            signature["learning_rng"] = trainer.replay_rng.bit_generator.state
            signature["counts"] = {
                k: trainer.stats[k]
                for k in (
                    "commands",
                    "inference_roots",
                    "inference_values",
                    "updates",
                    "trained_samples",
                    "value_samples",
                    "soft_value_samples",
                )
            }
            (output / "signature.pkl").write_bytes(pickle.dumps(signature))
            if numerical:
                frozen = torch.load(
                    Path(directory) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                reference = dict(
                    signature=signature,
                    commands=commands,
                    game_rng=trainer.rng.bit_generator.state,
                    loss=trainer.stats["loss"],
                    **{
                        k: frozen[k]
                        for k in ("model", "optimizer", "torch_rng", "cuda_rng")
                    },
                )
                if args.save_numerics:
                    with Path(numerical).open("xb") as stream:
                        torch.save(reference, stream)
                else:
                    equal_tree(
                        reference,
                        torch.load(numerical, map_location="cpu", weights_only=False),
                        exact=True,
                    )
            result = {
                "profile_enabled": os.environ.get("HAOJIE_PROFILE") in ("1", "sample"),
                "trace_path": os.environ.get("HAOJIE_TRACE"),
                "config": asdict(config),
                "workers": config.workers,
                "games_per_worker": config.games_per_worker,
                "training_batch": config.batch,
                "pace_learning": args.pace_learning,
                "tasks": args.tasks,
                "seconds": elapsed,
                **trainer.stats,
                "backend": "native",
                "commands_per_second": trainer.stats["commands"] / elapsed,
                "requests_per_second": trainer.stats["inference_queue_requests"]
                / elapsed,
                "updates_per_second": updates / elapsed,
                "commands_per_lane_second": trainer.stats["commands"]
                / elapsed
                / capacity,
                "commands_per_active_game_second": trainer.stats["commands"]
                / sum(game_seconds),
                "batch_mean": trainer.stats["inference_queue_requests"]
                / max(1, trainer.stats["inference_batches"]),
                "source_steps": [s["source_step"] for s in starts],
                "matchups": signature.get("matchups"),
                "source_ply": [s["environment"]["state"]["ply"] for s in starts],
                "new_positions_per_second": trainer.stats["samples"] / elapsed,
                "collected_replay_bytes": sum(
                    game["bytes"] for game in buffered.values()
                ),
                "trained_samples_per_second": trainer.stats["trained_samples"]
                / elapsed,
                "supervised_per_second": trainer.stats["supervised_samples"] / elapsed,
                "natural_games_per_hour": trainer.stats["completed"] * 3600 / elapsed,
                "inference_service_ms": summarize(feedback.service_ms),
                "mean_queue_ms": trainer.stats.get("inference_queue_seconds", 0) * 1000
                / max(1, trainer.stats["inference_queue_requests"]),
            }
            if len(window) == 2:
                (t0, c0, b0, u0, s0), (t1, c1, b1, u1, s1) = window
                result["steady_selfplay"] = {
                    "seconds": t1 - t0,
                    "commands": c1 - c0,
                    "commands_per_second": (c1 - c0) / (t1 - t0),
                    "updates": u1 - u0,
                    "supervised_samples": s1 - s0,
                    "supervised_per_second": (s1 - s0) / (t1 - t0),
                    "batches": b1 - b0,
                    "inference_service_ms": summarize(feedback.service_ms[b0:b1]),
                }
            atomic_json(output / "result.json", result)
            if trainer.profile_log and trainer.profile_log.path.is_file():
                shutil.copyfile(trainer.profile_log.path, output / "profile.jsonl")
        finally:
            (output / "STOP-MONITOR").touch()
            if sampler is not None:
                if sampler.wait(timeout=15) and sys.exc_info()[0] is None:
                    raise RuntimeError("外部基准采样失败")


def summarize(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p90": values[int((len(values) - 1) * 0.9)],
        "max": max(values),
    }


def start_windows_gpu_memory():
    if os.name != "nt":
        return None
    command = (
        "Get-Counter -Counter '\\GPU Process Memory(*)\\Shared Usage',"
        "'\\GPU Process Memory(*)\\Dedicated Usage' "
        "-SampleInterval 1 -Continuous -ErrorAction Stop | ForEach-Object { "
        "ConvertTo-Json -InputObject @($_.CounterSamples | "
        "Select-Object InstanceName,Path,CookedValue) -Compress }"
    )
    return subprocess.Popen(
        ["pwsh.exe", "-NoProfile", "-Command", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def process_gpu_memory(counters, pids):
    if counters is None:
        return None
    selected = [
        row
        for row in counters
        if row["InstanceName"].startswith("pid_")
        and int(row["InstanceName"].split("_", 2)[1]) in pids
    ]
    result = {"instances": selected}
    for kind in ("shared", "dedicated"):
        values = [
            row["CookedValue"]
            for row in selected
            if row["Path"].lower().endswith(f"\\{kind} usage")
        ]
        # 无对应计数器保持未知，不能以零冒充已测量。
        result[f"{kind}_bytes"] = sum(values) if values else None
    return result


def sample(directory, backend):
    import psutil

    directory = Path(directory)
    output = queue.Queue()
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm,temperature.gpu,memory.used,memory.free",
        "--format=csv,noheader,nounits",
        "--loop-ms=500",
    ]
    process = None
    if backend == "cuda" and shutil.which(command[0]):
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def read_gpu():
        for line in process.stdout:
            try:
                output.put(
                    dict(
                        zip(
                            (
                                "active_percent",
                                "memory_active_percent",
                                "watts",
                                "sm_mhz",
                                "temperature",
                                "memory_used_mib",
                                "memory_free_mib",
                            ),
                            [
                                float(v) if v.strip() != "[N/A]" else None
                                for v in line.split(",")
                            ],
                        )
                    )
                )
            except ValueError:
                pass

    if process is not None:
        threading.Thread(target=read_gpu, daemon=True).start()
    memory_pending = os.name == "nt" and backend == "cuda"
    memory_process = None
    memory_output = queue.Queue()

    def read_gpu_memory():
        try:
            for line in memory_process.stdout:
                memory_output.put(json.loads(line))
        finally:
            memory_output.put(None)

    previous, rows, gpu, memory_counters = {}, [], None, None
    psutil.cpu_percent(percpu=True)
    try:
        while not (directory / "STOP-MONITOR").exists():
            at = time.perf_counter()
            while not output.empty():
                gpu = output.get()
            while not memory_output.empty():
                memory_counters = memory_output.get()
            state = read_json(directory / "monitor.json")
            if memory_pending and state["full_at"]:
                # 设备初始化后再枚举 PID。缺少 PowerShell 或性能计数器不应中断其他采样。
                memory_pending = False
                try:
                    memory_process = start_windows_gpu_memory()
                except OSError:
                    pass
                if memory_process is not None:
                    threading.Thread(target=read_gpu_memory, daemon=True).start()
            roles = [read_json(p) for p in (directory / "roles").glob("*.json")]
            processes = {}
            rss = 0
            for role in roles:
                pid = role["pid"]
                if pid not in processes:
                    try:
                        p = psutil.Process(pid)
                        times = p.cpu_times()
                        rss += p.memory_info().rss
                        processes[pid] = (
                            times.user + times.system,
                            {t.id: t.user_time + t.system_time for t in p.threads()},
                        )
                    except psutil.Error:
                        continue
            current = {}
            for pid, (total, threads) in processes.items():
                if pid in previous:
                    old_at, old_total, old_threads = previous[pid]
                    dt = at - old_at
                    current[pid] = {
                        "process": (total - old_total) / dt,
                        "threads": {
                            tid: (value - old_threads[tid]) / dt
                            for tid, value in threads.items()
                            if tid in old_threads
                        },
                    }
                previous[pid] = at, total, threads
            thread_cores = {
                r["name"]: current[r["pid"]]["threads"].get(r["tid"], 0)
                for r in roles
                if r["pid"] in current
            }
            steady = bool(
                state["full_at"]
                and at >= state["full_at"] + 5
                and state["live"] == state["capacity"]
                and state["backlog"] > 0
            )
            rows.append(
                {
                    "time": at,
                    "steady": steady,
                    "state": state,
                    "gpu": gpu,
                    "rss_mib": rss / 1024**2 if processes else None,
                    "windows_gpu_memory": process_gpu_memory(
                        memory_counters, {r["pid"] for r in roles}
                    ),
                    "thread_cores": thread_cores,
                    "process_cores": {
                        str(pid): value["process"] for pid, value in current.items()
                    },
                    "system_cpu_percent": psutil.cpu_percent(percpu=True),
                }
            )
            time.sleep(max(0, 0.5 - (time.perf_counter() - at)))
    finally:
        if process is not None:
            process.terminate()
            process.wait(timeout=5)
        if memory_process is not None:
            if memory_process.poll() is None:
                memory_process.terminate()
            memory_process.wait(timeout=5)
    active = [r for r in rows if r["steady"]]
    names = {name for r in active for name in r["thread_cores"]}
    report = {
        "samples": rows,
        "backend": backend,
        "rss_mib": summarize([r["rss_mib"] for r in rows]),
        "steady_samples": len(active),
        "steady_seconds": len(active) * 0.5,
        "whole_run_gpu_percent": summarize(
            [r["gpu"]["active_percent"] for r in rows if r["gpu"]]
        ),
        "minimum_free_mib": min(
            (
                r["gpu"]["memory_free_mib"]
                for r in rows
                if r["gpu"] and r["gpu"].get("memory_free_mib") is not None
            ),
            default=None,
        ),
        "cpu_threads": {
            name: summarize([r["thread_cores"].get(name) for r in active])
            for name in names
        },
        "gpu": {
            name: summarize([r["gpu"].get(name) for r in active if r["gpu"]])
            for name in (
                "active_percent",
                "memory_active_percent",
                "watts",
                "sm_mhz",
                "temperature",
                "memory_used_mib",
                "memory_free_mib",
            )
        },
        "windows_gpu_memory": {
            scope: {
                "sample_count": sum(
                    (r["windows_gpu_memory"] or {}).get("shared_bytes") is not None
                    for r in samples
                ),
                **{
                    name: summarize(
                        [(r["windows_gpu_memory"] or {}).get(name) for r in samples]
                    )
                    for name in ("shared_bytes", "dedicated_bytes")
                },
            }
            for scope, samples in (("steady", active), ("whole_run", rows))
        },
    }
    atomic_json(directory / "utilization.json", report)


def main():
    devices = ("cpu", "cuda")

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", choices=devices, help="覆盖基准使用的设备，保留检查点原件")
    parser.add_argument("--output", default="artifacts/training-benchmark")
    parser.add_argument("--tasks", type=int, default=256)
    parser.add_argument("--commands", type=int, default=8)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games-per-worker", type=int)
    parser.add_argument("--inference-batch", type=int, default=64)
    parser.add_argument("--simulations", type=int)
    parser.add_argument(
        "--prepare-midgame", metavar="FILE", help="从真实中盘准备固定局面与学习批来源"
    )
    parser.add_argument(
        "--saved-opponents", action="store_true",
        help="准备中盘时保留至多 64 局的真实学习席和历史版本，仍固定发布版与学习源",
    )
    parser.add_argument(
        "--midgame", metavar="FILE", help="使用已准备的相同中盘局面与学习数据"
    )
    numerics = parser.add_mutually_exclusive_group()
    numerics.add_argument(
        "--save-numerics",
        metavar="FILE",
        help="确定性运行并保存命令、监督与完整学习状态",
    )
    numerics.add_argument(
        "--compare-numerics",
        metavar="FILE",
        help="逐项核对确定性基准的命令、监督和学习状态",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--pace-learning", action="store_true",
        help="每完成一局按固定命令预算释放学习信用，默认在开局前预付全部信用",
    )
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-workers", type=int, nargs=2, metavar=("A", "B"))
    comparison.add_argument("--compare-profile", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feedback")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--sample")
    parser.add_argument("--sample-backend", choices=devices, default="cuda")
    args = parser.parse_args()
    if args.saved_opponents and not args.prepare_midgame:
        parser.error("--saved-opponents 只在 --prepare-midgame 时使用")
    if (args.save_numerics or args.compare_numerics) and not (
        args.execute and args.feedback and args.midgame
    ):
        parser.error("数值对照需要 --execute、--feedback 与 --midgame")
    if args.prepare_midgame:
        import torch

        if not args.checkpoint:
            parser.error("--prepare-midgame 需要指定 --checkpoint")
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if args.commands < 1 or (args.simulations is not None and args.simulations < 1):
            parser.error("中盘来源命令和模拟次数须为正")
        starts, replay = starting_positions(
            saved, midgame=True, commands=args.commands, simulations=args.simulations or 4,
            device=args.device, saved_opponents=args.saved_opponents
        )
        with Path(args.prepare_midgame).open("xb") as stream:
            pickle.dump(dict(starts=starts, replay=replay), stream)
        return
    if args.sample:
        sample(args.sample, args.sample_backend)
        return
    if args.compare_profile:
        args.workers, args.batch = 8, 16
        if not args.feedback:
            parser.error("--compare-profile requires frozen --feedback")
    if args.trials is None:
        args.trials = 2 if args.compare_profile else 3
    if args.compare_profile and args.trials != 2:
        parser.error("--compare-profile uses two OFF/ON pairs")
    workers = args.compare_workers or [args.workers]
    if any(
        n is not None and n < 1
        for n in (
            args.games_per_worker,
            args.simulations,
            args.inference_batch,
            args.tasks,
            args.commands,
        )
    ):
        parser.error("并行局数、模拟数、推理上限和固定工作量须为正")
    if any(
        value < 1 or (args.games_per_worker is None and 64 % value) for value in workers
    ):
        parser.error("线程数须为正，未指定每线程局数时须能整除 64")
    if args.compare_workers and workers[0] == workers[1]:
        parser.error("--compare-workers requires two different counts")
    if args.batch < 1 or args.tasks * args.commands % args.batch:
        parser.error("--batch must divide the fixed training sample count")
    if args.feedback and not args.capture and not Path(args.feedback).is_file():
        parser.error("--feedback must name an existing frozen feedback file")
    if args.execute:
        execute(args)
        return
    if not args.checkpoint:
        parser.error("--checkpoint is required")
    if args.tasks < 128 or args.tasks % 16:
        parser.error("--tasks must be a multiple of 16 and at least 128")
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    feedback = Path(args.feedback).resolve() if args.feedback else root / "feedback.pkl"
    reference = None

    def invoke(workers, target, profile=False, capture=False):
        command = [
            sys.executable,
            "-B",
            "-m",
            "training.tests.bench_pipeline",
            "--execute",
            "--checkpoint",
            str(Path(args.checkpoint).resolve()),
            "--output",
            str(target),
            "--feedback",
            str(feedback),
            "--tasks",
            str(64 if capture else args.tasks),
            "--commands",
            str(args.commands),
            "--workers",
            str(workers),
            "--batch",
            str(args.batch),
        ]
        if capture:
            command.append("--capture")
        if args.pace_learning:
            command.append("--pace-learning")
        for key in ("midgame", "games_per_worker", "simulations", "inference_batch", "device"):
            if (value := getattr(args, key)) is not None:
                command.extend(["--" + key.replace("_", "-"), str(value)])
        environment = {**os.environ, "HAOJIE_PROFILE": str(int(profile))}
        environment.pop("HAOJIE_TRACE", None)
        with (root / (target.name + ".log")).open("w", encoding="utf-8") as stream:
            subprocess.run(command, stdout=stream, env=environment, check=True)
        return json.loads((target / "result.json").read_text(encoding="utf-8"))

    if args.compare_profile:
        variants = [
            ("profile-off", 8, False),
            ("profile-on", 8, True),
        ]
    elif args.compare_workers:
        variants = [(f"native-{n}", n, False) for n in args.compare_workers]
    else:
        variants = [("native", args.workers, False)]
    if not args.feedback:
        _, workers, profile = variants[0]
        captured = invoke(workers, root / "capture", profile, capture=True)
        print(json.dumps({"event": "captured", **captured}), flush=True)
    else:
        print(
            json.dumps({"event": "reused_feedback", "path": str(feedback)}), flush=True
        )
    for trial in range(args.trials):
        ordered = variants if trial % 2 == 0 else list(reversed(variants))
        for label, workers, profile in ordered:
            target = root / f"{trial}-{label}"
            result = invoke(workers, target, profile)
            signature = pickle.loads((target / "signature.pkl").read_bytes())
            if reference is None:
                reference = signature
            else:
                equal_tree(signature, reference)
            utilization = json.loads(
                (target / "utilization.json").read_text(encoding="utf-8")
            )
            utilization.pop("samples")
            report = {"trial": trial, **result, "utilization": utilization}
            with (root / "results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report) + "\n")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
