"""最终统一验收：正式运行时、同量连续作业、冻结反馈、外部 CPU/GPU 采样。"""

import argparse
import copy
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import pickle
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np
from training.tests.helpers import equal_tree


def policy_fixture(env, number, seed):
    from training.haojie.runtime.storage import GameBuffer

    info, bundle = env.encode()
    command = env.call("teacher-next", difficulty="easy")["command"]
    decisions = []
    for prefix, choice in env.call("trace", command=command):
        front, options = env.decode(0, prefix)
        if front["count"] > 1:
            target = np.zeros(front["count"], np.float32)
            target[choice] = 1
            decisions.append((options, target, 1.0))
    writer = GameBuffer(dict(id=number, seed=seed, opponent="self"), comparison=True)
    writer.sample(bundle, decisions, info["actor"], info["ply"], 0, keep_value=True)
    writer.transition(env.call("apply", command=command), command)
    return writer.flush()


def starting_positions(saved):
    from training.haojie.native import Environment

    positions = []
    if not saved.get("replay"):
        # 轻量恢复点保留真实在途局面。缺少的起点从固定种子实走，准备时间不计入吞吐。
        lanes = sorted(
            (
                lane
                for group in saved.get("workers", {}).values()
                for lane in group
                if not lane["environment"]["state"].get("winner")
            ),
            key=lambda lane: lane["game"]["id"],
        )
        games = []
        for i in range(16):
            seed = 910001 + i
            with Environment(seed) as env:
                step = 0
                if i < len(lanes):
                    lane = lanes[i]
                    env.call("restore", snapshot=lane["environment"])
                    seed, step = lane["game"]["seed"], lane["steps"]
                else:
                    for _ in range(8 + 2 * i):
                        command = env.call("teacher-next", difficulty="easy")["command"]
                        env.call("apply", command=command)
                        step += 1
                positions.append(
                    dict(
                        source_game=seed,
                        source_step=step,
                        environment=env.call("snapshot"),
                    )
                )
                games.append(policy_fixture(env, i, seed))
        if not any(len(c["policy_rows"]) for game in games for c in game["chunks"]):
            # 恰好全为强制命令时，给固定学习工作量补一个真实可选择的起手。
            with Environment(910001) as env:
                for _ in range(64):
                    game = policy_fixture(env, len(games), 910001)
                    if len(game["chunks"][0]["policy_rows"]):
                        games.append(game)
                        break
                else:
                    raise ValueError("基准起点未产生可学习的策略决策")
        return positions, games
    games = saved["replay"][:4]
    for game in games:
        meta = game["metadata"]
        boundaries = {
            int(meta["steps"] * fraction) for fraction in (0.25, 0.5, 0.75, 0.9)
        }
        with Environment(meta["game"]["seed"]) as env:
            step = 0
            for command in game["commands"]:
                result = env.call("apply", command=command)
                if result.get("rejected"):
                    raise RuntimeError(
                        f"基准源轨迹重放失败: {meta['game']['id']} {step}"
                    )
                step += 1
                if step in boundaries and result["winner"] is None:
                    positions.append(
                        {
                            "source_game": meta["game"]["id"],
                            "source_step": step,
                            "ply": result["ply"],
                            "environment": env.call("snapshot"),
                        }
                    )
    if len(positions) < 16 or not any(g["chunks"] for g in games):
        extra_positions, extra_games = starting_positions({**saved, "replay": []})
        positions.extend(extra_positions[: 16 - len(positions)])
        if not any(g["chunks"] for g in games):
            games = extra_games
    return positions, games


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            # Windows 读句柄短暂阻止替换；采样器读完即释放。
            if attempt == 19:
                raise
            time.sleep(0.001)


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
    write_json(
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
        "teacher": None,
        "steps": 0,
    }


class Feedback:
    def __init__(self, executor_class, record):
        self.record = record
        self.path = Path(os.environ["HAOJIE_BENCH_FEEDBACK"])
        self.values = {} if record else pickle.loads(self.path.read_bytes())
        self.positions = {}
        self.contexts = {}
        original = executor_class.infer

        def controlled(executor, jobs, *, slot=None, models=None):
            def apply_feedback(outputs):
                for i, (_, request, owner) in enumerate(jobs):
                    game, step = executor.bindings[owner][0]
                    cursor = self.positions.get((game, step), 0)
                    self.positions[game, step] = cursor + 1
                    key = game % 16, step, cursor
                    contexts = self.contexts.setdefault((game, step), {})
                    descriptor = (
                        request.op,
                        contexts.setdefault(request.context, len(contexts)),
                        tuple(
                            (
                                v.shape[:1] if request.op == "decode" else v.shape,
                                v.dtype.str,
                            )
                            for v in request.arrays
                        ),
                    )
                    if record and key not in self.values:
                        self.values[key] = (*descriptor, outputs[i].copy())
                    else:
                        if descriptor != self.values[key][:3]:
                            raise AssertionError(
                                f"冻结请求分岔: {key}: {descriptor[:2]} != {self.values[key][:2]}"
                            )
                        outputs[i] = self.values[key][3]
                return outputs

            if slot is None:
                return apply_feedback(original(executor, jobs))
            ready, finish = original(executor, jobs, slot=slot, models=models)
            return ready, lambda: apply_feedback(finish())

        self.infer = controlled

    def finish(self):
        if self.record:
            self.path.write_bytes(pickle.dumps(self.values))


def records(count, buffered):
    cases, traces = {}, {}
    for number in range(count):
        game = buffered[number]
        meta, trace, chunks = game["metadata"], game["commands"], game["chunks"]
        case = {
            "commands": trace,
            "winner": meta["winner"],
            "status": meta["status"],
            "timeline": meta["timeline"],
            "chunks": chunks,
        }
        if number % 16 in cases:
            equal_tree(case, cases[number % 16], f"repeated-case-{number}")
        else:
            cases[number % 16] = case
        traces[number] = trace
    return {"cases": cases, "traces": traces}


def comparable_signature(signature):
    """按实际送进网络的 BF16 数值以及无损候选索引比较新旧回放布局。"""
    import torch
    from training.haojie.model import ACTION_WIDTH

    def comparable_chunk(original):
        chunk = dict(original)
        for name in ("states", "records", "relations"):
            values = chunk[name]
            if values.dtype != np.uint16:
                chunk[name] = (
                    torch.from_numpy(values).bfloat16().view(torch.uint16).numpy()
                )
        if "option_values" in chunk:
            rows, spans = chunk["option_offsets"], chunk.pop("option_values")
            dense = np.zeros((rows[-1], ACTION_WIDTH), np.float32)
            for i, width in enumerate(chunk.pop("option_widths")):
                dense[rows[i] : rows[i + 1], :width] = chunk["options"][
                    spans[i] : spans[i + 1]
                ].reshape(-1, width)
            chunk["options"] = dense
        return chunk

    return {
        **signature,
        "cases": {
            i: {**case, "chunks": [comparable_chunk(c) for c in case["chunks"]]}
            for i, case in signature["cases"].items()
        },
    }


def execute(args):
    import torch
    from training.haojie.runtime.config import Config

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HAOJIE_BENCH_OUTPUT=str(output),
        HAOJIE_BENCH_FEEDBACK=str(Path(args.feedback).resolve()),
    )
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    original_config = Config.from_checkpoint(saved)
    starts, replay = starting_positions(saved)
    updates = args.tasks * args.commands // args.batch
    config = Config(
        recipe=original_config.recipe,
        value_game_budget=original_config.value_game_budget,
        freeze_board_value=original_config.freeze_board_value,
        workers=args.workers,
        games_per_worker=64 // args.workers,
        batch=args.batch,
        warmup_games=0,
        teacher_fraction=0,
        teacher_label_interval=16 if original_config.comparison else 0,
        reply_interval=0,
        history_fraction=0,
        max_commands=args.commands,
        sample_reuse=0,
        save_seconds=0,
        evaluation_seconds=0,
        history_evaluation_games=0,
        publish_updates=updates + 1,
    )
    state = {"assigned": 0, "completed": 0, "full_at": None, "last_write": 0.0}
    sampler = None
    feedback = None
    with tempfile.TemporaryDirectory(
        prefix="haojie-steady-workload-"
    ) as directory, ExitStack() as patches:
        from training.haojie.runtime.trainer import Trainer
        from training.haojie.runtime.storage import Replay
        from training.haojie.runtime import pipeline, gpu
        from training.haojie.native_pool import NativePool

        assign = NativePool.assign
        status = NativePool.status

        def seeded(self, lane, game, restored=None, **kwargs):
            return assign(self, lane, game, starting_lane(game, starts), **kwargs)

        def tracked_status(self):
            result = status(self)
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
        feedback = Feedback(gpu.Executor, args.capture)
        patches.enter_context(patch.object(gpu.Executor, "infer", feedback.infer))
        trainer = Trainer(directory, config, initial_weights=saved["model"])
        role("gpu")
        trainer.restore_optimizer(copy.deepcopy(saved["optimizer"]))
        trainer.publish()

        class FixedReplay(Replay):
            def add(self, path):
                pass

        trainer.replay = FixedReplay(games=replay)
        trainer.rng = np.random.default_rng(818031)
        trainer.credit = updates * config.batch

        def progress(force=False):
            now = time.perf_counter()
            if force or now - state["last_write"] >= 0.5:
                state["last_write"] = now
                write_json(
                    output / "monitor.json",
                    {
                        "time": now,
                        "assigned": state["assigned"],
                        "completed": state["completed"],
                        "live": state["assigned"] - state["completed"],
                        "backlog": args.tasks - state["assigned"],
                        "full_at": state["full_at"],
                    },
                )
            if state["completed"] == args.tasks and trainer.stats["updates"] >= updates:
                trainer.stop_requested = True

        class Stats(dict):
            def __reduce__(self):
                # 检查点只保存普通统计字典，采样进度回调不落盘。
                return dict, (dict(self),)

            def update(self, *values, **keywords):
                super().update(*values, **keywords)
                progress()

        trainer.stats = Stats(trainer.stats)

        def game():
            if state["assigned"] == args.tasks:
                return None
            number = state["assigned"]
            state["assigned"] += 1
            trainer.next_game = state["assigned"]
            if state["assigned"] == 64:
                state["full_at"] = time.perf_counter()
            # 完成事件可能刚记录短暂空位；补满后立即发布真实供给状态。
            progress(
                state["assigned"] - state["completed"] == 64
                or state["assigned"] == args.tasks
            )
            return {
                "id": number,
                "seed": 910001 + number % 16,
                "learner": 1,
                "opponent": "self",
                "difficulty": "easy",
                "ply_limit": 0,
            }

        old_event = trainer.event
        buffered = {}

        def event(message):
            credit = trainer.credit
            old_event(message)
            if message["type"] == "done":
                buffered[message["game"]["id"]] = copy.deepcopy(message["data"])
                # 基准的学习量固定，真实终局奖励仍通过冻结源回放进入学习。
                trainer.credit = credit
                state["completed"] += 1
                progress(state["completed"] == args.tasks)

        trainer.game, trainer.event = game, event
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
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        started = time.perf_counter()
        try:
            trainer.run()
            elapsed = time.perf_counter() - started
            if trainer.stats["updates"] != updates:
                raise AssertionError("学习更新数量改变")
            signature = records(args.tasks, buffered)
            signature["learning_rng"] = trainer.rng.bit_generator.state
            signature["counts"] = {
                k: trainer.stats[k]
                for k in (
                    "commands",
                    "inference_roots",
                    "inference_decodes",
                    "updates",
                    "trained_samples",
                    "value_samples",
                    "soft_value_samples",
                )
            }
            (output / "signature.pkl").write_bytes(pickle.dumps(signature))
            result = {
                "backend": "native",
                "profile_enabled": os.environ.get("HAOJIE_PROFILE", "0") == "1",
                "trace_path": os.environ.get("HAOJIE_TRACE"),
                "config": asdict(config),
                "workers": config.workers,
                "games_per_worker": config.games_per_worker,
                "training_batch": config.batch,
                "tasks": args.tasks,
                "seconds": elapsed,
                **trainer.stats,
                "commands_per_second": trainer.stats["commands"] / elapsed,
                "new_positions_per_second": trainer.stats["samples"] / elapsed,
                "collected_replay_bytes": sum(
                    game["bytes"] for game in buffered.values()
                ),
                "trained_samples_per_second": trainer.stats["trained_samples"]
                / elapsed,
            }
            write_json(output / "result.json", result)
        finally:
            (output / "STOP-MONITOR").touch()
            if sampler is not None:
                sampler.wait(timeout=15)
            if feedback is not None:
                feedback.finish()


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


def sample(directory):
    import psutil

    directory = Path(directory)
    output = queue.Queue()
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm,temperature.gpu,memory.used,memory.free",
        "--format=csv,noheader,nounits",
        "--loop-ms=500",
    ]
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

    reader = threading.Thread(target=read_gpu, daemon=True)
    reader.start()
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
            if os.name == "nt" and state["full_at"] and memory_process is None:
                # CUDA 初始化后才枚举计数器，避免遗漏新出现的训练 PID 实例。
                memory_process = start_windows_gpu_memory()
                threading.Thread(target=read_gpu_memory, daemon=True).start()
            roles = [read_json(p) for p in (directory / "roles").glob("*.json")]
            processes = {}
            for role in roles:
                pid = role["pid"]
                if pid not in processes:
                    try:
                        p = psutil.Process(pid)
                        times = p.cpu_times()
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
                and state["live"] == 64
                and state["backlog"] > 0
            )
            rows.append(
                {
                    "time": at,
                    "steady": steady,
                    "state": state,
                    "gpu": gpu,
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
        process.terminate()
        process.wait(timeout=5)
        if memory_process is not None:
            if memory_process.poll() is None:
                memory_process.terminate()
            memory_process.wait(timeout=5)
    active = [r for r in rows if r["steady"] and r["gpu"] is not None]
    names = {name for r in active for name in r["thread_cores"]}
    report = {
        "samples": rows,
        "steady_samples": len(active),
        "steady_seconds": len(active) * 0.5,
        "cpu_threads": {
            name: summarize([r["thread_cores"].get(name) for r in active])
            for name in names
        },
        "gpu": {
            name: summarize([r["gpu"][name] for r in active])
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
    write_json(directory / "utilization.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="artifacts/training-benchmark")
    parser.add_argument("--tasks", type=int, default=256)
    parser.add_argument("--commands", type=int, default=8)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-workers", type=int, nargs=2, metavar=("A", "B"))
    comparison.add_argument("--compare-profile", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feedback")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--sample")
    args = parser.parse_args()
    if args.sample:
        sample(args.sample)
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
    if any(value < 1 or 64 % value for value in workers):
        parser.error("workers must be positive divisors of 64")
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
            signature = comparable_signature(
                pickle.loads((target / "signature.pkl").read_bytes())
            )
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
