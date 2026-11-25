"""单进程运行时：GPU 主线程、一个协调/I/O 线程、固定归属的 Rust 线程池。"""

import copy
import json
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import torch

from ..native_pool import NativePool
from ..profiling import Profile, TraceWindow
from .gpu import Executor, Local, InferenceWaves
from .evaluation import EvaluationSchedule, HistoryEvaluationSchedule, SharedRounds
from .storage import GameBuffer, atomic_json, clean_storage
from .targets import finish_trajectory


class Coordinator:
    def __init__(self, trainer, pool, started):
        self.trainer, self.pool, self.started = trainer, pool, started
        self.initial = copy.deepcopy(trainer.stats)
        self.active, self.writers = {}, {}
        saved = trainer.saved_workers or {}
        ordered = sorted(
            (
                (lane["lane"], worker, lane)
                for worker, lanes in saved.items()
                if worker >= 0
                for lane in lanes
            ),
            key=lambda row: row[:2],
        )
        self.pending = deque([row[2] for row in ordered] + saved.get(-1, []))
        self.lane_order = [
            worker * trainer.config.games_per_worker + slot
            for slot in range(trainer.config.games_per_worker)
            for worker in range(trainer.config.workers)
        ]
        self.finished = threading.Event()
        self.error = None
        self.thread_id = None
        self.profile = Profile()
        self.local = Local(pool)
        self.checkpoint_writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haojie-checkpoint"
        )
        self.checkpoint_future = None
        self.trajectory_worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haojie-terminal"
        )
        self.terminals = deque()
        self.rounds = SharedRounds(self.local)
        self.evaluation = EvaluationSchedule(
            trainer.directory, trainer.config, self.rounds
        )
        self.history_evaluation = HistoryEvaluationSchedule(
            trainer.directory, trainer.config, self.rounds
        )
        self.archived_versions = {e["version"] for e in trainer.pool.entries}

    def evaluate_archives(self):
        entries = self.trainer.pool.entries
        for index, entry in enumerate(entries):
            if entry["version"] not in self.archived_versions:
                self.history_evaluation.enqueue(entries[: index + 1])
                self.archived_versions.add(entry["version"])
        self.history_evaluation.tick()

    def assign(self, lane, game, restored=None):
        with self.profile.stage("coordinator.assign"):
            self.active[lane] = game
            self.writers[lane] = GameBuffer(
                game,
                restored["buffer"] if restored else None,
                comparison=self.trainer.config.comparison,
            )
            self.pool.assign(lane, game, restored or self.trainer.start_snapshot(game))

    def fill(self, lane):
        restored = self.pending.popleft() if self.pending else None
        game = restored["game"] if restored else self.trainer.game()
        if game is not None:
            self.assign(lane, game, restored)

    def complete_learning(self, block=False):
        self.local.collect(block)
        trainer, config = self.trainer, self.trainer.config
        while self.local.completed:
            result = self.local.completed.popleft()
            trainer.stats.update(result["stats"])
            trainer.credit = max(0, trainer.credit - result["samples"])
            publish = trainer.stats["updates"] % config.publish_updates == 0
            if trainer.phase == "imitation":
                trainer.imitation_updates += 1
                if trainer.imitation_updates >= config.warmup_updates:
                    trainer.phase = "self"
                    trainer.credit = 0
                    publish = True
            if publish:
                trainer.publish()

    def consume(self, records):
        trainer, config = self.trainer, self.trainer.config
        # take_records 已复制所有数组，工作线程可以继续，终局 lane 仍由协调器负责再分配。
        self.pool.ack_records([r["lane"] for r in records])
        for record in records:
            lane = record["lane"]
            writer = self.writers[lane]
            comparison = record.get("comparison")
            if (
                comparison
                and "root_value" in comparison
                and comparison["board_turn"]
                and not comparison["saw_root_terminal"]
                and writer.game["opponent"] == "self"
                and not (config.audit_openings and record["done"])
            ):
                # 每阶段第一道普通根先记预测，游戏结束后才结算；行为值直接复用已有神经前向。
                ply = comparison["ply"]
                stage = "early" if ply <= 10 else "middle" if ply <= 40 else "late"
                forecasts = writer.data.setdefault("forecasts", {})
                marks = [(forecasts, stage)]
                board = hasattr(trainer.model, "board_value")
                if board and 25 <= ply <= 40 and "start_id" not in writer.game:
                    checks = writer.data.setdefault("middle_checks", {})
                    marks.append((checks, "ply25" if ply < 35 else "ply35"))
                for collection, name in marks:
                    if name in collection:
                        continue
                    position = collection[name] = dict(
                        ply=ply,
                        step=writer.metadata["steps"],
                        actor=comparison["actor"],
                        version=comparison["version"],
                        probability=(1 + comparison["root_value"]) / 2,
                    )
                    if (
                        trainer.forecast_models or board
                    ) and "start_id" not in writer.game:
                        position["references"] = trainer.reference_forecast(
                            writer, record, position
                        )
                    if config.audit_openings and "start_id" not in writer.game:
                        trainer.audit_prediction(writer.game, name, position)
                if config.confirm_reversals or config.turn_pairs:
                    trainer.audit_confirmation(comparison, writer)
            if comparison and record.get("sample"):
                trainer.record_comparison(record, writer)
            anchor = writer.data.pop("next_anchor", None)
            if (
                anchor
                and record.get("sample")
                and record["sample"]["decisions"]
                and len(trainer.anchors) < 128
            ):
                trainer.anchors.append(
                    {"environment": anchor, "command": record["command"]}
                )
            if "start_environment" in record:
                if writer.game.get("holdout"):
                    writer.data.setdefault("value_positions", []).append(
                        record["start_environment"]
                    )
                else:
                    key = f"{writer.game['id']}/{record['steps']}"
                    writer.data["last_value_position"] = record["start_environment"]
                    trainer.starts[key] = {
                        "environment": record["start_environment"],
                        "metrics": record["info"]["metrics"],
                    }
                    if writer.game["opponent"] == "demo":
                        writer.data["next_anchor"] = record["start_environment"]
                    if len(trainer.starts) > 96:
                        del trainer.starts[next(iter(trainer.starts))]
            if "value_environment" in record:
                writer.data["last_value_position"] = record["value_environment"]
            milestones = (
                (64, 256, 768, 1536, 3072, 6144)
                if config.value_game_budget
                else (64, 256)
            )
            if (
                record["steps"] in milestones
                and writer.game["opponent"] == "self"
                and not writer.game.get("holdout")
                and ("start_environment" in record or "value_environment" in record)
            ):
                writer.data.setdefault("value_prefixes", {})[str(record["steps"])] = (
                    writer.data["last_value_position"]
                )
            if (
                writer.game["id"] != record["game"]["id"]
                or record["steps"] != writer.metadata["steps"] + 1
            ):
                raise RuntimeError("原生正式命令顺序与记录不一致")
            sample = record.get("sample")
            if sample:
                writer.sample(
                    sample["bundle"],
                    sample["decisions"],
                    sample["actor"],
                    sample["ply"],
                    sample["version"],
                    sample["teacher_prefixes"],
                    keep_value=comparison is not None and not config.value_game_budget,
                )
                if sample["teacher_prefixes"]:
                    trainer.stats["teacher_labeled_positions"] += 1
            info, command = record["info"], record["command"]
            writer.transition(info, command)
            trainer.stats["commands"] += 1
            if record.get("repetition_explored"):
                trainer.stats["repetition_explored"] = (
                    trainer.stats.get("repetition_explored", 0) + 1
                )
            if "trajectory" in record:
                writer.data.setdefault("trajectory_steps", []).append(
                    (record["steps"] - 1, record["trajectory"])
                )
                trainer.stats["trajectory_choices"] = (
                    trainer.stats.get("trajectory_choices", 0) + 1
                )
            done = record["done"]
            if done and info["winner"] is None:
                writer.metadata["status"] = "truncated"
                writer.metadata["truncation"] = record["truncation"]
            if done:
                marks = writer.data.pop("trajectory_steps", [])
                future = None
                if marks and info["winner"] is not None:
                    # 回放池可能正引用已有片段。工作线程只拥有本次待提交样本和独立的输出片段。
                    partial = GameBuffer(writer.game, comparison=writer.comparison)
                    partial.samples, writer.samples = writer.samples, []
                    partial.data.update(
                        commands=writer.data["commands"], trajectory_steps=marks
                    )
                    partial.metadata["steps"] = writer.metadata["steps"]
                    future = self.trajectory_worker.submit(
                        self.settle, partial, info["winner"]
                    )
                self.terminals.append(
                    (
                        lane,
                        future,
                        {
                            "type": "done",
                            "game": record["game"],
                            "winner": info["winner"],
                            "steps": writer.metadata["steps"],
                            "ply": info["ply"],
                            "data": writer.data,
                            "environment": record.get("environment"),
                            "actor": info["actor"],
                            "metrics": info["metrics"],
                            "truncation": record.get("truncation"),
                        },
                    )
                )
            elif writer.metadata["steps"] % config.chunk_commands == 0:
                trainer.event({"type": "data", "data": writer.flush()})
        self.finish_terminals()

    @staticmethod
    def settle(partial, winner):
        count = finish_trajectory(partial, winner)
        return count, partial.flush()

    def finish_terminals(self, block=False):
        ended = []
        while self.terminals:
            lane, future, event = self.terminals[0]
            if future is not None and not block and not future.done():
                break
            writer = self.writers[lane]
            if future is not None:
                count, extra = future.result()
                writer.data["chunks"].extend(extra["chunks"])
                writer.data["bytes"] += extra["bytes"]
                writer.data["terminal_policy"] = extra["terminal_policy"]
                for field in ("samples", "policy_samples"):
                    if field in extra["metadata"]:
                        writer.metadata[field] = (
                            writer.metadata.get(field, 0) + extra["metadata"][field]
                        )
                self.trainer.stats["terminal_policy_positions"] = (
                    self.trainer.stats.get("terminal_policy_positions", 0) + count
                )
            self.trainer.event({"type": "data", "data": writer.flush()})
            self.trainer.event(event)
            self.terminals.popleft()
            ended.append(lane)
            del self.active[lane]
            del self.writers[lane]
        if ended:
            with self.profile.stage("coordinator.gpu_control_wait"):
                self.local.call("release", lanes=ended)

    def native_stats(self):
        status = self.pool.status()
        if status.get("error"):
            raise RuntimeError(status["error"])
        self.trainer.stats["runtime_threads"] = {
            "gpu": self.gpu_thread_id,
            "coordinator": self.thread_id,
            "workers": status.get("threads", []),
        }
        self.trainer.stats.update(
            active_games=len(self.active), queued_games=len(self.pending)
        )
        if "queue_seconds" in status:
            self.trainer.stats["inference_queue_seconds"] = (
                self.initial.get("inference_queue_seconds", 0.0)
                + status["queue_seconds"]
            )
        if self.profile.enabled:
            self.trainer.stats["profile_native"] = status.get("profile")
            self.trainer.stats["profile_coordinator"] = self.profile.report()
        return status

    def finish_checkpoint(self, block=False):
        future = self.checkpoint_future
        if future is not None and (block or future.done()):
            seconds, history = future.result()
            self.checkpoint_future = None
            self.trainer.stats["checkpoint_write_seconds"] = seconds
            # 后台写入期间可能新增历史模型；同时保留最新恢复点和运行中引用。
            history.update(e["version"] for e in self.trainer.pool.entries)
            clean_storage(self.trainer.directory, history)

    def save(self, background=False):
        self.finish_checkpoint(block=True)
        started = time.perf_counter()
        self.pool.pause()
        self.complete_learning(block=True)
        while True:
            self.local.call("drain")
            records = self.pool.take_records()
            if records:
                self.consume(records)
            if self.pool.barrier()["ready"]:
                break
        self.finish_terminals(block=True)
        snapshots = {i: [] for i in range(self.trainer.config.workers)}
        for value in self.pool.snapshot():
            lane = value["lane"]
            writer = self.writers[lane]
            value["buffer"] = writer.flush()
            value["lane"] = lane % self.trainer.config.games_per_worker
            snapshots[lane // self.trainer.config.games_per_worker].append(value)
        if self.pending:
            snapshots[-1] = list(self.pending)
        state = self.local.call("snapshot")
        trainer = self.trainer
        trainer.stats.update(state["stats"])
        self.native_stats()
        if background:
            self.pool.resume()
        pause_seconds = time.perf_counter() - started
        trainer.model.load_state_dict(state["model"])
        trainer.restore_optimizer(state["optimizer"])
        trainer.remote_torch_rng = state["torch_rng"]
        trainer.remote_cuda_rng = state["cuda_rng"]
        payload = trainer.checkpoint_snapshot(snapshots, state["weights"], frozen=state)
        trainer.stats["checkpoint_pause_seconds"] = pause_seconds
        payload["stats"]["checkpoint_pause_seconds"] = pause_seconds
        self.checkpoint_future = self.checkpoint_writer.submit(
            trainer.write_checkpoint, payload
        )
        if not background:
            self.finish_checkpoint(block=True)

    def run(self):
        trainer, config = self.trainer, self.trainer.config
        self.thread_id = threading.get_native_id()
        last_status = last_save = time.perf_counter()
        try:
            for lane in self.lane_order:
                self.fill(lane)
            # 缓冲已转交在途局；恢复点不再额外延长旧回放的内存生命周期。
            trainer.saved_workers = None
            print(
                json.dumps(
                    {
                        "event": "started",
                        "directory": str(trainer.directory),
                        "config": asdict(config),
                        "runtime": "native-thread-pool",
                        **trainer.model.description(),
                    },
                ),
                flush=True,
            )
            while True:
                self.finish_terminals()
                self.finish_checkpoint()
                self.complete_learning()
                self.evaluate_archives()
                now = time.perf_counter()
                stopped = (
                    trainer.stop_requested
                    or (config.seconds and now - self.started >= config.seconds)
                    or (
                        config.games
                        and trainer.stats["completed"] - self.initial["completed"]
                        >= config.games
                    )
                    or (
                        config.updates
                        and trainer.stats["updates"] - self.initial["updates"]
                        >= config.updates
                    )
                    or (trainer.directory / "STOP").exists()
                )
                periodic = (
                    config.save_seconds
                    and self.checkpoint_future is None
                    and now - last_save >= config.save_seconds
                )
                if stopped or periodic:
                    with self.profile.stage("coordinator.checkpoint"):
                        self.save(background=not stopped)
                    if stopped:
                        break
                    last_save = time.perf_counter()
                if trainer.phase == "self":
                    self.evaluation.tick(self.local)
                for lane in self.lane_order:
                    if lane not in self.active:
                        self.fill(lane)
                if not self.local.learning and (
                    trainer.phase == "imitation"
                    or (trainer.phase == "self" and trainer.credit >= config.batch)
                ):
                    with self.profile.stage("coordinator.replay_batch"):
                        batch = trainer.training_batch()
                    if batch:
                        self.local.learn(batch)
                with self.profile.stage("coordinator.receive_records"):
                    records = self.pool.take_records(wait_ms=100)
                if records:
                    with self.profile.stage("coordinator.record_io"):
                        self.consume(records)
                if now - last_status >= 5:
                    trainer.stats.update(self.local.call("stats"))
                    self.native_stats()
                    trainer.status("running", self.started, self.initial)
                    last_status = now
            if self.profile.enabled:
                trainer.stats["profile_coordinator"] = self.profile.report()
            trainer.status("saved", self.started, self.initial)
        except BaseException as error:
            self.error = error
            trainer.stop_requested = True
            trainer.status("failed", self.started, self.initial, error=str(error))
            # 故障时不以缺失原生状态的快照覆盖上一次完整检查点。
            atomic_json(
                trainer.directory / "failed-native.json", {"error": repr(error)}
            )
        finally:
            try:
                self.evaluate_archives()
                self.history_evaluation.close()
                self.evaluation.close()
                self.rounds.close()
            except Exception as error:
                if self.error is None:
                    self.error = error
            finally:
                self.trajectory_worker.shutdown(wait=True)
                self.checkpoint_writer.shutdown(wait=True)
                self.finished.set()
                self.pool.wake()


def run(trainer):
    # 诊断只描述本次启动；恢复模型时不沿用上次运行的分段计数。
    for key in ("profile_gpu", "profile_native", "profile_coordinator"):
        trainer.stats.pop(key, None)
    started = time.perf_counter()
    initial = {
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "torch_rng": getattr(trainer, "remote_torch_rng", torch.get_rng_state()),
        "cuda_rng": getattr(trainer, "remote_cuda_rng", None),
        "stats": trainer.stats,
        "published": trainer.published,
        "history": [e["version"] for e in trainer.pool.entries],
        "weights": trainer.weights.snapshot(trainer.live_versions()),
        "pending_versions": dict(trainer.pending_versions),
    }
    executor = Executor(trainer.directory, trainer.config, initial)
    trainer.weights.states.clear()
    trainer.pending_versions.clear()
    del initial
    trace = TraceWindow(executor.profile, executor.device)
    pool = NativePool(
        trainer.config,
        record_window=2,
        lazy_value=bool(
            trainer.config.turn_pairs and hasattr(trainer.model, "board_value")
        ),
    )
    previous = signal.signal(
        signal.SIGINT, lambda *_: setattr(trainer, "stop_requested", True)
    )
    coordinator = Coordinator(trainer, pool, started)
    waves = InferenceWaves(executor, pool)
    coordinator.gpu_thread_id = threading.get_native_id()
    trainer.remote = coordinator.local
    thread = threading.Thread(target=coordinator.run, name="haojie-io")
    thread.start()
    try:
        while not coordinator.finished.is_set():
            trace.step(executor.stats)
            with executor.profile.stage("runtime.loop"):
                waves.step(1 if coordinator.local.updating is not None else 1000)
                with executor.profile.stage("runtime.control"):
                    coordinator.local.execute_one(executor, waves)
            trace.complete(executor.stats)
        if coordinator.error is not None:
            raise coordinator.error
        if executor.profile.enabled:
            trainer.stats["profile_gpu"] = executor.profile.report()
        return trainer.stats
    except BaseException as error:
        trainer.stop_requested = True
        coordinator.local.fail(error)
        pool.wake()
        raise
    finally:
        thread.join()
        pool.close()
        trace.close(executor.stats)
        trainer.weights = executor.weights
        del trainer.remote
        signal.signal(signal.SIGINT, previous)
