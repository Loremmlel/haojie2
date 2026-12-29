"""单进程运行时，推理、CUDA 学习、协调与原生对局分线程推进。"""

import copy
import json
import os
import signal
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from queue import Empty, SimpleQueue

from ..native_pool import NativePool
from ..profiling import Profile, TraceWindow
from .gpu import Executor, Local, InferenceWaves
from .evaluation import EvaluationSchedule, HistoryEvaluationSchedule, SharedRounds
from .storage import GameBuffer, atomic_json
from .memory_guard import FINISHING, LOADING, SAVING, TRAINING, cuda_fault, cuda_illegal_access, sample
from .config import HOT_FIELDS, SEARCH_FIELDS, SEARCH_VERSION, TRAINING_VERSION
from .trainer import DEFAULT_STEP_LIMIT
from .profile_log import ProfileLog


def record_limit(config, credit):
    # 学习回执到达前仍含在途批的额度。再积一批时，缩短两次检查回执之间的记录处理。
    if credit < 2 * config.batch:
        return 64
    return min(64, max(1, int(config.batch / max(1, config.sample_reuse))))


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
        self.hot = SimpleQueue()
        self.error = None
        self.error_lock = threading.Lock()
        self.cuda_exit_error = None
        self.gpu_failure = None
        self.thread_id = None
        self.profile = Profile()
        if self.profile.enabled:
            trainer.profile_log = ProfileLog(trainer.directory, self.initial)
        self.local = Local(pool, getattr(trainer.memory_guard, "progress", None))
        self.progress = self.local.progress
        self.checkpoint_writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haojie-checkpoint"
        )
        self.checkpoint_future = None
        self.rounds = SharedRounds(self.local, trainer.config)
        self.load_window = deque([(started, {}, 0., 0)])
        self.evaluation = EvaluationSchedule(
            trainer.directory, trainer.config, self.rounds
        )
        self.history_evaluation = HistoryEvaluationSchedule(
            trainer.directory, trainer.config, self.rounds
        )
        self.archived_versions = {e["version"] for e in trainer.pool.entries}

    def remember_error(self, error):
        # 取消搜索和唤醒等待者均可能在另一线程触发异常。先记首错，锁外再唤醒。
        with self.error_lock:
            if self.cuda_exit_error is None and cuda_illegal_access(error):
                self.cuda_exit_error = error
            if self.error is not None:
                return self.error
            self.error = error
            progress = self.progress
            progress.cuda_error = bool(progress.cuda and progress.phase != FINISHING and cuda_fault(error))
        if self.trainer.memory_guard:
            self.trainer.memory_guard.failed.set()
        return error

    def finish_step(self, operation, *args):
        # 单项收尾失败仍须通知其他线程并释放其余资源。正常退出时的第一个错误照常抛出。
        try:
            operation(*args)
        except BaseException as error:
            first = self.remember_error(error)
            if error is not first and error is not self.cuda_exit_error:
                first.add_note(f"收尾时另有异常 {error!r}")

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
            )
            opening = None
            if restored is None and game.get("course"):
                opening, metrics = self.trainer.course_opening()
                self.writers[lane].metadata["initial_metrics"] = metrics
                if game["ply_limit"]:
                    game["ply_limit"] = int(opening["ply"]) + min(48, game["ply_limit"])
            elif restored is None and game.get("endgame"):
                pool = self.trainer.endgames
                entry = pool[int(self.trainer.rng.integers(len(pool)))]
                opening = entry["observation"]
                if game["ply_limit"]:
                    game["ply_limit"] = max(
                        game["ply_limit"], int(opening["ply"]) + 48
                    )
                self.writers[lane].metadata["initial_metrics"] = entry["metrics"]
            self.pool.assign(lane, game, restored, opening=opening)

    def fill(self, lane):
        restored = self.pending.popleft() if self.pending else None
        if restored:
            game = restored["game"]
        else:
            t = self.trainer
            quota = int(t.active_limit * t.course_fraction)
            # 给首批自产中盘预留少数槽，不必等待第一盘 300 血长局自然结束。
            count = sum(bool(g.get("course")) for g in self.active.values())
            course = count < quota and bool(t.course_starts)
            if (not course and count < quota and len(self.active) - count >= t.active_limit - quota
                    and (not t.config.max_ply or t.config.max_ply > 8)
                    and t.config.max_commands >= 64):
                return
            game = t.game(course=True) if course else t.game()
        if game is not None:
            self.assign(lane, game, restored)

    def maybe_publish(self):
        trainer, config = self.trainer, self.trainer.config
        if trainer.stats["updates"] - trainer.published < config.publish_updates:
            return
        # 限制同时在途的未归档临时版本数，避免多版本碎片化打碎拼批并触发 GPU 权重抖动。
        temp_limit = min(3, max(2, config.inference_model_limit // 2))
        if trainer.stats.get("live_temp_versions", 0) < temp_limit:
            trainer.publish()

    def complete_learning(self, block=False, *, report=None):
        # 同时至多一个学习批。版本、学习信用和课程资格一起由该批回执推进。
        result = self.local.collect(block)
        trainer = self.trainer
        if result is not None:
            trainer.stats.update(result["stats"])
            trainer.stats["learned_terminal_positions"] = trainer.replay.contributions["terminal"]["positions"]
            trainer.credit = max(0, trainer.credit - result["samples"])
        if report is not None:
            # 状态请求在同一设备队列排在学习之后，只补充观测数据。
            if report["updates"] != trainer.stats["updates"]:
                raise RuntimeError("设备状态与已确认的学习步数不一致")
            trainer.stats.update(report)
        if result is not None or report is not None:
            self.maybe_publish()
        if not self.local.learning:
            self.advance_curriculum()

    def advance_curriculum(self):
        trainer = self.trainer
        if (
            trainer.warmup_active
            and trainer.stats["completed"] >= trainer.config.warmup_games
            and trainer.stats.get("learned_terminal_positions", 0) >= trainer.config.warmup_positions
        ):
            self.pool.control("simulations", value=trainer.config.simulations)
            self.pool.control("step_limit", value=DEFAULT_STEP_LIMIT)
            trainer.warmup_active = False
            # 切入正式深搜时清零冷启动期积压的采样信用，避免旧浅展样本空转刷版。
            trainer.credit = 0.0
            if trainer.stats["updates"] > trainer.published:
                trainer.publish()
            elif trainer.published and not trainer.pool.entries:
                trainer.archive()

    def discard_blocked(self, record, writer):
        trainer = self.trainer
        stats = trainer.stats
        game = writer.game["id"]
        report = dict(
            record["blocked"], lane=record["lane"], game=game, steps=record["steps"],
            updates=stats["updates"], training_version=TRAINING_VERSION, search_version=SEARCH_VERSION,
        )
        filename = f"blocked-{game}-{time.time_ns()}.json"
        try:
            atomic_json(trainer.directory / filename, report)
        except OSError as error:
            filename = f"诊断写入失败，{error}"
        stats["blocked_games"] += 1
        stats["last_blocked"] = filename
        print(f"局 {game} 已隔离，{report['reason']}，{filename}", flush=True)
        trainer.replay.discard(writer.data)

    def consume(self, records):
        trainer, config = self.trainer, self.trainer.config
        # take_records 已复制所有数组，工作线程可以继续，终局 lane 仍由协调器负责再分配。
        self.pool.ack_records([r["lane"] for r in records])
        ended = []
        refresh = False
        for record in records:
            lane = record["lane"]
            writer = self.writers[lane]
            blocked = "blocked" in record
            if (
                writer.game["id"] != record["game"]["id"]
                or record["steps"] != writer.metadata["steps"] + (0 if blocked else 1)
            ):
                raise RuntimeError("原生正式命令顺序与记录不一致")
            if blocked:
                if not record["done"] or "command" in record or "sample" in record:
                    raise RuntimeError("空前缀报告不能包含正式命令或学习样本")
                self.discard_blocked(record, writer)
                ended.append(lane)
                continue
            sample = record.get("sample")
            trainer.value_monitor.observe(writer.metadata, record)
            kind = "warmup" if writer.game.get("warmup") else "slow" if record["slow"] else "fast"
            trainer.stats[kind + "_commands"] += 1
            if kind == "slow":
                trainer.stats["deep_commands" if record["deep"] else "local_commands"] += 1
            trainer.stats["root_encodes"] += record["encodes"]
            if kind != "warmup":
                tier = 2 if record["deep"] else int(record["slow"])
                trainer.search_costs.append((tier, record["cost"], record["critical"],
                                             record.get("opening_boost", False)))
                if tier == 2 and record["boundaries"] > 0:
                    trainer.stats["complete_deep"] += 1
                if (trainer.stats["slow_commands"] + trainer.stats["fast_commands"]) % 128 == 0:
                    refresh = True
            if "opening" in record:
                entry = dict(observation=record["opening"], metrics=record["info"]["metrics"])
                if writer.game.get("collect_endgame"):
                    recent = writer.metadata.setdefault("recent", [])
                    recent.append(entry)
                    del recent[:-16]
                if record.get("course_start") and trainer.course_fraction:
                    trainer.course_starts.append(entry)
                    del trainer.course_starts[:-64]
            if sample:
                # 分母只含标准起点的学习席；强制命令有预测但零模拟时不算实际深搜。
                if (sample["ply"] <= 10 and kind != "warmup" and sample.get("wdl") is not None
                        and not writer.game.get("course") and not writer.game.get("endgame")):
                    trainer.stats["opening_positions"] += 1
                    if record["deep"] and sample.get("simulations", 0) > 0:
                        trainer.stats["opening_deep"] += 1
                if sample["proven"]:
                    trainer.stats["proven_wins"] += 1
                if "comparison" in record and not writer.game.get("course"):
                    trainer.comparisons.append(record["comparison"])
                    trainer.stats["tactical_comparisons"] += 1
                if sample["decisions"]:
                    trainer.stats["policy_positions"] += 1
                    if paired := sample.get("deployment_comparisons"):
                        trainer.stats["deployment_comparisons"] += paired
                # 普通策略前缀按步内权重归约。确定胜招单独计数，不用差异大小筛选标签。
                if "policy_kl" in sample:
                    trainer.stats["policy_compared"] += 1
                    trainer.stats["policy_kl_sum"] += sample["policy_kl"]
                    trainer.stats["policy_tv_sum"] += sample["policy_tv"]
                    trainer.stats["policy_quality_sum"] += sample["policy_weight"]
                writer.sample(
                    sample["bundle"],
                    sample["decisions"],
                    sample["actor"],
                    sample["ply"],
                    version=sample["version"], slow=sample["slow"],
                    decision=sample["decision"], wdl=sample["wdl"],
                    unit_ids=sample["unit_ids"], proven=sample["proven"],
                    policy_weight=sample["policy_weight"],
                    deep_q=(sample["root_return_sum"] / sample["simulations"]
                            if record["deep"] and sample.get("simulations", 0) > 0 else None),
                )
            info = record["info"]
            writer.transition(info)
            trainer.stats["commands"] += 1
            self.progress.commands = trainer.stats["commands"]
            done = record["done"]
            if done and info["winner"] is None:
                writer.metadata["status"] = "truncated"
                writer.metadata["truncation"] = record["truncation"]
            if done or writer.metadata["steps"] % config.chunk_commands == 0:
                trainer.flush_replay(writer)
            if done:
                trainer.finish_game(writer.data, record.get("environment"))
                ended.append(lane)
        for lane in ended:
            del self.active[lane]
            del self.writers[lane]
        if ended or refresh:
            self.pool.control("schedule", value=trainer.schedule())
        if ended:
            with self.profile.stage("coordinator.gpu_control_wait"):
                self.local.call("release", lanes=ended)
            if trainer.warmup_active:
                # release 已排在先前学习之后。最后一局可能恰好触发立即发布，先领取回执。
                self.complete_learning()

    def read_controls(self):
        # 输入线程可能阻塞在 stdin 直到池销毁后，只投递消息，不触碰原生句柄。
        for line in self.trainer.control_input:
            try:
                self.hot.put(json.loads(line))
            except ValueError:
                continue

    def apply_controls(self):
        try:
            changes = self.hot.get_nowait()
        except Empty:
            return
        if changes == {"action": "stop"}:
            # 只有持目录锁的当前训练进程可写停止标记。磁盘异常仍应排空并尝试正常保存。
            self.trainer.stop_requested = True
            try:
                (self.trainer.directory / "STOP").touch()
            except OSError as error:
                message = f"STOP 写入失败，已取消参数重启：{error}"
                print(json.dumps(dict(event="stop_error", message=message)), flush=True)
            return
        try:
            if not isinstance(changes, dict) or set(changes) - HOT_FIELDS:
                raise ValueError("仅能在线修改标记为热调的参数")
            replace(self.trainer.config, **changes).validate()
            for key in ("learning_rate", "inference_model_limit"):
                if key in changes:
                    self.local.call(key, value=changes[key])
            if "temperature" in changes:
                self.pool.control("temperature", value=changes["temperature"])
            for key, value in changes.items():
                setattr(self.trainer.config, key, value)
            if changes.keys() & SEARCH_FIELDS:
                self.pool.control("schedule", value=self.trainer.schedule())
            print(
                json.dumps(
                    dict(event="configured", config=asdict(self.trainer.config))
                ),
                flush=True,
            )
        except ValueError as error:
            print(
                json.dumps(dict(event="config_error", message=str(error))), flush=True
            )

    def native_stats(self):
        status = self.pool.status()
        if status.get("error"):
            raise RuntimeError(status["error"])
        self.trainer.stats["runtime_threads"] = {
            "gpu": self.gpu_thread_id,
            "learner": self.local.learn_thread_id,
            "coordinator": self.thread_id,
            "workers": status.get("threads", []),
        }
        self.trainer.stats.update(
            active_games=len(self.active), queued_games=len(self.pending),
            course_active=sum(bool(g.get("course")) for g in self.active.values()),
        )
        self.trainer.stats["paired_requests"] = status["paired_requests"]
        self.device_load(time.perf_counter())
        if "queue_seconds" in status:
            self.trainer.stats["inference_queue_seconds"] = (
                self.initial.get("inference_queue_seconds", 0.0)
                + status["queue_seconds"]
            )
        if self.profile.enabled:
            self.trainer.stats["profile_native"] = status.get("profile")
            self.trainer.stats["profile_coordinator"] = self.profile.report()
        return status

    def device_load(self, now):
        # 只在状态快照时做差分，微批推理不生成历史样本。重启从新进程的零计数开始。
        stats = self.trainer.stats
        mix = stats.get("inference_mix", {})
        cache = dict(
            stats["model_cache"],
            batch_rows=sum(group["requests"] for group in mix.values()),
            batch_count=sum(group["batches"] for group in mix.values()),
            small_batches=mix.get("frozen_small", {}).get("batches", 0),
            paired=stats.get("paired_requests", 0),
        )
        seconds, batches = self.rounds.owner_seconds, self.rounds.batches
        self.load_window.append((now, cache, seconds, batches))
        while len(self.load_window) > 1 and self.load_window[1][0] <= now - 60:
            self.load_window.popleft()
        start, previous, spent, done = self.load_window[0]
        duration = max(now - start, .001)
        cfg = self.trainer.config

        def delta(name):
            return cache[name] - previous.get(name, 0)

        count = delta("batch_count")
        stats["device_load"] = dict(
            window_seconds=duration,
            history_games_active=sum(g["opponent"] == "history" for g in self.active.values()),
            active_versions=cache["active"], resident_versions=cache["resident"],
            cache_limit=cfg.inference_model_limit, cache_requests=delta("requests"),
            cache_misses=delta("misses"), cache_evictions=delta("evictions"),
            cache_reload_ms=1000 * delta("reload_seconds"),
            model_builds=delta("builds"), model_build_ms=1000 * delta("build_seconds"),
            mean_batch=delta("batch_rows") / count if count else None,
            small_frozen_share=delta("small_batches") / count if count else None,
            paired_requests=delta("paired"),
            eval_batches=batches - done, eval_share=(seconds - spent) / duration,
            eval_limit=cfg.evaluation_share,
            eval_next_seconds=(max(0, round(self.evaluation.next_at - time.monotonic()))
                               if cfg.evaluation_seconds else None),
        )

    def finish_checkpoint(self, block=False):
        future = self.checkpoint_future
        if future is not None and (block or future.done()):
            seconds = future.result()
            self.checkpoint_future = None
            self.trainer.stats["checkpoint_write_seconds"] = seconds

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
        snapshots = {i: [] for i in range(self.trainer.config.workers)}
        for value in self.pool.snapshot():
            lane = value["lane"]
            writer = self.writers[lane]
            value["buffer"] = self.trainer.flush_replay(writer)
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
        payload = trainer.checkpoint_snapshot(snapshots, state)
        # 分开记录原生暂停和协调器准备时间，后者会推迟下一次接收和学习。
        timing = dict(checkpoint_pause_seconds=pause_seconds,
                      checkpoint_prepare_seconds=time.perf_counter() - started - pause_seconds)
        trainer.stats.update(timing)
        payload["stats"].update(timing)
        self.checkpoint_future = self.checkpoint_writer.submit(
            trainer.write_checkpoint, payload
        )
        if trainer.profile_log:
            trainer.profile_log.event(
                "checkpoint" if background else "stop", started, trainer.stats["updates"],
                pause_ms=round(pause_seconds * 1000, 2),
                prepare_ms=round(timing["checkpoint_prepare_seconds"] * 1000, 2),
            )
        if not background:
            self.finish_checkpoint(block=True)

    def run(self):
        trainer, config = self.trainer, self.trainer.config
        self.thread_id = threading.get_native_id()
        last_status = last_save = time.perf_counter()
        try:
            for lane in self.lane_order[: trainer.active_limit]:
                self.fill(lane)
            # 缓冲已转交在途局；恢复点不再额外延长旧回放的内存生命周期。
            trainer.saved_workers = None
            self.progress.phase = TRAINING
            print(
                json.dumps(
                    {
                        "event": "started",
                        "pid": os.getpid(),
                        "updates": self.initial["updates"],
                        "completed": self.initial["completed"],
                        "directory": str(trainer.directory),
                        "config": asdict(config),
                        "runtime": "native-thread-pool",
                        "training_version": TRAINING_VERSION,
                        "search_version": SEARCH_VERSION,
                        "curriculum": trainer.curriculum(),
                        **trainer.description,
                    },
                ),
                flush=True,
            )
            if trainer.control_input is not None:
                threading.Thread(target=self.read_controls, daemon=True).start()
            while True:
                if self.local.error is not None:
                    raise RuntimeError("设备执行已停止") from self.local.error
                self.apply_controls()
                self.finish_checkpoint()
                self.complete_learning()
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
                    # GPU 可能在本轮检查之后置位 stop_requested，不能将此异常标成正常收尾。
                    if self.local.error is not None:
                        raise self.local.error
                    self.progress.phase = FINISHING if stopped else SAVING
                    if stopped:
                        self.rounds.stopping.set()
                    with self.profile.stage("coordinator.checkpoint"):
                        self.save(background=not stopped)
                    if stopped:
                        break
                    self.progress.phase = TRAINING
                    last_save = time.perf_counter()
                self.evaluate_archives()
                self.evaluation.tick(self.local)
                for lane in self.lane_order[: trainer.active_limit]:
                    if lane not in self.active:
                        self.fill(lane)
                if not self.local.learning and trainer.credit >= config.batch:
                    with self.profile.stage("coordinator.replay_batch"):
                        batch = trainer.training_batch()
                    if batch:
                        self.local.learn(batch)
                with self.profile.stage("coordinator.receive_records"):
                    records = self.pool.take_records(
                        max_records=record_limit(config, trainer.credit), wait_ms=100
                    )
                if records:
                    with self.profile.stage("coordinator.record_io"):
                        self.consume(records)
                if now - last_status >= 5:
                    self.complete_learning(report=self.local.call("stats"))
                    self.native_stats()
                    trainer.status("running", self.started, self.initial)
                    last_status = now
            if self.profile.enabled:
                trainer.stats["profile_coordinator"] = self.profile.report()
            trainer.status("saved", self.started, self.initial)
        except BaseException as error:
            self.remember_error(error)
            kind = "cuda" if self.progress.cuda_error else "fatal"
            trainer.stop_requested = True
            try:
                self.pool.control("cancel")
            except RuntimeError:
                # 池已报错时仍须保存首个异常。
                pass
            # 故障时不以缺失原生状态的快照覆盖上一次完整检查点。
            atomic_json(
                trainer.directory / "failed-native.json",
                dict(
                    error=repr(self.error),
                    failure_kind=kind,
                    traceback="".join(traceback.format_exception(self.error)),
                    gpu=self.gpu_failure,
                    memory=sample(),
                    commands=trainer.stats["commands"],
                    updates=trainer.stats["updates"],
                ),
            )
            trainer.status("failed", self.started, self.initial, error=str(self.error), failure_kind=kind)
        finally:
            self.rounds.stopping.set()
            self.finish_step(self.history_evaluation.close)
            self.finish_step(self.evaluation.close)
            self.finish_step(self.rounds.close)
            self.finish_step(self.checkpoint_writer.shutdown)
            self.finished.set()
            self.finish_step(self.pool.wake)


def run(trainer):
    # 诊断只描述本次启动；恢复模型时不沿用上次运行的分段计数。
    for key in ("profile_gpu", "profile_native", "profile_coordinator", "model_cache", "device_load",
                "inference_mix", "paired_requests", "cuda_graphs", "backend", "graph_mode"):
        trainer.stats.pop(key, None)
    started = time.perf_counter()
    initial = trainer.initial
    initial.update(
        published=trainer.published,
        history=[e["version"] for e in trainer.pool.entries],
        stats=trainer.stats,
        pending_versions={
            lane["game"]["id"]: lane["root_version"]
            for lanes in trainer.saved_workers.values()
            for lane in lanes
            if lane["root_version"] is not None and lane["root_version"] >= 0
        },
    )
    progress = getattr(trainer.memory_guard, "progress", None)
    if progress is not None:
        progress.cuda = trainer.config.device == "cuda"
        progress.commands = trainer.stats["commands"]
        progress.updates = trainer.stats["updates"]
        progress.phase = LOADING
        progress.transfer = 1
    try:
        executor = Executor(trainer.directory, trainer.config, initial)
    except RuntimeError as error:
        if progress is not None and progress.cuda and cuda_fault(error):
            print(json.dumps(dict(event="device_failure", failure_kind="cuda", error=str(error))), flush=True)
        raise
    if progress is not None:
        progress.transfer = 0
    trainer.description = executor.model.description()
    trainer.stats["parameters"] = trainer.description["parameters"]
    del trainer.initial, initial
    trace = TraceWindow(executor.profile, executor.device)
    pool = NativePool(
        {
            **asdict(trainer.config),
            **trainer.schedule(),
            "training_batches": True,
            "frozen_groups": executor.row_graphs is not None,
            "simulations": trainer.simulations,
            "step_limit": trainer.step_limit,
        },
        record_window=2,
    )
    previous = signal.signal(
        signal.SIGINT, lambda *_: setattr(trainer, "stop_requested", True)
    )
    coordinator = Coordinator(trainer, pool, started)
    waves = InferenceWaves(executor, pool, coordinator.progress)
    coordinator.gpu_thread_id = threading.get_native_id()
    trainer.remote = coordinator.local
    thread = threading.Thread(target=coordinator.run, name="haojie-io")
    thread.start()
    try:
        while not coordinator.finished.is_set():
            trace.step(executor.stats)
            with executor.profile.stage("runtime.loop"):
                wait_ms = 1 if coordinator.local.updating is not None else 1000
                waves.step(wait_ms if coordinator.local.commands.empty() else 0)
                with executor.profile.stage("runtime.control"):
                    coordinator.local.execute_one(executor, waves)
            trace.complete(executor.stats)
        if coordinator.error is None and executor.profile.enabled:
            trainer.stats["profile_gpu"] = executor.profile_report()
    except BaseException as error:
        first = coordinator.remember_error(error)
        if error is first:
            coordinator.gpu_failure = dict(
                learning=bool(coordinator.progress.learning),
                graphs=executor.state_graphs is not None,
                batches=waves.diagnostic(),
            )
    finally:
        if coordinator.error is not None:
            coordinator.local.fail(coordinator.error)
            trainer.stop_requested = True
            coordinator.finish_step(pool.wake_records)
            coordinator.finish_step(pool.wake)
        thread.join()
        coordinator.finish_step(coordinator.local.close)
        coordinator.finish_step(pool.close)
        coordinator.finish_step(trace.close, executor.stats)
        del trainer.remote
        signal.signal(signal.SIGINT, previous)
    # 等待报告写完再重新抛出。若退出期间另有非法访存，命令行仍需跳过 CUDA 析构。
    if coordinator.cuda_exit_error is not None and coordinator.cuda_exit_error is not coordinator.error:
        raise coordinator.cuda_exit_error from coordinator.error
    if coordinator.error is not None:
        raise coordinator.error
    return trainer.stats
