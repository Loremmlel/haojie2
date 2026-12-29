"""协调正式对局、内存回放和固定保存边界。可训练模型仅归设备执行器持有。"""

import copy
import json
import time
from collections import defaultdict, deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from ..native import Environment
from ..model import Network, ModelConfig
from .opponents import Opponents
from .memory_guard import sample
from .profile_log import ProfileLog
from .config import (
    ARCH_FIELDS,
    CHECKPOINT_FORMAT,
    DEFAULT_SAVE_SECONDS,
    SEARCH_VERSION,
    TRAINING_VERSION,
    Config,
)
from .storage import CheckpointPickle, PackedRecords, Replay, TrainingSample, atomic_json, replace_saved_file
from .value_monitor import ValueMonitor

WARMUP_SIMULATIONS = 4
WARMUP_STEP_LIMIT = 1
WARMUP_CONCURRENCY = 24
DEFAULT_STEP_LIMIT = 96
ENDGAME_CAPACITY = 128


class Trainer:
    def __init__(self, directory, config: Config | dict, resume=False, *, initial_weights=None, checkpoint_ready=None):
        self.directory = Path(directory).resolve()
        self.checkpoint_ready = checkpoint_ready
        path = self.directory / "checkpoint.pt"
        if resume:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            saved_config = Config.from_checkpoint(saved)
            if saved.get("optimizer") is None:
                raise ValueError("续训检查点缺少 AdamW 学习状态")
        # 覆盖字典与训练状态取自同一次读取的保存点；续训默认不继承上次的停止上限。
        if isinstance(config, dict):
            overrides = {"seconds": 0, "games": 0, "updates": 0, **config} if resume else config
            config = replace(saved_config if resume else Config.fresh(), **overrides)
        self.config = config
        config.validate()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.models = self.directory / "models"
        self.models.mkdir(exist_ok=True)
        self.rng = np.random.default_rng(config.seed)
        self.saved_workers = {}
        self.stats = defaultdict(int, commands=0, updates=0, completed=0, truncated=0)
        self.pool = Opponents()
        self.endgames = []
        self.course_starts = []
        self.comparisons = deque(maxlen=64)
        self.search_costs = deque(maxlen=1024)
        self.learning_error = None
        self.profile_log: ProfileLog | None = None
        self.stats.update(full_completed=0, endgame_completed=0, full_truncated=0, endgame_truncated=0,
                          slow_commands=0, deep_commands=0, local_commands=0, fast_commands=0,
                          warmup_commands=0, policy_positions=0)
        self.next_game = self.published = 0
        self.credit = 0.0
        self.stop_requested = False
        self.memory_guard = None
        self.warmup_active = bool(
            config.warmup and config.sample_reuse and initial_weights is None
        )
        self.control_input = None
        self.initial = {
            "model": initial_weights,
            "optimizer": None,
            "weights": {},
            "torch_rng": None,
            "cuda_rng": None,
        }
        if resume:
            if any(getattr(config, k) != getattr(saved_config, k) for k in ARCH_FIELDS):
                raise ValueError("续训架构必须与检查点一致")
            self.initial = {k: saved[k] for k in self.initial}
            self.initial["xpu_rng"] = saved.get("xpu_rng")
            self.saved_workers = saved["workers"]
            if config.device == "tpu":
                for lanes in self.saved_workers.values():
                    for lane in lanes:
                        meta = lane["buffer"]["metadata"]
                        if meta.get("recent"):
                            meta["recent"] = [PackedRecords(entry) for entry in meta["recent"]]
            previous_search = saved.get("search_version", "v9")
            if previous_search not in ("v9", "v9.1", "v9.1.1", "v9.1.2", "v9.2", "v9.3", "v9.4", "v9.5", SEARCH_VERSION):
                raise ValueError(f"不支持该检查点的搜索版本 {previous_search}")
            if previous_search != SEARCH_VERSION or config.value_temperature != saved_config.value_temperature:
                # 旧 Q 不能混入新回传或监控。保留正式局面、首根 WDL、重复历史与根预算签。
                saved.pop("value_monitor", None)
                for lanes in self.saved_workers.values():
                    for lane in lanes:
                        # 旧档没有逐根深度，已抽签的在途根沿用当时配置，包含等待重新分配的局。
                        if lane.get("root_slow") is not None:
                            lane.setdefault("root_depth", saved_config.depth)
                        lane.pop("tree", None)
                        meta = lane["buffer"]["metadata"]
                        meta.pop("value_monitor", None)
                        meta.pop("deep_predictions", None)
            elif saved.get("training_version") == "v9.6":
                # 只重开在途局的诊断窗口，保留搜索树、首根与深搜回传。已完成局的原始校准仍可比。
                for lanes in self.saved_workers.values():
                    for lane in lanes:
                        lane["buffer"]["metadata"].pop("value_monitor", None)
                for game in saved.get("value_monitor", {}).get("games", []):
                    game.pop("teacher", None)
                    game.pop("multistep", None)
            self.warmup_active = saved["warmup_active"]
            self.stats.update(saved["stats"])
            self.stats.pop("learning", None)
            self.search_costs.extend(saved["search_costs"])
            self.pool = Opponents(saved["pool"])
            # 旧档缺少窗口时沿用原有首次抽取行为。显式调整窗口大小只影响此后新局。
            if (config.opponent_window and config.opponent_window == saved_config.opponent_window
                    and saved.get("opponent_window") is not None):
                self.pool.restore_window(saved["opponent_window"], config.opponent_window)
            self.endgames = saved["endgames"]
            self.course_starts = saved["course_starts"]
            self.published, self.next_game = saved["published"], saved["next_game"]
            self.rng.bit_generator.state = saved["rng"]
        elif path.exists() or any(self.models.iterdir()):
            raise ValueError("目录已有训练，请使用 --resume 或新目录")
        if resume or initial_weights is not None:
            weights = self.initial["model"]
            if not isinstance(weights, dict):
                raise ValueError("训练初始化需要 v9 权重")
            marker = Network.any_marker(weights)
            if marker is None:
                raise ValueError("训练初始化需要 v9 权重")
            arch = ModelConfig(*weights[marker].tolist())
            checked = (
                ARCH_FIELDS
                if marker == Network.extended_architecture_key
                else tuple(k for k in ARCH_FIELDS if k != "expansion")
            )
            if resume and any(getattr(config, k) != getattr(arch, k) for k in checked):
                raise ValueError("检查点权重与配置架构不一致")
            for k in checked:
                setattr(config, k, getattr(arch, k))
            config.validate()
        # 老档从建局流跳跃派生独立回放流，不推进原状态。此后两个流分别保存与恢复。
        # 续训保留已开局的监控历史。单看结束步号无法识别本次才生成的开局。
        self.run_first_game = self.next_game
        self.replay_rng = np.random.Generator(self.rng.bit_generator.jumped())
        if resume and "replay_rng" in saved:
            self.replay_rng.bit_generator.state = saved["replay_rng"]
        self.value_monitor = ValueMonitor(self.directory, saved.get("value_monitor") if resume else None,
                                          value_temperature=config.value_temperature)
        self.replay = Replay(
            config.replay_games,
            max_bytes=config.replay_mib * 1024**2,
            contributions=self.stats.get("replay_sources"),
            consistency_weight=config.consistency_weight,
            spread=bool(config.replay_spread),
        )
        self.stats["replay_sources"] = self.replay.contributions
        if resume and self.checkpoint_ready:
            self.checkpoint_ready(saved)

    @property
    def simulations(self):
        return (
            min(WARMUP_SIMULATIONS, self.config.simulations)
            if self.warmup_active
            else self.config.simulations
        )

    @property
    def step_limit(self):
        return WARMUP_STEP_LIMIT if self.warmup_active else DEFAULT_STEP_LIMIT

    @property
    def active_limit(self):
        capacity = self.config.workers * self.config.games_per_worker
        return min(capacity, WARMUP_CONCURRENCY) if self.warmup_active else capacity

    @property
    def maturity(self):
        return min(1., self.stats["full_completed"] / self.config.deep_ramp_games)

    def cost_summary(self):
        # 每行来自已交付的正式根，含历史席。冷启动浅展不参与正式三档估算。
        counts, costs = [0] * 3, [0.0] * 3
        critical = opening = 0
        for row in self.search_costs:
            # v9.5 及更早的三元组只记录关键根，原窗口逐步自然换出。
            tier, cost, important = row[0], row[1], row[2]
            counts[tier] += 1
            costs[tier] += cost
            critical += important
            if len(row) == 4:
                opening += row[3]
        total = sum(costs)
        return dict(
            counts=counts,
            shares=[c / max(total, 1) for c in costs],
            means=[c / max(n, 1) for c, n in zip(costs, counts)],
            critical=critical / max(len(self.search_costs), 1),
            opening_boost=opening / max(len(self.search_costs), 1),
        )

    def schedule(self):
        cfg = self.config
        p = cfg.slow_search_fraction
        d = (
            cfg.deep_fraction
            + (cfg.deep_final_fraction - cfg.deep_fraction) * self.maturity
        )
        limit = cfg.deep_cost_limit
        if limit < 1 and d and len(self.search_costs) >= 256:
            summary = self.cost_summary()
            fast, local, deep = summary["means"]
            if summary["counts"][2] >= 4 and local > 0 and deep > 0:
                # 深搜挤占局部名额。解 qD / ((1-p)F+(p-q)L+qD) <= limit。
                cap = (
                    limit
                    * ((1 - p) * fast + p * local)
                    / ((1 - limit) * deep + limit * local)
                )
                # 对关键根保留倍率，保底也受用户设定的阶段目标与总策略比例限制。
                # 关键开局已经计入关键根，只有其余开局额外占半份增量。
                boost = 1 + (summary["critical"] + .5 * summary["opening_boost"]) * (cfg.critical_multiplier - 1)
                d = min(d, max(cfg.deep_floor, cap / boost))
        return dict(
            slow_search_fraction=p,
            deep_fraction=d,
            critical_multiplier=cfg.critical_multiplier,
        )

    @property
    def course_fraction(self):
        return self.config.course_fraction * (1. - self.maturity)

    def course_opening(self):
        entry = self.course_starts[int(self.rng.integers(len(self.course_starts)))]
        # 修改公开起点的独立基地副本。裁判与搜索随机数在分配新局时分别绑定。
        hp = self.rng.choice([20, 40, 80, 120], size=2).tolist()
        opening = dict(entry["observation"], bases={"1": hp[0], "2": hp[1]})
        metrics = [(hp[0] - hp[1]) / 40., *entry["metrics"][1:]]
        return opening, metrics

    def curriculum(self):
        schedule = self.schedule()
        base = schedule["deep_fraction"]
        policy = schedule["slow_search_fraction"]
        return dict(
            phase="warmup" if self.warmup_active else "standard",
            simulations=self.simulations,
            step_limit=self.step_limit,
            active_limit=self.active_limit,
            max_ply=self.config.max_ply,
            finished_games=self.stats["completed"],
            target_games=self.config.warmup_games,
            value_samples=self.stats.get("learned_terminal_positions", 0),
            target_value_samples=self.config.warmup_positions,
            maturity=self.maturity,
            deep_fraction=min(policy, base),
            opening_deep_fraction=min(policy, base * (1 + schedule["critical_multiplier"]) * .5),
            critical_deep_fraction=min(policy, base * schedule["critical_multiplier"]),
            course_fraction=self.course_fraction,
            course_pool=len(self.course_starts),
        )

    def game(self, *, course=False):
        number = self.next_game
        self.next_game += 1
        endgame = bool(not course and not self.warmup_active and self.endgames
                       and self.rng.random() < self.config.endgame_fraction)
        version = (
            self.pool.choose_windowed(self.rng, self.config.opponent_window)
            if not course and not endgame and self.rng.random() < self.config.history_fraction
            else None
        )
        history = version is not None and version != self.published
        game = dict(
            id=number,
            seed=int(self.rng.integers(1, 2**32)),
            learner=1 + number % 2,
            opponent="history" if history else "self",
            ply_limit=self.config.max_ply,
            endgame=endgame,
            course=course,
            collect_course=bool(self.course_fraction and not (history or endgame or course)),
            collect_endgame=bool(
                self.config.endgame_fraction
                and not self.warmup_active
                and not history
                and not endgame
                and not course
            ),
        )
        if self.warmup_active:
            game["warmup"] = True
        if history:
            game["version"] = version
        return game

    def publish(self):
        self.published = self.stats["updates"]
        started = time.perf_counter()
        self.remote.publish(self.published)
        if self.profile_log:
            self.profile_log.event("publish", started, self.published)
        if self.published and (
            not self.pool.entries
            or self.published - self.pool.entries[-1]["version"]
            >= self.config.history_updates
        ):
            self.archive()

    def archive(self):
        if self.warmup_active:
            return
        if any(e["version"] == self.published for e in self.pool.entries):
            return
        self.remote.call("archive", version=self.published)
        self.pool.add(self.published, self.stats["completed"])

    def training_batch(self):
        cfg = self.config
        if len(self.replay.games) < min(
            4, cfg.batch, cfg.replay_games, cfg.workers * cfg.games_per_worker
        ):
            return []
        batch = self.replay.batch(self.config.batch, self.replay_rng, balance=not self.warmup_active,
                                  course_fraction=self.course_fraction, deep_value_mix=cfg.deep_value_mix)
        # 内部确定胜招只补入策略行，不替换已抽到的终局，不获取信用或毕业计数。
        for _ in range(min(len(self.comparisons), len(batch) // 8)):
            extra = self.comparisons.popleft()
            batch.append(TrainingSample(
                extra["bundle"], extra["decisions"], np.zeros(3, np.float32), 0.,
                np.zeros(4, np.float32), False, False, False, proven=True,
            ))
        return batch if any(s.supervised() for s in batch) else []

    def event(self, event):
        data = event["data"]
        meta = data["metadata"]
        if event["type"] == "data":
            if data["chunks"]:
                self.replay.add(data)
            fresh = meta["samples"] - data["credited"]
            data["credited"] = meta["samples"]
            fast = meta.get("fast", 0) - data.get("fast_credited", 0)
            data["fast_credited"] = meta.get("fast", 0)
            # 快根仅供价值和辅助，降低其学习信用，避免按廉价命令刷更新。
            self.credit += (fresh - 0.75 * fast) * self.config.sample_reuse
            self.stats["samples"] += fresh
            return
        game = event["game"]
        winner = event["winner"]
        if game.get("course"):
            self.stats["course_truncated" if winner is None else "course_completed"] += 1
            return
        self.value_monitor.finish(meta, self.stats["updates"])
        source = "endgame" if game.get("endgame") else "full"
        self.stats[source + ("_truncated" if winner is None else "_completed")] += 1
        recent = meta.pop("recent", [])
        if winner is not None and game.get("collect_endgame") and recent:
            final_ply = meta["timeline"][-1][0]
            for position in recent:
                if isinstance(position, PackedRecords):
                    position = position.unpack()
                if 2 <= final_ply - position["observation"]["ply"] <= 16 and position not in self.endgames:
                    self.endgames.append(position)
            del self.endgames[:-ENDGAME_CAPACITY]
            self.stats["endgame_pool"] = len(self.endgames)
        if winner is None:
            self.stats["truncated"] += 1
            self.stats[
                (
                    "ply_truncated"
                    if event["truncation"] == "ply_limit"
                    else "command_truncated"
                )
            ] += 1
            if (self.config.bootstrap_weight and not game.get("warmup")
                    and any(c["slow"].any() for c in data["chunks"])):
                with Environment(game["seed"]) as env:
                    env.call("restore", snapshot=event["environment"])
                    info, bundle = env.encode()
                probabilities = self.remote.call("bootstrap", state=bundle)
                meta["soft_target"] = dict(
                    actor=info["actor"],
                    ply=info["ply"],
                    wdl=probabilities,
                    weight=self.config.bootstrap_weight,
                    version=self.published,
                )
        else:
            self.stats["completed"] += 1
            if game["opponent"] == "self":
                self.stats["selfplay_terminal"] += 1
            else:
                self.pool.record(game["version"], 0.5 if winner == "draw" else int(winner == 3 - game["learner"]))
            if (
                self.published
                and self.stats["completed"] % self.config.history_games == 0
            ):
                self.archive()

    def checkpoint_snapshot(self, workers, frozen):
        compact = {}
        for index, lanes in workers.items():
            compact[index] = []
            for lane in lanes:
                data = lane["buffer"]
                # 时间线、公开起点、回合血量和预测都只增删或替换整行。价值累计量会就地更新。
                meta = data["metadata"]
                frozen_meta = {
                    k: v.copy() if k in (
                        "timeline", "recent", "unit_hp", "unit_keys", "predictions", "deep_predictions"
                    ) else copy.deepcopy(v)
                    for k, v in meta.items()
                }
                compact[index].append(
                    {**lane, "buffer": {**data, "chunks": [], "bytes": 0, "metadata": frozen_meta}}
                )
        return dict(
            format=CHECKPOINT_FORMAT,
            training_version=TRAINING_VERSION,
            default_save_seconds=DEFAULT_SAVE_SECONDS,
            default_inference_model_limit=Config.inference_model_limit,
            search_version=SEARCH_VERSION,
            config=asdict(self.config),
            warmup_active=self.warmup_active,
            workers=compact,
            # 学习损失与裁剪的区间统计只属于当前进程。
            stats=copy.deepcopy({
                k: v for k, v in self.stats.items()
                if k != "learning" and not k.startswith("profile_")
            }),
            search_costs=list(self.search_costs),
            value_monitor=self.value_monitor.snapshot(),
            rng=self.rng.bit_generator.state,
            replay_rng=self.replay_rng.bit_generator.state,
            pool=[entry.copy() for entry in self.pool.entries],
            opponent_window=self.pool.window_state(),
            endgames=self.endgames.copy(),
            course_starts=self.course_starts.copy(),
            published=self.published,
            next_game=self.next_game,
            **{k: frozen[k] for k in ("model", "optimizer", "weights", "torch_rng", "cuda_rng")},
            xpu_rng=frozen.get("xpu_rng"),
        )

    def write_checkpoint(self, payload):
        from .compute import validate_checkpoint_state

        started = time.perf_counter()
        validate_checkpoint_state(payload)
        path = self.directory / "checkpoint.pt"
        if self.config.device == "tpu":
            # 在途局已剥离样本张量，分局编码限制单次持锁时间。模型、优化器仍走 PyTorch。
            workers = {
                index: [PackedRecords(lane) for lane in lanes]
                for index, lanes in payload["workers"].items()
            }
            torch.save(dict(payload, workers=workers), path.with_suffix(".tmp"),
                       pickle_module=CheckpointPickle, pickle_protocol=4)
        else:
            torch.save(payload, path.with_suffix(".tmp"), pickle_module=CheckpointPickle)
        replace_saved_file(path.with_suffix(".tmp"), path)
        if self.checkpoint_ready:
            self.checkpoint_ready(payload)
        return time.perf_counter() - started

    def run(self, *, backend_factory=None):
        from .pipeline import run

        return run(self, backend_factory=backend_factory)

    def status(self, status, start, initial, **extra):
        if status == "running" and self.memory_guard and not self.memory_guard.monitor.is_alive():
            raise RuntimeError("训练内存保护意外退出")
        elapsed = time.perf_counter() - start

        def delta(name):
            return self.stats.get(name, 0) - initial.get(name, 0)

        minutes = max(elapsed, 0.001) / 60
        improvements = max(1, delta("policy_compared"))
        # 每个状态区间覆盖全部已更新批次。异常退出沿用旧读数，不重复写最后一窗。
        interval = self.stats.get("learning", {}).get("interval")
        if status in ("running", "saved") and interval and interval["steps"]:
            record = dict(training_version=TRAINING_VERSION, time=time.time(),
                          updates=self.stats["updates"], **interval)
            try:
                with (self.directory / "learning.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            except OSError as error:
                self.learning_error = str(error)
        value = dict(
            self.stats,
            learning_error=self.learning_error,
            training_version=TRAINING_VERSION,
            search_version=SEARCH_VERSION,
            value_monitor=self.value_monitor.report(),
            compute=dict(
                **self.cost_summary(),
                supervised_per_second=delta("supervised_samples") / max(elapsed, .001),
                supervised_fraction=delta("supervised_samples") / max(delta("trained_samples"), 1),
                encodes_per_command=delta("root_encodes") / max(1, delta("commands")),
                deep_per_minute=delta("complete_deep") / minutes,
                policy_per_minute=delta("policy_positions") / minutes,
                deployment_comparisons=delta("deployment_comparisons"),
                opening_positions=delta("opening_positions"),
                opening_deep=delta("opening_deep"),
                natural_per_hour=delta("completed") * 60 / minutes,
                policy_kl=delta("policy_kl_sum") / improvements,
                policy_tv=delta("policy_tv_sum") / improvements,
                policy_quality=delta("policy_quality_sum") / improvements,
                mixed_samples=delta("mixed_samples"),
                t4_samples=delta("t4_samples"),
                t6_samples=delta("t6_samples"),
                consistency_samples=delta("consistency_samples"),
            ),
            status=status,
            default_save_seconds=DEFAULT_SAVE_SECONDS,
            default_inference_model_limit=Config.inference_model_limit,
            memory=sample(),
            elapsed_seconds=elapsed,
            commands_per_second=(self.stats["commands"] - initial["commands"])
            / max(elapsed, 0.001),
            published=self.published,
            replay_bytes=self.replay.bytes,
            replay_games=len(self.replay.games),
            replay_terminal_queue=len(self.replay.terminals),
            run_first_game=self.run_first_game,
            replay_limit_bytes=self.replay.max_bytes,
            replay_credit=self.credit,
            replay_by_phase=self.replay.by_phase,
            config=asdict(self.config),
            curriculum=self.curriculum(),
            **extra,
        )
        if self.profile_log:
            value["runtime_profile"] = self.profile_log.snapshot(value, elapsed, status)
        atomic_json(self.directory / "status.json", value)
        print(json.dumps(value), flush=True)
