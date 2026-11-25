"""CPU 协调状态：对局、阶段、回放、模型引用与恢复点。"""

import copy
import json
from collections import deque
from pathlib import Path
import time
from dataclasses import asdict

import numpy as np
import torch

from ..native_pool import Request, search_values
from ..native import Environment
from .targets import Calibration, finish_trajectory
from ..opponents import Opponents
from .storage import (
    CheckpointPickle,
    GameBuffer,
    Replay,
    Weights,
    atomic_json,
    audit_offsets,
    clean_storage,
    replace_saved_file,
    restore_audits,
)
from .compute import Compute
from .config import Config


class Trainer(Compute):
    def __init__(
        self, directory, config, resume=False, *, initial_weights=None, fork=None
    ):
        self.directory = Path(directory).resolve()
        self.run_name = self.directory.name
        self.parent = None
        self.config = config
        config.validate()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.models = self.directory / "models"
        self.models.mkdir(exist_ok=True)
        checkpoint = self.directory / "checkpoint.pt"
        if resume:
            # 旧 v3 的模型和优化器必须以原宽度构造。
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.run_name = saved.get("run_name", self.run_name)
            self.parent = saved.get("parent")
            previous = Config.from_checkpoint(saved)
            if previous.recipe != config.recipe:
                raise ValueError("续训须沿用原训练方案")
            if bool(previous.value_game_budget) != bool(config.value_game_budget):
                raise ValueError("切换价值头请另开新目录")
            initial_weights = saved["model"]
        self.initialize_network("cpu", initial_weights)
        self.rng = np.random.default_rng(config.seed)
        self.replay = Replay(config.replay_games, max_bytes=config.replay_mib * 1024**2)
        self.weights = Weights(self.models)
        self.pool = Opponents()
        self.published = 0
        self.inference_models = {}
        self.contexts = {}
        self.phase = "collect" if config.warmup_games else "self"
        self.demonstration_inflight = 0
        self.warmup_collected = 0
        self.imitation_updates = 0
        self.calibration = Calibration()
        self.bindings = {}
        self.credit = 0.0
        self.next_game = 0
        self.saved_workers = None
        self.pending_versions = {}
        self.starts = {}
        self.value_holdout = []
        self.anchors = []
        self.anchor_cache = {}
        self.outcome_anchors = {}
        self.outcome_cache = {}
        self.forecast_models = {}
        self.stop_requested = False
        self.stats = {
            "updates": 0,
            "completed": 0,
            "truncated": 0,
            "ply_truncated": 0,
            "command_truncated": 0,
            "demonstrations": 0,
            "selfplay_terminal": 0,
            "samples": 0,
            "teacher_labeled_positions": 0,
            "trained_teacher_positions": 0,
            "demo_value_samples": 0,
            "compared_roots": 0,
            "comparison_ordinary_roots": 0,
            "comparison_joint_roots": 0,
            "comparison_lower_prior_wins": 0,
            "comparison_joint_examples": 0,
            "comparison_changed": 0,
            "comparison_ordinary_changed": 0,
            "comparison_taught": 0,
            "policy_positions": 0,
            "comparison_proven": 0,
            "reply_roots": 0,
            "reply_complete_pairs": 0,
            "reply_vetoes": 0,
            "comparison_examples": 0,
            "curriculum_started": 0,
            "curriculum_terminal": 0,
            "opening_self_terminal": 0,
            "trial_a_finished": 0,
            "trial_b_finished": 0,
            "trained_samples": 0,
            "value_samples": 0,
            "opening_value_samples": 0,
            "curriculum_value_samples": 0,
            "value_source_games": 0,
            "soft_value_samples": 0,
            "inference_roots": 0,
            "inference_values": 0,
            "inference_decodes": 0,
            "inference_batches": 0,
            "inference_waves": 0,
            "inference_seconds": 0.0,
            "learning_seconds": 0.0,
            "commands": 0,
            "parameters": self.model.description()["parameters"],
        }
        if resume:
            self.restore_optimizer(saved["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = config.learning_rate
            self.rng.bit_generator.state = saved["rng"]
            torch.set_rng_state(saved["torch_rng"])
            self.remote_torch_rng = saved["torch_rng"]
            self.remote_cuda_rng = saved["cuda_rng"]
            if self.device.type == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            self.stats.update(saved["stats"])
            self.starts = saved.get("starts", {})
            self.value_holdout = saved.get("value_holdout", [])
            self.anchors = saved.get("anchors", [])
            self.outcome_anchors = saved.get("outcome_anchors", {})
            if self.config.comparison:
                restore_audits(self.directory, saved.get("audit_offsets", {}))
            self.phase = saved["phase"]
            self.demonstration_inflight = saved["demonstration_inflight"]
            self.imitation_updates = saved["imitation_updates"]
            self.warmup_collected = saved.get(
                "warmup_collected", self.stats["demonstrations"]
            )
            self.calibration = Calibration(saved["calibration"])
            self.pool = Opponents(saved["pool"])
            self.published, self.next_game = saved["published"], saved["next_game"]
            self.credit = saved["credit"]
            self.saved_workers = saved["workers"]
            if saved.get("replay_saved") is False:
                self.credit = 0.0
                if self.phase != "self":
                    # 预训练题库已丢弃，重新采集完整示范；保留已完成的模仿更新。
                    self.phase = "collect" if config.warmup_games else "self"
                    self.warmup_collected = 0
                    self.demonstration_inflight = 0
                    self.saved_workers = {}
            self.pending_versions = {
                lane["game"]["id"]: lane["root_version"]
                for lanes in self.saved_workers.values()
                for lane in lanes
                if lane["root_version"] is not None and lane["root_version"] >= 0
            }
            self.replay = Replay(
                config.replay_games, saved["replay"], config.replay_mib * 1024**2
            )
            if config.trajectory_fraction:
                settled = saved.get("terminal_trajectories")
                journal = self.directory / "opening-games.jsonl"
                if (
                    settled is None
                    and journal.is_file()
                    and "opening-games.jsonl" in saved.get("audit_offsets", {})
                ):
                    with journal.open("rb") as stream:
                        settled = deque(
                            (
                                r
                                for line in stream
                                if (r := json.loads(line)).get("terminal_policy")
                            ),
                            maxlen=16,
                        )
                for r in settled or ():
                    game = dict(
                        id=r["game"], seed=r["seed"], opponent="self", holdout=False
                    )
                    buffer = GameBuffer(game, comparison=True)
                    buffer.data["commands"] = r["commands"]
                    buffer.data["trajectory_steps"] = [
                        (n["step"], n) for n in r["terminal_policy"]
                    ]
                    buffer.metadata.update(
                        status="terminal", steps=len(r["commands"]), winner=r["winner"]
                    )
                    finish_trajectory(buffer, r["winner"])
                    self.replay.add(buffer.flush())
            self.weights = Weights(
                self.models, saved["weights"], (e["version"] for e in self.pool.entries)
            )
        else:
            if checkpoint.exists() or any(self.models.iterdir()):
                raise ValueError("目录已有训练，请使用 --resume 或新目录")
            if fork is not None:
                if not (
                    config.comparison
                    and Config.from_checkpoint(fork).comparison
                    and fork.get("phase") == "self"
                    and self.phase == "self"
                ):
                    raise ValueError("分支需要已训练的 comparison 恢复点并从自对弈开始")
                self.next_game = fork["next_game"]
                self.starts = copy.deepcopy(fork.get("starts", {}))
                self.anchors = copy.deepcopy(fork.get("anchors", []))
                self.outcome_anchors = copy.deepcopy(fork.get("outcome_anchors", {}))
                # 继承真实训练材料，已消费的逐局额度仍有效。留出局、旧棋局和优化器不带入新线。
                self.parent = dict(
                    run=fork.get("run_name"), updates=fork["stats"]["updates"]
                )
            self.publish()

    def publish(self):
        self.published = self.stats["updates"]
        if hasattr(self, "remote"):
            self.remote.publish(self.published)
        else:
            self.weights.publish(self.published, self.model)
            self.prune_models()
        if self.phase != "self":
            return
        history = self.pool.entries
        first_trained = self.published > 0 and not any(
            e["version"] > 0 for e in history
        )
        # 冻结整局时，长局稀少的自然终点也可能拖慢行为模型换代。新开局每隔至少 512 更新可换代。
        new_generation = self.config.comparison and (
            not history
            or self.published - history[-1]["version"]
            >= max(512, self.config.publish_updates)
        )
        if first_trained or new_generation:
            self.archive(self.published)
            self.pool.add(self.published, self.stats["completed"])

    def archive(self, version):
        if hasattr(self, "remote"):
            self.remote.call("archive", version=version)
        else:
            self.weights.archive(version)

    def game(self):
        if self.phase == "imitation":
            return None
        if (
            self.phase == "collect"
            and self.warmup_collected + self.demonstration_inflight
            >= self.config.warmup_games
        ):
            return None
        number = self.next_game
        self.next_game += 1
        game = {
            "id": number,
            "seed": int(self.rng.integers(1, 2**32)),
            "learner": 1 + number % 2,
            "opponent": "self",
            "difficulty": "medium" if self.config.comparison else "easy",
        }
        if self.config.comparison:
            # 搜索流由训练主种子与局号独立派生，正式环境的骰子仅交给规则引擎。
            game["search_seed"] = int(
                np.random.SeedSequence([self.config.seed, number, 1]).generate_state(1)[
                    0
                ]
            )
        if self.phase == "collect":
            game["opponent"] = "demo"
            self.demonstration_inflight += 1
        else:
            draw = self.rng.random()
            if self.config.comparison and self.pool.entries:
                # 只有已归档的权重参与整局冻结，两台主机都能从 models/ 取回同一个版本。
                game["actor_version"] = self.pool.entries[-1]["version"]
            if draw < self.config.teacher_fraction:
                game["opponent"] = "teacher"
            elif (
                draw < self.config.teacher_fraction + self.config.history_fraction
                and self.pool.entries
            ):
                version = self.pool.choose(self.rng)
                if version != game.get("actor_version", self.published):
                    game.update(opponent="history", version=version)
        # 开局前决定是否保留完整局；恢复沿用该局的决定，不按优势临时放行。
        game["ply_limit"] = (
            0
            if game["opponent"] == "demo"
            or self.rng.random() < self.config.full_game_fraction
            else self.config.max_ply
        )
        if (
            self.config.comparison
            and game["opponent"] == "self"
            and self.starts
            and self.rng.random() < self.config.curriculum_fraction
        ):
            keys = list(self.starts)
            game["start_id"] = keys[int(self.rng.integers(len(keys)))]
            game["initial_metrics"] = self.starts[game["start_id"]]["metrics"]
            game["ply_limit"] = 0
            self.stats["curriculum_started"] += 1
        if self.config.comparison and (
            (
                game["opponent"] == "demo"
                and self.config.warmup_games >= 5
                and number % 5 == 4
            )
            or (
                game["opponent"] == "self"
                and not game["ply_limit"]
                and "start_id" not in game
                and (number - 5) % self.config.holdout_interval == 0
            )
        ):
            game["holdout"] = True
        return game

    def start_snapshot(self, game):
        if "start_id" not in game:
            return None
        ref = self.starts[game["start_id"]]["environment"]
        # 这是独立的新训练局。保留发生过的公开局势，未来按新局的规则随机流推进。
        snapshot = {
            **ref,
            "state": {**ref["state"], "seed": game["seed"], "rng": game["seed"]},
        }
        return {
            "game": game,
            "environment": snapshot,
            "steps": 0,
            "root_version": None,
            "teacher": None,
        }

    def record_comparison(self, record, writer):
        note = record["comparison"]
        stats = self.stats
        changed = note["preferred"] != note["incumbent"]
        ordinary = note.get("board_turn", False) and not note.get(
            "saw_root_terminal", True
        )
        stats["compared_roots"] += 1
        stats["comparison_ordinary_roots"] += int(ordinary)
        joint = ordinary and note.get("reference") == "candidate_joint_prior"
        reversal = joint and changed and note["before"] < 0.5 - 1e-7
        stats["comparison_joint_roots"] += int(joint)
        stats["comparison_lower_prior_wins"] += int(reversal)
        stats["comparison_changed"] += int(changed)
        stats["comparison_ordinary_changed"] += int(changed and ordinary)
        stats["comparison_taught"] += int(note["taught"])
        if note.get("prefix_pair") is not None:
            stats["prefix_pair_roots"] = stats.get("prefix_pair_roots", 0) + 1
            stats["prefix_pair_taught"] = stats.get("prefix_pair_taught", 0) + int(
                note["taught"] and not note["proven"]
            )
        stats["comparison_proven"] += int(note["proven"])
        stats["reply_roots"] += int(note["reply_attempted"])
        stats["reply_complete_pairs"] += note["reply_pairs"]
        stats["reply_vetoes"] += int(note.get("reply_veto", False))
        if (
            self.config.audit_openings
            and note.get("turn_search")
            and note["taught"]
            and not note["proven"]
            and not writer.game.get("holdout")
            and writer.game["opponent"] == "self"
            and "start_id" not in writer.game
        ):
            # 用局号和命令序号关联完整棋谱或在途保存点，不在每个标签中复制前缀。
            with (self.directory / "search-preferences.jsonl").open(
                "a", encoding="utf-8"
            ) as out:
                row = dict(
                    game=writer.game["id"],
                    seed=writer.game["seed"],
                    step=writer.metadata["steps"],
                    evidence=note,
                )
                out.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        # 保留少量自然开局的可重放普通分歧；不为每一步复制或保存整盘。
        if (
            reversal
            and "start_id" not in writer.game
            and stats["comparison_joint_examples"] < 16
            and stats["comparison_lower_prior_wins"] % 23 == 1
        ):
            with (self.directory / "comparison-examples.jsonl").open(
                "a", encoding="utf-8"
            ) as output:
                row = dict(
                    game=writer.game,
                    step=writer.metadata["steps"],
                    commands=writer.data["commands"],
                    evidence=note,
                    played=record["command"],
                )
                output.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            stats["comparison_examples"] += 1
            stats["comparison_joint_examples"] += 1

    def audit_confirmation(self, note, writer):
        # 在整局留出里按遇见顺序封存中盘树内翻案。回应确认和未确认各取每局第一例。
        if (
            not writer.game.get("holdout")
            or writer.game["opponent"] != "self"
            or "start_id" in writer.game
            or not 10 < note["ply"] <= 40
            or not note["board_turn"]
            or note["saw_root_terminal"]
        ):
            return
        for key in (
            "tree_visits",
            "tree_depth_sum",
            "tree_later_ply",
            "tree_after_reply",
            "tree_terminals",
        ):
            metric = "holdout_middle_" + key
            self.stats[metric] = self.stats.get(metric, 0) + note.get(key, 0)
        turns = note.get("turn_search", False)
        if note["before"] >= 0.5 - 1e-7:
            return
        if turns:
            if not note["taught"] or note["preferred"] == note["incumbent"]:
                return
            group = "prefix" if note.get("prefix_pair") is not None else "turn"
        else:
            if not note["tree_reversal"]:
                return
            group = (
                "confirmed"
                if note["taught"] and note["reply_confirms"]
                else "unconfirmed"
            )
        metric = "holdout_middle_" + group
        self.stats[metric] = self.stats.get(metric, 0) + 1
        sampled = "audit_" + group
        if writer.data.get(sampled) or self.stats.get(sampled, 0) >= (
            96 if turns else 24
        ):
            return
        row = dict(
            game=writer.game,
            step=writer.metadata["steps"],
            commands=writer.data["commands"],
            evidence=note,
            group=group,
        )
        with (self.directory / "comparison-audit.jsonl").open(
            "a", encoding="utf-8"
        ) as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
        writer.data[sampled] = True
        self.stats[sampled] = self.stats.get(sampled, 0) + 1

    def resolve(self, index, request):
        binding = (index, request["lane"])
        if binding in self.bindings and self.bindings[binding][0] != request["root"]:
            self.contexts.pop(binding, None)
        if request["model"] != "current":
            version = int(request["model"])
        elif binding in self.bindings and self.bindings[binding][0] == request["root"]:
            version = self.bindings[binding][1]
        else:
            version = self.published
        self.bindings[binding] = (request["root"], version)
        self.pending_versions.pop(request["root"][0], None)
        self.prune_models()
        return version

    def infer(self, jobs):
        if hasattr(self, "remote"):
            return self.remote.infer(jobs)
        return super().infer(jobs)

    def learn(self):
        if self.phase == "collect" or (
            self.phase == "self" and self.credit < self.config.batch
        ):
            return
        batch = self.training_batch()
        if not batch:
            return
        self.update(batch)
        self.credit = max(0, self.credit - len(batch))
        if self.stats["updates"] % self.config.publish_updates == 0:
            self.publish()
        if self.phase == "imitation":
            self.imitation_updates += 1
            if self.imitation_updates >= self.config.warmup_updates:
                self.phase = "self"
                self.credit = 0.0
                self.publish()

    def training_batch(self):
        anchor = bool(
            self.phase == "self"
            and self.anchors
            and self.config.batch > 1
            and (
                self.stats["opening_self_terminal"] < 128
                or self.stats["updates"] % 8 == 0
            )
        )
        keys = list(self.outcome_anchors)
        budget = self.config.value_game_budget
        if budget:
            keys = [
                k
                for k in keys
                if self.outcome_anchors[k].get("draws", 0)
                < min(
                    budget, 4 * (1 + len(self.outcome_anchors[k].get("prefixes", [])))
                )
            ]
        outcome = bool(
            self.phase == "self"
            and not self.config.freeze_board_value
            and keys
            and self.config.batch > 1 + int(anchor)
            and (len(self.outcome_anchors) >= 8 or self.stats["updates"] % 4 == 0)
        )
        rows = self.replay.batch(
            self.config.batch - int(anchor) - int(outcome),
            self.rng,
            demo_values=self.config.comparison and self.phase == "imitation",
            comparison=self.config.comparison,
            policy_only=bool(budget and self.phase == "self"),
            trajectory=bool(self.config.trajectory_fraction),
        )
        if rows and anchor:
            index = int(self.rng.integers(len(self.anchors)))
            if index not in self.anchor_cache:
                example = self.anchors[index]
                with Environment(1) as env:
                    env.call("restore", snapshot=example["environment"])
                    _, bundle = env.encode()
                    decisions = []
                    for prefix, choice in env.call(
                        "trace", id=0, command=example["command"]
                    ):
                        front, options = env.decode(0, prefix)
                        if front["count"] > 1:
                            target = np.zeros(front["count"], np.float32)
                            target[choice] = 1
                            decisions.append((options, target, 0.25))
                    if not decisions:
                        raise ValueError("示范锚点缺少非强制选择")
                    self.anchor_cache[index] = (
                        bundle,
                        decisions,
                        0.0,
                        0.0,
                        np.zeros(4, np.float32),
                        False,
                        False,
                        False,
                        False,
                        False,
                    )
            rows.append(self.anchor_cache[index])
        if rows and outcome:
            key = keys[int(self.rng.integers(len(keys)))]
            item = self.outcome_anchors[key]
            positions = [item["environment"], *item.get("prefixes", [])]
            if budget:
                count = item.get("draws", 0)
                index = count % len(positions)
                item["draws"] = count + 1
                self.stats["value_source_games"] += int(count == 0)
                self.stats["max_value_draws_per_record"] = max(
                    self.stats.get("max_value_draws_per_record", 0), count + 1
                )
            else:
                index = (
                    int(self.rng.integers(len(positions))) if len(positions) > 1 else 0
                )
            cache = self.outcome_cache.setdefault(key, {})
            if index not in cache:
                with Environment(1) as env:
                    env.call("restore", snapshot=positions[index])
                    info, bundle = env.encode()
                winner = item["winner"]
                value = (
                    0.0
                    if winner == "draw"
                    else (1.0 if winner == info["actor"] else -1.0)
                )
                cache[index] = (bundle, value)
            bundle, value = cache[index]
            demo = item["origin"] == "demo"
            weight = 0.25 if demo else min(1.0, len(self.outcome_anchors) / 8)
            rows.append(
                (
                    bundle,
                    [],
                    value,
                    weight,
                    np.zeros(4, np.float32),
                    False,
                    not demo,
                    False,
                    False,
                    demo,
                    (
                        "opening"
                        if item.get("natural")
                        else "curriculum" if "natural" in item else "unknown"
                    ),
                )
            )
        return rows

    def audit_prediction(self, game, mark, position):
        row = dict(
            game=game["id"],
            seed=game["seed"],
            mark=mark,
            position=position,
            recorded=time.time(),
        )
        with (self.directory / "opening-predictions.jsonl").open(
            "a", encoding="utf-8"
        ) as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")

    @torch.inference_mode()
    def reference_forecast(self, writer, record, position=None):
        from ..model import BoardValue, Network, collate_states

        sample = record.get("sample")
        if sample:
            bundle = sample["bundle"]
        else:
            # 整局留出不向学习器提供样本。只在登记参照时从相同开局重放到当前决策。
            with Environment(writer.game["seed"]) as env:
                env.call("replay", commands=writer.data["commands"])
                info, bundle = env.encode()
                if (info["actor"], info["ply"]) != (
                    record["comparison"]["actor"],
                    record["comparison"]["ply"],
                ):
                    raise ValueError("事前参照不是同一公开局面")
        tensors = collate_states([bundle], "cpu")
        references = {
            name: (1 + float(model.encode(*tensors)[1].item())) / 2
            for name, model in self.forecast_models.items()
        }
        if self.config.value_game_budget:
            public = Network.public_value_logit(tensors[0], tensors[1], tensors[5])
            references["public_only"] = (1 + float(public.tanh().item())) / 2
            if position is not None and hasattr(self.model, "board_value"):
                position["prior"] = public.item()
                position["x"] = BoardValue.features(
                    tensors[0], tensors[1], tensors[5], tensors[7]
                )[0].tolist()
                if "material_value_projection" in self.model._buffers:
                    counts = BoardValue.piece_counts(
                        tensors[0], tensors[1], tensors[5]
                    )[0]
                    position["pieces"] = {
                        int(i): int(counts[i])
                        for i in counts.nonzero().flatten().tolist()
                    }
        return references

    def remember_outcome(self, key, game, data, winner):
        # 长局的开中盘回放可能早于收盘被淘汰。每个来源仍只占一个抽样位，再在局内抽位置。
        moves = data.get("commands", [])
        milestones = (
            (64, 256, 768, 1536, 3072, 6144)
            if self.config.value_game_budget
            else (64, 256)
        )
        marks = [
            n
            for n in milestones
            if len(moves) >= n + 256 and game["opponent"] == "self"
        ]
        prefixes = data.get("value_prefixes", {})
        missing = [n for n in marks if str(n) not in prefixes]
        if missing and "start_id" not in game:
            # 兼容升级时已在途的自然开局；按真实棋谱补回此前经过的局面。
            with Environment(game["seed"]) as env:
                for i, command in enumerate(moves[: max(missing)], 1):
                    if env.call("apply", command=command).get("rejected"):
                        raise ValueError("终局棋谱无法恢复到原有前缀")
                    if i in missing:
                        prefixes[str(i)] = env.call("snapshot")
        self.outcome_anchors.pop(key, None)
        self.outcome_cache.pop(key, None)
        self.outcome_anchors[key] = dict(
            environment=data["last_value_position"],
            winner=winner,
            origin=game["opponent"],
            natural="start_id" not in game,
            prefixes=[prefixes[str(n)] for n in marks if str(n) in prefixes],
        )
        if len(self.outcome_anchors) > 32:
            oldest = next(iter(self.outcome_anchors))
            del self.outcome_anchors[oldest]
            self.outcome_cache.pop(oldest, None)

    def event(self, event):
        if event["type"] == "data":
            data = event["data"]
            if data["metadata"]["game"].get("holdout"):
                return
            self.replay.add(data)
            fresh = data["metadata"]["samples"] - data["credited"]
            data["credited"] = data["metadata"]["samples"]
            if self.config.comparison:
                count = data["metadata"].get("policy_samples", 0)
                policy_fresh = count - data.get("credited_policy", 0)
                self.credit += policy_fresh * self.config.sample_reuse
                self.stats["policy_positions"] += policy_fresh
                data["credited_policy"] = count
            else:
                self.credit += fresh * self.config.sample_reuse
            self.stats["samples"] += fresh
        elif event["type"] == "done":
            game = event["game"]
            if (
                self.config.audit_openings
                and game["opponent"] == "self"
                and "start_id" not in game
            ):
                row = dict(
                    game=game["id"],
                    seed=game["seed"],
                    holdout=bool(game.get("holdout")),
                    winner=event["winner"],
                    steps=event["steps"],
                    ply=event["ply"],
                    truncation=event["truncation"],
                    commands=event["data"]["commands"],
                    finished=time.time(),
                )
                if event["data"].get("terminal_policy"):
                    row["terminal_policy"] = event["data"]["terminal_policy"]
                with (self.directory / "opening-games.jsonl").open(
                    "a", encoding="utf-8"
                ) as out:
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
            forecasts = event.get("data", {}).get("forecasts")
            if forecasts:
                row = dict(
                    game=game["id"],
                    seed=game["seed"],
                    start_id=game.get("start_id"),
                    winner=event["winner"],
                    terminal_ply=event.get("ply"),
                    holdout=bool(game.get("holdout")),
                    forecasts=forecasts,
                )
                if "middle_checks" in event["data"]:
                    row["middle_checks"] = event["data"]["middle_checks"]
                with (self.directory / "value-forecasts.jsonl").open(
                    "a", encoding="utf-8"
                ) as output:
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
            position = (
                event.get("data", {}).get("last_value_position")
                if self.config.comparison
                else None
            )
            if (
                position
                and event["winner"] is not None
                and not game.get("holdout")
                and game["opponent"] in ("self", "demo")
            ):
                # 同一盘棋的多个课程起点只占一个来源位；真实输赢和公开编码跨重启可取回。
                source = str(game.get("start_id", game["id"])).split("/")[0]
                key = game["opponent"] + "/" + source
                if "start_id" not in game or not self.outcome_anchors.get(key, {}).get(
                    "natural"
                ):
                    self.remember_outcome(key, game, event["data"], event["winner"])
            if (
                game.get("holdout")
                and event["winner"] is not None
                and event["data"].get("value_positions")
            ):
                origin = game["opponent"]
                related = [r for r in self.value_holdout if r["origin"] == origin]
                if len(related) >= 16:
                    self.value_holdout.remove(related[0])
                self.value_holdout.append(
                    dict(
                        game=game["id"],
                        origin=origin,
                        winner=event["winner"],
                        states=event["data"]["value_positions"],
                    )
                )
            if "comparison_trial" in game:
                trial = game["comparison_trial"]
                arm = "b" if trial["chose_b"] else "a"
                self.stats["trial_" + arm + "_finished"] += int(
                    event["winner"] is not None
                )
                row = dict(
                    game=game["id"],
                    seed=game["seed"],
                    start_id=game.get("start_id"),
                    winner=event["winner"],
                    trial=trial,
                )
                with (self.directory / "comparison-trials.jsonl").open(
                    "a", encoding="utf-8"
                ) as output:
                    output.write(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
            if game["opponent"] == "demo":
                self.demonstration_inflight -= 1
            if event["winner"] is None:
                self.stats["truncated"] += 1
                reason = event.get("truncation", "command_limit")
                self.stats[
                    "ply_truncated" if reason == "ply_limit" else "command_truncated"
                ] += 1
                if game["opponent"] == "self":
                    self.boundary_target(event)
            else:
                self.stats["completed"] += 1
                if game["opponent"] == "demo":
                    self.stats["demonstrations"] += 1
                    self.warmup_collected += 1
                if game["opponent"] == "self":
                    self.stats["selfplay_terminal"] += 1
                    self.stats[
                        (
                            "curriculum_terminal"
                            if "start_id" in game
                            else "opening_self_terminal"
                        )
                    ] += 1
                    if not game.get("holdout"):
                        self.credit += self.config.batch
                    if not self.config.comparison and (
                        self.stats["selfplay_terminal"]
                        < self.config.bootstrap_after_games
                    ):
                        self.calibration.observe(
                            event["data"]["metadata"], self.config.calibration_games
                        )
                if game["opponent"] == "history":
                    self.pool.record(
                        game["version"], event["winner"] == 3 - game["learner"]
                    )
                if (
                    self.phase == "self"
                    and self.published > 0
                    and self.stats["completed"] % self.config.history_games == 0
                ):
                    self.archive(self.published)
                    self.pool.add(self.published, self.stats["completed"])
            if (
                self.phase == "collect"
                and self.warmup_collected >= self.config.warmup_games
                and self.demonstration_inflight == 0
            ):
                self.phase = (
                    "imitation"
                    if self.imitation_updates < self.config.warmup_updates
                    else "self"
                )

    def boundary_target(self, event):
        if self.config.comparison:
            # 对照训练首版只让真实终局监督价值，截断保留已观察到的策略与辅助事实。
            return
        value = None
        kind = "calibrated"
        version = None
        if self.stats["selfplay_terminal"] >= self.config.bootstrap_after_games:
            with Environment(event["game"]["seed"]) as env:
                env.call(
                    "restore",
                    snapshot=event["environment"],
                )
                info, bundle = env.encode()
                owner = ("boundary", event["game"]["id"])
                bits = self.infer(
                    [(self.published, Request("encode", info["key"], bundle), owner)]
                )[0]
                value = float(search_values(bits)[0])
                version = self.published
                kind = "bootstrap"
                self.contexts.pop(owner, None)
        else:
            value = self.calibration.predict(event["metrics"], event["actor"])
        if value is None:
            return
        target = {
            "kind": kind,
            "actor": event["actor"],
            "value": max(-0.98, min(0.98, value)),
            "weight": self.config.bootstrap_weight,
            "version": version,
            "source_games": self.stats["selfplay_terminal"],
        }
        metadata = event["data"]["metadata"]
        metadata["soft_target"] = target
        event["soft_target"] = target
        self.credit += self.config.batch

    def checkpoint_snapshot(self, workers, weights=None, *, frozen=None):
        # workers 与 GPU 状态取自同一保存屏障。未完成搜索从原命令 RNG 重算。
        for lanes in workers.values():
            for lane in lanes:
                self.event(
                    {
                        "type": "data",
                        "data": lane["buffer"],
                    }
                )
        # 只保存续局所需的环境与小型元数据，排除在途缓冲中的回放张量。
        compact_workers = (
            {
                worker: [
                    {
                        **lane,
                        "buffer": {**lane["buffer"], "chunks": [], "bytes": 0},
                    }
                    for lane in lanes
                ]
                for worker, lanes in workers.items()
            }
            if self.phase == "self"
            else {}
        )
        payload = {
            "format": self.config.checkpoint_format,
            "config": asdict(self.config),
            "phase": self.phase,
            "demonstration_inflight": self.demonstration_inflight,
            "warmup_collected": self.warmup_collected,
            "imitation_updates": self.imitation_updates,
            "calibration": self.calibration.snapshot(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": self.rng.bit_generator.state,
            "torch_rng": getattr(self, "remote_torch_rng", torch.get_rng_state()),
            "cuda_rng": (
                torch.cuda.get_rng_state_all()
                if self.device.type == "cuda"
                else getattr(self, "remote_cuda_rng", None)
            ),
            "stats": self.stats,
            "pool": self.pool.entries,
            "replay_saved": False,
            "replay": [],
            "published": self.published,
            "next_game": self.next_game,
            "weights": (
                self.weights.snapshot(self.live_versions())
                if weights is None
                else weights
            ),
            "credit": 0.0,
            "workers": compact_workers,
        }
        if self.config.comparison:
            payload["run_name"] = self.run_name
            if self.parent is not None:
                payload["parent"] = self.parent
            payload["starts"] = self.starts
            payload["value_holdout"] = self.value_holdout
            payload["anchors"] = self.anchors
            payload["outcome_anchors"] = self.outcome_anchors
            payload["audit_offsets"] = audit_offsets(self.directory)
            if self.config.trajectory_fraction:
                # 保存命令与行为概率，恢复时由裁判重建张量。已结算的标签不再赚取更新额度。
                payload["terminal_trajectories"] = [
                    dict(
                        game=g["metadata"]["game"]["id"],
                        seed=g["metadata"]["game"]["seed"],
                        winner=g["metadata"]["winner"],
                        commands=g["commands"],
                        terminal_policy=g["terminal_policy"],
                    )
                    for g in self.replay.games
                    if g.get("terminal_policy") and g["metadata"]["winner"] is not None
                ][-16:]
        # 固定模型、优化器和小型状态；周期保存不清空正在使用的内存题库。
        if frozen is None:
            return copy.deepcopy(payload)
        # GPU 所有者已复制可训练张量，发布版本在替换或淘汰前只读。
        for name in ("model", "optimizer", "weights"):
            payload.pop(name)
        return dict(
            copy.deepcopy(payload),
            model=frozen["model"],
            optimizer=frozen["optimizer"],
            weights=weights,
        )

    def write_checkpoint(self, payload):
        started = time.perf_counter()
        path = self.directory / "checkpoint.pt"
        torch.save(payload, path.with_suffix(".tmp"), pickle_module=CheckpointPickle)
        replace_saved_file(path.with_suffix(".tmp"), path)
        return time.perf_counter() - started, {e["version"] for e in payload["pool"]}

    def checkpoint(self, workers, weights=None):
        payload = self.checkpoint_snapshot(workers, weights)
        _, history = self.write_checkpoint(payload)
        clean_storage(self.directory, history)

    def run(self):
        from .pipeline import run

        return run(self)

    def status(self, status, start, initial, **extra):
        elapsed = time.perf_counter() - start
        value = {
            "status": status,
            **self.stats,
            "elapsed_seconds": elapsed,
            "phase": self.phase,
            "imitation_updates": self.imitation_updates,
            "warmup_collected": self.warmup_collected,
            "calibration": self.calibration.validation,
            "commands_per_second": (self.stats["commands"] - initial["commands"])
            / max(elapsed, 0.001),
            "published": self.published,
            "replay_bytes": self.replay.bytes,
            "replay_games": len(self.replay.games),
            "replay_limit_bytes": self.replay.max_bytes,
            "curriculum_positions": len(self.starts),
            "teacher_anchors": len(self.anchors),
            "outcome_anchor_sources": len(self.outcome_anchors),
            "value_holdout_games": len(self.value_holdout),
            "config": asdict(self.config),
            **extra,
        }
        if self.device.type == "cuda":
            value["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
        atomic_json(self.directory / "status.json", value)
        print(json.dumps(value), flush=True)
