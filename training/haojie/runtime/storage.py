"""有界内存回放、历史权重缓存和单个恢复点的文件管理。"""

import copyreg
import json
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch


def _array_storage(array):
    # 零拷贝交给 torch 的独立存储记录；加载时还原 NumPy，训练数据结构不变。
    return np.asarray, (torch.from_numpy(array),)


class CheckpointPickle:
    class Pickler(pickle.Pickler):
        # 仅作用于本次检查点，不修改进程全局的 NumPy 序列化行为。
        dispatch_table = {**copyreg.dispatch_table, np.ndarray: _array_storage}


def replace_saved_file(temporary, path):
    # Windows 读者短暂持有不共享删除的句柄时，原子替换须等读者关闭文件。
    deadline = time.monotonic() + 3
    while True:
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if (
                getattr(error, "winerror", None) not in (5, 32, 33)
                or time.monotonic() >= deadline
            ):
                raise
            time.sleep(0.05)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    replace_saved_file(temporary, path)


def bf16_bits(array):
    return torch.from_numpy(array).to(torch.bfloat16).view(torch.uint16).numpy()


def replay_float(array):
    # 浮点原始位只在组批时还原。整数索引始终独立。
    return (
        (array.astype(np.uint32) << 16).view(np.float32)
        if array.dtype == np.uint16
        else array
    )


@dataclass(slots=True)
class TrainingSample:
    state: tuple
    decisions: list
    wdl: np.ndarray
    value_weight: float
    auxiliary: np.ndarray
    aux_valid: bool
    terminal: bool
    bootstrap: bool


class GameBuffer:
    def __init__(self, game, previous=None):
        self.game = game
        self.samples = []
        self.data = previous or {
            "chunks": [],
            "commands": [],
            "bytes": 0,
            "credited": 0,
        }
        self.metadata = self.data.setdefault(
            "metadata",
            {
                "format": "entity-wdl-v5",
                "game": game,
                "samples": 0,
                "timeline": [],
                "winner": None,
                "steps": 0,
                "status": "running",
            },
        )
        if self.metadata.get("format") != "entity-wdl-v5":
            raise ValueError("轨迹格式不兼容，请新建训练目录")

    def sample(self, bundle, decisions, actor, ply, version):
        self.samples.append(
            (bundle, decisions, actor, ply, version, self.metadata["steps"])
        )

    def transition(self, info, command):
        self.metadata["steps"] += 1
        self.metadata["timeline"].append([info["ply"], *info["metrics"]])
        self.data["commands"].append(command)
        self.metadata["winner"] = info["winner"]
        self.metadata["status"] = (
            "terminal" if info["winner"] is not None else "running"
        )

    def flush(self):
        if self.samples:
            bundles, decisions, actors, plies, versions, steps = zip(*self.samples)
            states, records, owners, relations, entity_ids, record_ids = zip(*bundles)

            def offsets(arrays):
                return np.cumsum([0] + [len(a) for a in arrays])

            all_decisions = [d for sample in decisions for d in sample]
            options, targets, weights = (
                zip(*all_decisions) if all_decisions else ((), (), ())
            )
            chunk = dict(
                states=bf16_bits(np.concatenate(states)),
                records=bf16_bits(np.concatenate(records)),
                owners=np.concatenate(owners).astype(np.int32),
                relations=bf16_bits(
                    np.concatenate([r.reshape(-1, 8) for r in relations])
                ),
                state_ids=np.concatenate(entity_ids),
                record_ids=np.concatenate(record_ids),
                state_offsets=offsets(states),
                record_offsets=offsets(records),
                relation_offsets=np.cumsum([0] + [len(s) ** 2 for s in states]),
                decision_offsets=offsets(decisions),
                option_offsets=offsets([o[0] for o in options]),
                path_offsets=offsets([o[2] for o in options]),
                options=(
                    bf16_bits(np.concatenate([o[0] for o in options]))
                    if options
                    else np.empty((0, 11), np.uint16)
                ),
                option_ids=(
                    np.concatenate([o[1] for o in options])
                    if options
                    else np.empty((0, 22), np.int32)
                ),
                paths=(
                    np.concatenate([o[2] for o in options])
                    if options
                    else np.empty((0, 4), np.int32)
                ),
                targets=np.concatenate(targets) if targets else np.empty(0, np.float32),
                weights=np.asarray(weights),
                actors=np.asarray(actors),
                plies=np.asarray(plies),
                versions=np.asarray(versions),
                steps=np.asarray(steps),
            )
            self.data["chunks"].append(chunk)
            self.data["bytes"] += sum(a.nbytes for a in chunk.values())
            self.metadata["samples"] += len(self.samples)
            self.samples.clear()
        return self.data


class Replay:
    def __init__(self, capacity=256, games=None, max_bytes=8 * 1024**3):
        self.capacity = capacity
        self.max_bytes = max_bytes
        self.games = []
        self.bytes = 0
        for game in games or []:
            Replay.add(self, game)

    def add(self, game):
        if any(
            sum(a.nbytes for a in c.values()) > self.max_bytes for c in game["chunks"]
        ):
            raise ValueError("单个回放片段超过内存预算，请增大 --replay-mib")
        if not any(g is game for g in self.games):
            self.games.append(game)
        self.bytes = sum(g["bytes"] for g in self.games)
        while len(self.games) > self.capacity or self.bytes > self.max_bytes:
            old = self.games.pop(0)
            self.bytes -= old["bytes"]
            old["chunks"].clear()
            old["bytes"] = 0

    # 终局确认后，同一盘棋最多再向学习器贡献这么多个样本。
    terminal_reuse = 64

    def batch(self, size, rng):
        available = [
            g
            for g in self.games
            if g["chunks"]
            and (
                g["metadata"]["winner"] is None
                or g["metadata"].get("terminal_draws", 0) < self.terminal_reuse
            )
        ]
        result = []
        while available and len(result) < size:
            choice = int(rng.integers(len(available)))
            game = available[choice]
            meta = game["metadata"]
            chunk = game["chunks"][int(rng.integers(len(game["chunks"])))]
            i = int(rng.integers(len(chunk["actors"])))

            def segment(key, offsets, index=i):
                return chunk[key][chunk[offsets][index] : chunk[offsets][index + 1]]

            s = replay_float(segment("states", "state_offsets"))
            state = (
                s,
                replay_float(segment("records", "record_offsets")),
                segment("owners", "record_offsets"),
                replay_float(segment("relations", "relation_offsets")).reshape(
                    len(s), len(s), 8
                ),
                segment("state_ids", "state_offsets"),
                segment("record_ids", "record_offsets"),
            )
            decisions = [
                (
                    (
                        replay_float(segment("options", "option_offsets", d)),
                        segment("option_ids", "option_offsets", d),
                        segment("paths", "path_offsets", d),
                    ),
                    segment("targets", "option_offsets", d),
                    float(chunk["weights"][d]),
                )
                for d in range(
                    chunk["decision_offsets"][i], chunk["decision_offsets"][i + 1]
                )
            ]
            actor, ply, step = (
                int(chunk["actors"][i]),
                int(chunk["plies"][i]),
                int(chunk["steps"][i]),
            )
            winner = meta["winner"]
            terminal = winner is not None
            soft = meta.get("soft_target") if not terminal else None
            target = np.array([0.0, 1.0, 0.0], np.float32)
            weight = 0.0
            if terminal:
                target = np.eye(3, dtype=np.float32)[
                    1 if winner == "draw" else (0 if actor == winner else 2)
                ]
                weight = 1.0
                meta["terminal_draws"] = meta.get("terminal_draws", 0) + 1
                if meta["terminal_draws"] >= self.terminal_reuse:
                    available.pop(choice)
            elif soft:
                boundary = np.asarray(soft["wdl"], np.float32)
                if actor != soft["actor"]:
                    boundary = boundary[::-1]
                discount = 0.98 ** max(1, soft["ply"] - ply)
                target = (1 - discount) * target + discount * boundary
                weight = soft["weight"]
            timeline = meta["timeline"]
            future = next((v for v in timeline[step:] if v[0] >= ply + 2), None)
            aux = np.zeros(4, np.float32)
            if future:
                current = (
                    timeline[step - 1][1:]
                    if step
                    else meta["game"].get("initial_metrics", [0.0] * 4)
                )
                aux[:] = (np.asarray(future[1:]) - current) * (1 if actor == 1 else -1)
            result.append(
                TrainingSample(
                    state,
                    decisions,
                    target,
                    weight,
                    aux,
                    future is not None,
                    terminal,
                    soft is not None,
                )
            )
        return result


class Weights:
    """临时发布只在内存；历史文件按需读入 CPU 缓存。"""

    def __init__(self, directory, states=None, history=(), cache_bytes=256 * 1024**2):
        self.directory = Path(directory)
        self.states = OrderedDict(states or {})
        self.history = set(history)
        self.cache_bytes = cache_bytes

    def get(self, version):
        if version not in self.states:
            if version not in self.history:
                raise KeyError(f"临时模型 {version} 已无存活引用")
            self.states[version] = torch.load(
                self.directory / f"model-{version:08d}.pt",
                map_location="cpu",
                weights_only=True,
            )
        self.states.move_to_end(version)
        return self.states[version]

    def publish(self, version, model):
        self.states[version] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    def archive(self, version):
        if version not in self.history:
            path = self.directory / f"model-{version:08d}.pt"
            torch.save(self.get(version), path.with_suffix(".tmp"))
            replace_saved_file(path.with_suffix(".tmp"), path)
            self.history.add(version)

    def prune(self, live):
        for version in list(self.states):
            if version not in live and version not in self.history:
                del self.states[version]
        # 全部版本都在使用时没有可淘汰项，无需在每次换根时遍历权重张量。
        if self.states.keys() <= live:
            return
        size = sum(
            v.numel() * v.element_size()
            for s in self.states.values()
            for v in s.values()
        )
        for version in list(self.states):
            if size <= self.cache_bytes:
                break
            if version not in live:
                size -= sum(
                    v.numel() * v.element_size() for v in self.states[version].values()
                )
                del self.states[version]

    def snapshot(self, live):
        return {v: self.get(v) for v in live if v not in self.history}
