"""有界内存回放、历史权重缓存和单个恢复点的文件管理。"""

import copyreg
import json
import os
import pickle
import shutil
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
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


AUDIT_FILES = (
    "comparison-examples.jsonl",
    "comparison-trials.jsonl",
    "value-forecasts.jsonl",
    "comparison-audit.jsonl",
    "search-preferences.jsonl",
    "opening-predictions.jsonl",
    "opening-games.jsonl",
)


def audit_offsets(directory):
    return {
        name: (directory / name).stat().st_size if (directory / name).exists() else 0
        for name in AUDIT_FILES
    }


def restore_audits(directory, offsets):
    # 意外断电前可能已经记了尚未保存的分歧。保留这些原始字节，续训从同一保存边界计数。
    # 旧版从未写过逐根策略偏好，首次升级后若在保存前退出，它的有效边界仍是零。
    offsets = {"search-preferences.jsonl": 0, **offsets}
    for name in AUDIT_FILES:
        path = directory / name
        if name in offsets and path.exists() and path.stat().st_size > offsets[name]:
            with path.open("r+b") as stream, tempfile.NamedTemporaryFile(
                dir=directory,
                prefix=path.stem + "-after-save-",
                suffix=".jsonl",
                delete=False,
            ) as tail:
                stream.seek(offsets[name])
                shutil.copyfileobj(stream, tail)
                tail.flush()
                os.fsync(tail.fileno())
                stream.truncate(offsets[name])


def bf16_bits(array):
    return torch.from_numpy(array).to(torch.bfloat16).view(torch.uint16).numpy()


def replay_float(array):
    # 旧回放的 FP32 数组仍可直接读取。角色与棋种编号都能由 BF16 精确表示。
    return (
        (array.astype(np.uint32) << 16).view(np.float32)
        if array.dtype == np.uint16
        else array
    )


class GameBuffer:
    def __init__(self, game, previous=None, *, comparison=False):
        self.game = game
        self.comparison = comparison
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
                "format": "autoregressive-v2",
                "game": game,
                "samples": 0,
                "timeline": [],
                "winner": None,
                "steps": 0,
                "status": "running",
            },
        )
        if self.metadata.get("format") != "autoregressive-v2":
            raise ValueError("轨迹格式不兼容，请新建训练目录")

    def sample(
        self,
        bundle,
        decisions,
        actor,
        ply,
        version,
        teacher_prefixes=0,
        *,
        keep_value=False,
        feedback=None,
        step=None,
    ):
        if decisions or keep_value:
            self.samples.append(
                (
                    bundle,
                    decisions,
                    actor,
                    ply,
                    version,
                    self.metadata["steps"] if step is None else step,
                    teacher_prefixes,
                    feedback,
                )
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
            (
                bundles,
                decisions,
                actors,
                plies,
                versions,
                steps,
                teacher_prefixes,
                feedback,
            ) = zip(*self.samples)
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
                teacher_prefixes=np.asarray(teacher_prefixes, dtype=np.int32),
            )
            if any(item is not None for item in feedback):
                chunk["trajectory_feedback"] = np.asarray(
                    [item if item is not None else (0, 0, 0) for item in feedback],
                    np.float32,
                )
                chunk["trajectory_rows"] = np.flatnonzero(
                    chunk["trajectory_feedback"][:, 2] > 0
                ).astype(np.int32)
            self.data["chunks"].append(chunk)
            if self.comparison:
                chunk["policy_rows"] = np.flatnonzero(
                    np.diff(chunk["decision_offsets"])
                ).astype(np.int32)
                self.metadata["policy_samples"] = self.metadata.get(
                    "policy_samples", 0
                ) + len(chunk["policy_rows"])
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

    def batch(
        self,
        size,
        rng,
        *,
        demo_values=False,
        comparison=False,
        policy_only=False,
        trajectory=False,
    ):
        available = []
        for game in self.games:
            chunks, meta = game["chunks"], game["metadata"]
            only_policy = (
                policy_only
                or comparison
                and not (
                    meta["winner"] is not None
                    and (meta["game"]["opponent"] == "self" or demo_values)
                )
            )
            if only_policy:
                chunks = [c for c in chunks if len(c["policy_rows"])]
            if chunks:
                available.append((chunks, meta, "policy" if only_policy else "all"))
        if not available:
            return []
        terminal = [
            p
            for p in available
            if not policy_only
            and p[1]["winner"] is not None
            and p[1]["game"]["opponent"] == "self"
        ]
        if trajectory:
            terminal = []
            for chunks, meta, _ in available:
                if meta["winner"] is None or meta["game"]["opponent"] != "self":
                    continue
                settled = [c for c in chunks if "trajectory_feedback" in c]
                if settled:
                    terminal.append((settled, meta, "trajectory"))
        result = []
        prioritized = size
        if comparison:
            # 同一来源棋谱切出的多个起点仍属同一来源。先有多局胜负，才把半批给终局。
            origins = {
                str(m["game"].get("start_id", m["game"]["id"])).split("/")[0]
                for _, m, _ in terminal
            }
            prioritized = min(
                size, 2 * (size * len(origins) // (16 if trajectory else 32))
            )
        for sample_index in range(size):
            population = (
                terminal
                if terminal and sample_index < prioritized and sample_index % 2 == 0
                else available
            )
            chunks, meta, selection = population[int(rng.integers(len(population)))]
            data = chunks[int(rng.integers(len(chunks)))]
            if selection == "trajectory":
                positions = data.get("trajectory_rows")
                if positions is None:
                    positions = np.flatnonzero(data["trajectory_feedback"][:, 2] > 0)
                i = int(positions[int(rng.integers(len(positions)))])
            elif selection == "policy":
                i = int(
                    data["policy_rows"][int(rng.integers(len(data["policy_rows"])))]
                )
            else:
                i = int(rng.integers(len(data["actors"])))

            def segment(key, offsets, index=i):
                return data[key][data[offsets][index] : data[offsets][index + 1]]

            states = replay_float(segment("states", "state_offsets"))
            bundle = (
                states,
                replay_float(segment("records", "record_offsets")),
                segment("owners", "record_offsets"),
                replay_float(segment("relations", "relation_offsets")).reshape(
                    len(states), len(states), 8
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
                    float(data["weights"][d]),
                )
                for d in range(
                    data["decision_offsets"][i], data["decision_offsets"][i + 1]
                )
            ]
            actor = int(data["actors"][i])
            winner = meta["winner"]
            valid = (
                not policy_only
                and winner is not None
                and meta["game"]["opponent"] == "self"
            )
            value = (
                0.0 if winner in (None, "draw") else (1.0 if winner == actor else -1.0)
            )
            demo_value = (
                demo_values
                and winner is not None
                and meta["game"]["opponent"] == "demo"
            )
            value_weight = 1.0 if valid or demo_value else 0.0
            soft = (
                meta.get("soft_target")
                if not policy_only
                and meta["game"]["opponent"] == "self"
                and winner is None
                else None
            )
            if soft:
                value = soft["value"] * (1 if actor == soft["actor"] else -1)
                value_weight = soft["weight"]
            timeline = meta["timeline"]
            step = int(data["steps"][i])
            future = (
                None
                if trajectory
                else next(
                    (v for v in timeline[step:] if v[0] >= data["plies"][i] + 2), None
                )
            )
            current = (
                None
                if trajectory
                else (
                    timeline[step - 1][1:]
                    if step
                    else meta["game"].get("initial_metrics", [0.0] * 4)
                )
            )
            aux = (
                ((np.asarray(future[1:]) - current) * (1 if actor == 1 else -1)).astype(
                    np.float32
                )
                if future
                else np.zeros(4, np.float32)
            )
            result.append(
                (
                    bundle,
                    decisions,
                    value,
                    value_weight,
                    aux,
                    future is not None,
                    valid,
                    soft is not None,
                    (
                        bool(data["teacher_prefixes"][i])
                        if "teacher_prefixes" in data
                        else False
                    ),
                    demo_value,
                    "curriculum" if "start_id" in meta["game"] else "opening",
                    *(
                        (data["trajectory_feedback"][i],)
                        if "trajectory_feedback" in data
                        and data["trajectory_feedback"][i, 2] > 0
                        else ()
                    ),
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


def clean_storage(directory, history):
    """恢复点成功后，清理不属于已保存历史池的孤立归档。"""
    directory = Path(directory).resolve()
    models = directory / "models"
    if not models.is_symlink() and models.resolve().parent == directory:
        for path in models.glob("model-*.pt"):
            version = path.stem.removeprefix("model-")
            if version.isdigit() and int(version) not in history:
                path.unlink()
