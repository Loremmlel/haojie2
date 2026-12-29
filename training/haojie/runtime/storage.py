"""有界内存回放、历史权重缓存和单个恢复点的文件管理。"""

import copyreg
import json
import math
import os
import pickle
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from itertools import islice
from operator import itemgetter
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from ..native import ACTION_FEATURES, RELATION_WIDTH
from .codec import zstd
from .config import Config
from .value_monitor import phase, record_teacher


def _array_storage(array):
    # 零拷贝交给 torch 的独立存储记录；加载时还原 NumPy，训练数据结构不变。
    return np.asarray, (torch.from_numpy(array),)


class PackedRecords:
    """预编码在途局的普通数据，避免每个数值都回到 Python 做张量存储判定。"""

    __slots__ = ("data",)

    def __init__(self, records):
        self.data = pickle.dumps(records, protocol=4)

    def unpack(self):
        return pickle.loads(self.data)

    def __reduce__(self):
        # 只引用标准库。普通 torch.load 仍直接得到原来的字典和列表。
        return pickle.loads, (self.data,)


class CheckpointPickle:
    class Pickler:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

        def dump(self, value):
            # 长局有数百万个普通字段。仅跳过确知不可能是张量存储的内置类型，
            # 其子类和其他对象仍由 torch.save 提供的 persistent_id 判定。
            plain = {list, dict, tuple, int, float, str, bool, bytes, type(None)}
            identify = self.persistent_id
            writer = pickle.Pickler(*self.args, **self.kwargs)
            writer.dispatch_table = {**copyreg.dispatch_table, np.ndarray: _array_storage}
            writer.persistent_id = lambda obj: None if type(obj) in plain else identify(obj)
            writer.dump(value)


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
    if array.dtype == np.uint16:
        return array
    return torch.from_numpy(array).to(torch.bfloat16).view(torch.uint16).numpy()


def _pack_bf16_steps(arrays, *, compress=True):
    if compress == 2:
        # 只压缩关系，int8 区别于历史 zlib 的 uint8 和未压缩的 uint16。
        pieces = [bf16_bits(a).ravel() for a in arrays]
        blobs = [zstd.compress(a, level=-1) for a in pieces]
        offsets = np.cumsum([0] + [len(b) for b in blobs], dtype=np.int64)
        if offsets[-1] < sum(p.nbytes for p in pieces):
            return np.frombuffer(b"".join(blobs), dtype=np.int8), offsets
        arrays, compress = pieces, False
    if not compress:
        # 高内存环境下跳过 zlib，直接按步连续存放 BF16 位模式，抽样零拷贝切片。
        pieces = [bf16_bits(a).ravel() for a in arrays]
        offsets = np.cumsum([0] + [p.size for p in pieces], dtype=np.int64)
        packed = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.uint16)
        return packed, offsets
    # 局部记录与关系矩阵含大量零值，按步无损压缩可缩小约 7 倍，抽样时只解单步。
    blobs = [zlib.compress(bf16_bits(a).ravel(), 1) for a in arrays]
    offsets = np.cumsum([0] + [len(b) for b in blobs], dtype=np.int64)
    packed = np.frombuffer(b"".join(blobs), dtype=np.uint8)
    return packed, offsets


def _unpack_bf16_step(packed, offsets, index, shape):
    if packed.dtype == np.uint16:
        return packed[offsets[index] : offsets[index + 1]].reshape(shape)
    codec = zstd if packed.dtype == np.int8 else zlib
    raw = codec.decompress(packed[offsets[index] : offsets[index + 1]])
    return np.frombuffer(bytearray(raw), dtype=np.uint16).reshape(shape)


def unpack_state(chunk, i):
    """按留存步解压状态，训练与离线验证共用相同的 BF16 和实体边界。"""
    a, b = chunk["state_offsets"][i : i + 2]
    c, d = chunk["record_offsets"][i : i + 2]
    n, m = int(b - a), int(d - c)
    return (
        _unpack_bf16_step(chunk["states"], chunk["state_blob_offsets"], i, (n, 128)),
        _unpack_bf16_step(chunk["records"], chunk["record_blob_offsets"], i, (m, 128)),
        chunk["owners"][c:d],
        _unpack_bf16_step(chunk["relations"], chunk["relation_blob_offsets"], i, (n, n, RELATION_WIDTH)),
        chunk["state_ids"][a:b],
        chunk["record_ids"][c:d],
    )


def _chunk_bytes(chunk):
    size = sum(a.nbytes for a in chunk.values())
    relations = chunk["relations"]
    if relations.dtype == np.int8:
        # 沿用原始 BF16 的淘汰顺序和容量。稀疏局面压缩得更多，不能因此延长抽样寿命。
        n = np.diff(chunk["state_offsets"])
        size += int(n @ n) * RELATION_WIDTH * 2 - relations.nbytes
    return size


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
    consistency: bool = False
    version: int = 0
    slow: bool = True
    decision: bool = False
    unit_targets: np.ndarray | None = None
    policy_weight: float = 1.
    course: bool = False
    proven: bool = False
    mixed: bool = False
    horizons: tuple[int, ...] = ()
    terminal_game: int | None = None

    def supervised(self):
        return (
            self.value_weight > 0
            or self.aux_valid
            or self.unit_targets is not None
            or any(weight > 0 for _, _, weight in self.decisions)
        )


class GameBuffer:
    format = "entity-wdl-v9"

    def __init__(self, game, previous=None, *, compress=True):
        self.game = game
        if compress == 2 and zstd is None:
            raise RuntimeError("关系压缩需要 backports.zstd 或 Python 3.14+，可用 --replay-compress 0 存原始数据")
        self.compress = compress
        self.samples = []
        self.data = (
            previous
            if previous is not None
            else {
                "chunks": [],
                "bytes": 0,
                "credited": 0,
                "metadata": {
                    "format": self.format,
                    "game": game,
                    "samples": 0,
                    "timeline": [],
                    "predictions": {},
                    "unit_keys": {},
                    "unit_hp": {},
                    "winner": None,
                    "steps": 0,
                    "status": "running",
                },
            }
        )
        self.metadata = self.data.get("metadata", {})
        if self.metadata.get("format") != self.format:
            raise ValueError("轨迹格式不兼容，请新建训练目录")

    def sample(self, bundle, decisions, actor, ply, *, version=0, slow=True, decision=None,
               wdl=None, unit_ids=(), proven=False, policy_weight=1., deep_q=None):
        # 首根 WDL 保留原视角。深搜逐根等权归到一号方，兼容回合内换人响应。
        if wdl is not None:
            self.metadata["predictions"].setdefault(int(ply), (actor, wdl))
            if (deep_q is not None and slow and not self.game.get("warmup")
                    and not self.game.get("course")):
                returns = self.metadata.setdefault("deep_predictions", {})
                total, count = returns.get(int(ply), (0., 0))
                returns[int(ply)] = (total + (deep_q if actor == 1 else -deep_q), count + 1)
        if not slow:
            if decisions and not proven:
                raise ValueError("短展不允许写入策略标签")
            if not self.game.get("warmup"):
                self.metadata["fast"] = self.metadata.get("fast", 0) + 1
        # 原生键绑定阵营和棋子身份。策反易主、死亡或同类新召唤都不继承原阵营的留存标签。
        keys = self.metadata["unit_keys"]
        units = np.zeros(len(bundle[0]), np.int32)
        for row, uid in enumerate(unit_ids, 3):
            if uid is not None:
                units[row] = keys.setdefault(uid, len(keys) + 1)
        self.samples.append((bundle, decisions, actor, ply, self.metadata["steps"],
                             version, slow, bool(decisions) if decision is None else decision,
                             units, policy_weight, proven))

    def transition(self, info):
        if "unit_hp" in info:
            keys = self.metadata["unit_keys"]
            # 对方历史席也记录公开换回合边界，不能退到下一条学习命令。
            self.metadata["unit_hp"][int(info["ply"])] = {
                keys[uid]: hp for uid, hp in info["unit_hp"].items() if uid in keys
            }
        self.metadata["steps"] += 1
        self.metadata["timeline"].append([info["ply"], *info["metrics"]])
        self.metadata["winner"] = info["winner"]
        self.metadata["status"] = (
            "terminal" if info["winner"] is not None else "running"
        )

    def flush(self):
        if self.samples:
            (bundles, decisions, actors, plies, steps, versions, slow, choices,
             units, policy_weights, proven) = zip(*self.samples)
            states, records, owners, relations, entity_ids, record_ids = zip(*bundles)

            def offsets(arrays):
                return np.cumsum([0] + [len(a) for a in arrays])

            all_decisions = [d for sample in decisions for d in sample]
            options, targets, weights = (
                zip(*all_decisions) if all_decisions else ((), (), ())
            )
            packed_states, state_blob_offsets = _pack_bf16_steps(states, compress=self.compress == 1)
            packed_records, record_blob_offsets = _pack_bf16_steps(records, compress=self.compress == 1)
            packed_relations, relation_blob_offsets = _pack_bf16_steps(relations, compress=self.compress)
            chunk = dict(
                states=packed_states,
                state_blob_offsets=state_blob_offsets,
                records=packed_records,
                record_blob_offsets=record_blob_offsets,
                owners=np.concatenate(owners, dtype=np.int32),
                relations=packed_relations,
                relation_blob_offsets=relation_blob_offsets,
                state_ids=np.concatenate(entity_ids),
                units=np.concatenate(units),
                policy_weights=np.asarray(policy_weights, np.float32),
                proven=np.asarray(proven, dtype=bool),
                record_ids=np.concatenate(record_ids),
                state_offsets=offsets(states),
                record_offsets=offsets(records),
                decision_offsets=offsets(decisions),
                option_offsets=offsets([o[0] for o in options]),
                path_offsets=offsets([o[2] for o in options]),
                options=(
                    bf16_bits(np.concatenate([o[0] for o in options]))
                    if options
                    else np.empty((0, ACTION_FEATURES), np.uint16)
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
                steps=np.asarray(steps),
                versions=np.asarray(versions, dtype=np.int64),
                slow=np.asarray(slow, dtype=bool),
                choices=np.asarray(choices, dtype=bool),
                policy_rows=np.flatnonzero([bool(d) for d in decisions]),
                # 同一步可先在途、再按终局抽样。去重位随片段释放，无需常驻全局位置表。
                sampled_sources=np.zeros(len(steps), np.uint8),
            )
            self.data["chunks"].append(chunk)
            self.data["bytes"] += _chunk_bytes(chunk)
            self.metadata["samples"] += len(self.samples)
            self.samples.clear()
        return self.data


def _consistency_target(meta, actor, ply, mix):
    """以 t+2 首根为准入条件，等权使用 t+1 至 t+6 已收到的学习席预测。"""
    predictions = meta["predictions"]
    anchor = predictions.get(ply + 2)
    if anchor is None:
        return None
    returns = meta.get("deep_predictions", {})
    sign = 1 if actor == 1 else -1
    horizons = []
    mixed = False
    wins = draws = losses = baseline = 0.
    calibrate = not meta["game"].get("endgame")
    raw_wins = raw_losses = 0.
    for offset in range(1, 7):
        future = ply + offset
        prediction = anchor if offset == 2 else predictions.get(future)
        if prediction is None:
            continue
        viewer, wdl = prediction
        win, draw, loss = wdl if viewer == actor else wdl[::-1]
        raw_win, raw_loss = win, loss
        if calibrate and win > 0 and loss > 0:
            # 只将非和棋条件下的胜负对数赔率除以 2。直接开方，保留小概率和原和棋质量。
            root_win, root_loss = math.sqrt(win), math.sqrt(loss)
            mass = (win + loss) / (root_win + root_loss)
            win, loss = mass * root_win, mass * root_loss
        baseline += win - loss
        if mix and (entry := returns.get(future)):
            # 每个时点按自己的和棋质量投影。深搜已在叶节点校准，不二次降温。
            q_sum, count = entry
            room = 1. - draw
            q = max(-room, min(room, sign * q_sum / count))
            raw = max(-room, min(room, (1. - mix) * (raw_win - raw_loss) + mix * q))
            raw_win, raw_loss = (room + raw) / 2, (room - raw) / 2
            value = (1. - mix) * (win - loss) + mix * q
            value = max(-room, min(room, value))
            win, loss = (room + value) / 2, (room - value) / 2
            mixed = True
        raw_wins += raw_win
        raw_losses += raw_loss
        horizons.append(offset)
        if offset == 2:
            short = win - loss
        wins += win
        draws += draw
        losses += loss

    total = len(horizons)
    target = np.array([wins / total, draws / total, losses / total], np.float32)
    if meta.get("value_monitor") is not None:
        actual = float(target[0]) - float(target[2])
        if mixed:
            record_teacher(meta, actor, baseline / total, actual)
        # 延长回传仍只统计覆盖了 t+4 或 t+6 的行。
        if 4 in horizons or 6 in horizons:
            record_teacher(meta, actor, short, actual, key="multistep")
        if calibrate:
            # 与实际标签同样先将两项分别转为 FP32，避免把舍入差计作校准收益。
            before = float(np.float32(raw_wins / total)) - float(np.float32(raw_losses / total))
            record_teacher(meta, actor, before, actual, key="calibration")
    return target, mixed, tuple(horizons)


class Replay:
    source_bits = {"terminal": 1, "truncated": 2, "running": 4, "course": 8}
    bootstrap_gamma = 0.98

    def __init__(
        self, capacity=256, games=None, max_bytes=2 * 1024**3, contributions=None,
        consistency_weight=0.05, spread=bool(Config.replay_spread)
    ):
        self.capacity = capacity
        self.consistency_weight = consistency_weight
        self.replay_spread = spread
        self.retention = {}
        self.max_bytes = max_bytes
        self.games = []
        # 每局两个片段前缀和，仅保存计数，既不持有样本数组也不进入检查点。
        self.offsets = {}
        self.terminal_masks = {}
        # 与 games 共用同一份压缩轨迹，按终局到达次序轮换。只在内存中持有。
        self.terminals = OrderedDict()
        self.bytes = 0
        self.by_phase = {}
        self.contributions = (
            contributions
            if contributions is not None
            else {
                source: dict(games=0, positions=0, draws=0, value_weight=0.0)
                for source in self.source_bits
            }
        )
        for game in games or []:
            Replay.add(self, game)

    def _rank_chunks(self, data, count):
        game = data["metadata"]["game"]
        if (not isinstance(game.get("id"), int)
                or game.get("warmup") or game.get("course") or game.get("endgame")):
            return
        # 在前 16 段内轮换起点。同一对先后手用相同偏移，不取用训练或对弈随机数。
        start = -(game["id"] // 2 % 16)
        index, ranks = self.retention.get(id(data), (start, []))
        for i in range(index, index + count):
            # 最低有效位把旧片段按间距 2、4、8……逐层减半。起点在最后一层。
            ranks.append(i & -i or math.inf)
        self.retention[id(data)] = index + count, ranks

    def _spread_slot(self, data):
        ranks = self.retention[id(data)][1]
        chunks = data["chunks"]
        # 保留覆盖最后四个半回合的片段，和收官抽样使用同一跨度。
        # 预算连这段也放不下时仍从最老一段裁起。每层并列也先裁旧段。
        tail = chunks[-1]["plies"][-1] - 3
        stop = bisect_left(chunks, tail, key=lambda c: c["plies"][-1])
        slot = ranks.index(min(ranks[:stop])) if stop else 0
        ranks.pop(slot)
        return slot

    def add(self, game):
        if game["metadata"].get("format") != GameBuffer.format:
            raise ValueError("回放格式不兼容，请使用 v9 轨迹")
        if not game["chunks"]:
            return
        rows, policies = self.offsets.get(id(game), ([0], [0]))
        appended = game["chunks"][len(rows) - 1:]
        sizes = [_chunk_bytes(c) for c in appended]
        if any(size > self.max_bytes for size in sizes):
            raise ValueError("单个回放片段超过内存预算，请增大 --replay-mib")
        if id(game) not in self.offsets:
            self.games.append(game)
            self.offsets[id(game)] = rows, policies
        if self.replay_spread and appended:
            self._rank_chunks(game, len(appended))
        for chunk in appended:
            rows.append(rows[-1] + len(chunk["actors"]))
            policies.append(policies[-1] + len(chunk["policy_rows"]))
        self.bytes += sum(sizes)
        meta = game["metadata"]
        if meta["winner"] is not None and not meta["game"].get("course"):
            self.terminals[id(game)] = game
        while len(self.games) > self.capacity:
            self._release(0)
        while self.bytes > self.max_bytes:
            # 先选占用最大的可裁剪长局。并列时优先最早入池的局。
            fattest = max(
                (g for g in self.games if len(g["chunks"]) > 1),
                key=lambda g: g["bytes"],
                default=None,
            )
            if fattest is None:
                self._release(0)
            else:
                chunks = fattest["chunks"]
                slot = self._spread_slot(fattest) if id(fattest) in self.retention else 0
                chunk = chunks.pop(slot)
                dropped = _chunk_bytes(chunk)
                rows, policies = self.offsets[id(fattest)]
                if id(fattest) in self.terminal_masks:
                    start = rows[slot] - rows[0]
                    stop = start + len(chunk["actors"])
                    self.terminal_masks[id(fattest)] = tuple(
                        np.concatenate((mask[:start], mask[stop:])) if slot else mask[stop:]
                        for mask in self.terminal_masks[id(fattest)]
                    )
                for ends in (rows, policies):
                    if slot:
                        # 只平移被裁片段前的累计量，后续所有差值保持不变。
                        delta = ends[slot + 1] - ends[slot]
                        for j in range(slot):
                            ends[j] += delta
                    ends.pop(slot)
                fattest["bytes"] -= dropped
                self.bytes -= dropped
                if "terminal_cap" in fattest:
                    # 首次抽取后被裁剪时，只能继续消费剩下的未见位置。
                    seen = fattest["metadata"].get("terminal_draws", 0)
                    masks = self.terminal_masks.get(id(fattest))
                    positions = self.offsets[id(fattest)][0]
                    left = int(np.count_nonzero(masks[0])) if masks else positions[-1] - positions[0]
                    if left:
                        fattest["terminal_cap"] = min(fattest["terminal_cap"], seen + left)
                    else:
                        self.discard(fattest)

    def discard(self, game):
        if id(game) in self.offsets:
            self._release(next(i for i, item in enumerate(self.games) if item is game))

    def _release(self, index):
        game = self.games.pop(index)
        del self.offsets[id(game)]
        self.retention.pop(id(game), None)
        self.terminal_masks.pop(id(game), None)
        self.terminals.pop(id(game), None)
        self.bytes -= game["bytes"]
        game["chunks"].clear()
        game["bytes"] = 0

    # 单遍轮换只用于有在途补批的正式学习。固定负载基准和旧版对照保留原轮换。
    split_terminals = True
    terminal_reuse = 128
    truncated_reuse = 32

    def terminal_limit(self, game):
        if game["metadata"]["game"].get("course"):
            return 32
        return game.get("terminal_cap", self.terminal_reuse)

    def start_single_pass(self, game):
        # 只对新完局设一次预算。已在课程阶段抽过的局依原额度收尾。
        if not game["metadata"].get("terminal_draws"):
            rows, _ = self.offsets[id(game)]
            game["terminal_cap"] = min(self.terminal_reuse * 2, rows[-1] - rows[0])

    @staticmethod
    def terminal_slots(size, population):
        # 默认批量 32 时每 8 局给一个席位，库存增加时加快消费。给策略及普通抽样留出空间。
        return min(population, size // 4, (population * size + 255) // 256)

    def _position(self, game, rng):
        chunks, meta = game["chunks"], game["metadata"]
        rows, _ = self.offsets[id(game)]
        size = rows[-1] - rows[0]
        if meta["winner"] is None:
            index = int(rng.integers(size))
        else:
            # 轮换全局、非强制、收官、全局。所有留存位置走完一遍再开始下一轮。
            # 终局不再追加位置。首次抽取时按留存顺序建表，裁剪与淘汰跟随片段一起处理。
            if id(game) not in self.terminal_masks:
                self.terminal_masks[id(game)] = (
                    np.ones(size, dtype=bool),
                    np.concatenate([c["choices"] for c in chunks]),
                    np.concatenate([c["plies"] for c in chunks]) >= meta["timeline"][-1][0] - 3,
                )
            masks = self.terminal_masks[id(game)]
            unseen = masks[0]
            if not unseen.any():
                unseen.fill(True)
            turn = meta.get("terminal_draws", 0) % 4
            eligible = unseen & masks[turn] if turn in (1, 2) else unseen
            options = np.flatnonzero(eligible)
            index = int(rng.choice(options if len(options) else np.flatnonzero(unseen)))
            unseen[index] = False
        index += rows[0]
        j = bisect_right(rows, index) - 1
        return chunks[j], index - rows[j]

    def batch(self, size, rng, *, balance=False, course_fraction=0., deep_value_mix=Config.deep_value_mix):
        result = []
        course_draws = 0
        terminal_phases = []
        # 真值只从轮转席进入，避免普通抽样再次抽中同一终局。另留四分之一批给在途策略。
        policy = []
        counts = [0]
        rotation = []
        terminal_weight = 1.
        pool = self.games
        policy_start = 0
        if balance and size >= 4:
            has_live = False
            for g in self.games:
                if (g["metadata"]["status"] == "running" and not g["metadata"]["game"].get("course")
                        and "soft_target" not in g["metadata"]):
                    has_live = True
                    _, ends = self.offsets[id(g)]
                    if ends[-1] > ends[0]:
                        policy.append(g)
                        counts.append(counts[-1] + ends[-1] - ends[0])
            if self.terminals:
                rest = [g for g in self.games if id(g) not in self.terminals]
                mixed = has_live and not course_fraction
                split = mixed and self.split_terminals and size >= 32
                population = len(self.terminals)
                if split:
                    # 默认批量每四局一席。小库存尽量跨两局，此后按单席递增。
                    # 队尾接收新局和刚抽过的局，延长同局两次抽取的间隔。
                    pool = rest
                    slots = min(population, size // 4, max(2, (population * size + 127) // 128))
                elif has_live or any(not g["metadata"]["game"].get("course") for g in rest):
                    pool = rest
                    slots = self.terminal_slots(size, population)
                else:
                    # 仅有终局或课程时仍能填批，耗尽前先各局取一次。
                    slots = min(size, population)
                rotation = list(islice(self.terminals.values(), slots))
                if split:
                    for game in rotation:
                        self.start_single_pass(game)
                if mixed:
                    terminal_weight = min(1., slots / (16 if split else min(4., size / 8)))
            policy_start = len(rotation) or min(2, size // 4)
        selected = set()
        while self.games and len(result) < size:
            picked = None
            if len(result) < len(rotation):
                game = rotation[len(result)]
                self.terminals.move_to_end(id(game))
            else:
                game = pool[int(rng.integers(len(pool)))]
            if policy_start <= len(result) < policy_start + size // 4 and policy:
                for _ in range(8):
                    # 同一个随机序号，按局和片段两次定位；跳过无策略的空段。
                    rank = int(rng.integers(counts[-1]))
                    j = bisect_right(counts, rank) - 1
                    g = policy[j]
                    _, ends = self.offsets[id(g)]
                    rank += ends[0] - counts[j]
                    k = bisect_right(ends, rank) - 1
                    c = g["chunks"][k]
                    i = int(c["policy_rows"][rank - ends[k]])
                    key = (id(c), i)
                    if key not in selected:
                        selected.add(key)
                        game = g
                        picked = (c, i)
                        break
            # 逐行约束份额。若真实回放在采样中途耗尽，返回的短批也不能全是人工局。
            if (game["metadata"]["game"].get("course")
                    and course_draws + 1 > (len(result) + 1) * course_fraction):
                ordinary = [g for g in pool if not g["metadata"]["game"].get("course")]
                if not ordinary:
                    break
                game = ordinary[int(rng.integers(len(ordinary)))]
            meta = game["metadata"]
            course = bool(meta["game"].get("course"))
            course_draws += int(course)
            chunk, i = picked or self._position(game, rng)

            def segment(key, offsets, index=i, chunk=chunk):
                return chunk[key][chunk[offsets][index] : chunk[offsets][index + 1]]

            state = unpack_state(chunk, i)
            decisions = [
                (
                    (
                        segment("options", "option_offsets", d),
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
            allow_soft = chunk["slow"][i] and not meta["game"].get("warmup") and not course
            soft = meta.get("soft_target") if not terminal and allow_soft else None
            target = np.array([0.0, 1.0, 0.0], np.float32)
            weight = 0.0
            consistency = False
            mixed = False
            horizons = ()
            exhausted = False
            if terminal:
                target = np.eye(3, dtype=np.float32)[
                    1 if winner == "draw" else (0 if actor == winner else 2)
                ]
                weight = 0.25 if course else terminal_weight
                meta["terminal_draws"] = meta.get("terminal_draws", 0) + 1
                exhausted = meta["terminal_draws"] >= self.terminal_limit(game)
            elif soft or meta["status"] == "truncated":
                if soft:
                    boundary = np.asarray(soft["wdl"], np.float32)
                    target = boundary if actor == soft["actor"] else boundary[::-1]
                    discount = self.bootstrap_gamma ** max(0, soft["ply"] - ply)
                    weight = soft["weight"] * discount
                meta["truncated_draws"] = meta.get("truncated_draws", 0) + 1
                exhausted = meta["truncated_draws"] >= self.truncated_reuse
            elif (
                allow_soft
                and self.consistency_weight
                and (future_target := _consistency_target(meta, actor, ply, deep_value_mix))
            ):
                target, mixed, horizons = future_target
                weight = self.consistency_weight
                consistency = True
            if exhausted:
                self.discard(game)
                if pool is not self.games and (course or not terminal):
                    pool = [g for g in pool if g is not game] or self.games
            timeline = meta["timeline"]
            index = bisect_left(timeline, ply + 2, lo=step, key=itemgetter(0))
            future = timeline[index] if index < len(timeline) else None
            aux = np.zeros(4, np.float32)
            if future:
                current = timeline[step - 1][1:] if step else meta.get("initial_metrics", [0.0] * 4)
                aux[:] = (np.asarray(future[1:]) - current) * (1 if actor == 1 else -1)
            unit_targets = None
            if (hp := meta["unit_hp"].get(ply + 2)) is not None:
                units = segment("units", "state_offsets")
                rows = np.flatnonzero(units)
                if len(rows):
                    unit_targets = np.full((len(state[0]), 2), -1., np.float32)
                    for j in rows:
                        key = int(units[j])
                        unit_targets[j] = (key in hp, hp.get(key, 0.))
            sample = TrainingSample(
                state,
                decisions,
                target,
                weight,
                aux,
                future is not None,
                terminal,
                soft is not None,
                consistency,
                int(chunk["versions"][i]),
                bool(chunk["slow"][i]),
                bool(chunk["choices"][i]),
                unit_targets,
                float(chunk["policy_weights"][i]),
                course,
                bool(chunk["proven"][i]),
                mixed,
                horizons,
                terminal_game=meta["game"].get("id") if terminal and not course else None,
            )
            if sample.supervised():
                source = "course" if course else (
                    "terminal" if terminal else "truncated" if soft else meta["status"]
                )
                bit = self.source_bits[source]
                totals = self.contributions[source]
                if not meta.get("sampled_sources", 0) & bit:
                    totals["games"] += 1
                    meta["sampled_sources"] = meta.get("sampled_sources", 0) | bit
                if not chunk["sampled_sources"][i] & bit:
                    totals["positions"] += 1
                    chunk["sampled_sources"][i] |= bit
                totals["draws"] += 1
                totals["value_weight"] += weight
                # 与内存回放同时重建。只统计真正有监督的抽取，分开真值和两类软目标。
                key = phase(ply)
                if key not in self.by_phase:
                    self.by_phase[key] = dict(supervised=0, policy=0, terminal=0,
                                              consistency=0, bootstrap=0, value_weight=0.,
                                              terminal_games=0, terminal_plies=0, final_four=0,
                                              terminal_mass=0., terminal_game_mass_sq=0.,
                                              terminal_p1_score=0., terminal_p1_mass=0.)
                stats = self.by_phase[key]
                stats["supervised"] += 1
                stats["policy"] += int(bool(decisions) and sample.policy_weight > 0)
                stats["terminal"] += int(terminal and not course)
                stats["consistency"] += int(consistency)
                stats["bootstrap"] += int(soft is not None)
                stats["value_weight"] += weight
                if terminal and not course:
                    # 仅随已完成对局留在内存。分开统计重复抽取、不同局和不同半回合。
                    seen = game.setdefault("terminal_phases", {}).setdefault(key, dict(plies=set(), mass=0.))
                    # 按局和按实际监督系数分别统计一号方胜分，避免把同局多行当成不同终局。
                    p1 = .5 if winner == "draw" else float(winner == 1)
                    if not seen["plies"]:
                        stats["terminal_games"] += 1
                        stats["terminal_p1_score"] += p1
                    stats["terminal_plies"] += int(ply not in seen["plies"])
                    stats["final_four"] += int(ply >= timeline[-1][0] - 3)
                    seen["plies"].add(ply)
                    terminal_phases.append((stats, seen, weight, p1))
            result.append(sample)
        if terminal_phases:
            # 真值项在批内按有标签行数归一，课程行参与分母。平方和仅用于整段进程累计。
            count = sum(s.terminal for s in result)
            for stats, seen, weight, p1 in terminal_phases:
                mass = weight / count
                stats["terminal_mass"] += mass
                stats["terminal_p1_mass"] += mass * p1
                stats["terminal_game_mass_sq"] += mass * (2 * seen["mass"] + mass)
                seen["mass"] += mass
        return result


def weight_storage(parameters, device, *, pinned=False):
    # CPU 换入、设备缓存和图槽必须共用布局。小头有奇数个 BF16，直接紧排会让
    # 后续矩阵地址失去对齐，改变矩阵乘实现和舍入结果。填充区清零，不写入未初始化数据。
    spans = [(p.numel() + 127) // 128 * 128 for p in parameters]
    flat = torch.zeros(sum(spans), dtype=torch.bfloat16, device=device, pin_memory=pinned)
    views = []
    offset = 0
    for param, span in zip(parameters, spans, strict=True):
        views.append(flat.narrow(0, offset, param.numel()).view_as(param))
        offset += span
    return flat, tuple(views)


class Weights:
    """临时发布只在内存；历史文件按需读入 CPU 缓存。"""

    def __init__(
        self,
        directory,
        states=None,
        history=(),
        cache_bytes=256 * 1024**2,
        *,
        resident=None,
    ):
        self.directory = Path(directory)
        self.states = OrderedDict(states or {})
        self.history = set(history)
        self.cache_bytes = cache_bytes
        self.resident = resident if resident is not None else {}
        self.packed = {}
        self.heads = {}
        self.sizes = {}
        self.disk_reads = 0

    def get(self, version):
        if version not in self.states and version in self.resident:
            self.publish(version, self.resident[version])
        if version not in self.states:
            if version not in self.history:
                raise KeyError(f"临时模型 {version} 已无存活引用")
            self.states[version] = torch.load(
                self.directory / f"model-{version:08d}.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.disk_reads += 1
        self.states.move_to_end(version)
        return self.states[version]

    def publish(self, version, model):
        self._forget(version)
        self.states[version] = {
            k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
        }

    def _forget(self, version):
        self.states.pop(version, None)
        self.packed.pop(version, None)
        self.heads.pop(version, None)
        self.sizes.pop(version, None)

    def prepare(self, version, template):
        """按目标网络的参数顺序打包一次，重复切入时只传输一段连续 BF16。"""
        from ..model import ModelConfig, Network

        state = self.get(version)
        if version in self.packed:
            return self.packed[version]
        state = Network.upgrade_weights(state, frozen=True)
        marker = Network.current_marker(state)
        params = dict(template.named_parameters())
        if (
            marker != template._marker_key
            or state.keys() != params.keys() | {marker}
            or ModelConfig(*state[marker].tolist()) != template.config
            or any(state[k].shape != v.shape for k, v in params.items())
        ):
            raise ValueError("冻结权重与当前网络布局不符")
        flat, tensors = weight_storage(
            params.values(), "cpu", pinned=template.state.weight.device.type != "cpu"
        )
        # 各版本独占不可变存储，保留在途异步拷贝的源。归档只在内存中升级，不写回文件。
        views = {marker: state[marker]}
        for name, tensor in zip(params, tensors, strict=True):
            views[name] = tensor.copy_(state[name])
        self.states[version] = views
        self.sizes[version] = flat.nbytes + state[marker].nbytes
        self.packed[version] = flat
        return flat

    def archive(self, version):
        if version not in self.history:
            path = self.directory / f"model-{version:08d}.pt"
            torch.save(self.get(version), path.with_suffix(".tmp"))
            replace_saved_file(path.with_suffix(".tmp"), path)
            self.history.add(version)

    def prune(self, live):
        for version in list(self.states):
            if version not in live and version not in self.history:
                self._forget(version)
        # 全部版本都在使用时没有可淘汰项，无需在每次换根时遍历权重张量。
        if self.states.keys() <= live:
            return
        for key, state in self.states.items():
            if key not in self.sizes:
                self.sizes[key] = sum(v.numel() * v.element_size() for v in state.values())
        size = sum(self.sizes.values())
        for version in list(self.states):
            if size <= self.cache_bytes:
                break
            if version not in live:
                size -= self.sizes[version]
                self._forget(version)

    def snapshot(self, live):
        return {v: self.get(v) for v in live if v not in self.history}
