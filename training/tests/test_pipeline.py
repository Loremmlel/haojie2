"""原生池与冻结 Python 参考差分；只验正确性，不在测试阶段比较性能。"""

import copy
import ctypes
import io
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.model import collate_states, collate_options
from training.haojie.runtime.config import Config
from training.haojie.runtime.trainer import Trainer
from training.haojie.runtime.storage import GameBuffer
from training.tests.test_training import bundle
from training.tests import reference_search


def feedback(op, count):
    # 使用 BF16 可精确表示的非均匀反馈，覆盖价值和条件概率。
    if op == "value":
        return feedback("encode", 1)[:1]
    values = (
        np.array([0.125, 0, 0, 0, 0], np.float32)
        if op == "encode"
        else ((np.arange(count, dtype=np.float32) % 7 - 3) / 16)
    )
    return (values.view(np.uint32) >> 16).astype(np.uint16)


def decoded(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def oracle_command(environment, rng, config, game, step):
    deep = rng.random() < config.full_fraction
    generator = reference_search.search(
        environment,
        rng,
        simulations=config.simulations if deep else config.fast_simulations,
        depth=config.depth,
        noise=game["opponent"] != "evaluation",
    )
    requests, reply = [], None
    while True:
        try:
            request = next(generator) if reply is None else generator.send(reply)
        except StopIteration as result:
            root, policy, version = result.value
            break
        bits = feedback(request.op, len(request.arrays[0]))
        requests.append(
            (request.op, request.context, tuple(a.copy() for a in request.arrays), bits)
        )
        reply = decoded(bits), 17
    if config.temperature == 0:
        chosen = int(np.argmax(policy))
    else:
        probability = np.power(policy.astype(np.float64), 1 / config.temperature)
        probability /= probability.sum()
        chosen = int(rng.choice(len(probability), p=probability))
    decisions = root.supervision(policy) if deep else []
    teacher_prefixes = 0
    if (
        root.bundle is not None
        and config.teacher_label_interval
        and (game["id"] + step) % config.teacher_label_interval == 0
    ):
        environment.call("teacher-restore", teacher=None)
        advice = environment.call("teacher-next", difficulty="easy")["command"]
        for prefix, index in environment.call("trace", command=advice):
            front, options = environment.decode(0, prefix)
            if front["count"] > 1:
                label = np.zeros(front["count"], np.float32)
                label[index] = 1
                decisions.append((options, label, 0.5))
                teacher_prefixes += 1
    info = environment.call("apply", command=root.edges[chosen].command)
    return {
        "requests": requests,
        "teacher_prefixes": teacher_prefixes,
        "info": info,
        "root": root,
        "policy": policy,
        "sample": (
            (
                root.bundle,
                decisions,
                root.info["actor"],
                root.info["ply"],
                version,
            )
            if decisions
            else None
        ),
        "rng": copy.deepcopy(rng.bit_generator.state),
    }


def next_record(pool, check=None):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        records = pool.take_records()
        if records:
            if len(records) != 1:
                raise AssertionError("该验收每次只推进一局")
            return records[0]
        batch = pool.take_requests(wait_ms=2)
        if batch is None:
            continue
        try:
            outputs = [
                check(r) if check else feedback(r.op, len(r.arrays[0]))
                for r in batch.requests
            ]
            batch.reply(outputs, [17] * len(outputs))
        except BaseException:
            # 保留差分首错，同时完成原生批次的所有权交接。
            batch.reply(
                [feedback(r.op, len(r.arrays[0])) for r in batch.requests],
                [17] * len(batch.requests),
            )
            raise
        finally:
            batch.close()
    raise TimeoutError("原生搜索未提交完整命令")


def paused_snapshot(pool):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if pool.barrier()["ready"]:
            return pool.snapshot()
        time.sleep(0.001)
    raise TimeoutError("原生池暂停屏障未完成")


class PipelineTests(unittest.TestCase):
    def test_two_waves_hold_independent_request_arrays(self):
        cfg = Config(
            device="cpu",
            workers=1,
            games_per_worker=2,
            simulations=2,
            fast_simulations=2,
        )
        with NativePool(cfg) as pool, Environment(91) as env:
            for cmd in (
                {"type": "summon", "ultimate": False},
                {"type": "summon", "ultimate": False},
                {"type": "begin"},
            ):
                env.call("apply", command=cmd)
            state = env.call("snapshot")
            batches = []
            for lane in range(2):
                pool.assign(
                    lane,
                    dict(id=lane, seed=91, opponent="self"),
                    {"environment": state},
                )
                batch = pool.take_requests(1, 1000, slot=lane)
                self.assertIsNotNone(batch)
                batches.append(batch)
            for batch in reversed(batches):
                with batch:
                    req = batch.requests[0]
                    self.assertEqual(req.lane, batch.slot)
                    self.assertEqual(len(req.key), 64)
                    batch.reply([feedback(req.op, len(req.arrays[0]))], [7])

    def test_native_packing_matches_tensor_inputs(self):
        device = torch.device("cpu")
        packer = PackedInputs(device)
        checked = set()

        def verify(request):
            tensors = packer.pack([request])
            expected = (
                collate_states([request.arrays], device)
                if request.op == "encode"
                else collate_options([request.arrays[0]], device)
            )
            self.assertEqual(len(tensors), len(expected))
            for actual, original in zip(tensors, expected):
                torch.testing.assert_close(actual, original, rtol=0, atol=0)
            checked.add(request.op)
            return feedback(request.op, len(request.arrays[0]))

        config = Config(
            device="cpu",
            workers=1,
            games_per_worker=1,
            simulations=2,
            fast_simulations=2,
            depth=2,
        )
        with Environment(91) as env, NativePool(config) as pool:
            for cmd in (
                {"type": "summon", "ultimate": False},
                {"type": "summon", "ultimate": False},
                {"type": "begin"},
            ):
                env.call("apply", command=cmd)
            pool.assign(
                0,
                dict(id=0, seed=91, opponent="self"),
                {"environment": env.call("snapshot")},
            )
            for _ in range(6):
                record = next_record(pool, verify)
                pool.ack_records([0])
                if checked == {"encode", "decode"} or record.get("done"):
                    break
        self.assertEqual(checked, {"encode", "decode"})

    def test_comparison_public_search_ignores_private_environment_random_state(self):
        with Environment(91) as env:
            for command in (
                {"type": "summon", "ultimate": False},
                {"type": "summon", "ultimate": False},
                {"type": "begin"},
            ):
                env.call("apply", command=command)
            snapshot = env.call("snapshot")
        config = Config(
            workers=1,
            games_per_worker=1,
            recipe="comparison",
            simulations=16,
            full_fraction=1,
            depth=8,
            reply_interval=7,
            confirm_reversals=1,
            teacher_label_interval=0,
            temperature=0,
        )
        outputs = []
        for seed in (103, 109):
            game = dict(
                id=6,
                seed=seed,
                search_seed=988,
                learner=1,
                opponent="self",
                ply_limit=0,
            )
            board = {
                **snapshot,
                "state": {**snapshot["state"], "seed": seed, "rng": seed},
            }
            with NativePool(config, audit=True) as pool:
                pool.assign(
                    0,
                    game,
                    dict(environment=board, steps=0, teacher=None, root_version=None),
                )
                rec = next_record(pool)
                note = rec["comparison"]
                self.assertTrue(note["reply_attempted"])
                self.assertEqual(note["root_value"], 0.125)
                outputs.append(
                    (
                        rec["command"],
                        note,
                        rec["audit"]["edges"],
                        rec["audit"]["rng_after"],
                    )
                )
        self.assertEqual(outputs[0], outputs[1])

    def test_compact_leaf_matches_full_public_rows_visits_and_private_seed_boundary(
        self,
    ):
        with Environment(91) as env:
            for cmd in ({"type": "summon", "ultimate": False},) * 2 + (
                {"type": "begin"},
            ):
                self.assertFalse(env.call("apply", command=cmd).get("rejected"))
            snapshot = env.call("snapshot")
        for pairs in (0, 2):
            cfg = Config(
                recipe="comparison",
                workers=1,
                games_per_worker=1,
                simulations=16,
                full_fraction=1,
                temperature=0,
                depth=8,
                teacher_label_interval=0,
                reply_interval=0,
                turn_pairs=pairs,
                turn_screen=0.035 if pairs else 0,
            )
            expected = {}
            results = []
            for lazy, secret in ((False, 103), (True, 103), (True, 109)):
                checked = []

                def feedback_and_check(req):
                    if req.op in ("encode", "value"):
                        s, r, o, g = req.arrays
                        if not lazy:
                            expected[req.key] = (s.copy(), g[:, :3, :4].copy())
                        elif req.op == "value":
                            self.assertEqual(
                                (len(r), len(o), g.shape), (0, 0, (len(s), 3, 4))
                            )
                            np.testing.assert_array_equal(s, expected[req.key][0])
                            np.testing.assert_array_equal(g, expected[req.key][1])
                            checked.append(req.key)
                    return feedback(req.op, len(req.arrays[0]))

                game = dict(
                    id=6,
                    seed=secret,
                    search_seed=988,
                    learner=1,
                    opponent="self",
                    ply_limit=0,
                )
                board = dict(
                    snapshot, state=dict(snapshot["state"], seed=secret, rng=secret)
                )
                with NativePool(cfg, audit=True, lazy_value=lazy) as pool:
                    pool.assign(0, game, dict(environment=board, steps=0))
                    rec = next_record(pool, feedback_and_check)
                    results.append(
                        (
                            rec["command"],
                            rec["comparison"],
                            rec["audit"]["edges"],
                            rec["audit"]["rng_after"],
                        )
                    )
                    if lazy:
                        self.assertTrue(checked)
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], results[2])

    def test_trajectory_uses_search_rng_and_holds_out_the_whole_game(self):
        cfg = Config(
            recipe="comparison",
            workers=1,
            games_per_worker=1,
            full_fraction=0,
            trajectory_fraction=1,
            teacher_label_interval=0,
            reply_interval=0,
        )
        with Environment(91) as board:
            for cmd in ({"type": "summon", "ultimate": False},) * 2 + (
                {"type": "begin"},
            ):
                board.call("apply", command=cmd)
            snap = board.call("snapshot")
        results = []
        for secret, holdout in [(103, False), (109, False), (109, True)]:
            game = dict(
                id=6,
                seed=secret,
                search_seed=988,
                learner=1,
                opponent="self",
                holdout=holdout,
                ply_limit=0,
            )
            restored = dict(snap, state=dict(snap["state"], seed=secret, rng=secret))
            with NativePool(cfg, audit=True) as pool:
                pool.assign(0, game, dict(environment=restored, steps=0))
                record = next_record(
                    pool, lambda req: feedback(req.op, len(req.arrays[0]))
                )
            self.assertIsNone(record["sample"])
            self.assertEqual("trajectory" in record, not holdout)
            results.append(
                (
                    record["command"],
                    record["audit"]["rng_after"],
                    record.get("trajectory"),
                )
            )
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1][:2], results[2][:2])

    def test_prefix_challenger_keeps_the_chosen_ancestor_and_uses_no_private_seed(self):
        cfg = Config(
            recipe="comparison",
            workers=1,
            games_per_worker=1,
            full_fraction=1,
            simulations=12,
            depth=48,
            turn_pairs=2,
            turn_screen=0.035,
            turn_candidates=12,
            prefix_pair_fraction=1,
            teacher_label_interval=0,
            reply_interval=0,
        )
        with Environment(91) as board:
            for cmd in ({"type": "summon", "ultimate": False},) * 2 + (
                {"type": "begin"},
            ):
                board.call("apply", command=cmd)
            snapshot = board.call("snapshot")
        records = []
        for secret in (103, 109):
            restored = dict(
                snapshot, state=dict(snapshot["state"], seed=secret, rng=secret)
            )
            with (
                NativePool(cfg, audit=True, lazy_value=True) as pool,
                Environment(secret) as judge,
            ):
                game = dict(
                    id=6,
                    seed=secret,
                    search_seed=988,
                    learner=1,
                    opponent="self",
                    ply_limit=0,
                )
                pool.assign(0, game, dict(environment=restored, steps=0))
                rec = next_record(
                    pool, lambda req: feedback(req.op, len(req.arrays[0]))
                )
                note = rec["comparison"]
                split = note["prefix_pair"]
                self.assertIsNotNone(split)
                self.assertEqual(note["screen_candidates"], 0)
                judge.call("restore", snapshot=restored)
                a, b = (judge.call("trace", id=0, command=note[k]) for k in ("a", "b"))
                at = split["depth"]
                self.assertEqual(a[:at], b[:at])
                self.assertEqual(a[at][0], b[at][0])
                self.assertNotEqual(a[at][1], b[at][1])
                self.assertEqual(split["choices"], [a[at][1], b[at][1]])
                records.append((rec["command"], note, rec["audit"]["rng_after"]))
        self.assertEqual(records[0], records[1])

    def test_request_cleanup_preserves_first_failure(self):
        config = Config(workers=1, games_per_worker=1, warmup_games=0)
        for inference_failure in [False, True]:
            with (
                self.subTest(inference_failure=inference_failure),
                NativePool(config) as pool,
            ):
                pool.assign(0, {"id": 0, "seed": 91, "learner": 1, "opponent": "self"})
                batch = None
                deadline = time.monotonic() + 5
                while batch is None and time.monotonic() < deadline:
                    pool.ack_records([record["lane"] for record in pool.take_records()])
                    batch = pool.take_requests(wait_ms=10)
                self.assertIsNotNone(batch)
                expected = "推理原始错误" if inference_failure else "神经输出长度不匹配"
                with self.assertRaisesRegex(RuntimeError, expected) as caught:
                    with batch:
                        if inference_failure:
                            raise RuntimeError(expected)
                        batch.reply(
                            [np.empty(0, np.uint16)] * len(batch.requests),
                            [17] * len(batch.requests),
                        )
                self.assertEqual(
                    bool(getattr(caught.exception, "__notes__", [])), inference_failure
                )
                # 再次释放的后续错误也不能覆盖池里保存的首错。
                pool.lib.hc_pool_release_requests(pool.handle)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "未回应的神经请求不可释放" if inference_failure else expected,
                ):
                    pool.status()

    def test_collection_continues_during_checkpoint_write_and_stop_saves_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(
                device="cpu",
                workers=1,
                games_per_worker=1,
                warmup_games=0,
                simulations=1,
                fast_simulations=1,
                save_seconds=0.1,
                seconds=15,
            )
            trainer = Trainer(directory, config)
            writing, release = threading.Event(), threading.Event()
            progress = []
            writes = []
            original = trainer.write_checkpoint

            def slow_write(payload):
                writes.append(payload["stats"]["commands"])
                if len(writes) == 1:
                    writing.set()
                    if not release.wait(15):
                        raise TimeoutError("测试没有释放检查点写入")
                return original(payload)

            def observe_progress():
                try:
                    if writing.wait(10):
                        before = trainer.stats["commands"]
                        deadline = time.monotonic() + 8
                        while (
                            trainer.stats["commands"] < before + 8
                            and time.monotonic() < deadline
                        ):
                            time.sleep(0.01)
                        progress.extend([before, trainer.stats["commands"]])
                finally:
                    trainer.stop_requested = True
                    release.set()

            observer = threading.Thread(target=observe_progress)
            observer.start()
            try:
                with patch.object(trainer, "write_checkpoint", side_effect=slow_write):
                    trainer.run()
            finally:
                release.set()
                observer.join()
            self.assertEqual(len(progress), 2)
            self.assertGreaterEqual(progress[1] - progress[0], 8)
            self.assertEqual(len(writes), 2)
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], trainer.stats["commands"])
            self.assertGreater(writes[1], writes[0])

    def test_background_checkpoint_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="训练-") as directory:
            config = Config(
                device="cpu",
                workers=1,
                games_per_worker=1,
                warmup_games=0,
                simulations=1,
                fast_simulations=1,
                save_seconds=0.1,
                seconds=10,
            )
            trainer = Trainer(directory, config)
            trainer.checkpoint({})
            # Windows 非 UTF-8 终端也要完整输出中文路径和错误，不能中断故障落盘。
            with (
                io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as output,
                patch("sys.stdout", output),
                patch.object(
                    trainer, "write_checkpoint", side_effect=OSError("保存失败")
                ),
            ):
                with self.assertRaisesRegex(OSError, "保存失败"):
                    trainer.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], 0)
            self.assertTrue((Path(directory) / "failed-native.json").is_file())

    def test_demonstration_traces_second_card_reroll(self):
        # 默认种子的第六个示范局：同一 U13 改判第二张手牌时不能被来源前缀挡住。
        with Environment(3424658562) as environment:
            for step in range(134):
                command = environment.call("teacher-next", difficulty="easy")["command"]
                if step == 133:
                    self.assertEqual(
                        command, {"type": "reroll", "unitId": "u223", "cardId": "c259"}
                    )
                path = environment.call("trace", command=command)
                prefix = 0
                for expected_prefix, index in path:
                    self.assertEqual(prefix, expected_prefix)
                    front, _ = environment.decode(0, prefix)
                    prefix = front["next"][index]
                leaf, _ = environment.decode(0, prefix)
                self.assertEqual(leaf["command"], command)
                result = environment.call("apply", command=command)
                self.assertFalse(result.get("rejected"))

    def test_native_threads_and_independent_lane_ownership(self):
        config = Config(
            workers=1,
            games_per_worker=2,
            warmup_games=0,
            simulations=1,
            fast_simulations=1,
            full_fraction=1,
            max_commands=1,
        )
        with Environment(91) as environment:
            environment.call("apply", command={"type": "summon", "ultimate": False})
            environment.call("apply", command={"type": "summon", "ultimate": False})
            environment.call("apply", command={"type": "begin"})
            initial = environment.call("snapshot")
        with NativePool(config) as pool:
            tids = pool.status()["threads"]
            self.assertEqual(len(tids), 1)
            if os.name == "nt":
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenThread.argtypes = (
                    ctypes.c_uint32,
                    ctypes.c_int,
                    ctypes.c_uint32,
                )
                kernel.OpenThread.restype = ctypes.c_void_p
                kernel.GetProcessIdOfThread.argtypes = (ctypes.c_void_p,)
                kernel.GetProcessIdOfThread.restype = ctypes.c_uint32
                kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
                for tid in tids:
                    handle = kernel.OpenThread(0x0800, 0, tid)
                    self.assertTrue(handle)
                    try:
                        self.assertEqual(
                            kernel.GetProcessIdOfThread(handle), os.getpid()
                        )
                    finally:
                        kernel.CloseHandle(handle)
            for lane in range(2):
                game = {
                    "id": lane,
                    "seed": 91,
                    "learner": 1,
                    "opponent": "self",
                    "difficulty": "easy",
                    "ply_limit": 0,
                }
                restored = {
                    "game": game,
                    "environment": initial,
                    "rng": np.random.default_rng(91 ^ 0xA53113).bit_generator.state,
                    "root_version": None,
                    "teacher": None,
                    "steps": 0,
                }
                pool.assign(lane, game, restored)
            first = None
            deadline = time.monotonic() + 5
            while first is None and time.monotonic() < deadline:
                first = pool.take_requests(max_batch=1, wait_ms=10)
            self.assertIsNotNone(first)
            saved = tuple(a.copy() for a in first.requests[0].arrays)
            # 一个 GPU 批次只有一个租约；尚未回复时，原生线程仍须推进另一局。
            self.assertEqual(pool.status()["pending_requests"], 2)
            for actual, expected in zip(first.requests[0].arrays, saved):
                np.testing.assert_array_equal(actual, expected)
            first.reply(
                [feedback(r.op, len(r.arrays[0])) for r in first.requests], [17]
            )
            first.close()
            records = []
            deadline = time.monotonic() + 10
            while len(records) < 2 and time.monotonic() < deadline:
                records.extend(pool.take_records())
                if len(records) == 2:
                    break
                batch = pool.take_requests(max_batch=1, wait_ms=10)
                if batch:
                    try:
                        batch.reply(
                            [feedback(r.op, len(r.arrays[0])) for r in batch.requests],
                            [17],
                        )
                    finally:
                        batch.close()
            self.assertEqual({r["lane"] for r in records}, {0, 1})
            record = records[0]
            copied = tuple(a.copy() for a in record["sample"]["bundle"])
        for actual, expected in zip(record["sample"]["bundle"], copied):
            np.testing.assert_array_equal(actual, expected)

    def assert_sample(self, actual, expected):
        if expected is None:
            self.assertIsNone(actual)
            return
        state, decisions, actor, ply, version = expected
        self.assertEqual(
            (actual["actor"], actual["ply"], actual["version"]), (actor, ply, version)
        )
        for left, right in zip(actual["bundle"], state):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(len(actual["decisions"]), len(decisions))
        for left, right in zip(actual["decisions"], decisions):
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_allclose(left[1], right[1], rtol=1e-6, atol=1e-7)
            self.assertAlmostEqual(left[2], right[2], places=6)

    def test_native_commands_rng_and_targets_match_reference(self):
        for fraction in (0.0, 1.0):
            with self.subTest(full_fraction=fraction):
                config = Config(
                    workers=2,
                    games_per_worker=1,
                    warmup_games=0,
                    full_fraction=fraction,
                    teacher_label_interval=3,
                )
                game = {
                    "id": 0,
                    "seed": 91,
                    "learner": 1,
                    "opponent": "self",
                    "difficulty": "easy",
                    "ply_limit": 0,
                }
                rng = np.random.default_rng(game["seed"] ^ 0xA53113)
                count = 0
                labeled = 0
                with (
                    Environment(game["seed"]) as environment,
                    NativePool(config, audit=True) as pool,
                ):
                    pool.assign(0, game)
                    for step in range(10):
                        expected = oracle_command(environment, rng, config, game, step)
                        pending = iter(expected["requests"])
                        consumed = 0

                        def check(request):
                            nonlocal consumed, count
                            op, key, arrays, bits = next(pending)
                            self.assertEqual(
                                (request.op, request.key),
                                (op, key),
                                f"step={step} request={consumed} fraction={fraction}",
                            )
                            self.assertEqual(len(request.arrays), len(arrays))
                            for actual, reference in zip(request.arrays, arrays):
                                np.testing.assert_array_equal(actual, reference)
                            consumed += 1
                            count += 1
                            return bits

                        record = next_record(pool, check)
                        self.assertEqual(consumed, len(expected["requests"]))
                        self.assertEqual(record["command"], expected["info"]["command"])
                        for key in ("actor", "ply", "winner", "metrics", "key"):
                            self.assertEqual(record["info"][key], expected["info"][key])
                        self.assert_sample(record.get("sample"), expected["sample"])
                        labeled += expected["teacher_prefixes"]
                        self.assertEqual(
                            (record.get("sample") or {}).get("teacher_prefixes", 0),
                            expected["teacher_prefixes"],
                        )
                        audit, root = record["audit"], expected["root"]
                        self.assertEqual(audit["rng_after"], expected["rng"])
                        self.assertEqual(audit["graph_nodes"], root.graph_nodes)
                        self.assertEqual(audit["transpositions"], root.transpositions)
                        np.testing.assert_array_equal(
                            audit["policy"], expected["policy"]
                        )
                        self.assertEqual(len(audit["edges"]), len(root.edges))
                        for actual, edge in zip(audit["edges"], root.edges):
                            self.assertEqual(actual["command"], edge.command)
                            self.assertEqual(actual["visits"], edge.visits)
                            self.assertAlmostEqual(
                                actual["prior"], edge.prior, places=6
                            )
                            self.assertAlmostEqual(
                                actual["total"], edge.total, places=6
                            )
                        if step != 9:
                            pool.ack_records([0])
                    self.assertGreater(labeled, 0)
                    pool.pause()
                    pool.ack_records([0])
                    self.assertEqual(
                        paused_snapshot(pool)[0]["environment"],
                        environment.call("snapshot"),
                    )
                    self.assertGreater(count, 0)

    def test_ply_limit_preserves_assignment(self):
        config = Config(workers=1, games_per_worker=2, warmup_games=0, max_ply=10)
        with Environment(31) as environment:
            snapshot = environment.call("snapshot")
        snapshot["state"].update(ply=50, phase="play", summonSlots=0)
        with NativePool(config) as pool:
            for lane, limit in enumerate((50, 0)):
                game = {
                    "id": lane,
                    "seed": 31,
                    "learner": 1,
                    "opponent": "self",
                    "difficulty": "easy",
                    "ply_limit": limit,
                }
                restored = {
                    "game": game,
                    "environment": snapshot,
                    "rng": np.random.default_rng(31 ^ 0xA53113).bit_generator.state,
                    "root_version": None,
                    "teacher": None,
                    "steps": 0,
                }
                pool.assign(lane, game, restored)
            records = []
            deadline = time.monotonic() + 10
            while len(records) < 2 and time.monotonic() < deadline:
                records.extend(pool.take_records(wait_ms=10))
            self.assertEqual(len(records), 2)
            short, long = sorted(records, key=lambda r: r["lane"])
            self.assertTrue(short["done"])
            self.assertEqual(short["truncation"], "ply_limit")
            self.assertIsNone(short["info"]["winner"])
            self.assertEqual(short["info"]["ply"], 51)
            self.assertFalse(long["done"])
            self.assertEqual([r["game"]["ply_limit"] for r in (short, long)], [50, 0])
            pool.pause()
            pool.ack_records([r["lane"] for r in records])
            snapshots = paused_snapshot(pool)
            self.assertEqual([s["game"]["ply_limit"] for s in snapshots], [0])

    def test_pause_inside_decode_replays_original_root(self):
        for opponent in ("self", "teacher"):
            with self.subTest(opponent=opponent):
                self.assert_decode_resume(opponent)

    def assert_decode_resume(self, opponent):
        config = Config(
            workers=1,
            games_per_worker=1,
            simulations=4,
            fast_simulations=4,
            warmup_games=0,
            teacher_label_interval=1,
        )
        game = {
            "id": 0,
            "seed": 91,
            "learner": 2,
            "opponent": opponent,
            "difficulty": "easy",
            "ply_limit": 0,
        }
        with NativePool(config, audit=True) as original:
            original.assign(0, game)
            deadline, saved = time.monotonic() + 20, None
            while time.monotonic() < deadline:
                for record in original.take_records():
                    original.ack_records([record["lane"]])
                batch = original.take_requests(wait_ms=2)
                if batch is None:
                    continue
                try:
                    is_decode = any(r.op == "decode" for r in batch.requests)
                    if is_decode:
                        original.pause()
                    batch.reply(
                        [feedback(r.op, len(r.arrays[0])) for r in batch.requests],
                        [17] * len(batch.requests),
                    )
                finally:
                    batch.close()
                if is_decode:
                    saved = paused_snapshot(original)[0]
                    break
            self.assertIsNotNone(saved)
            self.assertEqual(saved["root_version"], 17)
            if opponent == "teacher":
                self.assertIsNotNone(saved["teacher"])
            original.resume()
            expected = next_record(original)
            with NativePool(config, audit=True) as restored:
                restored.assign(0, game, saved)
                actual = next_record(restored)
                self.assertEqual(actual["command"], expected["command"])
                self.assertEqual(actual["info"], expected["info"])
                self.assertGreater(actual["sample"]["teacher_prefixes"], 0)
                self.assertEqual(
                    actual["sample"]["teacher_prefixes"],
                    expected["sample"]["teacher_prefixes"],
                )
                for left, right in zip(
                    actual["sample"]["decisions"],
                    expected["sample"]["decisions"],
                    strict=True,
                ):
                    np.testing.assert_array_equal(left[1], right[1])
                self.assertEqual(
                    actual["audit"]["rng_after"], expected["audit"]["rng_after"]
                )
                np.testing.assert_array_equal(
                    actual["audit"]["policy"], expected["audit"]["policy"]
                )
                for pool in (original, restored):
                    pool.pause()
                    pool.ack_records([0])
                after = paused_snapshot(original)
                self.assertEqual(after, paused_snapshot(restored))
                self.assertEqual(after[0]["teacher"], saved["teacher"])

    def test_phase_barrier_checkpoint_and_idle_shutdown(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(
                device="cpu",
                workers=2,
                games_per_worker=1,
                warmup_games=1,
                warmup_updates=2,
                batch=2,
                updates=2,
                seconds=30,
                save_seconds=0,
            )
            trainer = Trainer(directory, config)
            writer = GameBuffer({"id": 999, "opponent": "demo"})
            writer.sample(
                bundle(),
                [
                    (
                        np.zeros((2, 704), np.float32),
                        np.array([0.25, 0.75], np.float32),
                        1.0,
                    )
                ],
                1,
                1,
                -1,
            )
            writer.transition(
                {"ply": 3, "winner": 1, "metrics": [0.1] * 4}, {"type": "end"}
            )
            trainer.replay.add(writer.flush())
            trainer.phase = "imitation"
            trainer.stats["demonstrations"] = 1
            trainer.warmup_collected = 1
            trainer.run()
            self.assertEqual(trainer.imitation_updates, 2)
            self.assertEqual(trainer.stats["updates"], 2)
            self.assertEqual(trainer.phase, "self")
            self.assertEqual(trainer.published, 2)
            restored = Trainer(directory, config, resume=True)
            self.assertEqual(restored.imitation_updates, 2)
            self.assertEqual(restored.stats["trained_samples"], 4)
            (Path(directory) / "STOP").touch()
            restored.run()
            self.assertEqual(restored.stats["updates"], 2)

    def test_resize_keeps_every_game_and_applies_optimizer_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(
                device="cpu",
                warmup_games=0,
                workers=2,
                games_per_worker=2,
                simulations=1,
                fast_simulations=1,
                save_seconds=0,
            )
            (Path(directory) / "STOP").touch()
            trainer = Trainer(directory, config)
            trainer.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            original = {
                g["game"]["id"] for rows in saved["workers"].values() for g in rows
            }
            self.assertEqual(len(original), 4)
            config.workers = config.games_per_worker = 1
            config.learning_rate = 0.001
            small = Trainer(directory, config, resume=True)
            self.assertTrue(all(g["lr"] == 0.001 for g in small.optimizer.param_groups))
            small.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(
                {g["game"]["id"] for rows in saved["workers"].values() for g in rows},
                original,
            )
            self.assertEqual(len(saved["workers"][-1]), 3)
            config.workers, config.games_per_worker = 2, 3
            large = Trainer(directory, config, resume=True)
            large.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertNotIn(-1, saved["workers"])
            games = [
                g["game"]["id"] for rows in saved["workers"].values() for g in rows
            ]
            self.assertEqual(len(games), len(set(games)))
            self.assertEqual(len(games), 6)
            self.assertTrue(original <= set(games))


if __name__ == "__main__":
    unittest.main()
