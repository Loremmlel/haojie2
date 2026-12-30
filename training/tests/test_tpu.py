"""TPU 拼批和 v9 兼容。安装 JAX 时也可在 CPU 上验证公式，不伪装设备探测。"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie.backends.jax_tpu import JaxExecutor, Pending, PendingDispatch, _dispatch
from training.haojie.backends.jax_tpu.batch import (
    InferenceInputs,
    entity_capacity,
    spatial_blocks,
    pad_states,
    prepare,
    participates,
)
from training.haojie.model import collate_states
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import validate_checkpoint_state
from training.haojie.runtime.gpu import Executor, Local
from training.haojie.runtime.presets import detect_hardware, select_profile, tpu_generation
from training.haojie.runtime.storage import TrainingSample
from training.tests.helpers import empty_bundle, equal_tree, tiny_trainer_config


def sample(path=False, *, count=2):
    state = empty_bundle(4)
    state[4][:, 0] = [0, 1, 1, 2]
    state[0][1:3, 8] = np.array([1.0, 2.0]) / 256
    state[0][3, 12:15] = np.log1p([5.0, 2.0, 20.0]) / 8
    a = np.zeros((count, 32), np.float32)
    a[:2, 2:4] = np.array([[5.0, 2.0], [5.0, 12.0]]) / 13
    a[:, 6:8] = 1
    ids = np.zeros((count, 22), np.int32)
    ids[0, 7] = 3
    points = np.empty((0, 4), np.int32)
    if path:
        points = np.array([[0, 5, 2, 0], [1, 5, 12, 0]], np.int32)
        a[:, 26:28] = a[:, 2:4]
        a[:, 10], a[:, 28] = 1 / 256, 1
    target = np.zeros(count, np.float32)
    target[0] = 1.0
    return TrainingSample(
        state,
        [((a, ids, points), target, 1.0)],
        np.array([0.2, 0.6, 0.2]),
        1.0,
        np.ones(4),
        True,
        True,
        False,
    )


class TestTpu(unittest.TestCase):
    def test_backlog_allows_learning_before_the_entire_window_is_consumed(self):
        import time
        from training.haojie.runtime.pipeline import Coordinator
        from training.haojie.runtime.trainer import Trainer

        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            cfg = tiny_trainer_config(device="tpu", workers=40, games_per_worker=12,
                                      record_window=4, batch=64, warmup=0)
            trainer = Trainer(tmp, cfg)
            trainer.description = {}
            trainer.status = Mock()
            trainer.training_batch = Mock(return_value=[None] * cfg.batch)
            pool = Mock()
            owner = Coordinator(trainer, pool, time.perf_counter())
            owner.save = Mock()
            owner.fill = owner.active.setdefault
            seen, updates = [], []

            def take(*, max_records, wait_ms):
                return list(range(len(seen), min(320, len(seen) + max_records)))

            def consume(records):
                seen.extend(records)
                trainer.credit += len(records)
                trainer.stop_requested = len(seen) == 320

            def learn(batch):
                updates.append(len(seen))
                owner.local.completed.append(dict(stats={}, samples=len(batch)))

            pool.take_records.side_effect = take
            owner.consume = consume
            owner.local.learn = learn
            owner.run()
            self.assertIsNone(owner.error)
            self.assertEqual(seen, list(range(320)))
            self.assertEqual(updates, [64, 128, 192, 256])
            self.assertEqual(trainer.credit, 64)

    def test_replay_views_own_data_and_match_original_chunks(self):
        from training.haojie.native import Environment
        from training.haojie.runtime.storage import GameBuffer
        from training.tests.test_pipeline import command

        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=0)
        view["hands"]["1"] = [{"id": "choice", "kind": 11}]
        game = dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200, endgame=True)
        cfg = tiny_trainer_config(device="tpu", simulations=16, deep_fraction=1.)

        def collect(packed):
            with NativePool(dict(vars(cfg), training_batches=True)) as pool:
                self.assertTrue(pool.replay_views)
                pool.replay_views = packed
                pool.assign(0, game, opening=view)
                records = [command(pool, value=None) for _ in range(5)]
            # 原生批次与线程池均已释放，之下才读取、拼接及压缩数组。
            self.assertTrue(records[0]["sample"]["decisions"])
            row = records[0]["sample"]
            targets = [(p[p > 0].astype(np.float64), w) for _, p, w in row["decisions"]]
            entropy = -sum(w * (p @ np.log(p)) for p, w in targets) / sum(w for _, w in targets)
            self.assertAlmostEqual(row["policy_target_entropy"], entropy)
            return records

        def chunk(records, compress):
            writer = GameBuffer(game, compress=compress)
            for r in records:
                row = r["sample"]
                writer.sample(row["bundle"], row["decisions"], row["actor"], row["ply"],
                              unit_ids=row["unit_ids"], wdl=row["wdl"], slow=row["slow"])
                writer.transition(r["info"])
            return writer.flush()

        ref, packed = collect(False), collect(True)
        self.assertEqual([r["command"] for r in ref], [r["command"] for r in packed])
        self.assertEqual(packed[0]["sample"]["bundle"][0].dtype, np.uint16)
        for compress in (False, True):
            equal_tree(chunk(ref, compress), chunk(packed, compress), exact=True)

    def test_queued_roots_do_not_stall_tpu_publication_when_slots_are_free(self):
        from types import SimpleNamespace
        from training.haojie.runtime.pipeline import Coordinator

        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config(inference_model_limit=48, publish_updates=128)
            ex = Executor(tmp, cfg, dict(
                model=None, optimizer=None, weights={}, torch_rng=None, stats={},
                published=53344, history=[6198],
                pending_versions={1: 52656, 2: 52656, 3: 52498, 4: 53344, 5: 6198, 6: 51874},
            ))
            versions = [53344, 52656, 52656, 52498, 52983, 6198]
            ex.bindings = {i: ((i + 100, 1), v) for i, v in enumerate(versions)}
            latest = ex.report()
            self.assertEqual((latest["live_temp_versions"], latest["pinned_restore_versions"]), (4, 2))
            coordinator = Coordinator.__new__(Coordinator)
            t = coordinator.trainer = SimpleNamespace(
                config=replace(cfg, device="tpu"), published=53344, publish=Mock(),
                stats=dict(latest, updates=54530),
            )
            coordinator.maybe_publish()
            t.publish.assert_called_once_with()
            t.publish.reset_mock()
            t.stats["live_temp_versions"] = 5
            coordinator.maybe_publish()
            t.stats["live_temp_versions"] = 4
            t.config = cfg
            coordinator.maybe_publish()
            t.config = replace(cfg, device="tpu", inference_model_limit=8)
            coordinator.maybe_publish()
            t.config = replace(cfg, device="tpu")
            t.stats["model_cache"]["active"] = 48
            coordinator.maybe_publish()
            t.publish.assert_not_called()
            ex.pending_versions.clear()
            self.assertEqual(ex.report()["pinned_restore_versions"], 0)
            t.config = replace(cfg, device="tpu", wave_slots=8)
            t.stats.update(ex.report(), updates=54530)
            coordinator.maybe_publish()
            t.publish.assert_called_once_with()
            t.publish.reset_mock()
            t.stats["live_temp_versions"] = 6
            coordinator.maybe_publish()
            t.publish.assert_not_called()

    def test_submission_does_not_release_slot_before_device_completion(self):
        future = Future()
        pending = PendingDispatch(future)
        self.assertFalse(pending.query())
        event = Mock()
        event.is_ready.side_effect = [False, True]
        future.set_result((event, 17))
        self.assertFalse(pending.query())
        pending.synchronize()
        event.block_until_ready.assert_called_once_with()
        self.assertTrue(pending.query())
        failed = Future()
        failed.set_exception(RuntimeError("拼批失败"))
        with self.assertRaisesRegex(RuntimeError, "拼批失败"):
            PendingDispatch(failed).query()

    def test_queued_inference_keeps_original_parameters_and_head(self):
        from collections import Counter
        from contextlib import nullcontext
        from types import SimpleNamespace
        from training.haojie.backends import jax_tpu
        from training.haojie.model import ModelConfig

        head = SimpleNamespace(version=7)
        model = SimpleNamespace(config=ModelConfig(), _frozen_head=head, params=object())
        params = model.params
        owner = Mock(stats=Counter())
        owner.inference_model.return_value = model
        owner.profile.enabled = False
        owner.profile.stage.return_value = nullcontext()
        owner._count_batch.return_value = ("published", 0)
        args = np.zeros((8, 32, 128)), None, np.zeros((8, 48, 128))
        layout = ((None, (8, 32, 128), 0), None, (None, (8, 48, 128), 0))
        owner.packed_inputs.prepare.return_value = args, layout
        future = Future()
        owner.dispatchers.submit.return_value = future
        batch = Mock(count=1, desc=SimpleNamespace(version=7, boundaries=0))
        forward = Mock()
        forward.return_value.__array__ = lambda *args, **kwargs: np.ones((8, 4), np.float32)
        with (
            patch.object(jax_tpu, "_parameters", lambda slot: slot.params),
            patch.object(jax_tpu, "_compiled", return_value=forward),
        ):
            event, finish = jax_tpu.infer_batch(owner, batch, asynchronous=True)
        # 任务排队期间，主线程把同一模型槽换成了另一个版本。
        model.params, model._frozen_head = object(), SimpleNamespace(version=8)
        self.assertFalse(event.query())
        future.set_result(owner.dispatchers.submit.call_args.args[0]())
        event.synchronize()
        finish()
        forward.assert_called_once_with(params, args, layout)
        self.assertIs(batch.reply.call_args.args[1], head)
        self.assertEqual(batch.reply.call_args.kwargs["padded"], (32, 48))

    def test_async_learning_keeps_snapshot_behind_result_validation(self):
        local = Local(Mock())
        event = Mock()
        event.is_ready.side_effect = [False, True]
        ex = Mock(device_api=None)
        order = []

        def update_steps(rows):
            order.append("submit")
            yield Pending(event)
            order.append("validate")

        ex.update_steps = update_steps
        ex.snapshot.side_effect = lambda: order.append("save")
        local.learn([sample()])
        snapshot = local.submit("snapshot")
        local.execute_one(ex)
        local.execute_one(ex)
        self.assertEqual(order, ["submit"])
        self.assertFalse(local.pending.done())
        self.assertFalse(snapshot.done())
        local.execute_one(ex)
        local.collect()
        self.assertEqual(local.completed[0]["samples"], 1)
        self.assertFalse(snapshot.done())
        local.execute_one(ex)
        snapshot.result(timeout=1)
        self.assertEqual(order, ["submit", "validate", "save"])

    def test_inference_shape_respects_both_medium_limits(self):
        from training.haojie.backends.jax_tpu.batch import inference_shape

        for pair, expected in [
            ((64, 128), (64, 128)), ((65, 1), (96, 128)), ((96, 128), (96, 128)),
            ((97, 128), (128, 256)), ((96, 129), (128, 256)), ((129, 257), (144, 512)),
        ]:
            self.assertEqual(inference_shape(*pair), expected)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_segmented_inputs_preserve_bits_for_partial_and_large_buckets(self):
        import jax
        from training.haojie.backends.jax_tpu.batch import segmented_inputs
        from training.haojie.backends.jax_tpu.network import as_np, unpack_inputs

        pool = InferenceInputs(64, 2)
        rng = np.random.default_rng(927)
        for b, n, m in ((7, 32, 48), (8, 96, 128), (24, 144, 256)):
            v = pool._allocate(1, (b, n, m, b * 128, False), index_dtype=torch.int32)
            host, rows = v[0], tuple(map(as_np, v[3]))
            raw = host.numpy()
            raw[:] = rng.integers(256, size=raw.shape, dtype=np.uint8)
            for i in (1, 3):
                rows[i][...] = rng.integers(2, size=rows[i].shape).astype(bool)
            parts, layout = segmented_inputs(host, rows)
            self.assertTrue(all(np.shares_memory(p, raw) for p in parts))
            restored = jax.jit(unpack_inputs, static_argnums=(1,))(parts, layout)
            for got, expected in zip(restored, rows, strict=True):
                self.assertEqual((got.dtype, got.shape), (expected.dtype, expected.shape))
                self.assertEqual(np.asarray(got).tobytes(), expected.tobytes())
            with self.assertRaisesRegex(ValueError, "紧邻"):
                segmented_inputs(host, rows[1:])

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_native_padded_pack_matches_dense_with_reused_slot(self):
        from training.haojie.backends.jax_tpu.network import expand_relations, as_np, unpack_inputs
        from training.tests.test_pipeline import feedback

        cfg = tiny_trainer_config(device="tpu")
        plain = PackedInputs(torch.device("cpu"), 8)
        direct = InferenceInputs(8, 2)
        with NativePool(cfg) as pool:
            pool.assign(0, dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200))
            with pool.take_requests(8, wait_ms=3000, published=17) as batch:
                expected = pad_states(plain.pack(batch), 8)
                for _ in range(2):
                    direct.host[batch.slot].fill_(255)
                    parts, layout = direct.prepare(batch)
                    ts = tuple(map(np.asarray, unpack_inputs(parts, layout)))
                    self.assertTrue(np.all(np.diff(ts[8]) > 0))
                    self.assertTrue(np.all(ts[9][batch.desc.links:] == 0))
                    dense = ts[:7] + (np.asarray(expand_relations(*ts[7:])),)
                    for src, dst in zip(expected, dense, strict=True):
                        np.testing.assert_array_equal(as_np(src), dst)
                feedback(batch)

    def test_padded_reply_skips_both_padding_regions(self):
        from training.haojie.native import ENTITY_WIDTH, POLICY_WIDTH
        from training.tests.test_pipeline import frozen_head
        from training.tests.probe_defense import public_board

        view = public_board(1, [1], [(1, 9, 2, 3, {"attacked": ["u1"]}), (2, 1, 4, 3, {})])
        with NativePool(tiny_trainer_config(device="tpu")) as pool:
            game = dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200, endgame=True)
            pool.assign(0, game, opening=view)
            with pool.take_requests(8, wait_ms=3000, published=17) as batch:
                d = batch.desc
                head = frozen_head(d.version, 0)
                self.assertGreater(d.m, 0)
                n, m = d.n + 32, d.m + 24
                offset = 4 + n * ENTITY_WIDTH
                result = np.full((batch.count, offset + m * POLICY_WIDTH), np.nan, np.float32)
                result[:, :4 + d.n * ENTITY_WIDTH] = 0
                result[:, 1:4] = [0.5, 0, 0.5]
                result[:, offset:offset + d.m * POLICY_WIDTH] = 1
                with self.assertRaisesRegex(ValueError, "跨度"):
                    batch.reply(result, head, padded=(d.n - 1, m))
                with self.assertRaisesRegex(ValueError, "连续 FP32"):
                    batch.reply(result[:, :-1], head, padded=(n, m))
                batch.reply(result, head, padded=(n, m))

    def test_short_native_stride_fails_before_writing(self):
        with NativePool(tiny_trainer_config(device="tpu")) as pool:
            pool.assign(0, dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200))
            direct = InferenceInputs(8, 2)
            direct.host[0].fill_(93)
            with self.assertRaisesRegex(RuntimeError, "拼批跨度小于实际输入"):
                with pool.take_requests(8, wait_ms=3000, published=17) as batch:
                    _, buffers, *_ = direct._allocate(0, (8, 1, 0, 0, False), index_dtype=torch.int32)
                    pool.check(pool.lib.hc_pool_pack_tpu(pool.handle, batch.slot, buffers, 10, 8, 1, 0))
            self.assertTrue(torch.all(direct.host[0] == 93))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_sparse_relations_reuse_padded_slot(self):
        from training.haojie.backends.jax_tpu.network import expand_relations, put

        self.assertEqual([entity_capacity(n) for n in (128, 129, 144, 145)], [128, 144, 144, 256])
        geom = torch.arange(2 * 8 * 8 * 8).view(2, 8, 8, 8).bfloat16()
        for positions in ([0, 9, 55, 64, 127], [1], []):
            idx = torch.tensor(positions, dtype=torch.long)
            links = torch.full((len(positions), 8), 0.25, dtype=torch.bfloat16)
            compact = (geom, idx, links)
            expected = PackedInputs.expand((None,) * 7 + compact)[-1]
            offsets = torch.arange(128, 384, dtype=torch.int32)
            offsets[:len(idx)] = idx
            padded = (geom, offsets, torch.nn.functional.pad(links, (0, 0, 0, 256 - len(idx))))
            self.assertTrue(torch.all(torch.diff(padded[1]) > 0))
            result = expand_relations(*put(padded))
            np.testing.assert_array_equal(
                np.asarray(result).astype(np.float32), expected.float().numpy()
            )

    @patch("training.haojie.runtime.presets.tpu_generation", return_value="v5e")
    def test_detect_tpu_without_initializing_accelerator(self, _generation):
        with patch("training.haojie.runtime.presets.os.path.exists", return_value=True):
            hw = detect_hardware(device="tpu")
        profile, config = select_profile(replace(hw, vcpus=24, ram_gib=47))
        self.assertEqual((hw.backend, profile), ("tpu", "tpu-v5e"))
        self.assertEqual((config["batch"], config["inference_batch"]), (64, 48))
        self.assertEqual((config["workers"], config["games_per_worker"], config["wave_slots"]), (16, 24, 8))
        self.assertEqual((config["replay_mib"], config["replay_compress"]), (12288, 2))
        self.assertEqual(config["publish_updates"], 512)
        self.assertGreaterEqual(config["replay_games"], config["workers"] * config["games_per_worker"])
        for cores, gib in ((12, 47), (24, 40), (24, 24)):
            _, small = select_profile(replace(hw, vcpus=cores, ram_gib=gib))
            self.assertEqual((small["workers"], small["games_per_worker"], small["wave_slots"]), (8, 28, 8))
            self.assertEqual(small["replay_compress"], int(gib < 28))
            self.assertNotIn("publish_updates", small)
        self.assertEqual(config["save_seconds"], 300)
        with patch("training.haojie.runtime.presets.os.path.exists", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "TPU"):
                select_profile(detect_hardware(device="tpu"))

    def test_v6e_host_detection_and_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp) / "device0"
            pci.mkdir()
            (pci / "vendor").write_text("0x1ae0\n", encoding="ascii")
            for device, tag in (("0x0042", ""), ("0x0063", "v5e"), ("0x006f", "v6e")):
                (pci / "device").write_text(device, encoding="ascii")
                self.assertEqual(tpu_generation(Path(tmp)), tag)
        with (
            patch("training.haojie.runtime.presets.tpu_generation", return_value="v6e"),
            patch("training.haojie.runtime.presets.os.path.exists", return_value=True),
        ):
            hw = detect_hardware(device="tpu")
        name, cfg = select_profile(replace(hw, vcpus=44, ram_gib=176))
        self.assertEqual((name, hw.gpu_name), ("tpu-v6e", "Cloud TPU v6e"))
        self.assertEqual((cfg["workers"], cfg["games_per_worker"], cfg["wave_slots"]), (40, 12, 8))
        self.assertEqual(cfg["save_seconds"], 300)
        self.assertEqual(cfg["publish_updates"], 512)
        self.assertGreaterEqual(cfg["replay_games"], cfg["workers"] * cfg["games_per_worker"])
        self.assertEqual(cfg["replay_mib"], 60 * 1024)
        self.assertEqual(cfg["replay_compress"], 0)
        _, smaller = select_profile(replace(hw, vcpus=44, ram_gib=64))
        self.assertEqual(smaller["replay_mib"], int(64 * 1024 * 0.35))
        self.assertEqual((cfg["inference_batch"], cfg["batch"]), (64, 64))

    def test_tpu_publish_cadence_can_be_overridden_or_kept_on_resume(self):
        from training.colab.launch import build_command
        from training.haojie.runtime.presets import HardwareInfo, preset_catalog

        for hw in (
            HardwareInfo("Cloud TPU v5e", 16, True, 24, 47, "tpu"),
            HardwareInfo("Cloud TPU v6e", 32, True, 44, 176, "tpu"),
        ):
            _, preset = select_profile(hw, include_session_defaults=False)
            self.assertEqual(preset["publish_updates"], 512)
            self.assertIn("publish_updates", preset_catalog(hw)["hardware_fields"])
            for keep, extra, expected in (
                (False, [], ["512"]),
                (False, ["--publish-updates", "128"], ["128"]),
                (True, [], []),
            ):
                cmd = build_command(
                    "python", Path("trial"), preset, resume=True, extra=extra, keep_saved_hardware=keep
                )
                self.assertEqual([cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--publish-updates"], expected)

    def test_tpu_presets_do_not_override_replay_retention_on_resume(self):
        from training.haojie.runtime.config import Config
        from training.haojie.runtime.presets import HARDWARE_PRESET_FIELDS

        self.assertNotIn("replay_spread", HARDWARE_PRESET_FIELDS)
        for generation, cpus, ram in (("v5e", 24, 47), ("v6e", 44, 176)):
            with (
                patch("training.haojie.runtime.presets.tpu_generation", return_value=generation),
                patch("training.haojie.runtime.presets.os.path.exists", return_value=True),
            ):
                hw = replace(detect_hardware(device="tpu"), vcpus=cpus, ram_gib=ram)
            _, preset = select_profile(hw, include_session_defaults=False)
            self.assertEqual(replace(Config.fresh(), **preset).replay_spread, 1)
            self.assertEqual(replace(Config(replay_spread=0), **preset).replay_spread, 0)

    def test_spatial_blocks_cover_partial_rows_paths_and_overflow(self):
        a = torch.zeros((3, 128, 32), dtype=torch.bfloat16)
        self.assertEqual(spatial_blocks(a, 2).tolist(), [0, 1])
        a[1, 127, 28] = 1
        a[2, 0, 6] = 1
        self.assertEqual(spatial_blocks(a, 2).tolist(), [15, 16])
        a[0, 17, 9] = 1
        self.assertEqual(spatial_blocks(a, 2).tolist(), [0, 1, 15, 16])
        a[:, :, 7] = 1
        self.assertEqual(spatial_blocks(a, 2).tolist(), list(range(24)))

    def test_learning_bucket_matches_padding_and_checks_each_owner(self):
        from training.haojie.runtime.storage import bf16_bits

        cfg = tiny_trainer_config(batch=8)
        for n, m in ((3, 0), (33, 49), (65, 151), (129, 257)):
            with self.subTest(entities=n, records=m):
                s, _, _, g, si, _ = empty_bundle(n)
                s[-1, 31] = .125
                g[-1, 1, 7] = 1
                state = (bf16_bits(s), np.zeros((m, 128), np.uint16),
                         np.full(m, n - 1, np.int32), bf16_bits(g), si, np.zeros((m, 3), np.int32))
                rows = [sample(), replace(sample(), state=state, decisions=[])]
                expected = pad_states(collate_states([r.state for r in rows], "cpu"), 9)
                actual = prepare(rows, cfg)[0][0]
                equal_tree(actual, expected, exact=True)
                if m:
                    state[2][0] = n
                    with self.assertRaisesRegex(ValueError, "所属实体索引越界"):
                        prepare(rows, cfg)
        with self.assertRaisesRegex(ValueError, "容量"):
            collate_states([empty_bundle(4)], "cpu", shape=(1, 3, 0))

    def test_unit_coefficients_only_count_live_attackers_and_opponents(self):
        from training.haojie.runtime.compute import unit_objective

        cfg = tiny_trainer_config(batch=8)
        states = [empty_bundle(8), empty_bundle(12), empty_bundle(4)]
        rows = []
        for i, state in enumerate(states):
            target = np.full((len(state[0]), 2), -1., np.float32)
            if i != 2:
                state[0][3:8, 2] = [1., 1., -1., -1., 1.]
                target[3:7] = 0.
                # 两个有效来源打到同一敌人，忽略负零、友军目标和缺标签的来源。
                state[3][3, 5:7, 7] = [1., -0.]
                state[3][4, 4:6, 7] = [1., 1.]
                state[3][7, 6, 7] = 1.
                state[3][5, 6, 7] = 1.
            rows.append(replace(sample(), state=state, decisions=[], unit_targets=target))
        (ts, _, _, units, _), _, _ = prepare(rows, cfg)
        valid = units[:, :, 0] >= 0
        errors = torch.zeros_like(units[:, :, 2], requires_grad=True)
        unit_objective(errors, valid, ts[0][..., 2], ts[7][..., 7]).backward()
        torch.testing.assert_close(units[:, :, 2], errors.grad)
        self.assertTrue((prepare(rows[-1:], cfg)[0][3][:, :, 2] == 0).all())

    def test_ragged_options_and_units(self):
        cfg = tiny_trainer_config(batch=2)
        rows = [sample(True), sample(True), sample(count=129)]
        (states, _, _, _, groups), enabled, stages = prepare(rows, cfg)
        self.assertEqual(stages, [3, 0, 0])
        self.assertEqual(states[0].shape[0], 3)
        self.assertEqual(groups[0][-1][:4, 0].tolist(), [0, 1, 16, 17])
        self.assertEqual(int(groups[-1][2][0].sum()), 129)
        self.assertTrue(participates("path.weight", enabled))
        self.assertTrue(participates("local_policy.neutral_readout", enabled))
        path = prepare(rows[:1], cfg)[1]
        self.assertFalse(participates("local_policy.spatial", path))
        self.assertFalse(participates("local_policy.neutral_readout", path))
        rows[0].decisions[0][0][1][0, 7] = -1
        with self.assertRaises(ValueError):
            prepare(rows, cfg)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "未安装 JAX")
    def test_numerics_and_adamw_roundtrip(self):
        cfg = tiny_trainer_config(batch=2, width=32, value_heads=4, unit_width=16, inference_batch=4)
        initial = dict(
            stats={},
            history=[],
            published=0,
            model=None,
            weights={},
            optimizer=None,
            torch_rng=None,
            cuda_rng=[torch.tensor([3])],
            xpu_rng=[torch.tensor([5])],
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cpu = Executor(directory, cfg, initial)
            first = sample()
            first.unit_targets = np.full((4, 2), -1.0, np.float32)
            first.unit_targets[3] = [1.0, 0.25]
            cpu.update([first])
            start = cpu.snapshot()
            with patch("training.haojie.backends.jax_tpu.check_device", return_value={}):
                other = JaxExecutor(
                    directory, replace(cfg, device="tpu"), dict(start, history=[], published=0)
                )
            before = other.snapshot()
            equal_tree(before["optimizer"], start["optimizer"], exact=True)
            ts = collate_states([first.state], torch.device("cpu"))
            with torch.no_grad():
                published = other.inference_model(0)
                result, _ = _dispatch(published, pad_states(ts, 4))
                event = Pending(result)
                event.synchronize()
                self.assertTrue(event.query())
                out = np.asarray(result)[:1]
                (_, _), v, wdl = published.evaluate(*ts)
                np.testing.assert_allclose(
                    out[:, :4], torch.cat([v[:, None], wdl], 1).numpy(), atol=0.01
                )
            rows = [sample(True), replace(sample(True), value_weight=0, aux_valid=False)]
            other.update([replace(rows[1], decisions=[])])
            self.assertEqual(other.stats["updates"], 1)
            torch.set_rng_state(start["torch_rng"])
            cpu.update(rows)
            torch.set_rng_state(start["torch_rng"])
            other.update(rows)
            for field in ("policy", "value", "auxiliary", "units", "gradient_norm"):
                self.assertAlmostEqual(cpu.stats["loss"][field], other.stats["loss"][field], delta=0.025)
            other.publish(2)
            saved = other.snapshot()
            validate_checkpoint_state(saved)
            self.assertEqual(saved["stats"]["updates"], 2)
            for key in ("torch_rng", "cuda_rng", "xpu_rng"):
                equal_tree(saved[key], cpu.snapshot()[key], exact=True)
            for name, p in cpu.master.items():
                sub = other.master[name]
                self.assertEqual(
                    cpu.optimizer.state[p].get("step"), other.optimizer.state[sub].get("step"), name
                )
            for name in ("local_policy.neutral_readout", "local_policy.spatial", "unit_future.0.weight"):
                equal_tree(
                    start["optimizer"]["master"][name], saved["optimizer"]["master"][name], exact=True
                )
            # 模拟早期 TPU 返回的列主序张量。恢复后必须可交给 CUDA 融合优化器。
            adamw = saved["optimizer"]["adamw"]
            for state in adamw["state"].values():
                if state["exp_avg"].ndim == 2:
                    for key in ("exp_avg", "exp_avg_sq"):
                        self.assertTrue(state[key].is_contiguous())
                        state[key] = state[key].T.contiguous().T
            resumed = Executor(directory, cfg, dict(saved, history=[], published=2))
            for p, state in resumed.optimizer.state.items():
                self.assertEqual(state["exp_avg"].stride(), p.stride())
                self.assertEqual(state["exp_avg_sq"].stride(), p.stride())
            equal_tree(resumed.snapshot()["optimizer"], saved["optimizer"], exact=True)
            resumed.update([first])
            self.assertEqual(resumed.stats["updates"], 3)

            # 同一批混合普通动作、路径、负记录引用、两类价值来源与单位未来监督。
            row = sample(count=20)
            features, _, _, rel, ids, _ = empty_bundle(6)
            features[:4], ids[:4] = row.state[0], row.state[4]
            ids[4:, 0] = 2
            features[3:5, 2] = [1, -1]
            features[4:, 12:15] = np.log1p([[5, 3, 20], [4, 3, 20]]) / 8
            rel[3, 4, 7] = 1
            row.state = (
                features,
                np.ones((2, 128), dtype=np.float32) / 8,
                np.array([3, 4], dtype=np.int32),
                rel,
                ids,
                np.array([[4, 1, 0], [5, 2, 0]], dtype=np.int32),
            )
            row.decisions[0][0][1][0, 7:10] = [-1, -2, 5]
            row.unit_targets = np.full((6, 2), -1.0, np.float32)
            row.unit_targets[3:5] = [[1, 0.75], [0, 0]]
            mixture = [row, replace(sample(True), terminal=False, bootstrap=True, value_weight=0.2)]
            torch.set_rng_state(saved["torch_rng"])
            cpu.update(mixture)
            torch.set_rng_state(saved["torch_rng"])
            other.update(mixture)
            for field in (
                "policy",
                "value",
                "terminal",
                "bootstrap",
                "auxiliary",
                "units",
                "gradient_norm",
            ):
                self.assertAlmostEqual(cpu.stats["loss"][field], other.stats["loss"][field], delta=0.035)
            for name, p in cpu.master.items():
                self.assertEqual(other.learner.steps[name], int(cpu.optimizer.state[p]["step"]), name)

            # 异步结果未通过数值检查时，主权重、动量和参数步数都不能提交。
            import jax

            previous, steps = other.learner.state, other.learner.steps.copy()
            invalid = jax.device_put(np.array([np.nan], np.float32))
            with (
                ThreadPoolExecutor(1) as worker,
                patch.object(other, "learn_worker", worker, create=True),
                patch.object(other.learner, "step", return_value=(None, invalid)),
            ):
                with self.assertRaisesRegex(FloatingPointError, "非有限"):
                    other.update(mixture)
            self.assertIs(other.learner.state, previous)
            self.assertEqual(other.learner.steps, steps)
