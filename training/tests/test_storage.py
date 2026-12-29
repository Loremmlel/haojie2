"""内存回放、历史权重和 v9 恢复点的完整生命周期验收。"""

import copy
import gc
import json
import os
import tempfile
import unittest
import weakref
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie.runtime.config import Config
from training.haojie.model import Network
from training.haojie.native import ACTION_FEATURES, RELATION_WIDTH
from training.haojie.transfer import export_run
from training.haojie.runtime.storage import GameBuffer, Replay, Weights, atomic_json, write_archive
from training.haojie.runtime.versions import FrozenVersions
from training.haojie.runtime.trainer import Trainer
from training.tests.helpers import empty_bundle, equal_tree, tiny_config, tiny_snapshot, tiny_trainer_config


def sample(writer, step=1, winner=None):
    options = (
        np.zeros((2, ACTION_FEATURES), np.float32),
        np.zeros((2, 22), np.int32),
        np.zeros((0, 4), np.int32),
    )
    writer.sample(
        empty_bundle(), [(options, np.array([0.25, 0.75], np.float32), 1.0)], 1, step
    )
    writer.transition({"ply": step, "winner": winner, "metrics": [step / 10] * 4})
    return writer.flush()


class StorageTests(unittest.TestCase):
    def test_terminal_masks_follow_trim_and_keep_draw_order(self):
        writer = GameBuffer(dict(id=9))
        replay = Replay(spread=False)
        for i in range(16):
            writer.sample(empty_bundle(), [], 1, i, version=i, decision=i % 3 == 0)
            writer.transition(dict(ply=i, winner=1 if i == 15 else None, metrics=[0.] * 4))
            if i % 4 == 3:
                replay.add(writer.flush())
        game = writer.data
        rng, ref = np.random.default_rng(77), np.random.default_rng(77)
        seen = set()
        for draw in range(33):
            if draw == 6:
                replay.max_bytes = game["bytes"] - 1
                replay.add(game)
            first = 0 if draw < 6 else 4
            available = [i for i in range(first, 16) if i not in seen]
            if not available:
                seen.clear()
                available = list(range(first, 16))
            selected = [i for i in available if i % 3 == 0] if draw % 4 == 1 else (
                [i for i in available if i >= 12] if draw % 4 == 2 else available
            )
            ref.integers(1)
            expected = int(ref.choice(selected or available))
            seen.add(expected)
            self.assertEqual(replay.batch(1, rng)[0].version, expected)
            self.assertEqual(replay.bytes, game["bytes"])
        self.assertEqual(rng.bit_generator.state, ref.bit_generator.state)
        replay._release(0)
        self.assertFalse(replay.terminal_masks)

    def test_replay_phases_track_draws_and_separate_truth_from_bootstrap(self):
        writer = GameBuffer(dict(id=3, opponent="self"))
        replay = Replay(games=[sample(writer, step=10)])
        replay.batch(1, np.random.default_rng(13))
        self.assertEqual(replay.by_phase["1-10"]["policy"], 1)
        writer.metadata.update(status="truncated", soft_target=dict(actor=1, ply=10,
                                                                   wdl=[.8, .1, .1], weight=.25))
        replay.batch(1, np.random.default_rng(17))
        terminal = GameBuffer(dict(id=4, opponent="self"))
        replay.add(sample(terminal, step=61, winner=2))
        replay.batch(4, np.random.default_rng(37), balance=True)
        self.assertEqual(replay.by_phase["61+"]["terminal"], 1)
        opening = replay.by_phase["1-10"]
        self.assertEqual((opening["terminal"], opening["bootstrap"], opening["supervised"]), (0, 4, 5))
        self.assertEqual(opening["value_weight"], 1.)

    def test_replay_counts_distinct_plies_and_actual_value_mass(self):
        pool = Replay()
        for i, outcome in enumerate((1, 2, "draw", 1)):
            writer = GameBuffer(dict(id=i, opponent="self"))
            for step in (1, 1, 5):
                pool.add(sample(writer, step, winner=outcome if step == 5 else None))
        rng = np.random.default_rng(3)
        for _ in range(3):
            pool.batch(4, rng, balance=True)
        # 四个终局，每批轮转各一行。首轮过完三个位置后每局的半回合仍只有两个。
        s = pool.by_phase["1-10"]
        self.assertEqual((s["terminal"], s["terminal_games"], s["terminal_plies"], s["final_four"]),
                         (12, 4, 8, 4))
        self.assertEqual(s["terminal_mass"], 3.)
        self.assertEqual(s["terminal_game_mass_sq"], 4 * .75 ** 2)
        self.assertEqual(s["terminal_p1_score"], 2.5)
        self.assertEqual(s["terminal_p1_mass"], 2.5 * .75)

    def test_replay_spread_keeps_offsets_masks_and_latest(self):
        writer = GameBuffer(dict(id=2, opponent="self"))
        pool = Replay(spread=True)
        for i in range(1, 9):
            if i % 2:
                sample(writer, step=i)
            else:
                writer.sample(empty_bundle(), [], 1, i, decision=True)
                writer.transition(dict(ply=i, winner=1 if i == 8 else None, metrics=[0.] * 4))
                writer.flush()
            writer.data["chunks"][-1]["versions"][0] = i
            pool.add(writer.data)
        g = writer.data
        pool.start_single_pass(g)
        rng = np.random.default_rng(417)
        seen = pool.batch(1, rng)[0].version
        for removed in (1, 3, 4):
            pool.max_bytes = pool.bytes - 1
            pool.add(g)
            self.assertTrue(all(c["versions"][0] != removed for c in g["chunks"]))
            self.assertLessEqual(pool.bytes, pool.max_bytes)
        self.assertEqual([c["versions"][0] for c in g["chunks"]], [2, 5, 6, 7, 8])
        rows, policies = pool.offsets[id(g)]
        self.assertEqual(np.diff(rows).tolist(), [1] * 5)
        self.assertEqual(np.diff(policies).tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(pool.terminal_masks[id(g)][0].tolist(),
                         [i != seen for i in (2, 5, 6, 7, 8)])
        remaining = {2, 5, 6, 7, 8} - {seen}
        self.assertEqual({pool.batch(1, rng)[0].version for _ in range(len(remaining))}, remaining)
        self.assertEqual(pool.bytes, 0)

        for kind in ("endgame", "course", "warmup", None):
            writer = GameBuffer(dict(id=0, **({kind: True} if kind else {})))
            pool = Replay(spread=True)
            for i in (1, 2, 7):
                pool.add(sample(writer, step=i))
            pool.max_bytes = pool.bytes - 1
            pool.add(writer.data)
            self.assertEqual(writer.data["chunks"][0]["plies"][0], 2 if kind else 1)
            pool.max_bytes = pool.bytes - 1
            pool.add(writer.data)
            self.assertEqual([c["plies"][0] for c in writer.data["chunks"]], [7])

    def test_replay_spread_covers_midgame_and_yields_to_final_four(self):
        for game_id in (0, 1):
            pool = Replay(spread=True)
            writer = GameBuffer(dict(id=game_id))
            for ply in (1, 11, 12, 21, 32, 38, 39, 40, 41):
                pool.add(sample(writer, step=ply))
            g = writer.data
            # 先淘汰序号 1、3，再轮到 2。序号 5 和 7 同为奇数，属于收官段而留下。
            for expected in ([1, 12, 21, 32, 38, 39, 40, 41],
                             [1, 12, 32, 38, 39, 40, 41],
                             [1, 32, 38, 39, 40, 41]):
                pool.max_bytes = pool.bytes - 1
                pool.add(g)
                self.assertEqual([c["plies"][0] for c in g["chunks"]], expected)
                for ends in pool.offsets[id(g)]:
                    self.assertEqual(np.diff(ends).tolist(), [1] * len(expected))
            self.assertEqual([c["steps"][0] for c in g["chunks"]], [0, 4, 5, 6, 7, 8])
            pool.max_bytes *= 2
            pool.add(sample(writer, step=50))
            self.assertEqual(pool.offsets[id(g)][0][-1] - pool.offsets[id(g)][0][0], 7)
            pool.discard(g)
            self.assertFalse(pool.retention)
        with self.assertRaisesRegex(ValueError, "replay_spread"):
            Config(replay_spread=2).validate()

    def test_replay_offsets_keep_sample_order_after_trim_and_append(self):
        # 各片段策略行数不同，中间和开头允许整段没有策略。
        writer = GameBuffer(dict(id=4, opponent="self"))
        replay = Replay(spread=False)
        for step in range(7):
            if step in (0, 3, 5):
                writer.sample(empty_bundle(), [], 1, step, slow=False)
                writer.transition(dict(ply=step, winner=None, metrics=[0.] * 4))
                data = writer.flush()
            else:
                data = sample(writer, step)
            data["chunks"][-1]["versions"][0] = step
            if step == 5:
                replay.max_bytes = data["bytes"] - 1
            replay.add(data)
        retained = [int(c["versions"][0]) for c in data["chunks"]]
        self.assertNotIn(0, retained)
        policies = [v for v in retained if v not in (0, 3, 5)]
        rng, reference = np.random.default_rng(8), np.random.default_rng(8)
        for _ in range(20):
            expected = []
            for candidates in (retained, policies, retained, retained):
                reference.integers(1)
                expected.append(candidates[reference.integers(len(candidates))])
            self.assertEqual([s.version for s in replay.batch(4, rng, balance=True)], expected)
        self.assertEqual(rng.bit_generator.state, reference.bit_generator.state)
        replay._release(0)
        self.assertFalse(replay.offsets)

    def test_multistep_reweights_available_plies_and_projects_before_averaging(self):
        # 分叉局保持未校准基线，逐项锁定已有投影顺序。
        writer = GameBuffer(dict(id=8, opponent="self", endgame=True))
        writer.sample(empty_bundle(), [], 2, 5)
        writer.transition(dict(ply=5, winner=None, metrics=[0.] * 4))
        replay = Replay(games=[writer.flush()])
        rng = np.random.default_rng(37)

        def draw(**kw):
            return replay.batch(1, rng, **kw)[0]

        # 目标相对二号方。t+2 的 Q 为 +1，先投影到本回合的 ±0.8，再混入 75%。
        writer.sample(empty_bundle(), [], 1, 7, wdl=[.6, .2, .2], deep_q=-1.)
        early = draw()
        self.assertEqual(early.horizons, (2,))
        np.testing.assert_allclose(early.wdl, [.65, .2, .15])
        writer.sample(empty_bundle(), [], 2, 9, wdl=[0., .6, .4], slow=False)
        middle = draw()
        self.assertEqual(middle.horizons, (2, 4))
        np.testing.assert_allclose(middle.wdl, [.325, .4, .275])
        # t+6 同一回合反应换人，两根 Q 换向后等权，仍以该回合首根为基准。
        writer.sample(empty_bundle(), [], 2, 11, wdl=[1., 0., 0.], deep_q=-.4)
        writer.sample(empty_bundle(), [], 1, 11, wdl=[0., 1., 0.], deep_q=.8)
        writer.sample(empty_bundle(), [], 1, 13, wdl=[1., 0., 0.], deep_q=1.)
        late = draw()
        self.assertEqual(late.horizons, (2, 4, 6))
        self.assertTrue(late.consistency and late.mixed)
        self.assertEqual(late.value_weight, .05)
        np.testing.assert_allclose(late.wdl, [.35, .8/3, 1.15/3])
        self.assertEqual(late.wdl.dtype, np.float32)
        unmixed = draw(deep_value_mix=0)
        self.assertFalse(unmixed.mixed)
        np.testing.assert_allclose(unmixed.wdl, [.4, .8/3, 1/3])
        np.testing.assert_allclose(early.wdl, [.65, .2, .15])

    def test_multistep_requires_anchor_and_skips_missing_history_turn(self):
        writer = GameBuffer(dict(id=9, opponent="history"))
        replay = Replay(games=[sample(writer, step=3)])
        rng = np.random.default_rng(77)
        writer.sample(empty_bundle(), [], 1, 9, wdl=[0., 0., 1.], deep_q=1.)
        self.assertFalse(replay.batch(1, rng)[0].consistency)
        writer.metadata["predictions"][5] = (2, [1., 0., 0.])
        row, = replay.batch(1, rng)
        self.assertEqual(row.horizons, (2, 6))
        self.assertTrue(row.mixed)
        np.testing.assert_allclose(row.wdl, [.375, 0., .625])
        writer.metadata.update(status="truncated", winner=None)
        row, = replay.batch(1, rng)
        self.assertFalse(row.consistency or row.mixed or row.value_weight or row.horizons)

    def test_conditional_calibration_preserves_draw_and_pairs_before_q_without_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = tiny_trainer_config()
            trainer = Trainer(folder, cfg)
            writer = GameBuffer(dict(id=1, opponent="self"))
            meta = writer.metadata
            trainer.value_monitor.observe(meta, dict(
                steps=1, sample=dict(actor=2, ply=5, wdl=[.5, 0., .5]),
            ))
            writer.sample(empty_bundle(), [], 2, 5)
            writer.transition(dict(ply=5, metrics=[0.] * 4, winner=None))
            trainer.replay.add(writer.flush())
            monitor = meta["value_monitor"]

            def draw(rng):
                return trainer.replay.batch(1, rng, deep_value_mix=1.)[0]

            # 缺 t+2 不得入组。非和棋的胜负比从 9:1 变成 3:1，和棋仍为 3/8。
            future = meta["predictions"]
            future[6] = (1, [.25, .5, .25])
            self.assertFalse(draw(np.random.default_rng(1)).consistency)
            odd = future.pop(6)
            future[7] = (2, [.5625, .375, .0625])
            reference_rng = np.random.default_rng(2)
            expected = draw(reference_rng)
            np.testing.assert_array_equal(expected.wdl, [.46875, .375, .15625])
            self.assertEqual(monitor["calibration"], [1, .25, .25**2, .34375, .34375**2])
            future[6] = odd
            meta["deep_predictions"] = {6: (1., 1)}
            rng = np.random.default_rng(2)
            actual = draw(rng)
            self.assertEqual(rng.bit_generator.state, reference_rng.bit_generator.state)
            np.testing.assert_array_equal(actual.wdl, [.234375, .4375, .328125])
            self.assertEqual(actual.horizons, (1, 2))
            self.assertTrue(actual.mixed)
            self.assertEqual(monitor["teacher"], [1, .421875, .421875**2, .546875, .546875**2])
            self.assertNotIn("multistep", monitor)
            self.assertEqual(monitor["calibration"], [2, .75, .25**2+.5**2, .890625, .34375**2+.546875**2])
            workers = {0: [dict(game=writer.game, buffer=writer.data,
                                rng=np.random.default_rng(1).bit_generator.state)]}
            payload = trainer.checkpoint_snapshot(workers, tiny_snapshot())
            trainer.write_checkpoint(payload)
            restored = Trainer(folder, cfg, resume=True)
            saved = restored.saved_workers[0][0]["buffer"]["metadata"]
            self.assertEqual(saved["value_monitor"]["calibration"], monitor["calibration"])
            # 搜索升级时整个旧窗口随旧 Q 清除，已有首根 WDL 仍供在途局续走。
            payload.update(training_version="v9.5", search_version="v9.5")
            payload["value_monitor"]["live"] = [(.1, .3)]
            with patch.object(torch, "load", return_value=payload):
                migrated = Trainer(folder, cfg, resume=True)
            old = migrated.saved_workers[0][0]["buffer"]["metadata"]
            self.assertFalse(migrated.value_monitor.live)
            self.assertNotIn("value_monitor", old)
            self.assertNotIn("deep_predictions", old)
            self.assertEqual(old["predictions"], future)
            meta["status"] = "truncated"
            self.assertFalse(draw(rng).consistency)
            self.assertEqual(monitor["calibration"][0], 2)
            trainer.value_monitor.finish(meta, 10)
            saved["winner"] = 2
            restored.value_monitor.finish(saved, 11)
            truncated, terminal = map(json.loads, restored.value_monitor.log.read_text(encoding="utf8").splitlines())
            self.assertNotIn("calibration", truncated)
            self.assertEqual(terminal["consistency_target"], "uniform_1_6_conditional_t2")
            self.assertEqual(terminal["calibration"], dict(
                draws=2, before=(.25**2+.5**2)/2, after=(.34375**2+.546875**2)/2))
            self.assertEqual(restored.value_monitor.report()["calibration"], dict(
                games=1, **terminal["calibration"]))

    def test_conditional_temperature_excludes_forks_and_does_not_scale_q(self):
        for fork in (True, False):
            writer = GameBuffer(dict(id=6, opponent="self" if fork else "history", endgame=fork))
            replay = Replay(games=[sample(writer)])
            rng = np.random.default_rng(72)
            writer.metadata["predictions"][3] = (2, [.9, 0., .1])
            writer.metadata["deep_predictions"] = {3: (.6, 1)}
            v = -.8 if fork else -.5
            for mix in (0, .75, 1):
                row, = replay.batch(1, rng, deep_value_mix=mix)
                score = (1-mix) * v + mix * .6
                np.testing.assert_allclose(row.wdl, [(1+score)/2, 0., (1-score)/2])
            writer.metadata["predictions"][3] = (1, [1., 0., 1.e-36])
            self.assertAlmostEqual(float(replay.batch(1, rng, deep_value_mix=0)[0].wdl[2])
                                   / (1.e-36 if fork else 1.e-18), 1., places=6)

    def test_all_available_horizons_are_equal_without_monitor(self):
        writer = GameBuffer(dict(id=8, opponent="self"))
        replay = Replay(games=[sample(writer)])
        rng = np.random.default_rng(7)
        future = writer.metadata["predictions"]
        for i in range(1, 7):
            # t+1 到 t+6 依次为两个胜、两个和、两个负，奇偶时点都可能换人。
            future[i + 1] = (1, np.eye(3)[(i - 1) // 2].tolist())
        future[2] = (2, [0., 0., 1.])
        future[7] = (2, [1., 0., 0.])
        future[8] = (1, [1., 0., 0.])
        row, = replay.batch(1, rng)
        self.assertEqual(row.horizons, (1, 2, 3, 4, 5, 6))
        np.testing.assert_array_equal(row.wdl, np.full(3, 1/3, np.float32))
        del future[5]
        row, = replay.batch(1, rng)
        self.assertEqual(row.horizons, (1, 2, 3, 5, 6))
        np.testing.assert_allclose(row.wdl, [.4, .2, .4])
        del future[3]
        self.assertFalse(replay.batch(1, rng)[0].consistency)

    def test_deep_teacher_uses_only_available_same_ply_returns_and_keeps_draw(self):
        writer = GameBuffer(dict(id=3, opponent="self", endgame=True))
        writer.sample(empty_bundle(), [], 2, 5)
        writer.transition(dict(ply=5, winner=None, metrics=[0.] * 4))
        replay = Replay(games=[writer.flush()])
        rng = np.random.default_rng(14)

        def draw(mix=.5):
            return replay.batch(1, rng, deep_value_mix=mix)[0]

        # 后续根还在打包，旧位置已经可以抽到。缺少 t+2 时，已有的 t+1 也不能参与。
        writer.sample(empty_bundle(), [], 2, 6, wdl=[1., 0., 0.], deep_q=-1.)
        self.assertFalse(draw().consistency)
        writer.sample(empty_bundle(), [], 1, 7, wdl=[.75, .2, .05], slow=False)
        fallback = draw()
        self.assertTrue(fallback.mixed)
        np.testing.assert_allclose(fallback.wdl, [.275, .1, .625])
        writer.sample(empty_bundle(), [], 2, 7, wdl=[1., 0., 0.], deep_q=1.)
        np.testing.assert_allclose(draw(1).wdl, [.4, .1, .5])
        writer.sample(empty_bundle(), [], 1, 7, wdl=[1., 0., 0.], deep_q=-.2)
        mixed = draw()
        self.assertTrue(mixed.mixed and mixed.consistency)
        self.assertEqual(mixed.value_weight, .05)
        np.testing.assert_allclose(mixed.wdl, [.4375, .1, .4625])
        np.testing.assert_allclose(draw(0).wdl, [.525, .1, .375])
        writer.metadata.update(status="truncated", soft_target=dict(
            actor=1, ply=8, wdl=[1., 0., 0.], weight=.25))
        truncated = draw()
        self.assertTrue(truncated.bootstrap and not truncated.mixed)
        np.testing.assert_array_equal(truncated.wdl, [0, 0, 1])
        writer.metadata.update(status="terminal", winner=2)
        result = draw()
        self.assertTrue(result.terminal and not result.mixed)
        np.testing.assert_array_equal(result.wdl, [1, 0, 0])

    def test_deep_teacher_excludes_course_warmup_and_fast_inputs(self):
        for flags in (dict(course=True), dict(warmup=True), {}):
            writer = GameBuffer(dict(id=1, **flags))
            writer.sample(empty_bundle(), [], 1, 2, slow=bool(flags), wdl=[1., 0., 0.], deep_q=1.)
            self.assertNotIn("deep_predictions", writer.metadata)
        for invalid in (-.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                Config(deep_value_mix=invalid).validate()
        for invalid in (.9, 2.1, float("nan")):
            with self.assertRaises(ValueError):
                Config(value_temperature=invalid).validate()

    def test_negative_return_does_not_change_policy_slot_population(self):
        writer = GameBuffer(dict(id=4, opponent="self"))
        replay = Replay(games=[sample(writer)])
        writer.sample(empty_bundle(), [], 1, 3, wdl=[.4, 0., .6], deep_q=-.5)
        rows = replay.batch(8, np.random.default_rng(2), balance=True)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row.mixed and row.decisions for row in rows))

    def test_two_terminal_slots_prefer_distinct_games_without_waiting(self):
        for remaining in (1, 128):
            rows = [sample(GameBuffer(dict(id=i)), winner=i) for i in (1, 2)]
            for g in rows:
                g["metadata"]["terminal_draws"] = 128 - remaining
            replay = Replay(games=rows)
            batch = replay.batch(8, np.random.default_rng(1), balance=True)
            self.assertEqual({int(s.wdl.argmax()) for s in batch[:2]}, {0, 2})
            self.assertEqual(len(batch), 2 if remaining == 1 else 8)
        single = Replay(games=[sample(GameBuffer(dict(id=3)), winner=1)])
        self.assertEqual(len(single.batch(8, np.random.default_rng(1), balance=True)), 8)

    def test_sparse_natural_results_limit_weight_and_reserve_distinct_games(self):
        for size, population, slots, weight in [
            (32, 1, 1, .0625), (32, 2, 2, .125), (32, 8, 2, .125), (32, 9, 3, .1875),
            (32, 12, 3, .1875), (32, 13, 4, .25), (32, 29, 8, .5), (32, 99, 8, .5),
            (16, 1, 1, .5), (8, 1, 1, 1.), (64, 1, 1, .0625), (64, 10, 5, .3125),
        ]:
            with self.subTest(size=size, slots=slots):
                finished = [sample(GameBuffer(dict(id=i)), winner=1) for i in range(population)]
                live = sample(GameBuffer(dict(id=100)))
                replay = Replay(games=[*finished, live])
                batch = replay.batch(size, np.random.default_rng(42), balance=True)
                self.assertEqual(len(batch), size)
                self.assertEqual([(s.terminal_game, s.value_weight) for s in batch if s.terminal],
                                 [(i, weight) for i in range(slots)])
                totals = replay.contributions["terminal"]
                self.assertEqual((totals["draws"], totals["value_weight"]), (slots, slots * weight))

    def test_last_truncated_draw_falls_back_to_undiluted_terminal_pool(self):
        finished = sample(GameBuffer(dict(id=1)), winner=1)
        truncated = sample(GameBuffer(dict(id=2)))
        truncated["metadata"].update(status="truncated", truncated_draws=Replay.truncated_reuse - 1)
        replay = Replay(games=[finished, truncated])
        batch = replay.batch(32, np.random.default_rng(1), balance=True)
        self.assertEqual([s.value_weight for s in batch if s.terminal], [1.] * 31)
        self.assertEqual(replay.contributions["terminal"]["value_weight"], 31.)

    def test_terminal_rotation_limits_repeated_games_and_survives_release(self):
        rng = np.random.default_rng(35)
        live = sample(GameBuffer(dict(id=100)))
        finished = []
        for i in range(17):
            writer = GameBuffer(dict(id=i))
            count = 3 if i == 2 else 6
            for step in range(count):
                sample(writer, step + 1, 1 if step + 1 == count else None)
            finished.append(writer.data)
        replay = Replay(games=[live, *finished])
        self.assertEqual([Replay.terminal_slots(32, k) for k in (0, 1, 8, 9, 16, 17, 100)],
                         [0, 1, 1, 2, 2, 3, 8])
        self.assertEqual(Replay.terminal_slots(64, 16), 4)
        replay.add(finished[0])
        for i in range(7):
            batch = replay.batch(32, rng, balance=True)
            self.assertEqual([s.terminal_game for s in batch if s.terminal],
                             [(5 * i + j) % 17 for j in range(5)])
        # 队首耗尽时，后续席位不能错位到同局或在途局。
        batch = replay.batch(32, rng, balance=True)
        self.assertEqual([s.terminal_game for s in batch if s.terminal], [1, 2, 3, 4, 5])
        self.assertNotIn(id(finished[2]), replay.terminals)
        self.assertEqual([s.terminal_game for s in replay.batch(32, rng, balance=True)
                          if s.terminal], [6, 7, 8, 9])
        self.assertEqual(replay.bytes, sum(g["bytes"] for g in replay.games))

    def test_single_pass_tracks_unseen_rows_through_eviction(self):
        for first_draw in (0, 1):
            writer = GameBuffer(dict(id=9, endgame=True))
            for i in range(2):
                writer.sample(empty_bundle(), [], 1, i, version=i)
                writer.transition(dict(ply=i, winner=1 if i else None, metrics=[0.] * 4))
                writer.flush()
            game = writer.data
            live = sample(GameBuffer(dict(id=10)))
            replay = Replay(games=[game, live])
            rng = np.random.default_rng(1 if first_draw == 0 else 0)
            self.assertEqual(replay.batch(32, rng, balance=True)[0].version, first_draw)
            replay.max_bytes = replay.bytes - 1
            replay.add(game)
            if first_draw == 0:
                self.assertEqual(replay.batch(32, rng, balance=True)[0].version, 1)
            self.assertNotIn(id(game), replay.terminals)
            self.assertNotIn(id(game), replay.terminal_masks)
            self.assertEqual(replay.bytes, live["bytes"])

    def test_balanced_replay_caps_long_games_and_matches_offline_sampling(self):
        from training.tests.probe_value_ablation import Trial, TRIALS

        writer = GameBuffer(dict(id=3))
        for i in range(270):
            writer.sample(empty_bundle(), [], 1, 1 + i // 3, version=i, decision=i % 5 == 1)
            writer.transition(dict(ply=1 + i // 3, winner=2 if i == 269 else None, metrics=[0.] * 4))
        game = writer.flush()
        short = sample(GameBuffer(dict(id=4, endgame=True)), winner=1)
        live = sample(GameBuffer(dict(id=100)))
        recipe = TRIALS["split16"]
        trial = Trial(*recipe[:4], spread=4)
        for archived in copy.deepcopy([live, short, game]):
            trial.add(archived)
        replay = Replay(games=[live, short, game])
        rng, ref = np.random.default_rng(31), np.random.default_rng(31)
        versions = set()
        for step in range(256):
            batch = replay.batch(32, rng, balance=True)
            expected = trial.batch(32, ref, balance=True)
            self.assertEqual([(s.terminal_game, s.version) for s in batch],
                             [(s.terminal_game, s.version) for s in expected])
            self.assertEqual(batch[0].value_weight, (2 if step == 0 else 1) / recipe[4])
            versions.add(next(s.version for s in batch if s.terminal_game == 3))
        self.assertEqual(len(versions), 256)
        self.assertFalse(replay.terminals)
        self.assertEqual(replay.contributions["terminal"]["positions"], 257)
        self.assertEqual(rng.bit_generator.state, ref.bit_generator.state)

    def test_spread_window_bounds_per_game_weight_without_new_random_draws(self):
        from training.tests.probe_value_ablation import Trial

        source = [sample(GameBuffer(dict(id=100)))]
        for i in range(17):
            writer = GameBuffer(dict(id=i))
            for step in range(12):
                writer.sample(empty_bundle(), [], 1, step + 1, version=i * 12 + step)
                writer.transition(dict(ply=step + 1, winner=2 if step == 11 else None, metrics=[0.] * 4))
            source.append(writer.flush())
        probe = Trial("GCLG", 256, 256, None, spread=4)
        for game in copy.deepcopy(source):
            probe.add(game)
        replay = Replay(games=source)
        rng, ref = np.random.default_rng(20), np.random.default_rng(20)
        counts = [0] * 17
        seen = set()
        for _ in range(32):
            batch = replay.batch(32, rng, balance=True)
            other = probe.batch(32, ref, balance=True)
            self.assertEqual([s.version for s in batch], [s.version for s in other])
            self.assertEqual(len({s.terminal_game for s in batch if s.terminal}), 5)
            for row in batch[:5]:
                self.assertEqual(row.value_weight, 5 / 16)
                counts[row.terminal_game] += 1
                seen.add(row.version)
        self.assertEqual(len(seen), 160)
        self.assertEqual((min(counts), max(counts)), (9, 10))
        self.assertEqual(rng.bit_generator.state, ref.bit_generator.state)

    def test_replay_draws_do_not_advance_game_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config(batch=8)
            left, right = Trainer(tmp, cfg), Trainer(tmp, cfg)
            # 单候选抽样可不消耗 PCG，提供两个不同位置以实际推进回放流。
            writer = GameBuffer(dict(id=42))
            sample(writer)
            left.replay.add(sample(writer, step=2))
            self.assertEqual(len(left.training_batch()), 8)
            self.assertNotEqual(left.replay_rng.bit_generator.state, right.replay_rng.bit_generator.state)
            self.assertEqual(left.game(), right.game())
            self.assertEqual(left.rng.bit_generator.state, right.rng.bit_generator.state)

    def test_terminal_rotation_handles_eviction_truncation_and_course(self):
        completed = [sample(GameBuffer(dict(id=i)), winner=2) for i in range(3)]
        live = sample(GameBuffer(dict(id=10)))
        truncated = sample(GameBuffer(dict(id=11)))
        truncated["metadata"].update(status="truncated", truncated_draws=31)
        course = sample(GameBuffer(dict(id=12, course=True)), winner=1)
        replay = Replay(capacity=5, games=[*completed, live, truncated, course])
        self.assertEqual(list(replay.terminals), [id(g) for g in completed[1:]])
        batch = replay.batch(32, np.random.default_rng(7), balance=True, course_fraction=.25)
        self.assertEqual([s.terminal_game for s in batch if s.terminal and not s.course], [1])
        self.assertEqual(batch[0].value_weight, 1.)
        self.assertNotIn(id(truncated), replay.offsets)
        self.assertEqual(len(batch), 32)
        self.assertLessEqual(sum(s.course for s in batch), 8)
        self.assertFalse(any(s.terminal_game is not None for s in batch if s.course))
        replay.max_bytes = live["bytes"]
        replay.add(live)
        self.assertFalse(replay.terminals)

    def test_retention_default_migrates_missing_config_and_respects_explicit_fifo(self):
        from training.haojie.runtime.config import resume_settings
        from training.haojie.web.settings import validate

        self.assertTrue(Replay().replay_spread)
        self.assertEqual(Config.fresh().replay_spread, 1)
        with tempfile.TemporaryDirectory() as tmp:
            old = Trainer(tmp, tiny_trainer_config(), initial_weights=Network(tiny_config()).state_dict())
            old.next_game = 73
            payload = old.checkpoint_snapshot({}, tiny_snapshot())
            del payload["config"]["replay_spread"]
            old.write_checkpoint(payload)
            before = (Path(tmp) / "checkpoint.pt").read_bytes()
            resumed = Trainer(tmp, {}, resume=True)
            self.assertTrue(resumed.replay.replay_spread)
            self.assertEqual(resumed.run_first_game, 73)
            self.assertEqual(resumed.replay_rng.bit_generator.state, payload["replay_rng"])
            self.assertEqual(resumed.stats["updates"], payload["stats"]["updates"])
            self.assertFalse(resumed.replay.games)
            self.assertEqual(validate({}, resume_settings(payload))["replay_spread"], 1)
            fifo = Trainer(tmp, {"replay_spread": 0}, resume=True)
            self.assertFalse(fifo.replay.replay_spread)
            self.assertEqual((Path(tmp) / "checkpoint.pt").read_bytes(), before)
            fifo.write_checkpoint(fifo.checkpoint_snapshot({}, tiny_snapshot()))
            self.assertFalse(Trainer(tmp, {}, resume=True).replay.replay_spread)

    def test_cli_resume_loads_once_and_only_overrides_current_options(self):
        from training.haojie.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config(batch=5, seconds=60, games=3, updates=2)
            original = Trainer(tmp, cfg, initial_weights=Network(tiny_config()).state_dict())
            original.write_checkpoint(original.checkpoint_snapshot({}, tiny_snapshot()))
            argv = ["haojie", "run", "--directory", tmp, "--resume", "--games", "4"]
            with (
                patch("sys.argv", argv),
                patch("training.haojie.runtime.memory_guard.MemoryGuard"),
                patch("torch.load", wraps=torch.load) as load,
                patch.object(Trainer, "run", autospec=True) as run,
            ):
                main()
            load.assert_called_once()
            restored = run.call_args.args[0].config
            expected = tiny_trainer_config(batch=5, games=4)
            self.assertEqual(restored, expected)
            self.assertEqual(Trainer(tmp, {"games": 4}, resume=True).config, expected)

    def test_earliest_v9_checkpoint_predates_the_search_cost_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config()
            original = Trainer(tmp, cfg)
            payload = original.checkpoint_snapshot({}, tiny_snapshot())
            for key in ("training_version", "search_version", "search_costs", "replay_rng",
                        "value_monitor", "default_save_seconds", "default_inference_model_limit"):
                del payload[key]
            with patch.object(torch, "load", return_value=payload):
                restored = Trainer(tmp, cfg, resume=True)
            self.assertFalse(restored.search_costs)
            self.assertEqual(restored.rng.bit_generator.state, payload["rng"])
            self.assertEqual(restored.replay_rng.bit_generator.state, original.replay_rng.bit_generator.state)

    def test_checkpoint_rejects_corrupt_pcg64_before_restore_or_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config()
            trainer = Trainer(tmp, cfg)
            rng = np.random.default_rng(23)
            rng.integers(1, 2**32)
            lane = dict(buffer=GameBuffer(dict(id=3)).flush(), rng=rng.bit_generator.state)
            payload = trainer.checkpoint_snapshot({-1: [lane]}, tiny_snapshot())
            trainer.write_checkpoint(payload)
            path = Path(tmp) / "checkpoint.pt"
            before = path.read_bytes()
            restored = Trainer(tmp, cfg, resume=True)
            self.assertEqual(restored.saved_workers[-1][0]["rng"], rng.bit_generator.state)
            for stream in (payload["rng"], payload["replay_rng"], payload["workers"][-1][0]["rng"]):
                for damage in (dict(state=dict(state=0, inc=0)), dict(state=dict(state=1 << 128, inc=1)),
                               dict(has_uint32=2), dict(uinteger=1 << 32)):
                    with self.subTest(damage=damage), patch.dict(stream, damage):
                        with self.assertRaisesRegex(ValueError, "PCG64"):
                            trainer.write_checkpoint(payload)
                        with patch.object(torch, "load", return_value=payload):
                            with self.assertRaisesRegex(ValueError, "PCG64"):
                                Trainer(tmp, cfg, resume=True)
            without_replay = payload.copy()
            del without_replay["replay_rng"]
            with self.assertRaisesRegex(ValueError, "回放 PCG64"):
                trainer.write_checkpoint(without_replay)
            del payload["workers"][-1][0]["rng"]
            with self.assertRaisesRegex(ValueError, "PCG64"):
                trainer.write_checkpoint(payload)
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_snapshot_keeps_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, tiny_trainer_config())
            payload = trainer.checkpoint_snapshot({}, tiny_snapshot())
            trainer.write_checkpoint(payload)
            path = Path(tmp) / "checkpoint.pt"
            before = path.read_bytes()
            payload["optimizer"]["master"]["norm.weight"].fill_(float("nan"))
            with self.assertRaisesRegex(ValueError, "主权重"):
                trainer.write_checkpoint(payload)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix(".tmp").exists())
            torch.save(dict(payload, optimizer=None), path)
            with self.assertRaisesRegex(ValueError, "AdamW"):
                Trainer(tmp, {}, resume=True)

    def test_evaluation_and_restore_require_the_same_learner_weights(self):
        from training.haojie.evaluation import checkpoint_weights
        from training.haojie.runtime.gpu import Executor

        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config()
            trainer = Trainer(tmp, cfg)
            saved = trainer.checkpoint_snapshot({}, tiny_snapshot())
            # 发布版可落后于学习器。
            saved["weights"][0] = copy.deepcopy(saved["model"])
            saved["weights"][0]["norm.weight"][0] += 1
            trainer.write_checkpoint(saved)
            before = (Path(tmp) / "checkpoint.pt").read_bytes()
            checkpoint_weights(saved)
            Executor(tmp, cfg, dict(saved, history=[]))
            saved["model"]["norm.weight"][0] += 2
            for action in (lambda: trainer.write_checkpoint(saved), lambda: checkpoint_weights(saved),
                           lambda: Executor(tmp, cfg, dict(saved, history=[]))):
                with self.assertRaisesRegex(ValueError, "BF16 模型与 FP32 主权重不一致 norm.weight"):
                    action()
            self.assertEqual((Path(tmp) / "checkpoint.pt").read_bytes(), before)

    def test_save_flushes_each_lane_before_replay_can_evict_its_tail(self):
        from training.haojie.runtime.pipeline import Coordinator

        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, tiny_trainer_config(games_per_worker=2, replay_games=1))
            pool = Mock()
            pool.take_records.return_value = []
            pool.barrier.return_value = {"ready": True}
            pool.snapshot.side_effect = lambda: [{"lane": 0}, {"lane": 1}]
            coordinator = Coordinator(trainer, pool, 0.)
            self.addCleanup(coordinator.checkpoint_writer.shutdown)
            coordinator.native_stats = Mock()
            coordinator.local.call = Mock(return_value=dict(tiny_snapshot(), stats={}))
            trainer.write_checkpoint = Mock(return_value=0.)
            first, last = GameBuffer(dict(id=1)), GameBuffer(dict(id=2))
            coordinator.writers = {0: first, 1: last}
            # 第二局已有旧片段。第一局入池会淘汰它，第二局的新增位置仍应随后入池。
            last.sample(empty_bundle(), [], 1, 1)
            last.transition(dict(ply=1, metrics=[0.] * 4, winner=None))
            trainer.flush_replay(last)
            for writer in (first, last):
                writer.sample(empty_bundle(), [], 1, 2)
                writer.transition(dict(ply=2, metrics=[0.] * 4, winner=None))
            coordinator.save(background=True)
            coordinator.save()
            replay = trainer.replay
            self.assertIs(replay.games[0], last.data)
            tail, = last.data["chunks"]
            self.assertEqual(tail["plies"].tolist(), [2])
            self.assertEqual(replay.bytes, last.data["bytes"])
            self.assertGreater(replay.bytes, 0)
            self.assertEqual(trainer.stats["samples"], 3)
            self.assertEqual(trainer.credit, 3 * trainer.config.sample_reuse)
            saved = trainer.write_checkpoint.call_args.args[0]["workers"][0]
            self.assertEqual([lane["buffer"]["credited"] for lane in saved], [1, 2])
            self.assertTrue(all(not lane["buffer"]["chunks"] for lane in saved))
            replay.discard(last.data)
            self.assertEqual(replay.bytes, 0)

    def test_background_snapshot_isolates_mutable_game_and_training_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, tiny_trainer_config())
            writer = GameBuffer(dict(id=7))
            sample(writer)
            writer.metadata.update(recent=[{"observation": {"ply": 5}}],
                                   value_monitor={"plies": {5: [2, .1]}})
            trainer.endgames.extend(writer.metadata["recent"])
            trainer.pool.add(4, 1)
            snapshot = trainer.checkpoint_snapshot({0: [dict(buffer=writer.data)]}, tiny_snapshot())
            sample(writer, 2)
            writer.metadata["recent"].clear()
            writer.metadata["value_monitor"]["plies"][5][0] += 1
            trainer.endgames.clear()
            trainer.pool.record(4, 1)
            trainer.replay.contributions["running"]["games"] += 1
            saved = snapshot["workers"][0][0]["buffer"]
            self.assertEqual(saved["chunks"], [])
            self.assertEqual(len(saved["metadata"]["timeline"]), 1)
            self.assertEqual(saved["metadata"]["value_monitor"]["plies"][5], [2, .1])
            self.assertEqual(saved["metadata"]["recent"], [{"observation": {"ply": 5}}])
            self.assertEqual(snapshot["endgames"], saved["metadata"]["recent"])
            self.assertEqual(snapshot["pool"][0]["matches"], 0)
            self.assertEqual(snapshot["stats"]["replay_sources"]["running"]["games"], 0)

    def test_proof_flag_survives_replay(self):
        writer = GameBuffer({"id": 15})
        options = (np.zeros((2, ACTION_FEATURES), np.float32), np.zeros((2, 22), np.int32),
                   np.zeros((0, 4), np.int32))
        writer.sample(empty_bundle(), [(options, np.array([1., 0.], np.float32), 1.)],
                      1, 1, slow=False, proven=True)
        writer.transition(dict(ply=1, winner=None, metrics=[0.] * 4))
        row, = Replay(games=[writer.flush()]).batch(1, np.random.default_rng(1))
        self.assertTrue(row.proven)

    def test_first_future_ply_and_independent_published_weights(self):
        writer = GameBuffer({"id": 9})
        writer.sample(empty_bundle(), [], 2, 1)
        for ply, metric in ((1, 0.1), (2, 0.2), (3, 0.4), (3, 0.9)):
            writer.transition({"ply": ply, "winner": None, "metrics": [metric] * 4})
        row = Replay(games=[writer.flush()]).batch(1, np.random.default_rng(1))[0]
        self.assertTrue(row.aux_valid)
        np.testing.assert_array_equal(row.auxiliary, np.full(4, -0.4, np.float32))
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            net = Network(tiny_config())
            versions = FrozenVersions(net, Weights(directory), limit=1, published=0, pending={})
            original = net.state.weight.clone()
            versions.publish(0, net)
            net.state.weight.add_(1.0)
            torch.testing.assert_close(
                versions.freeze()["model"]["state.weight"], original, rtol=0, atol=0
            )

    def test_atomic_status_retries_windows_reader_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            atomic_json(path, 1)
            original = os.replace
            locked = PermissionError("目标被读者占用")
            locked.winerror = 5
            attempts = []

            def replace(source, target):
                attempts.append(path.read_text(encoding="utf-8"))
                if len(attempts) == 1:
                    raise locked
                original(source, target)

            with patch(
                "training.haojie.runtime.storage.os.replace", side_effect=replace
            ):
                atomic_json(path, 2)
            self.assertEqual(attempts, ["1", "1"])
            self.assertEqual(path.read_text(encoding="utf-8"), "2")

    def test_archive_keeps_uncommitted_branches_outside_the_current_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            canonical = models / "model-00000017.pt"
            stale = canonical.with_suffix(".tmp")
            stale.write_bytes(b"interrupted")
            previous = set()
            for value in (1, 2, 3):
                # 模拟两次从入池前的检查点恢复。步号相同，学习状态可以不同。
                state = {"value": torch.tensor([value], dtype=torch.bfloat16)}
                write_archive(models, 17, state)
                self.assertEqual(Weights(models, history=[17]).get(17)["value"].item(), value)
                self.assertEqual([canonical], list(models.glob("model-*.pt")))
                backups = list(models.glob("previous-00000017-*.pt"))
                self.assertEqual(len(backups), len(previous))
                self.assertEqual({p.read_bytes() for p in backups}, previous)
                previous.add(canonical.read_bytes())
            self.assertEqual(stale.read_bytes(), b"interrupted")

    def test_archive_failure_preserves_the_previous_branch(self):
        with tempfile.TemporaryDirectory() as directory:
            canonical = Path(directory) / "model-00000017.pt"
            canonical.write_bytes(b"uncommitted")
            weights = {"value": torch.tensor([2])}
            for target in ("torch.save", "shutil.copyfileobj", "training.haojie.runtime.storage.replace_saved_file"):
                with self.subTest(target=target), patch(target, side_effect=OSError("写入失败")):
                    with self.assertRaisesRegex(OSError, "写入失败"):
                        write_archive(directory, 17, weights)
                self.assertEqual(canonical.read_bytes(), b"uncommitted")
                self.assertEqual(list(Path(directory).iterdir()), [canonical])

            def interrupt_after_replace(source, target):
                os.replace(source, target)
                raise KeyboardInterrupt

            with patch("training.haojie.runtime.storage.replace_saved_file", interrupt_after_replace):
                with self.assertRaises(KeyboardInterrupt):
                    write_archive(directory, 17, weights)
            previous, = Path(directory).glob("previous-*.pt")
            self.assertEqual(previous.read_bytes(), b"uncommitted")
            self.assertEqual(Weights(directory, history=[17]).get(17)["value"].item(), 2)

    def test_memory_sampling_and_releases_evicted_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Replay(capacity=2)
            for number in range(2):
                game = {"id": number, "opponent": "self"}
                writer = GameBuffer(game)
                for step in (1, 3):
                    replay.add(sample(writer, step, 1 if step == 3 else None))
            rng = np.random.default_rng(82)
            with patch(
                "numpy.load", side_effect=AssertionError("内存采样不读文件")
            ), patch.object(
                Path, "read_text", side_effect=AssertionError("元数据不读文件")
            ):
                actual = replay.batch(32, rng)
            self.assertEqual(len(actual), 32)
            self.assertTrue(
                all(row.wdl[0] == 1 and row.value_weight == 1 for row in actual)
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
            del actual
            first = replay.games[0]
            array = weakref.ref(first["chunks"][0]["states"])
            replay.add(sample(GameBuffer({"id": 2, "opponent": "self"})))
            gc.collect()
            self.assertIsNone(array())
            self.assertEqual(first["chunks"], [])
            limit = replay.games[-1]["bytes"]
            bounded = Replay(games=replay.games, max_bytes=limit)
            self.assertEqual(bounded.bytes, limit)
            self.assertEqual(len(bounded.games), 1)
            with self.assertRaisesRegex(ValueError, "单个回放片段"):
                Replay(games=bounded.games, max_bytes=1)

    def test_compressed_replay_shrinks_sparse_states_and_trims_oldest_chunk(self):
        from training.haojie.runtime.storage import bf16_bits

        states = np.zeros((64, 128), np.float32)
        states[:, :16] = np.arange(64 * 16, dtype=np.float32).reshape(64, 16) / 16
        records = np.zeros((200, 128), np.float32)
        records[:, :8] = 1.5
        owners = np.zeros(200, np.int32)
        relations = np.zeros((64, 64, RELATION_WIDTH), np.float32)
        relations[:, :, 0] = 0.25
        bundle = (
            states,
            records,
            owners,
            relations,
            np.zeros((64, 3), np.int32),
            np.zeros((200, 3), np.int32),
        )
        raw_step_bytes = (
            states.size + records.size + relations.size
        ) * np.dtype(np.uint16).itemsize
        writer = GameBuffer({"id": 42, "opponent": "self"})
        for step in (1, 2, 3):
            writer.sample(bundle, [], 1, step)
            writer.transition({"ply": step, "winner": None, "metrics": [0.0] * 4})
            data = writer.flush()
        self.assertLess(data["bytes"], raw_step_bytes * 3 // 4)
        replay = Replay(games=[data])
        row = replay.batch(1, np.random.default_rng(7))[0]
        np.testing.assert_array_equal(row.state[0], bf16_bits(states))
        np.testing.assert_array_equal(row.state[1], bf16_bits(records))
        np.testing.assert_array_equal(row.state[3], bf16_bits(relations))
        # 超限时优先裁掉最老单片，保留该局后段局面等待终局标签。
        two_chunk_budget = data["bytes"] - 1
        trimmed = Replay(games=[data], max_bytes=two_chunk_budget)
        self.assertEqual(len(trimmed.games), 1)
        self.assertEqual(len(data["chunks"]), 2)
        self.assertEqual([int(c["steps"][0]) for c in data["chunks"]], [1, 2])

    def test_history_current_seat_wdl_reuse_cap_and_discounted_unknown(self):
        writer = GameBuffer(dict(id=1, opponent="history", learner=1))
        data = sample(writer, winner=2)
        r = Replay(games=[data])
        rng = np.random.default_rng(9)
        batch = r.batch(500, rng)
        self.assertEqual(len(batch), Replay.terminal_reuse)
        self.assertTrue(all(s.terminal and s.wdl.tolist() == [0, 0, 1] for s in batch))
        self.assertFalse(r.batch(1, rng))
        self.assertEqual((r.games, r.bytes, data["chunks"]), ([], 0, []))
        self.assertEqual(
            r.contributions["terminal"],
            dict(games=1, positions=1, draws=128, value_weight=128.0),
        )
        writer = GameBuffer(dict(id=2, opponent="self"))
        data = sample(writer)
        data["metadata"]["soft_target"] = dict(
            actor=2, ply=3, wdl=[1.0, 0.0, 0.0], weight=0.25
        )
        s = Replay(games=[data]).batch(1, rng)[0]
        np.testing.assert_array_equal(s.wdl, [0, 0, 1])
        self.assertTrue(s.bootstrap and not s.terminal)
        self.assertIsNone(data["metadata"]["winner"])
        self.assertAlmostEqual(s.value_weight, 0.25 * Replay.bootstrap_gamma**2)

    def test_contributions_count_each_game_and_position_once_per_source(self):
        rng = np.random.default_rng(92)
        writer = GameBuffer(dict(id=1, opponent="self"))
        data = sample(writer)
        replay = Replay(games=[data])
        replay.batch(3, rng)
        replay.add(sample(writer, step=2))
        replay.batch(40, rng)
        data["metadata"].update(
            status="truncated",
            soft_target=dict(wdl=[0.5, 0.3, 0.2], actor=1, ply=2, weight=0.25),
        )
        batch = replay.batch(40, rng)
        # 与运行时跨批逐次累加保持相同顺序，避免内置 sum 的补偿舍入差。
        expected_weight = 0.0
        for row in batch:
            expected_weight += row.value_weight
        self.assertEqual(
            replay.contributions["running"],
            dict(games=1, positions=2, draws=43, value_weight=0.0),
        )
        self.assertEqual(
            replay.contributions["truncated"],
            dict(
                games=1,
                positions=2,
                draws=32,
                value_weight=expected_weight,
            ),
        )

        self.assertEqual(len(batch), 32)
        self.assertFalse(replay.games)
        self.assertIsNone(data["metadata"]["winner"])

    def test_uniform_positions_strata_and_frozen_consistency(self):
        writer = GameBuffer({"id": 7})
        for i in range(33):
            writer.sample(empty_bundle(), [], 1 if i == 0 else 2, i+1, version=i, slow=i != 1,
                          decision=i == 6, wdl=[0.75, 0.25, 0])
            writer.transition(dict(ply=i+1, metrics=[0]*4, winner=None))
            if i == 31:
                writer.flush()
        replay = Replay(games=[writer.flush()])
        rng = np.random.default_rng(123)
        rows = replay.batch(600, rng)
        self.assertLess(sum(r.version == 32 for r in rows), 45)
        first = next(r for r in rows if r.version == 0)
        self.assertTrue(first.slow)
        fast = next(r for r in rows if r.version == 1)
        self.assertFalse(fast.slow)
        self.assertFalse(fast.consistency)
        self.assertTrue(first.consistency)
        np.testing.assert_array_equal(first.wdl, [0, 0.25, 0.75])
        self.assertEqual(first.value_weight, 0.05)
        replay.consistency_weight = 0
        self.assertFalse(any(r.consistency for r in replay.batch(16, rng)))
        # 冷启动对局在未校准前不启用在途一致性自举，避免随机价值头自我坍塌。
        warmup = GameBuffer({"id": 8, "warmup": True})
        for ply in (1, 3):
            warmup.sample(empty_bundle(), [], 1, ply, slow=False, wdl=[0.8, 0.1, 0.1])
            warmup.transition(dict(ply=ply, metrics=[0] * 4, winner=None))
        warmup_rows = Replay(games=[warmup.flush()]).batch(8, rng)
        self.assertFalse(any(r.consistency or r.value_weight > 0 for r in warmup_rows))
        warmup.metadata.update(status="truncated", soft_target=dict(
            actor=1, ply=4, wdl=[1,0,0], weight=0.25))
        truncated = Replay(games=[warmup.data]).batch(8, rng)
        self.assertTrue(truncated)
        self.assertFalse(any(r.bootstrap or r.value_weight or r.terminal for r in truncated))
        writer.metadata["winner"] = 1
        rows = replay.batch(33, rng)
        self.assertEqual(len({r.version for r in rows}), 33)
        self.assertTrue(any(r.decision for r in rows[:2]))
        self.assertGreaterEqual(rows[2].version, 29)
        self.assertFalse(any(r.consistency for r in rows))

    def test_endgame_auxiliary_subtracts_public_start(self):
        writer = GameBuffer(dict(id=3, endgame=True))
        writer.metadata["initial_metrics"] = [2, 1, 0, 0]
        writer.sample(empty_bundle(), [], 2, 30, slow=False)
        writer.transition(dict(ply=32, metrics=[3, 1, 0, 1], winner=2))
        sample, = Replay(games=[writer.flush()]).batch(1, np.random.default_rng(25))
        np.testing.assert_array_equal(sample.auxiliary, [-1, 0, 0, -1])

    def test_balanced_batch_reserves_slow_policy_and_terminal(self):
        running = GameBuffer(dict(id=1))
        for step in range(12):
            sample(running, step)
        terminal = GameBuffer(dict(id=2))
        sample(terminal, 1, 1)
        replay = Replay(games=[running.data, terminal.data])
        batch = replay.batch(16, np.random.default_rng(25), balance=True)
        self.assertEqual([s.terminal_game for s in batch if s.terminal], [2])
        self.assertTrue(all(s.slow and s.decisions for s in batch[1:5]))
        with self.assertRaisesRegex(ValueError, "短展"):
            running.sample(empty_bundle(), batch[0].decisions, 1, 1, slow=False)

    def test_course_is_capped_and_separate_from_true_positions(self):
        ordinary = sample(GameBuffer(dict(id=1)), 1, 1)
        course = sample(GameBuffer(dict(id=2, course=True, warmup=True)), 1, 1)
        replay = Replay(games=[ordinary,course])
        rows = replay.batch(32, np.random.default_rng(33), course_fraction=.25, balance=True)
        count = sum(s.course for s in rows)
        self.assertTrue(0 < count <= 8)
        self.assertTrue(all(s.value_weight == (.25 if s.course else 1.) for s in rows))
        self.assertEqual(replay.contributions["terminal"]["draws"], 32 - count)
        self.assertEqual(replay.contributions["terminal"]["positions"], 1)
        self.assertEqual(replay.contributions["course"]["draws"], count)
        self.assertFalse(any(r.course for r in replay.batch(16, np.random.default_rng(1))))
        ordinary["metadata"]["terminal_draws"] = Replay.terminal_reuse - 1
        short = replay.batch(32, np.random.default_rng(0), course_fraction=.25)
        self.assertEqual(len(short), 1)
        self.assertFalse(short[0].course)

    def test_unit_targets_follow_public_ids_across_turns(self):
        writer = GameBuffer(dict(id=3))
        writer.sample(empty_bundle(8), [], 2, 10, unit_ids=["a", None, "b"])
        writer.transition(dict(ply=11, metrics=[0]*4, winner=None, unit_hp={"b": .9}))
        replay = Replay(games=[writer.flush()])
        rng = np.random.default_rng(4)
        self.assertIsNone(replay.batch(1, rng)[0].unit_targets)
        writer.transition(dict(ply=12, metrics=[0]*4, winner=None, unit_hp={"a": .25, "new": 1}))
        got = replay.batch(1, rng)[0].unit_targets
        np.testing.assert_array_equal(got[[3,5]], [[1, .25], [0, 0]])
        self.assertTrue((got[[0,1,2,4,6,7]] == -1).all())

    def test_conversion_counts_as_loss_for_the_original_side(self):
        writer = GameBuffer(dict(id=4))
        writer.sample(empty_bundle(5), [], 1, 5, unit_ids=["1:u62", "2:u45"])
        writer.transition(dict(ply=6, metrics=[0]*4, winner=None, unit_hp={"1:u62": 1.}))
        writer.transition(dict(ply=7, metrics=[0]*4, winner=None,
                               unit_hp={"2:u62": 91/111, "2:u45": 1.}))
        row = Replay(games=[writer.flush()]).batch(1, np.random.default_rng(4))[0]
        np.testing.assert_array_equal(row.unit_targets[3:], [[0., 0.], [1., 1.]])

    def test_v9_checkpoint_resume_restores_fp32_and_starts_with_empty_replay(self):
        record = GameBuffer(dict(id=7)).flush()
        record["metadata"]["format"] = "entity-wdl-v8"
        with self.assertRaisesRegex(ValueError, "轨迹格式"):
            GameBuffer(dict(id=7), record)
        with self.assertRaisesRegex(ValueError, "回放格式"):
            Replay(games=[record])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_trainer_config(batch=1, updates=2, max_commands=2, inference_model_limit=16)
            t = Trainer(tmp, cfg, initial_weights=Network(tiny_config()).state_dict())
            t.run()
            path = Path(tmp) / "checkpoint.pt"
            a = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(a["stats"]["updates"], 2)
            self.assertEqual(a["training_version"], "v9.12")
            self.assertEqual(a["default_inference_model_limit"], 24)
            self.assertEqual(Config.from_checkpoint(a).inference_model_limit, 16)
            self.assertEqual(json.loads((Path(tmp) / "status.json").read_bytes())["default_inference_model_limit"], 24)
            self.assertEqual(a["replay_rng"], t.replay_rng.bit_generator.state)
            old = {**copy.deepcopy(a), "training_version": "v9.6", "search_version": "v9.6"}
            del old["replay_rng"]
            with patch.object(torch, "load", return_value=old):
                upgraded = Trainer(tmp, cfg, resume=True)
            self.assertEqual(upgraded.rng.bit_generator.state, a["rng"])
            self.assertEqual(upgraded.replay_rng.bit_generator.state,
                             upgraded.rng.bit_generator.jumped().state)
            self.assertEqual(Trainer(tmp, cfg, resume=True).replay_rng.bit_generator.state, a["replay_rng"])
            self.assertEqual(a.pop("search_version"), "v9.7")
            # 搜索升级后丢弃不可比的旧树和监控，保留已走过的对局与首根 WDL。
            for lanes in a["workers"].values():
                for lane in lanes:
                    lane["tree"] = {"old_search": True}
                    lane["buffer"]["metadata"]["deep_predictions"] = {1: (.2, 1)}
                    lane["buffer"]["metadata"]["value_monitor"] = {"plies": {}}
            versions = ("v9.1", "v9.1.1", "v9.1.2", "v9.2", "v9.3", "v9.4", "v9.5", "v9.6")
            for previous in (a, *(dict(a, search_version=v) for v in versions)):
                torch.save(previous, path)
                t = Trainer(tmp, cfg, resume=True)
                for index, lanes in t.saved_workers.items():
                    for lane, saved in zip(lanes, a["workers"][index], strict=True):
                        self.assertNotIn("tree", lane)
                        meta = saved["buffer"]["metadata"].copy()
                        meta.pop("value_monitor", None)
                        meta.pop("deep_predictions", None)
                        expected = {**saved, "buffer": {**saved["buffer"], "metadata": meta}}
                        expected.pop("tree")
                        equal_tree(lane, expected, exact=True)
                equal_tree(t.initial["optimizer"], a["optimizer"], exact=True)
            self.assertFalse(t.replay.games)
            self.assertEqual(t.replay.contributions, a["stats"]["replay_sources"])
            for key, v in a["optimizer"]["master"].items():
                self.assertTrue(torch.equal(v, t.initial["optimizer"]["master"][key]))
            t.run()
            b = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(b["search_version"], "v9.7")
            equal_tree(Trainer(tmp, cfg, resume=True).saved_workers, b["workers"], exact=True)
            self.assertEqual(b["stats"]["updates"], 4)
            name = "norm.weight"
            self.assertTrue(
                torch.equal(b["optimizer"]["master"][name].bfloat16(), b["model"][name])
            )
            self.assertEqual(b["config"]["learning_rate"], cfg.learning_rate)
            self.assertEqual(t.replay.contributions, b["stats"]["replay_sources"])
            for old in ("haojie-classic-training-v4", "haojie-selfplay-training-v7", "haojie-selfplay-training-v8"):
                with self.assertRaisesRegex(ValueError, "v9"):
                    Config.from_checkpoint({"format": old})

            archive = Path(tmp) / "transfer.zip"
            (Path(tmp) / "status.json").write_text('{"updates":999}', encoding="utf-8")
            # 运行时导出只带上已写完的剖析行，不把下一条的半行带到另一台机器。
            (Path(tmp) / "profile.jsonl").write_bytes(b'{"updates":4}\n{"updates":')
            (Path(tmp) / "profile-resources.jsonl").write_bytes(b'{"gpu":0}\n')
            info = export_run(tmp, archive)
            self.assertEqual(info["format"], b["format"])
            with zipfile.ZipFile(archive) as z:
                self.assertIn("run/checkpoint.pt", z.namelist())
                self.assertEqual(z.read("run/profile.jsonl"), b'{"updates":4}\n')
                self.assertEqual(z.read("run/profile-resources.jsonl"), b'{"gpu":0}\n')
                status = json.loads(z.read("run/status.json"))
                self.assertEqual(status["updates"], b["stats"]["updates"])
                self.assertEqual(status["config"], b["config"])
                self.assertEqual(status["default_inference_model_limit"], 24)
                self.assertEqual(status["status"], "saved")
                self.assertEqual(
                    z.read("rust-toolchain.toml"),
                    Path("rust-toolchain.toml").read_bytes(),
                )
                self.assertNotIn("training/haojie/legacy_model.py", z.namelist())
                self.assertIn("training/haojie/model.py", z.namelist())
                self.assertIn("training/haojie/features.py", z.namelist())
                self.assertIn("training/haojie/kinds_v9.py", z.namelist())

    def test_old_queued_roots_keep_saved_depth_when_resuming_with_new_budget(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = Trainer(root, tiny_trainer_config(depth=2))
            lanes = [dict(root_slow=slow, buffer=GameBuffer(dict(id=i)).flush(),
                          rng=np.random.default_rng(i).bit_generator.state)
                     for i, slow in enumerate((False, True, None))]
            payload = trainer.checkpoint_snapshot({-1: lanes}, tiny_snapshot())
            payload["search_version"] = "v9.4"
            trainer.write_checkpoint(payload)
            restored = Trainer(root, {"depth": 3}, resume=True)
            self.assertEqual(restored.config.depth, 3)
            self.assertEqual([r.get("root_depth") for r in restored.saved_workers[-1]], [2, 2, None])
