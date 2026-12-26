"""纯自对弈数据流、权重刷新和损失权重。"""

from dataclasses import replace
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch

from training.haojie.native import ACTION_FEATURES, Environment, FrozenHead
from training.haojie.model import Network
from training.haojie.runtime.opponents import Opponents
from training.haojie.runtime.compute import unit_objective
from training.haojie.runtime.config import Config
from training.haojie.runtime.storage import TrainingSample
from training.haojie.runtime.trainer import Trainer
from training.haojie.runtime.gpu import Executor
from training.tests.helpers import empty_bundle, make_compute, tiny_config, tiny_snapshot, tiny_trainer_config


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_unit_objective_balances_board_and_current_attacks(self):
        # 首行有两名攻击者，目标分别被两人和一人覆盖。次行无攻击，末行全部无标签。
        valid = torch.tensor([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0], [0]*5], dtype=torch.bool)
        sides = torch.tensor([[1, 1, -1, -1, -1]]*3)
        attacks = torch.zeros(3, 5, 5, dtype=torch.bfloat16)
        attacks[0, :2, 2] = attacks[0, 0, 3] = 1
        attacks[0, 0, 1] = attacks[0, 0, 4] = attacks[0, 3, 2] = 1
        attacks[1:, :, :] = 1
        error = torch.ones(3, 5, requires_grad=True)
        loss = unit_objective(error, valid, sides, attacks)
        self.assertEqual(float(loss.detach()), 1.)
        loss.backward()
        expected = torch.tensor([[1/16+1/28, 1/16+1/28, 1/16+3/28, 1/16+2/28, 0.],
                                 [.5, 0, 0, 0, 0], [0]*5])
        torch.testing.assert_close(error.grad, expected)

    def test_more_active_versions_than_slots_do_not_rebuild_networks(self):
        cfg = tiny_trainer_config(width=16, inference_model_limit=3)
        source = Network(tiny_config(16, expansion=4)).eval()
        states = {}
        for i in range(6):
            with torch.no_grad():
                source.projection.bias.fill_(i)
                source.policy.weight.fill_(i)
            states[i] = {k: v.clone() for k, v in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            ex = Executor(tmp, cfg, dict(model=states[5], optimizer=None, weights=states, torch_rng=None,
                          stats={}, published=5, history=list(range(5))))
            for v in range(6):
                ex.bind(SimpleNamespace(desc=SimpleNamespace(roots=1, version=v), count=1,
                                        rows=[SimpleNamespace(lane=v, game=v, step=1)]))
            heads = {}
            slots = set()
            with patch.object(Network, "from_weights", side_effect=AssertionError("重复建模")):
                for v in list(range(6)) * 4:
                    model = ex.models[v]
                    slots.add(id(model))
                    self.assertEqual(model.projection.bias[0].item(), v)
                    self.assertEqual(model.policy.weight[0, 0].item(), v)
                    if v not in heads:
                        model._frozen_head = heads[v] = FrozenHead(v, model.policy_weights())
                    self.assertIs(model._frozen_head, heads[v])
            self.assertEqual(len(slots), 3)
            self.assertEqual(ex.models.cache["builds"], 3)
            self.assertEqual(ex.report()["model_cache"]["peak_active"], 6)
            self.assertGreater(ex.models.cache["evictions"], 0)
            self.assertLess(ex.models.cache["misses"], 24)
            self.assertIn(5, ex.models.resident)
            ex.models.resize(1)
            for v in (1, 2, 5):
                self.assertIs(ex.models[v]._frozen_head, heads[v])
            self.assertEqual(len(ex.models.resident) + len(ex.models.spare), 1)
            self.assertEqual(ex.models.cache["builds"], 3)

    def test_archived_slot_checks_layout_before_replacing_a_live_model(self):
        cfg = tiny_trainer_config(width=16, inference_model_limit=1)
        bad = Network(tiny_config(16, expansion=4)).state_dict()
        bad["state.weight"] = bad["state.weight"].flatten()
        with tempfile.TemporaryDirectory() as tmp:
            ex = Executor(tmp, cfg, dict(model=None, optimizer=None, weights={1: bad}, torch_rng=None,
                          stats={}, published=2, history=[1]))
            original = ex.models[2]
            with self.assertRaisesRegex(ValueError, "布局"):
                ex.models[1]
            self.assertIs(ex.models[2], original)
            self.assertFalse(ex.models.packed)

    def test_waiting_versions_survive_publication_without_blocking_it(self):
        cfg = tiny_trainer_config(inference_model_limit=1)
        model = Network(tiny_config()).state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            ex = Executor(tmp, cfg, dict(
                model=model, optimizer=None, weights={1: model, 2: model}, torch_rng=None,
                stats={}, published=3, history=[], pending_versions={10: 1, 11: 2},
            ))
            self.assertEqual(ex.report()["live_temp_versions"], 1)
            ex.stats["updates"] = 4
            ex.publish(4)
            self.assertEqual(set(ex.snapshot()["weights"]), {1, 2, 4})
            ex.bind(SimpleNamespace(
                desc=SimpleNamespace(roots=1, version=1), count=1,
                rows=[SimpleNamespace(lane=0, game=10, step=7)],
            ))
            self.assertEqual(ex.report()["live_temp_versions"], 2)
            self.assertEqual(ex.models.pending, {11: 2})
            ex.models.release([0])
            self.assertEqual(set(ex.snapshot()["weights"]), {2, 4})

    def test_public_rng_restore_and_compact_records(self):
        with Environment(713) as env:
            original = env.call("snapshot")
            info, before = env.encode()
            self.assertFalse(
                set(env.call("observe")) & {"rng", "seed", "log", "events"}
            )
            for seed in range(10, 20):
                env.call(
                    "sample-command",
                    id=0,
                    command={"type": "summon", "ultimate": False},
                    seed=seed,
                )
            self.assertEqual(original, env.call("snapshot"))
            first = env.call("apply", command={"type": "summon", "ultimate": False})
            env.call("restore", snapshot=original)
            _, again = env.encode()
            for a, b in zip(before, again):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(
                first, env.call("apply", command={"type": "summon", "ultimate": False})
            )
            snapshot = env.call("snapshot")
            snapshot["state"]["deaths"] = [
                {"id": f"dead-{i}", "kind": 1, "owner": 1, "ply": 1, "revived": False}
                for i in range(50)
            ]
            env.call("restore", snapshot=snapshot)
            _, compact = env.encode()
            self.assertEqual(len(compact[0]), 4)
            self.assertEqual(len(compact[1]), 0)
            self.assertEqual(len(env.call("observe")["deaths"]), 50)
            # 阵亡后第 4 个全局回合仍编码双方记录，第 5 个回合只从网络输入移除。
            state = snapshot["state"]
            state["deaths"][1]["owner"] = 2
            for record in state["deaths"][2:]:
                record["revived"] = True
            for ply, count in ((5, 2), (6, 0)):
                state["ply"] = ply
                state["turns"] = {"1": (ply + 1) // 2, "2": ply // 2}
                state["active"] = 1 if ply % 2 else 2
                env.call("restore", snapshot=snapshot)
                _, compact = env.encode()
                self.assertEqual(len(compact[1]), count)
                self.assertEqual(len(env.call("observe")["deaths"]), 50)

    def test_history_anchors_follow_archive_age_and_keep_baseline_once(self):
        pool = Opponents()
        rng = Mock()
        self.assertIsNone(pool.choose(rng))
        self.assertEqual(rng.mock_calls, [])
        cases = {
            1: [1], 7: list(range(1, 8)), 8: list(range(1, 9)),
            9: [1], 10: [1, 2], 13: [1, 5], 16: [1, 8],
            17: [1, 9, 5], 18: [1, 10, 6, 2],
            107: [1, 99, 95, 91, 83, 75, 59, 43],
            108: [1, 100, 96, 92, 84, 76, 60, 44],
            129: [1, 121, 117, 113, 105, 97, 81, 65, 33],
            130: [1, 122, 118, 114, 106, 98, 82, 66, 34, 2],
        }
        for i in range(1, 131):
            pool.add(i, i * 64)
            anchors = [e["version"] for e in pool.anchors()]
            self.assertEqual(len(set(anchors)), len(anchors))
            self.assertIn(1, anchors)
            if i > 8:
                self.assertLessEqual(max(anchors), i - 8)
            if i in cases:
                self.assertEqual(anchors, cases[i], f"{i} 版")

    def test_history_restore_preserves_scores_and_random_draws(self):
        entries = [dict(version=i * 17, games=64, wins=1, matches=2) for i in range(1, 19)]
        entries[2].update(wins=36, matches=60)
        pool = Opponents(entries)
        pool.add(51, 128)
        self.assertEqual(len(pool.entries), 18)
        self.assertEqual([e["version"] for e in pool.challengers()], [51])
        for bucket, size, version in ((0, 8, 306), (1, 4, 34), (2, 1, 51)):
            rng = Mock()
            rng.choice.return_value = bucket
            rng.integers.return_value = size - 1
            self.assertEqual(pool.choose(rng), version)
            rng.choice.assert_called_once_with(3, p=[0.4, 0.4, 0.2])
            rng.integers.assert_called_once_with(size)
        pool.record(51, .5)
        self.assertEqual(pool.entries[2], dict(version=51, games=64, wins=36.5, matches=61))

    def test_history_slots_keep_group_draws_and_resume_between_rotations(self):
        entries = [dict(version=i, games=64, wins=0, matches=0) for i in range(1, 43)]
        entries[1].update(wins=8, matches=12)
        single = Opponents(entries)
        slots = Opponents(entries, reuse=4)
        a, b = np.random.default_rng(713), np.random.default_rng(713)
        groups = [{e["version"] for e in g}
                  for g in (single.entries[-8:], single.anchors(), single.challengers())]
        previous = [[], [], []]
        for _ in range(117):
            original = single.choose(a)
            version = slots.choose(b)
            group = next(i for i, ids in enumerate(groups) if original in ids)
            seen = previous[group]
            width = 2 if group == 0 else 1
            self.assertEqual(version, original if len(seen) % (4 * width) < width else seen[-width])
            seen.append(version)
        self.assertEqual(a.bit_generator.state, b.bit_generator.state)
        with self.assertRaisesRegex(ValueError, "窗口"):
            Opponents(entries, reuse=4, window=[[None, None], [None], [(99, 2)]])

        with tempfile.TemporaryDirectory() as directory:
            cfg = tiny_trainer_config(warmup=0, history_fraction=.6, history_reuse=8)
            uninterrupted = Trainer(directory, cfg)
            independent = Trainer(directory, replace(cfg, history_reuse=1))
            for t in (uninterrupted, independent):
                for v in range(1, 43):
                    t.pool.add(v, v * 64)
                t.pool.entries[1].update(wins=8, matches=12)
            for _ in range(17):
                uninterrupted.game()
                independent.game()
            saved = uninterrupted.checkpoint_snapshot({}, tiny_snapshot())
            self.assertTrue(any(item for group in saved["history_window"] for item in group))
            # 保存是异步的。继续建局不能改动待写快照的轮换次序与余量。
            expected = [uninterrupted.game() for _ in range(128)]
            uninterrupted.write_checkpoint(saved)
            resumed = Trainer(directory, {}, resume=True)
            self.assertEqual([resumed.game() for _ in expected], expected)
            for game in expected:
                baseline = independent.game()
                for key in ("id", "seed", "opponent", "learner"):
                    self.assertEqual(game[key], baseline[key])
            self.assertEqual(resumed.rng.bit_generator.state, independent.rng.bit_generator.state)

    def test_history_window_holds_versions_until_rotation(self):
        pool = Opponents(reuse=3)
        for v in range(1, 20):
            pool.add(v, v * 64)
        rng = Mock()
        rng.choice.side_effect = [0, 0, 1, 2] * 4
        rng.integers.side_effect = [0, 3, 1, 1] * 4
        self.assertEqual([pool.choose(rng) for _ in range(4)], [12, 15, 11, 13])
        pool.add(20, 1280)
        self.assertEqual([pool.choose(rng) for _ in range(8)], [12, 15, 11, 13] * 2)
        self.assertEqual([pool.choose(rng) for _ in range(4)], [13, 16, 12, 14])

    def test_fully_masked_batch_waits_for_supervision(self):
        sample = TrainingSample(
            empty_bundle(),
            [],
            np.array([0, 1, 0], np.float32),
            0.0,
            np.zeros(4, np.float32),
            False,
            False,
            False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, Config(device="cpu"))
            trainer.replay = Mock()
            trainer.replay.games = [object()]
            trainer.replay.batch.return_value = [sample]
            self.assertEqual(trainer.training_batch(), [])
            trainer.replay.batch.assert_not_called()
            trainer.config.workers = trainer.config.games_per_worker = 1
            self.assertEqual(trainer.training_batch(), [])
            sample.value_weight = 0.25
            self.assertIs(trainer.training_batch()[0], sample)

    def test_consumed_horizons_are_counted_per_sample_independently_of_q(self):
        c = make_compute(Network(tiny_config(32)).state_dict())
        row = TrainingSample(empty_bundle(), [], np.array([.2, .6, .2], np.float32),
                             .05, np.zeros(4), False, False, False, consistency=True)
        c.update([replace(row, horizons=(2,)), replace(row, horizons=(2, 4, 6)),
                  replace(row, horizons=(2, 6), mixed=True)])
        self.assertEqual([c.stats[k] for k in ("consistency_samples", "mixed_samples",
                                               "t4_samples", "t6_samples")], [3, 1, 1, 2])

    def test_weighted_losses_ignore_padding_and_zero_weight_rows(self):
        with Environment(713) as env:
            _, state = env.encode()
            _, options = env.decode(0)
        p = np.full(len(options[0]), 1 / len(options[0]), np.float32)
        sample = TrainingSample(
            state,
            [(options, p, 0.125)],
            np.array([1, 0, 0], np.float32),
            0.25,
            np.zeros(4, np.float32),
            False,
            False,
            True,
        )
        masked = replace(sample, decisions=[], value_weight=0.0, terminal=False)
        weights = Network(tiny_config(32)).state_dict()

        def loss(batch):
            c = make_compute(weights)
            c.update(batch)
            return c.stats["loss"]

        baseline = loss([sample])
        local = loss([replace(sample, policy_weight=0.5)])
        self.assertAlmostEqual(local["policy"] * 2, baseline["policy"], places=5)
        self.assertEqual(local["value"], baseline["value"])
        scaled = loss(
            [
                replace(
                    sample,
                    decisions=[(options, p, 1.0), (options, p, 0.75)],
                    value_weight=1.0,
                ),
                masked,
            ]
        )
        self.assertAlmostEqual(baseline["policy"], scaled["policy"], places=5)
        self.assertAlmostEqual(baseline["value"], 0.25 * scaled["value"], places=5)
        self.assertEqual(loss([replace(masked, aux_valid=True)])["value"], 0.0)
        for count in (1, 2):
            soft = replace(sample, decisions=[])
            sparse = loss([soft] * count + [masked] * 14)
            unit = loss([replace(soft, value_weight=1.0)] * count + [masked] * 14)
            self.assertGreater(sparse["value"], 0.0)
            self.assertTrue(np.isfinite(sparse["gradient_norm"]))
            self.assertAlmostEqual(sparse["value"] * 4, unit["value"], places=5)
            self.assertAlmostEqual(
                sparse["gradient_norm"] * 4, unit["gradient_norm"], places=4
            )

    def test_entropy_uses_valid_options_and_excludes_proofs(self):
        options = (np.zeros((2, ACTION_FEATURES), np.float32), np.zeros((2, 22), np.int32),
                   np.zeros((0, 4), np.int32))
        sample = TrainingSample(
            empty_bundle(), [(options, np.array([1., 0.], np.float32), 0.2)],
            np.zeros(3, np.float32), 0., np.zeros(4, np.float32), False, False, False,
        )
        # 两个相同选项和六个填充槽，普通行的熵应为 ln(2)，独热标签本身不等于证明。
        learner = make_compute()
        for proof, weight in ((False, 1.), (True, 1.), (False, 0.5)):
            learner.update([replace(sample, proven=proof, policy_weight=weight)])
            loss = learner.stats["loss"]
            self.assertAlmostEqual(loss["policy"], weight * np.log(2), places=6)
            self.assertAlmostEqual(loss["policy_entropy"], 0 if proof else weight * np.log(2), places=6)

        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(directory, tiny_trainer_config(batch=8))
            trainer.replay = Mock()
            trainer.replay.games = [object()]
            trainer.replay.batch.return_value = [sample] * 8
            trainer.comparisons.append(dict(bundle=sample.state, decisions=sample.decisions))
            self.assertTrue(trainer.training_batch()[-1].proven)

    def test_unsupervised_heads_do_not_advance_adam(self):
        c = make_compute()
        aux = TrainingSample(empty_bundle(), [], np.zeros(3), 0., np.ones(4), True, False, False)
        value = replace(aux, value_weight=1., wdl=np.array([1.,0.,0.]), terminal=True, aux_valid=False)
        c.update([aux])
        for name in ("live_query.weight", "value.2.weight"):
            self.assertNotIn(c.master[name], c.optimizer.state)
        c.update([value])
        before = c.master["value.2.weight"].detach().clone()
        c.update([aux])
        self.assertTrue(torch.equal(before, c.master["value.2.weight"]))
        self.assertEqual(c.optimizer.state[c.master["value.2.weight"]]["step"], 1)
        self.assertEqual(c.optimizer.state[c.master["auxiliary.2.weight"]]["step"], 2)
        c.update([replace(aux, aux_valid=False)])
        self.assertEqual(c.stats["updates"], 3)
        unit_targets = np.full((4, 2), -1., np.float32)
        unit_targets[3] = (1., .25)
        unit_only = replace(aux, state=empty_bundle(4), aux_valid=False, unit_targets=unit_targets)
        self.assertTrue(unit_only.supervised())
        c.update([unit_only])
        self.assertGreater(c.stats["loss"]["units"], 0.)
        self.assertEqual(c.optimizer.state[c.master["unit_future.weight"]]["step"], 1)
        c.update([aux, replace(aux, aux_valid=False)])
        self.assertEqual(c.stats["trained_samples"], 6)
        self.assertEqual(c.stats["supervised_samples"], 5)

    def test_path_only_does_not_advance_ordinary_or_neutral_readouts(self):
        from training.tests.helpers import equal_tree

        c = make_compute()
        state = empty_bundle(4)
        state[4][:, 0] = [0, 1, 1, 2]
        state[0][1:3, 8] = np.array([1., 2.]) / 256
        state[0][3, 12:15] = np.log1p([5., 2., 20.]) / 8
        ids = np.zeros((2, 22), np.int32)
        point = np.zeros((2, ACTION_FEATURES), np.float32)
        point[:, 2:4] = np.array([[5., 2.], [5., 12.]]) / 13
        point[:, 6:8] = 1
        ordinary = (point, ids, np.empty((0, 4), np.int32))
        path = point.copy()
        path[:, 26:28] = point[:, 2:4]
        path[:, 10], path[:, 28] = 1 / 256, 1
        route = (path, ids, np.array([[0, 5, 2, 0], [1, 5, 12, 0]], np.int32))

        def row(options, bundle=state):
            return TrainingSample(
                bundle, [(options, np.array([1., 0.], np.float32), 1.)],
                np.zeros(3), 0., np.zeros(4), False, False, False,
            )

        c.update([row(ordinary)])
        ordinary_heads = [c.master["local_policy." + k] for k in ("spatial", "neutral_readout")]
        before = [(p.detach().clone(), {k: v.clone() for k, v in c.optimizer.state[p].items()})
                  for p in ordinary_heads]
        c.update([row(route)])
        for p, (value, slots) in zip(ordinary_heads, before, strict=True):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, value))
            equal_tree(c.optimizer.state[p], slots, exact=True)
        path_head = c.master["local_policy.path_readout"]
        self.assertEqual(c.optimizer.state[path_head]["step"], 1)
        # 墓地只出现在路径局面，另一行的普通坐标仍不应让中立读出获得梯度。
        no_grave = tuple(x.copy() for x in state)
        no_grave[0][3, 2] = 1
        c.update([row(route), row(ordinary, no_grave)])
        self.assertEqual(c.optimizer.state[path_head]["step"], 2)
        self.assertEqual(c.optimizer.state[ordinary_heads[0]]["step"], 2)
        self.assertIsNone(ordinary_heads[1].grad)

    def test_independent_value_denominators_and_schedule(self):
        c = make_compute()
        for step, lr in [(0,3e-4), (100000,1e-4), (300000,3e-5)]:
            c.stats["updates"] = step
            self.assertAlmostEqual(c.scheduled_lr(), lr)
        c.config.lr_decay = 0
        self.assertEqual(c.scheduled_lr(), 3e-4)
        true = TrainingSample(empty_bundle(), [], np.array([1,0,0]), 1., np.zeros(4), False, True, False)
        soft = replace(true, terminal=False, bootstrap=True, value_weight=0.02)
        future = replace(soft, bootstrap=False, consistency=True, value_weight=0.05)
        with torch.no_grad():
            c.model.value[-1].weight.zero_()
            c.model.value[-1].bias.zero_()
        c.update([true] + [soft]*23 + [future]*8)
        losses = c.stats["loss"]
        for key, weight in (("terminal",1), ("bootstrap",0.02), ("consistency",0.05), ("value",1.07)):
            self.assertAlmostEqual(losses[key], np.log(3)*weight, places=5)

    def test_archive_after_updates_and_after_natural_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            t = Trainer(directory, Config(history_updates=4, history_games=2, warmup=0))
            t.remote = Mock()
            t.remote.call.side_effect = lambda op, **kwargs: dict(version=t.published, model={})
            for version in (2, 4, 6):
                t.stats["updates"] = version
                t.publish()
            self.assertEqual([e["version"] for e in t.pool.entries], [2, 6])
            t.archive()
            self.assertFalse(list(t.models.glob("previous-*.pt")))
            t.stats["updates"] = 8
            t.publish()
            for _ in range(2):
                t.finish_game(dict(metadata=dict(game={"opponent": "self"}, winner=1)))
            self.assertEqual([e["version"] for e in t.pool.entries], [2, 6, 8])

    def test_warmup_respects_config_and_imported_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(width=48, layers=2, heads=3, device="cpu")
            trainer = Trainer(directory, cfg)
            self.assertTrue(trainer.warmup_active)
            compute = make_compute()
            compute.config = cfg
            compute.initialize_network("cpu")
            self.assertEqual(compute.model.architecture_v94.tolist(), [48, 2, 3, 4])
            self.assertEqual(Config().width, 256)
        with tempfile.TemporaryDirectory() as directory:
            for cfg, expected in (
                (Config(simulations=2, max_ply=3), (2, 1, 24, 3)),
                (Config(max_ply=0), (4, 1, 24, 0)),
                (Config(max_ply=200), (4, 1, 24, 200)),
                (Config(workers=2, games_per_worker=4), (4, 1, 8, 200)),
                (Config(warmup=0), (16, 96, 64, 200)),
            ):
                trainer = Trainer(directory, cfg)
                game = trainer.game()
                self.assertEqual(
                    (
                        trainer.simulations,
                        trainer.step_limit,
                        trainer.active_limit,
                        game["ply_limit"],
                    ),
                    expected,
                )
                self.assertEqual(bool(game.get("warmup")), trainer.warmup_active)
                self.assertEqual(game["collect_endgame"], not trainer.warmup_active)
            # 晚盘残局分叉须保留足够续走回合，避免刚开局即被 max_ply 截断。
            from training.haojie.runtime.pipeline import Coordinator

            trainer = Trainer(directory, Config(warmup=0, max_ply=200, endgame_fraction=1.0))
            trainer.endgames = [dict(observation={"ply": 195}, metrics=[0.0] * 4)]
            coord = Coordinator(trainer, Mock(), 0.0)
            game = trainer.game()
            coord.assign(0, game)
            self.assertGreaterEqual(game["ply_limit"], 195 + 48)
            trainer = Trainer(directory, Config())
            trainer.remote = Mock()
            trainer.stats["updates"] = 64
            trainer.stats["weighted_value_samples"] = 1
            trainer.publish()
            self.assertEqual(trainer.pool.entries, [])
            trainer = Trainer(
                directory, Config(), initial_weights=Network(tiny_config()).state_dict()
            )
            self.assertFalse(trainer.warmup_active)
            self.assertEqual((trainer.step_limit, trainer.active_limit), (96, 64))

    def test_executor_alone_owns_model_and_changes_version_at_next_root(self):
        config = Config(device="cpu")
        self.assertEqual(config.workers * config.games_per_worker, 64)
        self.assertEqual(config.max_ply, 200)
        self.assertEqual(config.inference_model_limit, 24)
        self.assertEqual(
            (
                config.batch,
                config.sample_reuse,
                config.publish_updates,
                config.history_updates,
                config.chunk_commands,
                config.evaluation_seconds,
                config.history_evaluation_games,
            ),
            (32, 2, 128, 8192, 8, 14400, 0),
        )
        config.inference_model_limit = 2
        with tempfile.TemporaryDirectory() as tmp:
            t = Trainer(
                tmp,
                config,
                initial_weights=Network(tiny_config(32)).state_dict(),
            )
            self.assertFalse(hasattr(t, "model") or hasattr(t, "optimizer"))
            initial = dict(t.initial, stats={}, published=0, history=[])
            ex = Executor(tmp, config, initial)
            self.assertFalse(ex.models.cpu.states)
            def bind(lane, game, step, version):
                ex.bind(SimpleNamespace(rows=[SimpleNamespace(lane=lane,game=game,step=step)],
                                        desc=SimpleNamespace(roots=1,version=version),count=1))
            bind(0,1,0,0)
            bind(1,2,0,0)
            with torch.no_grad():
                ex.model.state.weight.add_(1)
            first_weights = ex.model.state.weight.detach().clone()
            ex.stats["updates"] = 1
            ex.publish(1)
            self.assertEqual(ex.models.bindings[0], 0)
            bind(0,1,1,1)
            self.assertEqual(ex.models.bindings[0], 1)
            self.assertFalse(ex.models[0].training)
            with torch.no_grad():
                ex.model.state.weight.zero_()
            ex.stats["updates"] = 2
            ex.publish(2)
            self.assertEqual(list(ex.models.resident), [0, 2])
            torch.testing.assert_close(
                ex.models[1].state.weight, first_weights, rtol=0, atol=0
            )
            self.assertEqual(list(ex.models.resident), [2, 1])
            torch.testing.assert_close(
                ex.models.cpu.get(0)["state.weight"],
                initial["model"]["state.weight"],
                rtol=0,
                atol=0,
            )
            self.assertEqual({t.game()["opponent"] for _ in range(100)}, {"self"})
