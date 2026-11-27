"""纯自对弈数据流、权重刷新和损失权重。"""

from collections import Counter
from dataclasses import replace
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
import torch

from training.haojie.native import Environment
from training.haojie.model import ModelConfig, Network
from training.haojie.runtime.opponents import Opponents
from training.haojie.runtime.compute import Compute
from training.haojie.runtime.config import Config
from training.haojie.runtime.storage import TrainingSample
from training.haojie.runtime.trainer import Trainer
from training.haojie.runtime.gpu import Executor


def bundle(n=3):
    return (
        np.zeros((n, 128), np.float32),
        np.zeros((0, 128), np.float32),
        np.zeros(0, np.int32),
        np.zeros((n, n, 8), np.float32),
        np.zeros((n, 3), np.int32),
        np.zeros((0, 3), np.int32),
    )


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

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
            self.assertEqual(len(compact[1]), 50)

    def test_old_models_remain_reachable(self):
        pool = Opponents()
        for i in range(1, 100):
            pool.add(i, i * 64)
        rng = np.random.default_rng(7)
        choices = {pool.choose(rng) for _ in range(1000)}
        self.assertIn(1, choices)
        self.assertTrue(choices & set(range(92, 100)))

    def test_fully_masked_batch_waits_for_supervision(self):
        sample = TrainingSample(
            bundle(),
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
        weights = Network(ModelConfig(32, 1, 4, 2)).state_dict()

        def loss(batch):
            c = Compute()
            c.config = Config(device="cpu")
            c.stats = Counter()
            c.initialize_network("cpu", weights)
            c.update(batch)
            return c.stats["loss"]

        baseline = loss([sample])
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
        self.assertEqual(loss([masked])["value"], 0.0)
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

    def test_archive_after_updates_and_after_natural_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            t = Trainer(directory, Config(history_updates=4, history_games=2))
            t.remote = Mock()
            for version in (2, 4, 6):
                t.stats["updates"] = version
                t.publish()
            self.assertEqual([e["version"] for e in t.pool.entries], [2, 6])
            t.stats["updates"] = 8
            t.publish()
            for _ in range(2):
                t.event(
                    dict(
                        type="done",
                        data={"metadata": {}},
                        game={"opponent": "self"},
                        winner=1,
                    )
                )
            self.assertEqual([e["version"] for e in t.pool.entries], [2, 6, 8])

    def test_executor_alone_owns_model_and_changes_version_at_next_root(self):
        config = Config(device="cpu")
        self.assertEqual(config.workers * config.games_per_worker, 64)
        self.assertEqual(config.max_ply, 200)
        self.assertEqual(config.inference_model_limit, 16)
        config.inference_model_limit = 2
        with tempfile.TemporaryDirectory() as tmp:
            t = Trainer(
                tmp,
                config,
                initial_weights=Network(ModelConfig(32, 1, 4, 2)).state_dict(),
            )
            self.assertFalse(hasattr(t, "model") or hasattr(t, "optimizer"))
            initial = dict(t.initial, stats={}, published=0, history=[])
            ex = Executor(tmp, config, initial)
            root = dict(root=(1, 0), model="current")
            self.assertEqual(ex.resolve(0, root), 0)
            ex.resolve(1, dict(root=(2, 0), model="0"))
            ex.publish(1)
            self.assertEqual(ex.resolve(0, root), 0)
            self.assertEqual(ex.resolve(0, dict(root=(1, 1), model="current")), 1)
            ex.inference_model(0)
            ex.publish(2)
            self.assertEqual(list(ex.inference_models), [0, 2])
            ex.inference_model(1)
            self.assertEqual(list(ex.inference_models), [2, 1])
            self.assertEqual({t.game()["opponent"] for _ in range(100)}, {"self"})
