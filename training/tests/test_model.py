"""第五代数值边界、只读历史模型和原生张量布局。"""

from collections import Counter
import copy
from pathlib import Path
import unittest

import numpy as np
import torch

from training.haojie import evaluation
from training.haojie.legacy_model import LegacyNetwork
from training.haojie.model import (
    ModelConfig,
    Network,
    collate_states,
    collate_options,
    expectation,
    wdl_target,
)
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import Compute
from training.haojie.runtime.config import Config
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_wdl_master_decay_and_restart(self):
        with Environment(713) as env:
            _, state = env.encode()
            _, options = env.decode(0)
        target = np.full(len(options[0]), 1 / len(options[0]), np.float32)
        row = TrainingSample(
            state,
            [(options, target, 1.0)],
            np.array([1, 0, 0], np.float32),
            1.0,
            np.zeros(4, np.float32),
            True,
            True,
            False,
        )

        def learner():
            obj = Compute()
            obj.config = Config(device="cpu")
            obj.stats = Counter()
            obj.initialize_network(
                "cpu", Network(ModelConfig(32, 2, 4, 2)).state_dict()
            )
            return obj

        a = learner()
        x, logits, aux = a.model.encode(*collate_states([state], "cpu"))
        self.assertEqual((logits.dtype, aux.dtype), (torch.float32, torch.float32))
        torch.testing.assert_close(expectation(logits), -expectation(logits.flip([-1])))
        z = torch.tensor([1.0, 0.0, -1.0, 0.25])
        torch.testing.assert_close(wdl_target(-z), wdl_target(z).flip([-1]))
        torch.nn.functional.cross_entropy(logits, wdl_target(z[:1])).backward()
        self.assertGreater(a.model.blocks[0].qkv.weight.grad.abs().sum().item(), 0)
        self.assertEqual(x[0].dtype, torch.bfloat16)
        a.update([row])
        self.assertTrue((a.master["norm.weight"] != 1).any())
        self.assertEqual(
            a.optimizer.state[a.master["norm.weight"]]["exp_avg_sq"].dtype,
            torch.float32,
        )
        b = learner()
        b.restore_optimizer(copy.deepcopy(a.optimizer_snapshot()))
        for _ in range(2):
            rng = torch.get_rng_state()
            a.update([row])
            torch.set_rng_state(rng)
            b.update([row])
        for key in a.master:
            self.assertTrue(torch.equal(a.master[key], b.master[key]))
            self.assertTrue(
                torch.equal(a.model.state_dict()[key], a.master[key].bfloat16())
            )
        p = a.master["norm.weight"]
        a.optimizer.state.pop(p)
        a.optimizer.zero_grad(set_to_none=True)
        p.grad = torch.zeros_like(p)
        before = p.detach().clone()
        a.optimizer.param_groups[0].update(lr=0.01, weight_decay=0.1)
        a.optimizer.step()
        self.assertTrue(torch.equal(p, before * 0.999))
        frozen = Network.from_weights(a.model.state_dict(), "cpu")
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in frozen.parameters()))

    def test_slot_roles_mask_counts_dropout_and_old_v5(self):
        net = Network(ModelConfig(32, 1, 4, 2)).eval()
        frozen = Network.from_weights(net.state_dict(), "cpu")
        self.assertFalse(frozen.training)
        pooled = torch.ones(12, 96, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(frozen.value(pooled), frozen.value(pooled)))
        frozen.train()
        self.assertFalse(torch.equal(frozen.value(pooled), frozen.value(pooled)))
        self.assertEqual(frozen.value(pooled).dtype, torch.float32)
        with torch.no_grad():
            for i, weight in enumerate(net.slot_roles.weight):
                weight.fill_(i + 1)
        old = {k: v for k, v in net.state_dict().items() if k != "slot_roles.weight"}
        legacy = Network.from_weights(old, "cpu")
        self.assertIsNone(legacy.slot_roles)
        entities = torch.tensor([100, 2, 6], dtype=torch.bfloat16)[
            None, :, None
        ].expand(-1, -1, 32)
        records = torch.tensor([4, 8], dtype=entities.dtype)[None, :, None].expand(
            -1, -1, 32
        )
        ids = torch.zeros(1, 6, 22, dtype=torch.long)
        ids[0, 0, 9:11] = torch.tensor([1, 2])
        ids[0, 1, 9:11] = torch.tensor([2, 1])
        ids[0, 2, 13:15] = torch.tensor([1, -1])
        ids[0, 3, 13:15] = torch.tensor([-1, 1])
        ids[0, 4, 13] = -2
        for network, expected in [
            (net, [7, 5, 15, 15, 40, 0]),
            (legacy, [8, 8, 6, 6, 8, 0]),
        ]:
            seen = []
            hook = network.policy[0].register_forward_pre_hook(
                lambda _, args: seen.append(args[0])
            )
            try:
                network.decode(
                    (entities, records),
                    torch.zeros(1, 6, 11, dtype=torch.bfloat16),
                    torch.ones(1, 6, dtype=torch.bool),
                    ids,
                    torch.empty(0, 4, dtype=torch.long),
                )
            finally:
                hook.remove()
            selected = seen[0][0, :, 3 * 32 : 4 * 32]
            self.assertEqual(selected[:, 0].tolist(), expected)
            if network is net:
                selected.sum().backward()
                self.assertTrue((net.slot_roles.weight.grad[[0, 1, 4]] != 0).all())
                self.assertEqual(net.slot_roles.weight.grad[6].abs().sum().item(), 0)

        learner = Compute()
        learner.config = Config(device="cpu")
        learner.initialize_network("cpu", old)
        snapshot = copy.deepcopy(learner.optimizer_snapshot())
        del snapshot["master"]["slot_roles.weight"]
        snapshot["adamw"]["param_groups"][0]["params"].pop()
        learner.restore_optimizer(snapshot)
        self.assertTrue(torch.equal(learner.model.norm.weight, old["norm.weight"]))
        self.assertIsNotNone(learner.model.slot_roles)

    def test_value_pools_only_live_units_and_hands(self):
        model = Network(ModelConfig(32, 1, 4, 2))
        with Environment(713) as env:
            _, (states, records, owners, _, ids, record_ids) = env.encode()
        states = np.repeat(states[:1], 6, axis=0)
        states[:, 14] = 1
        states[3, 4] = 1 / 256
        states[4, 14] = 0
        ids = np.zeros((6, 3), np.int32)
        ids[:, 0] = [0, 1, 2, 2, 2, 3]
        bundle = (
            states,
            records,
            owners,
            np.zeros((6, 6, 8), np.float32),
            ids,
            record_ids,
        )
        pooled = []
        hook = model.value[0].register_forward_pre_hook(
            lambda _, args: pooled.append(args[0].detach())
        )
        try:
            (x, _), _, _ = model.encode(*collate_states([bundle], "cpu"))
        finally:
            hook.remove()
        torch.testing.assert_close(
            pooled[0], torch.cat((x[:, 0], x[:, 2], x[:, 5]), -1)
        )

    def test_real_history_is_read_only(self):
        paths = [
            Path("artifacts/qa/bf16-relative-20261121/frozen/model-00148614.pt"),
            Path("artifacts/training/训练-20261108234645/models/model-00003072.pt"),
            Path("artifacts/training/棋种价值续训-20261124/models/model-00000000.pt"),
        ]
        available = [p for p in paths if p.exists()]
        if not available:
            self.skipTest("本机未保存历史快照")
        with Environment(713) as env, torch.inference_mode():
            _, state = env.encode()
            _, options = env.decode(0)
            for path in available:
                with self.subTest(path=path):
                    network = evaluation.load(path, "cpu")
                    self.assertIsInstance(network, LegacyNetwork)
                    self.assertFalse(any(p.requires_grad for p in network.parameters()))
                    with self.assertRaisesRegex(ValueError, "v5"):
                        Network.from_weights(network.state_dict(), "cpu")
                    context, v, _ = network.evaluate(*collate_states([state], "cpu"))
                    logits = network.decode(context, *collate_options([options], "cpu"))
                    self.assertTrue(torch.isfinite(v).all())
                    self.assertTrue(torch.isfinite(logits[0, : len(options[0])]).all())

    def test_replay_sparse_paths_and_integer_references(self):
        with Environment(713) as env:
            _, state = env.encode()
        ids = np.zeros((5, 22), np.int32)
        ids[2, 10] = -65539
        options = (
            np.zeros((5, 11), np.float32),
            ids,
            np.array([[2, 1, 2, 0], [2, 2, 2, 1]], np.int32),
        )
        game = GameBuffer(dict(id=1, opponent="self"))
        game.sample(state, [(options, np.full(5, 0.2, np.float32), 1.0)], 1, 1, 0)
        data = game.flush()
        chunk = data["chunks"][0]
        self.assertLess(
            sum(chunk[k].nbytes for k in ("options", "option_ids", "paths")),
            5 * 704 * 4 // 10,
        )
        replay = Replay(games=[data])
        restored = replay.batch(1, np.random.default_rng(1))[0].decisions[0][0]
        for before, after in zip(options, restored):
            np.testing.assert_array_equal(before, after)
        batch = collate_options([options, options], "cpu")
        self.assertEqual(batch[3][:, 0].tolist(), [2, 2, 10, 10])

    def test_native_packing_equals_python(self):
        config = Config(
            workers=1,
            games_per_worker=1,
            device="cpu",
            simulations=2,
        )
        seen = set()
        with NativePool(config) as pool:
            pool.assign(0, dict(id=0, seed=713, learner=1, opponent="self"))
            packer = PackedInputs(torch.device("cpu"))
            for _ in range(1000):
                batch = pool.take_requests(1, wait_ms=10)
                if batch:
                    with batch:
                        req = batch.requests[0]
                        prepare = (
                            collate_options if req.op == "decode" else collate_states
                        )
                        for a, b in zip(
                            packer.pack([req]),
                            prepare([req.arrays], "cpu"),
                            strict=True,
                        ):
                            self.assertTrue(torch.equal(a, b))
                        seen.add(req.op)
                        batch.reply(
                            [
                                np.zeros(
                                    len(req.arrays[0]) if req.op == "decode" else 5,
                                    np.float32,
                                )
                            ],
                            [0],
                        )
                records = pool.take_records()
                pool.ack_records([r["lane"] for r in records])
                if seen == {"encode", "decode"}:
                    break
        self.assertEqual(seen, {"encode", "decode"})
