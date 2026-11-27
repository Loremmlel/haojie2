"""第六代数值边界、只读历史模型和原生张量布局。"""

from collections import Counter
import copy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie import evaluation
from training.haojie.legacy_model import LegacyNetwork, V5Network, v5_layout
from training.haojie.model import (
    ModelConfig,
    Network,
    collate_states,
    collate_options,
    expectation,
    wdl_target,
)
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, PackedInputs, Request
from training.haojie.runtime.compute import Compute
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.state_graph import StateGraphs
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(including_emulation=False),
        "需要原生 BF16 CUDA",
    )
    @torch.inference_mode()
    def test_active_graph_outputs_survive_another_stream_and_publication(self):
        model = Network(ModelConfig(32, 1, 4, 2)).cuda().eval()
        graphs = StateGraphs(model, [(2, 8, 8)])
        static = graphs.buckets[2, 8, 8][0]
        streams = [torch.cuda.Stream() for _ in range(2)]
        addresses = [p.data_ptr() for p in graphs.model.parameters()]
        saved = []
        for version in range(2):
            if version:
                model.auxiliary[-1].bias.add_(0.5)
                graphs.publish(model)
            for roots, stream in enumerate(streams):
                inputs = [torch.zeros_like(t) for t in static]
                inputs[1].fill_(True)
                inputs[3].fill_(True)
                inputs[0].normal_()
                inputs[2].normal_()
                inputs[4].copy_(torch.arange(8, device="cuda"))
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for t in inputs:
                        t.record_stream(stream)
                    ctx, v, a = graphs.evaluate(inputs, roots)
                    ref, rv, ra = model.evaluate(*inputs)
                    saved.append(
                        ((*ctx, v, a), (*(t[:roots] for t in ref), rv, ra[:roots]))
                    )
            for stream in streams:
                torch.cuda.current_stream().wait_stream(stream)
        self.assertEqual(addresses, [p.data_ptr() for p in graphs.model.parameters()])
        self.assertIsNone(graphs.evaluate([t[:1] for t in static], 1))
        self.assertEqual(graphs.hits, 4)
        for got, expected in saved:
            for a, b in zip(got, expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_mixed_state_batch_preserves_reply_order_lengths_and_encode_cache(self):
        with Environment(713) as env:
            _, a = env.encode()
            env.call("apply", command={"type": "summon", "ultimate": False})
            _, b = env.encode()
        ex = Compute()
        ex.config = Config(device="cpu")
        ex.initialize_network("cpu", Network(ModelConfig(32, 1, 4, 2)).state_dict())
        ex.model.eval()
        ex.profile.enabled = True
        ex.published = 8
        ex.state_graphs = Mock()
        ex.state_graphs.evaluate.side_effect = AssertionError(
            "历史版本必须使用自己的权重"
        )
        ex.stats, ex.contexts, ex.current_encodings = Counter(), {}, {}
        requests = [
            Request("value", 1, a),
            Request("encode", 2, b),
            Request("value", 3, b),
        ]
        for i, req in enumerate(requests):
            req.token = (i, 0)
        with torch.inference_mode(), patch.object(
            ex.model, "evaluate", wraps=ex.model.evaluate
        ) as forward:
            result = ex.infer(
                [(7, r, i) for i, r in enumerate(requests)], models={7: ex.model}
            )
            self.assertEqual(forward.call_count, 1)
            ctx, v, aux = ex.model.evaluate(*collate_states([b, a, b], "cpu"))
        for row, expected in zip(result, (v[1:2], torch.cat((v[:1], aux[0])), v[2:3])):
            np.testing.assert_array_equal(row, expected.numpy())
        self.assertEqual(set(ex.contexts), {1})
        self.assertEqual(set(ex.current_encodings), {1})
        self.assertEqual(ex.profile.observations["state.encode_rows"]["sum"], 1)
        self.assertEqual(ex.profile.observations["state.value_rows"]["sum"], 2)
        for cache, batch, n in zip(ex.contexts[1][2, 7], ctx, requests[1].sizes):
            torch.testing.assert_close(cache, batch[0, :n], rtol=0, atol=0)
        self.assertEqual(
            (
                ex.stats["inference_roots"],
                ex.stats["inference_values"],
                ex.stats["inference_batches"],
            ),
            (1, 2, 1),
        )

    def test_foreach_gradient_buffers_preserve_absent_adamw_steps(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            c = Compute()
            c.config = Config(device=device)
            c.initialize_network(device, Network(ModelConfig(16, 1, 4, 2)).state_dict())
            ref = {
                n: torch.nn.Parameter(p.detach().clone()) for n, p in c.master.items()
            }
            names = {id(p): n for n, p in c.master.items()}
            opt = torch.optim.AdamW(
                [
                    {**group, "params": [ref[names[id(p)]] for p in group["params"]]}
                    for group in c.optimizer.param_groups
                ],
                fused=device == "cuda",
            )
            for step in range(3):
                for i, (n, p) in enumerate(c.model.named_parameters()):
                    p.grad = (
                        None
                        if (step + i) % 3 == 0
                        else torch.full_like(p, 0.125 * (step + 1))
                    )
                    ref[n].grad = None if p.grad is None else p.grad.float()
                c.copy_gradients()
                c.optimizer.step()
                opt.step()
                for n, p in c.master.items():
                    self.assertEqual(p.grad is None, ref[n].grad is None)
                    torch.testing.assert_close(p, ref[n], rtol=0, atol=0)
                    for k, v in opt.state[ref[n]].items():
                        torch.testing.assert_close(
                            c.optimizer.state[p][k], v, rtol=0, atol=0
                        )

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
        self.assertEqual(
            [g["weight_decay"] for g in a.optimizer.param_groups], [0.0001, 0.0]
        )
        p = a.master["state.weight"]
        excluded = [
            a.master[n]
            for n in ("norm.weight", "state.bias", "roles.weight", "slot_roles.weight")
        ]
        a.optimizer.zero_grad(set_to_none=True)
        before = [param.detach().clone() for param in (p, *excluded)]
        for param in (p, *excluded):
            a.optimizer.state.pop(param, None)
            param.grad = torch.zeros_like(param)
        for group in a.optimizer.param_groups:
            group["lr"] = 1.0
        a.optimizer.step()
        self.assertTrue(torch.equal(p, before[0] * 0.9999))
        for param, saved in zip(excluded, before[1:]):
            self.assertTrue(torch.equal(param, saved))
        b.config.learning_rate = 0.002
        b.restore_optimizer(a.optimizer_snapshot())
        self.assertEqual([g["lr"] for g in b.optimizer.param_groups], [0.002, 0.002])
        local = Local(Mock())
        applied = local.submit("learning_rate", value=0.001)
        local.execute_one(b)
        applied.result(timeout=1)
        self.assertEqual([g["lr"] for g in b.optimizer.param_groups], [0.001, 0.001])
        frozen = Network.from_weights(a.model.state_dict(), "cpu")
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in frozen.parameters()))

    def test_slot_roles_mask_counts_dropout_and_old_v5(self):
        net = Network(ModelConfig(32, 1, 4, 2)).eval()
        self.assertNotIn("path_scale", net.state_dict())
        self.assertEqual(net.path_scale.dtype, net.action.weight.dtype)
        frozen = Network.from_weights(net.state_dict(), "cpu")
        self.assertFalse(frozen.training)
        pooled = torch.ones(12, frozen.value[0].in_features, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(frozen.value(pooled), frozen.value(pooled)))
        frozen.train()
        self.assertFalse(torch.equal(frozen.value(pooled), frozen.value(pooled)))
        self.assertEqual(frozen.value(pooled).dtype, torch.float32)
        with torch.no_grad():
            for i, weight in enumerate(net.slot_roles.weight):
                weight.fill_(i + 1)
        previous = V5Network(net.config)
        old = {
            k: v for k, v in previous.state_dict().items() if k != "slot_roles.weight"
        }
        legacy = V5Network.from_weights(old, "cpu")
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
        with self.assertRaisesRegex(ValueError, "v6"):
            learner.initialize_network("cpu", old)
        incomplete = dict(net.state_dict())
        del incomplete["slot_roles.weight"]
        with self.assertRaisesRegex(RuntimeError, "slot_roles"):
            Network.from_weights(incomplete, "cpu")

    def test_historical_context_policy_and_value_match_original_layout(self):
        with Environment(713) as env, torch.inference_mode():
            _, base = env.encode()
            _, choices = env.decode(0)
            # 两个基地、一个有来源的中立墓地及一个反应快照；附属记录也保留来源。
            rows = np.concatenate([base[0], base[0][1:]], axis=0)
            rows[:, 0] = [0, 1, 1, 2, 2]
            rows[:, 1] = [0, 0, 0, 19, 21]
            rows[:, 2] = [0, 1, -1, 0, -1]
            rows[:, 11] = [0, 1, -1, 1, -1]
            rows[4, 4] = 3 / 256
            records = rows[3:4].copy()
            records[0, :3] = [5, 1, -1]
            records[0, 11] = -1

            def ids(r):
                return np.column_stack([r[:, :2], np.arange(len(r))]).astype(np.int32)

            rel = np.zeros((5, 5, 8), np.float32)
            sides = rows[:, 2]
            rel[..., 6] = (sides[:, None] != 0) & (sides[:, None] == sides)
            bundle = (
                rows,
                records,
                np.array([3], np.int32),
                rel,
                ids(rows),
                ids(records),
            )
            inputs = collate_states([bundle], "cpu")
            old_rows, old_records, old_rel = rows.copy(), records.copy(), rel.copy()
            for old, owners in ((old_rows, [0, 1, -1, 1, -1]), (old_records, [-1])):
                old[:, 2] = owners
                old[:, :3] /= 256
                old[:, 11] = 0
            owners = np.array([0, 1, -1, 1, -1])
            old_rel[..., 6] = (owners[:, None] != 0) & (owners[:, None] == owners)
            old_inputs = collate_states(
                [(old_rows, old_records, bundle[2], old_rel, *bundle[4:])], "cpu"
            )
            for restored, expected in zip(
                v5_layout(inputs[0], inputs[2], inputs[-1]),
                (old_inputs[0], old_inputs[2], old_inputs[-1]),
            ):
                torch.testing.assert_close(restored, expected, rtol=0, atol=0)
            options = collate_options([choices], "cpu")
            cfg = ModelConfig(32, 1, 4, 2)
            board = LegacyNetwork(cfg, relative_policy=True)
            board.enable_material_value(torch.randn(6, 136))
            board.board_value.weight.fill_(0.2)
            for net in (LegacyNetwork(cfg), board, V5Network(cfg)):
                net.eval()
                with patch(
                    "training.haojie.legacy_model.v5_layout",
                    side_effect=lambda s, r, g: (s, r, g),
                ):
                    before, v, aux = net.evaluate(*old_inputs)
                after, new_v, new_aux = net.evaluate(*inputs)
                for a, b in zip(
                    (*before, v, aux, net.decode(before, *options)),
                    (*after, new_v, new_aux, net.decode(after, *options)),
                ):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_record_counts_and_gradients_match_separate_bf16_reductions(self):
        net = Network(ModelConfig(16, 1, 4, 2))
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for m, valid in ((8, False), (32, True), (520, True)):
                with self.subTest(device=device, m=m, valid=valid):
                    local = torch.ones(
                        1,
                        m,
                        16,
                        dtype=torch.bfloat16,
                        device=device,
                        requires_grad=True,
                    )
                    x = torch.ones(
                        1, 3, 16, dtype=local.dtype, device=device, requires_grad=True
                    )
                    ids = torch.zeros(1, m, 3, dtype=torch.long, device=device)
                    ids[:, ::3, 0] = 4
                    owners = torch.zeros_like(ids[..., 0])
                    mask = torch.full((1, m), valid, device=device)
                    expected = x
                    for keep in (mask & (ids[..., 0] == 4), mask & (ids[..., 0] != 4)):
                        pool = torch.zeros_like(x).scatter_add_(
                            1,
                            owners[..., None].expand_as(local),
                            local * keep[..., None],
                        )
                        count = x.new_zeros(x.shape[:2]).scatter_add_(
                            1, owners, keep.to(x.dtype)
                        )
                        expected = (
                            expected + pool / count.clamp_min(1).sqrt()[..., None]
                        )
                    actual = net.pool_records(x, local, mask, owners, ids)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    for a, b in zip(
                        torch.autograd.grad(actual.sum(), (x, local)),
                        torch.autograd.grad(expected.sum(), (x, local)),
                    ):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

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
                    with self.assertRaisesRegex(ValueError, "v6"):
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
        features = np.arange(55, dtype=np.float32).reshape(5, 11) / 7
        features[0, 0] = -0.0
        options = (
            features,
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
        sample = replay.batch(1, np.random.default_rng(1))[0]
        restored = sample.decisions[0][0]
        self.assertEqual(restored[0].dtype, np.uint16)
        for j in (0, 1, 3):
            self.assertEqual(sample.state[j].dtype, np.uint16)
        for collate, raw, floats in (
            (collate_states, sample.state, state),
            (collate_options, restored, options),
        ):
            expected = collate([floats, floats], "cpu")
            for items in ([raw, raw], [raw, floats], [floats, raw]):
                for actual, reference in zip(
                    collate(items, "cpu"), expected, strict=True
                ):
                    if actual.dtype == torch.bfloat16:
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.uint16), reference.view(torch.uint16)
                            )
                        )
                    else:
                        self.assertTrue(torch.equal(actual, reference))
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
                        self.assertIsNone(req._arrays)
                        packed = packer.pack([req])
                        self.assertIsNone(req._arrays)
                        prepare = (
                            collate_options if req.op == "decode" else collate_states
                        )
                        for a, b in zip(
                            packed,
                            prepare([req.arrays], "cpu"),
                            strict=True,
                        ):
                            self.assertTrue(torch.equal(a, b))
                        seen.add(req.op)
                        batch.reply(
                            [
                                np.zeros(
                                    {"decode": req.sizes[0], "value": 1, "encode": 5}[
                                        req.op
                                    ],
                                    np.float32,
                                )
                            ],
                            [0],
                        )
                records = pool.take_records()
                pool.ack_records([r["lane"] for r in records])
                if seen == {"encode", "decode", "value"}:
                    break
        self.assertEqual(seen, {"encode", "decode", "value"})
