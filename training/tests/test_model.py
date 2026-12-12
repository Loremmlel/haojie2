"""第九代数值边界与原生张量布局。"""

import copy
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from training.haojie.native import ACTION_FEATURES
from training.haojie.model import (
    EntityWDLNetwork,
    Network,
    collate_states,
    collate_options,
    expectation,
)
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import Compute
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample
from training.tests.helpers import make_compute, tiny_config


from training.haojie.native import FrozenHead


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_rust_policy_matches_differentiable_model_and_frozen_versions(self):
        rng = np.random.default_rng(123)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            net = Network(tiny_config(48)).to(device).eval()
            x = torch.randn((1, 14, 48), device=device, dtype=torch.bfloat16)
            y = torch.randn((1, 5, 48), device=device, dtype=torch.bfloat16)
            context = net.policy_context((x, y))
            a = rng.normal(size=(65, ACTION_FEATURES)).astype(np.float32)
            a[:, 10] = 0
            a[1, 10], a[64, 10] = 3 / 256, 1 / 256
            ids = rng.integers(-5, 14, (65, 22), dtype=np.int32)
            ids[:, :7] = rng.integers(0, 128, (65, 7))
            ids[:, 6] %= 3
            ids[::2, 9:] = 0
            paths = np.array(
                [[1, 2, 5, 0], [1, 2, 6, 1], [1, 2, 7, 2], [64, 9, 13, 0]], np.int32
            )
            opts = (a, ids, paths)
            inputs = [z[0].detach().float().cpu().numpy() for z in context]
            first = FrozenHead(7, net.policy_weights())
            expected = net.decode(context, *collate_options([opts], device))[0, :65]
            ref = expected.detach().cpu().numpy()
            np.testing.assert_allclose(
                first.score(*inputs, opts), ref, atol=3e-5, rtol=1e-5
            )
            expected.sum().backward()
            for p in (
                net.projection.weight,
                net.policy.weight,
                net.path.weight,
                net.gates,
            ):
                self.assertGreater(p.grad.abs().sum().item(), 0)
            with torch.no_grad():
                net.policy.weight.neg_()
            other = FrozenHead(8, net.policy_weights())
            np.testing.assert_allclose(
                other.score(*inputs, opts), -ref, atol=3e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                first.score(*inputs, opts), ref, atol=3e-5, rtol=1e-5
            )
            for bad in (-6, 14):
                ids[0, 7] = bad
                with self.assertRaisesRegex(ValueError, "候选"):
                    first.score(*inputs, opts)

    def test_foreach_gradient_buffers_preserve_absent_adamw_steps(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            c = make_compute(device=device, width=16)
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

        a = make_compute(width=32, layers=2)
        x, logits, aux = a.model.encode(*collate_states([state], "cpu"))
        self.assertEqual((logits.dtype, aux.dtype), (torch.float32, torch.float32))
        torch.testing.assert_close(expectation(logits), -expectation(logits.flip([-1])))
        torch.nn.functional.cross_entropy(
            logits, torch.tensor([[1.0, 0.0, 0.0]])
        ).backward()
        self.assertGreater(a.model.blocks[0].qkv.weight.grad.abs().sum().item(), 0)
        self.assertEqual(x[0].dtype, torch.bfloat16)
        a.update([row])
        self.assertTrue((a.master["norm.weight"] != 1).any())
        self.assertEqual(
            a.optimizer.state[a.master["norm.weight"]]["exp_avg_sq"].dtype,
            torch.float32,
        )
        b = make_compute(width=32, layers=2)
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

    def test_slot_roles_mask_counts_dropout(self):
        net = EntityWDLNetwork(tiny_config(32)).eval()
        self.assertEqual(net.description()["format"], "entity-wdl-v9")
        self.assertEqual(net.kind_table.shape, (128, 16))
        self.assertEqual(net.kind_table.dtype, torch.bfloat16)
        self.assertNotIn("kind_table", net.state_dict())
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
        old = {"architecture_v8": torch.tensor([32,1,4,2])}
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
        table = torch.cat([records.flip(1),entities],dim=1)
        refs = ids[0,:,9:]
        selected = net.pool_slots(table[0][refs+2], refs!=0)
        self.assertEqual(selected[:, 0].tolist(), [7, 5, 15, 15, 40, 0])
        selected.sum().backward()
        self.assertTrue((net.slot_roles.weight.grad[[0, 1, 4]] != 0).all())
        self.assertEqual(net.slot_roles.weight.grad[6].abs().sum().item(), 0)

        learner = Compute()
        learner.config = Config(device="cpu")
        with self.assertRaisesRegex(ValueError, "v9"):
            learner.initialize_network("cpu", old)
        incomplete = dict(net.state_dict())
        del incomplete["slot_roles.weight"]
        with self.assertRaisesRegex(RuntimeError, "slot_roles"):
            Network.from_weights(incomplete, "cpu")

    def test_record_counts_and_gradients_match_separate_bf16_reductions(self):
        net = Network(tiny_config(16))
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
                        pool = (
                            torch.zeros(1, 3, 16, dtype=torch.float32, device=device)
                            .scatter_add_(
                                1,
                                owners[..., None].expand_as(local),
                                local.float() * keep[..., None],
                            )
                            .to(x.dtype)
                        )
                        count = (
                            torch.zeros(1, 3, dtype=torch.float32, device=device)
                            .scatter_add_(1, owners, keep.float())
                            .clamp_min(1)
                            .sqrt()
                            .to(x.dtype)
                        )
                        expected = expected + pool / count[..., None]
                    actual = net.pool_records(x, local, mask, owners, ids)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    for a, b in zip(
                        torch.autograd.grad(actual.sum(), (x, local)),
                        torch.autograd.grad(expected.sum(), (x, local)),
                    ):
                        torch.testing.assert_close(a, b, atol=1e-2, rtol=1e-2)

    def test_state_graphs_match_eager_across_padded_buckets_and_publish(self):
        if not torch.cuda.is_available():
            return
        from training.haojie.runtime.state_graph import StateGraphs
        device = torch.device("cuda")
        model = Network(tiny_config(32)).to(device).eval()
        graphs = StateGraphs(model, max_graphs=2)
        gen = torch.Generator(device=device).manual_seed(77)

        def make_inputs(b, n, m):
            states = torch.randn(
                b, n, 128, device=device, dtype=torch.bfloat16, generator=gen
            )
            mask = torch.ones(b, n, device=device, dtype=torch.bool)
            records = torch.randn(
                b, m, 128, device=device, dtype=torch.bfloat16, generator=gen
            )
            rmask = torch.ones(b, m, device=device, dtype=torch.bool)
            owners = torch.zeros(b, m, device=device, dtype=torch.long)
            sids = torch.zeros(b, n, 3, device=device, dtype=torch.long)
            rids = torch.zeros(b, m, 3, device=device, dtype=torch.long)
            if m:
                rids[:, ::2, 0] = 4
            rels = torch.randn(
                b, n, n, 8, device=device, dtype=torch.bfloat16, generator=gen
            )
            return states, mask, records, rmask, owners, sids, rids, rels

        with torch.inference_mode():
            # 先跑大尺寸写满桶内全部位置，再跑同桶更小尺寸，验证 padding 零污染。
            for b, n, m, roots in (
                (16, 32, 32, 12),
                (11, 24, 24, 7),
                (6, 16, 0, 6),
                (4, 16, 0, 0),
                (16, 48, 64, 8),
            ):
                tensors = make_inputs(b, n, m)
                ref_ctx, ref_v, ref_aux = model.evaluate(*tensors)
                bucket = (
                    (16, 32, 32)
                    if m in (24, 32)
                    else (8, 16, 0)
                    if not m
                    else (16, 48, 64)
                )
                if bucket not in graphs.buckets:
                    self.assertIsNone(graphs.evaluate(tensors, bucket))
                got_ctx, got_v, got_aux = graphs.evaluate(tensors, bucket)
                torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got_aux, ref_aux, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got_ctx[0], ref_ctx[0], atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got_ctx[1], ref_ctx[1], atol=1e-2, rtol=1e-2)
            self.assertEqual(len(graphs.buckets), 2)
            evicted = make_inputs(16, 32, 32)
            self.assertIsNone(graphs.evaluate(evicted, (16, 32, 32)))
            self.assertIsNotNone(graphs.evaluate(evicted, (16, 32, 32)))
            self.assertEqual(graphs.stats.counts["recapture"], 1)
            self.assertEqual(graphs.stats.counts["eviction"], graphs.captures - 2)
            before = graphs.captures
            with torch.no_grad():
                model.projection.bias.add_(1)
            graphs.publish(model)
            actual = graphs.evaluate(evicted, (16, 32, 32))
            expected = model.evaluate(*evicted)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            self.assertEqual(before, graphs.captures)

    def test_state_graphs_eviction_preserves_cublas_workspace(self):
        if not torch.cuda.is_available():
            self.skipTest("需要 CUDA 环境验证 CUDA Graph 淘汰后工作区保活")
        from training.haojie.model import ModelConfig
        from training.haojie.runtime.state_graph import StateGraphs

        device = torch.device("cuda")
        torch.manual_seed(123)
        model = (
            Network(ModelConfig())
            .to(device=device, dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        graphs = StateGraphs(model, max_graphs=2)
        gen = torch.Generator(device=device).manual_seed(88)

        def active_workspace_blocks():
            return [
                (block["address"], block["size"])
                for seg in graphs._workspace.pool.snapshot(include_traces=False)
                for block in seg["blocks"]
                if block["state"] != "inactive"
            ]

        def make_inputs(b, n, m):
            states = torch.randn(
                b, n, 128, device=device, dtype=torch.bfloat16, generator=gen
            )
            mask = torch.ones(b, n, device=device, dtype=torch.bool)
            records = torch.randn(
                b, m, 128, device=device, dtype=torch.bfloat16, generator=gen
            )
            rmask = torch.ones(b, m, device=device, dtype=torch.bool)
            owners = torch.zeros(b, m, device=device, dtype=torch.long)
            sids = torch.zeros(b, n, 3, device=device, dtype=torch.long)
            rids = torch.zeros(b, m, 3, device=device, dtype=torch.long)
            rels = torch.randn(
                b, n, n, 8, device=device, dtype=torch.bfloat16, generator=gen
            )
            return states, mask, records, rmask, owners, sids, rids, rels

        initial_ws = active_workspace_blocks()
        self.assertTrue(initial_ws)
        with torch.inference_mode():
            # 填满 2 个桶后再捕获新桶触发 LRU 淘汰与 empty_cache，验证存活旧图仍共用原工作区且回放正确。
            t1 = make_inputs(12, 64, 384)
            t2 = make_inputs(12, 96, 512)
            t3 = make_inputs(12, 64, 512)
            t4 = make_inputs(12, 80, 384)
            for tensors in (t1, t2, t3):
                self.assertIsNone(
                    graphs.evaluate(
                        tensors,
                        (len(tensors[0]), tensors[0].size(1), tensors[2].size(1)),
                    )
                )
                self.assertIsNotNone(
                    graphs.evaluate(
                        tensors,
                        (len(tensors[0]), tensors[0].size(1), tensors[2].size(1)),
                    )
                )
            torch.cuda.empty_cache()
            self.assertEqual(active_workspace_blocks(), initial_ws)
            ref_ctx, ref_v, ref_aux = model.evaluate(*t2)
            got_ctx, got_v, got_aux = graphs.evaluate(
                t2, (len(t2[0]), t2[0].size(1), t2[2].size(1))
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_aux, ref_aux, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[0], ref_ctx[0], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[1], ref_ctx[1], atol=1e-2, rtol=1e-2)
            # 再淘汰一次（此时 LRU 顺序为 [t3, t2]，捕获 t4 会淘汰 t3）并继续回放最老存活桶 t2，
            # 确认连续两次淘汰后旧图仍共用原工作区地址。
            self.assertIsNone(
                graphs.evaluate(t4, (len(t4[0]), t4[0].size(1), t4[2].size(1)))
            )
            self.assertIsNotNone(
                graphs.evaluate(t4, (len(t4[0]), t4[0].size(1), t4[2].size(1)))
            )
            torch.cuda.empty_cache()
            self.assertEqual(graphs.stats.counts["eviction"], 2)
            self.assertEqual(active_workspace_blocks(), initial_ws)
            got_ctx2, got_v2, got_aux2 = graphs.evaluate(
                t2, (len(t2[0]), t2[0].size(1), t2[2].size(1))
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(got_v2, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_aux2, ref_aux, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx2[0], ref_ctx[0], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx2[1], ref_ctx[1], atol=1e-2, rtol=1e-2)

    def test_value_pools_only_live_units_and_hands(self):
        model = Network(tiny_config(32))
        with Environment(713) as env:
            _, (states, records, owners, _, ids, record_ids) = env.encode()
        states = np.repeat(states[:1], 6, axis=0)
        states[:, 14] = 1
        states[2:5, 2] = 1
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
            pooled[0], torch.cat((x[:, 0], x[:, 2], x[:, 5], x[:, 2]), -1)
        )

    def test_neutral_and_masked_records_do_not_change_pools(self):
        net = Network(tiny_config(32))
        x = torch.ones(1, 2, 32, dtype=torch.bfloat16)
        states = torch.zeros(1, 2, 128)
        states[0, 1, 14] = 1
        ids = torch.zeros(1, 2, 3, dtype=torch.long)
        ids[0, 1, 0] = 2
        mask = torch.ones(1, 2, dtype=torch.bool)
        features = net.value_features(x, states, mask, ids)
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(features[:, 32:].count_nonzero().item(), 0)
        ids[0, :, 0] = torch.tensor([4, 7])
        mask[0, 1] = False
        pooled = net.pool_records(x, x.clone(), mask, torch.zeros(1, 2, dtype=torch.long), ids)
        self.assertEqual(pooled[0, 0, 0].item(), 2)
        frozen = Network.from_weights(net.state_dict(), "cpu")
        with Environment(713) as env, torch.inference_mode():
            _, state = env.encode()
            _, options = env.decode(0)
            context, v, _ = frozen.evaluate(*collate_states([state], "cpu"))
            logits = frozen.decode(context, *collate_options([options], "cpu"))
            self.assertTrue(torch.isfinite(v).all())
            self.assertTrue(torch.isfinite(logits[0, : len(options[0])]).all())

    def test_replay_sparse_paths_and_integer_references(self):
        with Environment(713) as env:
            _, state = env.encode()
        ids = np.zeros((5, 22), np.int32)
        ids[2, 10] = -65539
        features = np.arange(5 * ACTION_FEATURES, dtype=np.float32).reshape(5, ACTION_FEATURES) / 7
        features[0, 0] = -0.0
        options = (
            features,
            ids,
            np.array([[2, 1, 2, 0], [2, 2, 2, 1]], np.int32),
        )
        game = GameBuffer(dict(id=1, opponent="self"))
        game.sample(state, [(options, np.full(5, 0.2, np.float32), 1.0)], 1, 1)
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
        cfg = Config(workers=1, games_per_worker=2)
        net = Network(tiny_config(32)).eval()
        packer = PackedInputs(torch.device("cpu"), 2)
        head = FrozenHead(6, net.policy_weights())
        with NativePool(cfg) as pool:
            states = []
            for i in range(2):
                with Environment(713 + i) as env:
                    states.append(env.encode()[1])
                pool.assign(i, dict(id=i, seed=713 + i, opponent="self"))
            seen = set()
            while len(seen) < 2:
                with pool.take_requests(2, wait_ms=1000, published=6) as batch:
                    lanes = [batch.rows[j].lane for j in range(batch.count)]
                    seen.update(lanes)
                    self.assertEqual(batch.desc.roots, batch.count)
                    self.assertEqual(batch.desc.graph_b, 4)
                    for x, y in zip(
                        packer.pack(batch),
                        collate_states([states[i] for i in lanes], "cpu"),
                        strict=True,
                    ):
                        torch.testing.assert_close(x, y, atol=0, rtol=0)
                    with self.assertRaisesRegex(ValueError, "版本"):
                        batch.reply(
                            np.zeros(batch.shape, np.float32),
                            FrozenHead(9, net.policy_weights()),
                        )
                    batch.reply(np.zeros(batch.shape, np.float32), head)

    def test_host_rejects_cross_request_indices_before_device_upload(self):
        from training.haojie.native import check_state_indices

        owners = np.array([[1], [3]], dtype=np.int64)
        ids = np.zeros((2, 4, 3), np.int64)
        records = np.zeros((2, 1, 3), np.int64)
        check_state_indices(owners, ids, records, [2, 4])
        owners[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "所属实体"):
            check_state_indices(owners, ids, records, [2, 4])
        owners[0, 0] = 1
        records[1, 0, 1] = 128
        with self.assertRaisesRegex(ValueError, "角色或种类"):
            check_state_indices(owners, ids, records, [2, 4])

        from training.haojie.native import check_option_indices

        fields = np.zeros((1, 22), np.int32)
        for ref in [2, -2]:
            fields[0, 7] = ref
            with self.assertRaisesRegex(ValueError, "候选引用"):
                check_option_indices(fields, 2, 1)
