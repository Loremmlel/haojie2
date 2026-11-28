"""第六代数值边界、只读历史模型和原生张量布局。"""

import copy
from dataclasses import dataclass
from functools import cached_property
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie.legacy_model import V5Network, v5_layout
from training.haojie.model import (
    Network,
    collate_states,
    collate_options,
    expectation,
)
from training.haojie.native import Environment
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import Compute, compact_rows, pack_context
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample
from training.tests.helpers import make_compute, tiny_config


@dataclass
class FakeRequest:
    op: str
    context: object
    arrays: tuple

    @cached_property
    def sizes(self):
        return tuple(len(a) for a in self.arrays[:3])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_cached_contexts_own_exact_rows_and_zero_ragged_padding(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            original = (
                torch.arange(48, device=device).to(torch.bfloat16).reshape(3, 4, 4)
            )
            for lengths in ([3, 1, 0], [2, 2, 2], [0, 0, 0]):
                source = original.clone()
                rows = compact_rows(source, lengths)
                source.zero_()
                expected = torch.nn.utils.rnn.pad_sequence(
                    [original[i, :n] for i, n in enumerate(lengths)], batch_first=True
                )
                torch.testing.assert_close(pack_context(rows), expected, rtol=0, atol=0)

    def test_mixed_state_batch_preserves_reply_order_lengths_and_encode_cache(self):
        with Environment(713) as env:
            _, a = env.encode()
            env.call("apply", command={"type": "summon", "ultimate": False})
            _, b = env.encode()
        ex = make_compute(width=32)
        ex.model.eval()
        ex.profile.enabled = True
        ex.published = 8
        ex.contexts, ex.current_encodings = {}, {}
        requests = [
            FakeRequest("value", 1, a),
            FakeRequest("encode", 2, b),
            FakeRequest("value", 3, b),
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
        table, rec_len = ex.contexts[1][2, 7]
        n_ent, n_rec = requests[1].sizes[:2]
        self.assertEqual(rec_len, n_rec)
        if n_rec:
            torch.testing.assert_close(
                table[:n_rec], ctx[1][0, :n_rec].flip(0), rtol=0, atol=0
            )
        torch.testing.assert_close(table[n_rec:], ctx[0][0, :n_ent], rtol=0, atol=0)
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

    def test_slot_roles_mask_counts_dropout_and_old_v5(self):
        net = Network(tiny_config(32)).eval()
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
            net = V5Network(tiny_config(32)).eval()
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
        from training.haojie.runtime.compute import compact_tables
        from training.haojie.runtime.state_graph import (
            DecodeGraphs,
            StateGraphs,
            bucket_shape,
            decode_bucket_size,
        )

        self.assertEqual(bucket_shape(18, 40, 96), (20, 48, 128))
        self.assertEqual(bucket_shape(5, 8, 0), (8, 16, 0))
        self.assertIsNone(bucket_shape(65, 16, 0))
        self.assertEqual(decode_bucket_size(130), 192)
        self.assertIsNone(decode_bucket_size(1025))
        device = torch.device("cuda")
        model = Network(tiny_config(32)).to(device).eval()
        graphs = StateGraphs(model, max_graphs=2)
        decode_graphs = DecodeGraphs(graphs)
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
                got_ctx, got_v, got_aux = graphs.evaluate(tensors, roots)
                torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(
                    got_aux, ref_aux[:roots], atol=1e-2, rtol=1e-2
                )
                torch.testing.assert_close(
                    got_ctx[0], ref_ctx[0][:roots], atol=1e-2, rtol=1e-2
                )
                torch.testing.assert_close(
                    got_ctx[1], ref_ctx[1][:roots], atol=1e-2, rtol=1e-2
                )
            self.assertEqual(len(graphs.buckets), 2)
            # 验证 compact_tables + decode_packed + DecodeGraphs 与 2D Eager 完全等价（含变长记录与零污染）。
            tensors = make_inputs(3, 16, 12)
            ctx, _, _ = graphs.evaluate(tensors, 3)
            ent_lens, rec_lens = [10, 14, 16], [0, 5, 12]
            entries = compact_tables(ctx[0], ctx[1], ent_lens, rec_lens)
            tables, bases, total_rows = [], [], 0
            for tbl, rl in entries:
                tables.append(tbl)
                bases.append(total_rows + rl)
                total_rows += tbl.shape[0]
            opt_counts = [4, 18, 9]
            max_k = max(opt_counts)
            actions_2d = torch.zeros(3, max_k, 11, device=device, dtype=torch.bfloat16)
            mask_2d = torch.zeros(3, max_k, device=device, dtype=torch.bool)
            ids_2d = torch.zeros(3, max_k, 22, device=device, dtype=torch.long)
            for i, (k, n_i, m_i) in enumerate(zip(opt_counts, ent_lens, rec_lens)):
                actions_2d[i, :k] = torch.randn(
                    k, 11, device=device, dtype=torch.bfloat16, generator=gen
                )
                mask_2d[i, :k] = True
                ids_2d[i, :k, 7:9] = torch.randint(
                    -m_i, n_i, (k, 2), device=device, generator=gen
                )
                ids_2d[i, :k, 9:] = torch.randint(
                    -m_i, n_i, (k, 13), device=device, generator=gen
                )
            empty_paths = torch.empty((0, 4), device=device, dtype=torch.long)
            padded_ent = torch.zeros(3, 16, 32, device=device, dtype=torch.bfloat16)
            padded_rec = torch.zeros(3, 12, 32, device=device, dtype=torch.bfloat16)
            for i, (n_i, m_i) in enumerate(zip(ent_lens, rec_lens)):
                padded_ent[i, :n_i] = ctx[0][i, :n_i]
                if m_i:
                    padded_rec[i, :m_i] = ctx[1][i, :m_i]
            ref_2d = model.decode(
                (padded_ent, padded_rec), actions_2d, mask_2d, ids_2d, empty_paths
            )
            ref_flat = torch.cat([ref_2d[i, :k] for i, k in enumerate(opt_counts)])
            p_actions = torch.cat([actions_2d[i, :k] for i, k in enumerate(opt_counts)])
            p_ids = torch.cat([ids_2d[i, :k] for i, k in enumerate(opt_counts)])
            p_base = torch.cat(
                [
                    torch.full((k,), base, device=device, dtype=torch.long)
                    for base, k in zip(bases, opt_counts)
                ]
            )
            got_dec = decode_graphs.decode(
                tables, total_rows, p_base, p_actions, p_ids, empty_paths
            )
            torch.testing.assert_close(got_dec, ref_flat, atol=2e-2, rtol=2e-2)
            # 先跑较满桶再跑更小批次，确认尾部索引清零不越界、无残留污染。
            got_small = decode_graphs.decode(
                tables[:1], tables[0].shape[0], p_base[:4], p_actions[:4], p_ids[:4], empty_paths
            )
            torch.testing.assert_close(got_small, ref_flat[:4], atol=2e-2, rtol=2e-2)
            # 原地刷新发布权重，状态图与解码图同步生效，均无需重捕。
            captures_before = (graphs.captures, decode_graphs.captures)
            for p in model.parameters():
                p.add_(0.05)
            graphs.publish(model)
            tensors = make_inputs(3, 16, 12)
            ref_ctx, ref_v, ref_aux = model.evaluate(*tensors)
            got_ctx, got_v, got_aux = graphs.evaluate(tensors, 3)
            self.assertEqual(
                (graphs.captures, decode_graphs.captures), captures_before
            )
            torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(
                got_ctx[0], ref_ctx[0][:3], atol=1e-2, rtol=1e-2
            )
            ref_dec_after = model.decode(
                (padded_ent, padded_rec), actions_2d, mask_2d, ids_2d, empty_paths
            )
            ref_flat_after = torch.cat(
                [ref_dec_after[i, :k] for i, k in enumerate(opt_counts)]
            )
            got_dec_after = decode_graphs.decode(
                tables, total_rows, p_base, p_actions, p_ids, empty_paths
            )
            torch.testing.assert_close(
                got_dec_after, ref_flat_after, atol=2e-2, rtol=2e-2
            )

    def test_value_pools_only_live_units_and_hands(self):
        model = Network(tiny_config(32))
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

    def test_v5_is_read_only_and_rejects_v3_v4(self):
        net = V5Network(tiny_config(32))
        frozen = V5Network.from_weights(net.state_dict(), "cpu")
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        with self.assertRaisesRegex(ValueError, "v6"):
            Network.from_weights(frozen.state_dict(), "cpu")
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
        features = np.arange(55, dtype=np.float32).reshape(5, 11) / 7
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
        from training.haojie.model import collate_options_packed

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
                        if req.op == "decode":
                            for a, b in zip(
                                packer.pack_decode_packed([req], [7]),
                                collate_options_packed([req.arrays], [7], "cpu"),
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
