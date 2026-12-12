"""第七代数值边界与原生张量布局。"""

import copy
from dataclasses import dataclass
from functools import cached_property
import unittest
from unittest.mock import Mock, patch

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
from training.haojie.runtime.compute import Compute, compact_tables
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

    def test_cached_contexts_own_exact_rows_and_flip_records(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            entities = (
                torch.arange(32, device=device).to(torch.bfloat16).reshape(2, 4, 4)
            )
            records = (
                torch.arange(100, 124, device=device)
                .to(torch.bfloat16)
                .reshape(2, 3, 4)
            )
            e_src, r_src = entities.clone(), records.clone()
            tables = compact_tables(e_src, r_src, [3, 2], [2, 0])
            e_src.zero_()
            r_src.zero_()
            expected_0 = torch.cat((records[0, :2].flip(0), entities[0, :3]), 0)
            torch.testing.assert_close(tables[0][0], expected_0, rtol=0, atol=0)
            self.assertEqual(tables[0][1], 2)
            torch.testing.assert_close(tables[1][0], entities[1, :2], rtol=0, atol=0)
            self.assertEqual(tables[1][1], 0)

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
            ctx, v, wdl = ex.model.evaluate(*collate_states([b, a, b], "cpu"))
        for row, expected in zip(result, (v[1:2], torch.cat((v[:1], wdl[0])), v[2:3])):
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

    def test_slot_roles_mask_counts_dropout(self):
        net = EntityWDLNetwork(tiny_config(32)).eval()
        self.assertEqual(net.description()["format"], "entity-wdl-v8")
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
        old = {"architecture_v7": torch.tensor([32,1,4,2])}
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
        seen = []
        hook = net.policy[0].register_forward_pre_hook(
            lambda _, args: seen.append(args[0])
        )
        try:
            net.decode(
                (entities, records),
                torch.zeros(1, 6, ACTION_FEATURES, dtype=torch.bfloat16),
                torch.ones(1, 6, dtype=torch.bool),
                ids,
                torch.empty(0, 4, dtype=torch.long),
            )
        finally:
            hook.remove()
        selected = seen[0][0, :, 3 * 32 : 4 * 32]
        self.assertEqual(selected[:, 0].tolist(), [7, 5, 15, 15, 40, 0])
        selected.sum().backward()
        self.assertTrue((net.slot_roles.weight.grad[[0, 1, 4]] != 0).all())
        self.assertEqual(net.slot_roles.weight.grad[6].abs().sum().item(), 0)

        learner = Compute()
        learner.config = Config(device="cpu")
        with self.assertRaisesRegex(ValueError, "v8"):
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
                if bucket_shape(b, n, m) not in graphs.buckets:
                    self.assertIsNone(graphs.evaluate(tensors, roots))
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
            evicted = make_inputs(16, 32, 32)
            self.assertIsNone(graphs.evaluate(evicted, 2))
            self.assertIsNotNone(graphs.evaluate(evicted, 2))
            self.assertEqual(graphs.stats.counts["recapture"], 1)
            self.assertEqual(graphs.stats.counts["eviction"], graphs.captures - 2)
            # 验证 compact_tables + decode_packed + DecodeGraphs 与 2D Eager 完全等价（含变长记录与零污染）。
            tensors = make_inputs(3, 16, 12)
            self.assertIsNone(graphs.evaluate(tensors, 3))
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
            actions_2d = torch.zeros(3, max_k, ACTION_FEATURES, device=device, dtype=torch.bfloat16)
            mask_2d = torch.zeros(3, max_k, device=device, dtype=torch.bool)
            ids_2d = torch.zeros(3, max_k, 22, device=device, dtype=torch.long)
            for i, (k, n_i, m_i) in enumerate(zip(opt_counts, ent_lens, rec_lens)):
                actions_2d[i, :k] = torch.randn(
                    k, ACTION_FEATURES, device=device, dtype=torch.bfloat16, generator=gen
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
            self.assertIsNone(decode_graphs.decode(
                tables, total_rows, p_base, p_actions, p_ids, empty_paths
            ))
            self.assertEqual(decode_graphs.stats.fallback, {"cold": 1})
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
                self.assertIsNone(graphs.evaluate(tensors, 4))
                self.assertIsNotNone(graphs.evaluate(tensors, 4))
            torch.cuda.empty_cache()
            self.assertEqual(active_workspace_blocks(), initial_ws)
            ref_ctx, ref_v, ref_aux = model.evaluate(*t2)
            got_ctx, got_v, got_aux = graphs.evaluate(t2, 4)
            torch.cuda.synchronize()
            torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_aux, ref_aux[:4], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[0], ref_ctx[0][:4], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[1], ref_ctx[1][:4], atol=1e-2, rtol=1e-2)
            # 再淘汰一次（此时 LRU 顺序为 [t3, t2]，捕获 t4 会淘汰 t3）并继续回放最老存活桶 t2，
            # 确认连续两次淘汰后旧图仍共用原工作区地址。
            self.assertIsNone(graphs.evaluate(t4, 4))
            self.assertIsNotNone(graphs.evaluate(t4, 4))
            torch.cuda.empty_cache()
            self.assertEqual(graphs.stats.counts["eviction"], 2)
            self.assertEqual(active_workspace_blocks(), initial_ws)
            got_ctx2, got_v2, got_aux2 = graphs.evaluate(t2, 4)
            torch.cuda.synchronize()
            torch.testing.assert_close(got_v2, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_aux2, ref_aux[:4], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx2[0], ref_ctx[0][:4], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx2[1], ref_ctx[1][:4], atol=1e-2, rtol=1e-2)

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
                            with self.assertRaisesRegex(ValueError, "候选引用"):
                                packer.pack_decode_packed([req], [0], bounds=[(0, 0)])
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
                                    {"decode": req.sizes[0], "value": 1, "encode": 4}[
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

    def test_host_rejects_cross_request_indices_before_device_upload(self):
        from training.haojie.model import collate_options_packed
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

        def option(ref):
            fields = np.zeros((1, 22), np.int32)
            fields[0, 7] = ref
            return np.zeros((1, ACTION_FEATURES), np.float32), fields, np.empty((0, 4), np.int32)

        sizes = [(2, 1), (3, 2)]
        collate_options_packed([option(1), option(-2)], [1, 5], "cpu", bounds=sizes)
        for refs in [(2, 0), (0, -3)]:
            # 这两种偏移仍在拼接后的大表内，却已读到相邻请求。
            with self.assertRaisesRegex(ValueError, "候选引用"):
                collate_options_packed([option(r) for r in refs], [1, 5], "cuda", bounds=sizes)
