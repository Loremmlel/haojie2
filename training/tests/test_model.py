"""第九代数值边界与原生张量布局。"""

import copy
import gc
import os
import unittest
import warnings
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.haojie.native import ACTION_FEATURES, RELATION_WIDTH, Environment, FrozenHead
from training.haojie.model import (
    Network,
    collate_states,
    collate_options,
    expectation,
    limit_qkv_gradient,
)
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.compute import Compute, validate_checkpoint_state
from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Local
from training.haojie.runtime.storage import GameBuffer, Replay, TrainingSample
from training.tests.helpers import legacy_inputs, make_compute, tiny_config


def graph_inputs(gen, b, n, m, *, mark_records=False):
    device = gen.device
    states = torch.randn(b, n, 128, device=device, dtype=torch.bfloat16, generator=gen)
    mask = torch.ones(b, n, device=device, dtype=torch.bool)
    records = torch.randn(b, m, 128, device=device, dtype=torch.bfloat16, generator=gen)
    rmask = torch.ones(b, m, device=device, dtype=torch.bool)
    owners = torch.zeros(b, m, device=device, dtype=torch.long)
    sids = torch.zeros(b, n, 3, device=device, dtype=torch.long)
    rids = torch.zeros(b, m, 3, device=device, dtype=torch.long)
    if mark_records and m:
        rids[:, ::2, 0] = 4
    rels = torch.randn(
        b, n, n, RELATION_WIDTH, device=device, dtype=torch.bfloat16, generator=gen
    )
    return states, mask, records, rmask, owners, sids, rids, rels


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_offline_network_construction_loading_and_scoring_need_no_native_library(self):
        from training.haojie import native
        from training.tests.helpers import empty_bundle

        with patch.object(native, "_library", None), patch.object(
            native.ctypes, "CDLL", side_effect=AssertionError("离线建模不能装载规则库")
        ):
            net = Network(tiny_config()).eval()
            weights = net.state_dict()
            self.assertNotIn("kind_table", weights)
            restored = Network.from_weights(weights, "cpu")
            inputs = collate_states([empty_bundle()], torch.device("cpu"))
            with torch.inference_mode():
                expected = net.evaluate(*inputs)
                actual = restored.evaluate(*inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIsNone(native._library)

    def test_kind_contract_rejects_same_shape_renumbering_and_fp32_drift_before_publication(self):
        import ctypes
        import json
        from training.haojie import native

        with Environment(713) as env:
            table = env.call("kind-table")
        swapped = copy.deepcopy(table)
        ids = swapped["kinds"]
        ids["1"], ids["2"] = ids["2"], ids["1"]
        changed = copy.deepcopy(table)
        old = np.float32(table["attributes"][1][0])
        new = np.nextafter(old, np.float32(1.))
        self.assertEqual(torch.tensor(old).bfloat16(), torch.tensor(new).bfloat16())
        changed["attributes"][1][0] = float(new)
        lib = Mock()
        lib.hc_new.return_value = 713
        with patch.object(native, "_library", None), patch.object(native.ctypes, "CDLL", return_value=lib):
            for data in [swapped, changed, table]:
                payload = json.dumps(data).encode()
                buf = ctypes.create_string_buffer(payload)
                lib.hc_call.return_value = ctypes.addressof(buf)
                lib.hc_length.return_value = len(payload)
                if data is table:
                    self.assertIs(native.library(), lib)
                    self.assertIs(native.library(), lib)
                else:
                    with self.assertRaisesRegex(RuntimeError, "种类|属性"):
                        native.library()
                    self.assertIsNone(native._library)
                lib.hc_close.assert_called_once_with(713)
                lib.hc_close.reset_mock()

    def test_u28_empty_path_has_a_separate_mode_before_the_first_point(self):
        from training.tests.probe_defense import public_board

        with Environment(713) as env:
            snapshot = env.call("snapshot")
            for kind in ("u21", "sage", 1):
                board = public_board(1, ["u28"], [(1, kind, 5, 11, {})])
                env.call("restore", snapshot=dict(snapshot, state={**snapshot["state"], **board}))
                equip = dict(type="equip", cardId="c0", targetId="u0")
                self.assertFalse(env.call("apply", command=equip).get("rejected"))
                root, (_, sources, _) = env.decode(0)
                unit = root["next"][sources[:, 7].tolist().index(3)]
                front, (features, ids, paths) = env.decode(0, unit)
                children = [env.decode(0, i) for i in front["next"]]
                path = next(i for i, (row, _) in enumerate(children) if row.get("focus") == "path")
                attack = next(i for i, (row, _) in enumerate(children)
                              if row.get("focus") == "targetId" and ids[i, 0] == 7 and ids[i, 3] != 7)
                self.assertEqual(paths.size, 0)
                self.assertEqual(ids[path, 3], 15)
                self.assertEqual(ids[attack, 3], 0 if kind == 1 else 6)
                # 选择起始格后恢复真实的伤害模式，普通目标与自选路径仅在动作入口分流。
                self.assertTrue((children[path][1][1][:, 3] == 6).all())
                np.testing.assert_array_equal(features[path], features[attack])
                np.testing.assert_array_equal(np.delete(ids[path], 3), np.delete(ids[attack], 3))

    def test_v93_path_mode_migrates_once_and_keeps_adam_history(self):
        from training.tests.helpers import equal_tree

        damage, path = 3 * 128 + 6, 3 * 128 + 15
        base = make_compute(width=16)
        tables = ("categories.weight", "local_policy.categories.weight")
        with torch.no_grad():
            for name in tables:
                p = base.master[name]
                p[damage].fill_(.00123456)
                p[path].fill_(-.5)
                p.grad = torch.zeros_like(p)
                p.grad[damage].fill_(.25)
            base.master["action.bias"].fill_(3.)
            base.master["local_policy.interaction"].fill_(.25)
        base.optimizer.step()
        base.sync_compute_weights()
        old = legacy_inputs(base.model.state_dict(), "architecture_v93")
        state = base.optimizer_snapshot()
        for key in ("architecture_v9", "architecture_v92"):
            with self.assertRaises(ValueError):
                Network.upgrade_weights({**old, key: old["architecture_v93"]})
        for key in ("architecture_v9", "architecture_v92", "architecture_v93"):
            frozen = Network.from_weights(legacy_inputs(base.model.state_dict(), key), "cpu", frozen=True)
            for name in tables:
                weight = frozen.state_dict()[name]
                self.assertTrue(torch.equal(weight[damage], weight[path]))
        restored = make_compute(old)
        restored.restore_optimizer(state, legacy=Network.legacy_key(old))
        equal_tree(restored.optimizer.state_dict(), state["adamw"], exact=True)
        for name, p in restored.master.items():
            expected = state["master"][name].clone()
            if name in tables:
                self.assertFalse(torch.equal(expected[damage], expected[path]))
                expected[path] = expected[damage]
            self.assertTrue(torch.equal(p, expected), name)
            self.assertTrue(torch.equal(restored.model.state_dict()[name], expected.bfloat16()), name)
        # 旧权重对两个相同输入保持同分，分流后的监督能给独立类别相反梯度。
        options = (np.zeros((2, ACTION_FEATURES), np.float32),
                   np.zeros((2, 22), np.int32), np.empty((0, 4), np.int32))
        options[1][:, 3] = [6, 15]
        context = (torch.zeros(1, 3, 66), torch.zeros(1, 0, 32))
        scores = restored.model.decode(context, *collate_options([options], "cpu"), spatial=False)
        self.assertEqual(scores[0, 0], scores[0, 1])
        (scores[0, 0] - scores[0, 1]).backward()
        restored.copy_gradients()
        for name in tables:
            grad = restored.master[name].grad
            self.assertGreater(grad[damage].count_nonzero(), 0)
            self.assertTrue(torch.equal(grad[damage], -grad[path]))
        restored.optimizer.step()
        restored.sync_compute_weights()
        # 新版独立学习后，重新载入不能再覆盖新行。
        learned = restored.model.state_dict()
        for name in tables:
            self.assertFalse(torch.equal(learned[name][damage], learned[name][path]))
        equal_tree(Network.from_weights(learned, "cpu").state_dict(), learned, exact=True)

    def test_qkv_limit_is_per_position_and_does_not_change_forward_or_state(self):
        # 同一批的极大、正常及零梯度，包含多个实体，不能按整批或按单实体缩放。
        for dtype in (torch.float32, torch.bfloat16):
            g = torch.tensor([[[3.], [4.]], [[.125], [.25]], [[0.], [0.]]], dtype=dtype)
            out = limit_qkv_gradient(g, 1.)
            self.assertEqual(out.dtype, dtype)
            torch.testing.assert_close(out[0].float(), torch.tensor([[.6], [.8]]), atol=.004, rtol=0.)
            self.assertTrue(torch.equal(out[1:], g[1:]))
        block = Network(tiny_config()).float().blocks[0]
        baseline = copy.deepcopy(block)
        block.qkv_grad_limit = .05
        x = torch.randn(2, 5, block.qkv.in_features)
        captured = []

        def collect(module, inputs, output):
            output.retain_grad()
            captured.append(output)

        block.qkv.register_forward_hook(collect)
        out = block(x, None)
        self.assertTrue(torch.equal(out, baseline(x, None)))
        (out * 1000).sum().backward()
        torch.testing.assert_close(captured[0].grad.flatten(1).norm(dim=1), torch.full((2,), .05))
        self.assertEqual(block.state_dict().keys(), baseline.state_dict().keys())
        block.eval()
        block(x, None).sum().backward()
        self.assertGreater(captured[1].grad.norm().item(), .05)
        learner = make_compute()
        self.assertEqual(learner.model.blocks[0].qkv_grad_limit, .05)
        self.assertTrue(all(b.qkv_grad_limit is None for b in list(learner.model.blocks)[1:]))

    def test_rust_policy_matches_differentiable_model_and_frozen_versions(self):
        rng = np.random.default_rng(123)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            net = Network(tiny_config(48)).to(device).eval()
            x = torch.randn((1, 14, 48), device=device, dtype=torch.bfloat16)
            y = torch.randn((1, 5, 48), device=device, dtype=torch.bfloat16)
            states = torch.zeros(1, 14, 128, device=device, dtype=x.dtype)
            roles = torch.zeros(1, 14, 3, device=device, dtype=torch.long)
            roles[0, 1:3, 0] = 1
            states[0, 1:3, 8] = torch.tensor([2, 1], device=device) / 256
            roles[0, 3:10, 0] = 2
            roles[0, 3:10, 1] = 4
            states[0, 3:10, 2] = 1
            states[0, 6, 2] = 0
            states[0, 3:10, 12:15] = torch.arange(1., 8., device=device)[:, None].log1p() / 8
            with torch.no_grad():
                net.local_policy.interaction.uniform_(-1, 1)
                net.local_policy.spatial.uniform_(-1, 1)
                net.local_policy.modes.uniform_(-1, 1)
                net.local_policy.path_readout.uniform_(-1, 1)
                net.local_policy.neutral_readout.uniform_(-1, 1)
            context = net.policy_context(
                (x, y), (states, roles[..., 0] != 0, None, None, None, roles)
            )
            a = rng.normal(size=(65, ACTION_FEATURES)).astype(np.float32)
            a[:, 10] = 0
            a[:, 28] = 0
            a[[1, 64], 28] = 1
            a[[1, 64], 26:28] = np.array([[2, 7], [9, 13]]) / 13
            a[3:5, :2] = [[0, 0], [1, 0]]
            a[1, 10], a[64, 10] = 3 / 256, 1 / 256
            ids = rng.integers(-5, 14, (65, 22), dtype=np.int32)
            ids[:, :7] = rng.integers(0, 128, (65, 7))
            ids[:, 6] %= 3
            ids[::2, 9:] = 0
            # 同源连续候选混合无坐标、单行、单列与点，切换来源时不得沿用旧空间点积。
            ids[:5, :9] = ids[0, :9]
            a[:5, 6:10] = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                           [1, 1, 0, 0], [1, 1, 0, 0]]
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
                net.local_policy.condition.weight,
                net.local_policy.kv.weight,
                net.local_policy.relative.weight,
                net.local_policy.modes,
                net.local_policy.path_readout,
                net.local_policy.neutral_readout,
            ):
                self.assertGreater(p.grad.abs().sum().item(), 0)
            with torch.no_grad():
                net.policy.weight.neg_()
                net.local_policy.interaction.neg_()
                net.local_policy.spatial.neg_()
                net.local_policy.path_readout.neg_()
                net.local_policy.neutral_readout.neg_()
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

    def test_board_coordinates_and_relative_axes(self):
        from training.haojie.local_policy import board_coordinates, relative_index

        states = torch.zeros(1, 9, 128, dtype=torch.bfloat16)
        roles = torch.zeros(1, 9, 3, dtype=torch.long)
        roles[0, :, 0] = torch.tensor([0, 1, 1, 2, 2, 2, 2, 3, 2])
        states[0, 1:3, 8] = torch.tensor([2, 1]) / 256
        states[0, 3:, 12:15] = torch.tensor([8., 12., 10.]).log1p() / 8
        states[0, 3:, 2] = -1
        states[0, 4, 14] = 0
        states[0, 5, 4] = 1
        states[0, 6, 2] = 0
        xy = board_coordinates(states, roles, torch.arange(9)[None] < 8)
        self.assertEqual(xy[0, :4].tolist(), [[0, 0], [5, 13], [5, 1], [8, 12]])
        self.assertEqual(xy[0, 6].tolist(), [8, -12])
        self.assertEqual(xy[0, [4, 5, 7, 8]].count_nonzero(), 0)
        a = torch.zeros(1, 3, ACTION_FEATURES, dtype=torch.bfloat16)
        a[0, :, 2:6] = torch.tensor([6., 9., 9., 6.]) / 13
        a[0, :, 6:10] = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.assertEqual(relative_index(a, xy)[0, :, 3].tolist(), [163, 161, 214])

    def test_legacy_migration_preserves_adam_and_unblocks_local_gradients(self):
        from training.tests.helpers import equal_tree

        base = make_compute(width=16)
        old = legacy_inputs(base.model.state_dict())
        masters = {k: torch.nn.Parameter(v.detach().clone()) for k, v in legacy_inputs(base.master).items()}
        params = {base.master[k]: v for k, v in masters.items()}
        groups = [
            dict(group, params=[params[p] for p in group["params"] if p in params])
            for group in base.optimizer.param_groups
        ]
        legacy = torch.optim.AdamW(groups)
        for i, p in enumerate(masters.values()):
            p.grad = torch.full_like(p, (i + 1) / 100)
        legacy.step()
        saved = dict(adamw=legacy.state_dict(), master=masters)
        rng = torch.get_rng_state()
        frozen = Network.from_weights(old, "cpu", frozen=True)
        trainable = Network.from_weights(old, "cpu")
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(p.count_nonzero() == 0 for p in frozen.local_policy.parameters()))
        self.assertTrue(trainable.local_policy.condition.weight.count_nonzero() > 0)
        self.assertEqual(trainable.local_policy.interaction.count_nonzero(), 0)
        self.assertEqual(trainable.local_policy.spatial.count_nonzero(), 0)
        c = make_compute(old)
        with self.assertRaisesRegex(ValueError, "主权重"):
            c.restore_optimizer(saved)
        broken = copy.deepcopy(saved)
        next(iter(broken["adamw"]["state"].values()))["exp_avg_sq"].fill_(-1)
        with self.assertRaisesRegex(ValueError, "AdamW 动量"):
            c.restore_optimizer(broken, legacy="architecture_v9")
        c.restore_optimizer(saved, legacy="architecture_v9")
        for k, p in c.master.items():
            if k in masters:
                slots = {n: Network.migrate_tensor(k, v) if n != "step" else v
                         for n, v in legacy.state[masters[k]].items()}
                equal_tree(c.optimizer.state[p], slots, exact=True)
                expected = Network.migrate_tensor(k, masters[k])
                if k == "categories.weight":
                    expected = expected.clone()
                    expected[3 * 128 + 15] = expected[3 * 128 + 6]
                equal_tree(p, expected, exact=True)
            else:
                self.assertNotIn(p, c.optimizer.state)

        with Environment(42) as env:
            _, state = env.encode()
        a = np.zeros((2, ACTION_FEATURES), np.float32)
        a[:, 2:4] = np.array([[5, 2], [5, 12]]) / 13
        a[:, 6:8] = 1
        opts = (a, np.zeros((2, 22), np.int32), np.empty((0, 4), np.int32))
        row = TrainingSample(state, [(opts, np.array([1., 0.], np.float32), 1.)],
                             np.zeros(3), 0., np.zeros(4), False, False, False)
        with torch.no_grad():
            inputs = collate_states([state], "cpu")
            def scores(net):
                return net.decode(net.evaluate(*inputs)[0], *collate_options([opts], "cpu"))
            self.assertTrue(torch.equal(scores(frozen), scores(trainable)))
        c.update([row])
        for k in ("interaction", "spatial"):
            self.assertGreater(c.master["local_policy." + k].count_nonzero(), 0)
        for k in ("path_readout", "neutral_readout"):
            self.assertNotIn(c.master["local_policy." + k], c.optimizer.state)
        c.update([row])
        for k in ("condition.weight", "action.weight", "kv.weight", "relative.weight"):
            self.assertGreater(c.master["local_policy." + k].grad.count_nonzero(), 0)
        a[:, 6:8] = 0
        c.update([row])
        for k in ("kv.weight", "relative.weight", "spatial"):
            self.assertIsNone(c.master["local_policy." + k].grad)

    def test_validate_learning_state_before_loading_or_saving(self):
        from training.tests.helpers import equal_tree

        c = make_compute(width=16)
        c.master["state.weight"].grad = torch.ones_like(c.master["state.weight"])
        c.optimizer.step()
        c.sync_compute_weights()
        saved = c.optimizer_snapshot()
        payload = dict(model=c.model.state_dict(), weights={}, optimizer=saved)
        validate_checkpoint_state(payload)
        self.assertEqual(len(saved["adamw"]["state"]), 1)
        # 旧文件只有组序和编号。加载后补上标准名称，未训练的参数仍然没有动量。
        unnamed = copy.deepcopy(saved)
        for group in unnamed["adamw"]["param_groups"]:
            del group["param_names"]
        d = make_compute(width=16)
        d.restore_optimizer(unnamed)
        equal_tree(d.optimizer_snapshot(), saved, exact=True)
        group = saved["adamw"]["param_groups"][0]
        slots = saved["adamw"]["state"]
        slot = next(iter(slots.values()))
        moment = slot["exp_avg"]
        for target, field, invalid in (
            (saved["master"], "state.weight", torch.full_like(moment, float("nan"))),
            (slots, 999, slot),
            (group, "params", [0] * len(group["params"])),
            (group, "param_names", ["state.weight"] * len(group["params"])),
            (slot, "exp_avg", moment.half()),
            (slot, "exp_avg", moment.flatten()),
            (slot, "exp_avg", None),
            (slot, "exp_avg", torch.full_like(moment, float("inf"))),
            (slot, "exp_avg_sq", torch.full_like(moment, -1)),
            (slot, "step", torch.tensor(1.5)),
        ):
            with self.subTest(field=field), patch.dict(target, {field: invalid}):
                with self.assertRaises(ValueError):
                    d.restore_optimizer(saved)
                with self.assertRaises(ValueError):
                    validate_checkpoint_state(payload)
        equal_tree(d.optimizer_snapshot(), saved, exact=True)
        with self.assertRaisesRegex(ValueError, "AdamW"):
            validate_checkpoint_state(dict(payload, optimizer=None))
        broken = copy.deepcopy(payload["model"])
        broken["state.weight"].fill_(float("nan"))
        for bad in (dict(payload, model=broken), dict(payload, weights={7: broken})):
            with self.assertRaisesRegex(ValueError, "BF16"):
                validate_checkpoint_state(bad)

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
        # 原生回放的内部比较可以直接携带只读策略目标。
        target.setflags(write=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="The given NumPy array is not writable")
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
        net = Network(tiny_config(32)).eval()
        self.assertEqual(net.description()["format"], "entity-wdl-v9.4")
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
                    if m == 32:
                        owners[:, 1::2] = 2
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

    def test_frozen_slots_bind_independent_buffers_without_cloning_parameters(self):
        from training.haojie.runtime.state_graph import frozen_slot

        source = Network(tiny_config())
        source._frozen_head = object()
        rng = torch.get_rng_state()
        with patch.object(torch.nn.Parameter, "__deepcopy__", side_effect=AssertionError("重复复制参数")):
            empty = frozen_slot(source, initialized=False)
            full = frozen_slot(source, initialized=True)
            other = frozen_slot(full, initialized=True)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(empty._flat.count_nonzero(), 0)
        self.assertIsNone(full._frozen_head)
        self.assertNotEqual(full._flat.data_ptr(), other._flat.data_ptr())
        for slot in (full, other):
            self.assertFalse(slot.training)
            for p, expected in zip(slot._frozen_parameters, source.parameters(), strict=True):
                self.assertFalse(p.requires_grad)
                self.assertTrue(torch.equal(p, expected))
                self.assertEqual(p.untyped_storage().data_ptr(), slot._flat.data_ptr())
                self.assertEqual((p.data_ptr() - slot._flat.data_ptr()) % 256, 0)
        with torch.inference_mode():
            full._flat.zero_()
        self.assertTrue(torch.equal(other.state.weight, source.state.weight))

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证多版本冻结图")
    @torch.inference_mode()
    def test_frozen_rows_keep_separate_parameters_across_replays(self):
        from training.haojie.runtime.state_graph import FrozenRows, frozen_slot

        models = [frozen_slot(Network(tiny_config(32)).cuda(), initialized=True) for _ in range(3)]
        for i, model in enumerate(models):
            model.value[-1].bias[i] += 4
        graphs = FrozenRows(models[0])

        def load(version):
            return models[version], Mock(version=version)

        gen = torch.Generator(device="cuda").manual_seed(633)
        for order in ((0, 1, 0, 2), (2, 2, 1), (1, 0, 2, 1)):
            tensors = graph_inputs(gen, len(order), 16, 8, mark_records=True)
            for i, version in enumerate(order):
                graphs.bind(i, version, load)
            graphs.weights_ready.record()
            key = (4, 16, 16)
            if not graphs.buckets:
                self.assertIsNone(graphs.evaluate(tensors, key))
            (entities, records), values, wdl = graphs.evaluate(tensors, key)
            for i, version in enumerate(order):
                (e, r), v, p = models[version].evaluate(*(x[i:i+1] for x in tensors))
                for actual, expected in ((values, v), (wdl, p), (entities, e), (records, r)):
                    torch.testing.assert_close(actual[i], expected[0], atol=.01, rtol=.01)
        self.assertEqual(graphs.stats.counts["reuse"], 2)

    def test_frozen_rows_keep_heads_after_shared_model_eviction(self):
        from training.haojie.runtime.state_graph import FrozenRows

        # 复用同一个来源槽，不需要显卡就能核对换入次数及两批独立的策略头。
        graphs = FrozenRows.__new__(FrozenRows)
        graphs.models = [Mock(_flat=torch.zeros(3, dtype=torch.bfloat16)) for _ in range(2)]
        graphs.heads, graphs.switches = [None, None], 0
        source = Mock(_flat=torch.zeros_like(graphs.models[0]._flat))
        calls = []

        def load(version):
            calls.append(version)
            source._flat.fill_(version)
            return source, Mock(version=version)

        batch = [graphs.bind(i, v, load) for i, v in enumerate((7, 9))]
        self.assertIs(graphs.bind(0, 7, load), batch[0])
        self.assertEqual(graphs.models[0]._flat.tolist(), [7] * 3)
        self.assertEqual(graphs.bind(1, 11, load).version, 11)
        self.assertEqual(graphs.models[1]._flat.tolist(), [11] * 3)
        self.assertEqual([h.version for h in batch], [7, 9])
        self.assertEqual((calls, graphs.switches), ([7, 9, 11], 3))
        with self.assertRaisesRegex(ValueError, "版本"):
            graphs.bind(1, 12, lambda _: (source, batch[0]))
        self.assertEqual(graphs.heads[1].version, 11)

    def test_state_graphs_match_eager_across_padded_buckets_and_publish(self):
        if not torch.cuda.is_available():
            self.skipTest("需要 CUDA 环境验证 CUDA Graph 分桶与发布")
        from training.haojie.runtime.state_graph import StateGraphs
        device = torch.device("cuda")
        model = Network(tiny_config(32)).to(device).eval()
        graphs = StateGraphs(model, max_graphs=2)
        gen = torch.Generator(device=device).manual_seed(77)

        with torch.inference_mode():
            # 预热与参数拼接跨流，必须在第一次发布前逐元素保持相等。
            torch.cuda.synchronize()
            for param, original in zip(graphs.parameters, model.parameters(), strict=True):
                self.assertEqual(param.data_ptr() % 256, 0)
                torch.testing.assert_close(param, original, rtol=0, atol=0)
            # 先跑大尺寸写满桶内全部位置，再跑同桶更小尺寸，验证 padding 零污染。
            for b, n, m in (
                (16, 32, 32),
                (11, 24, 24),
                (6, 16, 0),
                (4, 16, 0),
                (16, 48, 64),
            ):
                tensors = graph_inputs(gen, b, n, m, mark_records=True)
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
                # 对照原下标、图桶下标和稠密复制。后一波空索引必须清掉前一波关系。
                dense = tensors[7]
                for stride in (11, None):
                    indices = torch.arange(0, b*n*n, stride, device=device) if stride else torch.empty(
                        0, dtype=torch.long, device=device
                    )
                    features = dense.view(-1, 16)[indices, 8:]
                    sparse = tensors[:7] + (dense[..., :8].contiguous(), indices, features)
                    expected = graphs.evaluate(PackedInputs.expand(sparse), bucket)
                    actual = graphs.evaluate(sparse, bucket)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if n != bucket[1]:
                        bn = bucket[1]
                        offsets = (indices // (n * n) * bn + indices // n % n) * bn + indices % n
                        direct = graphs.evaluate(sparse + ((bn, offsets),), bucket)
                        torch.testing.assert_close(direct, expected, rtol=0, atol=0)
            self.assertEqual(len(graphs.buckets), 2)
            evicted = graph_inputs(gen, 16, 32, 32, mark_records=True)
            self.assertIsNone(graphs.evaluate(evicted, (16, 32, 32)))
            self.assertIsNotNone(graphs.evaluate(evicted, (16, 32, 32)))
            self.assertEqual(graphs.stats.counts["recapture"], 1)
            self.assertEqual(graphs.stats.counts["eviction"], graphs.captures - 2)
            self.assertEqual(graphs.stats.counts["capture_attempts"], graphs.captures)
            self.assertGreater(graphs.stats.max_capture_wall_seconds, 0.)
            before = graphs.captures
            with torch.no_grad():
                model.projection.bias.add_(1)
            graphs.publish(model)
            actual = graphs.evaluate(evicted, (16, 32, 32))
            expected = model.evaluate(*evicted)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            self.assertEqual(before, graphs.captures)

    def test_state_graphs_reject_shared_cublas_workspace(self):
        from torch.torch_version import TorchVersion
        from training.haojie.runtime.state_graph import StateGraphs

        with patch.object(torch, "__version__", TorchVersion("2.14.0+cu130")):
            with self.assertRaisesRegex(ValueError, "PyTorch 2.15"):
                StateGraphs(None)
        with patch.dict(os.environ, TORCH_CUBLAS_WORKSPACE_CACHE="1"):
            with self.assertRaisesRegex(ValueError, "TORCH_CUBLAS_WORKSPACE_CACHE"):
                StateGraphs(None)

    def test_state_graphs_replay_after_eviction_and_empty_cache(self):
        if not torch.cuda.is_available():
            self.skipTest("需要 CUDA 环境验证 CUDA Graph 淘汰后的回放")
        from training.haojie.model import ModelConfig
        from training.haojie.runtime.state_graph import StateGraphs

        gc.collect()
        torch.cuda.empty_cache()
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

        def bucket_key(tensors):
            return len(tensors[0]), tensors[0].size(1), tensors[2].size(1)

        def capture(tensors):
            key = bucket_key(tensors)
            self.assertIsNone(graphs.evaluate(tensors, key))
            self.assertIsNotNone(graphs.evaluate(tensors, key))
            return key

        with torch.inference_mode():
            # 同一条流先捕获 t1/t2，再捕获 t3 淘汰 t1、回放 t2、捕获 t4 淘汰 t3。
            # 若淘汰单张图会释放同流共享的 cuBLAS 工作区，t4 的大关系输入或捕流哨兵块会复用该地址，
            # 再次回放 t2 会直接踩写这些存活张量，无需等整段被 empty_cache 卸载即可稳定暴露。
            t1 = graph_inputs(gen, 12, 64, 384)
            t2 = graph_inputs(gen, 12, 96, 512)
            t3 = graph_inputs(gen, 12, 64, 512)
            t4 = graph_inputs(gen, 12, 112, 512)
            k1 = capture(t1)
            k2 = capture(t2)
            k3 = capture(t3)
            self.assertNotIn(k1, graphs.buckets)
            ref_ctx, ref_v, ref_aux = model.evaluate(*t2)
            got_ctx, got_v, got_aux = graphs.evaluate(t2, k2)
            torch.cuda.synchronize()
            torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_aux, ref_aux, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[0], ref_ctx[0], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_ctx[1], ref_ctx[1], atol=1e-2, rtol=1e-2)
            # 此时 LRU 顺序为 [t3, t2]，捕获 t4 淘汰 t3 后保留 t2。
            k4 = capture(t4)
            self.assertNotIn(k3, graphs.buckets)
            self.assertEqual(graphs.stats.counts["eviction"], 2)
            t4_inputs = graphs.buckets[k4][0]
            t4_snapshot = [tensor.clone() for tensor in t4_inputs]
            with torch.cuda.stream(graphs.capture_stream):
                sentinels = [
                    torch.full(
                        (2 * 1024 * 1024,), 0x5A, device=device, dtype=torch.uint8
                    )
                    for _ in range(4)
                ]
            graphs.capture_stream.synchronize()
            got_ctx2, got_v2, got_aux2 = graphs.evaluate(t2, k2)
            torch.cuda.synchronize()
            corrupted_inputs = sum(
                int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
                for a, b in zip(t4_inputs, t4_snapshot, strict=True)
            )
            corrupted_sentinels = sum(
                int((buf != 0x5A).sum().item()) for buf in sentinels
            )
            self.assertEqual(
                (corrupted_inputs, corrupted_sentinels),
                (0, 0),
                "淘汰同流旧图后回放存活图踩写了同流新分配的显存",
            )
            del sentinels, t4_snapshot, t4_inputs
            torch.cuda.empty_cache()
            got_ctx3, got_v3, got_aux3 = graphs.evaluate(t2, k2)
            torch.cuda.synchronize()
            for got in ((got_ctx2, got_v2, got_aux2), (got_ctx3, got_v3, got_aux3)):
                torch.testing.assert_close(got[1], ref_v, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got[2], ref_aux, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got[0][0], ref_ctx[0], atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(got[0][1], ref_ctx[1], atol=1e-2, rtol=1e-2)

    def test_cudagraph_reset_does_not_free_sibling_workspace(self):
        if not torch.cuda.is_available():
            self.skipTest("需要 CUDA 环境复现 PyTorch CUDAGraph 工作区释放问题")
        gc.collect()
        torch.cuda.empty_cache()
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2026)
        # 在默认流分配输入输出，让捕获流私有段只容纳 cuBLAS 工作区；
        # 覆盖大 K split-K 与本模型前馈层形状，确保内核实际写入工作区。
        pairs = []
        for m, k, n in ((64, 4096, 64), (128, 8192, 128), (768, 1024, 256)):
            scale = k**-0.25
            pairs.append(
                (
                    (torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=gen) * scale).to(torch.bfloat16),
                    (torch.randn(k, n, device=device, dtype=torch.bfloat16, generator=gen) * scale).to(torch.bfloat16),
                    torch.empty(m, n, device=device, dtype=torch.bfloat16),
                    torch.empty(m, n, device=device, dtype=torch.bfloat16),
                )
            )
        torch.cuda.synchronize()
        refs = [torch.mm(a, b) for a, b, _, _ in pairs]
        torch.cuda.synchronize()

        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(2):
                for a, b, out1, _ in pairs:
                    torch.mm(a, b, out=out1)
            stream.synchronize()
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, pool=pool, stream=stream):
                for a, b, out1, _ in pairs:
                    torch.mm(a, b, out=out1)
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2, pool=pool, stream=stream):
                for a, b, _, out2 in pairs:
                    torch.mm(a, b, out=out2)
            stream.synchronize()

        # 先用哨兵张量占位检测释放后被复写，在旧版 PyTorch 上不会触发驱动重置或污染上下文；
        # 占位通过后再执行 empty_cache + 回放，一并验证整段卸载路径。
        del g1
        with torch.cuda.stream(stream):
            sentinels = [
                torch.full(
                    (4 * 1024 * 1024,), 0x5A, device=device, dtype=torch.uint8
                )
                for _ in range(8)
            ]
        stream.synchronize()
        for _, _, _, out2 in pairs:
            out2.zero_()
        g2.replay()
        torch.cuda.synchronize()
        corrupted = sum(int((buf != 0x5A).sum().item()) for buf in sentinels)
        self.assertEqual(
            corrupted,
            0,
            f"PyTorch {torch.__version__} 销毁 g1 后释放了同流 cuBLAS 工作区，g2 回放踩写了 {corrupted} 字节",
        )
        del sentinels
        torch.cuda.empty_cache()
        for _, _, _, out2 in pairs:
            out2.zero_()
        g2.replay()
        torch.cuda.synchronize()
        for (_, _, _, out2), ref in zip(pairs, refs, strict=True):
            torch.testing.assert_close(out2, ref, atol=2e-2, rtol=2e-2)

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
            np.zeros((6, 6, RELATION_WIDTH), np.float32),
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
        from training.tests.probe_defense import public_board

        cfg = Config(workers=1, games_per_worker=2)
        net = Network(tiny_config(32)).eval()
        packer = PackedInputs(torch.device("cpu"), 2)
        gpu = PackedInputs(torch.device("cuda"), 2) if torch.cuda.is_available() else None
        head = FrozenHead(6, net.policy_weights())
        # 35 个实体按 40 打包，跨宽度直接写入 48 的图桶。
        view = public_board(1, [1] * 30, [(1, 9, 2, 3, {"attacked": ["u1"]}), (2, 1, 4, 3, {})])
        view["siphons"] = [dict(id="s", sourceId="u0", owner=1, fromId="u1", toId="base-1")]
        with NativePool(cfg) as pool:
            states = []
            for i in range(2):
                with Environment(713 + i) as env:
                    if i:
                        snapshot = env.call("snapshot")
                        snapshot["state"].update(view)
                        env.call("restore", snapshot=snapshot)
                    states.append(env.encode()[1])
                pool.assign(i, dict(id=i, seed=713 + i, opponent="self", endgame=bool(i)),
                            opening=view if i else None)
            seen = set()
            while len(seen) < 2:
                with pool.take_requests(2, wait_ms=1000, published=6) as batch:
                    lanes = [batch.rows[j].lane for j in range(batch.count)]
                    seen.update(lanes)
                    self.assertEqual(batch.desc.roots, batch.count)
                    self.assertEqual(batch.desc.graph_b, 4)
                    self.assertEqual(batch.desc.links, 3 if 1 in lanes else 0)
                    if 1 in lanes:
                        self.assertEqual((batch.desc.n, batch.desc.graph_n), (40, 48))
                        sparse = packer.pack(batch, compact=True)
                        self.assertEqual(sparse[10][0], 48)
                        expected = PackedInputs.expand(sparse)[7]
                        out = expected.new_full((batch.count, 48, 48, 16), -1)
                        PackedInputs.expand(sparse, out)
                        torch.testing.assert_close(out[:, :40, :40], expected, rtol=0, atol=0)
                        self.assertTrue((out[:, 40:] == -1).all())
                        self.assertTrue((out[:, :, 40:] == -1).all())
                    if gpu is not None:
                        packed = gpu.pack(batch)
                        torch.cuda.synchronize()
                        again = gpu.pack(batch)
                        self.assertIs(packed[0], again[0])
                        torch.testing.assert_close(packed[7], again[7], atol=0, rtol=0)
                        for x, y in zip(packed, packer.pack(batch), strict=True):
                            torch.testing.assert_close(x.cpu(), y, atol=0, rtol=0)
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
                    with self.assertRaisesRegex(ValueError, "连续 FP32"):
                        batch.reply(np.zeros((batch.count, 4), np.float32), head)
                    batch.reply(np.zeros(batch.shape, np.float32), head)

    def test_host_rejects_cross_request_indices_before_device_upload(self):
        from training.haojie.features import check_state_indices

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

        from training.haojie.features import check_option_indices

        fields = np.zeros((1, 22), np.int32)
        for ref in [2, -2]:
            fields[0, 7] = ref
            with self.assertRaisesRegex(ValueError, "候选引用"):
                check_option_indices(fields, 2, 1)
