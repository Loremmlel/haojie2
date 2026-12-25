"""从可见规则事实到 BF16 张量、动作前缀和迁移后梯度的回归。"""

import unittest

import numpy as np
import torch

from training.haojie.entity_features import board_coordinates
from training.haojie.model import Network, collate_states, collate_options
from training.haojie.native import Environment
from training.tests.helpers import legacy_inputs, tiny_config
from training.tests.probe_defense import public_board


class PublicFeatureTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment(19)
        self.addCleanup(self.env.close)
        self.snapshot = self.env.call("snapshot")

    def encode(self, view):
        self.env.call("restore", snapshot=dict(self.snapshot, state={**self.snapshot["state"], **view}))
        return self.env.encode()[1]

    def test_rule_clocks_survive_bf16(self):
        view = public_board(1, [2], [(1, "u13", 2, 3, {"offset": 2})])
        view.update(phase="summon", summonSlots=0, auras={"1": [dict(kind="laoqian")], "2": []},
                    hazards=[dict(id="h", owner=2, axis="row", line=4, due=1)],
                    iceMarks=[dict(id="ice", sourceId="u0", owner=1, x=3, y=5, due=2)])
        # 覆盖 3..200 中全部 t 与 t-2 的原始绝对时间 BF16 碰撞。
        absolute = torch.arange(201).float().log1p().div(8).bfloat16()
        collisions = [i for i in range(3, 201) if absolute[i] == absolute[i - 2]]
        self.assertIn(77, collisions)
        for t in collisions:
            view.update(ply=t, turns={"1": (t + 1) // 2, "2": t // 2})
            results = []
            for used in (False, True):
                stamp = t if used else t - 2
                view["units"][0].update(rerollUsedPly=stamp, lastCharge=stamp + 2,
                                        hookReadyAt=stamp + 2, hookExpiresAt=stamp + 4)
                view["hands"]["1"][0]["summonedPly"] = stamp
                view["auras"]["1"][0]["usedPly"] = stamp
                view["hazards"][0]["due"] = stamp + 2
                view["iceMarks"][0]["due"] = stamp + 4
                results.append(self.encode(view))
            s, _, r, _, _, _, ri, _ = collate_states(results, "cpu")
            self.assertEqual(s[:, 3, 120].tolist(), [0, 1])
            self.assertEqual(s[:, 3, 122:125].tolist(), [[0, -0.125, 0], [1, 0, 0.125]])
            self.assertEqual(s[:, 4, 120].tolist(), [0, 1])
            for role in (10, 12, 14):
                self.assertEqual(r[:, ri[0, :, 0] == role, 120].flatten().tolist(),
                                 [0, 1 if role == 14 else 0.125])

    def test_directed_links_and_reaction_snapshot_identity(self):
        view = public_board(1, [1], [(1, "u14", 2, 1, {}), (2, 9, 3, 3, {}), (1, 7, 6, 7, {})])
        a, b, c = view["units"]
        mark = {"type": "mark", "from": 20, "until": 25, "owner": 1, "sourceId": a["id"]}
        c.update(group="clone", guardSourceIds=[a["id"]])
        b.update(attacked=[c["id"]], effects=[mark, mark])
        view["baseEffects"]["2"] = [mark]
        view["hands"]["1"][0]["group"] = "clone"
        view["siphons"] = [dict(id="s", sourceId=a["id"], owner=1, fromId=b["id"], toId="base-1")]
        view["pending"] = [dict(kind="hit-pull", targetId=c["id"], source=b, amount=1, owner=2),
                           dict(kind="reflect", source=a, amount=2, owner=1)]
        _, _, owners, rel, _, record_ids = self.encode(view)
        # 活体 b 与反应快照同 ID，效果与攻击记录仍分别归属各自的实体。
        np.testing.assert_array_equal(owners[record_ids[:, 0] == 5], [1, 4, 4, 7, 7])
        np.testing.assert_array_equal(owners[record_ids[:, 0] == 7], [4, 7])
        np.testing.assert_array_equal(owners[record_ids[:, 0] == 13], [0, 0])
        expected = np.zeros_like(rel)
        # 首条反应归二号玩家决策，基地顺序因此为二号、一号。
        for i, j, k, value in ((4, 2, 8, 1), (3, 4, 9, 1), (3, 2, 10, 1), (3, 5, 11, 1),
                               (3, 4, 12, 2), (3, 1, 12, 1), (3, 7, 12, 2),
                               (4, 5, 13, 1), (7, 5, 13, 1), (5, 6, 14, 1), (6, 5, 14, 1),
                               (7, 5, 15, 1), (7, 8, 15, 2)):
            expected[i, j, k] = value
        np.testing.assert_array_equal(rel[..., 8:], expected[..., 8:])
        view["pending"].append(view["pending"][0])
        _, _, owners, _, _, record_ids = self.encode(view)
        np.testing.assert_array_equal(owners[record_ids[:, 0] == 7], [4, 7, 9])

    def frontiers(self, i=0):
        meta, opts = self.env.decode(0, i)
        if opts:
            yield meta, opts
            for j in meta["next"]:
                yield from self.frontiers(j)

    def test_path_and_neutral_spatial_inputs(self):
        view = public_board(1, ["u28"], [(1, 1, 5, 5, {}), (2, 2, 6, 5, {})])
        self.encode(view)
        command = dict(type="equip", cardId="c0", targetId="u0")
        self.assertFalse(self.env.call("apply", command=command).get("rejected"))
        count = hits = 0
        for meta, (features, _, points) in self.frontiers():
            if meta["focus"] != "path":
                continue
            for i, f in enumerate(features):
                end = points[points[:, 0] == i][-1, 1:3]
                np.testing.assert_array_equal(np.rint(f[26:28] * 13), end)
                self.assertEqual(f[28], 1)
                count += 1
                hits += f[30]
        self.assertEqual(count, 93)
        self.assertGreater(hits, 0)
        for x in (2, 8):
            view = public_board(1, [8], [(2, 1, x, 5, dict(kind="grave", hp=20, maxHp=70))])
            tensors = collate_states([self.encode(view)], "cpu")
            xy = board_coordinates(tensors[0], tensors[5], tensors[1])
            self.assertEqual(xy[0, 3].tolist(), [x, -5])
            f = next(o[0] for _, o in self.frontiers() if o[0][:, 29].any())
            coords = np.rint(f[:, 2:4] * 13).astype(int).tolist()
            for y in (2, 8):
                row = f[coords.index([y, 5])]
                self.assertEqual(row[[29, 31]].tolist(), [0.25, 0.25] if x == y else [0, 0])

    def test_v92_unused_columns_and_charge_condition(self):
        net = Network(tiny_config())
        weights = legacy_inputs(net.state_dict(), "architecture_v92")
        weights["state.weight"][:, 118:] = 9
        weights["local_policy.interaction"].fill_(1)
        upgraded = Network.from_weights(weights, "cpu")
        self.assertEqual(upgraded.state.weight[:, 118:].count_nonzero(), 0)
        for name, width in (("relations.0.weight", 8), ("action.weight", 26), ("local_policy.action.weight", 26)):
            w = upgraded.state_dict()[name]
            self.assertTrue(torch.equal(w[:, :width], weights[name]))
            self.assertEqual(w[:, width:].count_nonzero(), 0)
        for name in Network.additions:
            self.assertEqual(upgraded.state_dict()[name].count_nonzero(), 0)
        tensors = collate_states([self.encode(public_board(1, [1], []))], "cpu")
        context = upgraded.evaluate(*tensors)[0]
        pair = [o for _, o in self.frontiers() if o[0][:, 6].all()]
        self.assertEqual(len(pair), 2)
        self.assertSetEqual({o[0][0, 0] for o in pair}, {0, 1})
        inputs = collate_options(pair, "cpu")
        xy = tuple(t.expand(2, -1, -1) for t in context)
        z = upgraded.decode(xy, *inputs)
        ((z[0, 0] - z[0, 1]) - (z[1, 0] - z[1, 1])).backward()
        self.assertGreater(upgraded.local_policy.modes.grad[0].count_nonzero(), 0)
