"""通过原生池的真实边界检验搜索的隔离、可复现性与恢复。"""

import copy
from functools import lru_cache
import io
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import torch
from training.haojie.model import Network
from training.haojie.runtime.trainer import Trainer
import time
import unittest

import numpy as np

from training.haojie.native import ENTITY_WIDTH, POLICY_WIDTH, Environment
from training.haojie.native_pool import NativePool
from training.haojie.runtime.config import Config, SEARCH_VERSION
from training.haojie.runtime.gpu import Local
from training.tests.helpers import equal_tree, tiny_config, tiny_snapshot, tiny_trainer_config


@lru_cache(maxsize=8)
def frozen_head(version, bias):
    from training.haojie.native import FrozenHead
    from training.haojie.model import ModelConfig

    net = Network(ModelConfig(16, 1, 2)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        if bias:
            net.gates[0, 0] = 1
            net.action.weight[0, 18] = 1
            net.policy.weight[0, 0] = bias
    return FrozenHead(version, net.policy_weights())


def feedback(batch, *, bias=0, value=0.125):
    data = np.zeros(batch.shape, np.float32)
    if value is None:
        # 强制后继跨越回合边界后，常数估值可能让所有候选同值。用公开占位构造非平坦估值。
        from training.haojie.native_pool import PackedInputs
        states = PackedInputs(torch.device("cpu"), 16).pack(batch)[0].float()
        value = (states[:, :, 12] + 2 * states[:, :, 13]).sum(1).sin().numpy() / 2
    data[:, 0] = value
    data[:, 1] = (0.875 + value) / 2
    data[:, 2] = 0.125
    data[:, 3] = (0.875 - value) / 2
    records = 4 + batch.desc.n * ENTITY_WIDTH
    data[:, 4 + ENTITY_WIDTH:records:ENTITY_WIDTH] = 1
    data[:, records::POLICY_WIDTH] = 1
    batch.reply(data, frozen_head(batch.desc.version, bias))


def command(pool, *, bias=0, value=0.125):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        batch = pool.take_requests(16, wait_ms=5, published=17)
        if batch:
            with batch:
                feedback(batch, bias=bias, value=value)
        records = pool.take_records()
        if records:
            pool.ack_records([r["lane"] for r in records])
            return records[0]
    raise TimeoutError("原生搜索未及时提交")


class PipelineTests(unittest.TestCase):
    config = Config(workers=1, games_per_worker=1, simulations=4, depth=2, slow_search_fraction=1)
    game = dict(id=0, seed=713, learner=1, opponent="self", ply_limit=200)

    def test_stop_control_is_consumed_by_the_writer_even_if_marker_fails(self):
        from queue import SimpleQueue
        from training.haojie.runtime.pipeline import Coordinator

        with tempfile.TemporaryDirectory() as folder:
            coordinator = Coordinator.__new__(Coordinator)
            coordinator.trainer = SimpleNamespace(
                directory=Path(folder), stop_requested=False,
                control_input=io.StringIO('{"action":"stop"}\n{"action":"stop"}\n'),
            )
            coordinator.hot = SimpleQueue()
            coordinator.read_controls()
            marker = Path(folder) / "STOP"
            self.assertFalse(marker.exists())
            coordinator.apply_controls()
            self.assertTrue(marker.exists() and coordinator.trainer.stop_requested)
            coordinator.trainer.stop_requested = False
            with patch.object(Path, "touch", side_effect=PermissionError("denied")), patch(
                "sys.stdout", new_callable=io.StringIO
            ) as output:
                coordinator.apply_controls()
            self.assertTrue(coordinator.trainer.stop_requested)
            failure = json.loads(output.getvalue())
            self.assertEqual(failure["event"], "stop_error")
            self.assertIn("denied", failure["message"])

    def test_environment_requires_the_reported_tensor_length(self):
        with Environment(713) as env:
            count = env.call("encode")["floats"]
            for size in (count - 1, count + 1):
                with self.assertRaisesRegex(RuntimeError, "张量长度"):
                    env.tensor(size)
            np.testing.assert_array_equal(env.tensor(count)[[0, 128, 256]], [0, 1, 1])

    def test_training_requires_side_aware_retention_even_for_the_same_search_version(self):
        settings = dict(vars(self.config), training_batches=True)
        for capability in ({}, {"unit_retention": "id"}):
            status = dict(search_version=SEARCH_VERSION, training_batches=True, **capability)
            with patch.object(NativePool, "control", return_value=status):
                with self.assertRaisesRegex(RuntimeError, "阵营"):
                    with NativePool(settings):
                        pass
                # 非合批的诊断也可能采集样本。纯评测不生成样本，仍能使用旧原生库。
                with NativePool(self.config) as pool:
                    with self.assertRaisesRegex(RuntimeError, "阵营"):
                        pool.assign(0, self.game)
                    pool.assign(0, dict(self.game, evaluation=True))
        status = dict(search_version=SEARCH_VERSION, training_batches=True, unit_retention="side-id")
        with patch.object(NativePool, "control", return_value=status), NativePool(settings) as pool:
            self.assertFalse(pool.compact_values or pool.graph_indices)
            pool.assign(0, self.game)

    def test_record_backlog_yields_to_learning_and_restores_normal_limit(self):
        from training.haojie.runtime.pipeline import record_limit

        config = tiny_trainer_config(batch=32, sample_reuse=2)
        self.assertEqual(record_limit(config, 63), 64)
        self.assertEqual(record_limit(config, 64), 16)
        self.assertEqual(record_limit(tiny_trainer_config(batch=1, sample_reuse=4), 2), 1)
        # 持续满队列，每四条一条慢搜，其余快搜。每轮最多确认一次学习。
        def drain(limit):
            remaining, credit = 1024, 256
            while remaining:
                count = min(remaining, limit(config, credit))
                remaining -= count
                fresh = count * (0.25 + 0.75 * 0.25) * config.sample_reuse
                credit += fresh - (config.batch if credit >= config.batch else 0)
            return credit

        self.assertEqual(drain(lambda *_: 64), 640)
        self.assertLess(drain(record_limit), 3 * config.batch)

    def test_replay_batch_survives_release_and_matches_fp32_records(self):
        from training.haojie.runtime.storage import GameBuffer

        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=0)
        view["hands"]["1"] = [{"id": "choice", "kind": 11}]
        game = dict(self.game, endgame=True)
        settings = dict(vars(self.config), training_batches=True, simulations=16, deep_fraction=1.)
        with NativePool(settings, audit=True) as audit:
            self.assertFalse(audit.replay_views)

        def collect(packed):
            with NativePool(settings) as pool:
                self.assertTrue(pool.replay_views)
                pool.replay_views = packed
                pool.assign(0, game, opening=view)
                return [command(pool, value=None) for _ in range(5)]

        def pack(records):
            writer = GameBuffer(game)
            for record in records:
                row = record["sample"]
                writer.sample(row["bundle"], row["decisions"], row["actor"], row["ply"],
                              unit_ids=row["unit_ids"], wdl=row["wdl"], slow=row["slow"])
                writer.transition(record["info"])
            return writer.flush()

        # 退出原生池后才访问数组。交替使用两种输入也必须得到相同的 BF16 位。
        plain, packed = collect(False), collect(True)
        self.assertEqual([r["command"] for r in plain], [r["command"] for r in packed])
        self.assertTrue(any(r["sample"]["decisions"] for r in packed))
        for record in packed:
            sample = record["sample"]
            for i, array in enumerate(sample["bundle"]):
                self.assertEqual(array.dtype, np.uint16 if i in (0, 1, 3) else np.int32)
            for (features, ids, paths), target, _ in sample["decisions"]:
                self.assertEqual((features.dtype, ids.dtype, paths.dtype, target.dtype),
                                 (np.uint16, np.int32, np.int32, np.float32))
        expected = pack(plain)
        equal_tree(pack(packed), expected, exact=True)
        mixed = [items[i % 2] for i, items in enumerate(zip(plain, packed, strict=True))]
        equal_tree(pack(mixed), expected, exact=True)

    def test_empty_root_reports_game_and_prefix_without_fabricating_a_result(self):
        with Environment(713) as env:
            view = env.call("observe")
        # 故意构造没有待决反应、却还在回合收尾的非法局面。
        view.update(phase="play", summonSlots=-1)
        with NativePool(vars(self.config)) as pool:
            pool.assign(0, dict(self.game, id=37, endgame=True), opening=view)
            with self.assertRaisesRegex(
                RuntimeError, r"训练槽 0，局 37，已执行 0 步.*合法前缀没有后继.*前缀=0.*上一步=根局面"
            ):
                command(pool)

    def test_blocked_training_lane_releases_replay_and_accepts_next_game(self):
        from training.haojie.runtime.pipeline import Coordinator
        from training.haojie.runtime.storage import GameBuffer
        from training.tests.helpers import empty_bundle

        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=-1)
        game = dict(self.game, id=37, endgame=True)
        with tempfile.TemporaryDirectory() as directory, NativePool(
            dict(vars(self.config), training_batches=True)
        ) as pool:
            trainer = Trainer(directory, tiny_trainer_config(warmup=0))
            coordinator = Coordinator(trainer, pool, time.perf_counter())
            self.addCleanup(coordinator.checkpoint_writer.shutdown)
            writer = GameBuffer(game)
            writer.sample(empty_bundle(), [], 1, 1)
            trainer.replay.add(writer.flush())
            self.assertGreater(trainer.replay.bytes, 0)
            coordinator.active[0] = game
            coordinator.writers[0] = writer
            pool.assign(0, game, opening=view)
            with pool.take_requests(16, wait_ms=3000, published=17) as batch:
                feedback(batch)
            records = pool.take_records(wait_ms=3000)
            self.assertEqual(len(records), 1)
            with patch.object(coordinator.local, "call") as device:
                coordinator.consume(records)
                device.assert_called_once_with("release", lanes=[0])
            self.assertFalse(coordinator.active)
            self.assertFalse(coordinator.writers)
            self.assertFalse(trainer.replay.games)
            self.assertEqual(trainer.replay.bytes, 0)
            self.assertEqual(trainer.stats["blocked_games"], 1)
            for key in ("commands", "completed", "truncated", "samples"):
                self.assertEqual(trainer.stats[key], 0)
            report = json.loads((Path(directory) / trainer.stats["last_blocked"]).read_bytes())
            self.assertEqual((report["game"], report["steps"], report["root"]), (37, 0, True))
            self.assertEqual(report["observation"], view)
            pool.assign(0, self.game)
            self.assertEqual(command(pool)["steps"], 1)

    def test_deep_returns_match_audit_without_changing_play(self):
        cfg = dict(vars(self.config), deep_fraction=1., max_commands=4)
        results = []
        for audit in (False, True):
            with NativePool(cfg, audit=audit) as pool:
                pool.assign(0, self.game)
                for _ in range(3):
                    forced = command(pool)
                    self.assertNotIn("simulations", forced["sample"])
                results.append(command(pool))
        plain, observed = results
        self.assertNotIn("audit", plain)
        self.assertEqual(plain["command"], observed["command"])
        equal_tree(plain["sample"], observed["sample"], exact=True)
        self.assertGreater(plain["sample"]["simulations"], 0)
        for key, metric in (("simulations", "visits"), ("root_return_sum", "root_return_sum")):
            self.assertEqual(plain["sample"][key], observed["audit"][metric])
        with NativePool(dict(cfg, deep_fraction=0.), audit=True) as pool:
            pool.assign(0, self.game)
            for _ in range(4):
                local = command(pool)
            self.assertGreater(local["audit"]["visits"], 0)
            self.assertNotIn("root_return_sum", local["sample"])

    def test_deployment_exploration_is_training_only_and_keeps_charge_pair(self):
        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=0)
        for temperature in (0., 1.):
            cfg = dict(vars(self.config), simulations=16, temperature=temperature, step_limit=1)
            for kind, count in ((1, 142), (11, 71), (5, 54), ("u27", 115)):
                view["hands"]["1"] = [{"id": "choice", "kind": kind}]
                with NativePool(cfg, audit=True) as pool:
                    pool.assign(0, dict(self.game, endgame=True), opening=view)
                    audit = command(pool)["audit"]
                edges = audit["edges"]
                self.assertEqual((len(edges), audit["visits"]), (8, 16))
                self.assertEqual(audit["proposal_count"], int(kind == 1) + (3 if temperature else 0))
                self.assertEqual(len({json.dumps(e["command"], sort_keys=True) for e in edges}), 8)
                for edge in edges:
                    self.assertAlmostEqual(edge["prior"], 1 / count)
                first, *rest = [e["command"] for e in edges]
                if kind == 1:
                    paired = rest.pop(0)
                    self.assertEqual(paired, dict(first, charge=not first["charge"]))
                if temperature:
                    sites = [first, *rest[:3]]
                    self.assertTrue(all(c["charge"] == first["charge"] for c in sites))
                    self.assertEqual(len({(c["x"], c["y"]) for c in sites}), 4)

    def test_deployment_comparison_splits_only_the_matching_full_prefix(self):
        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=0)

        def search(kind, deep=1., value=None):
            view["hands"]["1"] = [{"id": "choice", "kind": kind}]
            cfg = dict(vars(self.config), simulations=16, temperature=1., deep_fraction=deep)
            with NativePool(cfg, audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=view)
                return command(pool, value=value)

        result = search(11)
        self.assertEqual(result["sample"]["deployment_comparisons"], 1)
        full, pair = result["sample"]["decisions"]
        self.assertEqual((len(full[1]), len(pair[1])), (71, 8))
        self.assertEqual((full[2], pair[2]), (.5, .5))
        self.assertAlmostEqual(float(pair[1].sum()), 1., places=6)
        self.assertEqual(set(map(tuple, np.rint(pair[0][0][:, 2:4] * 13))),
                         {(e["command"]["x"], e["command"]["y"]) for e in result["audit"]["edges"]})
        equal_tree(result, search(11), exact=True)
        self.assertNotIn("deployment_comparisons", search(11, deep=0.)["sample"])
        self.assertNotIn("deployment_comparisons", search(11, value=.125)["sample"])
        modes = search(1)["sample"]
        self.assertEqual(modes["deployment_comparisons"], 2)
        for opts, target, weight in modes["decisions"][-2:]:
            self.assertEqual(len(set(opts[0][:, 0])), 1)
            self.assertAlmostEqual(float(target.sum()), 1., places=6)
            self.assertGreater(weight, 0)

    def test_opening_and_deployment_reporting_uses_current_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_trainer_config(
                deep_fraction=1., deep_final_fraction=1., deep_cost_limit=1.,
                simulations=16, max_commands=8, batch=1, updates=1, seconds=10, warmup=0,
            )
            t = Trainer(tmp, config)
            t.stats.update(opening_positions=100, opening_deep=80, deployment_comparisons=70)
            with patch("sys.stdout", io.StringIO()):
                t.run()
            data = json.loads((Path(tmp) / "status.json").read_bytes())
            metrics = data["compute"]
            self.assertEqual(data["curriculum"]["opening_deep_fraction"], 1.)
            self.assertEqual(metrics["opening_positions"], data["commands"])
            self.assertGreater(metrics["opening_deep"], 0)
            self.assertLess(metrics["opening_deep"], data["commands"])
            self.assertEqual(metrics["deployment_comparisons"], data["deployment_comparisons"] - 70)

    def test_blocking_admission_and_forced_loss_proofs(self):
        from training.tests.probe_defense import at, blocking_cases, easy_case, siphon_cases

        for noise in (0., 1.):
            cfg = dict(vars(self.config), simulations=16, temperature=noise, max_commands=1,
                       slow_search_fraction=1., deep_fraction=0., local_step_limit=1)
            with NativePool(cfg, audit=True) as pool:
                for view, blocks in [*blocking_cases(), (easy_case(), {(5, 2), (5, 3)})]:
                    pool.assign(0, dict(self.game, endgame=True), opening=view)
                    audit = command(pool)["audit"]
                    self.assertTrue(any(at(e["command"]) in blocks for e in audit["edges"]))
                    if noise:
                        self.assertLessEqual(audit["proposal_count"], 4)
                for view, point in siphon_cases():
                    pool.assign(0, dict(self.game, endgame=True), opening=view)
                    result = command(pool, value=-0.875)
                    self.assertEqual(at(result["command"]), point)
                    audit, sample = result["audit"], result["sample"]
                    self.assertEqual(audit["max_decisions"], 1)
                    self.assertGreater(audit["max_depth"], 1)
                    self.assertIsNone(audit["review"])
                    self.assertTrue(all(e["outcome"] == -1 for e in audit["edges"]
                                        if at(e["command"]) != point))
                    self.assertGreater(sample["policy_kl"], 0.)
                    self.assertGreater(sample["policy_tv"], 0.)
                    self.assertAlmostEqual(sample["policy_target_entropy"], 0.)
                    for _, target, _ in sample["decisions"]:
                        self.assertEqual(float(target.max()), 1.)

    def test_easy_pair1_p1_deployment_changes_last_attack_legality(self):
        from training.tests.probe_defense import easy_case, public_board

        with Environment(177) as env:
            snap = env.call("snapshot")
            snap["state"].update(easy_case())
            # 原谱还有一条攻击线。单独验证挡住原第二发之后，对方能否另选攻击者。
            other = public_board(1, [], [(2, 12, 3, 5, {})])["units"][0]
            snap["state"]["units"].append(dict(other, id="u303"))
            for x, y in ((9, 8), (5, 2), (5, 3)):
                env.call("restore", snapshot=snap)
                for c in (
                    dict(type="deploy", cardId="c0", charge=False, x=x, y=y),
                    dict(type="deploy", cardId="c1", charge=False, x=8, y=8),
                    dict(type="end"),
                    dict(type="summon", ultimate=False),
                    dict(type="summon", ultimate=False),
                    dict(type="begin"),
                    dict(type="attack", unitId="u0", targetId="base-1"),
                ):
                    self.assertFalse(env.call("apply", command=c).get("rejected"), c)
                final = env.call("apply", command=dict(type="attack", unitId="u1", targetId="base-1"))
                if x == 9:
                    self.assertEqual(final["winner"], 2)
                else:
                    self.assertTrue(final["rejected"])
                    self.assertEqual(env.call("observe")["bases"]["1"], 5)
                    alternate = env.call("apply", command=dict(type="attack", unitId="u303", targetId="base-1"))
                    self.assertEqual(alternate["winner"], 2)

    def test_last_slot_keeps_the_original_deployment_choice(self):
        with Environment(713) as env:
            view = env.call("observe")
        view.update(phase="play", summonSlots=0)
        view["hands"]["1"] = [{"id": "choice", "kind": 1}, {"id": "bomb", "kind": 8}]
        second = []
        for budget in (16, 4):
            cfg = dict(vars(self.config), simulations=budget, temperature=1, step_limit=1)
            with NativePool(cfg, audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=view)
                audit = command(pool, value=0)["audit"]
            self.assertEqual(audit["visits"], budget)
            self.assertEqual(audit["edges"][0]["command"]["type"], "cast")
            second.append(audit["edges"][1]["command"])
        self.assertTrue(second[0]["charge"])
        self.assertEqual(second[1], second[0])

    def test_blast_clear_survives_high_base_prior(self):
        with Environment(713) as env:
            snap = env.call("snapshot")
            snap["state"].update(phase="play", summonSlots=0)
            snap["state"]["hands"]["1"] = [{"id": str(i), "kind": 9} for i in range(2)]
            env.call("restore", snapshot=snap)
            for i in range(2):
                env.call("apply", command=dict(type="deploy", cardId=str(i), x=6+i, y=6+i))
            view = env.call("observe")
        for u in view["units"]:
            u.update(owner=2, hp=15)
        view["hands"]["1"] = [{"id": "bomb", "kind": 8}]
        cfg = dict(vars(self.config), simulations=16, temperature=0, step_limit=1)
        with NativePool(cfg, audit=True) as pool:
            pool.assign(0, dict(self.game, endgame=True), opening=view)
            row = command(pool, bias=40)
        edges = row["audit"]["edges"]
        clear = next(e for e in edges if e["command"].get("x") == e["command"].get("y") == 6)
        self.assertGreater(clear["visits"], 0)
        self.assertTrue(0 < clear["prior"] < 1e-16)
        self.assertTrue(any(e["command"]["type"] == "end" for e in edges))

    def test_charge_trial_and_stop_comparison_do_not_inject_policy_targets(self):
        with Environment(713) as env:
            snap = env.call("snapshot")
            snap["state"].update(phase="play", summonSlots=0)
            snap["state"]["hands"]["1"] = [{"id": "rush", "kind": 1}]
            env.call("restore", snapshot=snap)
            opening = env.call("observe")
            self.assertFalse(env.call("apply", command=dict(
                type="deploy", cardId="rush", charge=True, x=5, y=8
            )).get("rejected"))
            paid = env.call("observe")
        # 敌方在冲锋怪射程内。用同一个已初始化单位构造合法的非疲劳目标。
        foe = dict(paid["units"][0], id="foe", owner=2, x=5, y=7,
                   chargedOnDeploy=False, hp=50, maxHp=50)
        cfg = dict(vars(self.config), simulations=16, temperature=0,
                   deep_fraction=0, local_step_limit=2, max_commands=1)
        for view in (opening, paid):
            view["units"].append(foe)
            with NativePool(cfg, audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=view)
                # 零估值在换边后依旧为零，隔离冲锋决策与深度截断对视角的影响。
                r = command(pool, value=0)
            audit = r["audit"]
            self.assertEqual(audit["visits"], 16)
            # 所有叶值相同，单靠候选准入、试走或停手分组不能制造策略梯度。
            self.assertEqual(len(r["sample"]["decisions"]), 0)
            if view is opening:
                self.assertGreater(audit["charge_trials"], 0)
            else:
                stop = audit["stop"]
                self.assertIsNotNone(stop)
                end = audit["edges"][stop["end"]]
                self.assertGreater(end["visits"], 0)
                self.assertAlmostEqual(0.75 * np.log(end["prior"] / (1 - end["prior"])),
                                       stop["log_odds"], places=6)
                self.assertIsNone(audit["review"])

    def test_control_positions_distinguish_survival_cost_and_forced_win(self):
        from training.tests.probe_search import controls

        for i, view in enumerate(controls()):
            with Environment(321 + i) as env:
                snap = env.call("snapshot")
                snap["state"].update(view)
                env.call("restore", snapshot=snap)

                def leaves(prefix=0):
                    node, _ = env.decode(0, prefix)
                    if node["leaf"]:
                        return [node["command"]]
                    return [c for child in node["next"] for c in leaves(child)]

                choices = leaves()
                if i < 6:
                    self.assertEqual(sorted(c["type"] for c in choices), ["end", "move", "move"])
                    for c in choices:
                        step = env.call("sample-command", command=c, seed=125)
                        if c["type"] == "move":
                            step = env.call("sample-command", id=step["id"], command=dict(type="end"), seed=126)
                        units = env.call("observe", id=step["id"])["units"]
                        self.assertEqual(any(u["hp"] > 0 for u in units), c["type"] == "end")
                    continue
                self.assertEqual(len(choices), 2)
                self.assertEqual({c["charge"] for c in choices}, {True, False})
                paid = next(c for c in choices if c["charge"])
                self.assertIn(dict(paid, charge=False), choices)
                env.call("apply", command=paid)
                if i < 12:
                    self.assertEqual(leaves(), [dict(type="end")])
                    continue
                opening = env.call("observe")
            with NativePool(dict(vars(self.config), temperature=0), audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=opening)
                r = command(pool, bias=-40)
            self.assertTrue(r["sample"]["proven"])
            self.assertEqual(r["info"]["winner"], opening["active"])
            self.assertEqual(r["audit"]["visits"], 0)

    def test_zero_temperature_bomb_win_and_original_prior(self):
        with Environment(713) as env:
            opening = env.call("observe")
        opening.update(phase="play", summonSlots=0)
        cfg = dict(vars(self.config), temperature=0, simulations=4, step_limit=1)
        for actor in (1, 2):
            opening.update(active=actor, hands={"1": [], "2": []})
            opening["hands"][str(actor)] = [{"id": "bomb", "kind": 8}]
            for hp in (20, 300):
                opening["bases"] = {"1": 300, "2": 300}
                opening["bases"][str(3 - actor)] = hp
                with NativePool(cfg, audit=True) as pool:
                    pool.assign(0, dict(self.game, endgame=True, warmup=hp == 20), opening=opening)
                    row = command(pool,bias=-40)
                self.assertTrue(row["audit"]["proposed"])
                self.assertEqual(row["audit"]["proven"], hp == 20)
                edge = row["audit"]["edges"][0]
                self.assertEqual(edge["command"]["type"], "cast")
                self.assertIn(edge["command"]["x"], (4, 5))
                self.assertEqual(edge["command"]["y"], 12 if actor == 1 else 1)
                # 取得候选名额后还保留完整的来源与 96 格联合先验。
                self.assertTrue(0 < edge["prior"] < 1e-16)
                if hp == 20:
                    self.assertEqual(row["info"]["winner"], actor)
                    self.assertEqual(row["command"], edge["command"])
                    self.assertEqual([len(t) for _, t, _ in row["sample"]["decisions"]], [2, 96])
                else:
                    self.assertIsNone(row["info"]["winner"])
                    self.assertEqual(row["audit"]["visits"], 4)

    def test_internal_win_only_supplies_policy_and_not_a_game_result(self):
        with Environment(713) as env:
            opening = env.call("observe")
        opening.update(phase="play", summonSlots=0)
        opening["bases"]["2"] = 40
        opening["hands"]["1"] = [{"id":"b1","kind":8}, {"id":"b2","kind":8}]
        config = dict(vars(self.config), temperature=0, deep_fraction=0, max_commands=1)
        with NativePool(config, audit=True) as pool:
            pool.assign(0, dict(self.game, endgame=True), opening=opening)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                batch = pool.take_requests(1, wait_ms=2)
                if batch:
                    with batch:
                        feedback(batch,bias=10)
                rows = pool.take_records()
                if rows:
                    pool.ack_records([0])
                    break
        row, = rows
        self.assertIsNone(row["info"]["winner"])
        self.assertEqual(row["truncation"], "command_limit")
        self.assertFalse(row["sample"]["proven"])
        extra = row["comparison"]
        self.assertEqual(set(extra), {"bundle", "decisions"})
        self.assertEqual(len(extra["bundle"][0]), 4)
        self.assertEqual(len(row["sample"]["bundle"][0]), 5)
        self.assertTrue(any(len(t)==96 and t.max()==1 for _,t,_ in extra["decisions"]))

    def test_public_course_quota_restore_and_graduation_isolation(self):
        from training.haojie.runtime.pipeline import Coordinator
        with tempfile.TemporaryDirectory() as directory, Environment(17) as env:
            cfg = tiny_trainer_config(workers=2, games_per_worker=4, warmup_games=1,
                                      warmup_positions=1, deep_ramp_games=4)
            trainer = Trainer(directory, cfg)
            coord = Coordinator(trainer, Mock(), time.monotonic())
            self.addCleanup(coord.checkpoint_writer.shutdown)
            for i in range(8):
                coord.fill(i)
            self.assertEqual(len(coord.active), 6)
            source = env.call("observe")
            trainer.course_starts.append(dict(observation=source, metrics=[0., 1., 2., 3.]))
            for i in (6, 7):
                coord.fill(i)
            self.assertEqual(sum(g["course"] for g in coord.active.values()), 2)
            game = coord.active[7]
            self.assertFalse(game["collect_course"] or game["collect_endgame"])
            opening = coord.pool.assign.call_args.kwargs["opening"]
            self.assertFalse(set(opening) & {"seed", "rng", "log", "events"})
            self.assertEqual(source["bases"], {"1": 300, "2": 300})
            self.assertTrue(set(opening["bases"].values()) <= {20,40,80,120})
            initial = coord.writers[7].metadata["initial_metrics"]
            self.assertEqual(initial, [(opening["bases"]["1"]-opening["bases"]["2"])/40.,1.,2.,3.])
            for winner in [None, 1]:
                trainer.finish_game(dict(metadata=dict(game=game, winner=winner)))
            self.assertEqual(trainer.stats["course_completed"], 1)
            self.assertEqual(trainer.stats["course_truncated"], 1)
            self.assertEqual(trainer.stats["completed"], 0)
            coord.advance_curriculum()
            self.assertTrue(trainer.warmup_active)
            frozen = tiny_snapshot()
            trainer.write_checkpoint(trainer.checkpoint_snapshot({}, frozen))
            restored = Trainer(directory, cfg, resume=True)
            self.assertEqual(restored.course_opening(), trainer.course_opening())
            restored.stats["full_completed"] = 4
            self.assertEqual(restored.course_fraction, 0.0)

    def test_cost_guard_preserves_critical_floor_recovers_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Trainer(
                tmp,
                tiny_trainer_config(
                    deep_fraction=0.08,
                    deep_final_fraction=0.08,
                    slow_search_fraction=0.25,
                    critical_multiplier=3,
                ),
            )
            self.assertEqual(t.schedule()["deep_fraction"], 0.08)
            t.search_costs.extend(
                [(0, 4.0, False)] * 768
                + [(1, 40.0, False)] * 192
                + [(2, 1000.0, True)] * 64
            )
            guarded = t.schedule()["deep_fraction"]
            self.assertLess(guarded, 0.08)
            self.assertGreater(guarded, t.config.deep_floor)
            q = guarded * (1 + 2 * 64 / 1024)
            self.assertAlmostEqual(
                q * 1000 / (0.75 * 4 + (0.25 - q) * 40 + q * 1000), 0.55
            )
            # 开局非关键根从旧三元组窗口中接续，附加半份倍率，预算总量不变。
            t.search_costs.extend([(0, 4., False, True)] * 128)
            self.assertEqual(t.cost_summary()["opening_boost"], .125)
            self.assertAlmostEqual(t.schedule()["deep_fraction"] * (1 + 2 * 64 / 1024 + .125), q)
            t.config.deep_cost_limit = 0.01
            self.assertEqual(
                t.curriculum()["critical_deep_fraction"], 3 * t.config.deep_floor
            )
            t.config.deep_cost_limit = 1.0
            self.assertEqual(t.schedule()["deep_fraction"], 0.08)
            t.config.deep_cost_limit = 0.55
            frozen = tiny_snapshot()
            t.write_checkpoint(t.checkpoint_snapshot({}, frozen))
            restored = Trainer(tmp, t.config, resume=True)
            self.assertEqual(restored.cost_summary(), t.cost_summary())
            self.assertEqual(restored.schedule(), t.schedule())
            t.search_costs.extend(
                [(0, 4.0, False)] * 768
                + [(1, 40.0, False)] * 192
                + [(2, 48.0, True)] * 64
            )
            self.assertEqual(t.schedule()["deep_fraction"], 0.08)
            t.config.deep_fraction = t.config.deep_final_fraction = 0.0
            self.assertEqual(t.schedule()["deep_fraction"], 0.0)

    def test_elastic_budget_and_hot_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, Config(deep_fraction=.02, deep_final_fraction=.12, deep_ramp_games=100))
            trainer.stats.update(full_completed=50, completed=500, endgame_completed=450, truncated=900)
            self.assertAlmostEqual(trainer.schedule()["deep_fraction"], .07)
            self.assertAlmostEqual(trainer.curriculum()["critical_deep_fraction"], .21)
            trainer.stats["full_completed"] = 500
            self.assertEqual(trainer.curriculum()["critical_deep_fraction"], .25)
        with Environment(713) as env:
            start = env.call("observe")
        cfg = dict(vars(self.config), deep_fraction=0., fast_step_limit=1, max_commands=1)
        with NativePool(cfg, audit=True) as pool:
            for i, (hp, base, fraction, expected) in enumerate([
                (300, .1, 1., (True, False)),
                (40, .1, 1., (True, True)),
                (40, 1., 0., (False, False)),
            ]):
                pool.control("schedule", value=dict(slow_search_fraction=fraction,
                             deep_fraction=base, critical_multiplier=10.))
                start["bases"]["1"] = hp
                # 同一张签约 0.64。单命令截断，下一局可复用 lane。
                pool.assign(0, dict(self.game, id=i, endgame=True), opening=start,
                            rng=np.random.default_rng(0).bit_generator.state)
                row = command(pool)
                self.assertEqual((row["slow"], row["deep"]), expected)

    def test_device_load_reports_interval_counts_and_separate_version_pressure(self):
        from training.haojie.runtime.pipeline import Coordinator

        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(tmp, tiny_trainer_config())
            coord = Coordinator(trainer, Mock(), 0.)
            self.addCleanup(coord.checkpoint_writer.shutdown)
            coord.active = {i: {"opponent": "history"} for i in range(5)}
            cache = dict(requests=10, misses=3, evictions=1, builds=2, build_seconds=.025,
                         reload_seconds=.04, active=3, resident=2)
            trainer.stats["model_cache"] = cache
            trainer.stats["inference_mix"] = dict(
                published=dict(batches=8, requests=96), frozen_small=dict(batches=2, requests=3)
            )
            trainer.stats["paired_requests"] = 14
            coord.rounds.owner_seconds = .75
            coord.device_load(5.)
            first = trainer.stats["device_load"]
            self.assertAlmostEqual(first["eval_share"], .15)
            self.assertEqual(first["model_build_ms"], 25)
            self.assertEqual(first["history_games_active"], 5)
            self.assertEqual(first["active_versions"], 3)
            self.assertAlmostEqual(first["mean_batch"], 9.9)
            self.assertAlmostEqual(first["small_frozen_share"], .2)
            self.assertEqual(first["paired_requests"], 14)
            trainer.stats["model_cache"] = dict(cache, requests=50, misses=5, reload_seconds=.05)
            trainer.stats["inference_mix"]["frozen_large"] = dict(batches=2, requests=20)
            trainer.stats["paired_requests"] += 3
            coord.rounds.batches = 48
            coord.rounds.owner_seconds = 6.75
            coord.device_load(65.)
            recent = trainer.stats["device_load"]
            self.assertAlmostEqual(recent["eval_share"], .1)
            self.assertEqual(recent["eval_batches"], 48)
            self.assertEqual(recent["cache_requests"], 40)
            self.assertEqual(recent["cache_misses"], 2)
            self.assertEqual(recent["model_builds"], 0)
            self.assertEqual(recent["mean_batch"], 10)
            self.assertEqual(recent["small_frozen_share"], 0)
            self.assertEqual(recent["paired_requests"], 3)
            self.assertAlmostEqual(recent["cache_reload_ms"], 10)

    def test_read_controls_leave_waves_running_and_release_waits_for_callbacks(self):
        pool, ex, waves = Mock(), Mock(), Mock()
        local = Local(pool)
        for op in ("stats", "freeze", "archived", "publish", "round_infer"):
            payload = (
                dict(runner=Mock(), batch=Mock())
                if op == "round_infer"
                else dict(version=4)
            )
            future = local.submit(op, **payload)
            local.execute_one(ex, waves)
            future.result()
        waves.drain.assert_not_called()
        order = []
        waves.drain.side_effect = lambda: order.append("回调完成")
        ex.models.release.side_effect = lambda lanes: order.extend(lanes)
        future = local.submit("release", lanes=[3])
        local.execute_one(ex, waves)
        future.result()
        self.assertEqual(order, ["回调完成", 3])
        self.assertEqual(pool.wake.call_count, 6)
        # 评测权重快照失败后，同一控制通道仍须继续响应后续统计请求。
        failing = Mock()
        failing.models.freeze.side_effect = RuntimeError("weights unavailable")
        failed = local.submit("freeze")
        local.execute_one(failing)
        with self.assertRaisesRegex(RuntimeError, "weights unavailable"):
            failed.result()
        stats = local.submit("stats")
        local.execute_one(failing)
        self.assertEqual(stats.result(), failing.report.return_value)

    def test_archive_allows_inference_before_commit_and_only_then_enters_the_pool(self):
        from concurrent.futures import ThreadPoolExecutor
        from queue import Queue
        from training.haojie.runtime import storage
        from training.haojie.runtime.gpu import Executor
        from training.haojie.runtime.pipeline import Coordinator

        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                cfg = tiny_trainer_config(warmup=0)
                trainer = Trainer(directory, cfg)
                trainer.published = 3
                executor = Executor(directory, cfg, dict(trainer.initial, published=3, history=[], stats={}))
                notifications = Queue()
                control = Mock()
                control.wake.side_effect = lambda: notifications.put(None)
                coordinator = Coordinator(trainer, control, time.monotonic())
                trainer.remote = local = coordinator.local
                self.addCleanup(coordinator.checkpoint_writer.shutdown)
                self.addCleanup(coordinator.rounds.close)
                self.addCleanup(coordinator.evaluation.close)
                self.addCleanup(coordinator.history_evaluation.close)
                coordinator.history_evaluation.enqueue = Mock()
                target = trainer.models / "model-00000003.pt"
                writing, release = threading.Event(), threading.Event()
                device_thread = threading.get_ident()
                replace = storage.replace_saved_file

                def hold(staged, path):
                    self.assertNotEqual(threading.get_ident(), device_thread)
                    writing.set()
                    if not release.wait(5):
                        raise TimeoutError("测试未释放归档")
                    if fail:
                        raise OSError("写盘失败")
                    replace(staged, path)

                with ThreadPoolExecutor(max_workers=1) as writer, patch.object(storage, "replace_saved_file", hold):
                    future = writer.submit(trainer.archive)
                    try:
                        notifications.get(timeout=5)
                        local.execute_one(executor)
                        self.assertTrue(writing.wait(5))
                        self.assertFalse(target.exists() or trainer.pool.entries or executor.models.cpu.history)
                        # 归档尚未发布。设备线程仍可完成真实的原生取批、CPU 前向与回填。
                        with NativePool(cfg) as pool:
                            pool.assign(0, self.game)
                            with pool.take_requests(1, wait_ms=1000, published=executor.models.published) as batch:
                                executor.bind(batch)
                                executor.infer(batch)
                                self.assertEqual(batch.desc.version, 3)
                        self.assertFalse(future.done())
                        release.set()
                        if fail:
                            with self.assertRaisesRegex(OSError, "写盘失败"):
                                future.result(timeout=5)
                        else:
                            notifications.get(timeout=5)
                            self.assertTrue(target.exists())
                            self.assertFalse(trainer.pool.entries or executor.models.cpu.history)
                            local.execute_one(executor)
                            future.result(timeout=5)
                    finally:
                        release.set()
                        if not future.done():
                            local.fail(RuntimeError("测试终止"))
                coordinator.evaluate_archives()
                expected = set() if fail else {3}
                self.assertEqual(executor.models.cpu.history, expected)
                self.assertEqual({entry["version"] for entry in trainer.pool.entries}, expected)
                self.assertEqual(coordinator.history_evaluation.enqueue.call_count, int(not fail))
                self.assertEqual(set(executor.models.snapshot()), {3} - expected)
                self.assertEqual(target.exists(), not fail)
                if not fail:
                    equal_tree(torch.load(target, weights_only=True), executor.models[3].state_dict(), exact=True)

    def test_warmup_exit_publishes_the_completed_step_even_when_game_finishes_first(self):
        from training.haojie.runtime.gpu import Executor
        from training.haojie.runtime.pipeline import Coordinator
        from training.haojie.runtime.storage import TrainingSample
        from training.tests.helpers import empty_bundle

        with tempfile.TemporaryDirectory() as directory:
            cfg = tiny_trainer_config(warmup_games=1, warmup_positions=1, publish_updates=4)
            trainer = Trainer(directory, cfg)
            trainer.stats["updates"] = trainer.published = 4
            trainer.replay.contributions["terminal"]["positions"] = 1
            control = Mock()
            coord = Coordinator(trainer, control, time.monotonic())
            self.addCleanup(coord.checkpoint_writer.shutdown)
            self.addCleanup(coord.rounds.close)
            self.addCleanup(coord.evaluation.close)
            self.addCleanup(coord.history_evaluation.close)
            trainer.remote = local = coord.local
            ex = Executor(directory, cfg, dict(trainer.initial, stats=trainer.stats, published=4, history=[]))
            # 用同一个设备队列确定性地完成每次提交，回执须由协调器主动领取。
            control.wake.side_effect = lambda: local.execute_one(ex)
            game = trainer.game()
            coord.assign(0, game)
            row = TrainingSample(empty_bundle(), [], np.array([1., 0., 0.], np.float32), 1.,
                                 np.zeros(4, np.float32), False, True, False, terminal_game=10)
            local.learn([row])
            coord.complete_learning(report=local.call("stats"))
            local.learn([row])
            self.assertEqual((trainer.stats["updates"], ex.stats["updates"]), (5, 6))
            coord.consume([dict(lane=0, game=game, steps=1, done=True, encodes=1,
                                info=dict(ply=1, winner=1, metrics=[0.] * 4))])
            self.assertFalse(trainer.warmup_active)
            self.assertEqual((trainer.published, ex.models.published), (6, 6))
            self.assertFalse(local.learning)
            self.assertEqual([v["version"] for v in trainer.pool.entries], [6])
            equal_tree(torch.load(trainer.models / "model-00000006.pt", weights_only=True),
                       ex.model.state_dict(), exact=True)
            self.assertFalse((trainer.models / "model-00000005.pt").exists())
            coord.complete_learning()
            self.assertEqual((trainer.stats["updates"], trainer.credit), (6, 0.))
            with self.assertRaisesRegex(RuntimeError, "发布回执"):
                ex.publish(5)
            self.assertEqual(ex.models.published, 6)

    def test_warmup_upgrades_simulations_archives_on_exit_and_survives_save(self):
        from concurrent.futures import Future
        from training.haojie.runtime.pipeline import Coordinator

        with tempfile.TemporaryDirectory() as directory:
            config = tiny_trainer_config(
                simulations=16, max_ply=200, publish_updates=4, warmup_games=3, warmup_positions=10
            )
            trainer = Trainer(directory, config)
            coordinator = Coordinator(trainer, Mock(), time.monotonic())
            self.addCleanup(coordinator.checkpoint_writer.shutdown)
            trainer.remote = Mock()
            self.enterContext(patch("training.haojie.runtime.trainer.write_archive"))
            trainer.remote.call.side_effect = lambda op, **kwargs: dict(version=trainer.published, model={})
            self.assertEqual(
                (trainer.simulations, trainer.game()["ply_limit"]), (4, 200)
            )
            trainer.stats.update(truncated=100, weighted_value_samples=1000, learned_terminal_positions=10)
            coordinator.advance_curriculum()
            self.assertTrue(trainer.warmup_active)
            trainer.stats.update(completed=config.warmup_games, learned_terminal_positions=0)
            trainer.credit = 5000.0
            for update, labeled in [(3, 1), (4, 1), (5, config.warmup_positions)]:
                trainer.replay.contributions["terminal"]["positions"] = labeled
                coordinator.local.pending = Future()
                coordinator.local.pending.set_result(dict(
                    stats=dict(updates=update, weighted_value_samples=labeled), samples=1,
                ))
                coordinator.complete_learning()
                if update < 5:
                    self.assertTrue(trainer.warmup_active)
                    self.assertEqual(trainer.pool.entries, [])
            self.assertEqual(trainer.credit, 0.0)
            # 在途临时版本达到上限时暂缓新发版，回落后立即补发最新更新。
            trainer.stats["updates"] = 10
            trainer.stats["live_temp_versions"] = 3
            coordinator.maybe_publish()
            self.assertEqual(trainer.published, 5)
            trainer.stats["live_temp_versions"] = 2
            coordinator.maybe_publish()
            self.assertEqual(trainer.published, 10)
            trainer.published = 5
            trainer.stats["updates"] = 5
            self.assertEqual(
                [c.kwargs["version"] for c in trainer.remote.call.call_args_list if c.args == ("publish",)],
                [4, 5, 10],
            )
            self.assertEqual([e["version"] for e in trainer.pool.entries], [5])
            self.assertEqual(
                [
                    (call.args, call.kwargs)
                    for call in coordinator.pool.control.call_args_list
                ],
                [
                    (("simulations",), {"value": 16}),
                    (("step_limit",), {"value": 96}),
                ],
            )
            self.assertEqual(
                (
                    trainer.simulations,
                    trainer.step_limit,
                    trainer.game()["ply_limit"],
                ),
                (16, 96, 200),
            )
            # 恰好落在常规发布步退出冷启动时，直接归档而不重复发布。
            aligned = Trainer(directory, config)
            aligned_coord = Coordinator(aligned, Mock(), time.monotonic())
            self.addCleanup(aligned_coord.checkpoint_writer.shutdown)
            aligned.remote = Mock()
            aligned.remote.call.return_value = dict(version=4, model={})
            aligned.stats["completed"] = config.warmup_games
            aligned.replay.contributions["terminal"]["positions"] = config.warmup_positions
            aligned_coord.local.pending = Future()
            aligned_coord.local.pending.set_result(dict(
                stats=dict(updates=4, weighted_value_samples=config.warmup_positions), samples=1,
            ))
            aligned_coord.complete_learning()
            aligned.remote.call.assert_any_call("publish", version=4)
            self.assertEqual(aligned.remote.call.call_count, 3)
            self.assertEqual([e["version"] for e in aligned.pool.entries], [4])
            frozen = tiny_snapshot()
            for active in (True, False):
                trainer.warmup_active = active
                trainer.write_checkpoint(trainer.checkpoint_snapshot({}, frozen))
                restored = Trainer(directory, config, resume=True)
                self.assertEqual(restored.curriculum(), trainer.curriculum())
            with self.assertRaisesRegex(ValueError, "架构"):
                Trainer(directory, tiny_trainer_config(width=32), resume=True)

    def test_public_search_ignores_hidden_rng_and_labels_have_full_support(self):
        with Environment(713) as env:
            # 走过强制召唤与开局，选择有真实分岔的根来核对预算和训练目标。
            for move in [
                {"type": "summon", "ultimate": False},
                {"type": "summon", "ultimate": False},
                {"type": "begin"},
            ]:
                self.assertFalse(env.call("apply", command=move).get("rejected"))
            snap = env.call("snapshot")
            self.assertFalse(
                set(env.call("observe")) & {"seed", "rng", "events", "log"}
            )

        def run(snapshot):
            with NativePool(self.config, audit=True) as pool:
                game = dict(self.game)
                rng = np.random.default_rng(13).bit_generator.state
                pool.assign(0, game, {"environment": snapshot, "rng": rng})
                return command(pool, value=None)

        a = run(snap)
        other = copy.deepcopy(snap)
        other["state"].update(seed=891, rng=9871)
        b = run(other)
        equal_tree(a["audit"], b["audit"])
        self.assertEqual(a["command"], b["command"])
        self.assertEqual(a["audit"]["visits"], 4)
        self.assertGreater(a["audit"]["boundaries"] + a["audit"]["cutoffs"], 0)
        self.assertTrue(a["sample"]["decisions"])
        for _, p, weight in a["sample"]["decisions"]:
            self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
            self.assertTrue((p > 0).all() and weight > 0)

    def test_prefetched_halving_replies_reverse_pause_and_resume_like_serial(self):
        cfg = dict(vars(self.config), max_commands=4, step_limit=1,
                   slow_search_fraction=0., deep_fraction=0.)

        def enter(pool):
            pool.assign(0, self.game)
            for _ in range(3):
                command(pool)

        def respond(batch):
            with batch:
                feedback(batch, value=.625 if batch.rows[0].context % 2 else -.375)

        def finish(pool):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if batch := pool.take_requests(1, wait_ms=5, published=17):
                    respond(batch)
                if rows := pool.take_records():
                    pool.ack_records([0])
                    self.assertEqual(len(rows), 1)
                    return rows[0]
            self.fail("未交付完整的搜索根")

        with NativePool(cfg, audit=True) as serial:
            enter(serial)
            expected = finish(serial)
        with NativePool(dict(cfg, training_batches=True), audit=True) as pool:
            enter(pool)
            respond(pool.take_requests(1, wait_ms=1000, published=17))
            # 取出两条请求后切换发布号，旧根仍使用原来的版本。
            first = pool.take_requests(1, wait_ms=1000, slot=0, published=18)
            second = pool.take_requests(1, wait_ms=1000, slot=1, published=19)
            for batch in (first, second):
                self.assertIsNotNone(batch)
                self.assertEqual((batch.desc.version, batch.desc.boundaries), (17, 1))
            self.assertNotEqual(first.rows[0].context, second.rows[0].context)
            pool.pause()
            respond(second)
            partial = pool.barrier()
            self.assertFalse(partial["ready"])
            self.assertEqual(partial["pending_requests"], 1)
            with self.assertRaisesRegex(RuntimeError, "保存边界"):
                pool.snapshot()
            respond(first)
            self.assertTrue(pool.barrier()["ready"])
            self.assertEqual(pool.status()["paired_requests"], 1)
            lane, = pool.snapshot()
            pool.resume()
            equal_tree(finish(pool), expected, exact=True)
        with NativePool(dict(cfg, training_batches=True), audit=True) as resumed:
            resumed.assign(0, lane["game"], lane)
            equal_tree(finish(resumed), expected, exact=True)

    def test_prefetched_non_boundary_reuses_first_decoded_options(self):
        from training.tests.probe_defense import public_board

        view = public_board(1, [1, 14], [
            (side, 14, x, y, {}) for side, y in [(1, 4), (2, 10)] for x in (2, 4, 6, 8)
        ], hp=260)
        results, calls = [], []
        for training in (False, True):
            cfg = dict(vars(self.config), simulations=16, deep_fraction=0., max_commands=1,
                       local_step_limit=4, training_batches=training)
            with patch.dict("os.environ", HAOJIE_PROFILE="1"), NativePool(cfg, audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=view)
                record = command(pool)
                # 混合批的实际执行尺寸可能不同，搜索根与标签必须逐项一致。
                record.pop("cost")
                results.append(record)
                status = pool.status()
                self.assertEqual(status["paired_requests"] > 0, training)
                phases = status["profile"]["workers"][0]["phases"]
                calls.append([phases[name]["calls"] for name in ("host_encode", "option_encoding")])
        equal_tree(*results, exact=True)
        self.assertEqual(*calls)

    def test_reaction_root_keeps_next_full_context_in_fast_search(self):
        from training.tests.probe_defense import public_board

        view = public_board(1, [1], [(1, "formless", 3, 3, {}), (2, 1, 3, 6, {})], hp=260)
        source, target = view["units"]
        view["pending"] = [dict(kind="hit-pull", targetId=target["id"], source=source, amount=0, owner=1)]
        results = []
        for training in (False, True):
            cfg = dict(vars(self.config), max_commands=1, step_limit=1, training_batches=training,
                       slow_search_fraction=0., deep_fraction=0.)
            with NativePool(cfg, audit=True) as pool:
                pool.assign(0, dict(self.game, endgame=True), opening=view)
                results.append(command(pool))
                self.assertEqual(pool.status()["paired_requests"], 0)
        self.assertEqual(len(results[0]["audit"]["edges"]), 2)
        self.assertEqual(results[0]["audit"]["max_decisions"], 1)
        self.assertGreater(results[0]["audit"]["max_depth"], 1)
        equal_tree(*results, exact=True)

    def test_pause_at_neural_request_recomputes_original_root(self):
        with NativePool({**vars(self.config), "step_limit": 1}, audit=True) as pool:
            pool.assign(0, self.game)
            first = command(pool)
            self.assertEqual(first["command"], {"type": "summon", "ultimate": False})
            self.assertEqual(first["audit"]["visits"], 0)
            self.assertEqual(first["audit"]["max_depth"], 0)
            self.assertEqual(first["sample"]["version"], 17)
            self.assertEqual(first["sample"]["decisions"], [])
            for _ in range(2):
                self.assertEqual(command(pool)["audit"]["visits"], 0)
            with pool.take_requests(1, wait_ms=1000,published=17) as root:
                self.assertEqual(root.desc.roots, 1)
                feedback(root)
            batch = pool.take_requests(1, wait_ms=1000)
            self.assertIsNotNone(batch)
            self.assertEqual(batch.desc.boundaries, 1)
            pool.control("simulations", value=7)
            pool.control("step_limit", value=96)
            pool.control("schedule", value=dict(slow_search_fraction=1, deep_fraction=1,
                                               critical_multiplier=1))
            pool.pause()
            with batch:
                feedback(batch)
            deadline = time.monotonic() + 5
            while not pool.barrier()["ready"] and time.monotonic() < deadline:
                time.sleep(0.001)
            lane = pool.snapshot()[0]
            self.assertEqual(lane["root_simulations"], 4)
            self.assertEqual(lane["root_depth"], 2)
            self.assertEqual(lane["root_step_limit"], 1)
            pool.resume()
            expected = command(pool)
            self.assertEqual(expected["audit"]["visits"], 4)
            self.assertEqual(expected["audit"]["max_depth"], 1)
        with NativePool(
            dict(vars(self.config), simulations=7, depth=3, step_limit=96, deep_fraction=1), audit=True
        ) as pool:
            pool.assign(0, lane["game"], lane)
            actual = command(pool)
            for _ in range(10):
                following = command(pool)
                if following["audit"]["visits"]:
                    self.assertEqual(following["audit"]["visits"], 7)
                    self.assertGreater(following["audit"]["max_depth"], 1)
                    break
            else:
                self.fail("未走到升档后的新搜索根")
        equal_tree(actual["audit"], expected["audit"])
        equal_tree(actual["sample"], expected["sample"])
        self.assertEqual(actual["command"], expected["command"])
        # 冷启动期分配的对局即使在正式池参数下也保持 4 模拟 / 1 步浅展直到自然结束。
        with NativePool(
            dict(vars(self.config), simulations=16, step_limit=96), audit=True
        ) as pool:
            pool.assign(0, dict(self.game, warmup=True))
            for _ in range(10):
                row = command(pool)
                if row["audit"]["visits"]:
                    self.assertEqual(row["audit"]["visits"], 4)
                    self.assertEqual(row["audit"]["max_depth"], 1)
                    break
            else:
                self.fail("冷启动标记局未执行浅展搜索")

    def test_mixed_roots_and_no_fast_policy(self):
        settings = dict(vars(self.config), fast_simulations=2, fast_step_limit=2, slow_search_fraction=0.5)
        with NativePool(settings, audit=True) as pool:
            pool.assign(0,self.game)
            seen = set()
            for _ in range(25):
                row = command(pool)
                s = row["sample"]
                self.assertEqual(s["slow"], row["slow"])
                self.assertEqual(s["decision"], row["audit"]["visits"] > 0)
                if s["decision"]:
                    seen.add(s["slow"])
                    self.assertEqual(row["audit"]["visits"], 4 if s["slow"] else 2)
                if not s["slow"]:
                    self.assertEqual(s["decisions"], [])
                    self.assertLessEqual(row["audit"]["max_decisions"], 2)
                    self.assertLessEqual(row["audit"]["max_depth"], 96)
            self.assertEqual(seen, {False, True})

    def test_public_endgame_pool_only_after_natural_results(self):
        with tempfile.TemporaryDirectory() as directory:
            t = Trainer(directory, tiny_trainer_config(warmup=0, endgame_fraction=1))
            with Environment(17) as env:
                public = env.call("observe")
            positions = [dict(observation=dict(public, ply=p), metrics=[2, 1, 0, 0]) for p in (1,2,2,16,17)]
            def finish(win):
                meta = dict(game=t.game(), winner=win, truncation="ply_limit",
                            recent=positions, timeline=[[18,0,0,0,0]])
                t.finish_game(dict(metadata=meta, chunks=[]))
            finish(None)
            self.assertEqual(t.endgames, [])
            finish(1)
            self.assertEqual([p["observation"]["ply"] for p in t.endgames], [2, 16])
            game = t.game()
            self.assertTrue(game["endgame"])
            self.assertFalse(game["collect_endgame"])
            finish(2)
            self.assertEqual((t.stats["full_completed"], t.stats["endgame_completed"]), (1,1))
            self.assertEqual(t.stats["completed"],2)
            frozen = tiny_snapshot()
            t.write_checkpoint(t.checkpoint_snapshot({}, frozen))
            restored = Trainer(directory, t.config, resume=True)
            self.assertEqual(restored.endgames,t.endgames)
            self.assertEqual(restored.game(),t.game())

    def test_two_waves_own_independent_buffers(self):
        cfg = Config(workers=2, games_per_worker=1, simulations=2)
        with NativePool(cfg) as pool:
            for lane in range(2):
                pool.assign(lane, dict(self.game, id=lane))
            first = pool.take_requests(1, wait_ms=1000, slot=0)
            with first:
                from training.haojie.native_pool import PackedInputs
                packer = PackedInputs(torch.device("cpu"))
                copied = packer.pack(first)[0]
                second = pool.take_requests(1, wait_ms=1000, slot=1)
                with second:
                    feedback(second)
                torch.testing.assert_close(packer.pack(first)[0], copied)
                feedback(first)

    def test_failed_wave_does_not_release_unanswered_native_requests(self):
        from training.haojie.profiling import Profile
        from training.haojie.runtime.gpu import InferenceWaves

        with NativePool(self.config) as pool:
            pool.assign(0, self.game)
            batch = pool.take_requests(1, wait_ms=1000)
            event = Mock()
            event.query.return_value = False
            event.synchronize.side_effect = RuntimeError("CUDA error: illegal memory access")
            waves = InferenceWaves(Mock(device=torch.device("cpu"), profile=Profile()), pool)
            callback = Mock()
            waves.pending[0] = event, callback, batch
            with self.assertRaisesRegex(RuntimeError, "CUDA error") as caught:
                waves.finish(0)
            callback.assert_not_called()
            self.assertFalse(getattr(caught.exception, "__notes__", ()))
            self.assertIsNone(pool.status().get("error"))
            self.assertEqual(waves.diagnostic()[0]["count"], 1)
            with self.assertRaisesRegex(RuntimeError, "已释放"):
                batch.owner()

    def test_version_switch_stays_bound_to_root(self):
        from training.haojie.evaluation import FrozenNetworks

        cfg = Config(workers=1, games_per_worker=1, device="cpu", simulations=4)
        models = [Network(tiny_config()) for _ in range(2)]
        runner = FrozenNetworks(cfg, models)
        compact = 0
        with NativePool(cfg) as pool:
            pool.assign(0, self.game)
            for step in range(5):
                version = step % 2
                while True:
                    batch = pool.take_requests(1, wait_ms=10, published=version)
                    if batch:
                        with batch:
                            self.assertEqual(batch.desc.version, step % 2)
                            if batch.desc.boundaries == batch.count:
                                compact += 1
                                with patch.object(batch, "reply", wraps=batch.reply) as reply:
                                    runner.infer(batch)
                                self.assertEqual(reply.call_args.args[0].shape, (batch.count, 4))
                            else:
                                runner.infer(batch)
                            self.assertEqual(
                                models[step % 2]._frozen_head.version, step % 2
                            )
                            version = 1 - step % 2
                    rows = pool.take_records()
                    if rows:
                        self.assertEqual(rows[0]["sample"]["version"], step % 2)
                        pool.ack_records([0])
                        break
        self.assertGreater(compact, 0)

    def test_immediate_resave_uses_next_scheduled_rate_even_before_learning(self):
        from training.haojie.runtime.gpu import Executor

        with tempfile.TemporaryDirectory() as directory:
            frozen = tiny_snapshot()
            frozen.update(stats={"updates": 300000}, published=0, history=[], weights={0: frozen["model"]})
            cfg = tiny_trainer_config(learning_rate=.0005)
            ex = Executor(directory, cfg, frozen)
            groups = ex.snapshot()["optimizer"]["adamw"]["param_groups"]
            self.assertEqual([g["lr"] for g in groups], [cfg.learning_rate / 10] * 2)

    def test_frozen_slot_oom_keeps_eager_available(self):
        from training.haojie.profiling import GraphStats
        from training.haojie.runtime.gpu import Executor

        with tempfile.TemporaryDirectory() as directory:
            ex = Executor(directory, tiny_trainer_config(), dict(
                model=None, optimizer=None, torch_rng=None, stats={},
                published=1, history=[], weights={},
            ))
            self.assertIsNone(ex.state_graphs)
            ex.state_graphs = SimpleNamespace(model=ex.model, stats=GraphStats())
            with patch("training.haojie.runtime.compute.StateGraphs", side_effect=torch.cuda.OutOfMemoryError) as create:
                for version in (2, 3):
                    self.assertIsNone(ex.bind_frozen_graphs(version, ex.model))
            create.assert_called_once()
            self.assertEqual(ex.report()["cuda_graphs"]["state"]["fallback"], {"frozen_oom": 2})

    def test_cpu_graph_routing_preserves_bound_heads_during_eager_fallback(self):
        from training.haojie.model import collate_states
        from training.haojie.runtime.gpu import Executor
        from training.tests.helpers import empty_bundle

        cfg = tiny_trainer_config(inference_model_limit=1)
        initial = Network(tiny_config(expansion=4)).state_dict()
        initial["projection.bias"].fill_(3)
        old = {**initial, "projection.bias": torch.ones_like(initial["projection.bias"])}
        with tempfile.TemporaryDirectory() as directory:
            ex = Executor(directory, cfg, dict(
                model=initial, optimizer=None, torch_rng=None, stats={},
                published=3, history=[1], weights={1: old},
            ))
            ex.bind(SimpleNamespace(desc=SimpleNamespace(roots=1, version=3), count=1,
                                    rows=[SimpleNamespace(lane=0, game=1, step=0)]))
            # 模拟图桶尚未预热。核实两槽实际收到的权重，随后用真实 CPU Eager 完成推理。
            changes = []
            ex.graphs_enabled = True
            ex.bucket_version = 3
            ex.state_graphs = Mock(model=ex.model)
            ex.frozen_graphs = Mock(model=ex.model)
            for label, graph in (("published", ex.state_graphs), ("frozen", ex.frozen_graphs)):
                graph.evaluate.return_value = None
                graph.publish.side_effect = lambda model, name=label: changes.append(
                    (name, model.projection.bias[0].item()))
            ex.packed_inputs = Mock()
            ex.packed_inputs.pack.return_value = collate_states([empty_bundle(8)], ex.device)
            for versions in ((3, 1), (4, 3), (4, 4)):
                replies = []
                for slot, version in enumerate(versions):
                    if version == 1:
                        with torch.no_grad():
                            ex.model.projection.bias.fill_(4)
                        ex.stats["updates"] = 4
                        ex.publish(4)
                    desc = SimpleNamespace(version=version, n=8, m=0, graph_b=4, graph_n=8, graph_m=0,
                                           entities=8, records=0, pairs=64, boundaries=0)
                    batch = SimpleNamespace(count=1, slot=slot, desc=desc, reply=Mock())
                    _, finish = ex.infer(batch, asynchronous=True)
                    replies.append((batch, finish))
                for batch, finish in reversed(replies):
                    finish()
                    _, head, padded = batch.reply.call_args.args
                    self.assertEqual(head.version, batch.desc.version)
                    self.assertFalse(padded)
            self.assertEqual(changes, [("frozen", 1), ("published", 4), ("frozen", 3)])

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证双槽冻结权重切换")
    def test_frozen_graph_switch_across_waves_and_publish(self):
        from training.haojie.model import collate_states
        from training.haojie.runtime.gpu import Executor
        from training.tests.helpers import empty_bundle

        # 设备上只留一个槽，强迫异步回复未消费时切换旧归档、当前版和新发布版。
        cfg = tiny_trainer_config(device="cuda", width=32, inference_batch=4, inference_model_limit=1)
        old = Network(tiny_config(32, expansion=4)).state_dict()
        from training.tests.helpers import legacy_inputs
        old = legacy_inputs(old)
        new = Network(tiny_config(32, expansion=4)).state_dict()
        new["local_policy.spatial"].fill_(0.2)
        with tempfile.TemporaryDirectory() as directory:
            ex = Executor(directory, cfg, dict(
                model=None, optimizer=None, torch_rng=None, cuda_rng=None, stats={},
                published=3, history=[1, 2],
                weights={1: old, 2: new},
            ))
            if ex.state_graphs is None:
                self.skipTest("已禁用 CUDA Graph")
            tensors = collate_states([empty_bundle(8)], ex.device)
            ex.packed_inputs = Mock()
            ex.packed_inputs.pack.return_value = tensors
            ex.outputs = [None, None]
            # 两个异步回复在版本切换后消费。发布前的根仍要用旧权重完成。
            ex.models.bindings[0] = 3
            singles = {}
            for versions in ((1, 2), (2, 1), (3, 3), (3, 4)):
                replies = []
                for slot, version in enumerate(versions):
                    model = ex.models[version]
                    if version in (1, 2):
                        self.assertEqual(bool(model.local_policy.spatial.count_nonzero()), version == 2)
                    with torch.inference_mode():
                        (z, h), v, wdl = model.evaluate(*tensors)
                        ref = torch.cat((v[:, None], wdl, z.flatten(1), h.flatten(1)), 1)
                        singles[version] = ref
                    desc = SimpleNamespace(
                        version=version, n=8, m=0, graph_b=4, graph_n=8, graph_m=0,
                        entities=8, records=0, pairs=64, boundaries=0,
                    )
                    batch = SimpleNamespace(count=1, slot=slot, desc=desc, reply=Mock())
                    event, finish = ex.infer(batch, asynchronous=True)
                    replies.append((event, finish, batch, ref, model._frozen_head))
                if versions == (3, 3):
                    with torch.no_grad():
                        ex.model.projection.bias.add_(1)
                    ex.stats["updates"] = 4
                    ex.publish(4)
                for event, finish, batch, ref, original in replies:
                    event.synchronize()
                    finish()
                    values, head, padded = batch.reply.call_args.args
                    self.assertIs(head, original)
                    self.assertEqual(head.version, batch.desc.version)
                    self.assertEqual(padded, (versions == (3, 3) and batch.slot == 1) or head.version == 4)
                    tol = 0.01 if padded else 0
                    np.testing.assert_allclose(values, ref.cpu().numpy(), atol=tol, rtol=tol)
            stats = ex.report()["cuda_graphs"]
            self.assertEqual(stats["state"]["batches"], 8)
            self.assertEqual(stats["frozen"]["batches"], 5)
            self.assertEqual(stats["frozen"]["switches"], 4)
            self.assertEqual(stats["frozen"]["reuse"], 3)
            self.assertEqual(ex.models.cache["builds"], 1)
            self.assertGreater(ex.models.cache["evictions"], 3)
            self.assertEqual(ex.frozen_graphs.max_graphs, 192)
            self.assertEqual(list(ex.frozen_graphs.buckets), [(1, 8, 0)])
            # 冻结大批独立预热，不能覆盖主槽。两波都提交完再反序回填。
            first = ex.frozen_graphs
            big = collate_states([empty_bundle(8)] * 4, ex.device)
            ex.packed_inputs.pack.return_value = big
            for versions in ((2, 4), (1, 2), (4, 1)):
                replies = []
                for slot, version in enumerate(versions):
                    model = ex.models[version]
                    with torch.inference_mode():
                        (z, h), v, wdl = model.evaluate(*big)
                        ref = torch.cat((v[:, None], wdl, z.flatten(1), h.flatten(1)), 1)
                    desc = SimpleNamespace(
                        version=version, n=8, m=0, graph_b=4, graph_n=8, graph_m=0,
                        entities=32, records=0, pairs=256, boundaries=0,
                    )
                    # 同一冻结桶先用纯价值预热，再回放完整与纯价值两类请求。
                    compact = version == 2
                    if compact:
                        desc.boundaries = 4
                        ref = ref[:, :4]
                    batch = SimpleNamespace(count=4, slot=slot, desc=desc, reply=Mock(), values_only=compact)
                    event, finish = ex.infer(batch, asynchronous=True)
                    replies.append((event, finish, batch, ref, model._frozen_head))
                for event, finish, batch, ref, original in reversed(replies):
                    event.synchronize()
                    finish()
                    values, head, padded = batch.reply.call_args.args
                    self.assertEqual(padded, versions != (2, 4) or batch.slot == 1)
                    self.assertIs(head, original)
                    self.assertEqual(head.version, batch.desc.version)
                    np.testing.assert_array_equal(values, ref.cpu().numpy())
            self.assertEqual(ex.models.published, 4)
            self.assertEqual(ex.bucket_version, 4)
            self.assertEqual(ex.bucket_switches, 1)
            self.assertEqual(ex.report()["inference_mix"], {
                "published": {"batches": 5, "requests": 11},
                "frozen_small": {"batches": 5, "requests": 5},
                "frozen_large": {"batches": 4, "requests": 16},
            })
            self.assertEqual(ex.state_graphs.captures, 1)
            self.assertEqual(ex.frozen_version, 1)
            self.assertIs(ex.bind_frozen_graphs(1, ex.models[1]), first)
            self.assertEqual(ex.frozen_switches, 8)
            self.assertEqual(ex.report()["cuda_graphs"]["frozen"]["batches"], 9)

            # 混合批的根表先写新根，版本与输出始终用矩阵行号。单驻留槽迫使同批内换权。
            replies = []
            for slot, order in enumerate(((1, 1, 2, 2), (2, 2, 1, 1))):
                desc = SimpleNamespace(version=-2, roots=2, n=8, m=0, graph_b=4, graph_n=8,
                                       graph_m=0, entities=32, records=0, pairs=256, boundaries=0)
                rows = [SimpleNamespace(index=i, lane=i, game=i) for i in (1, 3, 0, 2)]
                batch = SimpleNamespace(count=4, slot=slot, desc=desc, versions=order, rows=rows, reply=Mock())
                ex.bind(batch)
                self.assertEqual([ex.models.bindings[i] for i in (1, 3)], [order[1], order[3]])
                event, finish = ex.infer(batch, asynchronous=True)
                replies.append((event, finish, batch))
            for event, finish, batch in reversed(replies):
                event.synchronize()
                finish()
                values, heads, padded = batch.reply.call_args.args
                self.assertEqual(tuple(h.version for h in heads), batch.versions)
                self.assertEqual(padded, batch.slot == 1)
                ref = torch.cat([singles[v] for v in batch.versions])
                np.testing.assert_array_equal(values, ref.cpu().numpy())
            self.assertEqual(ex.report()["cuda_graphs"]["mixed"]["batches"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证学习流交接")
    def test_learning_overlaps_frozen_inference_but_holds_publish_and_snapshot(self):
        local, waves = Local(Mock()), Mock()
        self.addCleanup(local.close)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        owner = threading.get_ident()
        executor = Mock(device=torch.device("cuda"), capture_guard=threading.Lock())

        def update(batch):
            self.assertNotEqual(threading.get_ident(), owner)
            self.assertEqual(torch.cuda.current_stream(), local.learn_stream)
            self.assertTrue(executor.capture_guard.locked())
            self.assertEqual(batch, [42])
            entered.set()
            self.assertTrue(release.wait(5))

        executor.update.side_effect = update
        local.learn([42])
        local.execute_one(executor, waves)
        self.assertTrue(entered.wait(5))
        publish = local.submit("publish", version=7)
        save = local.submit("snapshot")
        local.execute_one(executor, waves)
        self.assertFalse(local.pending.done() or publish.done() or save.done())
        waves.drain.assert_not_called()
        release.set()
        local.updating[0].result(timeout=5)
        local.execute_one(executor, waves)
        self.assertEqual(local.collect()["samples"], 1)
        self.assertEqual(local.progress.updates, 1)
        local.execute_one(executor, waves)
        self.assertTrue(publish.done())
        executor.publish.assert_called_once_with(7)
        self.assertFalse(save.done())
        local.execute_one(executor, waves)
        self.assertTrue(save.done())
        waves.drain.assert_called_once()
        self.assertIs(save.result(), executor.snapshot.return_value)

        failure = FloatingPointError("学习失败")
        executor.update.side_effect = failure
        local.learn([42])
        local.execute_one(executor, waves)
        self.assertIs(local.updating[0].exception(timeout=5), failure)
        with self.assertRaises(FloatingPointError) as raised:
            local.execute_one(executor, waves)
        self.assertIs(raised.exception, failure)
        self.assertIs(local.pending.exception(timeout=1), failure)
        self.assertEqual(local.progress.updates, 1)

    def test_first_failure_survives_cancellation_and_wakes_device_waiters(self):
        from concurrent.futures import Future
        from training.haojie.runtime import pipeline
        from training.haojie.runtime.memory_guard import Progress

        illegal = "CUDA error: an illegal memory access was encountered"
        for case, message, fast_exit in (
            ("coordinator", "原生搜索已取消", False),
            ("device", illegal, True),
            ("both", illegal, True),
            ("short", "CUDA error: illegal memory access", True),
            ("timeout", "CUDA error: the launch timed out", False),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                trainer = Trainer(directory, tiny_trainer_config())
                trainer.memory_guard = SimpleNamespace(progress=Progress(), failed=threading.Event())
                entered, cancelled = threading.Event(), threading.Event()
                pending = Future()
                queued = []
                storage_error = OSError("保存失败")
                device_error = RuntimeError(message)
                first = device_error if case == "device" else storage_error

                def fill(coordinator, lane):
                    # 一个学习批正在设备上执行，另一个请求仍在队列。
                    coordinator.progress.cuda = 1
                    coordinator.local.updating = (None, pending, 1)
                    queued.append(coordinator.local.submit("stats"))
                    if case == "device":
                        entered.set()
                        pending.result(timeout=3)
                    else:
                        self.assertTrue(entered.wait(3))
                        raise storage_error

                def step(wait_ms):
                    if case == "device":
                        self.assertTrue(entered.wait(3))
                    else:
                        entered.set()
                        self.assertTrue(cancelled.wait(3))
                    raise device_error

                pool = Mock()
                pool.control.side_effect = lambda op: cancelled.set() if op == "cancel" else None
                executor = Mock(state_graphs=None, profile=pipeline.Profile())
                executor.model.description.return_value = {"parameters": 0}
                waves = Mock(step=step)
                waves.diagnostic.return_value = []
                trace = Mock()
                if case == "device":
                    trace.close.side_effect = OSError("跟踪写入失败")
                with (
                    patch.object(pipeline, "Executor", return_value=executor),
                    patch.object(pipeline, "NativePool", return_value=pool),
                    patch.object(pipeline, "InferenceWaves", return_value=waves),
                    patch.object(pipeline, "TraceWindow", return_value=trace),
                    patch.object(pipeline.Coordinator, "fill", fill),
                    patch("sys.stdout", new_callable=io.StringIO),
                    self.assertRaises((OSError, RuntimeError)) as caught,
                ):
                    trainer.run()
                # 另一次独立的 CUDA 非法访存须传至命令行的专用退出路径。
                self.assertIs(caught.exception, device_error if fast_exit else first)
                if fast_exit and first is not device_error:
                    self.assertIs(caught.exception.__cause__, first)
                self.assertIs(pending.exception(timeout=1), first)
                self.assertIs(queued[0].exception(timeout=1), first)
                report = json.loads((Path(directory) / "failed-native.json").read_text(encoding="utf-8"))
                self.assertEqual(report["error"], repr(first))
                self.assertEqual(report["failure_kind"], "cuda" if case == "device" else "fatal")
                self.assertEqual(bool(trainer.memory_guard.progress.cuda_error), case == "device")
                pool.close.assert_called_once()

    def test_cleanup_reports_first_error_and_finishes_remaining_steps(self):
        import signal
        from concurrent.futures import Future
        from training.haojie.runtime import pipeline

        previous = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        for stage in range(3):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                trainer = Trainer(directory, tiny_trainer_config())
                trainer.stop_requested = True
                writer, pool, trace = Mock(), Mock(), Mock()
                closing = [writer.shutdown, pool.close, trace.close]
                for close in closing[stage:]:
                    close.side_effect = OSError("收尾失败")
                executor = Mock(state_graphs=None, profile=pipeline.Profile())
                executor.model.description.return_value = {"parameters": 0}
                finished = Future()

                def step(wait_ms):
                    # 写盘线程关闭出错时也要通知主线程。用限时等待防止回归时测试挂死。
                    self.assertTrue(finished.result(timeout=3).wait(3))

                with (
                    patch.object(pipeline, "ThreadPoolExecutor", return_value=writer),
                    patch.object(pipeline, "Executor", return_value=executor),
                    patch.object(pipeline, "NativePool", return_value=pool),
                    patch.object(pipeline, "InferenceWaves", return_value=Mock(step=step)),
                    patch.object(pipeline, "TraceWindow", return_value=trace),
                    patch.object(pipeline.Coordinator, "fill", lambda c, _: finished.set_result(c.finished)),
                    patch.object(pipeline.Coordinator, "save"),
                    patch("sys.stdout", new_callable=io.StringIO),
                    self.assertRaises(OSError) as caught,
                ):
                    trainer.run()
                self.assertIs(caught.exception, closing[stage].side_effect)
                for close in closing:
                    close.assert_called_once()
                self.assertTrue(finished.result().is_set())
                self.assertFalse(hasattr(trainer, "remote"))
                self.assertIs(signal.getsignal(signal.SIGINT), previous)

    def test_gpu_failure_records_original_error_without_checkpoint(self):
        from training.haojie.runtime.gpu import Executor

        detail = "CUDA error: an illegal memory access was encountered"
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(directory, tiny_trainer_config(seconds=5))
            trainer.memory_guard = SimpleNamespace(failed=threading.Event(), monitor=Mock())
            with patch.object(Executor, "infer", side_effect=RuntimeError(detail)):
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    trainer.run()
            root = Path(directory)
            status = json.loads((root / "status.json").read_text(encoding="utf-8"))
            report = json.loads((root / "failed-native.json").read_text(encoding="utf-8"))
            self.assertEqual(status["error"], detail)
            self.assertTrue(trainer.memory_guard.failed.is_set())
            self.assertIn(detail, report["traceback"])
            self.assertEqual(report["gpu"]["batches"][0]["count"], 1)
            self.assertGreater(report["memory"]["rss"], 0)
            self.assertFalse((root / "checkpoint.pt").exists())

    def test_collection_continues_during_checkpoint_write_and_stop_saves_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            config = tiny_trainer_config(save_seconds=0.1, seconds=15)
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(tiny_config()).state_dict(),
            )
            writing, release = threading.Event(), threading.Event()
            progress = []
            writes = []
            original = trainer.write_checkpoint

            def slow_write(payload):
                writes.append(payload["stats"]["commands"])
                if len(writes) == 1:
                    writing.set()
                    if not release.wait(15):
                        raise TimeoutError("测试没有释放检查点写入")
                return original(payload)

            def observe_progress():
                try:
                    if writing.wait(10):
                        before = trainer.stats["commands"]
                        deadline = time.monotonic() + 8
                        while (
                            trainer.stats["commands"] < before + 8
                            and time.monotonic() < deadline
                        ):
                            time.sleep(0.01)
                        progress.extend([before, trainer.stats["commands"]])
                finally:
                    trainer.stop_requested = True
                    release.set()

            observer = threading.Thread(target=observe_progress)
            observer.start()
            try:
                with patch.object(trainer, "write_checkpoint", side_effect=slow_write):
                    trainer.run()
            finally:
                release.set()
                observer.join()
            self.assertEqual(len(progress), 2)
            self.assertGreaterEqual(progress[1] - progress[0], 8)
            self.assertEqual(len(writes), 2)
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], trainer.stats["commands"])
            self.assertGreater(writes[1], writes[0])

    def test_background_checkpoint_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="训练-") as directory:
            config = tiny_trainer_config(save_seconds=0.1, seconds=10)
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(tiny_config()).state_dict(),
            )
            path = Path(directory) / "checkpoint.pt"
            config.updates = 1
            trainer.run()
            original = torch.load(path, weights_only=False)["stats"]["commands"]
            config.updates = 0
            trainer = Trainer(directory, config, resume=True)
            # Windows 非 UTF-8 终端也要完整输出中文路径和错误，不能中断故障落盘。
            with (
                io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as output,
                patch("sys.stdout", output),
                patch.object(
                    trainer, "write_checkpoint", side_effect=OSError("保存失败")
                ),
            ):
                with self.assertRaisesRegex(OSError, "保存失败"):
                    trainer.run()
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["stats"]["commands"], original)
            self.assertTrue((Path(directory) / "failed-native.json").is_file())
