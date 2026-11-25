"""验收分层概率、图复用、原生 BF16、真实/软目标边界和阶段恢复。"""

import tempfile
import copy
import json
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch

from training.haojie.native import Environment
from training.haojie.native_pool import Request, search_values
from training.haojie.model import ModelConfig, Network, collate_states, collate_options
from training.haojie.evaluation import load as load_evaluation_model
from training.haojie.opponents import Opponents
from training.haojie.runtime.storage import GameBuffer, Replay
from training.haojie.runtime.config import Config
from training.haojie.runtime.trainer import Trainer
from training.haojie.runtime.targets import Calibration
from training.haojie.runtime.targets import finish_trajectory
from training.haojie.runtime.optimizer import CompensatedAdamW


def bundle(n=3):
    return (
        np.zeros((n, 128), np.float32),
        np.zeros((0, 128), np.float32),
        np.zeros(0, np.float32),
        np.zeros((n, n, 8), np.float32),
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

    def test_bf16_geometry_and_shared_encoder(self):
        net = Network()
        self.assertEqual(
            (net.config.width, net.description()["parameters"]), (384, 12_137_734)
        )
        s, r, o, g = bundle(3)
        s[1, 0] = 2
        s[1, 12] = 0.2
        s[2, 0] = 1
        s[2, 12] = 0.4
        r = np.zeros((2, 128), np.float32)
        r[:, 0] = 5
        r[:, 12] = [0.2, 0.3]
        o = np.array([1, 1], np.float32)
        g[0, 1, 0] = 0.5
        g[1, 2, 4] = 1
        b = (s, r, o, g)
        options = np.zeros((2, 704), np.float32)
        options[:, 1] = 1
        options[:, 2] = 2
        calls = []
        hook = net.blocks[0].register_forward_hook(lambda *args: calls.append(1))
        x, value, aux = net.encode(*collate_states([b], "cpu"))
        logits = net.decode(x, *collate_options([options], "cpu"))
        net.decode(x, *collate_options([options[:1]], "cpu"))
        self.assertEqual(len(calls), 1)
        hook.remove()
        loss = (
            -logits.log_softmax(-1)[0, 0] + value.square().mean() + aux.square().mean()
        )
        loss.backward()
        self.assertGreater(float(net.relations.weight.grad.abs().sum()), 0)
        self.assertGreater(float(net.records[0].weight.grad.abs().sum()), 0)
        self.assertTrue(
            all(
                p.dtype == torch.bfloat16
                and (
                    p.grad is None
                    or p.grad.dtype == torch.bfloat16
                    and torch.isfinite(p.grad).all()
                )
                for p in net.parameters()
            )
        )
        options[0, [1, 2, 42]] = [257, 299, 259]
        self.assertEqual(
            collate_options([options], "cpu")[2][0, 0].tolist(), [257, 299, 259]
        )

    def test_relative_scores_survive_bf16_common_offset_and_weights_roundtrip(self):
        torch.manual_seed(9)
        model = Network(ModelConfig(width=32))
        with torch.no_grad():
            model.policy[-1].bias.fill_(8192)
        options = np.zeros((3, 704), np.float32)
        options[:, 32:40] = np.arange(3)[:, None] * 10
        context = model.encode(*collate_states([bundle()], "cpu"))[0]
        args = collate_options([options], "cpu")
        self.assertEqual(model.decode(context, *args).unique().numel(), 1)
        model.enable_relative_policy()
        relative = model.decode(context, *args)
        self.assertEqual(float(relative[0, 0].detach()), 0.0)
        self.assertGreater(relative.unique().numel(), 1)
        restored = Network.from_weights(model.state_dict(), "cpu")
        self.assertTrue(torch.equal(restored.decode(context, *args), relative))

    def test_compensated_adamw_decay_and_exact_next_update_after_resume(self):
        p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        opt = CompensatedAdamW([p], 0.00006, 0)
        opt.state[p]["exp_avg_sq"].fill_(1)
        p.grad = torch.zeros_like(p)
        for _ in range(1000):
            opt.step()
        self.assertAlmostEqual(
            float(opt.state[p]["exp_avg_sq"]), 0.999**1000, delta=0.005
        )
        other = torch.nn.Parameter(p.detach().clone())
        restored = CompensatedAdamW([other], 0.00006, 0)
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        for _ in range(150):
            p.grad = torch.ones_like(p)
            other.grad = p.grad.clone()
            opt.step()
            restored.step()
        self.assertLess(float(p.detach()), 1.0)
        self.assertTrue(torch.equal(p, other))
        for key, value in opt.state[p].items():
            self.assertEqual(
                value.dtype, torch.int64 if key == "step" else torch.bfloat16
            )
            self.assertTrue(torch.equal(value, restored.state[other][key]))

    def test_comparison_value_only_and_game_holdout_stay_separate(self):
        rng = np.random.default_rng(10)
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(
                directory,
                Config(device="cpu", recipe="comparison", warmup_games=5),
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            games = [trainer.game() for _ in range(5)]
            self.assertTrue(games[-1]["holdout"])
            self.assertTrue(all(not g.get("holdout") for g in games[:-1]))
            decisions = [
                (np.zeros((2, 704), np.float32), np.array([0.4, 0.6], np.float32), 1.0)
            ]
            for game in (games[-1], games[0]):
                writer = GameBuffer(game, comparison=True)
                writer.sample(bundle(), decisions, 1, 1, 0)
                writer.transition(
                    dict(ply=1, winner=2, metrics=[0.0] * 4), {"type": "end"}
                )
                data = writer.flush()
                trainer.event({"type": "data", "data": data})
            self.assertEqual(len(trainer.replay.games), 1)
            self.assertEqual(
                trainer.replay.games[0]["metadata"]["game"]["id"], games[0]["id"]
            )
            self.assertTrue(
                all(
                    r[3] == 1 and not r[6] and r[9]
                    for r in trainer.replay.batch(
                        8, rng, comparison=True, demo_values=True
                    )
                )
            )
            self.assertTrue(
                all(r[3] == 0 for r in trainer.replay.batch(8, rng, comparison=True))
            )
            replay = Replay()
            writer = GameBuffer({"id": 20, "opponent": "self"}, comparison=True)
            writer.sample(bundle(), [], 1, 1, 9, keep_value=True)
            writer.transition(
                dict(ply=1, winner=None, metrics=[0.0] * 4), {"type": "end"}
            )
            replay.add(writer.flush())
            self.assertEqual(replay.batch(4, rng, comparison=True), [])
            writer.transition(dict(ply=2, winner=1, metrics=[0.0] * 4), {"type": "end"})
            self.assertTrue(
                all(
                    not r[1] and r[2:4] == (1.0, 1.0)
                    for r in replay.batch(4, rng, comparison=True)
                )
            )

    def test_resumable_outcome_anchor_uses_actual_winner_and_new_course_seed(self):
        with tempfile.TemporaryDirectory() as directory, Environment(73) as env:
            trainer = Trainer(
                directory,
                Config(device="cpu", recipe="comparison", warmup_games=0, batch=4),
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            position = env.call("snapshot")
            public = env.call("observe")
            trainer.starts["6/64"] = dict(environment=position, metrics=[0.0] * 4)
            game = dict(id=27, seed=995, learner=1, opponent="self", start_id="6/64")
            child = trainer.start_snapshot(game)["environment"]
            self.assertEqual(position["state"]["seed"], 73)
            self.assertEqual(
                (child["state"]["seed"], child["state"]["rng"]), (995, 995)
            )
            env.call("restore", snapshot=child)
            self.assertEqual(env.call("observe"), public)
            actor = env.call("info")["actor"]
            meta = dict(last_value_position=child)
            trainer.event(
                dict(
                    type="done", game={**game, "holdout": True}, winner=actor, data=meta
                )
            )
            self.assertFalse(trainer.outcome_anchors)
            trainer.event(dict(type="done", game=game, winner=actor, data=meta))
            trainer.checkpoint({})
            restored = Trainer(directory, trainer.config, resume=True)
            writer = GameBuffer(game, comparison=True)
            opt = np.zeros((2, 704), np.float32)
            writer.sample(
                bundle(), [(opt, np.array([0.5, 0.5], np.float32), 1.0)], actor, 1, 0
            )
            restored.replay.add(writer.flush())
            sample = restored.training_batch()[-1]
            self.assertEqual(
                (sample[1], sample[2], sample[3], sample[6], sample[9]),
                ([], 1.0, 1 / 8, True, False),
            )
            with Environment(91) as opening:
                commands = []
                for _ in range(64):
                    command = opening.call("teacher-next", difficulty="easy")["command"]
                    self.assertFalse(
                        opening.call("apply", command=command).get("rejected")
                    )
                    commands.append(command)
                expected = opening.call("snapshot")
            # 模拟旧恢复点中已走过前缀的长局。重建只需前 64 步，后续棋谱不参与补录。
            restored.remember_outcome(
                "self/9",
                dict(id=9, seed=91, opponent="self"),
                dict(commands=commands + [None] * 256, last_value_position=expected),
                1,
            )
            self.assertEqual(restored.outcome_anchors["self/9"]["prefixes"], [expected])

    def test_game_value_prior_sign_and_weight_roundtrip(self):
        model = Network(ModelConfig(width=32), relative_policy=True)
        before = model.policy[2].weight.detach().clone()
        model.enable_per_game_value()
        s, r, o, g = bundle(4)
        s[1, :3] = [1, 0, 1]
        s[2, :3] = [1, 0, -1]
        s[3, :3] = [2, 0, 1]
        s[1, 12] = np.log1p(300) / 8
        s[2, 12] = np.log1p(150) / 8
        tensors = collate_states([(s, r, o, g)], "cpu")
        expected = np.tanh((150 / 300 + 1 / 32) / 2)
        value = model.encode(*tensors)[1]
        self.assertAlmostEqual(value.item(), expected, delta=0.015)
        self.assertTrue(torch.equal(before, model.policy[2].weight))
        restored = Network.from_weights(model.state_dict(), "cpu")
        self.assertTrue(torch.equal(value, restored.encode(*tensors)[1]))
        s[:, 2] *= -1
        self.assertAlmostEqual(
            model.encode(*collate_states([(s, r, o, g)], "cpu"))[1].item(),
            -value.item(),
            places=4,
        )

    def test_board_value_is_independent_of_policy_updates_and_loads_for_play(self):
        model = Network(ModelConfig(width=32), relative_policy=True)
        model.enable_board_value()
        s, r, o, g = bundle(5)
        s[1:3, 0] = 1
        s[1:3, 2] = [1, -1]
        s[1:3, 8] = [1, 2]
        s[3:, 0] = 2
        s[3:, 2] = [1, -1]
        s[3:, 48] = np.log1p(50) / 8
        g[3, 2, 2], g[4, 1, 2] = 1 / 22, 12 / 22
        with torch.no_grad():
            model.board_value.weight[0, 6] = 1
        tensors = collate_states([(s, r, o, g)], "cpu")
        value = model.encode(*tensors)[1]
        self.assertGreater(value.item(), 0.4)
        self.assertTrue(torch.equal(value, model.leaf_value([(s, r, o, g)], "cpu")))
        value.sum().backward()
        self.assertEqual(model.board_value.weight.grad.dtype, torch.bfloat16)
        self.assertIsNone(model.state.weight.grad)
        with torch.no_grad():
            model.state.weight.fill_(8)
            model.norm.bias.fill_(3)
        frozen = Network.from_weights(model.state_dict(), "cpu")
        self.assertTrue(torch.equal(frozen.encode(*tensors)[1], value))
        # 反应来源是快照，几何接近敌方基地也不再算一份在场威胁。
        s[3, 4] = 5
        self.assertLess(
            frozen.encode(*collate_states([(s, r, o, g)], "cpu"))[1].item(), 0
        )

    def test_frozen_material_projection_scores_public_kinds_and_roundtrips(self):
        model = Network(ModelConfig(width=32), relative_policy=True)
        projection = torch.zeros(6, 136, dtype=torch.bfloat16)
        projection[0, 8 + 3], projection[0, 8 + 4] = 1, -1
        model.enable_material_value(projection)
        with torch.no_grad():
            model.board_value.weight[0, 2] = 1
        s, r, o, g = bundle(5)
        s[1:3, 0] = 1
        s[1:3, 2] = [1, -1]
        s[1:3, 8] = [1, 2]
        s[3:, 0] = 2
        s[3:, 1] = [3, 4]
        s[3:, 2] = [1, -1]
        before = model.encode(*collate_states([(s, r, o, g)], "cpu"))[1]
        items = [(s, r, o, g), bundle(8)]
        self.assertTrue(
            torch.equal(
                model.encode(*collate_states(items, "cpu"))[1],
                model.leaf_value(items, "cpu"),
            )
        )
        self.assertAlmostEqual(before.item(), np.tanh(1.0), delta=0.004)
        before.sum().backward()
        self.assertFalse(model.material_value_projection.requires_grad)
        self.assertIsNone(model.state.weight.grad)
        self.assertGreater(model.board_value.weight.grad.abs().sum().item(), 0)
        restored = Network.from_weights(model.state_dict(), "cpu")
        self.assertTrue(
            torch.equal(
                before, restored.encode(*collate_states([(s, r, o, g)], "cpu"))[1]
            )
        )
        s[3:, 1] = [4, 3]
        self.assertEqual(
            restored.encode(*collate_states([(s, r, o, g)], "cpu"))[1].item(),
            -before.item(),
        )

    def test_real_return_moves_sampled_policy_in_opposite_directions(self):
        torch.manual_seed(124)
        parent = Network(ModelConfig(width=32), relative_policy=True)
        parent.enable_board_value()
        state = bundle()
        options = np.zeros((2, 704), np.float32)
        options[1, 48:64] = 1
        inputs = collate_states([state], "cpu")
        actions = collate_options([options], "cpu")

        def probability(model):
            with torch.no_grad():
                logits = model.decode(model.encode(*inputs)[0], *actions)
                return 0.75 * float(logits.float().softmax(-1)[0, 1]) + 0.125

        old = probability(parent)
        for reward in (-1.0, 1.0):
            with tempfile.TemporaryDirectory() as directory:
                cfg = Config(
                    device="cpu",
                    recipe="comparison",
                    warmup_games=0,
                    value_game_budget=8,
                    freeze_board_value=1,
                    trajectory_fraction=0.5,
                    learning_rate=0.002,
                )
                trainer = Trainer(directory, cfg, initial_weights=parent.state_dict())
                row = (
                    state,
                    [(options, np.array([0.0, 1.0], np.float32), 1.0)],
                    0.0,
                    0.0,
                    np.zeros(4, np.float32),
                    False,
                    False,
                    False,
                    False,
                    False,
                    "opening",
                    (np.log(old), reward, 0.25),
                )
                trainer.update([row])
                self.assertGreater((probability(trainer.model) - old) * reward, 0)
                self.assertTrue(
                    torch.equal(
                        trainer.model.board_value.weight, parent.board_value.weight
                    )
                )
                self.assertEqual(trainer.stats["trained_trajectory_positions"], 1)

    def test_terminal_policy_draws_by_finished_game_and_never_settles_unknowns(self):
        replay = Replay()
        options = np.zeros((2, 704), np.float32)
        decision = [(options, np.array([1.0, 0.0], np.float32), 1.0)]
        for game_id in range(16):
            game = dict(id=game_id, seed=game_id + 1, opponent="self", holdout=False)
            writer = GameBuffer(game, comparison=True)
            if game_id < 8:
                writer.sample(bundle(), decision, 1, 1, 0, feedback=(-0.7, 1.0, 0.25))
                writer.metadata["winner"] = 1
            else:
                writer.sample(bundle(), decision, 2, 1, 0)
                writer.data["trajectory_steps"] = [(0, {})]
                self.assertEqual(finish_trajectory(writer, None), 0)
                self.assertNotIn("terminal_policy", writer.data)
            replay.add(writer.flush())
        rows = replay.batch(
            16,
            np.random.default_rng(625),
            policy_only=True,
            comparison=True,
            trajectory=True,
        )
        self.assertGreaterEqual(sum(len(row) > 11 for row in rows), 8)
        self.assertTrue(all(row[5] is False for row in rows))

    def test_board_value_optimizer_only_steps_with_a_real_label(self):
        with tempfile.TemporaryDirectory() as directory, Environment(9) as env:
            model = Network(ModelConfig(width=32), relative_policy=True)
            model.enable_board_value()
            cfg = Config(
                recipe="comparison", device="cpu", warmup_games=0, value_game_budget=8
            )
            trainer = Trainer(directory, cfg, initial_weights=model.state_dict())
            _, state = env.encode()
            rest = (np.zeros(4, np.float32), True, False, False, False)
            trainer.update([(state, [], 1.0, 1.0, *rest)])
            param = trainer.model.board_value.weight
            before = param.detach().clone()
            trainer.update([(state, [], 0.0, 0.0, *rest)])
            self.assertEqual(trainer.optimizer.state[param]["step"].item(), 1)
            self.assertTrue(torch.equal(param, before))
            self.assertGreater(before.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            cfg.freeze_board_value = 1
            frozen = Trainer(directory, cfg, initial_weights=trainer.model.state_dict())
            fixed = frozen.model.board_value.weight
            frozen.update([(state, [], -1.0, 1.0, *rest)])
            self.assertTrue(torch.equal(fixed, before))
            self.assertEqual(frozen.optimizer.state[fixed]["step"].item(), 0)

    def test_value_budget_counts_origin_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory, Environment(19) as env:
            cfg = Config(
                device="cpu",
                recipe="comparison",
                warmup_games=0,
                batch=4,
                value_game_budget=3,
            )
            trainer = Trainer(
                directory,
                cfg,
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            game = dict(id=15, opponent="self", learner=1, seed=19)
            board = env.call("snapshot")
            trainer.outcome_anchors["self/15"] = dict(
                environment=board, origin="self", natural=True, winner=1
            )
            writer = GameBuffer(game, comparison=True)
            writer.sample(
                bundle(),
                [
                    (
                        np.zeros((2, 704), np.float32),
                        np.array([0.5, 0.5], np.float32),
                        1.0,
                    )
                ],
                1,
                1,
                0,
            )
            writer.transition(dict(ply=2, metrics=[0.0] * 4, winner=1), {"type": "end"})
            data = writer.flush()
            trainer.replay.add(data)
            batch = trainer.training_batch()
            self.assertEqual([p[10] for p in batch if p[6]], ["opening"])
            self.assertTrue(all(p[3] == 0 for p in batch if p[1]))
            trainer.update(batch)
            self.assertEqual(trainer.stats["opening_value_samples"], 1)
            trainer.checkpoint({})
            resumed = Trainer(directory, cfg, resume=True)
            resumed.replay.add(data)
            resumed.stats["updates"] = 4
            draws = sum(p[6] for _ in range(6) for p in resumed.training_batch())
            self.assertEqual(draws, 2)
            self.assertEqual(resumed.outcome_anchors["self/15"]["draws"], 3)
            self.assertEqual(resumed.stats["value_source_games"], 1)
            with self.assertRaisesRegex(ValueError, "另开"):
                Trainer(
                    directory, Config(device="cpu", recipe="comparison"), resume=True
                )

    def test_reference_forecast_rebuilds_the_same_held_out_position(self):
        with tempfile.TemporaryDirectory() as directory, Environment(19) as env:
            trainer = Trainer(
                directory,
                Config(
                    device="cpu",
                    recipe="comparison",
                    warmup_games=0,
                    value_game_budget=8,
                    audit_openings=1,
                ),
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            trainer.forecast_models["initial"] = Network(ModelConfig(width=32)).eval()
            move = {"type": "summon", "ultimate": False}
            self.assertFalse(env.call("apply", command=move).get("rejected"))
            info, bundle = env.encode()
            writer = SimpleNamespace(
                game={"id": 5, "seed": 19, "opponent": "self", "holdout": True},
                data={"commands": [move]},
            )
            record = {"comparison": {"actor": info["actor"], "ply": info["ply"]}}
            from_replay = trainer.reference_forecast(writer, record)
            from_sample = trainer.reference_forecast(
                writer, {**record, "sample": {"bundle": bundle}}
            )
            self.assertEqual(from_replay, from_sample)
            self.assertEqual(set(from_replay), {"initial", "public_only"})
            self.assertFalse(trainer.outcome_anchors)
            position = dict(step=1, references=from_replay)
            trainer.audit_prediction(writer.game, "early", position)
            path = Path(directory)
            receipt = json.loads((path / "opening-predictions.jsonl").read_text())
            self.assertEqual(receipt["position"], position)
            self.assertFalse((path / "opening-games.jsonl").exists())
            trainer.event(
                dict(
                    type="done",
                    game=writer.game,
                    data=writer.data,
                    winner=None,
                    steps=1,
                    ply=info["ply"],
                    truncation="command_limit",
                )
            )
            played = json.loads((path / "opening-games.jsonl").read_text())
            self.assertEqual(
                (played["commands"], played["winner"], played["holdout"]),
                ([move], None, True),
            )

    def test_audit_keeps_first_middle_reversal_per_held_out_game_and_group(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(
                device="cpu",
                recipe="comparison",
                warmup_games=0,
                confirm_reversals=1,
                holdout_interval=4,
                teacher_fraction=0,
                history_fraction=0,
                full_game_fraction=1,
            )
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            games = [trainer.game() for _ in range(6)]
            self.assertEqual([g["id"] for g in games if g.get("holdout")], [1, 5])
            writer = SimpleNamespace(
                game=games[0], data={"commands": []}, metadata={"steps": 0}
            )
            note = dict(
                ply=25,
                board_turn=True,
                saw_root_terminal=False,
                tree_visits=64,
                tree_depth_sum=180,
                tree_later_ply=12,
                tree_reversal=True,
                before=0.2,
                taught=True,
                reply_confirms=True,
            )
            trainer.audit_confirmation(note, writer)
            writer.game = games[1]
            trainer.audit_confirmation({**note, "ply": 5}, writer)
            trainer.audit_confirmation(note, writer)
            trainer.audit_confirmation(note, writer)
            trainer.audit_confirmation(
                {**note, "taught": False, "reply_confirms": False}, writer
            )
            path = Path(directory) / "comparison-audit.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(
                [(r["game"]["id"], r["group"]) for r in rows],
                [(1, "confirmed"), (1, "unconfirmed")],
            )
            self.assertEqual(trainer.stats["holdout_middle_tree_visits"], 192)

    def test_comparison_fork_keeps_training_sources_and_excludes_holdouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = Config(device="cpu", recipe="comparison", warmup_games=0)
            source = Trainer(
                root / "parent",
                cfg,
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            source.next_game = 45
            source.stats["updates"] = 17
            source.outcome_anchors["self/9"] = {"winner": 1, "draws": 3}
            source.starts["9/64"] = {"source_game": 9}
            source.value_holdout.append({"game": 8, "origin": "self"})
            parent = source.checkpoint_snapshot({})
            child = Trainer(
                root / "child",
                Config(
                    device="cpu",
                    recipe="comparison",
                    warmup_games=0,
                    value_game_budget=8,
                ),
                initial_weights=parent["model"],
                fork=parent,
            )
            self.assertEqual(child.parent, {"run": "parent", "updates": 17})
            self.assertEqual((child.next_game, child.stats["updates"]), (45, 0))
            self.assertEqual(child.outcome_anchors["self/9"]["draws"], 3)
            self.assertEqual(child.starts, source.starts)
            self.assertEqual(child.value_holdout, [])
            self.assertTrue(
                torch.equal(child.model.policy[2].weight, source.model.policy[2].weight)
            )
            self.assertIn("per_game_value_v1", child.model.state_dict())

    def test_ragged_batches_preserve_padding_and_unrounded_indices(self):
        rng = np.random.default_rng(17)
        items, options = [], []
        for n, m, k in [(4, 0, 3), (2, 3, 1)]:
            s = rng.normal(size=(n, 128)).astype(np.float32)
            r = rng.normal(size=(m, 128)).astype(np.float32)
            g = rng.normal(size=(n, n, 8)).astype(np.float32)
            s[:, :2] = [257, 299]
            r[:, :2] = [259, 301]
            items.append((s, r, np.arange(m, dtype=np.float32) % n, g))
            a = rng.normal(size=(k, 704)).astype(np.float32)
            a[:, [1, 2, 42]] = [257, 299, 259]
            options.append(a)
        states, masks, records, rmasks, owners, sids, rids, rels = collate_states(
            items, "cpu"
        )
        acts, amasks, refs = collate_options(options, "cpu")
        for i, (s, r, o, g) in enumerate(items):
            n, m, k = len(s), len(r), len(options[i])
            for actual, expected in (
                (states[i, :n], s),
                (records[i, :m], r),
                (rels[i, :n, :n], g),
                (owners[i, :m], o),
                (sids[i, :n], s[:, :2]),
                (rids[i, :m], r[:, :2]),
                (acts[i, :k], options[i]),
                (refs[i, :k], options[i][:, [1, 2, 42]]),
            ):
                self.assertTrue(
                    torch.equal(actual, torch.from_numpy(expected).to(actual.dtype))
                )
        self.assertEqual(masks.tolist(), [[True] * 4, [True, True, False, False]])
        self.assertEqual(rmasks.tolist(), [[False] * 3, [True] * 3])
        self.assertEqual(amasks.tolist(), [[True] * 3, [True, False, False]])
        for padding in (
            states[1, 2:],
            records[0],
            owners[0],
            rels[1, 2:],
            rels[1, :, 2:],
            acts[1, 1:],
            refs[1, 1:],
        ):
            self.assertEqual(padding.count_nonzero().item(), 0)

    def test_mixed_versions_and_variable_logits_return_in_request_order(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(directory, Config(device="cpu", warmup_games=0))
            trainer.pending_versions = {0: 0, 1: 1}
            with torch.no_grad():
                trainer.model.policy[-1].bias.add_(4)
            trainer.weights.publish(1, trainer.model)
            states = [(v, Request("encode", 0, bundle(3 + v)), v) for v in (0, 1)]
            trainer.infer(states)
            jobs = [
                (v, Request("decode", 0, (np.zeros((n, 704), np.float32),)), v)
                for v, n in [(1, 7), (0, 3), (1, 2)]
            ]
            jobs.insert(1, (0, Request("encode", 1, bundle()), 2))
            expected = [trainer.infer([job])[0] for job in jobs]
            waves, batches = (
                trainer.stats[key] for key in ("inference_waves", "inference_batches")
            )
            actual = trainer.infer(jobs)
            self.assertEqual(trainer.stats["inference_waves"] - waves, 1)
            self.assertEqual(trainer.stats["inference_batches"] - batches, 3)
            for a, b in zip(actual, expected, strict=True):
                self.assertEqual(a.dtype, np.uint16)
                np.testing.assert_allclose(
                    search_values(a), search_values(b), atol=0.032, rtol=0.01
                )

    def test_learning_bf16_and_optimizer_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(device="cpu", batch=2, warmup_games=0)
            old_weights = Network(ModelConfig(width=256)).state_dict()
            trainer = Trainer(directory, config, initial_weights=old_weights)
            state = bundle()
            options = np.zeros((2, 704), np.float32)
            target = np.array([0.3, 0.7], np.float32)
            request = SimpleNamespace(op="encode", context="state", arrays=state)
            bits = trainer.infer([(0, request, (0, 0))])[0]
            self.assertEqual(bits.dtype, np.uint16)
            self.assertEqual(bits.nbytes, 10)
            self.assertTrue(
                torch.isfinite(torch.from_numpy(bits).view(torch.bfloat16)).all()
            )
            self.assertEqual(
                len(
                    trainer.infer(
                        [
                            (
                                0,
                                SimpleNamespace(
                                    op="decode", context="state", arrays=(options,)
                                ),
                                (0, 0),
                            )
                        ]
                    )[0]
                ),
                2,
            )
            writer = GameBuffer({"id": 0, "opponent": "self"})
            writer.sample(state, [(options, target, 1.0)], 1, 1, 0)
            writer.transition(
                {"ply": 1, "winner": None, "metrics": [0.0] * 4}, {"type": "end"}
            )
            writer.transition(
                {"ply": 3, "winner": 1, "metrics": [0.1] * 4}, {"type": "attack"}
            )
            trainer.replay.add(writer.flush())
            trainer.credit = 4
            before = trainer.model.value[2].weight.detach().clone()
            trainer.learn()
            trainer.learn()
            self.assertFalse(torch.equal(before, trainer.model.value[2].weight))
            trainer.pool.add(0, 1)
            trainer.archive(0)
            trainer.publish()
            self.assertFalse(
                torch.equal(
                    trainer.inference_model(0).value[2].weight,
                    trainer.inference_model(2).value[2].weight,
                )
            )
            trainer.checkpoint({})
            restored = Trainer(directory, config, resume=True)
            for path in (
                trainer.models / "model-00000000.pt",
                Path(directory) / "checkpoint.pt",
            ):
                self.assertEqual(load_evaluation_model(path, "cpu").config.width, 256)
            self.assertEqual(restored.model.config.width, 256)
            self.assertEqual(restored.replay.games, [])
            restored.learn()
            self.assertEqual(restored.stats["updates"], 2)
            # 模拟重新采集到题目后，AdamW 接着原来的步数更新。
            restored.event({"type": "data", "data": writer.flush()})
            restored.learn()
            for state in restored.optimizer.state.values():
                self.assertEqual(state["step"].dtype, torch.int64)
                self.assertIn(int(state["step"]), (0, 3))
                self.assertEqual(state["exp_avg"].dtype, torch.bfloat16)
                self.assertEqual(state["exp_avg_sq"].dtype, torch.bfloat16)
            self.assertEqual(
                int(restored.optimizer.state[restored.model.value[2].weight]["step"]), 3
            )

    def test_unknown_soft_and_terminal_labels(self):
        writer = GameBuffer({"id": 0, "opponent": "self"})
        decisions = [
            (np.zeros((2, 704), np.float32), np.array([0.3, 0.7], np.float32), 1.0)
        ]
        writer.sample(bundle(), decisions, 2, 1, 0)
        writer.transition(
            {"ply": 1, "winner": None, "metrics": [0.0] * 4}, {"type": "end"}
        )
        replay = Replay()
        replay.add(writer.flush())
        rng = np.random.default_rng(1)
        self.assertTrue(all(b[3] == 0 for b in replay.batch(8, rng)))
        writer.metadata["soft_target"] = {
            "actor": 1,
            "value": 0.6,
            "weight": 0.25,
            "kind": "bootstrap",
        }
        writer.flush()
        soft = replay.batch(8, rng)
        self.assertTrue(
            all(b[2] == -0.6 and b[3] == 0.25 and not b[6] and b[7] for b in soft)
        )
        self.assertIsNone(writer.metadata["winner"])
        writer.transition(
            {"ply": 3, "winner": 1, "metrics": [0.1] * 4}, {"type": "attack"}
        )
        writer.flush()
        self.assertTrue(
            all(
                b[2] == -1 and b[3] == 1 and b[6] and not b[7]
                for b in replay.batch(8, rng)
            )
        )

    def test_calibration_heldout_and_native_bootstrap(self):
        with tempfile.TemporaryDirectory() as directory:
            calibration = Calibration()
            self.assertIsNone(calibration.predict([1, 0, 0, 0], 1))
            for i in range(10):
                sign = 1 if i % 2 else -1
                calibration.observe(
                    {
                        "winner": 1 if sign > 0 else 2,
                        "game": {"id": i, "opponent": "self"},
                        "timeline": [[1, sign, 0.2 * sign, sign, 0.1 * sign]],
                    },
                    5,
                )
            self.assertIsNotNone(calibration.weights)
            self.assertEqual(calibration.weights.dtype, torch.bfloat16)
            self.assertEqual(calibration.validation["heldout_games"], 2)
            self.assertGreater(calibration.predict([1, 0.2, 1, 0.1], 1), 0)
            self.assertAlmostEqual(
                calibration.predict([1, 0.2, 1, 0.1], 2),
                -calibration.predict([1, 0.2, 1, 0.1], 1),
            )
            trainer = Trainer(
                Path(directory) / "run", Config(device="cpu", warmup_games=0)
            )
            trainer.stats["selfplay_terminal"] = trainer.config.bootstrap_after_games
            writer = GameBuffer({"id": 0, "seed": 91, "opponent": "self"})
            writer.metadata["status"] = "truncated"
            writer.flush()
            with Environment(91) as env:
                environment = env.call("snapshot")
                info = env.call("info")
            event = {
                "game": writer.game,
                "data": writer.data,
                "environment": environment,
                "actor": info["actor"],
                "metrics": info["metrics"],
            }
            trainer.boundary_target(event)
            meta = writer.metadata
            self.assertIsNone(meta["winner"])
            self.assertEqual(meta["soft_target"]["kind"], "bootstrap")
            self.assertLess(abs(meta["soft_target"]["value"]), 1)

    def test_pretraining_barrier_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(device="cpu", warmup_games=1, warmup_updates=2, batch=2)
            trainer = Trainer(directory, config)
            game = trainer.game()
            self.assertEqual(game["opponent"], "demo")
            self.assertEqual(game["ply_limit"], 0)
            self.assertIsNone(trainer.game())
            writer = GameBuffer(game)
            writer.sample(
                bundle(),
                [
                    (
                        np.zeros((2, 704), np.float32),
                        np.array([1.0, 0.0], np.float32),
                        1.0,
                    )
                ],
                1,
                1,
                -1,
            )
            writer.transition(
                {"ply": 1, "winner": 1, "metrics": [0.0] * 4}, {"type": "end"}
            )
            trainer.event({"type": "data", "data": writer.flush()})
            trainer.learn()
            self.assertEqual(trainer.stats["updates"], 0)
            trainer.checkpoint(
                {0: [{"game": game, "root_version": None, "buffer": writer.data}]}
            )
            collecting = Trainer(directory, config, resume=True)
            self.assertEqual(collecting.phase, "collect")
            self.assertEqual(collecting.demonstration_inflight, 0)
            self.assertEqual(collecting.saved_workers, {})
            self.assertNotEqual(collecting.game()["id"], game["id"])
            self.assertGreater(trainer.replay.bytes, 0)
            trainer.event(
                {
                    "type": "done",
                    "game": game,
                    "winner": 1,
                    "data": writer.data,
                }
            )
            self.assertEqual(trainer.phase, "imitation")
            self.assertIsNone(trainer.game())
            trainer.learn()
            trainer.checkpoint({})
            restored = Trainer(directory, config, resume=True)
            self.assertEqual(restored.imitation_updates, 1)
            self.assertEqual(restored.phase, "collect")
            self.assertEqual(restored.warmup_collected, 0)
            self.assertEqual(restored.stats["demonstrations"], 1)
            replacement = restored.game()
            self.assertEqual(replacement["opponent"], "demo")
            self.assertIsNone(restored.game())
            # 重新采集后只做剩余一次更新，累计训练进度不回退。
            from training.tests.test_storage import sample

            replacement_writer = GameBuffer(replacement)
            restored.event({"type": "data", "data": sample(replacement_writer, 1, 1)})
            restored.event(
                {
                    "type": "done",
                    "game": replacement,
                    "winner": 1,
                    "data": replacement_writer.data,
                }
            )
            self.assertEqual(restored.warmup_collected, 1)
            self.assertEqual(restored.stats["demonstrations"], 2)
            restored.learn()
            self.assertEqual(restored.phase, "self")
            self.assertEqual(restored.imitation_updates, 2)
            self.assertEqual([e["version"] for e in restored.pool.entries], [2])
            self.assertTrue((restored.models / "model-00000002.pt").is_file())
            self.assertNotEqual(restored.game()["opponent"], "demo")

    def test_ply_limit_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(
                directory, Config(device="cpu", warmup_games=0, full_game_fraction=0)
            )
            self.assertEqual(trainer.game()["ply_limit"], 50)
            trainer.config.full_game_fraction = 1
            self.assertEqual(trainer.game()["ply_limit"], 0)

    def test_old_models_remain_reachable(self):
        pool = Opponents()
        for i in range(1, 100):
            pool.add(i, i * 64)
        rng = np.random.default_rng(7)
        choices = {pool.choose(rng) for _ in range(1000)}
        self.assertIn(1, choices)
        self.assertTrue(choices & set(range(92, 100)))


if __name__ == "__main__":
    unittest.main()
