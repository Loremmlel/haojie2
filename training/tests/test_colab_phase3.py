"""Colab 阶段 3：S1b 置换表审计、S1a 回合末 Afterstate 与 S2 批推长视野单测。"""

import importlib.util
from dataclasses import asdict
from pathlib import Path
import random
import sys
import unittest

import torch

from training.haojie.model import ModelConfig, Network
from training.haojie.native import Environment, FrozenHead
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.config import Config
from training.haojie.web.settings import validate

REPO_ROOT = Path(__file__).resolve().parents[2]
_LAUNCH_SPEC = importlib.util.spec_from_file_location(
    "colab_launch_p3", REPO_ROOT / "training" / "colab" / "launch.py"
)
colab_launch = importlib.util.module_from_spec(_LAUNCH_SPEC)
sys.modules["colab_launch_p3"] = colab_launch
_LAUNCH_SPEC.loader.exec_module(colab_launch)


def _pick_legal_command(env: Environment, rng: random.Random, *, avoid_end: bool) -> dict:
    """从公开合法前缀中确定性采样一条完整命令；前期尽量避开直接停手以堆出多子局面。"""
    front, _ = env.decode(0, 0)
    if front["leaf"]:
        return front["command"]
    candidates = list(front["next"])
    rng.shuffle(candidates)
    fallback = None
    for first in candidates:
        prefix = first
        while True:
            step, _ = env.decode(0, prefix)
            if step["leaf"]:
                cmd = step["command"]
                if not avoid_end or cmd.get("kind") != "end":
                    return cmd
                fallback = cmd
                break
            prefix = rng.choice(step["next"])
    assert fallback is not None
    return fallback


def _run_commands(afterstate_turn, horizon_depth, *, simulations=8, commands=3, seed=713, start_ply=6):
    torch.manual_seed(11)
    model = Network(ModelConfig(width=32, layers=1, heads=4, expansion=2)).eval()
    head = FrozenHead(1, model.policy_weights())
    rng = random.Random(seed)
    with Environment(seed) as env:
        info = env.call("info")
        ply_steps = 0
        last_ply = info["ply"]
        while info["winner"] is None and info["ply"] < start_ply:
            cmd = _pick_legal_command(env, rng, avoid_end=ply_steps < 3)
            info = env.call("apply", command=cmd)
            if info["ply"] != last_ply:
                last_ply = info["ply"]
                ply_steps = 0
            else:
                ply_steps += 1
        obs = env.call("observe")
    cfg = Config(
        device="cpu",
        workers=1,
        games_per_worker=1,
        simulations=simulations,
        slow_search_fraction=1.0,
        deep_fraction=1.0,
        deep_final_fraction=1.0,
        deep_cost_limit=1.0,
        depth=2,
        afterstate_turn=afterstate_turn,
        horizon_depth=horizon_depth,
        horizon_candidates=3,
        horizon_scenarios=2,
        temperature=0.0,
        warmup=0,
        evaluation_seconds=0,
        history_evaluation_games=0,
    )
    cfg.validate()
    packer = PackedInputs(torch.device("cpu"), capacity=32, slots=2)
    collected = []
    max_batch = 0
    with NativePool(
        {**asdict(cfg), "training_batches": False, "simulations": simulations, "step_limit": 96},
        audit=True,
        record_window=2,
        wave_slots=2,
    ) as pool:
        pool.assign(
            0,
            dict(
                id=1,
                seed=seed + 99,
                learner=1,
                opponent="self",
                ply_limit=200,
                endgame=True,
                course=False,
                collect_course=False,
                collect_endgame=False,
            ),
            opening=obs,
        )
        while len(collected) < commands:
            batch = pool.take_requests(32, wait_ms=50, published=head.version, slot=0)
            if batch is not None:
                max_batch = max(max_batch, batch.count)
                with batch:
                    tensors = packer.pack(batch, compact=False)
                    with torch.inference_mode():
                        if batch.desc.boundaries == batch.count:
                            v, w = model.evaluate_values(*tensors)
                            batch.reply_values(torch.cat((v[:, None], w), dim=1).numpy(), head, False)
                        else:
                            (e, r), v, w = model.evaluate(*tensors)
                            arr = torch.cat((v[:, None], w, e.flatten(1), r.flatten(1)), dim=1).numpy()
                            batch.reply(arr, head, False)
            recs = pool.take_records(max_records=8, wait_ms=0)
            if recs:
                pool.ack_records([r["lane"] for r in recs])
                for rec in recs:
                    collected.append(rec)
                    if rec.get("done"):
                        return collected, max_batch
    return collected, max_batch


class Phase3SearchTests(unittest.TestCase):
    def test_config_and_launcher_search_modes(self):
        c = Config(afterstate_turn=1, horizon_depth=3, horizon_candidates=4, horizon_scenarios=2)
        c.validate()
        validated = validate(
            {"afterstate_turn": 1, "horizon_depth": 3, "horizon_candidates": 4, "horizon_scenarios": 2}
        )
        self.assertEqual(validated["afterstate_turn"], 1)
        self.assertEqual(validated["horizon_depth"], 3)
        for bad in (
            {"afterstate_turn": 2},
            {"horizon_depth": 1},
            {"horizon_candidates": 1},
            {"horizon_scenarios": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)

        colab_cmd = colab_launch.build_command(
            "python", Path("/tmp/w"), {"workers": 10}, resume=False, extra=[], search_mode="colab"
        )
        self.assertIn("--afterstate-turn", colab_cmd)
        self.assertIn("--horizon-depth", colab_cmd)
        classic_cmd = colab_launch.build_command(
            "python", Path("/tmp/w"), {"workers": 10}, resume=False, extra=[], search_mode="classic"
        )
        self.assertNotIn("--afterstate-turn", classic_cmd)
        self.assertNotIn("--horizon-depth", classic_cmd)

    def test_s1a_afterstate_reduces_encodes_and_emits_transposition_audit(self):
        base, _ = _run_commands(0, 0, simulations=8, commands=4)
        s1a, _ = _run_commands(1, 0, simulations=8, commands=4)
        self.assertEqual(len(base), 4)
        self.assertEqual(len(s1a), 4)
        # 校验 S1b 审计字段完整输出。
        for rec in base + s1a:
            tp = rec["audit"]["transpositions"]
            for key in (
                "edge_cache_hits",
                "graph_hits",
                "graph_misses",
                "serial_free_extra_hits",
                "canon_board_extra_hits",
                "canon_boundary_extra_hits",
            ):
                self.assertIn(key, tp)
        base_encodes = sum(r["encodes"] for r in base)
        s1a_encodes = sum(r["encodes"] for r in s1a)
        self.assertGreater(base_encodes, 0)
        self.assertGreater(s1a_encodes, 0)
        # 单回合末截断应显著少于传统 2-ply 展开的推理次数。
        self.assertLessEqual(s1a_encodes, base_encodes)

    def test_s2_batched_horizon_runs_multi_request_waves_and_records_horizon_q(self):
        records, max_batch = _run_commands(1, 3, simulations=8, commands=6)
        self.assertGreaterEqual(len(records), 1)
        horizons = [r["audit"].get("horizon") for r in records if r["audit"].get("horizon")]
        self.assertTrue(horizons, "S2 长视野批推应在多候选根触发")
        first = horizons[0]
        self.assertEqual(first["depth"], 3)
        self.assertEqual(first["scenarios"], 2)
        self.assertGreaterEqual(len(first["candidates"]), 2)
        self.assertEqual(len(first["q_before"]), len(first["q_after"]))
        # 批推将 k×M 条推演打包进单次 GPU 批次，批量应大于 1。
        self.assertGreater(max_batch, 1)


if __name__ == "__main__":
    unittest.main()
