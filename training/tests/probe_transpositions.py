"""S1b 置换表碰撞率探针与 v9.6 / S1a / S1a+S2 真实局面推理开销实测工具。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import random
import time

import numpy as np
import torch

from training.haojie.model import ModelConfig, Network
from training.haojie.native import Environment, FrozenHead
from training.haojie.native_pool import NativePool, PackedInputs
from training.haojie.runtime.config import Config


def _pick_legal_command(env: Environment, rng: random.Random, *, avoid_end: bool) -> dict:
    """沿公开合法前缀采样一条完整命令，推进多单位交锋局面。"""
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


def _advance_openings(seeds: list[int], target_plies: list[int]) -> list[tuple[int, int, dict]]:
    """通过合法指令推进对局到指定单方回合，采集多单位在场的公开局面起点。"""
    snapshots = []
    for seed in seeds:
        for target_ply in target_plies:
            rng = random.Random(seed * 31 + target_ply)
            with Environment(seed) as env:
                info = env.call("info")
                steps = 0
                ply_steps = 0
                last_ply = info["ply"]
                while info["winner"] is None and info["ply"] < target_ply and steps < 600:
                    cmd = _pick_legal_command(env, rng, avoid_end=ply_steps < 4)
                    info = env.call("apply", command=cmd)
                    steps += 1
                    if info["ply"] != last_ply:
                        last_ply = info["ply"]
                        ply_steps = 0
                    else:
                        ply_steps += 1
                if info["winner"] is None:
                    obs = env.call("observe")
                    snapshots.append((seed, int(info["ply"]), obs))
    return snapshots


def _run_pool_probe(
    model: Network,
    head: FrozenHead,
    openings: list[tuple[int, int, dict]],
    *,
    simulations: int,
    afterstate_turn: int,
    horizon_depth: int,
    horizon_candidates: int,
    horizon_scenarios: int,
    commands_per_opening: int,
) -> dict:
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
        horizon_candidates=horizon_candidates,
        horizon_scenarios=horizon_scenarios,
        temperature=0.0,
        warmup=0,
        evaluation_seconds=0,
        history_evaluation_games=0,
    )
    packer = PackedInputs(torch.device("cpu"), capacity=64, slots=2)
    totals = dict(
        roots=0,
        encodes=0,
        cost=0.0,
        boundaries=0,
        cutoffs=0,
        cycles=0,
        edge_cache_hits=0,
        graph_hits=0,
        graph_misses=0,
        serial_free_extra_hits=0,
        canon_board_extra_hits=0,
        canon_boundary_extra_hits=0,
        horizon_triggers=0,
        horizon_encodes=0,
        max_batch_seen=0,
        value_only_batches=0,
        total_batches=0,
    )
    started = time.perf_counter()
    with NativePool(
        {
            **asdict(cfg),
            "training_batches": False,
            "simulations": simulations,
            "step_limit": 96,
        },
        audit=True,
        record_window=2,
        wave_slots=2,
    ) as pool:
        for game_id, (seed, _ply, obs) in enumerate(openings):
            game = dict(
                id=game_id,
                seed=seed + 1000 * game_id,
                learner=1,
                opponent="self",
                ply_limit=200,
                endgame=True,
                course=False,
                collect_course=False,
                collect_endgame=False,
            )
            pool.assign(0, game, opening=obs)
            done_cmds = 0
            while done_cmds < commands_per_opening:
                batch = pool.take_requests(64, wait_ms=50, published=head.version, slot=0)
                if batch is not None:
                    with batch:
                        totals["total_batches"] += 1
                        totals["max_batch_seen"] = max(totals["max_batch_seen"], batch.count)
                        tensors = packer.pack(batch, compact=False)
                        with torch.inference_mode():
                            if batch.desc.boundaries == batch.count:
                                totals["value_only_batches"] += 1
                                vals, wdl = model.evaluate_values(*tensors)
                                arr = torch.cat((vals[:, None], wdl), dim=1).numpy()
                                batch.reply_values(arr, head, graphed=False)
                            else:
                                (ent, rec), vals, wdl = model.evaluate(*tensors)
                                arr = torch.cat(
                                    (vals[:, None], wdl, ent.flatten(1), rec.flatten(1)),
                                    dim=1,
                                ).numpy()
                                batch.reply(arr, head, graphed=False)
                records = pool.take_records(max_records=16, wait_ms=0)
                if records:
                    pool.ack_records([r["lane"] for r in records])
                    for rec in records:
                        done_cmds += 1
                        totals["roots"] += 1
                        totals["encodes"] += rec.get("encodes", 0)
                        totals["cost"] += rec.get("cost", 0.0)
                        audit = rec.get("audit") or {}
                        totals["boundaries"] += audit.get("boundaries", 0)
                        totals["cutoffs"] += audit.get("cutoffs", 0)
                        totals["cycles"] += audit.get("cycles", 0)
                        tp = audit.get("transpositions") or {}
                        for k in (
                            "edge_cache_hits",
                            "graph_hits",
                            "graph_misses",
                            "serial_free_extra_hits",
                            "canon_board_extra_hits",
                            "canon_boundary_extra_hits",
                        ):
                            totals[k] += tp.get(k, 0)
                        hz = audit.get("horizon")
                        if hz:
                            totals["horizon_triggers"] += 1
                            totals["horizon_encodes"] += hz.get("encodes", 0)
                        if rec.get("done"):
                            done_cmds = commands_per_opening
                            break
            # 切到下一组局面。
            pool.control("cancel")
            break
    elapsed = time.perf_counter() - started
    totals["elapsed_seconds"] = round(elapsed, 3)
    r = max(1, totals["roots"])
    totals["encodes_per_cmd"] = round(totals["encodes"] / r, 2)
    totals["cost_per_cmd"] = round(totals["cost"] / r, 1)
    descends = max(1, totals["graph_hits"] + totals["graph_misses"])
    totals["graph_hit_rate"] = round(totals["graph_hits"] / descends, 4)
    totals["serial_free_extra_rate"] = round(totals["serial_free_extra_hits"] / descends, 4)
    totals["canon_board_extra_rate"] = round(totals["canon_board_extra_hits"] / descends, 4)
    totals["canon_boundary_extra_rate"] = round(totals["canon_boundary_extra_hits"] / descends, 4)
    return totals


def measure(
    seeds: list[int],
    plies: list[int],
    *,
    simulations: int = 16,
    commands_per_opening: int = 8,
    width: int = 32,
) -> dict:
    torch.manual_seed(7)
    model = Network(ModelConfig(width=width, layers=2, heads=4, expansion=2)).eval()
    head = FrozenHead(1, model.policy_weights())
    openings = _advance_openings(seeds, plies)

    def aggregate(afterstate_turn, horizon_depth, horizon_candidates=4, horizon_scenarios=2):
        agg = None
        for opening in openings:
            res = _run_pool_probe(
                model,
                head,
                [opening],
                simulations=simulations,
                afterstate_turn=afterstate_turn,
                horizon_depth=horizon_depth,
                horizon_candidates=horizon_candidates,
                horizon_scenarios=horizon_scenarios,
                commands_per_opening=commands_per_opening,
            )
            if agg is None:
                agg = dict(res)
            else:
                for k, v in res.items():
                    if k.endswith("_rate") or k.endswith("_per_cmd"):
                        continue
                    if k == "max_batch_seen":
                        agg[k] = max(agg[k], v)
                    else:
                        agg[k] += v
        r = max(1, agg["roots"])
        descends = max(1, agg["graph_hits"] + agg["graph_misses"])
        agg["elapsed_seconds"] = round(agg["elapsed_seconds"], 3)
        agg["encodes_per_cmd"] = round(agg["encodes"] / r, 2)
        agg["cost_per_cmd"] = round(agg["cost"] / r, 1)
        agg["graph_hit_rate"] = round(agg["graph_hits"] / descends, 4)
        agg["serial_free_extra_rate"] = round(agg["serial_free_extra_hits"] / descends, 4)
        agg["canon_board_extra_rate"] = round(agg["canon_board_extra_hits"] / descends, 4)
        agg["canon_boundary_extra_rate"] = round(agg["canon_boundary_extra_hits"] / descends, 4)
        return agg

    return dict(
        openings=len(openings),
        simulations=simulations,
        v96_baseline=aggregate(0, 0),
        s1a_afterstate=aggregate(1, 0),
        s1a_plus_s2_3ply=aggregate(1, 3, 4, 2),
    )


def main():
    parser = argparse.ArgumentParser(description="S1b 置换表碰撞率与 S1a/S2 搜索开销探针")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--plies", type=int, nargs="+", default=[4, 10, 18])
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--commands", type=int, default=6)
    args = parser.parse_args()
    report = measure(
        args.seeds,
        args.plies,
        simulations=args.simulations,
        commands_per_opening=args.commands,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
