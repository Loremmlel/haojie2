"""在同一批真实留出局面上检查价值、普通分歧教回和可选的配对终局。"""

import json
import math
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .evaluation import load
from .model import Network, collate_options, collate_states
from .native import Environment
from .runtime.config import Config
from .runtime.storage import atomic_json


def rows(path, size=-1):
    if path.exists():
        with path.open("rb") as stream:
            return [json.loads(line) for line in stream.read(size).splitlines() if line]
    return []


def score(winner, actor):
    return 0.5 if winner == "draw" else float(winner == actor)


def forecast_scores(records):
    result = {}
    for origin in ("opening", "curriculum"):
        group = [
            r
            for r in records
            if ("curriculum" if r["start_id"] is not None else "opening") == origin
        ]
        completed = [r for r in group if r["winner"] is not None]
        summary = dict(
            games=len(completed), unknown=len(group) - len(completed), stages={}
        )
        all_games = []
        for r in completed:
            errors = []
            for stage, p in r["forecasts"].items():
                raw = (p["probability"] - score(r["winner"], p["actor"])) ** 2
                summary["stages"].setdefault(stage, []).append(raw)
                errors.append(raw)
            if errors:
                all_games.append(mean(errors))
        summary["brier"] = mean(all_games) if all_games else None
        summary["constant_brier"] = (
            mean(0.0 if r["winner"] == "draw" else 0.25 for r in completed)
            if completed
            else None
        )
        summary["stages"] = {
            s: dict(games=len(v), brier=mean(v)) for s, v in summary["stages"].items()
        }
        # 参照和行为网络必须在同一批已登记的决策上比较，每盘仍只占一份权重。
        names = sorted(
            {
                name
                for g in completed
                for p in g["forecasts"].values()
                for name in p.get("references", {})
            }
        )
        if names:
            matched = []
            for g in completed:
                positions = [
                    p
                    for p in g["forecasts"].values()
                    if all(n in p.get("references", {}) for n in names)
                ]
                if positions:
                    errors = {
                        n: mean(
                            (
                                (
                                    p["probability"]
                                    if n == "behavior"
                                    else p["references"][n]
                                )
                                - score(g["winner"], p["actor"])
                            )
                            ** 2
                            for p in positions
                        )
                        for n in ["behavior", *names]
                    }
                    matched.append(
                        dict(game=g["game"], positions=len(positions), errors=errors)
                    )
            summary["paired"] = dict(
                games=len(matched),
                positions=sum(g["positions"] for g in matched),
                brier=(
                    {
                        n: mean(g["errors"][n] for g in matched)
                        for n in ["behavior", *names]
                    }
                    if matched
                    else {}
                ),
                per_game=matched,
            )
        result[origin] = summary
    return result


def holdout(games, models):
    result = {}
    with Environment(1) as env:
        for game in games:
            records = []
            for snapshot in game["states"]:
                env.call("restore", snapshot=snapshot)
                info, bundle = env.encode()
                tensors = collate_states([bundle], "cpu")
                record = dict(
                    actor=info["actor"],
                    ply=info["ply"],
                    outcome=score(game["winner"], info["actor"]),
                )
                for name, model in models.items():
                    record[name] = (float(model.encode(*tensors)[1].item()) + 1) / 2
                records.append(record)
            if records:
                result.setdefault(game["origin"], []).append(
                    dict(id=game["game"], winner=game["winner"], positions=records)
                )
    summaries = {}
    for origin, games in result.items():

        def per_game(feature):
            return mean(mean(feature(p) for p in game["positions"]) for game in games)

        summary = dict(
            games=len(games),
            positions=sum(len(g["positions"]) for g in games),
            constant_brier=per_game(lambda p: (0.5 - p["outcome"]) ** 2),
        )
        for name in models:
            summary[name] = dict(
                brier=per_game(lambda p: (p[name] - p["outcome"]) ** 2),
                extreme_fraction=per_game(
                    lambda p: float(min(p[name], 1 - p[name]) <= 0.01)
                ),
            )
        summaries[origin] = summary
    return dict(summary=summaries, games=result)


def relative_b(env, model, a, b):
    # trace 返回命令的一条规范解码路径。一个命令有多条别名时与搜索记录的已发现路径合计分开。
    _, bundle = env.encode()
    context = model.encode(*collate_states([bundle], "cpu"))[0]
    cache = {}

    def log_probability(command):
        total = 0.0
        for prefix, choice in env.call("trace", id=0, command=command):
            if prefix not in cache:
                _, options = env.decode(0, prefix)
                cache[prefix] = (
                    model.decode(context, *collate_options([options], "cpu"))[0]
                    .float()
                    .log_softmax(0)
                )
            total += float(cache[prefix][choice])
        return total

    difference = log_probability(b) - log_probability(a)
    return 1 / (1 + math.exp(-max(-700.0, min(700.0, difference))))


def continuation(snapshot, command, seed, actor, max_commands, deadline):
    # 从同一权威局面分叉，两个分支使用同一新环境种子、独立清空的同档手工计划。
    snapshot = {**snapshot, "state": {**snapshot["state"], "seed": seed, "rng": seed}}
    with Environment(seed) as env:
        env.call("restore", snapshot=snapshot)
        for step in range(1, max_commands + 1):
            if deadline is not None and time.monotonic() >= deadline:
                return dict(
                    commands=step - 1, winner=None, score=None, reason="wall_clock"
                )
            info = env.call("apply", command=command)
            if info.get("rejected"):
                raise ValueError(info["message"])
            if info["winner"] is not None:
                return dict(
                    commands=step,
                    winner=info["winner"],
                    score=score(info["winner"], actor),
                )
            if step < max_commands:
                command = env.call("teacher-next", difficulty="medium")["command"]
    return dict(commands=max_commands, winner=None, score=None, reason="command_limit")


@torch.inference_mode()
def inspect_run(
    directory,
    baseline,
    output,
    continuation_games=0,
    scenarios=2,
    max_commands=3000,
    continuation_seconds=0,
):
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError("诊断输出须为新文件")
    if (
        continuation_games < 0
        or scenarios < 1
        or max_commands < 1
        or continuation_seconds < 0
    ):
        raise ValueError("续走局面数、随机情景数和命令上限无效")
    torch.set_num_threads(1)
    saved = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    if not Config.from_checkpoint(saved).comparison:
        raise ValueError("普通局面对照诊断需要 v4 恢复点")
    initial = load(baseline, "cpu")
    initial.enable_relative_policy()
    current = Network.from_weights(saved["model"], "cpu").eval()
    offsets = saved.get("audit_offsets", {})
    result = dict(
        updates=saved["stats"]["updates"],
        baseline=str(baseline),
        holdout=holdout(
            saved["value_holdout"], {"initial": initial, "current": current}
        ),
        examples=[],
        trials=rows(
            directory / "comparison-trials.jsonl",
            offsets.get("comparison-trials.jsonl", -1),
        ),
        prequential=forecast_scores(
            rows(
                directory / "value-forecasts.jsonl",
                offsets.get("value-forecasts.jsonl", -1),
            )
        ),
        continuations=[],
    )
    del saved
    deadline = time.monotonic() + continuation_seconds if continuation_seconds else None
    sources = set()
    actor_version = actor_model = None
    for row in rows(
        directory / "comparison-examples.jsonl",
        offsets.get("comparison-examples.jsonl", -1),
    ):
        game, note = row["game"], row["evidence"]
        with Environment(game["seed"]) as env:
            for command in row["commands"]:
                if env.call("apply", command=command).get("rejected"):
                    raise ValueError("普通局分歧棋谱无法重放")
            info = env.call("info", id=0)
            if (len(row["commands"]), info["actor"], info["ply"]) != (
                row["step"],
                note["actor"],
                note["ply"],
            ):
                raise ValueError("普通局分歧未回到同一决策")
            if note["version"] != actor_version:
                actor_version = note["version"]
                actor_model = load(
                    directory / "models" / f"model-{actor_version:08d}.pt", "cpu"
                )
            example = dict(
                game=game["id"],
                step=row["step"],
                evidence=note,
                played=row["played"],
                ordinary=note.get("board_turn", False)
                and not note.get("saw_root_terminal", True),
            )
            for name, model in (
                ("initial", initial),
                ("actor", actor_model),
                ("current", current),
            ):
                example[name] = relative_b(env, model, note["a"], note["b"])
            result["examples"].append(example)
            if (
                len(sources) < continuation_games
                and example["ordinary"]
                and note.get("reference") == "candidate_joint_prior"
                and note["before"] < 0.5 - 1e-7
                and game["opponent"] == "self"
                and game["id"] not in sources
            ):
                sources.add(game["id"])
                snapshot = env.call("snapshot")
                for index in range(scenarios):
                    seed = int(
                        np.random.SeedSequence(
                            [20261122, game["id"], index]
                        ).generate_state(1)[0]
                    )
                    pair = dict(
                        game=game["id"],
                        step=row["step"],
                        seed=seed,
                        actor=note["actor"],
                    )
                    for arm in ("a", "b"):
                        pair[arm] = continuation(
                            snapshot,
                            note[arm],
                            seed,
                            note["actor"],
                            max_commands,
                            deadline,
                        )
                    result["continuations"].append(pair)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result
