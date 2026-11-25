"""从真实终局构建策略反馈，并用独立对局校准截断价值目标。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..native import Environment


class Calibration:
    def __init__(self, saved=None):
        self.games = []
        self.weights = None
        self.validation = None
        if saved:
            self.games, self.weights, self.validation = (
                saved["games"],
                saved["weights"],
                saved["validation"],
            )

    def snapshot(self):
        return {
            "games": self.games,
            "weights": self.weights,
            "validation": self.validation,
        }

    def observe(self, meta, minimum):
        winner = meta["winner"]
        if winner is None or meta["game"]["opponent"] != "self":
            return
        timeline = meta["timeline"]
        indices = sorted(
            {min(len(timeline) - 1, i * len(timeline) // 16) for i in range(16)}
        )
        self.games.append(
            {
                "id": meta["game"]["id"],
                "features": [timeline[i][1:] for i in indices],
                "target": 0.5 if winner == "draw" else float(winner == 1),
            }
        )
        self.games = self.games[-256:]
        if len(self.games) < minimum:
            return
        train = []
        validation = []
        for i, game in enumerate(self.games):
            destination = validation if i % 5 == 0 else train
            for features in game["features"]:
                destination.extend(
                    [
                        (features, game["target"]),
                        ([-v for v in features], 1 - game["target"]),
                    ]
                )

        def tensors(rows):
            return torch.tensor(
                [r[0] for r in rows], dtype=torch.bfloat16
            ), torch.tensor([r[1] for r in rows], dtype=torch.bfloat16)

        x, y = tensors(train)
        vx, vy = tensors(validation)
        # 无偏置与镜像样本保持换边对称；校准器本身也使用 BF16 参数和梯度。
        model = nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(256):
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(x).squeeze(-1), y).backward()
            optimizer.step()
        with torch.no_grad():
            score = float((model(vx).squeeze(-1).sigmoid() - vy).square().mean())
            baseline = float((vy - 0.5).square().mean())
        self.validation = {
            "games": len(self.games),
            "heldout_games": sum(i % 5 == 0 for i in range(len(self.games))),
            "brier": score,
            "baseline": baseline,
        }
        self.weights = model.weight.detach().clone() if score < baseline else None

    def predict(self, features, actor):
        if self.weights is None:
            return None
        with torch.no_grad():
            value = float(
                (
                    F.linear(
                        torch.tensor(features, dtype=torch.bfloat16), self.weights
                    ).sigmoid()
                    * 2
                    - 1
                ).squeeze()
            )
        return max(-0.98, min(0.98, value)) * (1 if actor == 1 else -1)


def finish_trajectory(writer, winner, limit=128):
    marks = writer.data.pop("trajectory_steps", [])
    if not marks or winner is None:
        return 0
    game = writer.game
    if game["opponent"] != "self" or game.get("holdout") or "start_id" in game:
        raise ValueError("终局策略样本只接受训练侧自然自对弈")
    # 全部抽样手有同样的入选机会。选择只取决于开局种子、样本数和限额。
    rng = np.random.default_rng([game["seed"], 0x7472616A])
    selected = {
        marks[i][0]: marks[i][1]
        for i in rng.choice(len(marks), min(limit, len(marks)), replace=False)
    }
    if len(selected) != min(limit, len(marks)):
        raise ValueError("同一正式命令重复记录了探索路径")
    written = 0
    with Environment(game["seed"]) as judge:
        for step, command in enumerate(writer.data["commands"]):
            if step in selected:
                note = selected[step]
                info, bundle = judge.encode()
                assert info["winner"] is None and info["actor"] == note["actor"]
                prefix = 0
                decisions = []
                for choice in note["choices"]:
                    front, options = judge.decode(0, prefix)
                    if front["leaf"] or not 0 <= choice < front["count"]:
                        raise ValueError("正式采样路径与合法前缀不符")
                    if front["count"] > 1:
                        target = np.zeros(front["count"], np.float32)
                        target[choice] = 1
                        decisions.append((options, target, 1.0))
                    prefix = front["next"][choice]
                leaf, _ = judge.decode(0, prefix)
                if leaf.get("command") != command or not decisions:
                    raise ValueError("终局策略标签必须对应实际执行的非强制命令")
                score = 0 if winner == "draw" else 1 if winner == info["actor"] else -1
                writer.data.setdefault("terminal_policy", []).append(
                    dict(note, step=step, score=score)
                )
                writer.sample(
                    bundle,
                    decisions,
                    info["actor"],
                    info["ply"],
                    note["version"],
                    step=step,
                    feedback=(
                        note["log_probability"],
                        score - note["value"],
                        note["mix"],
                    ),
                )
                written += 1
                if written % 16 == 0:
                    writer.flush()
            info = judge.call("apply", command=command)
            if info.get("rejected"):
                raise ValueError("复算终局策略样本时裁判拒绝命令")
        if info["winner"] != winner or written != len(selected):
            raise ValueError("终局或轨迹样本位置与正式对局不符")
    return written
