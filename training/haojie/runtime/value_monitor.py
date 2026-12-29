"""只读价值诊断。实时回传与已知终局分开累计，不参与学习或选招。"""

from collections import deque
import json

from .config import Config, SEARCH_VERSION, TRAINING_VERSION

CONSISTENCY_TARGET = "uniform_1_6_conditional_t2"


def phase(ply):
    if ply <= 10:
        return "1-10"
    if ply <= 20:
        return "11-20"
    if ply <= 40:
        return "21-40"
    return "41-60" if ply <= 60 else "61+"


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _paired(roots, target):
    # 入库 V、Q 都以根决策者为正方，比较时统一换到一号方。
    def error(key):
        return _mean(((1 + r[key] * (1 if r["actor"] == 1 else -1)) / 2 - target) ** 2
                     for r in roots)

    return dict(roots=len(roots), before=error("v"), after=error("q"))


def record_teacher(meta, actor, before, after, *, key="teacher"):
    # 记录抽样当刻的实际目标。终局时只需一、二阶矩，不能用后来新增的根重算。
    monitor = meta.get("value_monitor")
    if monitor is None:
        return
    totals = monitor.setdefault(key, [0, 0., 0., 0., 0.])
    totals[0] += 1
    for i, value in ((1, before), (3, after)):
        p = (1 + (value if actor == 1 else -value)) / 2
        totals[i] += p
        totals[i + 1] += p * p


def _sample_errors(totals, target):
    count, v, vv, q, qq = totals
    return dict(draws=count,
                before=max(0., (vv - 2 * target * v) / count + target * target),
                after=max(0., (qq - 2 * target * q) / count + target * target))


class ValueMonitor:
    def __init__(self, directory, saved=None, *, value_temperature=Config.value_temperature):
        self.log = directory / "value-monitor.jsonl"
        self.value_temperature = value_temperature
        saved = saved or {}
        self.games = deque(saved.get("games", ()), maxlen=64)
        self.live = deque(saved.get("live", ()), maxlen=1024)
        self.error = None

    def snapshot(self):
        return dict(games=list(self.games), live=list(self.live))

    def observe(self, meta, record):
        # 在 GameBuffer.sample 写入回合首根之前调用；历史对手席没有学习样本。
        game = meta["game"]
        if game.get("warmup") or game.get("course"):
            return
        m = meta.get("value_monitor")
        if m is None:
            # 旧版在途局从本次实际收到的第一条命令开始，不补写早期预测。
            m = meta["value_monitor"] = dict(
                start=record["steps"], n=0, total=0., squares=0., low=0, high=0,
                plies={}, deep=[],
            )
        row = record.get("sample")
        if not row or row.get("wdl") is None:
            return
        win, _, loss = row["wdl"]
        v = win - loss
        actor, ply = row["actor"], int(row["ply"])
        score = v if actor == 1 else -v
        p = (1 + score) / 2
        m["n"] += 1
        m["total"] += p
        m["squares"] += p * p
        m["low"] += score <= -.98
        m["high"] += score >= .98
        turn = m["plies"].setdefault(ply, [0, 0.])
        turn[0] += 1
        turn[1] += p
        if "policy_target_entropy" in row:
            # 旧档从首个同时提供两项指标的位置开始，不拿缺失记录填零。
            stats = m.setdefault("policy", {}).setdefault(
                phase(ply), dict(positions=0, target_entropy_sum=0., kl_sum=0.)
            )
            stats["positions"] += 1
            stats["target_entropy_sum"] += row["policy_target_entropy"]
            stats["kl_sum"] += row["policy_kl"]
        if record.get("deep") and row.get("simulations", 0) > 0:
            q = row["root_return_sum"] / row["simulations"]
            first = ply not in meta["predictions"]
            m["deep"].append(dict(
                step=record["steps"], ply=ply, actor=actor, version=row["version"],
                first=first, simulations=row["simulations"], boundaries=record["boundaries"],
                v=v, q=q,
            ))
            self.live.append((v, q))

    def finish(self, meta, updates):
        m = meta.pop("value_monitor", None)
        if not m or not m["n"]:
            return
        game, winner, n = meta["game"], meta["winner"], m["n"]
        kind = "history" if game["opponent"] == "history" else "endgame" if game.get("endgame") else "full"
        summary = dict(game=game["id"], kind=kind, winner=winner, partial=m["start"] > 1,
                       positions=n, p1=m["total"] / n, saturated=(m["low"] + m["high"]) / n,
                       brier=None, wrong99=None)
        if winner is not None:
            y = {1: 1., 2: 0., "draw": .5}[winner]
            summary["brier"] = max(0., m["squares"] / n - 2 * y * summary["p1"] + y * y)
            if winner != "draw":
                summary["wrong99"] = (m["low"] if winner == 1 else m["high"]) / n
            summary["deep"] = _paired(m["deep"], y)
            summary["first"] = _paired([r for r in m["deep"] if r["first"]], y)
            for key in ("teacher", "multistep", "calibration"):
                if totals := m.get(key):
                    summary[key] = _sample_errors(totals, y)
            self.games.append(summary)
        detail = dict(summary, training_version=TRAINING_VERSION, search_version=SEARCH_VERSION,
                      consistency_target=CONSISTENCY_TARGET,
                      updates=updates, start_step=m["start"],
                      value_temperature=self.value_temperature,
                      steps=meta["steps"], truncation=meta.get("truncation"),
                      plies=[[p, count, total/count] for p, (count, total) in m["plies"].items()],
                      returns=m["deep"])
        if "policy" in m:
            detail["policy_by_phase"] = m["policy"]
        if kind == "history":
            # 对手整局冻结，学习方逐根绑定的版本仍由 returns 记录。旧记录缺失时留空。
            detail.update(learner=game.get("learner"), opponent_version=game.get("version"))
        # 每局只追加一次。日志写入失败不应打断对弈或保存。
        try:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(detail, separators=(",", ":"), allow_nan=False) + "\n")
        except OSError as error:
            self.error = str(error)

    def report(self):
        # 先按局内根均值，再让有可比样本的每局等权，避免长局占满指标。
        def paired(key, count="roots"):
            rows = [g[key] for g in self.games if key in g and g[key][count]]
            return {"games": len(rows), count: sum(r[count] for r in rows),
                    "before": _mean(r["before"] for r in rows), "after": _mean(r["after"] for r in rows)}

        errors = sorted((g["brier"] for g in self.games), reverse=True)
        recent = [{k: v for k, v in g.items() if k not in ("deep", "first", "teacher", "multistep", "calibration", "saturated")}
                  for g in reversed(self.games)]
        return dict(
            games=len(self.games), brier=_mean(errors), recent=recent,
            saturated=_mean(g["saturated"] for g in self.games),
            wrong99=_mean(g["wrong99"] for g in self.games),
            top4_share=sum(errors[:4]) / sum(errors) if len(errors) > 4 and sum(errors) else None,
            live=dict(roots=len(self.live), v=_mean(v for v, q in self.live),
                      q=_mean(q for v, q in self.live), gap=_mean(abs(v - q) for v, q in self.live)),
            deep=paired("deep"), first=paired("first"), teacher=paired("teacher", "draws"),
            multistep=paired("multistep", "draws"),
            calibration=paired("calibration", "draws"),
            consistency_target=CONSISTENCY_TARGET, value_temperature=self.value_temperature, error=self.error,
        )
