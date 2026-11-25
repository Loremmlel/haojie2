"""单机资源与普通局训练配置。"""

import os
from dataclasses import dataclass
from pathlib import Path


def cpu_limit():
    affinity = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    # 容器配额优先于宿主逻辑核心数。
    path = Path("/sys/fs/cgroup/cpu.max")
    if path.exists():
        quota, period = path.read_text().split()[:2]
        if quota != "max":
            affinity = min(
                affinity, max(1, (int(quota) + int(period) - 1) // int(period))
            )
    return affinity


@dataclass
class Config:
    workers: int = 8
    games_per_worker: int = 32
    simulations: int = 64
    fast_simulations: int = 16
    full_fraction: float = 0.25
    depth: int = 16
    batch: int = 16
    inference_batch: int = 64
    sample_reuse: float = 4
    publish_updates: int = 16
    history_games: int = 64
    replay_games: int = 256
    replay_mib: int = 8192
    chunk_commands: int = 64
    max_commands: int = 20000
    max_ply: int = 50
    full_game_fraction: float = 0.25
    warmup_games: int = 8
    warmup_updates: int = 3072
    calibration_games: int = 16
    bootstrap_after_games: int = 128
    bootstrap_weight: float = 0.25
    teacher_fraction: float = 0.1
    teacher_label_interval: int = 16
    history_fraction: float = 0.2
    learning_rate: float = 0.0003
    device: str = "cuda"
    seed: int = 12345
    seconds: float = 0
    games: int = 0
    updates: int = 0
    save_seconds: float = 3600
    evaluation_seconds: float = 7200
    history_evaluation_games: int = 32
    temperature: float = 1
    recipe: str = "classic"
    curriculum_fraction: float = 0.5
    reply_interval: int = 256
    confirm_reversals: int = 0
    turn_pairs: int = 0
    turn_screen: float = 0.0
    turn_candidates: int = 4
    prefix_pair_fraction: float = 0.0
    trajectory_fraction: float = 0.0
    freeze_board_value: int = 0
    holdout_interval: int = 16
    audit_openings: int = 0
    value_game_budget: int = 0

    @property
    def comparison(self):
        return self.recipe == "comparison"

    @classmethod
    def fresh(cls, recipe="classic"):
        if recipe == "comparison":
            return cls(
                recipe=recipe,
                workers=min(8, cpu_limit()),
                games_per_worker=12,
                depth=32,
                sample_reuse=1.5,
                publish_updates=256,
                history_games=16,
                replay_mib=6144,
                max_ply=80,
                full_game_fraction=0.5,
                warmup_games=20,
                warmup_updates=768,
                history_fraction=0.15,
                learning_rate=0.00006,
                save_seconds=900,
                evaluation_seconds=0,
                history_evaluation_games=0,
            )
        return cls(recipe=recipe, workers=min(8, cpu_limit()))

    @property
    def checkpoint_format(self):
        return (
            "haojie-classic-training-v4"
            if self.comparison
            else "haojie-classic-training-v3"
        )

    @classmethod
    def from_checkpoint(cls, saved):
        if saved.get("format") not in (
            "haojie-classic-training-v3",
            "haojie-classic-training-v4",
        ):
            raise ValueError("只接受 v3 或 v4 普通局训练恢复点")
        config = cls(**saved["config"])
        if saved.get("format") != config.checkpoint_format:
            raise ValueError("恢复点格式与训练方案不匹配")
        return config

    def validate(self):
        if self.recipe not in ("classic", "comparison"):
            raise ValueError("训练方案须为 classic 或 comparison")
        if self.comparison and self.simulations < 8:
            raise ValueError("对照深搜至少需要 8 次模拟")
        if not 0 <= self.curriculum_fraction <= 1:
            raise ValueError("中局起点比例须在 0 到 1 之间")
        if self.reply_interval < 0:
            raise ValueError("回应抽查间隔不能为负")
        if self.holdout_interval < 2:
            raise ValueError("整盘留出的局号间隔至少为 2")
        if self.audit_openings not in (0, 1) or (
            self.audit_openings and not self.comparison
        ):
            raise ValueError("自然局逐谱审计只支持 comparison，取 0 或 1")
        if self.confirm_reversals not in (0, 1) or (
            self.confirm_reversals and not self.comparison
        ):
            raise ValueError("改招回应确认只支持 comparison，取 0 或 1")
        if (
            self.turn_pairs < 0
            or self.turn_pairs == 1
            or (self.turn_pairs and not self.comparison)
        ):
            raise ValueError("跨回合搜索需要 comparison 和至少两对情景，0 关闭")
        if not 0 <= self.turn_screen <= 2 or (self.turn_screen and not self.turn_pairs):
            raise ValueError("首步估值筛选需要跨回合搜索，取 0 到 2")
        if not 2 <= self.turn_candidates <= 64:
            raise ValueError("跨回合首步筛选的候选数须在 2 到 64 之间")
        if not 0 <= self.prefix_pair_fraction <= 1 or (
            self.prefix_pair_fraction and not self.turn_pairs
        ):
            raise ValueError("条件前缀对照须开启跨回合搜索，比例取 0 到 1")
        if not 0 <= self.trajectory_fraction <= 1 or (
            self.trajectory_fraction and not self.comparison
        ):
            raise ValueError("自然自对弈轨迹采样需要 comparison，比例取 0 到 1")
        if self.freeze_board_value not in (0, 1) or (
            self.freeze_board_value and not (self.comparison and self.value_game_budget)
        ):
            raise ValueError("冻结棋盘读出需要 comparison 和正的逐局价值额度")
        if self.value_game_budget < 0 or (
            self.value_game_budget and not self.comparison
        ):
            raise ValueError("逐局价值额度仅支持 comparison，额度须非负")
        for key in (
            "workers",
            "games_per_worker",
            "depth",
            "batch",
            "inference_batch",
            "publish_updates",
            "history_games",
            "replay_games",
            "replay_mib",
            "chunk_commands",
            "max_commands",
        ):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} 必须为正")
        if min(self.simulations, self.fast_simulations) < 0:
            raise ValueError("搜索预算无效")
        if self.max_ply < 0 or not 0 <= self.full_game_fraction <= 1:
            raise ValueError("回合上限和完整局比例无效")
        if (
            self.calibration_games < 5
            or self.bootstrap_after_games < self.calibration_games
            or not 0 < self.bootstrap_weight <= 1
        ):
            raise ValueError("截断软目标配置无效")
        if (
            not 0 <= self.full_fraction <= 1
            or not 0 <= self.teacher_fraction + self.history_fraction <= 1
        ):
            raise ValueError("采样比例无效")
        if min(self.teacher_fraction, self.history_fraction, self.sample_reuse) < 0:
            raise ValueError("比例不能为负")
        if self.teacher_label_interval < 0:
            raise ValueError("教师标注间隔不能为负")
        if (
            min(
                self.seconds,
                self.games,
                self.updates,
                self.save_seconds,
                self.evaluation_seconds,
                self.warmup_games,
                self.warmup_updates,
                self.temperature,
            )
            < 0
        ):
            raise ValueError("停止条件、预热局数和温度不能为负")
        if self.learning_rate <= 0:
            raise ValueError("学习率必须为正")
        if self.history_evaluation_games < 0 or self.history_evaluation_games % 2:
            raise ValueError("历史测评每个对手局数须为偶数，0 为关闭")
