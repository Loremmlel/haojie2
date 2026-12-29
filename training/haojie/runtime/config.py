"""单机资源与普通局训练配置。"""

import math
import os
from dataclasses import dataclass, fields
from pathlib import Path

DEVICES = ("cuda", "xpu", "tpu", "cpu")


def requested_device():
    """显式选择的执行后端决定续训设备，auto 留给保存点和界面选择。"""
    backend = os.environ.get("HAOJIE_BACKEND", "auto").lower()
    return {"cuda": "cuda", "rocm": "cuda", "xpu": "xpu", "tpu": "tpu"}.get(backend)


def cpu_limit():
    affinity = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    # 容器配额优先于宿主逻辑核心数。
    group = Path("/sys/fs/cgroup")
    if not group.exists():
        return affinity
    try:
        if (group / "cpu.max").exists():
            quota, period = (group / "cpu.max").read_text().split()[:2]
        else:
            quota = (group / "cpu/cpu.cfs_quota_us").read_text()
            period = (group / "cpu/cpu.cfs_period_us").read_text()
        if quota != "max":
            quota, period = int(quota), int(period)
            if quota > 0 and period > 0:
                affinity = min(affinity, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass
    return affinity


CHECKPOINT_FORMAT = "haojie-selfplay-training-v9"
TRAINING_VERSION = "v9.11"
DEFAULT_SAVE_SECONDS = 600


def resume_settings(saved):
    # 仅迁移旧默认值。新版显式选择一小时或关闭自动保存都应原样保留。
    settings = dict(saved["config"])
    if settings.get("save_seconds") == saved.get("default_save_seconds", 3600):
        settings["save_seconds"] = DEFAULT_SAVE_SECONDS
    # 旧档的默认驻留上限为 16；新档显式调低到 16 时保留用户设置。
    if settings.get("inference_model_limit") == saved.get("default_inference_model_limit", 16):
        settings["inference_model_limit"] = Config.inference_model_limit
    # 旧版没有训练版本标记。只迁一次旧默认值，之后用户调回 0.5 也原样恢复。
    if "training_version" not in saved and settings.get("deep_value_mix") == 0.5:
        settings["deep_value_mix"] = Config.deep_value_mix
    return settings


SEARCH_VERSION = "v9.6"
SEARCH_FIELDS = frozenset({
    "slow_search_fraction", "deep_fraction", "deep_final_fraction",
    "deep_ramp_games", "critical_multiplier", "deep_cost_limit", "deep_floor",
})
HOT_FIELDS = SEARCH_FIELDS | {
    "learning_rate", "temperature", "deep_value_mix", "inference_model_limit", "evaluation_share",
}


ARCH_FIELDS = (
    "width",
    "layers",
    "heads",
    "expansion",
    "relation_width",
    "value_width",
    "value_heads",
    "aux_width",
    "unit_width",
)


def default_qkv_grad_limit(width: int) -> float:
    """256 维及以下沿用 0.05；更宽主干按 sqrt(width/256) 等比放宽逐样本二范数限幅。"""
    return 0.05 if width <= 256 else 0.05 * math.sqrt(width / 256)


@dataclass
class Config:
    width: int = 256
    layers: int = 6
    heads: int = 8
    expansion: int = 4
    relation_width: int = 32
    value_width: int = 128
    value_heads: int = 1
    aux_width: int = 64
    unit_width: int = 0
    workers: int = 8
    games_per_worker: int = 8
    simulations: int = 16
    slow_search_fraction: float = 0.25
    deep_fraction: float = 0.015625
    deep_final_fraction: float = 0.08
    deep_ramp_games: int = 512
    critical_multiplier: float = 3.0
    deep_cost_limit: float = 0.55
    deep_floor: float = 0.0078125
    local_step_limit: int = 4
    fast_simulations: int = 4
    fast_step_limit: int = 1
    endgame_fraction: float = 0.2
    course_fraction: float = 0.25
    depth: int = 2
    afterstate_turn: int = 0
    horizon_depth: int = 0
    horizon_candidates: int = 4
    horizon_scenarios: int = 2
    batch: int = 32
    inference_batch: int = 64
    inference_model_limit: int = 24
    wave_slots: int = 2
    record_window: int = 2
    max_graphs: int = 72
    frozen_capacity: int = 144
    weights_cache_mib: int = 256
    replay_compress: int = 1
    # 旧快照未保存此项时也在重建空池后启用。显式 0 保留时间顺序裁剪。
    replay_spread: int = 1
    opponent_window: int = 0
    sample_reuse: float = 2
    publish_updates: int = 128
    history_games: int = 64
    history_updates: int = 8192
    replay_games: int = 256
    replay_mib: int = 2048
    chunk_commands: int = 8
    warmup: int = 1
    warmup_games: int = 32
    warmup_positions: int = 512
    max_commands: int = 20000
    max_ply: int = 200
    bootstrap_weight: float = 0.25
    consistency_weight: float = 0.05
    deep_value_mix: float = 0.75
    history_fraction: float = 0.2
    learning_rate: float = 0.0003
    lr_decay: int = 1
    device: str = "cuda"
    seed: int = 12345
    seconds: float = 0
    games: int = 0
    updates: int = 0
    save_seconds: float = DEFAULT_SAVE_SECONDS
    evaluation_seconds: float = 14400
    evaluation_share: float = 0.15
    history_evaluation_games: int = 0
    temperature: float = 1
    value_temperature: float = 1.5

    @classmethod
    def fresh(cls):
        workers = min(8, cpu_limit())
        return cls(workers=workers, games_per_worker=(64 + workers - 1) // workers)

    @classmethod
    def from_checkpoint(cls, saved):
        if saved.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("仅支持 v9 检查点")
        return cls(**resume_settings(saved))

    def validate(self):
        for field in fields(self):
            v = getattr(self, field.name)
            if field.type in (int, float) and (
                not isinstance(v, (float, int))
                or isinstance(v, bool)
                or not math.isfinite(v)
                or v < 0
                or field.type is int
                and not isinstance(v, int)
            ):
                raise ValueError(f"{field.name} 需要有效的非负数")
        if (
            min(
                self.width,
                self.layers,
                self.heads,
                self.expansion,
                self.relation_width,
                self.value_width,
                self.value_heads,
                self.aux_width,
            )
            < 1
            or self.width % self.heads
            or self.width % self.value_heads
        ):
            raise ValueError("网络宽度、层数、头数与头部宽度须为正，宽度须能被头数与价值池化头数整除")
        if self.depth < 2:
            raise ValueError("搜索至少覆盖两个单方回合")
        if self.afterstate_turn not in (0, 1):
            raise ValueError("afterstate_turn 使用 1 开启或 0 关闭")
        if self.horizon_depth not in (0,) and not 2 <= self.horizon_depth <= 16:
            raise ValueError("horizon_depth 须为 0 或在 2 到 16 内")
        if not 2 <= self.horizon_candidates <= 16:
            raise ValueError("horizon_candidates 须在 2 到 16 内")
        if not 1 <= self.horizon_scenarios <= 8:
            raise ValueError("horizon_scenarios 须在 1 到 8 内")
        if self.warmup not in (0, 1) or self.lr_decay not in (0, 1):
            raise ValueError("warmup 和 lr_decay 使用 1 开启或 0 关闭")
        if self.replay_compress not in (0, 1, 2):
            raise ValueError("replay_compress 仅支持 0 原始、1 全量压缩、2 关系压缩")
        if self.replay_spread not in (0, 1):
            raise ValueError("replay_spread 仅支持 0 先进先出或 1 分散保留")
        if not 2 <= self.wave_slots <= 8:
            raise ValueError("wave_slots 须在 2 到 8 内")
        if not 1 <= self.record_window <= 8:
            raise ValueError("record_window 须在 1 到 8 内")
        if self.weights_cache_mib < 16:
            raise ValueError("weights_cache_mib 至少为 16")
        if self.opponent_window > 64:
            raise ValueError("opponent_window 至多为 64")
        if self.consistency_weight > 0.2:
            raise ValueError("一致性系数须在 0 到 0.2 内")
        if self.deep_value_mix > 1:
            raise ValueError("深搜回传混合比例须在 0 到 1 内")
        if not 1 <= self.value_temperature <= 2:
            raise ValueError("叶估值温度须在 1 到 2 内")
        if not 0.01 <= self.evaluation_share <= 1:
            raise ValueError("训练中评测占比上限须在 0.01 到 1 内")
        if max(self.slow_search_fraction, self.endgame_fraction) > 1:
            raise ValueError("策略搜索和残局比例须在 0 到 1 内")
        if self.course_fraction > 0.5:
            raise ValueError("人工课程占比须在 0 到 0.5 内")
        if not self.deep_fraction <= self.deep_final_fraction <= 1:
            raise ValueError("初始深搜比例不得高于成熟深搜比例，两者至多为 1")
        if not 0 < self.deep_cost_limit <= 1 or self.deep_floor > 1:
            raise ValueError("深搜算力目标须在 (0,1] 内，保底概率须在 [0,1] 内")
        if not 1 <= self.critical_multiplier <= 16:
            raise ValueError("关键局面深搜倍率须在 1 到 16 内")
        if not self.fast_step_limit <= self.local_step_limit < 96:
            raise ValueError("快搜上限不得超过局部搜索上限，局部搜索步数须小于 96")
        for k in (
            "workers",
            "warmup_games",
            "warmup_positions",
            "games_per_worker",
            "simulations",
            "fast_simulations",
            "fast_step_limit",
            "local_step_limit",
            "deep_ramp_games",
            "batch",
            "inference_batch",
            "inference_model_limit",
            "max_graphs",
            "frozen_capacity",
            "publish_updates",
            "history_games",
            "history_updates",
            "replay_games",
            "replay_mib",
            "chunk_commands",
            "max_commands",
            "learning_rate",
        ):
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} 必须为正")
        if (
            max(self.history_fraction, self.bootstrap_weight) > 1
            or self.history_evaluation_games % 2
        ):
            raise ValueError("混合比例和自举权重须在 0 到 1 内，历史评测局数须为偶数")
        if self.device not in DEVICES:
            raise ValueError("设备仅支持 cuda、xpu、tpu 或 cpu")
