"""页面字段描述与训练配置共用默认值和校验。"""

import math
from dataclasses import asdict
from ..runtime.config import Config

# 名称、分组和范围只描述可操作参数，最终组合约束由 Config 检查。
FIELDS = [
    ("workers", "搜索线程", "并发与资源", 1, 128, 1, "Rust 工作线程数"),
    (
        "games_per_worker",
        "每线程并行局数",
        "并发与资源",
        1,
        128,
        1,
        "等待推理时继续推进其他对局",
    ),
    ("batch", "学习批量", "并发与资源", 1, 1024, 1, "每次更新消费的样本数"),
    (
        "inference_batch",
        "推理批量上限",
        "并发与资源",
        1,
        1024,
        1,
        "同版本、同操作一次前向最多处理的请求数",
    ),
    (
        "replay_mib",
        "回放内存 · MiB",
        "并发与资源",
        1,
        65536,
        256,
        "回放张量预算，超限淘汰旧局",
    ),
    (
        "replay_games",
        "回放局数上限",
        "并发与资源",
        1,
        4096,
        1,
        "与内存预算共同限制回放窗口",
    ),
    ("simulations", "深搜模拟次数", "搜索", 1, 4096, 1, "完整命令级 PUCT 预算"),
    ("fast_simulations", "快搜模拟次数", "搜索", 1, 4096, 1, "快搜保留实际轨迹"),
    ("full_fraction", "深搜比例", "搜索", 0, 1, 0.05, "深搜步形成策略监督"),
    ("depth", "搜索深度", "搜索", 1, 128, 1, "以完整命令计数"),
    ("temperature", "采样温度", "搜索", 0, 5, 0.1, "0 为选择访问次数最多的动作"),
    (
        "curriculum_fraction",
        "中局起点比例",
        "对照训练",
        0,
        1,
        0.05,
        "在自对弈中从已有公开局势另开一局的比例",
    ),
    (
        "reply_interval",
        "成对回应间隔",
        "对照训练",
        0,
        100000,
        1,
        "按命令序号抽取深搜位置，0 关闭周期抽查",
    ),
    (
        "confirm_reversals",
        "改招回应确认",
        "对照训练",
        0,
        1,
        1,
        "1 表示普通树内改招须获得两次完整回应支持才教回",
    ),
    (
        "turn_pairs",
        "跨回合情景对数",
        "对照训练",
        0,
        64,
        1,
        "0 沿用原树搜索，至少 2 对时从合法分支独立提议候选，用冻结策略走完对方回合",
    ),
    (
        "turn_screen",
        "首步估值筛选",
        "对照训练",
        0,
        2,
        0.01,
        "正数时先用叶子价值筛选候选，另抽八分之一安静局面跨回合探索",
    ),
    (
        "turn_candidates",
        "首步筛选候选数",
        "对照训练",
        2,
        64,
        1,
        "先用轻价值读出的不同完整命令数，决赛仍只续走两手",
    ),
    (
        "prefix_pair_fraction",
        "同前缀对照比例",
        "对照训练",
        0,
        1,
        0.05,
        "在首个完整命令的一处非强制前缀改选合法兄弟项，独立续走确认后学习这对选项。",
    ),
    (
        "trajectory_fraction",
        "快搜中的轨迹采样比例",
        "对照训练",
        0,
        1,
        0.05,
        "在自然自对弈的快搜位置从全体合法前缀抽样，由真实终局反馈给原策略。",
    ),
    (
        "freeze_board_value",
        "冻结棋盘价值头",
        "对照训练",
        0,
        1,
        1,
        "保留独立价值头的原权重，训练策略时共用同一把估值尺",
    ),
    (
        "audit_openings",
        "自然局逐谱审计",
        "对照训练",
        0,
        1,
        1,
        "1 表示自然自对弈逐条保存事前预测和实际命令",
    ),
    (
        "holdout_interval",
        "自然局留出间隔",
        "对照训练",
        2,
        1024,
        1,
        "按局号预留完整自然自对弈，用于独立检验",
    ),
    (
        "value_game_budget",
        "每局价值额度",
        "对照训练",
        0,
        512,
        1,
        "正数启用公开棋势残差与逐局价值学习。0 沿用原价值头。",
    ),
    (
        "learning_rate",
        "学习率",
        "学习与对手",
        0.000001,
        0.1,
        0.00001,
        "同步应用到 AdamW 参数组",
    ),
    (
        "sample_reuse",
        "样本复用额度",
        "学习与对手",
        0,
        100,
        0.5,
        "每个新样本提供的抽样次数",
    ),
    ("publish_updates", "模型发布间隔", "学习与对手", 1, 10000, 1, "单位：学习更新"),
    ("history_games", "历史入池间隔", "学习与对手", 1, 10000, 1, "单位：自然终局"),
    (
        "history_fraction",
        "历史对手比例",
        "学习与对手",
        0,
        1,
        0.05,
        "其余由当前自对弈和手工对手组成",
    ),
    (
        "teacher_fraction",
        "手工对手比例",
        "学习与对手",
        0,
        1,
        0.05,
        "与历史比例之和不超过 1",
    ),
    (
        "teacher_label_interval",
        "教师标注间隔",
        "学习与对手",
        0,
        10000,
        1,
        "按每局命令数抽取模型局面，请教师给出走法；0 为关闭",
    ),
    (
        "max_ply",
        "单方回合上限",
        "对局与目标",
        0,
        10000,
        1,
        "0 为关闭软截断，新分配局生效",
    ),
    (
        "full_game_fraction",
        "完整局比例",
        "对局与目标",
        0,
        1,
        0.05,
        "新分配局随机豁免回合上限",
    ),
    ("max_commands", "每局命令上限", "对局与目标", 1, 100000, 1, "超限保持未知结果"),
    (
        "calibration_games",
        "校准终局门槛",
        "对局与目标",
        5,
        10000,
        1,
        "仍需通过留出集检验",
    ),
    (
        "bootstrap_after_games",
        "自举终局门槛",
        "对局与目标",
        5,
        100000,
        1,
        "不小于校准门槛",
    ),
    (
        "bootstrap_weight",
        "截断价值权重",
        "对局与目标",
        0.01,
        1,
        0.05,
        "真实终局权重保持 1",
    ),
    (
        "chunk_commands",
        "样本打包间隔",
        "保存与停止",
        1,
        1024,
        1,
        "单位：命令；在内存打包",
    ),
    (
        "save_seconds",
        "自动保存 · 秒",
        "保存与停止",
        0,
        86400,
        30,
        "0 为只在正常停止时保存",
    ),
    (
        "seconds",
        "本次时限 · 秒",
        "保存与停止",
        0,
        604800,
        60,
        "0 为不限；每次继续重新计时",
    ),
    (
        "evaluation_seconds",
        "对弈评测间隔 · 秒",
        "定时评测",
        0,
        604800,
        60,
        "0 为关闭；每轮三档各 4 局，上一轮未结束时不重叠启动",
    ),
    ("games", "本次自然终局上限", "保存与停止", 0, 10000000, 1, "0 为不限"),
    ("updates", "本次更新上限", "保存与停止", 0, 100000000, 1, "0 为不限"),
    (
        "history_evaluation_games",
        "历史测评每个对手局数",
        "定时评测",
        0,
        1024,
        2,
        "偶数；0 关闭新轮次。每次历史归档对比首个与上一版本",
    ),
    (
        "warmup_games",
        "示范终局数",
        "新训练初始化",
        0,
        10000,
        1,
        "仅新建时可调整；未完成预训练时重启会重新采集示范",
    ),
    ("warmup_updates", "模仿更新次数", "新训练初始化", 0, 100000, 1, "仅新建时可调整"),
    ("seed", "训练随机种子", "新训练初始化", 0, 2**32 - 1, 1, "仅新建时可调整"),
]
INITIAL = {"seed", "warmup_games", "warmup_updates", "device"}


def defaults(recipe="classic"):
    return asdict(Config.fresh(recipe))


def schema():
    return [
        dict(
            key=k,
            label=label,
            group=group,
            min=low,
            max=high,
            step=step,
            help=help_text,
            integer=Config.__annotations__[k] is int,
            initial=k in INITIAL,
        )
        for k, label, group, low, high, step, help_text in FIELDS
    ]


def validate(values, previous=None):
    unknown = set(values) - set(defaults())
    if unknown:
        raise ValueError("未知参数：" + ", ".join(sorted(unknown)))
    recipe = values.get("recipe", (previous or {}).get("recipe", "classic"))
    config = {**defaults(recipe), **(previous or {}), **values}
    for field in schema():
        value = config[field["key"]]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not field["min"] <= value <= field["max"]
            or field["integer"]
            and int(value) != value
        ):
            raise ValueError(
                f"{field['label']}须为 {field['min']}–{field['max']} 范围内的"
                + ("整数" if field["integer"] else "数值")
            )
        if field["integer"]:
            config[field["key"]] = int(value)
    if config["device"] not in ("cuda", "cpu"):
        raise ValueError("设备仅支持 cuda 或 cpu")
    if previous and config["recipe"] != previous.get("recipe", "classic"):
        raise ValueError("续训须沿用原训练方案")
    if previous and bool(config["value_game_budget"]) != bool(
        previous.get("value_game_budget", 0)
    ):
        raise ValueError("切换价值头请另开新目录")
    if previous and any(config[k] != previous[k] for k in INITIAL):
        raise ValueError("随机种子、预训练和设备仅能在新建训练时修改")
    if config["workers"] * config["games_per_worker"] > 1024:
        raise ValueError("并行对局总数不能超过 1024")
    if config["teacher_fraction"] + config["history_fraction"] > 1:
        raise ValueError("历史对手比例与手工对手比例之和不能超过 1")
    Config(**config).validate()
    return config
