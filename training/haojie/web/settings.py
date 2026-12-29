"""页面字段描述与训练配置共用默认值和校验。"""

import math
from dataclasses import asdict
from ..runtime.config import ARCH_FIELDS, DEVICES, Config, HOT_FIELDS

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
        "同版本每批状态编码请求数上限，条件策略在 Rust 本地执行",
    ),
    (
        "inference_model_limit",
        "冻结推理模型上限",
        "并发与资源",
        1,
        128,
        1,
        "设备上的冻结权重槽数。超出后复用槽位，频繁换入时可在线调高",
    ),
    (
        "wave_slots",
        "异步推理波槽数",
        "并发与资源",
        2,
        8,
        1,
        "GPU 推理在途槽位数；高并发大卡建议 3–4",
    ),
    (
        "record_window",
        "每局未确认记录窗口",
        "并发与资源",
        1,
        8,
        1,
        "允许单局提前推进的命令数；高核数环境建议 4–8",
    ),
    (
        "max_graphs",
        "主状态图缓存上限",
        "并发与资源",
        1,
        1024,
        16,
        "发布与大批量推理的 CUDA / HIP 图桶 LRU 上限",
    ),
    (
        "frozen_capacity",
        "冻结小批图缓存上限",
        "并发与资源",
        1,
        1024,
        16,
        "小批量冻结模型的 CUDA / HIP 图缓存上限",
    ),
    (
        "weights_cache_mib",
        "历史权重 CPU 缓存 · MiB",
        "并发与资源",
        16,
        65536,
        256,
        "常驻主机内存的历史归档权重缓存上限",
    ),
    (
        "replay_compress",
        "回放压缩方式",
        "并发与资源",
        0,
        2,
        1,
        "0 存原始数据，1 用 zlib 压缩，2 仅压缩关系矩阵并按原始容量淘汰，需 Zstandard",
    ),
    (
        "replay_spread",
        "分散保留长局片段",
        "并发与资源",
        0,
        1,
        1,
        "0 先裁最老片段，1 对标准局的旧片段按间距逐级减半，优先保留最近四个半回合。会改变抽样分布",
    ),
    (
        "replay_mib",
        "回放内存 · MiB",
        "并发与资源",
        1,
        131072,
        256,
        "回放张量预算，超限淘汰旧局",
    ),
    (
        "replay_games",
        "回放局数上限",
        "并发与资源",
        1,
        8192,
        1,
        "与内存预算共同限制回放窗口",
    ),
    ("simulations", "每步模拟预算", "搜索", 1, 4096, 1, "根候选共用的连续减半预算"),
    ("slow_search_fraction", "策略搜索总比例", "搜索", 0, 1, 0.01, "局部搜索与深搜合计，剩余使用快搜。确定胜招独立监督"),
    ("deep_fraction", "初始深搜比例", "搜索", 0, 1, 0.000125, "占全部正式根，默认 1/64，受策略搜索总比例限制"),
    ("deep_final_fraction", "成熟深搜比例", "搜索", 0, 1, 0.001, "随完整开局自然终局数线性提升，须不低于初始值"),
    ("deep_ramp_games", "深搜成熟局数", "搜索", 1, 1000000, 1, "达到此局数后用成熟比例，排除分叉、人工课程和截断"),
    ("critical_multiplier", "关键局面深搜倍率", "搜索", 1, 16, 0.25, "前 10 个单方回合的普通学习根取一半增量，关键根用完整倍率。两者不叠加，均受策略总额限制"),
    ("deep_cost_limit", "深搜算力目标", "搜索", 0.01, 1, 0.01, "按实际批次与填充估算前向工作量，超额降低新根深搜率，1 关闭护栏"),
    ("deep_floor", "深搜保底概率", "搜索", 0, 1, 0.0000625, "不超过阶段目标和策略总额，关键根保底同样乘关键倍率"),
    ("local_step_limit", "局部搜索决策上限", "搜索", 1, 95, 1, "只计多选决策，普通策略权重按搜索质量取 0.25–1"),
    ("fast_simulations", "快搜模拟数", "搜索", 1, 4096, 1, "不超过正式模拟预算"),
    ("fast_step_limit", "快搜决策上限", "搜索", 1, 95, 1, "只计多选决策，不超过局部搜索决策上限"),
    ("endgame_fraction", "自产残局比例", "对局与目标", 0, 1, 0.05, "自然终局前 2–16 回合，新局独立结算，0 关闭"),
    ("course_fraction", "低血量课程上限", "对局与目标", 0, 0.5, 0.01, "限制并行与回放份额，随完整开局终局数退火，人工局不计毕业"),
    ("width", "网络宽度", "新训练初始化", 1, 4096, 1, "须能被注意力头数与价值池化头数整除"),
    ("layers", "编码层数", "新训练初始化", 1, 64, 1, "实体主干层数"),
    ("heads", "注意力头数", "新训练初始化", 1, 128, 1, "每层注意力头数"),
    ("expansion", "前馈扩展倍率", "新训练初始化", 1, 16, 1, "主干 FFN 隐藏宽度相对主干宽度的倍率"),
    ("relation_width", "关系偏置隐藏宽度", "新训练初始化", 1, 512, 16, "16 维棋盘关系投影到各层注意力偏置的隐藏宽"),
    ("value_width", "价值头隐藏宽度", "新训练初始化", 1, 2048, 64, "价值 MLP 隐藏层宽度"),
    ("value_heads", "价值池化头数", "新训练初始化", 1, 32, 1, "在场单位注意力池化头数，须整除网络宽度"),
    ("aux_width", "全局辅助头宽度", "新训练初始化", 1, 1024, 32, "全局 4 维辅助预测 MLP 隐藏宽"),
    ("unit_width", "逐单位头隐藏宽度", "新训练初始化", 0, 1024, 32, "0 沿用单层线性；正数启用两层 GELU MLP"),
    ("warmup_games", "冷启动自然终局", "新训练初始化", 1, 100000, 1, "仅裁判确定结果的棋局"),
    ("warmup_positions", "冷启动真值位置", "新训练初始化", 1, 10000000, 1, "去重后的已学真值位置"),
    ("lr_decay", "学习率阶梯衰减", "学习与对手", 0, 1, 1, "10 万步乘 1/3，30 万步乘 1/10。0 为恒定"),
    ("consistency_weight", "在途一致性权重", "对局与目标", 0, 0.2, 0.01, "收到 t+2 后等权使用 t+1 至 t+6 可用估值。标准开局先校准网络胜负比，分叉局沿用原值。0 关闭"),
    ("deep_value_mix", "深搜回传混合比例", "对局与目标", 0, 1, 0.05,
     "每个未来回合单独混合，保留和棋概率。0 仅用多步首根估值，1 有深搜时用该回合的深搜均值"),
    (
        "warmup",
        "自动冷启动",
        "新训练初始化",
        0,
        1,
        1,
        "随机初始权重先用轻预算，获得价值监督后自动切回目标配置",
    ),
    ("depth", "搜索回合数", "搜索", 2, 128, 1, "以单方回合计，另设 96 条命令熔断"),
    ("afterstate_turn", "回合末 Afterstate 模式", "搜索", 0, 1, 1, "1 在非关键根按单回合末截断估值，关键根保留完整跨回合验证"),
    ("horizon_depth", "长视野批推回合数", "搜索", 0, 16, 1, "0 关闭；正数对 Top-k 根候选做 CRN 配对 0-搜索策略贪心长视野前瞻"),
    ("horizon_candidates", "长视野批推候选数", "搜索", 2, 16, 1, "S2 长视野阶段前瞻的 Top-k 根候选数"),
    ("horizon_scenarios", "长视野配对随机带数", "搜索", 1, 8, 1, "S2 各候选共享的 CRN 对手抽牌随机带数量"),
    ("temperature", "采样温度", "搜索", 0, 5, 0.1, "在线生效，0 关闭根 Gumbel 噪声"),
    ("value_temperature", "叶估值温度", "搜索", 1, 2, 0.1,
     "1 关闭校准，均势区不变。修改后重新累计搜索和价值监控，不改变采样温度"),
    (
        "learning_rate",
        "学习率",
        "学习与对手",
        0.000001,
        0.1,
        0.00001,
        "基础学习率，热更新后仍按已选阶段衰减",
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
        "history_updates",
        "历史入池更新间隔",
        "学习与对手",
        1,
        1000000,
        1,
        "距上次归档的学习更新数，在下一次权重发布时入池",
    ),
    (
        "history_fraction",
        "历史对手比例",
        "学习与对手",
        0,
        1,
        0.05,
        "其余对局由当前模型自对弈",
    ),
    (
        "opponent_window",
        "历史对手并发窗口",
        "学习与对手",
        0,
        64,
        1,
        "0 为逐局随机抽全池；正数按窗口集中激活少数历史版本以提升合批率",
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
    ("max_commands", "每局命令上限", "对局与目标", 1, 100000, 1, "超限保持未知结果"),
    (
        "bootstrap_weight",
        "截断价值权重",
        "对局与目标",
        0,
        1,
        0.05,
        "0 关闭截断局的价值监督",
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
        "0 为关闭。每次开训重新计时，每轮三档各 4 局，停训同步停止",
    ),
    (
        "evaluation_share",
        "训练中评测占比上限",
        "定时评测",
        0.01,
        1,
        0.01,
        "手工与历史评测共用设备执行线程的时间比例，0.15 为 15%，1 不限速。独立评测不受影响",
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
    ("seed", "训练随机种子", "新训练初始化", 0, 2**32 - 1, 1, "仅新建时可调整"),
]
INITIAL = {"seed", "warmup", "warmup_games", "warmup_positions", *ARCH_FIELDS}


def defaults():
    return asdict(Config.fresh())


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
            hot=k in HOT_FIELDS,
        )
        for k, label, group, low, high, step, help_text in FIELDS
    ]


def validate(values, previous=None, *, resume=False):
    base = defaults()
    unknown = set(values) - set(base)
    if unknown:
        raise ValueError("未知参数：" + ", ".join(sorted(unknown)))
    config = {**base, **(previous or {}), **values}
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
    if config["device"] not in DEVICES:
        raise ValueError("设备仅支持 cuda、xpu、tpu 或 cpu")
    if previous and not resume and config["device"] != previous.get("device", base["device"]):
        raise ValueError("请先保存停止，再选择续训设备")
    if previous and any(config[k] != previous.get(k, base[k]) for k in INITIAL):
        raise ValueError("网络架构、随机种子和冷启动开关仅能在新建训练时修改")
    if config["workers"] * config["games_per_worker"] > 2048:
        raise ValueError("并行对局总数不能超过 2048")
    Config(**config).validate()
    return config
