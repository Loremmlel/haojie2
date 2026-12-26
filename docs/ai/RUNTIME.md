# 运行内核与双端对应

TS / Rust 游戏规则内核与四档手工 AI 保持对应。普通局训练采用单个训练进程、Rust 固定线程池与 PyTorch；方法见[普通局训练](TRAINING.md)，线程及恢复契约见[运行时架构](TRAINING-RUNTIME.md)。

## 规则内核

| 责任                 | TypeScript                    | Rust                                            |
| -------------------- | ----------------------------- | ----------------------------------------------- |
| 状态、实体与工作分支 | `src/engine/runtime/`         | `src/core/entities.rs`、`shared.rs`、`model.rs` |
| 几何、占位和路径     | `src/engine/core/geometry.ts` | `src/core/geometry.rs`                          |
| 命令预检和提交       | `src/engine/commands/`        | `src/commands/`、`core/command.rs`              |
| 召唤、合成和模式设置 | `src/engine/setup/`           | `src/setup/`                                    |
| 公开观察             | `src/ai/observation.ts`       | `src/setup/runtime.rs`                          |

TS 外部快照与内部拥有型局面分开；工作分支按写入需要分离实体和冷数据。Rust 使用 `Rc` 与写入前分离，正式快照导出保持隔离。语言内存机制可以不同，规则、命令顺序、候选域及随机消耗须保持对应。

输入不变、失败不部分提交。单位身份、原字段顺序、扩展字段、缺失与 null、历史回放与正式 RNG 语义继续保留。冲撞的 `transitUnitId` 记录实际穿行者；死亡记录、延迟效果、保护来源和时钟快照不能在分支之间互相污染。

定炮开炮资格在整次攻击入口校验，穿透路径内的命中不重新支付蓄力；全部命中结束后统一清空定炮蓄力。TS/Rust 共用这个资源边界，避免第一次命中清空后使后续命中被拒绝。

公开观察只包含白名单，禁止泄露 seed/rng、整份 Session 或未揭示选择。查询缓存只在当前只读局面内使用；新局面重新建立缓存。手工 AI 继续共用当前规则与独立概率模拟。

## 验证

四档手工 AI 与训练接口对应如下，Rust 路径以 `native/engine/src/` 为根。

| 责任                       | TypeScript                                   | Rust / Python                                                 |
| -------------------------- | -------------------------------------------- | ------------------------------------------------------------- |
| 局面评价、几何与威胁       | `src/ai/evaluation/`                         | `ai/evaluation.rs`、`spatial.rs`、`threats.rs`                |
| 极难集火分配和基地压力     | `src/ai/evaluation/exchange.ts`              | `ai/exchange.rs`                                              |
| 候选排序与分组             | `src/ai/planning/candidates.ts` 等           | `ai/candidates.rs`、`ranking.rs`、`settings.rs`               |
| 候选展开、束搜索、回应筛选 | `src/ai/planning/search.ts`                  | `ai/search.rs`                                                |
| 极难回合内期望极大极小树   | `src/ai/planning/turn-tree.ts`               | `ai/search/turn_tree.rs`                                      |
| 极难跨回合推演与成对估值   | `src/ai/planning/reply-tree.ts`              | `ai/search/reply_tree.rs`                                     |
| 概率展开与采样             | `src/ai/simulation/simulate.ts`              | `ai/distribution.rs`、`core/chance.rs`                        |
| 观察键与决策种子           | `src/ai/observation.ts`                      | `ai/keys.rs`                                                  |
| 回合预算与计划缓存         | `src/ai/budget.ts`、`planning/plan-cache.ts` | `ai/search.rs` 的 `teacher_next`                              |
| 无评分合法参数域           | `src/ai/classic/options.ts`                  | `commands/options.rs`                                         |
| 合法参数展开               | `src/ai/classic/parameters.ts`               | `learning/parameters.rs`                                      |
| 分层合法参数解码           | `src/ai/classic/decoder.ts`                  | `learning/decoder.rs`                                         |
| 实体关系几何               | `src/ai/classic/relations.ts`                | `learning/encoding/relations.rs`                              |
| 公开张量编码与进程内接口   | 新训练专用                                   | `learning/encoding.rs`、`ffi.rs`，`training/haojie/native.py` |
| 神经网络 PUCT 与搜索 RNG   | 新训练专用                                   | `learning/search.rs`、`random.rs`                             |
| 固定线程池与批量请求       | 新训练专用                                   | `learning/pool/`、`training/haojie/native_pool.py`            |
| BF16 推理、学习与运行协调  | 新训练专用                                   | `training/haojie/model.py`、`runtime/`                        |

手工 AI 的 ak1 键在两端流式计算 FNV-1a 64。空值、布尔、数字、UTF-8 字符串、数组、对象分别带 0 至 5 的类型标签，长度为小端 u64，数字为小端 binary64，零统一为正零。对象键按 UTF-8 字节排序，数组保持顺序。局面去重时 serial 归零，计划匹配保留 serial。场景、命令和抽样使用同一协议，取低 32 位作模拟种子。Arena 与 CLI 录像继续使用原版公开指纹。只读几何缓存随局面作用域释放，预览对象不误用原实体缓存。普通局老千仍参与手工评价、召唤候选和训练编码。

Rust 的权威 RNG、双方资源、手牌、光环、延迟区域与神龛暗选使用类型化字段。117 格占位使用 u128 位图，部署行和光环来源共享当前在场单位的索引，写入棋子时使本分支的索引失效。导出按 v2 结构还原双方数字键和实时部署行。普通局的 `receivedDamage` 也保留在 v2 的公开快照中，内核直接更新类型化的受伤记录。

只查询落点可达性时，TS `createPointAttackQuery` 逐格出队，Rust `PointAttackQuery` 用位图逐层展开同一四邻广搜。两端都从来源全部占格出发，敌方占格可到达但不继续扩展，敌方基地不作为普通落点。需要路径、方向、正面优先或反应顺序时保留有序前驱搜索。

关系通道 4、5 的基地目标按 TS `attackSearch` 的终点例外处理。Rust 在同一次扩展中单独记录是否可命中敌方基地，该位不进入后续层。反应来源快照或与棋子编号冲突的基地走完整目标查询。

TS 的 `createStateKeys` 与 Rust 的 `SearchState` 都按只读搜索快照复用局面键和计划指纹。候选与评价按局面复用行动窗口、属性、攻击路径、兵力估值和让路收益。基地及技能掩护只复用移动前的威胁与路线，每个相交的候选落点仍按新占位重算。

冲撞穿行时，手工 AI 和命令校验共用 TS `transitUnit` / Rust `movement::transit`，按公开的 `transitUnitId` 生成实际穿行者的续步，不受重叠棋子的排列影响；未决反应仍优先。

TS `inspectionQueries` 和 Rust `Queries` 都只服务一个只读局面。部署在同一占格索引上检查模板，返回的完整点域按行、列升序排列。Rust 的 `deployment_cells` 也用于证明是否存在落点，二号方可从末尾找见证。该见证只返回布尔值，不参与候选排序。

批量移动预检和可选落点共用 TS `createMoveQuery` / Rust `Queries::move_source`。Rust 按来源缓存移动资格与可达场，由在场单位列表持有占格索引。行动者、坐标、模式与资源的报错优先级与正式移动一致。普通移动按下、上、右、左建立可达场，预检只查询可达性，正式移动再还原路径。普通一步直接检查终点占位，按行序枚举步数上限内的格子，直线三格仍查完整路径。2×2 检查整块占位，冲撞仍须模拟伤害、弹出和能否离开重叠格。

TS `prepareCastPoints` 与 Rust `spells::points` 都先核实爆弹选择资格。无反制时，TS 用 `hasCastVictim` 逐点查询，Rust 在同一公开局面共用受击格列表。两端都让空区域直接通过，命中区域继续完整预检。结算仍按在场顺序和同一目标占格顺序生成伤害包，保留重叠目标，基地最后结算。

法术、十字浩劫与献祭炮共用 Rust `area_targets`，按敌我关系和占格过滤，再为命中者建立快照。TS `prepareSacrifice` 按施法方的前进方向对锚点纵坐标稳定排序，Rust `prepare_sacrifice` 按相同次序取第一个最小值。同排时均保留原目标顺序，路径、遮挡和支付条件不变。

攻击预检对应 TS `projectedAttacker`、`prepareAttack` 和 `inspectPreparedAttack`。Rust `options` 检查观察者权限，`Queries::inspect_attack` 在一次调用内完成模式投影、命中路径与后续预检。只有确认不影响冲撞出口、且不穿透的普通攻击，搜索才可在资格已足以证明合法时返回。完整预览仍在首次随机处报告不确定，穿透后果、概率分支与出口判断保持原流程。

训练的参数解码器在来源阶段只需证明至少有一条合法完整命令。爆弹先用首个落点调用完整合法性检查，未通过则枚举原点域。选择这张手牌后仍从第一个落点开始展开全部合法命令，保留坐标顺序和反制随机边界。

Rust 在同一只读棋盘缓存栈顶和逐行人数差。部署候选与 TS 共用实时部署行语义，特殊部署和地标保留完整落点判定。神经解码器只对无显式路径的普通攻击预筛距离，距离下界与 `attack_search` 共用双方足迹及射程上限。公开编码预建两方的阻挡格，穿透、反应快照、重复身份等情况按来源单独查询。

极难的 `exchange.ts` 和 `exchange.rs` 共用当前直攻、移动后射程、落点反击三项判断。两端都按棋盘顺序扫描可达格，同分时优先离目标基地较近的位置。部署搜索只调整合法候选的检查次序，实际行动照常由命令引擎结算。

跨回合窄搜索对双方都按 `commandPriority` / `command_priority` 选每组攻击的首个目标。命令非法时保留组内其他选择。两端按场景编号保存回合边界的只读状态、最近一次估值和累计分。延伸时复用这三个量，等所有候选都完成后再替换。场景按相同顺序计算成对差值和样本标准误，初选和决选分别固定参照路线。工作量不足时连同采纳的场景数一起保留上轮排名。

极难在网页、CLI 和原生独立评测中按每次行动 5 秒限时，目标工作量上限 6000。双端差分统一显式用 `work` 关闭计时截断，比较候选、评价分项、最终命令、计划和统计。原生 `classic-decide` 指定模拟数时用固定工作量，`classic-teacher` 可显式传 `mode: "work"`。生产评测沿用限时。

训练运行不需要 TS/Node，TS 用于网页和双端开发验收。训练使用条件解码与渐进扩宽，参数前缀不计入游戏树深度。普通局夹具按层比较全部可达前缀的阶段、焦点、候选顺序和叶子命令，并逐元素精确比较 FP32 实体关系特征。

来源节点只保留分组键对应的单位或手牌 ID；同一 U13 改判多张手牌时，单位来源不绑定第一张牌，具体手牌在动作层选择。两端遵守同一前缀规则，默认训练种子的第六个示范局覆盖第二张牌的命令追踪回归。

预检遇到首次随机效果时返回 `uncertain`。两端训练解码器在以下情况用公开局面继续展开概率分支，只有全部分支通过合法性检查才保留命令。最多 64 个叶、6 层实际分叉。概率带仅记录有多个非零区间的随机点，必定暴击不占用下一次免疫的分叉取值。展开上限按区间数计，恰好 64 个叶可以完整展开。超限时解码器排除该命令，手工 AI 的抽样回退和正式 RNG 沿用原有取值次序。

- 冲撞还要检查剩余步数能否返回空地。
- 穿透攻击中，前排阵亡可能缩短破碎名刀的实时射程，射手也可能在后续命中本回合已攻击的目标。未沉默的破碎名刀和已有攻击记录的未沉默射手都要检查。指定来向、逐格路径及 Rust 的路径存在性查询共用这一判定。
- 双献祭重铸先献祭未沉默的超级奶妈或至圣先师，且友方存在有效投石标记时，亡语治疗可能引爆标记，提前移除第二个祭品。检查反制和献祭的所有分支，进入普通抽牌池时已完成合法性判断。Rust 此处结束该分支，TS 参考实现固定后续抽牌并丢弃结果。

小屋召唤可能堵住穿行者的出口。主动攻击或死亡射击策反独行侠也可能令仍在移动模式的冲撞者落入友方禁区，即使之前没有 `transitUnitId`。训练解码器在这些候选的各个公开结果上重新检查穿行归属。后续普通小屋可放弃，免费弹出等其他反应优先。若仍须移动，至少要有一条四向续步在全部随机分支都能提交。允许撞死新随从后落脚，同时核对名刀和随机免疫。此检查只限制训练解码候选，正式命令与旧回放的裁判语义不变。

原生训练搜索在 Rust 中执行条件前缀上的 Gumbel 连续减半与内部 PUCT，v9 按成熟度、滚动前向工作量与关键局面选择快搜、局部搜索或深搜，深搜默认 16 次模拟、深度 2 个单方回合（96 步安全熔断），保留匹配的确定性子树。策略头按冻结版本在 Rust 本地对合法前缀评分。Python 正式入口只调度批量请求、学习、回放与记录。

每局的规则局面、搜索图与模拟 PCG64 固定归属一个 Rust 线程，默认 8 线程 × 8 局。Rust 按版本取出同类状态批、选择图桶并校验写入锁页缓冲，Python GPU 主线程在单条推理流上执行主干并整批回填 WDL 与策略投影，协调/I/O 线程复制正式记录、抽取回放及保存。保存先暂停、排空并通过屏障；恢复保留在途局面、worker/lane 映射、可继承子树与随机状态，从原命令起点及固定模型重算未完成搜索。

原生搜索在 Rust 内执行纯本地 PCG64、Lemire 有界整数与反变换指数采样（`-ln(u)`），随机流与舍入由单元测试及固定数值向量保护。

`scripts/native/engine/fixtures/` 保存规则夹具，`scripts/native/validate.ts` 统一执行两端规则差分（预检、成功/失败命令、完整后继、输入不可变和驻留状态恢复）、普通局编码/解码差分与教师对弈验证（支持 `--rules`、`--classic`、`--teacher` 选择性执行）。已有神龛规则夹具仍用于保证原游戏不退化；新训练只做普通局。

```sh
npm run native:rules:check
npm run native:test
npm run native:check
npm run native:build
npm run native:validate
```
