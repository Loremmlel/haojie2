# 命令行对局与可复现复盘

批量训练请使用独立的[常驻训练接口与教师对弈工具](ai/TRAINING.md)。本页的交互CLI继续承担人工操作、保存与复盘；训练工具直接共用底层引擎，不逐步保存Session，也不默认生成评分trace。

网页与CLI的新JSON采用“初始局面＋完整命令历史＋当前局面”，详见[增量存档](session/SAVES.md)。`--replay`同时支持新JSON及原JSONL；`--load`继续兼容旧v2快照。单独新建JSONL记录从当时局面开始，完整既有路线保留在JSON存档中。

不需要浏览器、服务器或模型API。CLI与页面共用`applyCommand`、存档格式、AI候选/评分/搜索，以及分配搜索预算的函数；并非另写一套简化规则。

```bash
npm ci
node --import tsx scripts/ai/play.ts --new --seed 20260907 --human 1 --difficulty extreme --save artifacts/my-match.json
```

可执先或后，难度为 `easy`、`medium`、`hard`、`extreme`（极难）。`--new` 明确创建新局并替换指定存档/回放，不带它会读取已有的 `--save`。使用 `--load` 可载入网页导出的 JSON。不要同时用浏览器或两个 CLI 进程改写同一存档。

## 操作

`show`查看9×13棋盘、棋子ID、阵营、坐标、生命、攻击、射程、剩余攻击、操作模式、蓄力和手牌。棋盘上的101表示P1的第01项棋子，真正命令使用列表里的稳定ID，例如`u7`；基地ID为`base-1`/`base-2`。

```text
skip-synthesis               不合成，进入正常召唤
synthesize sage u1 u2 u3 2 4  在合成窗口用3枚U21合成至圣先师并部署(2,4)
summon                       普通召唤一次
summon ultimate              支付人头进行终极召唤
begin                        完成抽取后进入行动阶段
play中的例子：
deploy c2 5 7                 部署手牌c2
move u7 5 8                   移动单位u7
attack u7 u9                  攻击或治疗目标
charge u7 attack              为攻击蓄力（也支持move/skill）
cast c20 u7                   对u7施放法术
equip c21 u7                  装备
finish u7                     提前结束该单位的连续攻击/移动模式
react pull                    无相勾牵引刚命中的目标（不带参数的react为放弃）
react u9                      结算死亡反应或伤害转化
react 5 6                     弹出或小屋召唤落点
end                          结束回合
```

`actions ID`显示引擎描述的能力和所需选点；`legal [ID]`列出经过验证的AI候选。**候选清单并不等于所有合法动作**，完整命令始终可以直接输入JSON，例如：

```json
{ "type": "skill", "unitId": "u7", "targetId": "u9", "x": 5, "y": 6 }
```

`go`让AI行动至下一人类决策点，`step`只执行一条AI命令。AI主动回合中触发人类奶妈死亡反应时，`go`会停下来；在人类回合中触发AI反应，仍需用`go`/`step`让其处理。不会抢走反应归属。`quit`退出；每步成功操作已保存，非法操作不写入半个结果。

无交互环境可逐条执行：

```bash
npm run play:cli -- --save artifacts/my-match.json --command 'show'
npm run play:cli -- --save artifacts/my-match.json --command 'go'
```

## 搜索与记录

CLI 省去观战延时，计算预算与页面一致。简单、中等、困难默认按回合共享固定工作量。极难默认 `--mode timed`，每次行动独立预算 5 秒，可用 `--ms 1000` 缩短。限时模式的搜索进度受机器负载影响。要复现选招可用 `--mode work`，需要限定工作量时再加 `--nodes 700`。重新打开 CLI 会重建内存中的回合预算和计划缓存。

存档旁会写入 `.jsonl` 回放。记录包含初始 Session、每条实际命令、操作方、前后公开指纹、事件及可选评分 trace。初始 Session 的真实随机状态供回放使用，与送给 AI 的公开观察分开。trace 列出候选顺序、分值分项、概率分支、策反/处决承载者和可达目标。候选的 `stage=reply` 在困难档采用完整回应均分，极难档混合压缩后的回合树评分（40%）和按同场收益波动调整的跨回合推演均分（60%）。`outcomes` 描述可执行计划末尾的概率分支。随机结果出现后以真实局面重算。

`stats.replyCandidates` 和 `replySamples` 分别记录首轮采用的路线数和每条入围路线采用的不同场景数。`replies` 统计已完成的初始回应，包含未被整轮采纳的轨迹。极难用 `replyFinalists` 记录最后参与比较的路线数，用 `counterSamples`、`deepSamples` 记录其中各路线向前延伸一轮、两轮的场景数（含提前终局）。每次延伸包括己方反击和对方的完整回应。行动阶段可用 `chanceExpansions` 和 `opposingExpansions` 查看随机结果和对方决策下的展开次数，`provenWin` 表示已在本回合搜索中验证所有概率分支都有胜招。

```bash
npm run play:cli -- --replay artifacts/my-match.jsonl
```

回放只执行记录中的命令，不重新调用AI；每一步校验前后指纹。不兼容的命令、被篡改的记录、与存档不一致的旧回放均明确报错，不覆盖旧记录。也支持读取仓库中压缩的`.jsonl.gz`实战记录。

`docs/playtests/cli-human-20260907.jsonl.gz`是开发中人工操作P1、与困难AI交手的记录，共214条实际指令（82条人工、132条AI），停在第11个己方回合，基地295/225，未决。压缩版保留命令、事件及校验指纹，省略冗长的候选分值；交互CLI的新记录仍提供候选trace。它用于定位决策问题，期间有代码修正和人工失误，**不计入冻结版本胜率比较**。

## 与冻结旧版本比较

本节及后续“生产预算审计”保留历史复现说明；相关基准脚本与 npm 命令已清理，执行前请切换到[固定版本 7fc8e85](https://github.com/Loremmlel/haojie2/tree/7fc8e85)。交互 CLI、保存及回放入口继续维护。

把可信旧源码中的`src/ai/index.ts`用esbuild打包成Node ESM，显式提供该文件；不要导入不可信的JavaScript。

```bash
# 从旧工作树构建；366bfe1与02db46e的AI代码相同。
./node_modules/.bin/esbuild ../old-haojie/src/ai/index.ts --bundle --platform=node --format=esm --outfile=artifacts/baseline.mjs
npm run bench:ai:compare -- /absolute/path/to/artifacts/baseline.mjs
```

比较默认是`AI_BUDGET=fixed`、种子7、42、20260907，并交换先后手。可用环境变量`AI_NODES`、`AI_PLIES`、`AI_SEEDS`、`AI_REPORT`调整计算节点、对局上限和报告路径；`AI_LEVELS=hard,hard`指定新旧难度，也可比较两边medium/easy。所有结果记录源码摘要、节点预算、真正胜者、未决状态和实际回放。达到上限一律记未决，不能按基地血量替代规则判胜。

同种子不意味着两种策略每回合永远抽相同牌：不同的暴击、死亡和改判会消耗不同次数的真实随机数。这是原游戏规则，不额外修改它来制造测试优势。

少量固定种子不是Elo，也不能证明与规则作者五五开。比较工具的作用是发现退步、行为异常和明显策略差距，之后再扩大独立种子组与真实人类对局。

## 生产预算审计

```bash
npm run bench:ai:audit -- artifacts/current-audit.json
# 只测相同9个保存局面，不跑自对弈
AI_AUDIT_POSITIONS_ONLY=1 npm run bench:ai:audit -- artifacts/positions.json
```

可提供一个**可信**冻结ESM作为第二个参数；它必须同时导出原版本的`decide`和`allocateBudget`，工具会拒绝只含planner的bundle，避免给旧代码套新预算而冒充生产对照。例如在已签出旧版本的目录里创建临时入口（不提交）：

```ts
export { decide } from './src/ai/search';
export { allocateBudget } from './src/ai/budget';
```

用esbuild打包后执行`npm run bench:ai:audit -- artifacts/old-audit.json /absolute/path/old-audit.mjs`。先结束其他重负载任务再测墙钟；本工具包含trace的诊断开销，不能代替具体浏览器/设备的性能验收。`selectedDepth`在新旧两边都按实际计划长度记录；旧`depth`与新`depth`定义不同，禁止直接把两列当作相同深度指标。

本轮人工对局见`docs/playtests/cli-manual-budget-20260908.jsonl.gz`，命令与事件可按上述`--replay`验证；它是开发过程中的人工选招记录，不算冻结版本胜率样本。

生产模式新旧对战必须为旧bundle同时导出原版`allocateBudget`（临时入口同上），否则工具会明确拒绝：

```bash
AI_BUDGET=production AI_SEEDS=7,42 AI_PLIES=24 AI_REPORT=artifacts/production-pairs npm run bench:ai:compare -- /absolute/path/old-audit.mjs
```

production模式忽略`AI_NODES`，每边各用原版/新版自己的分配器。fixed模式用同节点数与很大安全超时，只适合另列的固定工作量实验。当前比较摘要仍保留nodes字段作为fixed参数，阅读时必须结合budgetMode。本次冻结生产结果及逐局面证据见[历史记录](https://github.com/Loremmlel/haojie2/blob/d920e181dccb425c0a77d57b473fb98f45163b69/docs/ai/AI-BUDGET-AUDIT-2026-09-08.md)。

## 2026-09-15：结束前重新判断

CLI与页面统一拒绝直接复用缓存中的`end`。新的收尾检查及实际失误位置见[历史记录](https://github.com/Loremmlel/haojie2/blob/d920e181dccb425c0a77d57b473fb98f45163b69/docs/ai/AI-END-TURN-2026-09-15.md)。trace的`stage=end-turn`只和同表的回合结束分比较，不与`reply`或中途`static`分横比；对应`outcomes`包含一次仅供比较的结束回合投影，`line`是实际计划。`endTurnChecks/endTurnImproved`记录检查次数和是否补回收益。

冻结2026-09-15修复后或更晚版本作为生产对照时，临时bundle入口应同时导出该版本的缓存策略：

```ts
export { decide } from './src/ai/search';
export { allocateBudget } from './src/ai/budget';
export { cachedDecision } from './src/ai/plan-cache';
```

`compare.ts`与`audit.ts`对未导出`cachedDecision`的旧bundle保留原先的仅指纹缓存策略，不会把新版复核能力偷偷加到旧AI一侧。未改变历史回放的命令和指纹。

## 2.5合成回放

配方ID：`szf`、`sage`、`formless`、`slayer`、`citadel`、`firelord`、`archmage`。`materialIds`对场上材料配方使用棋子ID，`firelord`使用3张U28手牌ID。完整JSON也可调用`{type:"synthesize",recipeId,materialIds,x,y}`。只能在回合开始合成窗口使用；`legal`返回AI筛选过的合法选择，不代替所有可能的材料组合。

`cli-synthesis-20260917.jsonl`是13条命令的专用合成流程脚本，不是胜率或真人实战样本。9月17日之前的回放仍用各自记录时的规则提交验证，不能直接在2.5引擎上重写指纹。

## 3.0 神龛模式

```sh
npm run play:cli -- --new --rules shrine --seed 90 --human 1 --difficulty hard
npm run play:cli -- --replay docs/playtests/cli-shrine-20260918.jsonl
node --import tsx --test tests/shrine/integration.test.ts
```

`--rules classic|shrine`选择规则；原`--mode work|timed`仍只表示AI预算算法，二者独立。`show`显示公开的双方候选和锁定状态，不提前显示已锁定的选择；地标另列血量与休眠重建，永久光环另列状态。JSON命令覆盖全部能力。

新增快捷命令：`choose-shrine PLAYER KIND [odd|even]`（神龛s1..s16）；`finish-shrine-setup`；`activate-aura CARD`；`extra-summon ultimate|normal`；`choose-summons INDEX1 INDEX2`（从0编号）；`clock TARGET`；`shatter UNIT TARGET`。正负攻击可写 `attack UNIT TARGET heal|damage`；强夺主动能力用JSON的`ability`字段；自选用对应召唤JSON的`chosenKind`。

3名场上U13的光环合成：`synthesize laoqian ID1 ID2 ID3`，不填坐标；其他合成仍需X Y。当前82命令回放包括从真实种子90抽出的候选、双方秘密选择、(7,9)举旗入场、老千K、8个全局回合。后续动作来自固定预算AI，记录是真实规则PRNG结果，不是对作者胜率报告。旧2.5回放固定在ae797bf25cc7f25ad746a43662324c8a3ec4fe46验证，不覆盖旧指纹。
