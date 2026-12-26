# 命令行对局与可复现复盘

交互 CLI 用于人工操作、保存与复盘。批量自对弈、冻结权重与独立评测见[训练入口](../training/README.md)。

网页与CLI的新JSON采用“初始局面＋完整命令历史＋当前局面”，详见[增量存档](session/SAVES.md)。`--replay`同时支持新JSON及原JSONL；`--load`继续兼容旧v2快照。单独新建JSONL记录从当时局面开始，完整既有路线保留在JSON存档中。

不需要浏览器、服务器或模型API。CLI与页面共用`applyCommand`、存档格式、AI候选/评分/搜索，以及分配搜索预算的函数；并非另写一套简化规则。

```bash
npm ci
node --import tsx scripts/ai/play.ts --new --seed 20260907 --human 1 --difficulty extreme --save artifacts/my-match.json
```

可执先或后，难度为 `easy`、`medium`、`hard`、`extreme`（极难）。`--new` 明确创建新局并替换指定存档/回放，不带它会读取已有的 `--save`。使用 `--load` 可载入网页导出的 JSON。不要同时用浏览器或两个 CLI 进程改写同一存档。

## 操作

JSON 存档、临时写入路径和 JSONL 录像须分开。续录仅接受 CLI 的 JSONL 录像，除逐步检查原公开指纹外，还核对末尾完整权威局面，包括随机状态和暗选。只读取同路径旧存档不会将其转存。用 `legal` 查看候选时，规划器只接收公开观察，展示前由本地引擎检查。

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

CLI 和页面都会在结束回合前重新决策。trace 的 `stage=end-turn` 只和同表的回合结束分比较。`outcomes` 包含用于比较的结束回合投影，`line` 是实际计划。`endTurnChecks` 和 `endTurnImproved` 记录检查次数与补回收益的次数。

## 当前回放与历史复现

当前规则的 79 步回放可直接运行。

```sh
npm run play:cli -- --replay docs/playtests/current/cli-feedback5-20260923.jsonl
```

- 早期人工对局、合成与神龛等录像按各自的规则版本验证。文件和版本对应关系见[历史回放工作流](../.github/workflows/history.yml)，保留原始指纹与未决结果。
- 旧版 AI 对比与预算审计脚本已退役。复现实验请使用[原版命令和配套源码](https://github.com/Loremmlel/haojie2/blob/7fc8e85/docs/CLI.md)。原始分析见[生产预算审计](https://github.com/Loremmlel/haojie2/blob/d920e181dccb425c0a77d57b473fb98f45163b69/docs/ai/AI-BUDGET-AUDIT-2026-09-08.md)和[回合结束复核](https://github.com/Loremmlel/haojie2/blob/d920e181dccb425c0a77d57b473fb98f45163b69/docs/ai/AI-END-TURN-2026-09-15.md)。

## 合成

棋盘材料配方使用棋子 ID，`firelord` 使用 3 张 U28 手牌 ID。配方有 `szf`、`sage`、`formless`、`slayer`、`citadel`、`firelord`、`archmage`，另有下文的 `laoqian`。只能在回合开始的合成窗口使用。`legal` 只列出 AI 筛选的组合，也可直接输入含 `recipeId` 和 `materialIds` 的 `synthesize` 命令。

## 3.0 神龛模式

```sh
npm run play:cli -- --new --rules shrine --seed 90 --human 1 --difficulty hard --save artifacts/shrine-match.json
node --import tsx --test tests/shrine/integration.test.ts
```

`--rules classic|shrine`选择规则；原`--mode work|timed`仍只表示AI预算算法，二者独立。`show`显示公开的双方候选和锁定状态，不提前显示已锁定的选择；地标另列血量与休眠重建，永久光环另列状态。JSON命令覆盖全部能力。

新增快捷命令：`choose-shrine PLAYER KIND [odd|even]`（神龛s1..s16）；`finish-shrine-setup`；`activate-aura CARD`；`extra-summon ultimate|normal`；`choose-summons INDEX1 INDEX2`（从0编号）；`clock TARGET`；`shatter UNIT TARGET`。正负攻击可写 `attack UNIT TARGET heal|damage`；强夺主动能力用JSON的`ability`字段；自选用对应召唤JSON的`chosenKind`。

3 名场上 U13 的光环合成使用 `synthesize laoqian ID1 ID2 ID3`，不填坐标。其他合成仍需 X Y。
