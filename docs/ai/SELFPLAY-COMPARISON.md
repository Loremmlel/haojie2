# 普通局的搜索纠错与长期自对弈

目标是在完整《浩劫》规则下训练能持续自我改进的策略与价值网络。手工中档提供开局示范、疏采的候选和早期监督。每个合法条件分支都有机会被搜索采到。运行方案为 `comparison`，保存格式 v4，沿用现有实体编码和 12.14M 参数网络。旧运行使用 `classic` 和 v3。

## 普通局面怎样教回网络

例如，网络在本次候选中给移动 A 的完整概率最高，备选 B 是另一条路线。下面是 64 次深搜的实际流程。

1. 逐层贪心走法占一个候选位。其余位置沿合法的来源、动作、参数树按层抽样。每层提议分布为 75% 冻结网络加 25% 该层均匀分布，已抽过的路径移除。同一命令的已知别名合并。轮到教师抽查时可把中档建议放进一个候选位。64 次搜索最多比较四个不同命令。先完成抽样，再以冻结网络在本候选集内联合概率最高的命令作为 A。逐层贪心和联合概率排序可选出不同命令。
2. 候选达到四个时，先各搜八次。分支内使用带随机结果的 PUCT，相邻操作可能仍由同一玩家执行，回传按实际行动方处理。选出 A 以外筛选均值最高的 B。A、B 再各得到十六次访问，两边第 n 次根跃迁使用相同的模拟种子。根后的随机流和子树可以分岔。比较只用后面新增的回报。
3. 令 Δ 为 B 减 A 的平均回报，按根行动方计分。前、后半段同向且 `abs(Δ) >= 0.05` 时生成方向性监督。抽查到的普通根再用两个共同情景，沿已有手工 AI 的廉价续走策略走完己方本回合余手和对方回应，每个分支最多 480 个手工搜索工作单位。到终局取规则胜负，到相同回合边界取冻结网络价值。未走到边界的分支丢弃。两个完整情景都偏向同一手且平均差至少 0.05 时才采用回应结果。它与树标签相反时撤销标签，同向时平均两者，树内证据不足时可由回应提出方向。树访问有相关性，这些门槛是启发式判据。
4. 保留 A、B 的联合概率质量，把它们的相对分布按 `min(0.25, abs(Δ) / 2)` 向较好的一手移动，再按条件树分解为训练目标。例子中两条命令原先各占 10%，若 Δ 为 0.35，目标变为 A 占 8.25%、B 占 11.75%。旁边未比较的 80% 保留原概率。即使 B 原先只有极低先验，它也能分到可学习的概率质量。证据模糊时跳过搜索策略标签，训练对局允许继续探索。公开机会分支全部枚举并且都立即取胜时可直接教该命令。

比较使用同局冻结的行为权重。每 16 个自然终局可归档，长局期间也在发布时每隔至少 512 次更新归档，新局使用最近归档的行为权重。网络在叶子上仍可能对两条路犯同一种错。真实终局提供外部价值监督；独立留出局面和少量随机选 A/B 后的实际获胜情况用来核对方向。普通局中大部分决策使用 16 次廉价搜索，只有抽中的 25% 采用上述预算。

根合法抽样与低预算策略改进借鉴了 [Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html) 和 [Gumbel 搜索参考实现](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py)。本文的两轮比较、门槛和保留未比较质量是本仓实现。

## 终局与数值

- 预热使用中档完整示范，策略学实际选择，价值学真实胜负。预先按整局分配留出集。自对弈阶段以真实终局训练价值；达到资源上限的记录保留 unknown。每批保留少量示范锚点，出发于自然开局的自对弈累计 128 个真实终局后进一步减弱。价值损失按全批归一，重复抽到少量终局的优先权随回放中不同来源的局数增加。
- 一部分自对弈从真实示范或自对弈棋谱的第 64、256、768、1536 条命令之后继续，重新抽取未来规则随机种子。最多保留 96 个起点。课程局直接走到自然结束或命令硬上限；其胜负与自然开局自对弈分别计数。留出局不会提供课程起点或教师锚点。
- 自然结束的训练局还会保留真实胜负和最近的一个局面。长局可另存第 64、256 条命令之后的两个较早局面，回放张量被淘汰后，开中盘也能学到该局真实结果。最多 32 个来源，先均匀选来源，再在局内选一个位置。同一原棋谱切出的课程局共用一个来源位，已保存的自然开局优先。续训后的新批次可留一题价值监督。来源很少时每四批才用一题，手工示范价值权重为 0.25。训练局和价值诊断的整局留出集分别保存。
- BF16 策略头先在最后的隐藏层减去同组第一个合法选项，再做标量投影。补偿 AdamW 为参数和两组动量各存 BF16 舍入余量，每次更新累积微小变化；计步为整数。老检查点可单独导入权重开新线，首次更新重新计数。

## 3060 启动、交接和恢复

旧的 comparison 存档保留原价值训练方式。要从其中一个恢复点做逐局限额对照，给新目录传入 `--fork-from 旧目录/checkpoint.pt --value-game-budget 32 --curriculum-fraction 0.2 --full-game-fraction 0.8`。新线继承策略与主干、教师示例、课程起点和训练用真实胜负，重新初始化价值最后一层、优化器和更新计数。已消费的逐局额度随存档保存，恢复命令仍是 `run --resume --directory 新目录`。

限额模式下，真实胜负单独按局进入价值训练，每个保存局面最多轮用四次，每个终局记录最多用给定额度。主回放继续学习搜索策略与两回合后的公开变化。价值以双方公开的基地血量差和在场单位数差作为起点，网络可以学出正负两向的修正。真实自然局监督稀少时，对修正幅度加轻量约束。在运行命令末尾可多次附加 `--forecast-reference 名称 冻结权重.pt`，把各参照与行为网络在同一自然局面上的预测事前登记。整局收盘后，`inspect-run` 的 `prequential.opening.paired` 给出每盘等权的误差，并单列只读公开棋势的 `public_only`。

如需比较平滑后的棋手，运行 `python -m training.haojie average-weights --directory 运行目录 --output 新文件.pt`。命令在 CPU 上平均当前保存点及此前最近三个不同历史版本，按原 BF16 精度产生一个可供 `evaluate --checkpoint` 使用的权重文件，并打印这四个步数。正式续训仍使用该运行的完整恢复点。

在仓库根目录执行。v4 的新建默认值采用 8×12 在途局面、推理批量 64、学习批量 16、深度 32、学习率 0.00006、样本复用 1.5 和 6 GiB 主机回放。先收集 20 盘自然结束的中档示范并做 768 次模仿更新。预约半数自然开局免 80 单方回合截断；自对弈另有半数概率从课程起点开始。默认关闭后台棋力评测。首条命令需要已有的早期历史权重和一个新目录。

```powershell
./training/.venv/Scripts/python.exe -m training.haojie run --recipe comparison --init-weights 'artifacts/training/训练-20261108234645/models/model-00003072.pt' --directory 'artifacts/training/普通局-新运行' --seed 20261122 --seconds 28800
```

已保存的运行从其实际目录继续。秒数、更新数和局数上限按本次启动计算。每次正常退出等待滚动保存完成。

```powershell
./training/.venv/Scripts/python.exe -m training.haojie run --resume --directory 'artifacts/training/普通局对照-20261122' --seconds 28800
./training/.venv/Scripts/python.exe -m training.haojie export-run --directory 'artifacts/training/普通局对照-20261122' --output 'artifacts/haojie-handoff.zip'
```

交接时按顺序让一台机器保存停止，导出最新包，再让另一台恢复。包内有滚动检查点、它引用的历史模型、审计记录、Python 和原生源码、锁定依赖及笔记本。Colab 选择支持硬件 BF16 的 GPU，将包放入自己的 Drive，依次执行笔记本单元。代码和 Linux 构建放在 VM，运行目录放在 Drive，每 15 分钟保存。换回本机时，把笔记本导出的新包解压到一个新目录，使用包中的源码和 `run/` 继续，Windows 先构建本机 DLL。内存回放重建，已结算更新、优化器余量、行为版本、保留样例及自对弈在途局从保存点延续。示范收集或模仿阶段若中断，需要重新收集示范以重建回放。[Colab 笔记本](../../training/colab/continue.ipynb) · [Colab 运行时说明](https://research.google.com/colaboratory/faq.html)

从 Colab 返回时，也可以在原仓库的 PowerShell 中用以下命令启动交接包里的代码。把下载的包放到示例位置，并选择一个新的解压目录。

```powershell
$trainPython = (Resolve-Path './training/.venv/Scripts/python.exe').Path
& $trainPython -m zipfile -e './artifacts/colab-return.zip' './artifacts/colab-return-run'
Push-Location './artifacts/colab-return-run'
cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
if ($LASTEXITCODE -eq 0) { & $trainPython -m training.haojie run --resume --directory run --seconds 28800 }
Pop-Location
```

## 决定下一轮算力花在哪里

```powershell
./training/.venv/Scripts/python.exe -m training.haojie inspect-run --directory 'artifacts/training/普通局对照-20261122' --baseline 'artifacts/training/训练-20261108234645/models/model-00003072.pt' --output 'artifacts/haojie-inspect.json'
```

1. 查看 `opening_self_terminal`、`curriculum_terminal`、`value_holdout_games` 和 `policy_positions` 的增量。优化器步数、样本重复读取次数和独立自然终局各用各的单位。
2. `inspect-run` 在相同留出局面上比较早期与当前冻结价值的 Brier 误差，越低越好。先按局内平均再跨局平均，示范和自然开局自对弈分开。`extreme_fraction` 统计预测胜率在 1% 以内或 99% 以上的比例。
   自对弈还在早段（至第 10 单方回合）、中段（至第 40 单方回合）、后段各登记首个合格普通根的行为网络预测。真实收盘后写入 `value-forecasts.jsonl`，截断记 unknown。诊断的 `prequential` 按来源和阶段给出事前预测误差。复用原搜索的神经前向即可取得这些数据。
3. `comparison_joint_roots` 统计普通落子阶段、无待处理效果且根转移均未观测到终局的对照，`comparison_lower_prior_wins` 统计其中搜索选中严格较低联合先验的 B。自然开局的少量分歧、原始命令和目标保存在 `comparison-examples.jsonl`。诊断重放同一局面，分别给出初始、行为与当前网络对 B 的相对概率。例子按发生顺序抽取，用来查教回链路。若多数标签偏好 B 而网络持续远离 B，先查目标幅度、行为版本滞后和示范权重。
4. `comparison-trials.jsonl` 记录预先选中完整自对弈的首次合格分歧，A/B 随机走其一，独立列出后续规则胜负及来源。可给诊断增加 `--continuation-games 6 --scenarios 2 --max-commands 3000`，对最先出现的六盘不同自对弈的分歧分别走两个共同新种子，两个分支都交给同档中等手工策略续走。只有两边都结束的情景可作配对胜负比较。它测量特定后续策略下改变第一手的效果。
5. 等自然开局终局积累、价值误差与独立分歧结果改善，再为跨代冻结模型预留少量等预算换边对局。超越人类的最终尺度需要固定用时、规则版本和人类水平的外部对手。扩大 GPU 时先比较每小时普通纠错、自然开局真实终局和 CPU 规则吞吐。
