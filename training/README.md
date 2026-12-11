# 普通局纯自对弈训练

v7 从随机权重开始，由 Rust 推进普通局与公开信息搜索。默认网络宽 256、6 层、8 个注意力头。新建可用 `--width 384 --layers 6 --heads 8` 切换架构，续训须与保存配置相符。训练、评测和权重平均只接受 v7。

## 安装

在仓库根目录执行。需要 Python 3.12、rustup 和平台链接器，Rust 工具链由 [rust-toolchain.toml](../rust-toolchain.toml) 指定。安装依赖后，正式训练不需要 Node、V8、C++ 宿主或 LibTorch 开发包。

```powershell
python -m venv training/.venv
training/.venv/Scripts/python.exe -m pip install -r training/requirements.txt
cargo build --locked --release --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
```

PyTorch 请使用与本机驱动匹配的 [官方安装命令](https://pytorch.org/get-started/locally/)。安装后用以下命令确认实际设备：

```powershell
training/.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
```

Linux 对应使用 `training/.venv/bin/python`。规则库默认为 `artifacts/native-target/release/haojie_native.dll` 或 `libhaojie_native.so`，自定义路径用 `HAOJIE_ENGINE`。CPU 功能验收可显式选择 `--device cpu`。

## 运行与恢复

在仓库根目录运行。新建时选择空目录，续训时使用同一目录。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/selfplay-v6
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/selfplay-v6 --resume
training/.venv/Scripts/python.exe -B -m training.haojie web --port 8765
```

控制台监听本机 8765 端口。学习率、温度和冻结推理模型上限可在线应用。新训练的上限默认 16，显存紧张时可用 `--inference-model-limit 6` 调低，已有检查点沿用保存的设置。线程数、批量、搜索预算等变更会保存并重启，在途棋局继续，内存回放重新采集。Ctrl+C 或运行目录中的 `STOP` 会请求正常保存。命令行续训前移除本次创建的 `STOP`。

默认 8 个线程、每线程 8 局（共 64 局），正式搜索每步 16 次模拟，深度 2 个单方回合。`--workers`、`--games-per-worker`、`--simulations`、`--depth` 分别调整这四项。学习批量为 32，样本复用为 2，推理微批上限为 64。每局每 32 条命令交付一批样本，每 128 次更新发布模型，默认关闭后台自动历史模型对弈（`--history-evaluation-games 0`）。当前席位在新搜索根使用最新发布版本。预设 20% 历史模型对局，正式上限为 200 ply 与 20,000 条命令。

随机权重新训练在冷启动期默认集中跑最多 24 局，以最多 4 次模拟、单步浅展快速推进至真实自然终局，保持正式回合上限（默认 200 ply）。累计结束 8 局且已学习 64 个正价值权重样本后，自动切回正式 2-ply 预算、补满 64 局并发、清零冷启动积压采样信用，并发布归档首个历史基线（冷启动残留对局在自然结束前保持浅展预算）。控制台状态栏和 `status.json` 展示当前进度。可用 `--warmup 0` 关闭，续训保留阶段与在途根的预算。

## 保存与评测

`checkpoint.pt` 使用 `haojie-selfplay-training-v6`，保存 BF16 网络、FP32 主权重、AdamW 动量、随机状态、在途棋局及可继承子树。回放留在内存并按步无损压缩，容量默认 256 局和 2048 MiB。状态文件 `status.json` 的 `replay_sources` 分别记录真终局、截断局和在途局贡献的棋局数、不同位置数、抽样次数与累计价值权重。`--seconds`、`--updates`、`--games` 可限制本次运行。

`models/` 存放已归档权重。续训和 `--init-weights` 使用 v6，独立评测支持 v5/v6 检查点及冻结权重，也可选择 easy、medium 或 hard。限时与截断均保留未知胜负。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie evaluate --checkpoint artifacts/selfplay-v6/checkpoint.pt --opponent easy --output artifacts/selfplay-v6/easy.jsonl --games 4
```

## 验证与基准

```powershell
npm run native:test
npm run native:validate -- --classic
npm run training:web:build
npm run test:training-ui
training/.venv/Scripts/python.exe -B -m unittest discover -s training/tests -v
training/.venv/Scripts/python.exe -B -m training.tests.bench_pipeline --checkpoint artifacts/selfplay-v6/checkpoint.pt --output artifacts/selfplay-v6-benchmark --tasks 128 --commands 8 --trials 1
```

基准冻结反馈可供同一代网络、相同起点和预算重复比较。算法、存储与指标分别见[训练设计](../docs/ai/TRAINING.md)、[运行时](../docs/ai/TRAINING-RUNTIME.md)和[控制台](../docs/ai/TRAINING-WEB.md)。

中盘基准从检查点选择 16 个至少走到第 4 ply 的在途局面。各组固定来源回放、起点、搜索种子与学习量。有早于当前版本的历史归档时，每 16 个起点中有 4 个含历史对手。以下 PowerShell 命令比较两组并发。跨版本复现时，两边使用相同的基准驱动、夹具和反馈，各自加载配套的训练源码与原生库。4 次模拟使用独立的冻结反馈。

```powershell
$py = 'training/.venv/Scripts/python.exe'
$pt = 'artifacts/training/训练-20261128113825/checkpoint.pt'
$dir = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('haojie-bench-' + [guid]::NewGuid()))
$fixture = Join-Path $dir 'midgame.pkl'
& $py -B -m training.tests.bench_pipeline --checkpoint $pt --prepare-midgame $fixture
foreach ($budget in 16,4) {
    $base = Join-Path $dir "baseline-$budget"
    & $py -B -m training.tests.bench_pipeline --checkpoint $pt --midgame $fixture --simulations $budget --games-per-worker 8 --tasks 192 --commands 2 --trials 1 --output $base
    & $py -B -m training.tests.bench_pipeline --checkpoint $pt --midgame $fixture --simulations $budget --games-per-worker 16 --inference-batch 64 --tasks 192 --commands 2 --trials 1 --feedback (Join-Path $base 'feedback.pkl') --output (Join-Path $dir "candidate-$budget")
}
```

使用 `--execute --feedback <文件>` 可运行单组，`--save-numerics <文件>` 与 `--compare-numerics <文件>` 分别记录、核对确定性 CUDA 下的正式命令、监督、随机状态、网络与完整优化器状态。普通吞吐使用正常的 CUDA 算子。独立剖析可在真实检查点副本上设置 `HAOJIE_PROFILE=1`、`HAOJIE_TRACE=<trace.json>` 后运行限时续训。

训练采用 Eager 执行；训练用 Python 桥与原生库须来自同一版源码，批量 ABI 改动后需要重新构建原生库。固定更新混跑数据见[训练状态](../docs/ai/STATUS.md#训练流水线固定更新混跑2026-11-27)。
