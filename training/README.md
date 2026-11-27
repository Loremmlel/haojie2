# 普通局纯自对弈训练

v6 从随机权重开始，由 Rust 推进普通局与公开信息搜索，由一个 PyTorch 执行器承担学习、发布和评测推理。默认网络宽 384、6 层、8 个注意力头，共 12,330,391 个参数。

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

默认 8 个线程、每线程 8 局、16 次模拟、深度 2 个单方回合。`--workers`、`--games-per-worker`、`--simulations`、`--depth` 分别调整这四项。学习批量默认为 16，推理微批上限为 64。每 16 次更新发布，当前席位在新的搜索根使用最新发布版本。预设 20% 历史模型对局，其余为当前模型自对弈。默认上限为 200 ply 与 20,000 条正式命令。

## 保存与评测

`checkpoint.pt` 使用 `haojie-selfplay-training-v6`，保存 BF16 网络、FP32 主权重、AdamW 动量、随机状态、在途棋局及可继承子树。回放留在内存，容量默认 256 局和 8192 MiB。状态文件 `status.json` 的 `replay_sources` 分别记录真终局、截断局和在途局贡献的棋局数、不同位置数、抽样次数与累计价值权重。`--seconds`、`--updates`、`--games` 可限制本次运行。

`models/` 存放已归档权重。续训和 `--init-weights` 使用 v6，独立评测支持 v3/v4/v5/v6 检查点及各代冻结权重，也可选择 easy、medium 或 hard。限时与截断均保留未知胜负。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie evaluate --checkpoint artifacts/selfplay-v6/checkpoint.pt --opponent easy --output artifacts/selfplay-v6/easy.jsonl --games 4
```

## 验证与基准

```powershell
npm run native:test
npm run training:validate
npm run training:web:build
npm run test:training-ui
training/.venv/Scripts/python.exe -B -m unittest discover -s training/tests -v
training/.venv/Scripts/python.exe -B -m training.tests.bench_pipeline --checkpoint artifacts/selfplay-v6/checkpoint.pt --output artifacts/selfplay-v6-benchmark --tasks 128 --commands 8 --trials 1
```

基准冻结反馈可供同一代网络、相同起点和预算重复比较。算法、存储与指标分别见[训练设计](../docs/ai/TRAINING.md)、[运行时](../docs/ai/TRAINING-RUNTIME.md)和[控制台](../docs/ai/TRAINING-WEB.md)。

训练默认使用 Eager。复验活跃状态图时，可在启动 CUDA 训练前将环境变量 `HAOJIE_STATE_GRAPH_BUCKETS` 设为 `1x8x0,4x8x0,5x8x0,2x8x0`。每组三个数依次是微批量、填充实体数和填充记录数。未设置或为空时关闭，运行状态的 `state_graph_hits` 记录启用后的实际命中次数。训练用 Python 桥与原生库须来自同一版源码，显式槽号的批量 ABI 需要重新构建原生库。固定更新混跑数据见[训练状态](../docs/ai/STATUS.md#训练流水线固定更新混跑2026-11-27)。
