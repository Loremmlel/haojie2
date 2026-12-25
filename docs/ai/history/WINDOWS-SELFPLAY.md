# Windows 自对弈优化记录

## 范围与起点

2026-12-25，独立工作树 `perf/windows-selfplay-20261225`，本地分支，不推送。基线为 `b0c91ea`，包含[前一轮 Windows 原生搜索采样](INFERENCE.md#windows-原生搜索采样与编号查询)。已核对远端 `main` 的 `04f73a6`、`c28e437`、`08e5b4b` 和 `colab` 的 `250db3b`、`29f75ff`、`4434919`、`b41f59f`。保留现有局面查询复用、稀疏关系打包、分桶、预取和独立冻结图槽。

只读复制本机 v9.11 CPU 保存点与版本 16 的归档。副本位于本工作树 `artifacts/opt/source`，原检查点 SHA-256 为 `f6b723291dfa94d9677da11317256705ba680aba6925c242dd098e55e9e2ad5d`。CPU 短训模型是 32 宽、2 层、4 头的小网络。Windows、Core Ultra 5 225H、32 GiB、PyTorch 2.14.0+xpu、Rust 1.98.1。正式后端在此机可测 CPU，Intel XPU 仅作独立设备实验。没有将 CPU 或 XPU 的测量换算为 MI300X 或 L4 性能。

## 工作记录

- 已验收的准备工作为按推进抽样、分时段日志、控制台事件对照和数字编号静态表。上一轮火焰图复查的重点为动作展开、关系编码、状态键和重复局面投影。
- 基准修正。原脚本漏掉 `reply_values` 纯价值回包、非默认架构和三回合推演设置，非 NVIDIA 环境还会因缺失 `nvidia-smi` 丢掉 CPU 采样。已覆盖全边界批与混合批互换，数值检查增加逐命令模拟随机状态和建局随机流。
- 从副本扩至 4×5 局继续 230 秒，用 16 个在途局面生成 `midgame.pkl`（4 条命令、4 次模拟）。`--execute --tasks 32 --commands 3 --workers 2 --games-per-worker 8 --inference-batch 32 --batch 16 --simulations 16` 固定 `feedback.pkl` 和 `numerics.pt`。两次独立进程精确对照通过，均为 96 条命令、5,202 个推理请求、6 次更新、96 条有效监督。固定步数截断，不能外推自然完局速度。
- 进行中。按追加需求接入 Intel XPU，核实精度、设备计时与恢复；同时保留无剖析基线。
- 后续按 Windows 原生采样排序，逐项复测。记录未保留方案、实际工作量和硬件限制。每次对照保留模型、种子、决策预算、规则与版本边界。
