# Rust 原生规则引擎

crate 输出 `haojie-engine` 可信开发验证程序及 `haojie_native` 动态库/rlib。`learning/` 提供普通局合法参数解码树、实体/局部记录/几何编码、神经搜索状态机及固定工作线程池。`ai/` 等价移植网页四档手工 AI 的普通局路径。训练由一个 Python 进程通过批量 C ABI 驱动 Rust 线程池和 PyTorch。

| 位置                                  | 职责                                     |
| ------------------------------------- | ---------------------------------------- |
| `src/main.rs`、`src/library.rs`       | CLI 与库模块入口                         |
| `src/development.rs`                  | 可信开发协议与规则差分                   |
| `src/core/`、`commands/`、`setup/`    | 正式规则、原子提交、状态所有权与公开观察 |
| `src/learning/search.rs`、`random.rs` | 完整命令 PUCT 状态机与可恢复 PCG64       |
| `src/learning/pool/`                  | 固定归属线程、对局推进与批量 C ABI       |
| `data/`                               | 随源码交付的规则包与清单                 |
| `../../scripts/native/engine/`        | 规则包生成、TS/Rust 差分与规则夹具       |

## 构建与验证

需要 rustup 和平台链接器，Rust 版本和组件由根目录的 [rust-toolchain.toml](../../rust-toolchain.toml) 指定。Windows/Linux 使用同一实现。

[动作定义](../../src/engine/commands/action-plans.ts)和[命令时序](../../src/engine/commands/timing.ts)与图鉴一起生成原生规则包。修改后在仓库根运行 `node --import tsx scripts/native/engine/rules-package.ts`，将 `data/action-plans.rs`、`data/command-timing.rs` 与其他变化的规则包文件一并提交。Rust 编译时直接引用静态表，发布库和自对弈无 Node 运行时依赖。

```sh
npm run native:rules:check
npm run native:test
npm run native:check
npm run native:build
npm run native:validate
```

输出位于 `artifacts/native-target/release`：Windows CLI 为 `haojie-engine.exe`，Linux 为 `haojie-engine`；动态库为 `haojie_native.dll` / `libhaojie_native.so`。公开模块供仓库内部复用，不承诺稳定的外部 Rust API。

`npm run native:validate` 在同一原生进程内依次运行规则差分（`--rules`）、普通局校验（`--classic`，可用 `--decoder`、`--evaluation`、`--candidates`、`--search` 单选）与手工 AI 轨迹对拍（`--teacher`）。规则差分默认把报告写入新建的系统临时目录并打印路径，也可通过 `--output <dir>` 指定输出目录。

`haojie-engine --version` 返回规则与构建身份；`--development` 接收受信任的规范状态和规则包，用于预检、命令执行、观察、驻留恢复和差分。它不是联网服务的输入鉴权边界。

所有正式命令经过共用规则内核，成功后提交新分支。公开视图不包含真实 RNG。状态中的 `Rc` 保持线程所有权，不跨线程共享可变局面。

## 训练线程池

启动训练或分配生成样本的对局时，Python 同时核对搜索版本和 `status.unit_retention = "side-id"`。同属 v9.6 搜索的早期库只按棋子 ID 追踪留存，策反后语义不同，缺少该能力时应重建库。纯评测无需此标签。图桶索引与紧凑回包仍是可选性能能力。环境张量复制始终执行并检验实际长度，包括 Python 优化模式。

Rust 工作线程数和每线程管理的局数由训练入口传入，新建与续训的取值见[训练运行说明](../../training/README.md#运行与恢复)。规则、搜索与条件解码留在所属线程，等待神经回复时让出线程推进其他对局。Python 主线程持有 GPU 和模型，协调/I/O 线程处理回放、归档和保存。训练与评测共用 v9.4 接口，建池时核对原生 `status.search_version`。同格冲锋、停止决策与战术准入详见[策略说明](../../docs/ai/TRAINING.md#单次编码与本地策略)。正式训练按成熟度、推理工作量与局面抽快搜、局部或深搜，评测使用完整预算。v9.4 模型采用 BF16 主干和 FP32 主权重。`kind-table` 提供 66 种经典可达对象的静态属性，条件候选使用 32 个数值和 22 个整数。v9.7 搜索把空路径攻击入口编码为模式 15，保留原始命令和非空路径。

同一批只有一个冻结版本。`hc_pool_describe` 返回状态批描述，`hc_pool_pack` 校验并写入锁页缓冲。状态中的 `graph_indices` 表示可选第十一段图桶关系下标，`compact_values` 表示 `hc_pool_reply_states` 对全边界批接受仅含价值和 WDL 的四列矩阵。混合批和非边界批还须回传 66 列实体表示与 32 列记录投影。见[批量接口与数组生命周期](../../docs/ai/TRAINING-RUNTIME.md#批量-ffi-与数组生命周期)。

工作线程使用同版本 `hc_head_new` 导入的只读策略头在本地评分，同源坐标候选复用查询与空间键值点积。回复完成后释放该槽，正式命令记录由 Python 复制后确认。低频分配、暂停和快照使用控制 JSON，原 `hc_call` 保留为可信开发与恢复接口。暂停时排空响应和记录，通过屏障后保存命令起点环境、RNG、模型绑定与可继承子树。

Rust 搜索从标准 PCG64 状态恢复，在本地执行与 NumPy 对应的有界整数采样与对数均匀指数采样。PCG64 原始字与有界采样数值向量由单元测试保护，上游算法来源和许可随源码分发。[NumPy 许可](NUMPY-LICENSE.txt)

训练运行方式见[训练入口](../../training/README.md)，完整线程、数组和恢复契约见[运行时架构](../../docs/ai/TRAINING-RUNTIME.md)。
