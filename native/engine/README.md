# 浩劫共享规则内核

`src/library.rs` 组合 `core/`、`commands/`、`setup/` 与 `ai/`。训练直接使用 Rust 的内部状态、条件解码、神经搜索和线程池。网页和 CLI 通过独立的 `src/web.rs` 调用相同内核，接口和状态所有权见[运行内核](../../docs/ai/RUNTIME.md)。

## 构建与验证

Rust 工具链由 [rust-toolchain.toml](../../rust-toolchain.toml) 固定。直接维护 `data/action-plans.rs`、`data/command-timing.rs` 与 `data/rules.json`，后者的字节摘要沿用既有 `manifest.json` 协议。TS 从此数据读取图鉴、召唤池和合成配方。动作名称、图标及分步文案在 `src/engine/commands/action-plans.ts`。

- `npm run build` 编译 WASM 并生成独立的离线 HTML。
- `npm run native:build` 生成正式原生动态库、rlib 和 CLI，输出在 `artifacts/native-target/release`。
- `npm test` 使用独立的 `artifacts/check-target` 和 `artifacts/fixture-target`，覆盖原生、Web 与训练集成。见[测试说明](../../docs/maintenance/TESTING.md)。

`haojie-engine --version` 返回构建身份，`--development` 提供受信任的驻留、观察与批处理协议。联机宿主使用 [applyPlayerCommand](../../src/engine/online/authority.ts) 处理不可信命令及认证席位。

## 训练线程池

启动训练或分配生成样本的对局时，Python 同时核对搜索版本和 `status.unit_retention = "side-id"`。同属 v9.6 搜索的早期库只按棋子 ID 追踪留存，策反后语义不同，缺少该能力时应重建库。纯评测无需此标签。图桶索引与紧凑回包仍是可选性能能力。环境张量复制始终执行并检验实际长度，包括 Python 优化模式。

Rust 工作线程数和每线程管理的局数由训练入口传入，新建与续训的取值见[训练运行说明](../../training/README.md#运行与恢复)。规则、搜索与条件解码留在所属线程，等待神经回复时让出线程推进其他对局。Python 主线程管理冻结推理和版本，CUDA 学习线程执行前反向及参数更新，协调/I/O 线程处理回放、归档和保存。训练与评测共用 v9.4 接口，建池时核对原生 `status.search_version`。同格冲锋、停止决策与战术准入详见[策略说明](../../docs/ai/TRAINING.md#单次编码与本地策略)。正式训练按成熟度、推理工作量与局面抽快搜、局部或深搜，评测使用完整预算。v9.4 模型采用 BF16 主干和 FP32 主权重。`kind-table` 提供 66 种经典可达对象的静态属性，条件候选使用 32 个数值和 22 个整数。v9.7 搜索把空路径攻击入口编码为模式 15，保留原始命令和非空路径。

`hc_pool_describe` 返回状态批描述，`hc_pool_pack` 校验并写入锁页缓冲。默认按版本合批，使用 `hc_pool_reply_states` 回填。仅开启 `training_batches` 和 `frozen_groups` 的训练池可以合并不同版本的冻结小组。描述版本为 `-2` 时用 `hc_pool_frozen_versions` 读取每行版本，按矩阵行序把各自的策略头句柄传给 `hc_pool_reply_versions`。状态中的 `graph_indices` 表示可选第十一段图桶关系下标，`compact_values` 表示 全边界批接受仅含价值和 WDL 的四列矩阵。包含非边界请求的批次还须回传 66 列实体表示与 32 列记录投影。见[批量接口与数组生命周期](../../docs/ai/TRAINING-RUNTIME.md#批量-ffi-与数组生命周期)。

工作线程使用同版本 `hc_head_new` 导入的只读策略头在本地评分，同源坐标候选复用查询与空间键值点积。回复完成后释放该槽，正式命令记录由 Python 复制后确认。低频分配、暂停和快照使用控制 JSON，原 `hc_call` 保留为可信开发与恢复接口。暂停时排空响应和记录，通过屏障后保存命令起点环境、RNG、模型绑定与可继承子树。

Rust 搜索从标准 PCG64 状态恢复，在本地执行与 NumPy 对应的有界整数采样与对数均匀指数采样。PCG64 原始字与有界采样数值向量由单元测试保护，上游算法来源和许可随源码分发。[NumPy 许可](NUMPY-LICENSE.txt)

训练运行方式见[训练入口](../../training/README.md)，完整线程、数组和恢复契约见[运行时架构](../../docs/ai/TRAINING-RUNTIME.md)。
