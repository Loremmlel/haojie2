# 测试范围与维护

按实际依赖选择测试，不因“提交”就运行整仓。多模块改动取各范围的并集，同一检查只执行一次；测试、构建通过后，只有后续修改或失败涉及该范围才重跑。`npm test` 保留为主动全仓审计入口，日常使用下表的目标范围。

## 改动与验收

| 改动范围                                  | 运行什么                                                                                                                       | 无需默认运行                       |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- |
| 文档、注释                                | 修改文件的格式、链接；增删/移动文件时 `check:structure`                                                                        | 行为测试、浏览器、训练             |
| Python 模型、目标、对手池                 | `test_model`、`test_training`；模型张量/回放格式改变时增加 `test_storage`                                                      | 游戏 TS、Rust 引擎单测、游戏浏览器 |
| Python 训练调度、GPU 执行、发布、保存恢复 | `test_model`、`test_training`、`test_pipeline`、`test_storage`；诊断路径涉及 `test_profiling`，评测路径涉及 `test_evaluation`  | 游戏 TS、Rust 规则差分、游戏浏览器 |
| Python 回放/存储                          | `test_storage`；影响学习或运行时恢复时增加 `test_training`、`test_pipeline`                                                    | 无关游戏和 UI 测试                 |
| Web 控制协议与配置                        | `test_web`；配置也影响运行时则加对应训练测试                                                                                   | 引擎测试、全量训练、游戏浏览器     |
| 训练 UI、图表、页面构建                   | `check`、`test:training-ui`、`training:web:check`、`training:web:views`                                                        | GPU 训练、Rust 构建、游戏测试      |
| TS 游戏规则、状态/存档或 AI               | 对应 `tests/core`、`ultimate`、`shrine`、`kernel`、`session`、`ai` 文件；共享规则/算法改动加相关 TS/Rust 差分                  | 训练 UI、无关 Python 训练          |
| Rust 规则或手工 AI                        | 对应 `cargo test`、`native:check`、`native:rules:check`、原生构建及相关规则/AI差分                                             | 无关游戏浏览器                     |
| Rust 神经搜索、编码、池/FFI               | Rust 对应单测、`test_pipeline`；编码/合法域改变加 `native:validate -- --classic`，学习张量改变加 `test_model`、`test_training` | 无关页面交互                       |
| Python 原生桥                             | `test_pipeline`、`test_model`；学习张量改变加 `test_training`，跨端协议/编码语义变化核对 `native:validate -- --classic`        | 未修改的 Rust 引擎单测、游戏浏览器 |
| 游戏 UI、交互、联机宿主适配               | 相关 TS 单测、`check`、`deploy:check` 和对应浏览器套件                                                                         | 训练后端、Rust 引擎测试            |
| 共用 tokens、打包入口、依赖               | 实际受影响的页面构建与浏览器入口；共用 tokens 同时覆盖游戏和训练台                                                             | 未受影响的规则矩阵                 |

Python 命令前缀为 `training/.venv/Scripts/python.exe -B -m unittest`，Linux 使用 `training/.venv/bin/python`。例如只改训练回放时：

```powershell
training/.venv/Scripts/python.exe -B -m unittest training.tests.test_storage
```

训练后端的完整回归共以下 6 个模块（或直接用 `discover` 跑完整个 `training/tests`）；Web 的轻量协议/配置测试也可单独运行：

```powershell
training/.venv/Scripts/python.exe -B -m unittest training.tests.test_model training.tests.test_training training.tests.test_pipeline training.tests.test_storage training.tests.test_profiling training.tests.test_evaluation
training/.venv/Scripts/python.exe -B -m unittest training.tests.test_web
```

需要原生库时可先构建 `cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target`。这是准备训练依赖，不要求额外运行引擎测试。

TS 单文件示例为 `node --import tsx --test tests/session/persistence.test.ts`。游戏全套用 `npm run test:game`，训练图表独立用 `npm run test:training-ui`。格式检查使用仓库的 `config/prettier.json`，Python 可用 Black，Rust 使用 `cargo fmt`。

## 浏览器与构建

游戏浏览器验收统一由 `npm run test:browser`（`tests/browser/run.mjs`）单次启动 Chromium 驱动 7 个领域套件：`gameplay`（含主流程与反馈 3/4）、`library`（图鉴与规则词典）、`ai`（人机、工作台布局与节奏）、`shrine`（3.0 神龛）、`vfx`（特效）、`pages`（Pages 子路径与嵌入隔离）和 `online`（联机受控双客户端）。可按需只跑指定套件，例如 `npm run test:browser -- library` 或 `npm run test:browser -- gameplay online`；需要截图和报告时加 `--screenshots --report artifacts/browser-report.json`（CI 默认开启）。只改图鉴时无需启动训练台，只改训练台时无需跑游戏浏览器入口。

`deploy:check` 本身会构建并核对发行 HTML，无需再先运行一次 `build`。页面源码变化后用 `deploy` 同步生成根 HTML；测试或文档改动无需重新生成页面。生产浏览器验收使用离线 `file://`；内存渲染只能报告渲染验收。

训练台 `training:web:views` 使用明确标记的合成观测，只验证图表、键盘、布局、草稿和重连（默认不写入截图，显式 `--output <目录>` 才保存）。Python 可通过 `PYTHON` 环境变量指定，仅读取标准库 Config；`test_web` 仅需 psutil，不加载 PyTorch 或原生引擎。

`training:web:test` 是本机 CUDA 的真实生命周期验收，保留开始、刷新、保存停止、继续、扩缩容、断线和实际训练数据接入。只有修改这些跨层行为、GPU/设备实现或准备发布训练运行时才运行；纯样式或图表改动不启动它。性能基准和历史回放均显式按需执行，不属于日常提交门禁。

## CI 边界

- `ci.yml`：游戏源码/测试/构建及共享规则夹具发生变化时运行游戏检查、结构检查（禁空目录与孤儿 `__pycache__`）和统一浏览器验收；不匹配 Python 训练或训练台文件。当前 79 命令回放、CLI 入口与神龛冒烟分别由 `arena-cli` 与 `shrine/integration` 单测覆盖，CI 不再重复单跑脚本。
- `native.yml`：原生、TS 规则/AI、差分夹具及其依赖变化时，执行 Windows/Linux 原生单测与统一跨端验证 `npm run native:validate`（含 `--rules`、`--classic`、`--teacher`）；不笼统匹配 training、UI 或全部 tests。
- `training.yml`：训练后端及原生依赖变化时，双平台构建运行库并自动发现运行 `training/tests/` 下全部测试模块（覆盖模型精度、回放存储、搜索恢复、诊断、独立评测与轻量 Web 控制协议）；不运行引擎测试。
- `training-web.yml`：训练台、控制服务、配置和样式依赖变化时执行轻量控制、图表与视图检查，无 PyTorch/CUDA/Rust 安装。
- `history.yml`：只有手动触发时按记录原版本验证历史回放。

自动运行采用 PR 和 main push，避免同一功能分支同时触发 push/PR 两套。工作流可手动执行；共用依赖改动会触发所有受影响入口。CI 的范围比局部开发回归稍宽，正式规则、原生平台、存档和恢复边界保持保护。

## 删减原则与归属

只删已有等价保护的重复、无用或恒真检查。断言较少、测试名字相似、跨语言执行相同规则，都不是单独的删除理由；跨层测试应验证该层独有的接线、资源或失败行为。

U13 改判与卡牌种类归 `core/summon-synthesis`，实时部署与中立墓地归 `core/geometry`、`core/combat-effects` 与 `browser/suites/gameplay`，旧 Session 往返与 79 步回放归 `session/persistence` 与 `session/arena-cli`。FP32 主权重、WDL 与原生拼批一致归 `test_model`，目标与训练闭回归 `test_training`/`test_storage`，搜索屏障与后台保存归 `test_pipeline`，镜像对统计与独立评测归 `test_evaluation`。图鉴操作归 `browser/suites/library`，图表交互归轻量 `views`。确定性、隐私、随机流、非法命令原子性、BF16、暂停和存储恢复均有对应保护。
