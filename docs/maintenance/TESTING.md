# 全仓测试

在根目录执行 `npm test`。本地与 CI 使用同一入口 [scripts/test.mjs](../../scripts/test.mjs)。它从启动计时到所有子进程退出，逐项打印耗时与结果。任一阶段失败时显示摘要、返回非零退出码，依赖该产物的步骤停止，独立步骤继续。日常预算为本机已安装依赖、正常增量构建的 180 秒。外层计时还包含 npm 本身，实测见[迁移记录](RUST-MIGRATION.md)。

## 依赖与执行顺序

使用 Node 22、Python 3.12、rustup 和平台链接器。入口在缺少 Node 依赖、训练虚拟环境、浏览器或 WASM 目标时准备相应依赖。已有环境可通过 `PYTHON`、`BROWSER_PATH` 指定。按[训练安装说明](../../training/README.md)预装符合设备的 PyTorch。首次下载和冷编译另计。CI 在 Windows 和 Linux 的独立环境准备 CPU 版依赖。

| 类别       | 覆盖及依赖                                                                                                                                                                        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 工程       | TypeScript、Prettier、目录、Rust 格式及 Clippy。游戏、训练台各构建一次并比对提交的 HTML                                                                                           |
| Rust       | 原生单测覆盖命令、反应、随机流、解码、监督、搜索及池。原生 CLI 和动态库同一次 release 构建，输出到 `artifacts/check-target`                                                       |
| 规则与存档 | 自动发现 `tests/*/*.test.ts`，覆盖两种模式、复杂链、权限、公开观察、撤销重做、录像、CLI 和训练图表。测试造局的 WASM 使用 `artifacts/fixture-target`，与实际执行规则的生产模块分开 |
| 跨语言     | `tests/kernel/runtime.test.ts` 使用旧版冻结的输入、预检和执行结果。检查原生后继、队列、驻留和历史网络关系。 `tests/native` 检查解码前缀、候选、数值与固定预算轨迹                 |
| Python     | 原生库就绪后在一个解释器内自动发现 `training/tests/test_*.py`。覆盖 BF16、FP32、模型、C ABI、流水线、训练/评测、恢复、存储和控制协议。按硬件条件运行已有的 CUDA 与 Windows 用例   |
| 浏览器     | 一个 Chromium 并行调度七个隔离游戏套件。使用真实离线文件、内联 Worker、无 Worker 回退、双客户端联机和 Pages 子路径。独立训练台视图使用合成观测。CI 保存截图与报告                 |

## 合并与保留

- 取消按语言拆分的 npm 测试命令和重复工作流。游戏回放、管道 CLI 与神龛冒烟归原有用例，统一入口不重复运行。训练台控制与恢复由 Python 自动发现覆盖。
- 旧 TS 运行时实体表、分支复制、内部预检捷径和动作生成器已经移除。对应内部调用计数、JS 引用别名和生成物同步断言随之移除。保留公开预检与正式结算比较、原子性、深层快照隔离、同长度替换和句柄回收验证。内核的路径与准备缓存由 Rust 单测覆盖。
- 迁移前两套规则的逐函数比较改为冻结历史输入、原生 CLI 和生产 WASM 的对照。解码参照仅在 `tests/reference`，不进入发布依赖。相同公开观察只解码一次。共享夹具位于 `tests/fixtures`。
- 四档开局使用独立浏览器上下文。专门的节奏与取消测试保留真实时钟，其他等待先检查本地存档变化，命中后仍使用界面导出核对。只在读取诊断轨迹的场景请求轨迹，搜索预算、抽样、数值精度和训练监督不变。

## 显式实验

下列命令仍由同一入口调度。性能对照使用可信的隔离副本和独立输出目录。真实生命周期实验创建临时运行目录。

```sh
npm test -- --experiment native artifacts/isolated/checkpoint.pt --commands 64 --warmups 1 --trials 3
npm test -- --experiment pipeline --checkpoint artifacts/isolated/checkpoint.pt --output artifacts/pipeline-bench --tasks 128 --commands 8 --trials 1
npm test -- --experiment training-web
```

历史工作流仅在手动触发时按录像原版本检出 `artifacts/historical`，用 `npm test -- --experiment history <录像路径>` 调用对应提交的 CLI。当前 79 步录像始终在常规测试中。压力与跨硬件性能数据单独解释，不能替代集成回归。
