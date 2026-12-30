# 普通局纯自对弈训练

普通局使用 v9.11 训练、v9.6 搜索和 v9 检查点。通用入口默认 256×6×8、5,164,898 个参数。多显卡启动器默认使用 `28m` 预设，即 `entity-wdl-v9.4` 的 512×8×16 主干，共 **27,242,770 个参数**。新建时默认启用回合末估值和三回合批量推演。续训沿用保存点的模型和搜索配置。

多显卡预设的[历史对手窗口](../docs/ai/TRAINING.md#对手池与历史模型评测)最多保留 4 版，每 64 次历史选择轮换。相同窗口大小下续训会恢复窗口顺序和剩余次数。旧档缺少该数据时，在下一次历史选择时建窗。需要逐局独立抽取可在启动器的 `--` 后加 `--opponent-window 0`。

## 魔搭 A10 和 MI300X

**从 CPU 实例开始**。在 `/mnt/workspace/haojie2` 切到 `colab` 分支，打开[魔搭环境准备笔记本](colab/modelscope.ipynb)，选现有 Python 3.11 或更高版本的内核，点击「全部运行」。它会准备 Python 3.12、Rust 和原生训练库。换到 GPU 实例后确认工作区可见，再运行一次，复用镜像的 PyTorch 并验证 BF16。

第 5 节按当前实例生成带 `--allowed-origin` 的训练台命令和 [DSW 代理链接](https://help.aliyun.com/zh/pai/use-cases/responsible-ai-error-analysis)。复制两行命令到魔搭终端执行，待服务启动后点击「打开浩劫训练台」。默认端口为 8765，缺少地域变量时按杭州生成。换实例后重新生成命令和链接。

若旧版启动时报 `cannot allocate memory in static TLS block`，请退出旧训练台，更新代码后重新运行第 1、2、3、5 节。第 3 节重建使用动态 TLS 的原生库，第 5 节在 GPU 初始化后验证属性表为 `(128, 16)`。ROCm 未返回产品名时显示架构或 `ROCm GPU`，显存至少 170 GiB 时自动采用 `mi300x` 预设。

笔记本默认从中科大或南京大学镜像下载 CPython，pip 和 uv 使用清华 PyPI 镜像，rustup、Rust 工具链与 Cargo 使用 RsProxy。可在第 1 节修改 `PYPI_INDEX` 和 `USE_RSPROXY`，无需修改系统配置。

如需续训，先在 Colab 正常停止并等同步完成。从 Google Drive 的 `haojie/runs/` 下载单个完整训练目录的 ZIP，或使用 `export-run` 导出的交接包。将文件上传为 `/mnt/workspace/transfer.zip`，设置 `IMPORT_RUN = True`，运行笔记本第 1、4 节。Drive 目录按 `checkpoint.pt` 定位，同目录的状态、历史模型和两份训练日志一同导入。交接包额外核对 `transfer.json` 的步数与模型清单。两种来源都保留已有的手工 AI 棋谱和两类评测结果，兼容没有评测记录的旧包。

默认导入到 `/mnt/workspace/haojie-runs/selfplay`，保留已有存档和当前代码。训练台命令使用 `/tmp/haojie-runs` 作为实例工作目录，异步备份到 `/mnt/workspace/haojie-runs`。换实例后，启动训练台会自动恢复检查点和[评测记录](../docs/ai/TRAINING-WEB.md#定时对弈与磁盘写入)，无需重新导入。关闭实例前先正常停训，等检查点和评测同步完成。

### 手动准备

在所选 GPU 镜像的终端中进入源码根目录。建议直接使用镜像提供的 Python 3.12 环境。先确认安装了 [rustup](https://rustup.rs/) 和系统链接器，再执行以下命令。仓库的 `rust-toolchain.toml` 会选择 Rust 版本。

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.get_device_name())"
python -m pip install -r training/requirements.txt
cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
python -B training/colab/launch.py --work-root ./runs --profile auto --dry-run
```

支持 PyTorch 2.12 及以上。A10 可复用 CUDA 13.0 的 PyTorch 2.13 镜像，MI300X 可复用 ROCm 7.2.3 的 PyTorch 2.12 镜像。驱动和 PyTorch 构建应匹配。启动器从当前运行环境独立判断后端和并发预设。以下为按计算能力、显存带宽与可用 CPU 配额设置的起测值，尚待对应实卡测试。

| 预设     | 宿主资源                       | 搜索线程 × 每线程局数 | 推理上限 | 学习批量 | 在途槽 | 回放 / 权重缓存 |
| -------- | ------------------------------ | --------------------- | -------- | -------- | ------ | --------------- |
| `a10`    | 8 核、32 GB RAM、24 GB 显存    | 6 × 24                | 128      | 64       | 2      | 8 / 2 GiB       |
| `mi300x` | 23 核、200 GB RAM、192 GB 显存 | 20 × 24               | 256      | 128      | 3      | 48 / 16 GiB     |

[A10](https://www.nvidia.com/en-us/data-center/products/a10-gpu/) 的显存带宽为 600 GB/s。8 核主机预留两核给设备提交与协调，限制大图和主机回放容量。[MI300X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) 的峰值带宽为 5.3 TB/s。23 核主机预留三核，推理批上限取当前原生分桶上限 256。实际线程数随容器配额缩减。比较预设时，等冷启动结束后同时查看策略位置/秒、深搜/分钟、平均批量、整卡占用和进程内存。

只开训练台时运行下面一行。在平台提供的私有端口转发中打开本机 8765 端口，选择新建或继续训练。若 HTTPS 代理改写来源，可用 `--allowed-origin` 传入该实例的精确 HTTPS 来源。

```bash
python -B -m training.haojie web --root ./runs --colab-preset auto --backend auto --port 8765
```

命令行直训可用下列入口。先在独立目录限时验证模型、学习和保存，再按需选择新建或继续。把 `./runs` 换成实例上实际持久化的目录。切换机器前正常保存并停止，带齐整个运行目录，包含 `checkpoint.pt`、`status.json` 和 `models/`。

```bash
python -B training/colab/launch.py --work-root ./runs --run-name probe --profile auto -- --seconds 120
python -B training/colab/launch.py --work-root ./runs --run-name selfplay --profile auto
python -B training/colab/launch.py --work-root ./runs --run-name selfplay --profile auto --resume -- --clear-stop
```

手动选择资源档用 `--profile a10` 或 `--profile mi300x`。指定 `--backend cuda` 或 `--backend rocm` 可校验镜像，默认自动识别。保存点中的 `device=cuda` 是 PyTorch 通用 GPU 设备名，[HIP 版 PyTorch 也使用此设备名](https://docs.pytorch.org/docs/2.12/notes/hip.html)。实际后端、框架版本和图策略见启动日志与 `status.json` 的 `backend`、`torch_version`、`graph_mode`。

**MI300X 默认自动验证 HIP Graph。** 实际启动训练或评测时，程序在同一张卡的独立子进程中验证当前网络结构，最多等待 90 秒。`--dry-run` 只检查启动配置。启动后可在训练台日志或运行目录的 `status.json` 确认结果。

- `backend=rocm`、`graph_probe=passed`、`graph_mode=hip-graph` 表示已启用图推理。预热后查看 `cuda_graphs.state.reuse` 和 `reuse_rate` 了解实际复用情况。
- `graph_mode=eager` 时查看 `graph_fallback` 了解回退原因。自检失败、超时或崩溃会自动使用 Eager 继续运行。下次启动会重新验证。
- 对照测试可在启动命令前加 `HAOJIE_HIP_GRAPH=0` 跳过自检并使用 Eager，状态显示 `graph_probe=disabled`。恢复自动选择时取消该变量。详见[状态图](../docs/ai/TRAINING-RUNTIME.md#状态图)。

### 查看运行时剖析

更新后重建原生库并重启训练台，下一次开训自动启用抽样剖析。在「推理与评测」下方展开[运行时剖析](../docs/ai/TRAINING-WEB.md#运行时剖析)，查看 Rust 热点、推理与学习耗时、发布及保存事件。运行目录的 `profile.jsonl` 和 `profile-resources.jsonl` 会随备份同步。训练台启动前设置 `HAOJIE_PROFILE=0` 可关闭采集，命令行直训可用 `HAOJIE_PROFILE=sample` 开启。

## 安装

在仓库根目录执行。需要 Python 3.12、PyTorch 2.12 及以上、rustup 和平台链接器，Rust 工具链由 [rust-toolchain.toml](../rust-toolchain.toml) 指定。安装依赖后，正式训练不需要 Node、V8、C++ 宿主或 LibTorch 开发包。

本机 Windows + RTX 3060 Laptop 已验证 PyTorch 2.12、2.13、2.14 和 2.15。下例使用 CUDA 13.0 软件源。已有可用 GPU 环境可跳过前两行，其他设备按[官方安装说明](https://pytorch.org/get-started/locally/)选择与驱动匹配的包。

```powershell
python -B -m venv training/.venv
training/.venv/Scripts/python.exe -B -m pip install "torch>=2.12" --index-url https://download.pytorch.org/whl/cu130
training/.venv/Scripts/python.exe -B -m pip install -r training/requirements.txt
cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
```

保持 `TORCH_CUBLAS_WORKSPACE_CACHE` 未设置，以免开启会导致[多图回放误写](../docs/ai/TRAINING-RUNTIME.md#状态图)的旧缓存。安装后用以下命令确认实际设备：

```powershell
training/.venv/Scripts/python.exe -B -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
```

Linux 对应使用 `training/.venv/bin/python`。规则库默认为 `artifacts/native-target/release/haojie_native.dll` 或 `libhaojie_native.so`，自定义路径用 `HAOJIE_ENGINE`。CPU 功能验收可显式选择 `--device cpu`。

### Intel XPU

Windows 上已用 Intel Arc 130T、PyTorch 2.14.0+xpu 跑通真实训练、换边评测、控制台和跨设备续训。先按 [PyTorch 的 Intel GPU 说明](https://docs.pytorch.org/docs/2.14/notes/get_start_xpu.html#installation)安装匹配的驱动。新建虚拟环境时，把上文的 CUDA 软件源安装命令换成下面第一行，其余依赖和原生库照常安装。已有 XPU 环境可直接执行第二行，检查设备、BF16 矩阵乘法和运行模式。

```powershell
training/.venv/Scripts/python.exe -B -m pip install "torch>=2.12" --index-url https://download.pytorch.org/whl/xpu
training/.venv/Scripts/python.exe -B -c "from training.haojie.backends.pytorch import device_for_bf16, runtime_info; print(runtime_info(device_for_bf16('xpu')))"
```

默认设备仍为 CUDA / ROCm 的 `cuda`。Intel GPU 可选择启动训练台，或直接在独立目录里运行、续训。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie web --root artifacts/xpu-runs --backend xpu
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/xpu-demo --device xpu --updates 8
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/xpu-demo --resume --device xpu
```

`evaluate` 和 `training.tests.bench_pipeline` 也接受 `--device xpu`。训练台可在停止后切换续训设备，跨厂商使用同一控制台时保留 `--backend auto`。XPU 用 Eager、异步推理流与融合 AdamW，沿用 BF16 主干和 FP32 主权重、动量及损失。检查点分开保存 `xpu_rng` 和 `cuda_rng`，旧检查点缺少 XPU 随机状态时按原种子初始化。跨设备不承诺浮点结果逐位相同。

XPU 推理打包时用已量化的公开实体行计算存活、手牌掩码和棋盘坐标，和原始输入共用一次上传。纯价值批省略坐标计算。CPU、CUDA、ROCm 与训练前向仍在原设备使用同一组公式。比较剖析结果时，主机上的计算记在 `inference.state.native_pack`。

驱动未报告原生支持时标为 `bf16_mode=compatible`，不自动套用硬件预设。BF16 不可用时直接报错。可用 `training/.venv/Scripts/python.exe -B -m pip install pyzes` 开启驱动提供的利用率、瓦数和显存读数。缺测显示空值，核显无独立显存读数时另标进程张量占用。Windows 内存保护同时检查进程私有内存和全系统剩余可提交内存，核显张量占用不能代替这两项。

### 单芯片 TPU 与 Cloud Storage

在 Linux 单芯片 Cloud TPU 上用 Python 3.12，先安装 CPU 版 PyTorch 读取共享检查点和准备主机批次，网络及 AdamW 由 JAX 执行。实测环境为 v5e 和 v6e、PyTorch 2.15 和 JAX 0.12.2。在仓库根目录执行以下命令。

```bash
python3.12 -m venv training/.venv
source training/.venv/bin/activate
python -m pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r training/requirements-tpu.txt
cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
export JAX_PLATFORMS=tpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

首次从 ZIP 迁入时，将含 `checkpoint.pt` 和 `models/` 的目录解到 `/mnt/haojie/runs/haojie-28m-colab/`。交接包内该目录名为 `run/`。如果云端已经有同名备份，直接用空目录恢复。以下示例保留存档内的搜索与网络，按当前单芯片 TPU 调整并发、推理与学习批量及回放容量。将 `my-private-bucket` 换成自己的私有桶名。

```bash
python -B -u -m training.haojie run \
  --directory /mnt/haojie/runs/haojie-28m-colab --resume --device tpu \
  --hardware-preset auto \
  --backup-root gs://my-private-bucket/runs --backup-interval 10 --save-seconds 300
```

- 新机器使用相同的目录名、桶与前缀，工作目录留空，重跑同一条命令。已有本地保存点会核对云端代号，发现不同来源或其他写者已前进时停止，保留两边的数据。换回 GPU 用相应的 PyTorch 环境和 `--device cuda`（含 ROCm）或 `--device xpu`，可加 `--hardware-preset auto` 调整并发。启用云备份的 GPU 环境需要 `python -m pip install 'google-cloud-storage>=3,<4' 'backports.zstd>=1,<2; python_version < "3.14"'`。单纯读取解包后的本地 v9 保存点仍只需原有依赖。
- 新建运行选新目录并省去 `--resume`。多设备启动器 `python -m training.colab.launch --backend tpu` 默认从 PCI 标识选择 `tpu-v5e` 或 `tpu-v6e`，可用 `--profile` 指定其中一个。需要保留存档内的并发与批量时，在上述直接运行命令里去掉 `--hardware-preset auto`，或在多设备启动器续训时传 `--keep-saved-hardware`。训练台用 `--backend tpu` 并传同样的 `--backup-root`，独立评测传 `--device tpu`。一个进程独占一颗 TPU，训练中使用内置评测。
- `tpu-v6e` 与高并发 `tpu-v5e` 预设都按 512 步的最低间隔发布学习权重。v6e 标准配置为 40×12 局、推理和学习批 64、8 槽、60 GiB 回放。v5e 在至少 24 vCPU、44 GiB 主机内存时使用 16×24 局、推理批 48、学习批 64、8 槽、12 GiB 回放。小规格 v5e 沿用存档间隔，新建默认 128。显式 `--publish-updates 128` 优先，多设备启动器续训传 `--keep-saved-hardware` 可保留存档硬件参数和发布间隔。发布与写盘、云备份各自独立。吞吐已在 v5e 实测，v6e 待全规模验证。见[发布与学习实测](../docs/ai/history/TPU-2026-12-30.md#学习方发布间隔)。
- 使用 [应用默认凭据](https://docs.cloud.google.com/docs/authentication/application-default-credentials)。VM 可绑定服务账号，授予备份前缀的对象读、创建、更新和删除权限，训练台枚举运行还需要列出对象。只加载自己信任的桶和存档，检查点会反序列化 Python 对象。避免把凭据放入代码、ZIP 或命令参数。
- 本地按 `--save-seconds` 保存，文件替换成功立即通知后台上传。`--backup-interval` 控制兜底检查和失败重试间隔。按版本增量上传历史模型，压缩检查点、日志和评测记录，最后用[代号前置条件](https://docs.cloud.google.com/storage/docs/request-preconditions)更新 `运行名/latest.json`。保留最近两个快照，正常停止等待最后一次上传。Spot 强制回收后从最后成功发布的一代继续，进程内回放按原有机制重建。存储桶自身的软删除、版本和保留策略也会影响费用。
- 云端快照内的检查点优先用 Zstandard 压缩，旧版普通 ZIP 同样能恢复。自动恢复会解包并合并独立备份的历史权重。需要单个可携带文件时，在恢复好的目录上执行 `python -B -m training.haojie export-run --directory /mnt/haojie/runs/haojie-28m-colab --output handoff.zip`，检查点在 `run/checkpoint.pt`，源码在包内同级目录。
- 单芯片 TPU 使用云备份且未指定 `JAX_COMPILATION_CACHE_DIR` 时，复用训练目录下的 `.jax-cache/`。v6e 在本地和云端都用独立的 `v6e/` 子目录，换代时复用同一份模型与优化器，分别编译并保存各自的执行程序。启动时从云端 `jax-cache/` 补齐缺失的 JIT 缓存文件，保存点发布成功后再上传新编译的文件。需要列出对象的权限。缓存读取失败时可重新编译，显式指定缓存路径时由用户管理。只允许可信写者修改它，[编译缓存](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)包含可执行代码。

单芯片 v6e 的 44 vCPU 预设使用 40 个搜索线程，每线程 12 局，推理批量上限 64、八个在途推理槽，学习批量 64。恢复大并发存档时，超出 480 局的部分按原有顺序排队，随空位逐一接入。历史对手按每 64 次抽选轮换 4 个版本，已开局仍沿用各自的对手。切换到本版须重建带 `hc_pool_pack_tpu` 的原生库，同时更新 Python 文件。实测见[流水线与学习空间读出](../docs/ai/history/TPU.md#2026-12-28-v6e-流水线与学习空间读出)。

单芯片 v5e 主机达到 24 vCPU 和 44 GiB 内存时使用 16×24 并发、推理批 48、学习批 64、8 个波槽。回放预算为 12 GiB、512 局。`--replay-compress 2` 仅压缩关系表，按解压后 BF16 字节计费。使用 Python 3.14 内置 Zstandard 或已有的 `backports.zstd`。实测使用的 1 GiB 传输缓冲可以在单个 v5e 实验进程显式设置 `TPU_PREMAPPED_BUFFER_SIZE=1073741824`，出现缓冲不足时去掉该环境变量。

v6e 内存回放为原始 BF16、60 GiB、最多 2,048 局。自动预设按主机可用配额的 35% 封顶。两种 TPU 仍从空回放恢复在途棋局，调整内存上限下次启动生效。默认分散保留标准长局片段，优先保护最近四个半回合。旧档缺字段时自动启用，显式 `--replay-spread 0` 保留原有的最早片段优先裁剪。见[实测与复现步骤](../docs/ai/history/TPU-2026-12-29.md)。

Spot 实例回收后可用[单芯片 v6e 补机入口](spot/README.md)检查项目内的同名节点、价格与可恢复存档。默认暂停，需显式限定时长和次数才可申请。手动停训或转回其他设备前先暂停补机。

## 运行与恢复

升级时先保存停止，退出旧控制台服务，按上文更新依赖并重建原生库，再启动新版服务并核对顶部版本。冻结小批调度在原生库内生效，沿用 v9.6 搜索版本。命令行和控制台启动的训练进程会独占运行目录。控制台手动继续时在取得锁后移除 `STOP`。进程退出自动释放锁，保留的 `.training.lock` 文件无需手动清理。以下命令在仓库根目录运行，新建用空目录，续训使用原目录。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/selfplay-v9
training/.venv/Scripts/python.exe -B -m training.haojie run --directory artifacts/selfplay-v9 --resume
training/.venv/Scripts/python.exe -B -m training.haojie web --port 8765
```

`--resume` 保留原有有效 FP32 主权重、AdamW 步数和动量、冻结版本、在途局面、随机流与预算签。跨搜索版本或修改叶估值温度时重新累计树统计、回传和价值监控，原始诊断日志保留。v9.7 至 v9.10 同温升级保留树、回传和价值监控。v9.6 同温升级保留树与回传，仅重开在途诊断、清理不可比的旧目标误差。回放从空池积累，建局与回放使用独立随机流。首次正常保存写入 `training_version=v9.11` 和 `search_version=v9.6`。已开始的根保留原深度，新根采用调整后的深度。`--init-weights` 用于只继承网络参数的新训练。

训练自动按版本和实体数合批，在同轮筛选时预取已确定的下一席。原有 8 线程 × 8 局配置可直接继续。在训练台“推理与评测”查看最近窗口的平均批量、冻结小批占比和同轮预取次数。调整并发时比较样本和策略位置吞吐，同时留意进程私有内存。见[v9.4.3 合批与预取对照](../docs/ai/history/INFERENCE.md#v943-实体合批与同轮预取)。

采样温度 `--temperature 1` 控制自对弈探索，评测固定为 0。叶估值温度 `--value-temperature 1.5` 用于正式搜索和评测，范围 1–2，设为 1 关闭校准。深搜回传混合比例 `--deep-value-mix 0.75` 可热调，0 仅关闭 Q 混合，多步监督仍生效。缺少训练版本标记的旧配置若为 0.5，首次升级时按原默认值迁到 0.75，其他自定义值保留。要保留 0.5，可在控制台明确指定或用 `--deep-value-mix 0.5` 覆盖，新版保存后按实值恢复。详见[搜索与价值目标](../docs/ai/TRAINING.md#奖励与截断)。

控制台监听本机 8765 端口。学习率、温度、冻结推理模型上限、策略搜索总比例、初始及成熟深搜比例、成熟局数、关键局面倍率、深搜算力目标和保底概率均可在线应用。冻结推理模型默认最多驻留 24 份。旧档上限 16 会迁至 24，其他值保留。显存紧张时可用 `--inference-model-limit 6` 调低，新版保存后再次恢复会保留手动设置的 16。线程数、批量、搜索预算等变更会保存并重启，在途棋局继续，内存回放重新采集。Ctrl+C 或运行目录中的 `STOP` 会请求正常保存。命令行续训前移除本次创建的 `STOP`。

默认使用 8 线程 × 8 局，推理上限 64，学习批量 32，每局每 8 条命令交付样本，样本复用 2，每 128 次更新尝试发布。正式阶段默认 75% 快搜（4 模拟、1 个决策），其余 25% 分为局部搜索（16 模拟、4 个决策）和深搜（基础 16 模拟、2 ply、96 步熔断，决赛分歧时双方各追加 4 次）。深搜基础概率从 1/64 随完整开局自然终局数增加，512 局目标为 8%，标准开局前 10 个单方回合普通学习根乘 2，关键局面乘 3，二者互斥，最高不超过策略搜索总比例。默认按最近 1024 个正式根的实际推理形状估算深搜工作量，目标份额 55%（`--deep-cost-limit 0.55`），普通根保底 1/128（`--deep-floor 0.0078125`）。算力紧张时将一部分未来的深搜名额交给局部搜索。只在正式阶段全深搜可设 `--slow-search-fraction 1 --deep-fraction 1 --deep-final-fraction 1 --deep-cost-limit 1`。标准开局在历史池可用时按 20% 比例尝试历史对战，默认关闭后台自动历史评测。普通局默认上限 200 ply、20,000 条命令，截断结果保留未知。

随机权重启动使用至多 24 局、4 模拟、单步浅展。默认最多 25% 并行槽位预留给人工低血量课程，等首批自产中盘后补入。`--course-fraction 0` 关闭。课程与截断均不计毕业。默认要求 `--warmup-games 32` 盘自然终局且学习过 `--warmup-positions 512` 个不同真值位置。毕业时清零积压信用、发布归档，原浅展局继续至结束。`--warmup 0` 关闭冷启动。毕业后从自然终局前 2–16 ply 的公开状态独立分叉，默认 `--endgame-fraction 0.2`，设为 0 关闭。

学习率默认按 0、10 万、30 万更新分段为 3e-4、1e-4、3e-5。热更新改基础值，`--lr-decay 0` 使用常量。`--consistency-weight 0.05` 控制在收到 t+2 后对 t+1 至 t+6 可用预测等权求均的一致性目标，0 关闭。监控 `curriculum`、`fast_commands`、`local_commands`、`deep_commands`、`proven_wins`、`tactical_comparisons`、`deployment_comparisons`、`course_completed`、`full_completed`、`endgame_completed`、`truncated`、`policy_positions`、`loss`、`effective_lr`、`compute`、`cuda_graphs.state` 与 `cuda_peak_reserved_bytes`。见[v9.5 同机吞吐短测](../docs/ai/history/RECOVERY.md#独立副本与吞吐)。

冻结推理缓存默认 `--inference-model-limit 16`，按需建槽，版本切换时复用网络和连续权重缓冲。归档数量可以超过槽数。先看训练台“推理与评测”，若活跃版本持续超过驻留上限且每分钟换入耗时明显，再按显存余量在线增大上限。

训练期间手工 AI 和历史模型评测共用 `--evaluation-share 0.15` 的设备执行线程时间预算，可在线改为 0.01–1。设为 1 取消限速，`--evaluation-seconds 0` 关闭定时手工评测。每次开训或恢复重新计时，默认 4 小时后冻结首轮。停止训练会一并停止两类后台评测，保留已结束对局，续训不补跑。手动运行的独立评测不限速。

## 保存与评测

用 `export-run` 导出的交接包按同一保存点生成 `run/status.json` 和历史模型清单，解压后可在控制台选择该训练。旧包缺少状态文件时先用命令行 `--resume` 运行并正常保存。`average-weights` 仅选取保存点对手池列出的历史模型，忽略其他分支留在磁盘上的归档。

默认每 600 秒写入一次检查点。旧训练目录原默认的 3600 秒在继续时自动迁移。通过训练台启动的 CUDA、ROCm 和 XPU 训练支持[无人值守恢复](../docs/ai/TRAINING-WEB.md)。明确的 GPU 故障或设备任务卡死后，控制服务等待 60 秒，在独立进程中检查保存点和 GPU，通过后自动续训。每个目录一小时内最多两次，可在控制台取消。关闭浏览器不影响恢复，须保持控制服务运行。单独调用 `run` 只负责保护退出。

控制台和 `run` 共用[内存保护与异常退出](../docs/ai/TRAINING-RUNTIME.md)。32 GiB Windows 主机上，训练进程私有提交达到 24 GiB、系统可提交余量降到 4 GiB 或异常收尾超过 10 秒时，守护进程终止训练，详情见训练目录下的 `failed-memory.json`。恢复时选原目录继续，进度以最近完整的 `checkpoint.pt` 为准。

`checkpoint.pt` 使用 `haojie-selfplay-training-v9`，保存 BF16 网络、FP32 主权重、AdamW 动量、随机状态、公开残局池、人工课程池、三档预算签、算力窗口、在途棋局及可继承子树。回放留在内存并按步无损压缩，容量默认 256 局和 2048 MiB。状态文件 `status.json` 的 `replay_sources` 分别记录真终局、截断局、在途局与人工课程贡献的棋局数、不同位置数、抽样次数与累计价值权重。`--seconds`、`--updates`、`--games` 可限制本次运行。

查看[学习区间诊断](../docs/ai/TRAINING-WEB.md#学习区间诊断)可区分终局、在途和截断损失。`learning.jsonl` 按状态区间记录成功更新的分项均值、峰值、梯度裁剪与跨局混合，`value-monitor.jsonl` 在自然终局时提供原始预测和训练目标的误差对照。

`models/` 存放已归档权重。续训、`--init-weights`、独立评测和权重平均只接受 v9。独立对手可选 easy、medium、hard、extreme 或冻结权重。自动轮次默认沿用 16 模拟，独立 `evaluate` 默认 64 模拟，比较时应统一预算。限时与截断均保留未知。

极难（`extreme`）只在独立评测按需启用，手工方每次行动 5 秒，`--simulations` 设置网络方的预算。沿用同种子换边和完整对计分。定时评测仍只含原三档，冷启动条件和训练对手池不变。使用含极难的原生库，运行中的训练可以继续用原库。另行构建时只在评测进程中用 `HAOJIE_ENGINE` 指向新库。

```powershell
training/.venv/Scripts/python.exe -B -m training.haojie evaluate --checkpoint artifacts/selfplay-v9/checkpoint.pt --opponent extreme --output artifacts/selfplay-v9/extreme.jsonl --games 4
```

## 验证与基准

用 `training/.venv/Scripts/python.exe -B -m training.tests.probe_search --directory artifacts/selfplay-v9` 在 CUDA 上读取指定目录的保存点及前四轮手工评测，检查冲锋空过原谱和 18 个公开反例。目录应替换为实际训练目录。探针只读取数据，不启动学习。

需要分开测试规则模拟流与内部 Gumbel 竞赛流时，用单独的探针库。下列命令用 PowerShell 的临时目录构建，不替换正式 DLL。完整探针在同一局面上比较局部与深搜、16 与 64 模拟，并输出共同候选的 Q 差变化和翻向率。

```powershell
$probe = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('haojie-search-' + [guid]::NewGuid()))
$previous = $env:HAOJIE_ENGINE
try {
    cargo build --locked --release --lib --features search-probe --manifest-path native/engine/Cargo.toml --target-dir $probe.FullName
    if ($LASTEXITCODE) { throw '诊断库构建失败' }
    $env:HAOJIE_ENGINE = Join-Path $probe.FullName 'release/haojie_native.dll'
    training/.venv/Scripts/python.exe -B -m training.tests.probe_search --directory artifacts/selfplay-v9 --noise
    # 选择已完成的镜像轮次。下例为第 27 至 29 轮。
    training/.venv/Scripts/python.exe -B -m training.tests.probe_search --directory artifacts/selfplay-v9 --sweep 27 29
} finally {
    $env:HAOJIE_ENGINE = $previous
    Remove-Item -LiteralPath $probe.FullName -Recurse
}
```

### 固定对手、落点与价值诊断

对局、部署与棋谱复盘使用原生库和独立权重副本。日志统计不启动训练。下面的步数示例来自[回放和校准对照](../docs/ai/history/REPLAY-CALIBRATION.md)，用于新一轮时按实际连续分支调整。

```powershell
training/.venv/Scripts/python.exe -B -m training.tests.probe_pairs --reference reference.pt --candidates a.pt b.pt --seeds 497023 821093 --device cpu --seconds 3600
training/.venv/Scripts/python.exe -B -m training.tests.probe_deployment --weights checkpoint.pt --games 160 --seed 110500 --epochs 8
training/.venv/Scripts/python.exe -B -m training.tests.probe_horizons --directory artifacts/selfplay-v9 --version v9.5 --holdout-updates 300000
training/.venv/Scripts/python.exe -B -m training.tests.probe_horizons --directory artifacts/selfplay-v9 --version v9.6
training/.venv/Scripts/python.exe -B -m training.tests.probe_horizons --directory artifacts/selfplay-v9 --version v9.7
training/.venv/Scripts/python.exe -B -m training.tests.probe_replay --directory artifacts/selfplay-v9 --start 374271 --end 558573
training/.venv/Scripts/python.exe -B -m training.tests.probe_calibration --directory artifacts/selfplay-v9 --version v9.6 --holdout-updates 480000
```

`probe_pairs`、`probe_gradients`、`probe_value_ablation`、`probe_stability` 和 `probe_consequences` 共用训练设备选项。默认 `cuda`，Intel GPU 传 `--device xpu`，CPU 传 `--device cpu`。

- `probe_pairs` 冻结双方，按给定实际局种逐对换边。默认 16 模拟、2 ply、叶温度 1.5。每份候选各限 300 秒，设 0 可不限时。单候选按完成对计分，多候选只比较共同完成的种子。没有共同对时得分留空。CPU 全预算对局可能很慢。在单芯片 TPU 上可为该命令传 `--device tpu`，使用 JAX 冻结推理，最多并发 192 局。为避免冷编译和长局尾部影响共同完成种子，预算足够时用 `--seconds 0`。
- `probe_deployment` 只在 CPU 内存副本上用 FP32 进行小规模策略读出拟合。每个自对弈种子在前十个单方回合随机抽起始回合，之后取首次可比较的部署。按原策略抽两格，再从剩余合法格均匀补两格。三条独立模拟随机带各自在同牌同模式四个落点间共享。按冻结网络逐前缀贪心走到 t+2 或真终局，另记局部四次多选决策的读数。96 条命令内未到达的整组剔除。前两条带生成软目标，末一条只验收。末三分之一局面留出。全域对照用实测格先验加权均值补全，条件对照只归一四格，组合对照均分两项损失。此处无树继承和正式搜索的额外复核。`delta_q` 表示留出四格上相对冻结读出的平均估值增量，`vs_full` 是相对全域对照的逐局差，`legal_tv` 是全合法域概率变化。三者均不计为棋力。无输出权重，不覆盖检查点。
- `probe_horizons` 分析单一连续分支的 `value-monitor.jsonl`。v9.5 默认按 30 万步切分，后续版本默认不切分。指定切分时，两侧都须有完整标准自对弈自然终局。未切分时，跨版本接手局的真实配对另列。分别输出用回合均值重建的对照及日志中真实抽样的配对误差。遇到同版重复局号或回退时先按原保存点分支分别分析。
- `probe_replay` 用自然终局和截断到达步号重放抽局，比较默认 32 行批次的重复、等待时间和单局集中程度。按实际并发设置 `--active`，默认 64。
- `probe_calibration` 按时间留出整局，分别报告原始 V、胜分温度变换、实际深搜 Q 与多步目标代理。默认在切分处排除 64 个在途局号，可用 `--lanes` 调整。
- `probe_terminal_sampling` 重放终局到达。用 `probe_value_batches` 在新目录采集冻结轨迹后，可用 `probe_gradients` 分解梯度、`probe_value_ablation` 在内存对照更新、`probe_value_head` 检验价值头。见[复现实验](../docs/ai/history/VALUE-SUPERVISION.md#复现)。
- `probe_reversals` 核对高置信判反和搜索反向纠错。`probe_weight_average` 用同一批历史换边对比较原权重、四份均值和窗口内指数平均。见 [v9.9 对照及复现](../docs/ai/history/GRADIENT-AND-REPLAY.md)。
- `probe_weight_average --drift` 按实际行动阶段报告各份权重与四份窗口的误差、极端置信度、判反次数及配对标准误。`probe_stability` 使用冻结轨迹和完整 AdamW 副本对照终局跨度、价值头步长和在途校准，不写回训练。见[固定棋谱与回放实验](../docs/ai/history/VALUE-DRIFT.md)。
- `probe_deployment --ablation --rollouts 1` 对照条件监督、扩宽读出和候选交叉注意力。`--include-top` 保留原先验首选。`probe_search --sweep` 需要以当前源码单独构建上述诊断库，比较同根预算、随机场景和决赛复核。见[搜索与部署实验](../docs/ai/history/SEARCH-SAMPLING.md)。
- [部署纵轴](../docs/ai/history/SITE-SYMMETRY.md)用 `probe_site_symmetry` 检查同牌候选与跨回合结果。[集火实验](../docs/ai/history/FOCUS.md)用 `probe_focus` 对照冻结读出。[战术后果](../docs/ai/history/CONSEQUENCES.md)用 `probe_consequences` 在 v9.10 旧轨迹上重建易主标签，与完整优化器配对复测。

### 流水线基准

工程回归与流水线基准使用正式库。Windows 下的 CUDA 和 XPU 基准会在设备初始化后，用 PowerShell 7 读取训练进程的共享和专用 GPU 内存。查看 `utilization.json` 的 `windows_gpu_memory`，只累加本次训练的进程实例。驱动没有计数器时保留空值。共享内存可能与进程驻留内存重叠，不能直接相加。

```powershell
npm run native:test
npx tsx scripts/native/validate.ts --classic
npm run training:web:build
npm run test:training-ui
training/.venv/Scripts/python.exe -B -m unittest discover -s training/tests -v
training/.venv/Scripts/python.exe -B -m training.tests.bench_pipeline --checkpoint artifacts/selfplay-v9/checkpoint.pt --output artifacts/selfplay-v9-benchmark --tasks 128 --commands 8 --trials 1
```

基准冻结反馈可供同一代网络、相同起点和预算重复比较。按起点、命令步号、上下文和该上下文的请求次序匹配，支持同轮跨批逆序返回。基准固定学习源，不将运行中即时产生的内部比较追加到学习批次。算法、存储与指标分别见[训练设计](../docs/ai/TRAINING.md)、[运行时](../docs/ai/TRAINING-RUNTIME.md)和[控制台](../docs/ai/TRAINING-WEB.md)。

`result.json` 的 `inference_service_ms` 按批计时，从进入推理到结果可回填，含打包、网络前向、回传和异步等待，不含请求排队与冻结反馈替换。排队另按请求统计为 `mean_queue_ms`。作业量至少为并发局数的三倍时，`steady_selfplay` 另报扣除首尾各一轮完成局后的自对弈速度、推理延迟、学习更新数和监督样本吞吐。

默认在开局前预付全部学习信用，稳态窗口可能已没有更新。想测推理和学习持续交错的时间，在两边都加 `--pace-learning`。每完成一个任务释放 `--commands` 份信用，含提前自然结束的任务。总学习量、回放源和采样随机流相同。检查 `steady_selfplay.updates` 确认窗口内实际完成的更新数。跨版本比较要使用同一种信用发放方式。

中盘基准从检查点选择 16 个至少走到第 4 ply 的在途局面。各组固定来源回放、起点、搜索种子与学习量。有早于当前版本的历史归档时，每 16 个起点中有 4 个含历史对手。准备阶段可用 `--commands` 和 `--simulations` 缩小来源回放，默认 8 条命令与 4 模拟。以下 PowerShell 命令比较两组并发。跨版本复现时，两边使用相同的基准驱动、夹具和反馈，各自加载配套的训练源码与原生库。4 次模拟使用独立的冻结反馈。

```powershell
$py = 'training/.venv/Scripts/python.exe'
$pt = 'artifacts/selfplay-v9/checkpoint.pt'
$dir = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('haojie-bench-' + [guid]::NewGuid()))
$fixture = Join-Path $dir 'midgame.pkl'
& $py -B -m training.tests.bench_pipeline --checkpoint $pt --prepare-midgame $fixture
foreach ($budget in 16,4) {
    $base = Join-Path $dir "baseline-$budget"
    & $py -B -m training.tests.bench_pipeline --checkpoint $pt --midgame $fixture --simulations $budget --games-per-worker 8 --tasks 192 --commands 2 --trials 1 --output $base
    & $py -B -m training.tests.bench_pipeline --checkpoint $pt --midgame $fixture --simulations $budget --games-per-worker 16 --inference-batch 64 --tasks 192 --commands 2 --trials 1 --feedback (Join-Path $base 'feedback.pkl') --output (Join-Path $dir "candidate-$budget")
}
```

使用 `--execute --feedback <文件>` 可运行单组，`--save-numerics <文件>` 与 `--compare-numerics <文件>` 分别记录、核对相同设备确定性模式下的正式命令、监督、随机状态、网络与完整优化器状态。普通吞吐使用正常的设备算子。独立剖析可在真实检查点副本上设置 `HAOJIE_PROFILE=1`、`HAOJIE_TRACE=<trace.json>` 后运行限时续训。单组基准也会在输出目录保留开启采集时生成的 `profile.jsonl`。

只测 Rust 搜索时使用 `python -B -m training.tests.bench_native <可信检查点路径> --commands 64 --warmups 1 --trials 4`。基准读取在途环境，重建单工作线程搜索，使用固定策略与价值反馈，不写回保存点。每局至多执行指定条数的命令。用 `HAOJIE_PROFILE=1` 查看独占耗时，关闭计时后对照各轮总耗时，先核对命令摘要、自然终局数和请求数。该基准包含 Python 回填开销，不能推算 GPU 整体训练速度。

学习步使用 Eager。CUDA Graph 与 HIP Graph 共用发布版推理分桶，高显存预设对冻结版本使用独立图桶，统计见 `cuda_graphs.frozen_bucket`。训练用 Python 桥与原生库须匹配，批量 ABI 改动后需要重新构建原生库。详见[状态图](../docs/ai/TRAINING-RUNTIME.md#状态图)与[冻结推理与评测实测](../docs/ai/history/INFERENCE.md)。
