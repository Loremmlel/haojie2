# Colab 分支开发路线图

本文件固化 `colab` 分支（切自 `main` 提交 `cb8c16d`）的硬件选型、架构解锁、模型定型与搜索改造计划，作为后续分阶段实施与验收的唯一基线。

全局硬约束仍遵守 [AGENTS.md](../../AGENTS.md) 与 [维护约束](../maintenance/ENGINEERING-CONSTRAINTS.md)：不改游戏规则与 `observe` 公开观察白名单，不破坏正式 RNG 与模拟 RNG 隔离，不触碰主线离线单文件发行与 TS/Rust 规则一致性。

---

## 一、目标硬件与 Colab 账号基线

### 1.1 账号实测基线（2026-12-24）

- **剩余算力**：`200 CU`
- **可用 GPU**：`G4`、`A100`、`L4`、`T4`（`H100` 不可用；可用 TPU `V6E1` / `V5E1`）
- **WSL CLI 凭证说明**：`google-colab-cli`（`0.8.1`）在无桌面密钥环的 WSL Ubuntu 中默认 OAuth2 令牌落盘失败，上云前需补装文件型 keyring 后端（`uv tool install --reinstall --with keyrings.alt google-colab-cli`）或改用 `gcloud` 的 `--auth=adc`。

### 1.2 Colab 现役 GPU 性价比横评（均为纯稠密算力，BF16 含 FP32 累加）

*(Colab CU/hr 随区域与负载动态浮动，以下采用 2025–2026 实测常见区间。)*

| 档位 | 原生 BF16 | 稠密 BF16 (TFLOPS) | 稠密 FP32 (TFLOPS) | 显存 / 带宽 | 配给 CPU / 内存（底座） | 实测消耗 (CU/hr) | 每 CU BF16 | 每 CU FP32 | 每 CU vCPU |
| :--- | :---: | ---: | ---: | :--- | :--- | :---: | ---: | ---: | ---: |
| **T4** (`sm_75`) | 不支持 | — | 8.1 | 16 GB / 320 GB/s | 2–8 核老 Xeon / 13–51 GB | ~1.15–1.44 | — | ~6–7 | 1.7–5.6 |
| **L4** (`sm_89`) | 支持 | **121** | **30.3** | 24 GB / 300 GB/s | 12 核 Xeon Cascade Lake / ~53 GB | **~1.71–2.40** | **~50–71** | **~13–18** | **~5.0–7.0** |
| **A100 40G** (`sm_80`) | 支持 | 312 | 19.5 | 40 GB / 1,555 GB/s | 12 核 Xeon Cascade Lake / ~84 GB | ~5.37–8.88 | ~35–58 | ~2.2–3.6 | ~1.4–2.2 |
| **A100 80G** (`sm_80`) | 支持 | 312 | 19.5 | 80 GB / 2,039 GB/s | 12 核 Xeon Cascade Lake / ~167 GB | ~7.52–12.8+ | ~24–41 | ~1.5–2.6 | ~0.9–1.6 |
| **G4 · RTX PRO 6000** (`sm_120`) | 支持 | **~500** *(稀疏 1000)* | **~120** | **96 GB GDDR7 / 1,597 GB/s** | **48 核 AMD EPYC Turin (Zen 5, 4.1 GHz)** / ~177 GB DDR5 | **~6.71–10.05** | **~50–75** | **~12–18** | **~4.8–7.2 (Zen 5)** |
| **H100 80G** (`sm_90`) | 支持 | 989 | 67 | 80 GB HBM3 / 3,350 GB/s | 12 核 Xeon Sapphire Rapids / ~230 GB | ~18.05+ | ~55 | ~3.7 | ~0.66 |

### 1.3 双档硬件使用策略

浩劫属于 **Rust CPU 重度自对弈搜索 + 中小批量 GPU BF16 推理 + FP32 头部与 AdamW 更新** 的混合负载，核心结论如下：

- **`A100` / `H100` 避坑**：同样只配 12 核老 Xeon / Sapphire Rapids，每 CU 换得的 CPU 核数与 FP32 算力大幅倒挂，易出现“高价显卡等 12 核 CPU 喂数据”。
- **`T4` 排除**：无硬件原生 BF16，无法通过 `device_for_bf16('cuda')`。
- **双档自适应**：
  - **`L4` 档（开发调试、剖析验收、搜索消融主力）**：~1.9–2.7 CU/hr，24 GB 显存 / 12 vCPU（6 物理核）/ 53 GB 内存，推荐 `workers=8`，并发 224 局（`8×28`），`inference_batch=128`，`wave_slots=2`。
  - **`G4` 档（正式高并发长训主力）**：~8.7 CU/hr，96 GB GDDR7 / 48 核 Zen 5 / ~177 GB DDR5，推荐 `workers=36–42`，并发 512–1024 局，`inference_batch=256`，关闭回放 `zlib` 压缩直接吃大内存。注意 Blackwell `sm_120` 需配 CUDA 12.8+ 对应的 PyTorch 2.15+ wheel。

---

## 二、已定型的固定模型规格（~28M 级）

既然新路线更依赖网络直觉、同时避免 50M+ 巨型模型拖慢训练迭代与检查点开销，**固定采用 27.24M 参数架构**（主线 5.16M 的 5.28 倍，单份 BF16 仅 ~54.5 MB，训练态 ~490 MB，48 槽冻结驻留 ~2.62 GB）：

| 模块 | 现主线（`256×6×8`） | `colab` 固定规格（`512×8×16`） | 参数量 | 是否触碰 Rust FFI |
| :--- | :--- | :--- | ---: | :---: |
| **主干 `blocks`** | `d=256, L=6, H=8, exp=4` | `d=512, L=8, H=16, exp=4` (`head_dim=32`) | 25,219,072 | 否 |
| **记录网络 `records`** | `256 → 256 → 256` | `512 → 512 → 512` | 525,312 | 否 |
| **输入嵌入与属性** | `state/roles/kinds/attributes/norm` | 随 `d=512` 同步扩展 | 156,160 | 否 |
| **关系偏置 `relations`** | `16 → 32 → L·H` | `16 → 64 → 128` | 9,408 | 否 |
| **价值池化与 `value` 头** | 单头 `live_query` + `4d → 128 → 3` | **4 头 `live_query`（分片聚合保持 `4d=2048`）** + `2048 → 512 → 3` | 1,052,675 | 否 |
| **全局辅助 `auxiliary`** | `d → 64 → 4` | `512 → 256 → 4` | 132,356 | 否 |
| **逐单位后果 `unit_future`** | `ScalarLinear(d, 2)` | 2 层 MLP：`512 → 128 → 2`（GELU + `ScalarLinear`） | 65,922 | 否 |
| **策略主路与空间旁路** | `POLICY_WIDTH=32`, `local_policy(16/8/8)` | 保持 `ENTITY_WIDTH=66` / `POLICY_WIDTH=32` 投影接口不变 | 81,865 | 否（暂不动） |
| **总计** | **5,164,898** | **`27,242,770`（~27.24M）** | **27,242,770** | 零破坏 Rust 策略 ABI |

### 扩容配套联动修正
1. 在 `Config`、`Compute`、`Trainer`、`web/settings.py` 暴露 `expansion` 与各头部宽度配置，保存新格式标识并在恢复时校验一致。
2. 首层反向梯度限幅 `qkv_grad_limit`（[compute.py](../../training/haojie/runtime/compute.py)）改为可配，并按 $\sqrt{d/256}$ 缩放（`d=512` 时默认约 `0.0707`），避免大主干被 256 维的绝对阈值过度截断。
3. Rust 算力护栏估算公式（[pool/ffi.rs](../../native/engine/src/learning/pool/ffi.rs)）按主干宽度与层数校准二次项与线性项比例。
4. 后续若需要进一步增强策略头表达，再立项同步扩展 Rust `POLICY_WIDTH`（主线 [SEARCH-SAMPLING.md](history/SEARCH-SAMPLING.md) 离线测试显示固定主干下扩策略读出收益微弱，因此先吃满主干与价值/关系/辅助头红利）。

---

## 三、架构与并发瓶颈清单（面向 L4 / G4 改造）

主线实测（[INFERENCE.md](history/INFERENCE.md)）在 8c16t + 6GB 上 64 局时平均推理批量仅 **8.57**、`frozen_small`（≤3 行）占 **39.65%**、权重切换率 **96–99%**。上 L4 / G4 前必须解除以下遗留约束：

1. **Rust 组批与 CUDA Graph 天花板**
   - [packing.rs](../../native/engine/src/learning/pool/packing.rs)：`graph_b` 桶上限为 `64`，超 64 静默退回 Eager → 扩充至 `96, 128, 192, 256`。
   - [batching.rs](../../native/engine/src/learning/pool/batching.rs)：`Plan::new` 训练期放行阈值写死 `.min(32)` → 改为按配置随 `inference_batch` 与活跃局数自适应。
   - [pool/mod.rs](../../native/engine/src/learning/pool/mod.rs)：`record_window` 钳死 `1..=2` → 放宽至 `1..=8`，防止 36+ Rust 线程等 Python 协调线程回执阻塞。
   - [pool/ffi.rs](../../native/engine/src/learning/pool/ffi.rs) & [compute.py](../../training/haojie/runtime/compute.py)：边界叶节点（`boundary=true`）无需策略上下文，却仍计算并 D2H 拷贝 `66*N + 32*M`（浪费 ~14% 带宽）→ 支持边界纯价值推理快路径（或按批裁剪 D2H）。
2. **Python 并发、缓存与 GPU 流水线**
   - [config.py](../../training/haojie/runtime/config.py) & [continue.ipynb](../../training/colab/continue.ipynb)：取消 `min(8, cpu_limit())` 硬限；[settings.py](../../training/haojie/web/settings.py) 放宽总并行局数上限（支持 G4 跑 512–1024 局）。
   - [state_graph.py](../../training/haojie/runtime/state_graph.py) & [compute.py](../../training/haojie/runtime/compute.py)：扩大 `max_graphs` 与 `frozen_capacity`，避免新增大批量桶引发 LRU 重捕抖动。
   - [storage.py](../../training/haojie/runtime/storage.py)：`Weights.cache_bytes`（原仅 256 MiB，28M 模型仅能缓 4 份）改为可配并随高内存放大至数 GiB；新增可关闭回放 `zlib` 压缩的选项，用 G4/L4 大内存换回 `haojie-io` 线程 CPU。
   - **历史对手池窗口化**：修复 `history_fraction=0.2` 在 20+ 归档版本间完全随机抽取导致的 ~40% 小批碎片——每轮窗口固定激活少数历史版本（例如 2–4 个），跑满一定局数再轮换下一批，既保留对手池多样性又把历史推理批量抬到 16–64+。
   - **GPU 流水线与学习步去同步**：扩展 `InferenceWaves` 在途槽位（2 → 3–4）；消除 `update_steps()` 中 `backward()` 与 `optimizer.step()` 之间的 CPU 强同步停顿；合并 `batch_losses()` 的多段小 H2D 拷贝。
3. **Colab 落盘与启动器**
   - 所有热读写（`.training.lock`、`status.json`、`learning.jsonl`、`value-monitor.jsonl`、`checkpoint.tmp`、回放/模型缓存）改放本地 NVMe（`/content/work`），彻底避开 Drive FUSE 引发的锁失败与 600 秒 `SAVING` 心跳强杀；完整 `checkpoint.pt` 与归档权重定时异步备份到 Drive（或通过 `colab download` 拉取）。
   - 提供独立的 Colab 启动脚本（支持 `colab run` / `colab exec` / Notebook），按 `nvidia-smi` 与 `cpu_limit()` 自动匹配 `L4` / `G4` 配置档及兼容的 PyTorch CUDA wheel。

---

## 四、搜索改造方案（少损失降算力 + 拉长视野）

### 4.1 痛点与主线实证
- 浩劫一回合含多单位多行动（可达数十条原子命令），当前 `v9.6` 每条命令平均触发 **26–29 次 GPU 推理**，慢搜命令平均近 **100 次推理/条**。
- 经典模式对手每回合有放回随机抽 2 张（26/28 池，数百种抽牌组合）。主线 [SEARCH-SAMPLING.md](history/SEARCH-SAMPLING.md) 实测将预算从 16 拉高 4 倍到 **64 模拟**（成本 31,105 → 105,155），Q 误差反而几乎不变（`0.07565 → 0.07628`），且两次随机流选招不一致率仍高达 **44.12%**——说明传统 MCTS 穿过随机抽牌回合做几十次展开，算力几乎被对手抽牌方差吞噬。

### 4.2 阶段化改造路线（融合文献与浩劫规则特性）

- **S1a：己方回合内精搜 + 回合末 Afterstate 截断估值（主攻）**
  - 参考 *TD-Gammon* / *2048* / *Stochastic MuZero*（Antonoglou et al., ICLR 2022）的 Afterstate 思想：常规搜索在**己方 `End Turn` 边界**截断，直接由 28M 大网络预测回合末局面价值 $V_{\text{after}}$（自然对对手下一回合所有随机抽牌与应对求期望），彻底省去对手多子回合的昂贵展开与抽牌方差。
  - 对高危关键根（基地残血、场上存在处决 18 / 策反 22 / 延迟风暴 / 冰标 / 敌方进入基地射程等），保留按需跨回合验证，防止漏掉直接反杀。
  - 训练期可配套引入 *Suphx*（Li et al., 2020）式轻量辅助目标（仅训练时监督经过对手回合后的场面/血量变化，推理期严格遵守 `observe`），进一步强化 $V_{\text{after}}$ 表征。

- **S1b：精确状态置换表（先探针量化，绝不做有损次序剪枝）**
  - **关键规则约束**：浩劫不同单位的攻击、移动、技能、名刀、投石标记、实时部署行（+2 人数优势）、献祭与光环交互极强，**先动 A 还是先动 B 往往产出完全不同的局面，严禁做启发式“强制按顺序行动”剪枝**。
  - 若引入置换表（Childs et al., 2008），只允许**零损失精确状态哈希合并**——仅当两条路径实际走完后到达**完全规则等价的状态**（例如后方无交互棋子各自前推、互不影响的两次部署）才复用编码与统计。
  - **先测再做**：在动手改 Rust 树结构前，先写诊断探针在真实自对弈/搜索轨迹上统计精确状态碰撞占比；若占比显著（例如 ≥10–15%）才落地，否则把复杂度省下来优先投入 S1a 与 S2。

- **S2：FH-EMCTS 式非对称长视野推演（把视野拉到 3–4 ply）**
  - 参考 *FH-EMCTS*（Baier & Cowling, AIIDE 2018）与 *A3N*（Moraes et al., AIIDE 2018）：先用 S1a 选出己方本回合排名前 $k$（如 3–4 个）的完整回合末候选局面；再用**完全相同的 $M$ 组配对随机抽牌种子（CRN）**进入对手回合，但**对手与后续第 3–4 回合不开树搜索**，直接用 28M 网络策略头做**批处理 0-搜索贪心推演（Batched Policy-Greedy Rollout）**（全部 $k \times M$ 条推演合入同一 GPU batch 并行推进，总延迟近乎单条推演，可按需叠加斩杀/关键法术轻预检）。
  - 在极低增量算力下获得 3–4 回合战略视野，且因 CRN 配对抽牌，候选间 Q 差方差远低于传统独立采样 MCTS。

- **S3（远期可选）：混合隐空间对手回合跳步**
  - 待 28M 网络在 S1/S2 上训出高质量棋盘表征后，再探索 *Stochastic MuZero* / *UniZero* 风格的对手回合隐空间跳步头（输入己方回合末隐状态 + $K$ 个离散 Chance Code，单次 GPU 前向跳过整个对手回合，己方回合仍严格走 Rust 精确规则以杜绝规则幻觉）。

---

## 五、分阶段实施里程碑与进度

- [x] **阶段 0：规划与分支初始化**
  - [x] 核对 [continue.ipynb](../../training/colab/continue.ipynb) 与 v9.11 管线兼容差距
  - [x] 审计 8c16t + 6GB 架构与并发瓶颈
  - [x] 调研多单位多行动 + 高随机抽牌搜索论文
  - [x] 横评 Colab 现役 GPU（确认 L4 + G4 双档策略与 `200 CU` 账号权限）
  - [x] 切出 `colab` 分支并固化本路线图文档
- [x] **阶段 1：高配硬件与 Colab 基础设施解锁**
  - [x] Rust 池解锁：扩充 `graph_b` 至 256、解除 `Plan::new` 的 `.min(32)` 限制、放宽 `record_window` 至 8、边界纯价值推理裁剪（`hc_pool_reply_values`）
  - [x] Python 并发与缓存解锁：放宽并发上限至 2048、扩容 `StateGraphs`/`Weights.cache_bytes`/高内存无压缩回放（`replay_compress=0`）、窗口化历史对手池（`opponent_window`）、多槽 `InferenceWaves`（`wave_slots`）、复用锁页标签缓冲
  - [x] Colab 本地 NVMe 运行 + 异步 Drive 同步启动脚本（[launch.py](../../training/colab/launch.py)，自动识别 `L4` / `G4` / `A100` 预设）
  - [x] 本机回归验收（Rust 106/106 + clippy 0 警告、Python 236/237 通过 [本机 `2.14.0+xpu` 缺 CUDA & PyTorch 2.15 导致 1 项版本校验失败 + 5 项 CUDA 跳过]、`test:training-ui` 3/3、`deploy:check` 通过）
- [x] **阶段 2：固定 28M 模型（`512×8×16` + 拓宽各头）**
  - [x] 实现 `512×8×16` 主干 + `relations(64)` + 4 头 `live_query` + `value(512)` + `auxiliary(256)` + 2 层 `unit_future(128)`（精确 `27,242,770` 参数，新格式 `entity-wdl-v9.4` / `architecture_v94`，默认头沿用 `v9.3` 零破坏）
  - [x] 接通 `expansion`、按 $\sqrt{d/256}$ 缩放 `qkv_grad_limit`（仅 `d > 256` 放大）、校准 Rust 算力护栏比例、接入 [launch.py](../../training/colab/launch.py) 新训默认 28M 预设（`--resume` 自动跳过）并完成全套单测验收
- [x] **阶段 3：搜索改造 S1 + S2 与探针实证**
  - [x] 实现 S1b 精确状态置换表碰撞率探针（[probe_transpositions.py](../../training/tests/probe_transpositions.py) + `audit.transpositions`），在 15 组开/中/残盘共 120 个深搜根（16 模拟）上完成实测
  - [x] 实现 S1a 回合末 Afterstate 截断模式（`afterstate_turn=1`，普通根 `depth=1` 停在己方 `End Turn` 后，高危 `critical` 根保底 `depth=2`）
  - [x] 实现 S2 Top-$k$ + CRN 配对随机带 + 批处理 0-搜索策略贪心长视野（[horizon.rs](../../native/engine/src/learning/search/horizon.rs)，48 步防踱步熔断、按 `TransitionOrigin::Retained` 精确保护宿主持久节点，接入 `--search-mode colab|classic`）
  - [x] 本机全量回归验收（Rust 108/108 + `clippy` 0 警告、Python 140 项全绿 [2 项无 CUDA 跳过]、`test:training-ui` 3/3、`deploy:check` 通过）
  - *(注：固定预算下与主线 `v9.6` 的换边棋力对战与 Q 误差对照须使用有效训练权重，安排在阶段 4 Colab GPU 跑出模型后执行。)*

### 阶段 3 实证基线（2026-12-24，15 组局面 × 120 根 × 16 模拟，CPU 参照）

| 模式 | 视野 | 每命令编码 (`encodes/cmd`) | 等效算力 (`cost/cmd`) | 推理总批次 (`batches`) | 最大单批 | 耗时 (s) | 现有 `StateKey` 命中率 | 去 ID 规范棋盘额外命中率（边界） |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9.6` 基线 | 2-ply | 213.22 | 6,573.1 | 25,601 | 1 | 82.68 | 1.57% | 0.20% (0.00%) |
| **S1a Afterstate** | 1-ply（高危 2-ply） | **109.66** (-48.6%) | **3,398.9** (-48.3%) | **13,174** (-48.5%) | 1 | **40.58** (2.04×) | 2.38% | 0.42% (0.04%) |
| **S1a + S2 批推** | **3-ply**（CRN 双场景） | 233.55 (+9.5%) | 7,252.7 (+10.3%) | **14,754** (-42.4%) | **8** | **61.72** (1.34×) | 2.31% | 0.32% (0.03%) |

- **S1b 数据驱动决策**：浩劫不同单位的攻击、技能、标记与实时部署行交互极强，去掉 `serial` 和实体 ID 排序后的额外规范碰撞率仅 **0.20%–0.42%**（边界节点仅 **0.00%–0.04%**）。因此**不在生产热路径增加额外规范棋盘缓存**，仅保留 `audit.transpositions` 诊断字段，零额外复杂度与零误复用风险。
- **S2 批推特性**：S2 仅在深搜根（`step_limit == DEFAULT_STEP_LIMIT`）触发，且把 $k \times M$ 条推演并入同一 GPU batch（单局 `max_batch=8`、总批次数反比 `v9.6` 少 42.4%），在 L4/G4 高并发大批量下增量开销极低。

- [ ] **阶段 4：上 Colab GPU 实测与长训**
  - [x] 推送 `colab` 分支至 GitHub 并补充网页端一键入口 [colab_train.ipynb](../../training/colab/colab_train.ipynb)（避开 `colab-cli` 对高端 GPU 的 30 秒 503 超时问题与高频重试风控）
  - [x] 接入原版训练 WebUI 控制台（`--colab-proxy` + `--colab-preset` + `--backup-root`），通过 Colab 原生端口代理免隧道打开全屏看板，自动预填 27.24M + S1a/S2 参数并后台异步同步 Drive
  - [x] 在真实 Colab **L4**（亚洲区 `2.73 CU/hr`，22.0 GiB / 12 vCPU / 53 GiB RAM，升级 PyTorch `2.15+cu132`）完成 `HAOJIE_PROFILE=1` 体检短测与稳态剖析验收：
    - 精确 `27,242,770` 参数（`entity-wdl-v9.4`），显存峰值 **`1.05 GiB`**（预留 `1.37 GiB`），RSS `3.05 GiB`
    - CUDA Graph 复用率 **`94.47%`**（49 图、`eviction=0`、`recapture=0`），多槽重叠率 **`76.5%`**
    - 平均推理批量 **`79.8–90.9`**（较主线 `8.57` 提升 9–10×），首版发布后 `frozen_small = 0%`（`frozen_large` 均批 `81.9`）
    - 吞吐 **`459–475 命令/秒`**（约 2 万次 `batch=64` 更新/小时），S1a + S2 3-ply 深搜算力占比 `41%–46%` 低于 55% 护栏
    - 实盘进入中后期大盘面后，12 vCPU（6 物理核）与 `wave_slots=3` / `inference_batch=256` 出现平均批量塌陷（降至 `10.32`）、Rust CPU 瓶颈（71%）与大桶 CUDA Graph 显存膨胀（13.96 GiB）；据此已完成 Rust 热路径零规则改动优化（中后期自对弈请求吞吐 +30.3%、`decoder` 耗时 -28.6%、高并发合批窗口防碎片）并将 L4 预设回调为 `workers=8, games_per_worker=28, inference_batch=128, wave_slots=2, frozen_capacity=192`
  - [ ] 启动 L4 / G4 28M 正式长训，并在训出有效权重后补跑 S1a+S2 与主线 `v9.6` 的固定预算换边棋力对战
