# 浩劫 · 架构与接入边界

## 运行入口

| 入口            | 调用关系与职责                                                               |
| --------------- | ---------------------------------------------------------------------------- |
| 页面与 Node CLI | 通过 [TS 适配层](../src/engine/wasm.ts)调用 Rust/WASM，持有独立的 v2 快照    |
| 联机宿主        | 校验外部命令结构并传入已认证席位，Rust 裁决、执行和生成分席公开视图          |
| Web Worker      | 接收已编译的模块及公开观察，独立实例完成决策                                 |
| 原生训练        | Rust 工作线程直接调用内部规则、编码和搜索，通过 C ABI 与 Python 交换批量结果 |

## 规则与状态

[规则内核](../native/engine/src/library.rs)以 [命令时序](../native/engine/data/command-timing.rs)和[动作模板](../native/engine/data/action-plans.rs)组织预检、结算及反应。规则、图鉴和分类取自 [rules.json](../native/engine/data/rules.json)。[预检批次](../native/engine/src/commands/inspection.rs)在同一局面复用查询。结算分支成功才提交，随机带独立于权威局面。公开根、工作分支、存储和句柄生命周期见[运行内核](ai/RUNTIME.md)。

[命令协议](../src/engine/commands/protocol.ts)拒绝非法字段与越界数据。Rust 按队首反应、已锁定席位、棋子所有权及回合外巨大化判断权限。界面暂存未完成的路径和材料，向内核请求下一步选择和正式校验。客户端存档和公开视图各自经过[结构校验](../src/engine/runtime/validation.ts)。棋子时钟、行动预算和作者反馈优先级见[维护约束](maintenance/ENGINEERING-CONSTRAINTS.md)。

## AI 与训练

经典模式常规工作量和默认极难搜索在 Rust 内部完成。神龛、诊断轨迹和自定义限时的策略编排位于 `src/ai`，使用同一 Rust 内核模拟。预算、收尾与缓存见[AI 算法](ai/AI.md)。Worker 接收公开观察，页面控制取消、展示节奏和回执校验。

普通局训练在单个 Python 进程内运行 GPU 主线程、协调线程和 Rust 固定工作线程池，通过批量 C ABI 交换数组。GPU 批量计算状态表示和胜平负预测，Rust 用同版本的冻结策略头在本地为合法前缀评分。手工 AI 只用于评测。Web 控制运行在独立进程。网络规模和默认参数见[当前状态](ai/STATUS.md)，搜索与监督目标见[训练设计](ai/TRAINING.md)，命令见[运行入口](../training/README.md)。

## 页面、样式与表现

`Game.tsx` 是组合根。控制器协调选点与命令，会话层负责持久化和视听生命周期，展示组件通过 props 接收数据。复杂技能结算不放进 React。

同格的地标与随从由目标层区分，反应选层只属于当前队首。友军叠放有多个可选目标时按顺序列出棋子、生命与装备，只有一个合法目标就直接提交该步。最终命令仍使用实体 ID。换回合、修订号或选择时，未完成的交互不转移给下一条反应。

组件的 CSS、状态样式和响应式规则就近维护。`styles/index.css` 控制导入顺序，最后处理减少动态效果；跨功能颜色与尺寸使用 tokens。`.hj-game` 限定组件作用域，宿主页面的 body 重置不进入组件。

当游戏容器宽度达到 1100px 时，完整 9×13 正方形棋盘和主要控制一屏可用，长侧栏独立滚动。棋盘按可用宽高等比适配，宿主可用 `--haojie-height` 指定高度；手机保留自然文档流。快捷键仅作用于当前获得焦点的游戏实例。

`GameEvent` 保存事实、路径和来源 / 目标快照。特效、动画和默认关闭的音效观察结算结果；表现不驱动伤害、反应或计时，也不消耗规则随机数。会话替换或卸载时释放表现任务。细节见[特效说明](VFX.md)。

`UnitText` / `UnitLink` 共用图鉴与名称链接，`RuleReference` 以稳定类型区分同名单位和词条。查看实例时从最新公开局面派生，不把旧棋子对象保存为界面状态。

## React / Next.js 接入

源码嵌入先在项目根执行 `npm run build` 准备内核模块。

```tsx
'use client';
import { HaojieGame } from './haojie/src';

export function Match() {
  return (
    <HaojieGame
      storageKey="site.haojie.match-001"
      onStateChange={(state) => console.debug(state.ply)}
    />
  );
}
```

`initialState` 和 `initialMatch` 在本地会话挂载时读取。切换 `storageKey` 会销毁旧会话及其 Worker、选点和文件读取，按新键初始化。宿主显式提供的 `initialState` 优先于本机存档。同键下替换对局使用新的 React `key`。多个实例使用不同 `storageKey`，或设为 `null` 交给宿主持久化。`onStateChange` 接收完整 GameState。

联机视图和本地 AI 使用同一份逐层公开投影，覆盖手牌、反应来源、特性、效果及两份时钟快照。联机展示再附加允许公开的战报与事件。录像指纹保留历史字段顺序，搜索内部键沿用规范顺序，两者都不负责向外传递对象。

联机入口 `HaojieOnlineGame` 接收宿主修订快照和明确回执，与本地入口共用 GameSurface、交互和表现。服务端使用 `applyPlayerCommand` 校验结构及操作者权限，以 `getPlayerView` 生成各玩家的嵌套公开视图。账号、房间、WebSocket、去重、重连和持久化由宿主负责，见[联机协议](ONLINE-ADAPTATION.md)。

## 保存、发行与验证

`Session` 保留 60 步运行时撤销缓存；持久化使用初始局面、全部实际命令路线和当前局面的增量记录。导入同版重放并核对终态后才替换会话。2.x / 3.0 继续使用 GameState v2 与 `haojie.session.v2`，旧存档兼容见[存档说明](session/SAVES.md)。

esbuild 将 WASM、React、CSS、游戏和 Worker 内联为一个 HTML。构建拒绝运行时外部导入与额外分包，保留第三方许可。Pages 根发行物与源码一同提交，CI 用 `deploy:check` 检查一致性，见[发布说明](PAGES.md)。

行为测试维护可观察规则、非法操作原子性和数据恢复。浏览器测试直接操作离线发行物；跨绑定验收比较原生与 WASM 预检、完整后继、公开观察和驻留恢复。入口见根 [README](../README.md)。
