# 浩劫联机接入与宿主契约

[公共入口](#公共入口) · [提交与回执](#宿主输入与提交契约) · [并发暗选](#并发暗选与过期命令) · [重连与恢复](#保存与断点续玩) · [验证](#例子与验证)

## 范围与不变量

本地 `HaojieGame` 使用 `initialState`、`initialMatch`、`storageKey` 和 `onStateChange`，保留 v2 存档、单 HTML、人机 Worker 与历史回放。联机 `HaojieOnlineGame` 接收持续更新的玩家视图，客户端提出命令，最终结果由宿主裁定。两个入口共用棋盘和规则。

游戏仓库维护：规则、运行时命令校验、游戏内操作者权限、玩家视图及事件可见性、受控交互、表现生命周期。网站维护：认证席位、房间协调、WS、持久化、提交编号/幂等、修订号、重连、部署版本匹配。网站不包含棋子技能特判，也不必固定使用D1。

## 共享组件

```text
HaojieGame：本地Session、历史、存档和AI调度
        │
        ├── useGameInteraction：操作菜单、选点、选路、完整Command
        ├── GameSurface：同一棋盘、面板、规则、图鉴
        └── useGamePresentation：事件、动画、音效
        │
HaojieOnlineGame：宿主快照、连接状态、明确提交回执
```

本地仍通过 `dispatch/applyCommand` 执行，并同步得到结果；在线提交只返回等待状态，不能直接推进游戏或随机抽卡。在线入口不挂载本地会话、AI和存档工具，不注册撤销/重做快捷键，不提供本地新局、换边或AI接管。规则、图鉴、查看棋盘和音效仍可用。

`GamePosition` 不含 `seed/rng`，供共享展示与查询使用；完整 `GameState extends GamePosition` 才能用于权威结算。没有把公开视图强制转换为GameState，也没有补假随机数。

## 公共入口

服务端直接导入 `src/engine/index.ts`，不从React根入口导入：

```ts
import {
  createGame,
  applyPlayerCommand,
  getPlayerView,
  parseCommand,
  actorCommandError,
  canRebasePlayerCommand,
  HAOJIE_RULESET,
  PLAYER_VIEW_VERSION,
} from './haojie/src/engine';
```

`applyPlayerCommand(state, authenticatedPlayer, unknownCommand)` 先验证外来JSON字段、参数类型/范围和操作者，再调用原规则结算。操作者必须来自网站认证后的席位；命令中的 `player` 不可冒名。普通行动、反应、双方独立暗选与超级BW回合外技能均由游戏模块判断。非法命令抛出 `RuleError`，原状态和随机数不变。

`actorCommandError` 只做操作者权限判断，可接受尚未选完目标的 UI 意图。`parseCommand` 接受普通 JSON 对象、拒绝未知字段，并限制 ID、数组、路径长度及坐标。命令和 v2 存档共用实体 ID 的 1～150 个 UTF-16 码元上限，ID 数组仍最多 128 项。宿主单独限制消息总字节数、提交频率和账号权限。

`getPlayerView(state, viewer)` 返回 `PlayerView`，包含 `viewVersion`、`ruleset`、`viewer` 和 `state`。顶层、反应源、时钟快照、棋子效果、事件身份/坐标均显式投影；不含Session、撤销历史、随机状态。双方手牌和神龛候选保持公开。共同揭示前仅保留查看者自己的最终选择/玉碎奇偶，暗选日志与动画使用封闭的公开描述。

接收组件在创建棋盘前核对版本、结构、席位与暗选可见性。缺失反应数组、携带完整随机状态、替另一方发送未揭示选择等输入会显示同步错误。宿主仍须在发送前生成对应席位的公开视图。传入更新后保持对象不可变，新局面使用新修订号。

React 入口可从 `src/index.ts` 或受控组件文件导入。

```tsx
'use client';
import {
  HaojieOnlineGame,
  type HaojieOnlineGameProps,
} from './haojie/src/ui/online/HaojieOnlineGame';

export function Match(props: HaojieOnlineGameProps) {
  return <HaojieOnlineGame {...props} />;
}
```

入口自带作用域样式，不需要复制棋盘或从站点重写样式。无需发布npm包；按固定Git提交引用/同步即可。

## 宿主输入与提交契约

```ts
interface OnlineUpdate {
  matchId: string;
  revision: number;
  kind: 'update' | 'snapshot';
  view: PlayerView;
}

type CommandReceipt = { ok: true; revision: number } | { ok: false; message: string };
```

组件属性是 `update`、`connection`（`connecting/connected/disconnected`）、可选 `disabled`、可选 `error: { id, message }`，以及 `onCommand(command, { baseRevision, signal }) => Promise<CommandReceipt>`。

宿主每次传入完整玩家视图。`revision` 是房间单调递增修订号，不是 `ply`、`serial` 或存档 `version`。同一对局的重复/较旧更新不覆盖新局面，也不重复播放动画。`kind: 'snapshot'` 用于首次载入与重连，恢复局面而不回放历史。普通修订更新不会重挂载棋盘；只有真正更换 `matchId` 或认证席位才重建会话。不要重复使用同一 `matchId` 表示新的对局。

宿主每次发布的 `update` 和 `view` 都是不可变快照。视图更新时传入新对象。受控组件只缓存已接受的宿主视图，权威结算始终在服务端进行。

提交时组件立即上锁。广播与回执独立：只有收到成功回执，并已收到至少该回执修订号的局面，才解除本次提交锁，二者先后顺序不限。对手广播不能充当本次回执。显式拒绝显示错误并恢复操作；宿主异常抛出也会显示错误。`error.id` 用于区分宿主主动推送的新错误。

请求编号由网站生成并维护。连接重试须沿用同一个请求编号，服务端去重，不能再次执行已经提交的攻击。成功回执必须对应已持久化的状态、修订号及请求结果；不要在持久化前确认成功。

示例按席位和请求编号查找回执。通过命令格式校验后，原修订号和命令值相同就返回首次裁定结果。对象字段顺序可变，路径、献祭等数组保留顺序。同一编号换修订号或内容会被拒绝，格式错误的请求不进入裁定记录。

断线或组件销毁会触发 `AbortSignal`，但这只取消客户端等待，不能撤销已经提交的服务端命令。对于超时、丢回执等“结果不确定”情况，网站应将连接标为 `connecting/disconnected` 并同步快照/查询原请求结果，确认后再恢复 `connected`；不能当作明确失败直接盲重放。宿主负责超时策略，组件不创建传输重试循环。

`disabled` 表示网站的维护、同步等外部锁，不应简单设为 `active !== viewer`。回合外免费技能和对手反应仍可能属于本人；游戏模块决定哪些操作可用。

## 并发暗选与过期命令

`canRebasePlayerCommand(state, actor, command)` 是游戏侧的狭窄策略入口：目前只允许仍处于首次暗选窗口、尚未提交的玩家完成独立选择。两人可以基于同一旧修订提交神龛，先到的一方不应使另一方永远卡住。网站调用此接口，无需自行判断神龛技能或模式。

其他过期移动、攻击等一律重新同步，由玩家重新选择，不自动重放。宿主仍须确保房间命令串行/原子提交；这个查询不是并发锁，不提供身份认证或持久化。未来若新增可重复进入的秘密选择窗口，应同时引入并校验对应窗口标识，而不能扩大旧命令重放范围。

## 公开查询的准确含义

`inspectCommand(position, command)` 返回 `available/uncertain/invalid`。公开预检共享原规则代码，但在首次需要私有随机值时停止，不猜测结果，也不返回假想的新状态。`queryCommandError` 和 `canAttemptCommand` 支持现有操作菜单、目标和路径选择；“可尝试”不等于服务端保证执行成功。

公开信息能确定的冻结、回合、射程、占位等仍可正常提示。依赖随机结算之后才能确定的情况，可能最终由服务端拒绝，必须走上述失败恢复路径。完整本地GameState的预检继续执行原 `commandError`，不改变本地提示、随机序列或正式结算行为。

## 保存与断点续玩

断线重连和退出现有对局后的续玩由宿主负责。`GameState` 包含完整局面、`seed/rng/serial`、手牌、技能状态、未决反应、部署行兼容字段、神龛秘密选择及局部时钟快照。[联机测试](../tests/session/online.test.ts)验证 JSON 往返后继续相同命令得到相同局面与随机状态。

宿主应在服务器持久化一个包含完整GameState的存档封套，并保存规则标识、准确源代码提交、房间ID、双方认证席位、状态、单调递增revision及请求去重结果。已有每步原子持久化时，“保存”通常只需暂停/保留房间，不必再造一份引擎存档。

恢复时取回权威状态，检查版本与数据结构，重新鉴权席位，再分别调用 `getPlayerView`，用 `kind: 'snapshot'` 交给 `HaojieOnlineGame`。浏览器只接收本席的公开视图。禁止发送完整存档、`seed/rng` 或另一方未揭示的选择，也不能把 `PlayerView` 补随机数后当作权威存档。

沿用原回合与待处理反应，禁止重新建局、抽牌或执行回合开始。部署权限由引擎按[当前棋子实时计算](RULES.md#棋盘与部署)，公开视图反映当前可部署行。宿主无需维护第二份行权限，旧档的 `deployRows` 仅供兼容。

一次成功命令的局面、revision与去重回执必须原子保存后再确认成功；重连重试沿用原requestId。连接断开不应销毁未结束房间。暂停是否须双方同意、房间保留期限、恢复按钮、列表、身份权限和并发控制均属网站职责。

“继续最新进度”与“双方回到较早检查点”是两项功能：后者需要网站做双方同意与回退操作协议，不能允许单方上传任意局面。恢复旧检查点时不倒退同一房间revision；可在新revision安装旧局面快照，或创建新matchId并重新建立会话，同时处理旧的在途请求和去重范围。

## 版本与职责边界

前端组件与服务端引擎必须固定到同一提交/发行版本，并检查 `HAOJIE_RULESET` 与 `PLAYER_VIEW_VERSION`。前者标识规则，后者标识公开视图协议，均不同于v2存档格式和房间修订号。规则或视图变化时维护对应版本；活动对局不得默默切换规则。常量检查不能代替双端锁定同一份代码。 活动房间使用保存时的代码，或经过明确验证的迁移。即使都采用 v2 存档，两个版本的规则也可能不同。

服务端必须生成并保存建局种子，不能无参调用 `createGame()` 使用公开固定默认值。示例固定种子仅用于复现。引擎的确定性 PRNG 用于存档和回放，反作弊由宿主另行处理。

网站自行选择房间协调和持久化设施，例如一个房间一个 Durable Object。权威状态只在服务端更新，不依赖浏览器 `localStorage` 或普通进程内存恢复。真实 WebSocket、账户、部署、观战、悔棋协商、掉线超时判负和网站集成验收均由宿主负责。

## 例子与验证

[双玩家示例](../examples/online/TwoPlayerDemo.tsx)用 [DemoRoom](../examples/online/room.ts) 驱动两个受控棋盘。视图和命令经过 JSON 边界，展示明确回执、修订号、请求去重和独立选择。

**DemoRoom只是内存演示宿主，不是生产房间服务。** 为了演示，示例把它放在同一浏览器中；真实网站必须将权威状态、引擎调用和去重记录移到服务器。测试专用 `inspect()` 和 `window.onlineDemo` 不能进入生产客户端。

自动测试位于 [online.test.ts](../tests/session/online.test.ts) 及 [online.mjs](../tests/browser/suites/online.mjs)，可配合[故障注入宿主](../tests/browser/fixtures/online-host.tsx)验证连续对局、视图、权限、路径、重复或旧更新、回执顺序、拒绝、断线、暗选、无本机存储或 AI、窄屏布局。

```sh
npm run check
node --import tsx --test tests/session/online.test.ts
npm run deploy:check
npm run test:browser -- online
```

浏览器测试可加 `--screenshots --report artifacts/browser-report.json` 保存结果。页面源码变更与历史回放分别按[测试范围](maintenance/TESTING.md)处理。真实网络与网站构建需在宿主环境验收。

接入依据为作者提供的 `haojie2-online-adaptation.md` 与 2026-09-20 的审阅补充。原始基线为 `6809bafb8cbe696810da34c8320a4de1fbd791c8`，当时的[分支验收](https://github.com/Loremmlel/haojie2/actions/runs/35485444677)对应 `5c1d228d8d3b1a40fd10e9f13f257ea4ebd3c156`。
