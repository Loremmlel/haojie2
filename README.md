# 浩劫 3.0 · 神龛 / haojie2

[训练状态与续训](docs/ai/STATUS.md) · [手工 AI](docs/ai/AI.md) · [实验与实测](docs/ai/history/README.md) · [游戏规则](docs/RULES.md) · [界面设计](docs/DESIGN.md)

React + TypeScript 回合制战棋，支持经典 / 神龛模式、同屏双人和四档本地 AI。游戏发行物是一个可离线打开的 HTML，Rust 规则内核的 WASM、React、样式、图鉴、特效和 AI Worker 全部内联。

普通局自对弈训练使用 Rust 固定线程池和 PyTorch 混合精度（BF16 主干、FP32 主权重）。Rust 在本地为合法动作前缀评分。训练期间，定时评测与自对弈共享 GPU 执行器。安装、默认配置与恢复见[训练入口](training/README.md)，三档搜索与监督目标见[训练设计](docs/ai/TRAINING.md)。

## 游戏开发与发行

开发需要 Node.js 22、rustup 和平台链接器。首次构建自动安装项目工具链的 WASM 目标。

```sh
npm ci
npm run dev
```

打开 `http://127.0.0.1:4173`。源码修改后自动重建，刷新页面查看结果。

```sh
npm run build        # 生成独立的 dist/index.html
npm run deploy       # 同时更新 GitHub Pages 使用的根 index.html
npm run deploy:check # 检查根发行物与源码构建一致
```

将 `dist/index.html` 复制到任意目录，在现代浏览器打开即可游玩。GitHub Pages 使用 `main / (root)`；影响网页的源码修改须连同重新生成的根 `index.html` 提交。详情见[发布说明](docs/PAGES.md)。

正式对局从空棋盘开始。经典模式先完成召唤，再进入行动；神龛模式先暗选与设置神龛。支持悔棋、重做、自动保存、JSON 导入导出和演示棋局。当前规则见[规则手册](docs/RULES.md)，原始材料、版本变更和作者反馈分别保存在 `docs/source/`、`docs/changes/`、`docs/feedback/`。

## 本地对局与原生验证

CLI 对局与回放使用 `npm run play:cli`，参数见[CLI 手册](docs/CLI.md)。共享规则库与训练绑定的构建说明见[原生引擎](native/engine/README.md)。

## 仓库结构

| 目录                               | 职责                                     |
| ---------------------------------- | ---------------------------------------- |
| `src/engine/`                      | WASM 接口、类型、展示数据与存档适配      |
| `src/ai/`、`src/match/`            | 手工 AI 搜索与本地对局环境               |
| `src/ui/`                          | React 游戏界面，组件与样式按功能就近维护 |
| `native/engine/`                   | Rust 规则、公开观察与可信开发协议        |
| `training/haojie/`、`training/ui/` | 自对弈训练、评测、控制服务与训练台       |
| `scripts/`                         | 构建、CLI 和统一测试调度                 |
| `tests/fixtures/`                  | 共享局面、历史行为和网络输入             |
| `tests/`                           | 游戏、浏览器、状态内核及手工 AI 验证     |
| `docs/`                            | 当前接口、规则与维护说明                 |

职责与接入边界见[架构说明](docs/ARCHITECTURE.md)。状态所有权和公开观察边界见[运行内核](docs/ai/RUNTIME.md)。

## 嵌入现有网站

源码接入前执行 `npm run build`，并让宿主打包器同时读取 `src/`、`native/engine/data/rules.json` 和生成的 `artifacts/wasm/kernel.ts`。

```tsx
'use client';
import { HaojieGame } from './haojie/src';

export default function GamePage() {
  return (
    <HaojieGame
      storageKey="my-site.haojie.match"
      initialMatch={{ mode: 'ai', human: 1, difficulty: 'medium' }}
    />
  );
}
```

本地组件还支持 `initialState`、`storageKey={null}` 和 `onStateChange`。联机宿主使用 `HaojieOnlineGame`，在服务端调用 `applyPlayerCommand`，并向各玩家下发 `getPlayerView`；账号、房间、WebSocket 和持久化由宿主负责。见[联机接入协议](docs/ONLINE-ADAPTATION.md)和[双玩家示例](examples/online/TwoPlayerDemo.tsx)。

## 验证与维护

在根目录执行 `npm test`。统一入口包含增量构建、格式、类型、目录、Rust、TS、WASM、Python、训练台、跨语言及浏览器验收。依赖、实验参数和计时见[测试说明](docs/maintenance/TESTING.md)及[迁移记录](docs/maintenance/RUST-MIGRATION.md)。

浏览器验收默认在网络离线的 `file://` 页面执行真实操作。特效开发预览使用 `npm run preview:vfx`。

提交规则与数据兼容边界见 [AGENTS.md](AGENTS.md)及[维护约束](docs/maintenance/ENGINEERING-CONSTRAINTS.md)。
