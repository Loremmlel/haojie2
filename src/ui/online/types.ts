import { HAOJIE_RULESET, PLAYER_VIEW_VERSION } from '../../engine/online/player-view';
import { validPlayerPosition } from '../../engine/runtime/validation';
import type { Command, PlayerView } from '../../engine';

export interface OnlineUpdate {
  matchId: string;
  /** 单调递增的房间修订号，不是 ply、serial 或存档格式版本。 */
  revision: number;
  kind: 'update' | 'snapshot';
  view: PlayerView;
}
export type CommandReceipt = { ok: true; revision: number } | { ok: false; message: string };
export interface CommandContext {
  baseRevision: number;
  /** 取消只停止界面等待，不回滚服务器已经提交的命令。 */
  signal: AbortSignal;
}
export interface HaojieOnlineGameProps {
  update: OnlineUpdate;
  connection: 'connecting' | 'connected' | 'disconnected';
  /** 宿主策略锁，不能仅根据当前回合所属方推导。 */
  disabled?: boolean;
  error?: { id: string; message: string };
  /** 宿主生成 requestId、对重试去重、持久化结果并返回真实回执。 */
  onCommand: (command: Command, context: CommandContext) => Promise<CommandReceipt>;
}
export function updateError(update: OnlineUpdate): string | null {
  if (
    !update ||
    typeof update.matchId !== 'string' ||
    !update.matchId ||
    !Number.isSafeInteger(update.revision) ||
    update.revision < 0 ||
    !['update', 'snapshot'].includes(update.kind)
  )
    return '宿主局面更新格式不正确。';
  if (update.view?.viewVersion !== PLAYER_VIEW_VERSION || update.view.ruleset !== HAOJIE_RULESET)
    return '游戏规则或视图版本不一致，请刷新页面并让宿主同步版本。';
  if (update.view.viewer !== 1 && update.view.viewer !== 2) return '宿主没有提供有效的玩家席位。';
  if (!validPlayerPosition(update.view.state, update.view.viewer))
    return '玩家局面不完整或包含私有字段，请重新同步本席位视图，不能传入权威状态。';
  return null;
}
/** 重复或过期更新不能替换已接受的较新宿主快照。 */
export function selectOnlineUpdate(previous: OnlineUpdate, incoming: OnlineUpdate): OnlineUpdate {
  // 组件入口已验证首次更新。棋盘内部重绘时无需重复遍历同一个已接收的不可变快照。
  if (previous === incoming) return previous;
  const error = updateError(incoming);
  if (error) throw new Error(error);
  if (incoming.matchId !== previous.matchId || incoming.view.viewer !== previous.view.viewer)
    throw new Error('更换对局或席位必须重新建立受控会话。');
  return incoming.revision > previous.revision ? incoming : previous;
}
