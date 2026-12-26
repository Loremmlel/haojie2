import { applyCommand } from '../commands/game';
import { actorCommandError, parseCommand } from '../commands/protocol';
import { ensure } from '../core/state';
import type { Command, GamePosition, GameState, Player } from '../types';

/** 宿主认证操作者、串行处理房间命令，并在回执前持久化结果。 */
export function applyPlayerCommand(previous: GameState, actor: Player, input: unknown): GameState {
  const c = parseCommand(input);
  const error = actorCommandError(previous, actor, c);
  ensure(!error, error ?? '没有操作权限。');
  return applyCommand(previous, c.type === 'choose-shrine' ? { ...c, player: actor } : c);
}

/** 只有每局一次且互相独立的暗选，可在对手提交后安全重定位。宿主不复制各模式规则，其他过期命令仍应拒绝。 */
export function canRebasePlayerCommand(s: GamePosition, actor: Player, c: Command): boolean {
  return (
    s.phase === 'shrine-draft' &&
    c.type === 'choose-shrine' &&
    actorCommandError(s, actor, c) === null
  );
}
