import { redo, rewindRecord, undo } from '../engine/session/history';
import { commandOwner, HISTORY_LIMIT } from '../engine/session/recording';
import { actorCommandError } from '../engine/commands/protocol';
import type { Session } from '../engine/session/history';
import type { Command, GameState } from '../engine/types';
import { LOCAL_MATCH } from './settings';
export const matchSettings = (s: Session) => s.match ?? LOCAL_MATCH;
export const ownsComputerDecision = (s: Session) =>
  matchSettings(s).mode === 'ai' &&
  !s.present.winner &&
  (s.present.pending[0]?.owner ?? s.present.active) !== matchSettings(s).human;
const humanNode = (s: GameState, human: number, next?: Command) =>
  commandOwner(s, next) === human && !s.winner;
/** 撤销整段电脑回应并回到最近的人类决策点，不只撤销 AI 最后一发原子命中。 */
export function rewindMatch(s: Session, forward = false): Session {
  if (matchSettings(s).mode === 'local') return forward ? redo(s) : undo(s);
  const human = matchSettings(s).human;
  if (!forward && s.record && s.humanAnchorCursor !== undefined)
    return rewindRecord(s, s.humanAnchorCursor);
  if (!forward && s.humanAnchor && !s.past.some((state) => humanNode(state, human))) {
    return {
      ...s,
      present: s.humanAnchor,
      humanAnchor: undefined,
      humanAnchorCursor: undefined,
      // 旧档的人类锚点可能早于命令起点，不能把原记录附到另一个局面上。
      record: undefined,
      past: [],
      future: [...s.past, s.present].slice(-HISTORY_LIMIT),
    };
  }
  if (!forward && s.record && s.record.cursor > 0) {
    // 尚未有过人类命令，整段 AI 先手可直接退回起点；旧档还能继续撤销已知快照。
    s = rewindRecord(s, 0);
    if (!s.past.length) return s;
  }
  let next = forward ? redo(s) : undo(s);
  while (
    next !== s &&
    !next.present.winner &&
    !humanNode(next.present, human, next.record?.commands[next.record.cursor])
  ) {
    const after = forward ? redo(next) : undo(next);
    if (after === next) break;
    next = after;
  }
  if (next === s) return s;
  if (next.record) return next;
  return {
    ...next,
    humanAnchor:
      forward && humanNode(s.present, human)
        ? s.present
        : [...next.past].reverse().find((state) => humanNode(state, human)),
  };
}

/** 人机局按本地顺序暗选，其他权限与联机共用，含反应、地标和回合外巨大化。 */
export function humanCommandAllowed(s: Session, c: Command): boolean {
  const match = matchSettings(s);
  if (match.mode === 'local') return true;
  if (s.present.phase === 'shrine-draft' && s.present.active !== match.human) return false;
  return actorCommandError(s.present, match.human, c) === null;
}
