import { validMatch, type MatchSettings } from '../../match/settings';
import { applyCommand, createGame } from '../commands/game';
import { normalizeHornStorage } from './migrations';
import { RULESET_ID } from '../catalog';
import { ensure } from '../core/state';
import { parseCommand } from '../commands/protocol';
import { deploymentRows } from '../core/geometry';
import { list, object, validState } from '../runtime/validation';
import type { Command, GameState } from '../types';
import {
  startRecord,
  restoreRecord,
  commandOwner,
  sameRecordedState,
  COMMAND_LIMIT,
  HISTORY_LIMIT,
  SAVE_SIZE_LIMIT,
  type CommandRecord,
  type RecordedSave,
} from './recording';
/** 运行时会话含悔棋缓存；持久化请使用 serializeSession，不能直接序列化缓存。 */
export interface Session {
  format: 'haojie-session-v2';
  match?: MatchSettings;
  humanAnchor?: GameState;
  present: GameState;
  past: GameState[];
  future: GameState[];
  record?: CommandRecord;
  humanAnchorCursor?: number;
}
export const createSession = (present: GameState, match?: MatchSettings): Session => ({
  ...(match ? { match: { ...match } } : {}),
  format: 'haojie-session-v2',
  present: {
    ...present,
    deployRows: { 1: deploymentRows(present, 1), 2: deploymentRows(present, 2) },
  },
  past: [],
  future: [],
});
/** 新操作和重做都以实际执行者为准，包括人类在 AI 回合内插入的免费技能。 */
function advance(
  s: Session,
  present: GameState,
  record: CommandRecord,
  future: GameState[],
): Session {
  const index = record.cursor - 1;
  return {
    ...s,
    present,
    ...(s.match?.mode === 'ai' && commandOwner(s.present, record.commands[index]) === s.match.human
      ? { humanAnchor: s.present, humanAnchorCursor: index }
      : {}),
    past: [...s.past, s.present].slice(-HISTORY_LIMIT),
    future,
    record,
  };
}
/** 入录前先按导入协议校验并复制命令。可选参数为 undefined 时与 JSON 一样省略。 */
export function dispatch(s: Session, c: Command): Session {
  const command = parseCommand(
    Object.fromEntries(Object.entries(c).filter(([, v]) => v !== undefined)),
  );
  const present = applyCommand(s.present, command);
  const record = s.record ?? startRecord(s.present);
  return advance(
    s,
    present,
    {
      ...record,
      commands: [...record.commands.slice(0, record.cursor), command],
      cursor: record.cursor + 1,
    },
    [],
  );
}
/** 旧 v2 从中途起录，命令只能重建起点之后的历史；缓存内的更早快照仍可撤销。 */
export function rewindRecord(s: Session, cursor: number): Session {
  const record = s.record!;
  const next = restoreRecord({ ...record, cursor }, s.match);
  const prefix = s.past.length - record.cursor;
  if (prefix > 0) {
    next.past.unshift(...s.past.slice(0, prefix));
    // 越过起点后会脱离命令路线，须保留可用的重做快照。
    next.future = [...s.past.slice(prefix + cursor + 1), s.present, ...s.future].slice(
      0,
      HISTORY_LIMIT,
    );
  }
  if (s.humanAnchor && s.humanAnchorCursor === undefined) next.humanAnchor = s.humanAnchor;
  return next;
}
export function undo(s: Session): Session {
  if (!s.past.length) return s;
  if (s.record && s.record.cursor > 0 && s.match?.mode === 'ai')
    return rewindRecord(s, s.record.cursor - 1);
  return {
    ...s,
    present: s.past.at(-1)!,
    past: s.past.slice(0, -1),
    future: [s.present, ...s.future].slice(0, HISTORY_LIMIT),
    ...(s.record
      ? {
          record: s.record.cursor > 0 ? { ...s.record, cursor: s.record.cursor - 1 } : undefined,
        }
      : {}),
  };
}
export function redo(s: Session): Session {
  if (!s.future.length) return s;
  if (s.record && s.record.cursor < s.record.commands.length) {
    // 撤销和导入已保留下一步的权威结果；沿原路线前进无需反复复制整段命令。
    const present = s.future[0];
    const record = { ...s.record, cursor: s.record.cursor + 1 };
    const future =
      s.future.length > 1
        ? s.future.slice(1)
        : record.cursor < record.commands.length
          ? [applyCommand(present, record.commands[record.cursor])]
          : [];
    return advance(s, present, record, future);
  }
  return {
    ...s,
    present: s.future[0],
    past: [...s.past, s.present].slice(-HISTORY_LIMIT),
    future: s.future.slice(1),
    ...(s.record ? { record: undefined, humanAnchorCursor: undefined } : {}),
  };
}
export { validState };

/** 只在导入时校验整条路线，游标以后的局面依次丢弃，不信任外部重做缓存。 */
function parseRecordedSave(value: RecordedSave | Session): Session {
  const record = value.format === 'haojie-record-v1' ? value : value.record;
  ensure(record, '存档命令游标损坏。');
  const { ruleset, origin, initial, commands } = record;
  ensure(ruleset === RULESET_ID, '存档规则版本与当前游戏不匹配，请使用对应版本打开。');
  ensure(origin === 'opening' || origin === 'position', '存档记录起点无效。');
  ensure(validState(initial) && validState(value.present), '存档局面损坏。');
  ensure(Array.isArray(commands) && commands.length <= COMMAND_LIMIT, '存档命令记录无效或过长。');
  // 只有运行时会话有重做分支。导出文件必须重放到底，不能用附加游标缩短校验范围。
  const cursor = value.format === 'haojie-record-v1' ? commands.length : value.record!.cursor;
  ensure(
    Number.isSafeInteger(cursor) && cursor >= 0 && cursor <= commands.length,
    '存档命令游标损坏。',
  );
  if (origin === 'opening')
    ensure(
      sameRecordedState(initial, createGame(initial.seed, initial.mode)),
      '存档开局与种子不一致。',
    );
  const route = commands.map(parseCommand);
  const session = restoreRecord({ ruleset, origin, initial, commands: route, cursor }, value.match);
  ensure(
    sameRecordedState(session.present, value.present),
    '存档命令记录与当前局面不一致，文件可能损坏。',
  );
  // restoreRecord 已重建到当前位置并执行了紧邻游标的一步，剩余分支只需顺序校验一次。
  let next = session.future[0];
  for (let i = cursor + 1; i < route.length; i++) next = applyCommand(next, route[i]);
  return session;
}

/**
 * 解析外部存档并验证现在、过去、未来及人类决策锚点，最后应用已确认兼容修正。
 * 格式或任一快照不合法时抛出中文错误；调用方应保留现有会话和原始存档。
 */
export function parseSession(text: string): Session {
  if (text.length > SAVE_SIZE_LIMIT) throw new Error('存档超过24MB，请使用本游戏导出的存档。');
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error('存档不是有效JSON。');
  }
  if (object(value) && (value.format === 'haojie2-session-v1' || value.present?.version === 1))
    throw new Error(
      '这是旧版“豪杰棋局”存档。浩劫2.0的操作规则不同，不自动迁移；原文件没有被修改。',
    );
  if (object(value) && value.format === 'haojie-record-v1') {
    if (value.match !== undefined && !validMatch(value.match))
      throw new Error('存档对局设置损坏。');
    return parseRecordedSave(value as unknown as RecordedSave);
  }
  if (
    !object(value) ||
    value.format !== 'haojie-session-v2' ||
    (value.match !== undefined && !validMatch(value.match)) ||
    (value.humanAnchor !== undefined && !validState(value.humanAnchor)) ||
    !validState(value.present) ||
    !list(value.past, HISTORY_LIMIT) ||
    !list(value.future, HISTORY_LIMIT) ||
    !value.past.every(validState) ||
    !value.future.every(validState)
  )
    throw new Error('存档结构不兼容或数据损坏，当前棋局未被替换。');
  if (value.record !== undefined) return parseRecordedSave(value as Session);
  // 旧档无命令路线，残留游标不能作为下一条新路线的人类决策点。
  delete value.humanAnchorCursor;
  return normalizeHornStorage(value as Session);
}
