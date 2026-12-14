import { RULESET_ID } from '../catalog';
import { applyCommand, createGame } from '../commands/game';
import { ensure } from '../core/state';
import { parseCommand } from '../online/authority';
import type { Command, GameState } from '../types';
import type { MatchSettings } from '../../match/settings';
import { createSession, validState, type Session } from './history';

export const HISTORY_LIMIT = 60;
export const SAVE_SIZE_LIMIT = 24_000_000;
const COMMAND_LIMIT = 100_000;

export interface CommandRecord {
  ruleset: string;
  origin: 'opening' | 'position';
  initial: GameState;
  commands: Command[];
  /** 仅供运行时重做；导出截断游标之后的尝试。 */
  cursor: number;
}

export interface RecordedSave {
  format: 'haojie-record-v1';
  ruleset: string;
  origin: CommandRecord['origin'];
  match?: MatchSettings;
  initial: GameState;
  commands: Command[];
  present: GameState;
}

/** 忽略对象字段顺序和未序列化的 undefined，比较全部规则、随机及表现字段。 */
function stateText(value: unknown): string {
  return JSON.stringify(value, (_key, item) =>
    item && typeof item === 'object' && !Array.isArray(item)
      ? Object.fromEntries(
          Object.keys(item)
            .sort()
            .map((key) => [key, item[key]]),
        )
      : item,
  );
}

export function startRecord(initial: GameState): CommandRecord {
  return {
    ruleset: RULESET_ID,
    origin:
      stateText(initial) === stateText(createGame(initial.seed, initial.mode))
        ? 'opening'
        : 'position',
    initial: structuredClone(initial),
    commands: [],
    cursor: 0,
  };
}

/**
 * 在同版引擎中重建指定决策点，只保留60份悔棋缓存及最近人类锚点。
 * 输入为已校验记录；重放不改变原记录、不产生IO，也不播放事件。失败向调用者抛出。
 */
export function restoreRecord(record: CommandRecord, match?: MatchSettings): Session {
  let present = record.initial;
  const past: GameState[] = [];
  let humanAnchor: GameState | undefined;
  let humanAnchorCursor: number | undefined;
  for (let i = 0; i < record.cursor; i++) {
    if (match?.mode === 'ai' && (present.pending[0]?.owner ?? present.active) === match.human) {
      humanAnchor = present;
      humanAnchorCursor = i;
    }
    if (record.cursor - i <= HISTORY_LIMIT) past.push(present);
    present = applyCommand(present, record.commands[i]);
  }
  return {
    ...createSession(present, match),
    present,
    past,
    future:
      record.cursor < record.commands.length
        ? [applyCommand(present, record.commands[record.cursor])]
        : [],
    ...(humanAnchor ? { humanAnchor, humanAnchorCursor } : {}),
    record,
  };
}

/** 保存当前路线，既不输出运行时快照缓存，也不输出已撤销命令。 */
export function sessionSave(session: Session): RecordedSave {
  const record = session.record ?? startRecord(session.present);
  return {
    format: 'haojie-record-v1',
    ruleset: record.ruleset,
    origin: record.origin,
    ...(session.match ? { match: session.match } : {}),
    initial: record.initial,
    commands: record.commands.slice(0, record.cursor),
    present: session.present,
  };
}

export function serializeSession(session: Session): string {
  const save = sessionSave(session);
  ensure(save.commands.length <= COMMAND_LIMIT, '命令记录超过10万步，无法导出为当前存档格式。');
  const text = JSON.stringify(save);
  ensure(text.length <= SAVE_SIZE_LIMIT, '存档超过24MB，无法导出为当前存档格式。');
  return text;
}

/**
 * 不可信存档在替换会话之前完成结构、命令、规则版本及完整终态校验。
 * 旧规则记录不能静默套用新规则；恢复续玩缓存与校验使用同一次顺序重放。
 */
export function parseRecordedSave(value: RecordedSave | Session): Session {
  const record = value.format === 'haojie-record-v1' ? value : value.record;
  ensure(record, '存档命令游标损坏。');
  const { ruleset, origin, initial, commands } = record;
  ensure(ruleset === RULESET_ID, '存档规则版本与当前游戏不匹配，请使用对应版本打开。');
  ensure(origin === 'opening' || origin === 'position', '存档记录起点无效。');
  ensure(validState(initial) && validState(value.present), '存档局面损坏。');
  ensure(Array.isArray(commands) && commands.length <= COMMAND_LIMIT, '存档命令记录无效或过长。');
  // 只有运行时会话有重做分支。导出文件必须重放到底，不能接受额外的游标字段。
  const cursor = value.format === 'haojie-record-v1' ? commands.length : value.record!.cursor;
  ensure(
    Number.isSafeInteger(cursor) && cursor >= 0 && cursor <= commands.length,
    '存档命令游标损坏。',
  );
  if (origin === 'opening')
    ensure(
      stateText(initial) === stateText(createGame(initial.seed, initial.mode)),
      '存档开局与种子不一致。',
    );
  const session = restoreRecord(
    { ruleset, origin, initial, commands: commands.map(parseCommand), cursor },
    value.match,
  );
  ensure(
    stateText(session.present) === stateText(value.present),
    '存档命令记录与当前局面不一致，文件可能损坏。',
  );
  return session;
}
