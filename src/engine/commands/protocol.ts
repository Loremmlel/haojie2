import { definition } from '../catalog';
import { ensure } from '../core/state';
import { query } from '../wasm';
import type { Command, GamePosition, Kind, Player } from '../types';
import { isCommandKind } from './timing';

const idFields = new Set(['unitId', 'cardId', 'targetId', 'secondId', 'deathId', 'recipeId']);
const kindFields = new Set(['shrineKind', 'chosenKind', 'ability']);
const idsFields = new Set(['materialIds', 'cardIds', 'sacrificeIds']);
const booleanFields = new Set(['ultimate', 'charge']);
const coordinateFields: Record<string, number> = { x: 9, y: 13, column: 9, row: 13 };
/** 入档能接收的每个实体 ID 也必须能用于既有路线与网络命令。 */
export const validId = (v: unknown): v is string =>
  typeof v === 'string' && v.length > 0 && v.length <= 150;
const integer = (v: unknown, min: number, max: number): v is number =>
  typeof v === 'number' && Number.isSafeInteger(v) && v >= min && v <= max;
const record = (v: unknown): v is Record<string, unknown> =>
  !!v &&
  typeof v === 'object' &&
  !Array.isArray(v) &&
  (Object.getPrototypeOf(v) === Object.prototype || Object.getPrototypeOf(v) === null);
function validKind(v: unknown): boolean {
  if (!(typeof v === 'string' && v.length <= 32) && !integer(v, 1, 26)) return false;
  try {
    return definition(v as Kind).id === v;
  } catch {
    return false;
  }
}

/** 解析不可信 JSON，不能只用 TypeScript 类型断言；宿主另行限制传输字节数。 */
export function parseCommand(input: unknown): Command {
  ensure(record(input), '命令必须是普通JSON对象。');
  ensure(typeof input.type === 'string' && isCommandKind(input.type), '无法识别的游戏命令。');
  const output: Record<string, unknown> = { type: input.type };
  for (const [key, value] of Object.entries(input)) {
    if (key === 'type') continue;
    let valid = false;
    if (idFields.has(key)) valid = validId(value);
    else if (kindFields.has(key)) valid = validKind(value);
    else if (idsFields.has(key))
      valid =
        Array.isArray(value) &&
        value.length <= 128 &&
        value.every(validId) &&
        new Set(value).size === value.length;
    else if (booleanFields.has(key)) valid = typeof value === 'boolean';
    else if (Object.hasOwn(coordinateFields, key)) valid = integer(value, 1, coordinateFields[key]);
    else if (key === 'player') valid = value === 1 || value === 2;
    else if (key === 'parity') valid = value === 'odd' || value === 'even';
    else if (key === 'direction') valid = ['up', 'down', 'left', 'right'].includes(value as string);
    else if (key === 'mode')
      valid = typeof value === 'string' && value.length > 0 && value.length <= 32;
    else if (key === 'offerIndices')
      valid =
        Array.isArray(value) &&
        value.length <= 16 &&
        value.every((v) => integer(v, 0, 15)) &&
        new Set(value).size === value.length;
    else if (key === 'path') {
      valid =
        Array.isArray(value) &&
        value.length <= 256 &&
        value.every(
          (p) =>
            record(p) && Object.keys(p).length === 2 && integer(p.x, 1, 9) && integer(p.y, 1, 13),
        );
    }
    ensure(valid, `命令参数 ${key} 的类型、范围或结构不合法。`);
    output[key] = structuredClone(value);
  }
  // 必填和条件参数沿用与本地对局相同的规则函数校验。
  return output as unknown as Command;
}

/** 仅检查操作者权限，允许未完成的界面意图；费用、目标和阶段仍归引擎规则负责。 */
export function actorCommandError(s: GamePosition, actor: Player, c: Command): string | null {
  return query(s, 'actor', actor, c);
}
