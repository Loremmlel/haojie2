import { structuredKey } from './simulation/structured-key';
import { publicPosition, visibleShrineDraft } from '../engine/online/player-view';
import { deploymentRows } from '../engine/core/geometry';
import { ensure } from '../engine/core/state';
import { importRuntimePosition } from '../engine/runtime/position';
import type { GamePosition, Player } from '../engine/types';
import type { Observation } from './types';

export const decisionOwner = (s: Pick<GamePosition, 'pending' | 'active'>): Player =>
  s.pending[0]?.owner ?? s.active;
// 只供原版录像指纹和搜索内部键读取，保持历史属性顺序，不跨观察边界传递引用。
function keyFields(s: GamePosition): Observation {
  return {
    version: s.version,
    serial: s.serial,
    ply: s.ply,
    active: s.active,
    phase: s.phase,
    summonSlots: s.summonSlots,
    ...(s.transitUnitId ? { transitUnitId: s.transitUnitId } : {}),
    turns: s.turns,
    bases: s.bases,
    baseEffects: s.baseEffects,
    heads: s.heads,
    hands: s.hands,
    bonus: s.bonus,
    deployRows: { 1: deploymentRows(s, 1), 2: deploymentRows(s, 2) },
    units: s.units,
    pending: s.pending,
    deaths: s.deaths,
    hazards: s.hazards,
    siphons: s.siphons,
    iceMarks: s.iceMarks,
    ...(s.mode ? { mode: s.mode } : {}),
    ...(s.landmarks ? { landmarks: s.landmarks } : {}),
    ...(s.auras ? { auras: s.auras } : {}),
    ...(s.regularSummons !== undefined ? { regularSummons: s.regularSummons } : {}),
    ...(s.summonOffer ? { summonOffer: s.summonOffer } : {}),
    ...(s.shrineSetupDone ? { shrineSetupDone: s.shrineSetupDone } : {}),
    ...(s.clockFrames ? { clockFrames: s.clockFrames } : {}),
    ...(s.shrineDraft
      ? {
          shrineDraft: visibleShrineDraft(s.shrineDraft, decisionOwner(s)),
        }
      : {}),
    ...(s.winner ? { winner: s.winner } : {}),
  };
}
export function observe<S extends GamePosition>(
  s: Readonly<S>,
  viewer: Player = decisionOwner(s),
): Observation {
  return publicPosition(s, viewer);
}
/** 只读查询借用观察的子对象。JS 或结构类型绕过编译检查时也拒绝私有状态。 */
export function observationPosition(o: Observation): GamePosition {
  for (const key of ['seed', 'rng', 'log', 'events', 'past', 'future', 'present'])
    ensure(!(key in o), `训练观察禁止携带 ${key}。`);
  const s = { ...o, events: [], log: [] };
  // 即使宿主传来已提交方的观察，也只能按当前决策者的席位查看暗选。
  if (o.shrineDraft && !o.shrineDraft.revealed)
    s.shrineDraft = visibleShrineDraft(o.shrineDraft, decisionOwner(o));
  return s;
}
/** 搜索从观察一次导入独立运行根；后续命令只在受控的内部子分支上写入。 */
export function imagined(o: Observation): GamePosition {
  return importRuntimePosition(observationPosition(o));
}
function hash(text: string): number {
  let result = 2166136261;
  for (let i = 0; i < text.length; i++) result = Math.imul(result ^ text.charCodeAt(i), 16777619);
  return result >>> 0;
}
/** 历史录像和 Arena 使用的原版指纹。 */
export function fingerprint(s: GamePosition | Observation): string {
  const text = JSON.stringify(s.events ? keyFields(s) : s);
  return `${hash(text).toString(36)}:${text.length}`;
}
export function planKey(s: GamePosition | Observation): string {
  return structuredKey(s.events ? keyFields(s) : s);
}
export function positionKey(s: GamePosition): string {
  const o = keyFields(s);
  // 事件标识影响 serial，但不影响规则；保留对象 ID 及反应、死亡记录的关联。
  return structuredKey({ ...o, serial: 0 });
}
