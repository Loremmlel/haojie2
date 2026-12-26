import { structuredKey } from './simulation/structured-key';
import { publicPosition, visibleShrineDraft } from '../engine/online/player-view';
import { deploymentRows } from '../engine/core/geometry';
import { ensure } from '../engine/core/state';
import { borrowPosition } from '../engine/wasm';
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
  const position = publicPosition(s, viewer);
  // v1 录像对属性顺序敏感。展示与搜索使用同一投影，按旧协议排列顶层字段。
  return ordered(position) as Observation;
}
/** 只读查询借用观察的子对象。JS 或结构类型绕过编译检查时也拒绝私有状态。 */
export function assertObservation(o: Observation) {
  for (const key of ['seed', 'rng', 'log', 'events', 'past', 'future', 'present'])
    ensure(!(key in o), `训练观察禁止携带 ${key}。`);
}
export function observationPosition(o: Observation): GamePosition {
  assertObservation(o);
  const s = { ...o, events: [], log: [] };
  // 即使宿主传来已提交方的观察，也只能按当前决策者的席位查看暗选。
  if (o.shrineDraft && !o.shrineDraft.revealed)
    s.shrineDraft = visibleShrineDraft(o.shrineDraft, decisionOwner(o));
  return s;
}
/** 搜索从观察一次导入独立运行根；后续命令只在受控的内部子分支上写入。 */
export function imagined(o: Observation): GamePosition {
  return borrowPosition(structuredClone(observationPosition(o)));
}
function hash(text: string): number {
  let result = 2166136261;
  for (let i = 0; i < text.length; i++) result = Math.imul(result ^ text.charCodeAt(i), 16777619);
  return result >>> 0;
}
// v1 录像的 JSON 顺序属于存储协议。Rust 的对象键顺序不参与新局面的规则和搜索。
const wireOrders = [
  'id kind owner x y hp maxHp size born offset deployedAt chargedOnDeploy mode operations shots moves attacked bonusAttacks bonusSequence weaponFirstUsed charge readyCharge chargeType lastCharge upgrades kills attackBonus rangeBonus guardUsed effects equipment silenced freeUsed onceUsed group bannerHp equipmentIds bladeQualified receivedDamage overMaxFromBanner dormantSince rebuildTicks',
  'id kind drawnAt summonedPly summonPool expiresAt group rerolled parity',
  'id kind owner ply revived group',
  'type owner from until amount sourceId global',
  'id owner sourceId axis line due',
  'offers committed revealed choices',
  'owner groups count',
  'ply amount',
  'kind parity usedPly',
].map((keys) => keys.split(' '));
const rootFields =
  'version serial ply active phase summonSlots transitUnitId turns bases baseEffects heads hands bonus deployRows units pending deaths hazards siphons iceMarks mode landmarks auras regularSummons summonOffer shrineSetupDone clockFrames shrineDraft winner'.split(
    ' ',
  );
function ordered(position: Observation) {
  return Object.fromEntries(
    rootFields
      .filter((k) => Object.hasOwn(position, k))
      .map((k) => [k, position[k as keyof Observation]]),
  );
}
function legacyOrder(_key: string, v: unknown) {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return v;
  const order =
    'deployedAt' in v
      ? 0
      : 'drawnAt' in v
        ? 1
        : 'revived' in v
          ? 2
          : 'until' in v
            ? 3
            : 'axis' in v
              ? 4
              : 'committed' in v
                ? 5
                : 'groups' in v
                  ? 6
                  : 'amount' in v && 'ply' in v
                    ? 7
                    : 'kind' in v
                      ? 8
                      : -1;
  if (order < 0) return v;
  const fields = wireOrders[order];
  return Object.fromEntries(
    Object.entries(v).sort(
      ([a], [b]) =>
        (fields.includes(a) ? fields.indexOf(a) : 999) -
        (fields.includes(b) ? fields.indexOf(b) : 999),
    ),
  );
}
/** 历史录像和 Arena 使用的原版指纹。 */
export function fingerprint(s: GamePosition | Observation): string {
  const text = JSON.stringify(s.events ? keyFields(s) : s, legacyOrder);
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
