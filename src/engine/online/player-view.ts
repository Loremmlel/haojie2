import type { EventActor } from '../core/event-facts';
import type {
  Aura,
  Card,
  ClockFrame,
  Effect,
  GameEvent,
  GamePosition,
  GameState,
  Landmark,
  Player,
  Point,
  ShrineDraft,
  Unit,
} from '../types';
import { definition } from '../catalog';
import { ensure } from '../core/state';
import { deploymentRows } from '../core/geometry';

/** 规则变化时更新版本；宿主还必须让两端构建固定在同一源码提交。 */
export const HAOJIE_RULESET = '3.0-feedback5-live-deployment' as const;
export const PLAYER_VIEW_VERSION = 1 as const;
export interface PlayerView {
  viewVersion: typeof PLAYER_VIEW_VERSION;
  ruleset: typeof HAOJIE_RULESET;
  viewer: Player;
  state: GamePosition;
}
// 宿主可以直接传入局面。即使跳过存档解析，也不能把标量位置的嵌套对象交给观察者。
function scalar<T>(value: T): T {
  ensure(
    typeof value === 'string' || typeof value === 'boolean' || Number.isFinite(value),
    '公开字段应为字符串、布尔值或有限数字。',
  );
  return value;
}
const pick = <T extends object, K extends keyof T>(value: T, keys: readonly K[]): Pick<T, K> =>
  Object.fromEntries(
    keys.filter((k) => value[k] !== undefined).map((k) => [k, scalar(value[k])]),
  ) as Pick<T, K>;
const pair = <T, R>(value: Record<Player, T>, map: (v: T) => R): Record<Player, R> => ({
  1: map(value[1]),
  2: map(value[2]),
});
const point = (p: Point): Point => ({ x: scalar(p.x), y: scalar(p.y) });
const effect = (v: Effect): Effect =>
  pick(v, ['type', 'from', 'until', 'owner', 'amount', 'sourceId', 'global']);
const card = (v: Card): Card =>
  pick(v, [
    'id',
    'kind',
    'drawnAt',
    'expiresAt',
    'group',
    'rerolled',
    'summonedPly',
    'summonPool',
    'parity',
  ]);
const knownKind = (key: string) => {
  try {
    return String(definition((/^\d+$/.test(key) ? Number(key) : key) as Unit['kind']).id) === key;
  } catch {
    return false;
  }
};
const kindMap = <T, R>(value: Partial<Record<Unit['kind'], T>>, map: (v: T) => R) =>
  Object.fromEntries(
    Object.entries(value)
      .filter(([k, v]) => knownKind(k) && v !== undefined)
      .map(([k, v]) => [k, map(v as T)]),
  );

/** 嵌套对象也必须投影；时钟快照与反应来源不能成为私有数据泄漏通道。 */
function unit(v: Unit): Unit {
  return {
    ...pick(v, [
      'id',
      'kind',
      'owner',
      'x',
      'y',
      'hp',
      'maxHp',
      'size',
      'born',
      'offset',
      'deployedAt',
      'chargedOnDeploy',
      'mode',
      'operations',
      'shots',
      'moves',
      'bonusAttacks',
      'bonusSequence',
      'weaponFirstUsed',
      'charge',
      'readyCharge',
      'chargeType',
      'lastCharge',
      'upgrades',
      'kills',
      'attackBonus',
      'rangeBonus',
      'guardUsed',
      'rerollUsedPly',
      'silenced',
      'freeUsed',
      'onceUsed',
      'extraOperations',
      'bannerHp',
      'overMaxFromBanner',
      'bladeQualified',
      'group',
      'expiresAt',
      'hookReadyAt',
      'hookExpiresAt',
    ]),
    attacked: v.attacked.map(scalar),
    effects: v.effects.map(effect),
    equipment: v.equipment.map(scalar),
    ...(v.traits ? { traits: v.traits.map(scalar) } : {}),
    ...(v.guardSourceIds ? { guardSourceIds: v.guardSourceIds.map(scalar) } : {}),
    ...(v.abilityUsage
      ? { abilityUsage: kindMap(v.abilityUsage, (a) => pick(a, ['once', 'free'])) }
      : {}),
    ...(v.abilityCharges
      ? {
          abilityCharges: kindMap(v.abilityCharges, (a) =>
            pick(a, ['charge', 'readyCharge', 'chargeType', 'lastCharge']),
          ),
        }
      : {}),
    ...(v.equipmentIds ? { equipmentIds: kindMap(v.equipmentIds, scalar) } : {}),
    ...(v.receivedDamage
      ? { receivedDamage: v.receivedDamage.map((d) => pick(d, ['ply', 'amount'])) }
      : {}),
  };
}
const landmark = (v: Landmark): Landmark => ({
  ...unit(v),
  ...pick(v, ['dormantSince', 'rebuildTicks']),
});
const actor = (v: EventActor): EventActor => pick(v, ['id', 'owner', 'kind', 'size', 'x', 'y']);
const event = (v: GameEvent): GameEvent => ({
  ...pick(v, [
    'id',
    'type',
    'unitId',
    'owner',
    'amount',
    'text',
    'ultimate',
    'action',
    'stage',
    'ability',
    'causeId',
    'parentId',
  ]),
  ...(v.from ? { from: point(v.from) } : {}),
  ...(v.to ? { to: point(v.to) } : {}),
  ...(v.path ? { path: v.path.map(point) } : {}),
  ...(v.area ? { area: v.area.map(point) } : {}),
  ...(v.actor ? { actor: actor(v.actor) } : {}),
  ...(v.subject ? { subject: actor(v.subject) } : {}),
});
const frame = (v: ClockFrame): ClockFrame => ({
  ply: scalar(v.ply),
  turns: pair(v.turns, scalar),
  units: v.units.map(unit),
});

/** 与 AI 观察共用；共同揭示前只保留当前查看者的实际选择。 */
export function visibleShrineDraft(d: ShrineDraft, viewer: Player): ShrineDraft {
  ensure(
    d.revealed === false ||
      (d.revealed === true &&
        d.committed[1] === true &&
        d.committed[2] === true &&
        d.choices[1] &&
        d.choices[2]),
    '神龛揭示状态无效。',
  );
  const choices: ShrineDraft['choices'] = {};
  for (const p of [1, 2] as Player[]) {
    const c = d.choices[p];
    if (c && (d.revealed || p === viewer)) choices[p] = pick(c, ['kind', 'parity']);
  }
  return {
    offers: pair(d.offers, (v) => v.map(scalar)),
    committed: pair(d.committed, scalar),
    revealed: d.revealed,
    choices,
  };
}

/** AI 与联机共用完整的逐层白名单。只有展示层可再附加公开战报和事件。 */
export function publicPosition(
  s: Readonly<GamePosition>,
  viewer: Player,
): Omit<GamePosition, 'log' | 'events'> {
  ensure(viewer === 1 || viewer === 2, '玩家视图需要有效席位。');
  return {
    version: scalar(s.version),
    serial: scalar(s.serial),
    ply: scalar(s.ply),
    active: scalar(s.active),
    phase: scalar(s.phase),
    summonSlots: scalar(s.summonSlots),
    ...(s.transitUnitId ? { transitUnitId: scalar(s.transitUnitId) } : {}),
    turns: pair(s.turns, scalar),
    bases: pair(s.bases, scalar),
    baseEffects: pair(s.baseEffects, (v) => v.map(effect)),
    heads: pair(s.heads, scalar),
    hands: pair(s.hands, (v) => v.map(card)),
    bonus: pair(s.bonus, scalar),
    deployRows: { 1: deploymentRows(s, 1), 2: deploymentRows(s, 2) },
    units: s.units.map(unit),
    pending: s.pending.map((r) => ({
      ...pick(r, ['kind', 'targetId', 'owner', 'amount']),
      source: unit(r.source),
    })),
    deaths: s.deaths.map((d) => pick(d, ['id', 'kind', 'owner', 'ply', 'revived', 'group'])),
    hazards: s.hazards.map((h) => pick(h, ['id', 'owner', 'sourceId', 'axis', 'line', 'due'])),
    siphons: s.siphons.map((v) => pick(v, ['id', 'sourceId', 'owner', 'fromId', 'toId'])),
    iceMarks: s.iceMarks.map((v) => pick(v, ['id', 'sourceId', 'owner', 'due', 'x', 'y'])),
    ...(s.mode ? { mode: scalar(s.mode) } : {}),
    ...(s.landmarks ? { landmarks: s.landmarks.map(landmark) } : {}),
    ...(s.auras
      ? { auras: pair(s.auras, (v) => v.map((a: Aura) => pick(a, ['kind', 'parity', 'usedPly']))) }
      : {}),
    ...(s.regularSummons !== undefined ? { regularSummons: scalar(s.regularSummons) } : {}),
    ...(s.summonOffer
      ? {
          summonOffer: {
            owner: scalar(s.summonOffer.owner),
            count: scalar(s.summonOffer.count),
            groups: s.summonOffer.groups.map((g) => g.map(card)),
          },
        }
      : {}),
    ...(s.shrineSetupDone ? { shrineSetupDone: s.shrineSetupDone.map(scalar) } : {}),
    ...(s.clockFrames
      ? {
          clockFrames: pair(s.clockFrames, (f) => ({
            ...(f.current ? { current: frame(f.current) } : {}),
            ...(f.previous ? { previous: frame(f.previous) } : {}),
          })),
        }
      : {}),
    ...(s.shrineDraft ? { shrineDraft: visibleShrineDraft(s.shrineDraft, viewer) } : {}),
    ...(s.winner ? { winner: scalar(s.winner) } : {}),
  };
}

export function getPlayerView(s: GameState, viewer: Player): PlayerView {
  const hiddenDraft = !!s.shrineDraft && !s.shrineDraft.revealed;
  const state: GamePosition = {
    ...publicPosition(s, viewer),
    // 暗选阶段刻意限制展示文案的来源，防止未来新增调试消息
    // 或事件快照通过其他渠道意外泄露选择。
    log: hiddenDraft
      ? [
          '第0回合 · 双方各抽3个神龛，锁定后同时揭示。',
          ...([1, 2] as Player[])
            .filter((p) => s.shrineDraft!.committed[p])
            .map((p) => `${p}方已锁定神龛。`),
        ]
      : s.log.map(scalar),
    events: hiddenDraft
      ? s.events.map((e) => ({ id: scalar(e.id), type: 'turn' as const, text: '神龛选择中' }))
      : s.events.map(event),
  };
  return { viewVersion: PLAYER_VIEW_VERSION, ruleset: HAOJIE_RULESET, viewer, state };
}
