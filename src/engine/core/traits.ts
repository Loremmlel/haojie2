import { call } from '../wasm';
/** 共用身份与各能力独立资源，不包含界面策略或可变全局状态。 */
import { definition } from '../catalog';
import type { AbilityCharge, Effect, GamePosition, Kind, Landmark, Player, Unit } from '../types';

export const abilityKinds = (u: Unit): Kind[] => [...new Set([u.kind, ...(u.traits ?? [])])];
export const hasTrait = (u: Unit, kind: Kind): boolean =>
  u.kind === kind || !!u.traits?.includes(kind);
export const anyTrait = (u: Unit, kinds: readonly Kind[]): boolean =>
  kinds.some((k) => hasTrait(u, k));
export const isLandmark = (u: Unit): boolean => !!definition(u.kind).landmark;
export const isShrine = (u: Unit): boolean => definition(u.kind).tier === 'shrine';
type Classification = { deploy: boolean; neutral: boolean };
const classes = new Map<Kind, Classification>();
function classification(kind: Kind) {
  if (!classes.has(kind)) classes.set(kind, call('classification', kind));
  return classes.get(kind)!;
}
export const canDeployKind = (kind: Kind) => classification(kind).deploy;
export const allegiance = (_s: GamePosition, u: Unit): Player | 0 =>
  classification(u.kind).neutral ? 0 : u.owner;
export const passive = (_s: GamePosition, u: Unit) => !u.silenced;
export const hasWeapon = (u: Unit, k: Kind) => u.equipment.includes(k);
export const isRunner = (u: Unit) => traits(u).runner;
export const liveLandmark = (l?: Landmark): l is Landmark & { dormantSince: undefined } =>
  !!l && l.hp > 0 && l.dormantSince === undefined;
export const allPieces = (s: GamePosition): Unit[] => [
  ...s.units,
  ...(s.landmarks ?? []).filter(liveLandmark),
];
export const aura = (s: GamePosition, p: Player, kind: Kind) =>
  s.auras?.[p].find((a) => a.kind === kind);
export const hasAura = (s: GamePosition, p: Player, kind: Kind): boolean => !!aura(s, p, kind);

type Traits = {
  signed: boolean;
  healing: boolean;
  piercing: boolean;
  immune: boolean;
  runner: boolean;
  refusesConversion: boolean;
};
// 这些只读分类取决于种类、继承、武器与沉默，同一配置的所有位置复用内核结果。
const kinds = new Map<string, Traits>();
const signature = (u: Unit) =>
  [u.kind, u.silenced, u.traits?.join(','), u.equipment.join(',')].join('/');
function traits(u: Unit) {
  const key = signature(u);
  let entry = kinds.get(key);
  if (!entry) {
    if (kinds.size >= 512) kinds.clear();
    entry = call<Traits>('traits', u);
    kinds.set(key, entry);
  }
  return entry;
}
export const signedAttack = (u: Unit) => traits(u).signed;
export const healingAttack = (u: Unit) => traits(u).healing;
export const piercing = (u: Unit) => traits(u).piercing;
export const isHookImmune = (u: Unit) => traits(u).immune;
const pairs = new Map<string, boolean>();
export function canAttackFriend(u: Unit, v: Unit) {
  const key = signature(u) + '|' + signature(v);
  if (!pairs.has(key)) {
    if (pairs.size >= 1024) pairs.clear();
    pairs.set(key, call('friendly', u, v));
  }
  return pairs.get(key)!;
}
export const attackEffectAmount = (u: Unit, e: Effect) => call<number>('effectAmount', u, e);
export const chargeFor = (u: Unit, k: Kind): AbilityCharge =>
  u.kind === k ? u : (u.abilityCharges?.[k] ?? call('reserve', u, k));

export const refusesConversion = (u: Unit) => traits(u).refusesConversion;
export function consumeCharge(u: Unit, kind: Kind) {
  Object.assign(u, call<Unit>('consume', u, kind));
}
