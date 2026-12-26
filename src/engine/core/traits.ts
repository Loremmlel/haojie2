/** 共用身份与各能力独立资源，不包含界面策略或可变全局状态。 */
import { definition } from '../catalog';
import type { AbilityCharge, Effect, GamePosition, Kind, Landmark, Player, Unit } from '../types';

export const abilityKinds = (u: Unit): Kind[] => [...new Set([u.kind, ...(u.traits ?? [])])];
// 首个匹配的纯图鉴查询不需要构造去重列表；保留本体优先和继承顺序。
const mageKind = (kind: Kind) => !!definition(kind).mage;
export const movingCharge = (kind: Kind) => {
  const move = definition(kind).move;
  return move > 0 && move % 1 !== 0;
};
export const attackingCharge = (kind: Kind) => definition(kind).actions === 0.5;
export const hasTrait = (u: Unit, kind: Kind): boolean =>
  u.kind === kind || !!u.traits?.includes(kind);
export const anyTrait = (u: Unit, kinds: readonly Kind[]): boolean =>
  kinds.some((k) => hasTrait(u, k));
export const isLandmark = (u: Unit): boolean => !!definition(u.kind).landmark;
export const isShrine = (u: Unit): boolean => definition(u.kind).tier === 'shrine';
export const isMage = (u: Unit): boolean => mageKind(u.kind) || !!u.traits?.some(mageKind);
export const canDeployKind = (kind: Kind): boolean => {
  const d = definition(kind);
  return d.spell === undefined && d.weapon === undefined && !d.aura;
};
export const isFollower = (kind: Kind): boolean =>
  canDeployKind(kind) && !definition(kind).landmark && !['grave', 'wall'].includes(String(kind));
// 墓地保留来源 owner 兼容旧档与因果记录，实际阵营始终为中立。
export const allegiance = (_s: GamePosition, u: Unit): Player | 0 =>
  u.kind === 'grave' ? 0 : u.owner;
export const passive = (_s: GamePosition, u: Unit) => !u.silenced;
export const hasWeapon = (u: Unit, k: Kind) => u.equipment.includes(k);
export const isRunner = (u: Unit) => !u.silenced && anyTrait(u, ['u12', 'u12p']);
export const liveLandmark = (l?: Landmark): l is Landmark & { dormantSince: undefined } =>
  !!l && l.hp > 0 && l.dormantSince === undefined;
export function bannerCount(s: GamePosition, owner: Player): number {
  return (s.landmarks ?? []).filter(
    (l) => liveLandmark(l) && l.owner === owner && passive(s, l) && hasTrait(l, 's8'),
  ).length;
}
export const allPieces = (s: GamePosition): Unit[] => [
  ...s.units,
  ...(s.landmarks ?? []).filter(liveLandmark),
];
export const aura = (s: GamePosition, p: Player, kind: Kind) =>
  s.auras?.[p].find((a) => a.kind === kind);
export const hasAura = (s: GamePosition, p: Player, kind: Kind): boolean => !!aura(s, p, kind);
export const ordinal = (kind: Kind): number | null => {
  if (typeof kind === 'number') return kind;
  if (kind === '3p') return 3;
  if (kind === '17p') return 17;
  const match = /^(?:u|s)(\d+)(?:p)?$/.exec(kind);
  return match ? Number(match[1]) : null;
};
export const TRAIT_RULES = {
  signedAttack: ['u21', 'sage', 's4', 's6'],
  friendlySource: [2, 'u21', 'sage', 's5', 's14'],
  friendlyTarget: [16, 's6'],
  hookImmune: [5],
  weaponHealth: { u11: 25, u28: 5, s2: 20, s15: -5 } as Partial<Record<Kind, number>>,
} as const;
export const signedAttack = (u: Unit): boolean => anyTrait(u, TRAIT_RULES.signedAttack);
export const piercing = (u: Unit) => hasWeapon(u, 'u28') || (hasTrait(u, 'slayer') && !u.silenced);
export const healingAttack = (u: Unit) =>
  definition(u.kind).attack < 0 ||
  signedAttack(u) ||
  (!u.silenced && anyTrait(u, [2, 'u21', 's14']));
export const canAttackFriend = (u: Unit, target: Unit): boolean =>
  definition(u.kind).attack < 0 ||
  signedAttack(u) ||
  (!u.silenced && anyTrait(u, TRAIT_RULES.friendlySource)) ||
  (!target.silenced && anyTrait(target, TRAIT_RULES.friendlyTarget));
// 大肉比限制也适用于继承能力，并在沉默后保留。
export const refusesConversion = (u: Unit): boolean => hasTrait(u, 5);
export const isHookImmune = (u: Unit): boolean => anyTrait(u, TRAIT_RULES.hookImmune);
// 原生装备限制在沉默后保留；继承的装备限制按能力规则生效。
export const refusesWeapons = (u: Unit): boolean => anyTrait(u, [10, 's7']);
export const refusesFriendlyAttackBuff = (u: Unit): boolean => anyTrait(u, [10, 's7']);
/** 按当前特性判断鼓舞，兼容旧效果和施放后才强夺禁手的棋子。减攻仍生效。 */
export function attackEffectAmount(u: Unit, effect: Effect): number {
  const amount = effect.amount ?? 0;
  return amount > 0 && effect.owner === u.owner && refusesFriendlyAttackBuff(u) ? 0 : amount;
}
export const weaponHealth = (kind: Kind): number => TRAIT_RULES.weaponHealth[kind] ?? 0;

export function chargeFor(u: Unit, kind: Kind): AbilityCharge {
  if (kind === u.kind) return u;
  return (
    u.abilityCharges?.[kind] ?? {
      charge: 0,
      readyCharge: 0,
      chargeType: definition(kind).move % 1 ? 'move' : kind === 21 ? 'skill' : 'attack',
      lastCharge: -1,
    }
  );
}
export function withAbilityCharge<T>(u: Unit, kind: Kind, fn: () => T): T {
  if (kind === u.kind) return fn();
  const native: AbilityCharge = {
    charge: u.charge,
    readyCharge: u.readyCharge,
    chargeType: u.chargeType,
    lastCharge: u.lastCharge,
  };
  Object.assign(u, chargeFor(u, kind));
  try {
    return fn();
  } finally {
    (u.abilityCharges ??= {})[kind] = {
      charge: u.charge,
      readyCharge: u.readyCharge,
      chargeType: u.chargeType,
      lastCharge: u.lastCharge,
    };
    Object.assign(u, native);
  }
}
export function consumeCharge(u: Unit, kind: Kind) {
  withAbilityCharge(u, kind, () => {
    u.charge = u.readyCharge = 0;
  });
}
export const moveChargeKind = (u: Unit): Kind | undefined =>
  movingCharge(u.kind) ? u.kind : u.traits?.find(movingCharge);
export const attackChargeKind = (u: Unit): Kind | undefined =>
  attackingCharge(u.kind) ? u.kind : u.traits?.find(attackingCharge);
