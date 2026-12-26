import { own } from '../runtime/position';
import { definition } from '../catalog';
import { emit, ensure, findUnit } from '../core/state';
import { withEventFacts } from '../core/event-facts';
import {
  weaponHealth,
  hasTrait,
  abilityKinds,
  refusesWeapons,
  isMage,
  allegiance,
  isLandmark,
} from '../core/traits';
import type { Unit, Kind, GamePosition, Command } from '../types';

// 强夺先继承特性，再按新持有者检查。冲锋部署回合的限制只适用于主动装备。
function weaponError(u: Unit, kind: Kind, origin: number | 'steal') {
  if (refusesWeapons(u)) return '投石机与YYF不能装备武器。';
  if ((kind === 'u5' || kind === 's16') && !isMage(u)) return '这件法杖仅限法师。';
  if (kind === 'u28' && isMage(u)) return '炎魔之心仅限非法师。';
  if (origin !== 'steal' && kind === 'u28' && u.chargedOnDeploy && u.deployedAt === origin)
    return '冲锋随从部署当回合不能装备炎魔之心。';
  const nextMax =
    u.maxHp -
    u.equipment.reduce<number>((hp, old) => hp + weaponHealth(old), 0) +
    weaponHealth(kind);
  if (!(nextMax > 0)) return '更换这件武器会使生命上限归零，不能装备。';
}

/** 装备只有一个槽；转移或返还保留卡牌身份，防止时钟复制。 */
export function installEquipment(u: Unit, kind: Kind, id?: string) {
  for (const old of u.equipment) u.maxHp -= weaponHealth(old);
  u.hp = Math.min(u.hp, u.maxHp);
  u.equipment = [kind];
  u.equipmentIds = id ? { [kind]: id } : {};
  u.bladeQualified = false;
  u.maxHp += weaponHealth(kind);
  if (kind === 'u28' || kind === 's2') u.hp += weaponHealth(kind);
  u.hp = Math.min(u.hp, u.maxHp);
  if (kind === 'u28') u.effects = u.effects.filter((e) => e.type !== 'freeze');
  delete u.overMaxFromBanner;
}
export function stealOnKill(s: GamePosition, killer: Unit, victim: Unit) {
  if (killer.silenced || !hasTrait(killer, 's5') || killer.id === victim.id) return;
  killer.traits = [
    ...new Set([
      ...(killer.traits ?? []),
      ...abilityKinds(victim).filter((k) => k !== killer.kind),
    ]),
  ];
  const kind = victim.equipment[0];
  if (kind !== undefined && !weaponError(killer, kind, 'steal')) {
    installEquipment(killer, kind, victim.equipmentIds?.[kind]);
    victim.equipment = [];
    victim.equipmentIds = {};
  }
  emit(s, {
    type: 'skill',
    from: victim,
    to: killer,
    owner: killer.owner,
    text: 'ZF·强夺 · 获得技能与武器',
  });
}
export function returnDeathWeapons(s: GamePosition, u: Unit) {
  for (const k of u.equipment)
    if (k === 's2' || (k === 's15' && u.bladeQualified)) {
      own(s, 'hands')[u.owner].push({
        id: u.equipmentIds?.[k] ?? `c${s.serial++}`,
        kind: k,
        drawnAt: s.turns[u.owner],
        summonedPly: s.ply,
      });
      emit(s, { type: 'skill', owner: u.owner, text: `${definition(k).name}返回储存区` });
    }
}

/** 装备全部拒绝条件均先只读验证；后续替换属性和手牌没有随机边界。 */
export function prepareEquip(s: GamePosition, c: Command) {
  const card = s.hands[s.active].find((v) => v.id === c.cardId);
  ensure(card && definition(card.kind).weapon !== undefined, '请选择武器牌。');
  const u = findUnit(s, c.targetId);
  ensure(allegiance(s, u) === s.active && !isLandmark(u), '只能给非中立的友方随从装备武器。');
  const error = weaponError(u, card.kind, s.ply);
  if (error) ensure(false, error);
  return { card, u };
}
export function equip(s: GamePosition, c: Command) {
  const { card, u } = prepareEquip(s, c);
  withEventFacts(
    s,
    () => ({ action: 'equip', ability: card.kind }),
    () => {
      installEquipment(u, card.kind, card.id);
      own(s, 'hands')[s.active] = s.hands[s.active].filter((v) => v.id !== card.id);
      emit(s, {
        type: 'shield',
        to: u,
        owner: u.owner,
        text: `装备 · ${definition(card.kind).name}`,
        ultimate: true,
      });
    },
  );
}
