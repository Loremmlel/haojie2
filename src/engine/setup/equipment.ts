import { own } from '../runtime/position';
import { definition } from '../catalog';
import { emit } from '../core/state';
import { weaponHealth, hasTrait, abilityKinds, refusesWeapons, isMage } from '../core/traits';
import type { Unit, Kind, GamePosition } from '../types';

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
  if (victim.equipment.length && !refusesWeapons(killer)) {
    const k = victim.equipment[0];
    // 技能不能强制将法师专用武器转交给不符合条件的持有者。
    const nextMax =
      killer.maxHp -
      killer.equipment.reduce<number>((n, old) => n + weaponHealth(old), 0) +
      weaponHealth(k);
    if (
      nextMax > 0 &&
      ((k !== 'u5' && k !== 's16') || isMage(killer)) &&
      (k !== 'u28' || !isMage(killer))
    ) {
      installEquipment(killer, k, victim.equipmentIds?.[k]);
      // 资格属于新持有者的本次装备期间，不继承前持有者的资格。
      killer.bladeQualified = false;
      victim.equipment = [];
      victim.equipmentIds = {};
    }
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
