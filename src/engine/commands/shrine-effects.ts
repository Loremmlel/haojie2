/** 依赖战斗结算的神龛命令及回合效果。 */
import { own } from '../runtime/position';
import { cloneRuleData } from '../core/clone';
import { definition } from '../catalog';
import { attackPath, canPlace, targetById, topTarget, other } from '../core/geometry';
import {
  asTarget,
  getStats,
  template,
  ensure,
  emit,
  findUnit,
  actor,
  chooseMode,
} from '../core/state';
import {
  allPieces,
  hasTrait,
  passive,
  allegiance,
  aura,
  hasAura,
  isShrine,
  isLandmark,
  ordinal,
  isFollower,
} from '../core/traits';
import { syncBanners } from '../setup/deployment';
import { alive, damage, heal, kill, protectedEffect, type Resolution } from './combat';
import type { Command, GamePosition, Unit } from '../types';

export function endShrines(s: GamePosition, ctx: Resolution) {
  for (const source of [...s.units])
    if (
      source.owner === s.active &&
      hasTrait(source, 's4') &&
      passive(s, source) &&
      alive(s, source)
    )
      for (const friend of allPieces(s))
        if (
          allegiance(s, friend) === source.owner &&
          attackPath(s, source, asTarget(friend), getStats(s, source).range)
        )
          heal(s, friend, friend.maxHp - friend.hp, ctx);
}

/** 时钟快照有界，每方两份，不包含 PRNG 或历史。 */
export function captureClockFrame(s: GamePosition) {
  if (
    !hasAura(s, 1, 's10') &&
    !hasAura(s, 2, 's10') &&
    ![...s.hands[1], ...s.hands[2]].some((c) => c.kind === 's10')
  )
    return;
  s.clockFrames ??= { 1: {}, 2: {} };
  const f = own(s, 'clockFrames')![s.active];
  if (f.current) f.previous = f.current;
  else delete f.previous;
  f.current = { ply: s.ply, turns: { ...s.turns }, units: cloneRuleData(s.units) };
}
function restoredUnit(s: GamePosition, u: Unit): Unit {
  const frame = s.clockFrames?.[s.active].previous;
  const old = frame?.units.find((v) => v.id === u.id);
  if (old && frame) {
    const restored = cloneRuleData(old),
      shift = s.ply - frame.ply;
    restored.born += s.turns[restored.owner] - frame.turns[restored.owner];
    restored.effects = restored.effects.map((e) => ({
      ...e,
      from: e.from + shift,
      until: Math.min(Number.MAX_SAFE_INTEGER, e.until + shift),
    }));
    for (const field of ['hookReadyAt', 'hookExpiresAt', 'expiresAt'] as const)
      if (restored[field] !== undefined) restored[field]! += shift;
    // 恢复时刷新每实际回合一次的能力，与冲锋号令的个人时钟推进不同。
    if (restored.freeUsed >= 0) restored.freeUsed += shift;
    if (restored.lastCharge >= 0) restored.lastCharge += shift;
    for (const c of Object.values(restored.abilityCharges ?? {}))
      if (c && c.lastCharge >= 0) c.lastCharge += shift;
    if (restored.rerollUsedPly !== undefined) restored.rerollUsedPly += shift;
    if (restored.abilityUsage)
      for (const usage of Object.values(restored.abilityUsage))
        if (usage && usage.free >= 0) usage.free += shift;
    if (restored.receivedDamage)
      restored.receivedDamage = restored.receivedDamage.map((r) => ({ ...r, ply: r.ply + shift }));
    return restored;
  }
  ensure(
    u.owner !== s.active && (!frame || u.deployedAt > frame.ply),
    '目标在上一个己方回合没有快照，且不是敌方新召唤棋子。',
  );
  const restored = template(u.kind, u.owner, s.turns[u.owner], u, u.id);
  restored.deployedAt = u.deployedAt;
  restored.born = u.born;
  restored.chargedOnDeploy = u.chargedOnDeploy;
  if (u.kind === 1 && u.chargedOnDeploy) {
    restored.maxHp -= 10;
    restored.hp -= 10;
  }
  if (u.group) restored.group = u.group;
  return restored;
}
export function canRestoreClock(s: GamePosition, u: Unit): boolean {
  if (
    s.phase !== 'play' ||
    s.pending.length ||
    !hasAura(s, s.active, 's10') ||
    aura(s, s.active, 's10')!.usedPly === s.ply ||
    isShrine(u) ||
    isLandmark(u)
  )
    return false;
  try {
    const restored = restoredUnit(s, u);
    if (!canPlace(s, restored, restored, false, [u.id])) return false;
    return restored.equipment.every((k) => {
      const id = definition(k).tier === 'shrine' ? restored.equipmentIds?.[k] : undefined;
      return (
        !id ||
        (![...s.hands[1], ...s.hands[2]].some((c) => c.id === id) &&
          !s.units.some((v) => v.id !== u.id && Object.values(v.equipmentIds ?? {}).includes(id)))
      );
    });
  } catch {
    return false;
  }
}
export function clockRestore(s: GamePosition, c: Command, ctx: Resolution) {
  own(s, 'auras');
  const { a, u, restored } = prepareClockRestore(s, c);
  a.usedPly = s.ply;
  if (!protectedEffect(s, asTarget(u), { owner: s.active, kind: 'skill' }, ctx)) {
    s.units[s.units.findIndex((v) => v.id === u.id)] = restored;
    syncBanners(s);
    emit(s, {
      type: 'skill',
      from: u,
      to: restored,
      unitId: u.id,
      owner: s.active,
      action: 'clock',
      text: '时钟 · 状态复原',
    });
  }
}
/** 只读检查时钟资格和恢复落位；只构造独立目标副本，不修改光环次数或原局面。 */
export function prepareClockRestore(s: GamePosition, c: Command) {
  const a = aura(s, s.active, 's10');
  ensure(s.phase === 'play' && a && a.usedPly !== s.ply, '时钟每个实际己方回合只能使用一次。');
  const u = findUnit(s, c.targetId);
  ensure(!isShrine(u) && !isLandmark(u), '时钟不能对神龛或地标生效。');
  const restored = restoredUnit(s, u);
  ensure(canPlace(s, restored, restored, false, [u.id]), '时钟原位置被占或不再合法；未消耗次数。');
  for (const k of restored.equipment) {
    if (definition(k).tier !== 'shrine') continue;
    const id = restored.equipmentIds?.[k];
    if (!id) continue;
    ensure(
      ![...s.hands[1], ...s.hands[2]].some((v) => v.id === id) &&
        !s.units.some((v) => v.id !== u.id && Object.values(v.equipmentIds ?? {}).includes(id)),
      '原神龛武器已经转移，不能通过时钟复制。',
    );
  }
  return { a, u, restored };
}
export function canShatter(s: GamePosition, u: Unit): boolean {
  const a = aura(s, u.owner, 's9'),
    n = ordinal(u.kind);
  return !!a && isFollower(u.kind) && n !== null && (n % 2 === 1 ? 'odd' : 'even') === a.parity;
}
export function shatter(s: GamePosition, c: Command, ctx: Resolution) {
  const u = actor(s, c.unitId);
  ensure(canShatter(s, u), '玉碎只对所选奇偶编号的友方随从开放。');
  chooseMode(s, u, 'skill');
  const t = targetById(s, c.targetId);
  ensure(
    t && (t.unit ? allegiance(s, t.unit) : t.owner) === other(u.owner) && topTarget(s, t),
    '玉碎需要一个敌方目标。',
  );
  ensure(attackPath(s, u, t, getStats(s, u).range), '玉碎目标不在攻击范围内。');
  const amount = Math.max(0, Math.ceil((getStats(s, u).attack + u.hp) / 10) * 5),
    source = cloneRuleData(u);
  kill(s, u, { owner: u.owner, unit: source, kind: 'sacrifice', ignoreHead: true }, ctx);
  damage(s, t, amount, { owner: source.owner, unit: source, kind: 'skill' }, ctx);
  emit(s, { type: 'skill', from: source, to: t, owner: source.owner, text: '玉碎' });
}
