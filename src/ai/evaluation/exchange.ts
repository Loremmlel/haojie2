import {
  ALL_CELLS,
  basePoint,
  distance,
  movementPath,
  other,
  topTarget,
} from '../../engine/core/geometry';
import { availableGuardians } from '../../engine/core/protection';
import { asTarget } from '../../engine/core/state';
import { allegiance, allPieces, hasTrait } from '../../engine/core/traits';
import type { GamePosition, Player, Point, Target, Unit } from '../../engine/types';
import { actionWindow, statsFor } from './spatial';
import { attackPressure, hitPackets, incoming, readyAttack } from './threats';

/** 能留在基地旁持续开火的威胁更大。移动占用本次行动，只给下一轮的站位收益。 */
export function siege(s: GamePosition, u: Unit, base: Target, direct: number) {
  const pressure = (at: Unit, damage: number) =>
    Math.min(50, damage) * (0.25 + Math.max(0, 1 - incoming(s, at) / at.hp));
  if (direct > 0) return { score: pressure(u, direct), at: u };
  const st = statsFor(s, u);
  if (
    st.attack <= 0 ||
    st.move < 1 ||
    u.mode !== 'none' ||
    distance(u, base) > st.range + st.move + 2 * (u.size - 1) ||
    !readyAttack(s, u)
  )
    return;
  const straight = hasTrait(u, 13) && !u.silenced;
  let best: { score: number; at: Point } | undefined;
  for (const p of ALL_CELLS) {
    if (
      distance(p, base) > st.range + 2 * (u.size - 1) ||
      distance(p, u) > st.move ||
      !movementPath(s, u, p, st.move, straight)
    )
      continue;
    const moved = { ...u, ...p };
    const damage = attackPressure(s, moved, base);
    if (damage <= 0) continue;
    const score = pressure(moved, damage) * 0.6;
    if (
      !best ||
      score > best.score ||
      (score === best.score && distance(p, base) < distance(best.at, base))
    )
      best = { score, at: p };
  }
  return best;
}

/** 极难档更重视可以持续产生兵力、改判或滚动成长的随从，以及未消耗的保护。 */
export function strategicPosition(s: GamePosition, u: Unit, asset: number): number {
  if (u.kind === 'wall') return -asset;
  const st = statsFor(s, u);
  const gap = Math.max(0, distance(u, basePoint(other(u.owner))) - st.range);
  const advance =
    st.attack > 0 || ['u12', 'u12p', 'u14'].includes(String(u.kind))
      ? 36 / (1 + gap * 0.24) + Math.max(0, 9 - gap) * 1.5
      : 0;
  let value = advance - Math.abs(u.x - 5) * 1.4;
  // 用友方射程近似能否互相掩护，远离队伍的孤子难以换回对方的进攻者。
  let cover = 0;
  for (const ally of s.units) {
    if (ally.id === u.id || allegiance(s, ally) !== u.owner) continue;
    const fire = statsFor(s, ally);
    if (fire.attack > 0 && !fire.frozen && !fire.stunned && distance(u, ally) <= fire.range) {
      if (++cover === 3) break;
    }
  }
  value += cover * 4;
  if (availableGuardians(s, u).length) value += 14 + Math.min(120, asset) * 0.12;
  if (!u.silenced) {
    switch (u.kind) {
      case 11:
        value += 36;
        break;
      case 23:
        value += 13;
        break;
      case 26:
      case 'u8':
        value += 10 + Math.min(5, u.kills) * 5;
        break;
      case 'u1':
      case 'u10':
      case 'u18':
        value += 24;
        break;
      case 'u12':
      case 'u12p':
        value += 24 + Math.min(1, u.charge) * 24;
        break;
      case 'u13':
      case 'u19':
      case 'u22':
        value += 38;
        break;
      case 'u25':
        value -= 14;
        break;
    }
  }
  return value;
}

/** 在下一次行动窗口内按单位火力收益分配集火；每名攻击者只用一次，避免同一份火力重复吃子。 */
export function offense(
  s: GamePosition,
  owner: Player,
  first: Player,
  material: (s: GamePosition, u: Unit) => number,
  exposed: Set<string>,
) {
  const view = actionWindow(s, owner, owner !== first),
    enemy = other(owner);
  const attackers = allPieces(view).filter((u) => allegiance(view, u) === owner);
  // 先手预计能集火打掉的棋子，不能再按满额火力估算还击。留一部分给免伤、暴击落空等误差。
  const readiness = attackers.map((u) => (exposed.has(u.id) ? 0.18 : 1));
  const base = { id: `base-${enemy}`, owner: enemy, ...basePoint(enemy) };
  const fire = [];
  for (const victim of allPieces(view)) {
    if (allegiance(view, victim) !== enemy || victim.kind === 'wall') continue;
    const target = asTarget(victim);
    if (!topTarget(view, target)) continue;
    const hits = attackers
      .map((u, i) => ({ i, damage: readiness[i] * attackPressure(view, u, target) }))
      .filter((hit) => hit.damage > 0)
      .sort((a, b) => b.damage - a.damage);
    if (!hits.length) continue;
    let damage = 0,
      needed = 0;
    for (const hit of hits) {
      damage += hit.damage;
      needed++;
      if (damage >= victim.hp) break;
    }
    const asset = material(view, victim);
    const guarded = availableGuardians(view, victim).length > 0;
    const kill = guarded ? 0.22 : 0.85;
    const loss = (amount: number) =>
      Math.min(1, amount / Math.max(1, victim.hp)) * (asset * 0.32 + victim.hp * 0.28) +
      (amount >= victim.hp ? asset * kill : 0);
    fire.push({ priority: loss(damage) / needed, hits, victim, guarded, loss });
  }
  fire.sort((a, b) => b.priority - a.priority);
  const spent = new Set<number>();
  let gain = 0;
  for (const { hits, victim, guarded, loss } of fire) {
    let damage = 0;
    for (const hit of hits) {
      if (spent.has(hit.i)) continue;
      spent.add(hit.i);
      damage += hit.damage;
      if (damage >= victim.hp) break;
    }
    if (owner === first && !guarded && damage >= victim.hp) exposed.add(victim.id);
    gain += loss(damage);
  }
  const hp = s.bases[enemy];
  let fixed = 0,
    free = 0,
    sustained = 0;
  let spread: Map<number, number> | undefined;
  for (const [i, u] of attackers.entries()) {
    const direct = attackPressure(view, u, base);
    sustained += readiness[i] * (siege(view, u, base, direct)?.score ?? 0);
    const amount = readiness[i] * direct;
    if (amount <= 0) continue;
    if (!spent.has(i)) free += amount;
    // 暴击的均伤达到基地余血不意味着必杀。只展开能由独立攻击完整描述的火力。
    const packets = hitPackets(view, u, base);
    const shots = statsFor(view, u).remaining;
    const mean = packets.reduce((sum, p) => sum + p.damage * p.probability, 0);
    if (
      packets.length === 1 ||
      readiness[i] < 1 ||
      !Number.isInteger(shots) ||
      Math.abs(mean * shots - amount) > 1e-8
    ) {
      fixed += amount;
      continue;
    }
    spread ??= new Map([[0, 1]]);
    for (let n = 0; n < shots; n++) {
      const next = new Map<number, number>();
      for (const [damage, weight] of spread)
        for (const p of packets) {
          const hit = Math.min(hp, damage + p.damage);
          next.set(hit, (next.get(hit) ?? 0) + weight * p.probability);
        }
      spread = next;
    }
  }
  const urgent = owner === first;
  const pressure = (damage: number) =>
    Math.min(damage, hp) * 0.35 +
    (damage >= hp ? (urgent ? 2400 : 260) : damage > hp * 0.6 ? (urgent ? 130 : 50) : 0);
  let threat = 0;
  if (spread) {
    for (const [damage, weight] of spread) threat += weight * pressure(fixed + damage);
  } else threat = pressure(fixed);
  const race = hp * 0.95 + Math.min(hp, 130) * 0.95 + Math.min(hp, 55) * 1.5;
  return {
    race: threat + Math.min(free, hp) * 0.65 - race,
    exchange: gain * (urgent ? 0.67 : 0.36) + sustained * 0.35,
  };
}
