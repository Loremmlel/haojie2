import { hasTrait, isHookImmune } from '../core/traits';
import {
  ALL_CELLS,
  canPlace,
  createPlacementQuery,
  createPointAttackQuery,
} from '../core/geometry';
import { allegiance, getStats, passive, template } from '../core/state';
import type { GamePosition, Reaction } from '../types';
import { reactionPlans } from './action-plans';
export function hutSpawnPoints(s: GamePosition, r: Reaction) {
  const hut = s.units.find((u) => u.id === r.source.id);
  if (!hut || !passive(s, hut) || hut.owner !== r.owner || hut.maxHp < 10) return [];
  const ghost = template(20, r.owner, s.turns[r.owner], { x: 1, y: 1 });
  // 整个点域共享当前占位和射程场。下一次反应须按扣费、离场和新随从重新计算。
  const occupied = createPlacementQuery(s);
  const reachable = createPointAttackQuery(s, hut, getStats(s, hut).range);
  return ALL_CELLS.filter((p) => reachable.has(p) && occupied.canPlace(ghost, p));
}
export function hitPullDestination(s: GamePosition, r: Reaction) {
  const source = s.units.find((u) => u.id === r.source.id);
  const victim = s.units.find((u) => u.id === r.targetId);
  if (
    !source ||
    !victim ||
    isHookImmune(victim) ||
    source.owner !== r.owner ||
    !passive(s, source) ||
    allegiance(s, victim) === r.owner
  )
    return null;
  const to = {
    x: source.x,
    y: source.owner === 1 ? source.y + source.size : source.y - victim.size,
  };
  return canPlace(s, victim, to) ? to : null;
}
export function canSkipReaction(s: GamePosition) {
  const r = s.pending[0];
  if (!r) return false;
  const { skip } = reactionPlans[r.kind];
  return (
    skip === 'optional' ||
    (skip === 'unlessForcedSpawn' &&
      !(hasTrait(r.source, 'citadel') && hutSpawnPoints(s, r).length))
  );
}
