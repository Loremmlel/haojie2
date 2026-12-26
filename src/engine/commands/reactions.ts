import { hasTrait, isHookImmune, allegiance, passive } from '../core/traits';
import {
  ALL_CELLS,
  canPlace,
  createPlacementQuery,
  createPointAttackQuery,
  equal,
} from '../core/geometry';
import { ensure, getStats, point, template } from '../core/state';
import { own } from '../runtime/position';
import type { Command, GamePosition, Reaction } from '../types';
import { reactionPlans } from './action-plans';

/** 来源是触发时的独立快照。弹出优先于同一撞击触发的死亡效果。 */
export function enqueueReaction(s: GamePosition, reaction: Reaction) {
  const queue = own(s, 'pending');
  if (reactionPlans[reaction.kind].order === 'front') queue.unshift(reaction);
  else queue.push(reaction);
}

export function takeReaction(s: GamePosition) {
  const reaction = own(s, 'pending').shift();
  ensure(reaction, '没有待结算反应。');
  return reaction;
}

export function hutSpawnPoints(s: GamePosition, r: Reaction) {
  const hut = s.units.find((u) => u.id === r.source.id);
  if (!hut || !passive(s, hut) || hut.owner !== r.owner || hut.maxHp < 10) return [];
  const ghost = template(20, r.owner, s.turns[r.owner], { x: 1, y: 1 });
  // 整个点域共享当前占位和射程场。下一次反应须按扣费、离场和新随从重新计算。
  const occupied = createPlacementQuery(s);
  const reachable = createPointAttackQuery(s, hut, getStats(s, hut).range);
  return ALL_CELLS.filter((p) => reachable.has(p) && occupied.canPlace(ghost, p));
}
/** 只读准备小屋反应；批量预检可传入同一局面已算出的落点，不消费队列或生命上限。 */
export function prepareHutSpawn(
  s: GamePosition,
  r: Reaction,
  c: Command,
  destinations = hutSpawnPoints(s, r),
) {
  const hut = s.units.find((u) => u.id === r.source.id);
  if (!hut || !destinations.length) return {};
  if (c.x === undefined) {
    ensure(!hasTrait(hut, 'citadel'), '王城死亡召唤必须选择合法落点。');
    return { hut };
  }
  const to = point(c.x, c.y);
  ensure(
    destinations.some((p) => equal(p, to)),
    '小屋召唤须在其范围内的合法空地。',
  );
  ensure(hut.maxHp >= 10, '小屋生命上限不足。');
  return { hut, to };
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
