import { chargeFor, consumeCharge, moveChargeKind, hasTrait, isLandmark } from '../core/traits';
import { cloneRuleData } from '../core/clone';
import { landmarkAt } from '../setup/shrines';
import { enqueueReaction } from './reactions';
import { memoizePreparation } from './preparation';
import { eventActor, withEventFacts } from '../core/event-facts';
import { alive, damage } from './combat';
import type { Resolution } from './combat';
import {
  ALL_CELLS,
  canPlace,
  type createPlacementQuery,
  cells,
  distance,
  equal,
  inside,
  key,
  movementPath,
  neighbors,
  occupants,
  targets,
} from '../core/geometry';
import {
  actor,
  allegiance,
  chooseMode,
  emit,
  ensure,
  findUnit,
  finishOperation,
  getStats,
  hasWeapon,
  isRunner,
  point,
} from '../core/state';
import type { Command, GamePosition, Point, Unit } from '../types';
export function emptyFor(s: GamePosition, u: Unit, p: Point = u) {
  return (
    canPlace(s, u, p) &&
    cells({ ...u, ...p }).every(
      (c) => !landmarkAt(s, c) && occupants(s, c).every((v) => v.id === u.id),
    )
  );
}
/** 优先使用实际穿行者；只在旧局面缺少记录时按占位推断。 */
export function transitUnit(s: GamePosition) {
  if (s.transitUnitId) return s.units.find((u) => u.id === s.transitUnitId);
  return s.units.find(
    (u) =>
      u.owner === s.active &&
      (hasTrait(u, 'u12p') || hasTrait(u, 'u12')) &&
      u.mode === 'move' &&
      !emptyFor(s, u),
  );
}
function canEnter(s: GamePosition, u: Unit, p: Point) {
  // 大体型不能重叠；单格冲撞者可暂时穿过任意层的占位。
  return u.size > 1 ? canPlace(s, u, p) : inside(p);
}
function reachableExit(s: GamePosition, u: Unit, steps: number) {
  const queue = [{ p: { x: u.x, y: u.y }, steps: 0 }],
    seen = new Set([key(u)]);
  for (let i = 0; i < queue.length; i++) {
    const item = queue[i];
    if (emptyFor(s, u, item.p)) return true;
    if (item.steps >= steps) continue;
    for (const p of neighbors(item.p)) {
      if (seen.has(key(p)) || !canEnter(s, u, p)) continue;
      seen.add(key(p));
      queue.push({ p, steps: item.steps + 1 });
    }
  }
  return false;
}
export function moveUnit(s: GamePosition, c: Command, ctx: Resolution) {
  const u = findUnit(s, c.unitId);
  const prepared = prepareMove(s, c);
  return withEventFacts(
    s,
    () => ({ actor: eventActor(u), ...(isRunner(u) ? { action: 'rush' as const } : {}) }),
    () => resolveMove(s, c, ctx, prepared),
  );
}
/**
 * 共用移动准备：只在浅副本上投影模式预算，路径/占位读取原局面；失败不修改输入。
 * 普通移动的完整合法性在此验证；冲撞后的死亡、弹出和可返回空地检查仍由实际结算完成。
 */
export function prepareMove(s: GamePosition, c: Command) {
  const u = { ...actor(s, c.unitId) },
    to = point(c.x, c.y);
  const move = moveDestinations(s, u);
  let path: Point[] | undefined;
  if (move.contains) {
    ensure(move.contains(to), move.error);
    if (move.complete) path = [{ x: u.x, y: u.y }, to];
  } else {
    const route = movementPath(s, u, to, move.limit, move.straight);
    ensure(route, move.error);
    path = route;
  }
  return { to, starting: move.starting, charged: move.charged, moves: u.moves, path };
}
/** 点域和批量预检共享可达场，无需还原路径；冲撞后果继续完整预检。 */
export function createMoveQuery(
  s: GamePosition,
  placement: () => ReturnType<typeof createPlacementQuery>,
) {
  const source = memoizePreparation((id: string | undefined) => actor(s, id));
  const destinations = memoizePreparation((id: string | undefined) => {
    const u = { ...source(id) };
    const query = placement();
    const move = moveDestinations(s, u, query);
    if (move.contains) return move;
    const field = query.movementField(u, move.limit, move.straight);
    return { contains: field.has, error: move.error, complete: true };
  });
  const inspect = (c: Command) => {
    source(c.unitId);
    const to = point(c.x, c.y);
    const move = destinations(c.unitId);
    ensure(move.contains(to), move.error);
    return move.complete;
  };
  return Object.assign(inspect, {
    points(c: Command) {
      const destination = destinations(c.unitId);
      return ALL_CELLS.flatMap((to) =>
        destination.contains(to) ? [{ point: to, complete: destination.complete }] : [],
      );
    },
  });
}
function moveDestinations(
  s: GamePosition,
  u: Unit,
  query?: ReturnType<typeof createPlacementQuery>,
) {
  const starting = u.mode === 'none';
  ensure(!isLandmark(u), '地标不能移动。');
  chooseMode(s, u, 'move');
  const charged = moveChargeKind(u),
    reserve = charged === undefined ? undefined : chargeFor(u, charged);
  if (isRunner(u)) {
    if (starting) {
      ensure(
        reserve && reserve.readyCharge >= 1 && reserve.chargeType === 'move',
        '需要在回合开始已有1层移动蓄力。',
      );
      u.moves = 5;
    }
    return {
      starting,
      charged,
      error: '每次沿四向移动一格，不能越界或使大体型重叠。',
      contains: (to: Point) => u.moves > 0 && distance(u, to) === 1 && canEnter(s, u, to),
      complete: false,
    };
  }
  let limit = getStats(s, u).move;
  if (u.size > 1) {
    if (starting) {
      if (charged !== undefined) {
        ensure(
          reserve && reserve.readyCharge >= 1 && reserve.chargeType === 'move',
          '分数移动须先蓄力。',
        );
        if (limit % 1) limit *= 2;
      }
      u.moves = Math.floor(limit);
    }
    return {
      starting,
      charged,
      error: '2×2每次整体向一个方向移动一小格，四格均须合法且不能重叠。',
      contains: (to: Point) =>
        u.moves > 0 &&
        distance(u, to) === 1 &&
        (query ? query.canPlace(u, to) : canPlace(s, u, to)),
      complete: true,
    };
  }
  if (charged !== undefined) {
    ensure(
      reserve && reserve.readyCharge >= 1 && reserve.chargeType === 'move',
      '分数移动需要在回合开始已有1层移动蓄力。',
    );
    if (limit % 1) limit *= 2;
  }
  return {
    starting,
    charged,
    limit,
    straight: hasTrait(u, 13) && !u.silenced,
    error: '移动距离、路径、占位或独行侠禁区不合法。',
  };
}
/** 付费冲撞与免费弹出共用落脚、命中和操作结算。弹出不再消耗移动预算。 */
function rushStep(s: GamePosition, u: Unit, to: Point, ctx: Resolution, step: 'move' | 'bounce') {
  const paid = step === 'move';
  const target = targets(s).find(
    (t) =>
      t.id !== u.id &&
      (t.unit ? allegiance(s, t.unit) : t.owner) !== u.owner &&
      (t.unit ? cells(t.unit) : [t]).some((p) => equal(p, to)),
  );
  emit(s, {
    type: 'move',
    from: u,
    to,
    unitId: u.id,
    owner: u.owner,
    text: paid ? '冲撞' : '免费弹出',
  });
  Object.assign(u, to);
  if (paid) u.moves--;
  if (target) damage(s, target, 30, { owner: u.owner, unit: u, kind: 'collision' }, ctx);
  if (!alive(s, u)) return;
  const empty = emptyFor(s, u);
  const bounce = paid ? hasTrait(u, 'u12') && !!target : !!target || !empty;
  if (bounce) {
    enqueueReaction(s, { kind: 'bounce', owner: u.owner, source: cloneRuleData(u), amount: 30 });
    if (!paid) return;
  } else if (paid) {
    ensure(
      empty || (u.moves > 0 && reachableExit(s, u, u.moves)),
      '剩余移动次数无法返回空地，不能进行这次冲撞。',
    );
  }
  // 最后一撞已经清空原格时，移动可先于弹出完成。旧档也可能已结算操作和靴子。
  if (u.mode === 'move' && u.moves === 0 && empty) {
    finishOperation(u);
    if (hasWeapon(u, 'u16')) u.bonusAttacks++;
  }
}

export function bounceRunner(s: GamePosition, id: string, c: Command, ctx: Resolution) {
  const u = s.units.find((u) => u.id === id);
  if (!u) return;
  const to = point(c.x, c.y);
  ensure(
    distance(u, to) === 1 && canEnter(s, u, to),
    '必须向四向相邻合法格弹出，不能越界或使大体型重叠。',
  );
  rushStep(s, u, to, ctx, 'bounce');
}

function resolveMove(
  s: GamePosition,
  c: Command,
  ctx: Resolution,
  prepared: ReturnType<typeof prepareMove>,
) {
  const u = findUnit(s, c.unitId);
  const { to, starting, charged, moves, path } = prepared;
  chooseMode(s, u, 'move');
  if (isRunner(u)) {
    u.moves = moves;
    if (starting) consumeCharge(u, charged!);
    return rushStep(s, u, to, ctx, 'move');
  }
  if (u.size > 1) {
    u.moves = moves;
    emit(s, { type: 'move', from: u, to, path, unitId: u.id, owner: u.owner });
    Object.assign(u, to);
    if (starting && charged !== undefined) consumeCharge(u, charged);
    u.moves--;
    if (!u.moves) {
      finishOperation(u);
      if (hasWeapon(u, 'u16')) u.bonusAttacks++;
    }
    return;
  }
  emit(s, { type: 'move', from: u, to, path, unitId: u.id, owner: u.owner });
  Object.assign(u, to);
  if (charged !== undefined) consumeCharge(u, charged);
  finishOperation(u);
  if (hasWeapon(u, 'u16')) u.bonusAttacks++;
}
export function finishMode(s: GamePosition, c: Command) {
  const u = prepareFinishMode(s, c);
  const wasMove = u.mode === 'move';
  finishOperation(u);
  if (wasMove && hasWeapon(u, 'u16')) u.bonusAttacks++;
}
export function prepareFinishMode(s: GamePosition, c: Command) {
  const u = actor(s, c.unitId);
  ensure(
    u.mode === 'attack' || (u.mode === 'move' && (isRunner(u) || u.size > 1)),
    '没有可提前结束的连续操作。',
  );
  ensure(!isRunner(u) || emptyFor(s, u), '必须先移到空地，不能结束在另一个棋子、地标或基地内。');
  return u;
}
