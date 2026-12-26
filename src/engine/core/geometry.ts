import { allPieces } from './traits';
import { definition } from '../catalog';
import { call, query, entity } from '../wasm';
import type { AttackDirection, GamePosition, Kind, Player, Point, Target, Unit } from '../types';
export const WIDTH = 9;
const index = (p: Point) => (p.y - 1) * WIDTH + p.x - 1;
const gridPoint = (cell: number): Point => ({
  x: (cell % WIDTH) + 1,
  y: Math.floor(cell / WIDTH) + 1,
});
export const ALL_CELLS: Point[] = Array.from({ length: 117 }, (_, i) => gridPoint(i));
export const other = (p: Player): Player => (p === 1 ? 2 : 1);
export const basePoint = (p: Player): Point => ({ x: 5, y: p === 1 ? 1 : 13 });
export const inside = (p: Point) =>
  Number.isInteger(p.x) && Number.isInteger(p.y) && p.x >= 1 && p.x <= 9 && p.y >= 1 && p.y <= 13;
export const equal = (a: Point, b: Point) => a.x === b.x && a.y === b.y;
export const distance = (a: Point, b: Point) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
export const key = (p: Point) => `${p.x},${p.y}`;
export const landmarkAt = (s: GamePosition, p: Point) => s.landmarks?.find((l) => equal(l, p));
export const landmarkSquare = (k: Kind, p: Point) => call<boolean>('landmark', k, p);
export function cells(u: { kind: Unit['kind']; x: number; y: number; size?: number }): Point[] {
  const size = u.size ?? definition(u.kind).size ?? 1;
  // 常见占位直接构造新坐标，保留逐行顺序与调用方可独立修改返回值的约定。
  if (size === 1) return [{ x: u.x, y: u.y }];
  if (size === 2)
    return [
      { x: u.x, y: u.y },
      { x: u.x + 1, y: u.y },
      { x: u.x, y: u.y + 1 },
      { x: u.x + 1, y: u.y + 1 },
    ];
  return Array.from({ length: size * size }, (_, i) => ({
    x: u.x + (i % size),
    y: u.y + Math.floor(i / size),
  }));
}
/** 只读占位查询，不分配坐标数组；整数偏移保留逐格匹配，不能把格间位置当作占位。 */
function covers(u: Unit, p: Point): boolean {
  const size = u.size ?? definition(u.kind).size ?? 1;
  const dx = p.x - u.x,
    dy = p.y - u.y;
  return (
    Number.isInteger(dx) && Number.isInteger(dy) && dx >= 0 && dy >= 0 && dx < size && dy < size
  );
}
export const occupants = (s: GamePosition, p: Point) => s.units.filter((u) => covers(u, p));
export const occupant = (s: GamePosition, p: Point) => s.units.find((u) => covers(u, p));
export function targets(s: GamePosition): Target[] {
  return [
    ...allPieces(s).map((u) => ({ id: u.id, owner: u.owner, x: u.x, y: u.y, unit: u })),
    ...([1, 2] as Player[]).map((p) => ({ id: `base-${p}`, owner: p, ...basePoint(p) })),
  ];
}
/** 按普通棋子、有效地标、基地的原顺序定位，只为命中目标创建包装；unit 保持原引用。 */
export function targetById(s: GamePosition, id?: string): Target | undefined {
  const unit = allPieces(s).find((u) => u.id === id);
  if (unit) return { id: unit.id, owner: unit.owner, x: unit.x, y: unit.y, unit };
  const owner = id === 'base-1' ? 1 : id === 'base-2' ? 2 : undefined;
  return owner ? { id: `base-${owner}`, owner, ...basePoint(owner) } : undefined;
}
export function targetAt(s: GamePosition, p: Point): Target | undefined {
  return targets(s).find((t) => (t.unit ? covers(t.unit, p) : equal(t, p)));
}

function aim(s: GamePosition, t: Target | Point) {
  if ('unit' in t && t.unit && entity(s, t.unit) === t.id && t.unit.x === t.x && t.unit.y === t.y)
    return t.id;
  return t;
}
export const topTarget = (s: GamePosition, t: Target) => query<boolean>(s, 'top', aim(s, t));
export function adjacent(a: Unit, b: Unit) {
  const as = a.size ?? definition(a.kind).size ?? 1,
    bs = b.size ?? definition(b.kind).size ?? 1;
  // 与 cells 的逐行格序及坐标运算相同；纯判定直接遍历，不为每对实体构造格子数组。
  for (let i = 0; i < Math.floor(as * as); i++) {
    const x = a.x + (i % as),
      y = a.y + Math.floor(i / as);
    for (let j = 0; j < Math.floor(bs * bs); j++)
      if (Math.abs(x - (b.x + (j % bs))) + Math.abs(y - (b.y + Math.floor(j / bs))) === 1)
        return true;
  }
  return false;
}
export function ring(a: Unit, b: Point | Unit) {
  const bc = 'kind' in b ? cells(b) : [b];
  return (
    cells(a).some((c) =>
      bc.some((d) => Math.max(Math.abs(c.x - d.x), Math.abs(c.y - d.y)) === 1),
    ) && !cells(a).some((c) => bc.some((d) => equal(c, d)))
  );
}
export const neighbors = (p: Point): Point[] =>
  [
    { x: p.x, y: p.y + 1 },
    { x: p.x, y: p.y - 1 },
    { x: p.x + 1, y: p.y },
    { x: p.x - 1, y: p.y },
  ].filter(inside);

export const canPlace = (
  s: GamePosition,
  u: Unit,
  p: Point,
  deployment = false,
  ignore: string[] = [],
) => query<boolean>(s, 'place', entity(s, u), { x: p.x, y: p.y }, deployment, ignore);
export const movementPath = (s: GamePosition, u: Unit, p: Point, limit: number, straight = false) =>
  query<Point[] | null>(s, 'move', entity(s, u), { x: p.x, y: p.y }, limit, straight);
export function createPlacementQuery(s: GamePosition) {
  const fields = new WeakMap<Unit, Map<string, boolean[]>>();
  return {
    canPlace: (u: Unit, p: Point, deployment = false, ignore: string[] = []) => {
      if (ignore.length) return canPlace(s, u, p, deployment, ignore);
      let cache = fields.get(u);
      if (!cache) fields.set(u, (cache = new Map()));
      const k = String(deployment);
      if (!cache.has(k))
        cache.set(k, query<boolean[]>(s, 'places', entity(s, u), null, deployment));
      return inside(p) && cache.get(k)![index(p)];
    },
    movementPath: (u: Unit, p: Point, limit: number, straight = false) =>
      movementPath(s, u, p, limit, straight),
    movementField: (u: Unit, limit: number, straight = false) => {
      const paths = query<(Point[] | null)[]>(s, 'moveField', entity(s, u), limit, straight);
      const read = (p: Point) => (inside(p) ? paths[index(p)] : null);
      return Object.assign((p: Point) => read(p)?.map((x) => ({ ...x })) ?? null, {
        has: (p: Point) => !!read(p),
      });
    },
  };
}
export const attackPath = (
  s: GamePosition,
  u: Unit,
  t: Target | Point,
  limit: number,
  direction?: AttackDirection,
  pierce = false,
) => query<Point[] | null>(s, 'path', entity(s, u), aim(s, t), limit, pierce, direction);
export function frontal(path: Point[], owner: Player) {
  if (path.length < 2) return false;
  const a = path.at(-2)!,
    b = path.at(-1)!;
  return owner === 1 ? b.y < a.y : b.y > a.y;
}
export const deploymentRows = (s: GamePosition, owner: Player) => query<number[]>(s, 'rows', owner);
export function refreshDeployment(s: GamePosition, owner: Player) {
  s.deployRows[owner] = deploymentRows(s, owner);
}
export function inSquare(u: Unit, p: Point, radius = 5) {
  return inside(p) && Math.abs(p.x - u.x) <= radius && Math.abs(p.y - u.y) <= radius;
}

export interface AttackRoute {
  direction: AttackDirection;
  path: Point[];
}

export const attackRoutes = (
  s: GamePosition,
  u: Unit,
  t: Target | Point,
  limit: number,
  pierce = false,
) => query<AttackRoute[]>(s, 'routes', entity(s, u), aim(s, t), limit, pierce);
export function createAttackQuery(s: GamePosition) {
  const routes = (u: Unit, t: Target, limit: number, pierce = false) =>
    attackRoutes(s, u, t, limit, pierce);
  return {
    routes,
    directions: (u: Unit, t: Target, limit: number, pierce = false) =>
      routes(u, t, limit, pierce).map((v) => v.direction),
    path: (u: Unit, t: Target, limit: number, direction?: AttackDirection, pierce = false) =>
      attackPath(s, u, t, limit, direction, pierce),
  };
}
export function createPointAttackQuery(s: GamePosition, u: Unit, limit: number) {
  const field = query<boolean[]>(s, 'pointField', entity(s, u), limit);
  return { has: (p: Point) => inside(p) && field[index(p)] };
}
export const directionSensitive = (u: Unit, t: Target) => call<boolean>('sensitive', u, t);
export const expansionAnchors = (s: GamePosition, u: Unit) =>
  query<Point[]>(s, 'expand', entity(s, u));
export const validAttackRoute = (s: GamePosition, u: Unit, path: Point[], limit: number) =>
  query<boolean>(s, 'validPath', entity(s, u), path, limit);
export function piercingTargets(s: GamePosition, u: Unit, path: Point[]) {
  return query<[string, Point[]][]>(s, 'hits', entity(s, u), path).map(([id, path]) => ({
    target: targetById(s, id)!,
    path,
  }));
}
