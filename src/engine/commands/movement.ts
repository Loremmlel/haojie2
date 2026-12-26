import { query, entity } from '../wasm';
import type { GamePosition, Unit, Point } from '../types';
export const emptyFor = (s: GamePosition, u: Unit, p: Point = u) =>
  query<boolean>(s, 'empty', entity(s, u), { x: p.x, y: p.y });
export function transitUnit(s: GamePosition) {
  const id = query<string | null>(s, 'transit');
  return s.units.find((u) => u.id === id);
}
