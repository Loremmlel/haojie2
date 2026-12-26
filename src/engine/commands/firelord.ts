import { query, entity } from '../wasm';
import { targetById } from '../core/geometry';
import type { GamePosition, Unit, Point } from '../types';
export function firelordStrike(s: GamePosition, u: Unit) {
  const row = query<{
    target: string;
    impact: Point;
    primary: string[];
    splash: string[];
    area: Point[];
  } | null>(s, 'fire', entity(s, u));
  if (!row) return null;
  const get = (id: string) => targetById(s, id)!;
  return {
    ...row,
    target: get(row.target),
    primary: row.primary.map(get),
    splash: row.splash.map(get),
  };
}
