import { query, entity } from '../wasm';
import type { GamePosition, Target, Unit } from '../types';
export const wardCovers = (s: GamePosition, tower: Unit, t: Target) =>
  query<boolean>(s, 'ward', entity(s, tower), t);
export function normalizeLegacyGuards(s: GamePosition) {
  if (!s.units.some((u) => u.guardUsed && !u.guardSourceIds)) return;
  const ids = query<(string[] | null)[]>(s, 'legacyGuards');
  ids.forEach((row, i) => {
    if (row) s.units[i].guardSourceIds = row;
  });
}
export function guardProtections(s: GamePosition, u: Unit) {
  return query<[string, boolean][]>(s, 'guard', entity(s, u)).map(([id, used]) => ({
    source: s.units.find((v) => v.id === id)!,
    used,
  }));
}
export function availableGuardians(s: GamePosition, u: Unit): Unit[] {
  return guardProtections(s, u)
    .filter((p) => !p.used)
    .map((p) => p.source);
}
