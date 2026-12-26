import { RuleError, query, call, entity } from '../wasm';
import type {
  GamePosition,
  Unit,
  Stats,
  Kind,
  Point,
  Player,
  Target,
  DeathRecord,
  Effect,
} from '../types';
import { attackRoutes, directionSensitive, type AttackRoute } from './geometry';
import { piercing } from './traits';
export { RuleError };
export function ensure(value: unknown, message: string): asserts value {
  if (!value) throw new RuleError(message);
}
export const faction = (p: Player) => (p === 1 ? '苍穹方' : '赤焰方');
export const now = (s: GamePosition, u: Unit) => s.ply + u.offset;

export const canReviveRecord = (s: GamePosition, d: DeathRecord, p: Player) =>
  query<boolean>(s, 'revive', d, p);
export const effectClock = (s: GamePosition, e: Effect, u?: Unit) =>
  e.global || !u ? s.ply : now(s, u);
export const activeEffect = (s: GamePosition, e: Effect, u?: Unit) =>
  e.from <= effectClock(s, e, u) && e.until > effectClock(s, e, u);
export const has = (s: GamePosition, u: Unit, type: Effect['type']) =>
  u.effects.some((e) => e.type === type && activeEffect(s, e, u));
export const age = (s: GamePosition, u: Unit) => s.turns[u.owner] + u.offset / 2 - u.born;

export const template = (k: Kind, p: Player, born: number, at: Point, id = 'preview') =>
  call<Unit>('template', k, p, born, { x: at.x, y: at.y }, id);
export const canCounterSpell = (s: GamePosition, u: Unit) =>
  query<boolean>(s, 'counter', entity(s, u));
export const counterChance = (u: Unit) => call<number>('counterChance', u);
export const attackAuraSources = (s: GamePosition, u: Unit) =>
  query<string[]>(s, 'sages', entity(s, u)).map((id) => s.units.find((v) => v.id === id)!);
export const getStats = (s: GamePosition, u: Unit) => query<Stats>(s, 'stats', entity(s, u));
export function resetUnit(s: GamePosition, u: Unit) {
  Object.assign(u, call<Unit>('reset', u, s.ply));
}
export function selectableAttackRoutes(s: GamePosition, u: Unit, t: Target): AttackRoute[] {
  if (!directionSensitive(u, t)) return [];
  return attackRoutes(s, u, t, getStats(s, u).range, piercing(u));
}
export const asTarget = (u: Unit): Target => ({
  id: u.id,
  owner: u.owner,
  x: u.x,
  y: u.y,
  unit: u,
});
