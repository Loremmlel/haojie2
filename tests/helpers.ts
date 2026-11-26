import assert from 'node:assert/strict';
import { applyCommand, definition, isStored, type GameState, type Unit } from '../src/engine';
export { fixture, add, card, seedFor } from './fixtures/game';
export function unit(s: GameState, id: string) {
  const u = s.units.find((u) => u.id === id);
  assert.ok(u, `unit ${id} must be alive`);
  return u;
}
export function pass(s: GameState): GameState {
  const n = structuredClone(s);
  n.phase = 'play';
  n.summonSlots = 0;
  n.hands[n.active] = n.hands[n.active].filter((c) => isStored(definition(c.kind)));
  return applyCommand(n, { type: 'end' });
}
export function round(s: GameState): GameState {
  const n = pass(pass(s));
  n.phase = 'play';
  n.summonSlots = 0;
  return n;
}
export const strike = (s: GameState, u: Unit, v: Unit) =>
  applyCommand(s, { type: 'attack', unitId: u.id, targetId: v.id });
