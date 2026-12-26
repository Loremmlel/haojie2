import type { Command, GamePosition, GameState, Point } from '../types';
import { query, commit, RuleError } from '../wasm';
import type { RandomSource } from '../core/random';
import { ensure } from '../core/state';
import demo from '../library/demo.json';
import { createAttackQuery } from '../core/geometry';

export function createGame(seed = 20260907, mode: 'classic' | 'shrine' = 'classic'): GameState {
  ensure(Number.isSafeInteger(seed), '种子须为整数。');
  return commit(null, 'open', [seed >>> 0, mode]);
}
export function hasRandomState(s: GamePosition): s is GameState {
  return 'seed' in s && typeof s.seed === 'number' && 'rng' in s && typeof s.rng === 'number';
}
export function applyCommand(previous: GameState, c: Command, roll?: RandomSource): GameState {
  ensure(hasRandomState(previous), '权威结算需要完整随机状态；玩家视图不能代替GameState。');
  return commit(previous, 'apply', [c, !!roll], roll);
}
export const applyRuntimeCommand = applyCommand;
export function applySimulationCommand(
  previous: GamePosition,
  c: Command,
  roll: RandomSource,
): GamePosition {
  ensure(!('seed' in previous || 'rng' in previous), '模拟局面禁止携带裁判随机状态。');
  ensure(typeof roll === 'function', '模拟结算需要显式随机源。');
  return commit(previous, 'simulate', [c, true], roll);
}
export type CommandInspection =
  | { status: 'available' | 'uncertain' }
  | { status: 'invalid'; message: string };
export function inspectCommand(s: GamePosition, c: Command): CommandInspection {
  try {
    return query(s, 'inspect', c);
  } catch (e) {
    if (e instanceof RuleError) return { status: 'invalid', message: e.message };
    throw e;
  }
}
export function createCommandInspector(
  s: GamePosition,
  _attributes?: typeof import('../core/state').getStats,
) {
  return Object.assign((c: Command) => inspectCommand(s, c), {
    attacks: createAttackQuery(s),
    many: (commands: Command[]) => query<CommandInspection[]>(s, 'inspectMany', commands),
    points: (c: Command) =>
      query<{ point: Point; inspection: CommandInspection }[] | null>(s, 'points', c) ?? undefined,
  });
}
export function queryCommandError(s: GamePosition, c: Command): string | null {
  if (hasRandomState(s)) return commandError(s, c);
  const result = inspectCommand(s, c);
  return result.status === 'invalid' ? result.message : null;
}
export const canAttemptCommand = (s: GamePosition, c: Command) => queryCommandError(s, c) === null;
export function commandError(s: GameState, c: Command): string | null {
  try {
    return query(s, 'error', c);
  } catch (e) {
    if (e instanceof RuleError) return e.message;
    throw e;
  }
}
export const isLegal = (s: GameState, c: Command) => commandError(s, c) === null;
export const createDemoGame = () => structuredClone(demo) as GameState;
