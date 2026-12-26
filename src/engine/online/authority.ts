import { commit, query } from '../wasm';
import { parseCommand } from '../commands/protocol';
import type { Command, GamePosition, GameState, Player } from '../types';
export function applyPlayerCommand(previous: GameState, actor: Player, input: unknown): GameState {
  return commit(previous, 'player', [parseCommand(input), actor]);
}
export function canRebasePlayerCommand(s: GamePosition, actor: Player, c: Command): boolean {
  return query(s, 'rebase', actor, c);
}
