import { call, query, entity } from '../wasm';
import { SUMMON_POOL, ULTIMATE_POOL } from '../catalog';
import type { Card, Command, GamePosition, Kind, Player, Unit } from '../types';
type Pool = 'normal' | 'ultimate';
export const summonPool = (card: Card) => call<Pool | null>('pool', card) ?? undefined;
export const canRerollWith = (s: GamePosition, u: Unit) =>
  query<boolean>(s, 'canReroll', entity(s, u));
export const rerollCommands = (s: GamePosition, card: Card) => query<Command[]>(s, 'reroll', card);
export function summonRerolls(s: GamePosition) {
  const groups = new Set<string>();
  return s.hands[s.active].flatMap((card) => {
    if (card.group && groups.has(card.group)) return [];
    if (card.group) groups.add(card.group);
    const commands = rerollCommands(s, card);
    return commands.length ? [{ card, commands, pool: summonPool(card)! }] : [];
  });
}

export const commandSummonPool = (s: GamePosition, c: Command) =>
  query<Pool | null>(s, 'commandPool', c) ?? undefined;
export const selectableSummons = (ultimate: boolean): Kind[] => [
  ...(ultimate ? ULTIMATE_POOL : SUMMON_POOL),
];
export const canChooseSummon = (s: GamePosition, p: Player = s.active) =>
  query<boolean>(s, 'choose', p);
