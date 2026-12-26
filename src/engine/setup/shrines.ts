import { query } from '../wasm';
import type { GamePosition, Player, Source } from '../types';
export const damageBonus = (s: GamePosition, source: Source) => query<number>(s, 'bonus', source);
export const healingBlocked = (s: GamePosition, p: Player) =>
  query<boolean>(s, 'healingBlocked', p);
