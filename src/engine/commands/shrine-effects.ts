import { query } from '../wasm';
import type { GamePosition, Unit } from '../types';
export const canRestoreClock = (s: GamePosition, u: Unit) => query<boolean>(s, 'clock', u.id);
