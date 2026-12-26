import { query } from '../wasm';
import type { GamePosition, Point, Reaction } from '../types';
export const hutSpawnPoints = (s: GamePosition, r: Reaction) => query<Point[]>(s, 'hut', r);
export const hitPullDestination = (s: GamePosition, r: Reaction) =>
  query<Point | null>(s, 'pull', r);
export const canSkipReaction = (s: GamePosition) => query<boolean>(s, 'canSkip');
