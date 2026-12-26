'use client';
import { GameSurface } from './GameSurface';
import type { HaojieGameProps } from './game/interaction/types';
import { useGameController } from './game/interaction/useGameController';
import { DEFAULT_STORAGE_KEY } from './session/storage';
export type { HaojieGameProps } from './game/interaction/types';

function LocalMatch(props: HaojieGameProps) {
  const game = useGameController(props);
  return <GameSurface game={game} local={game} />;
}

/** 存储键标识本地会话，切换后重新读取对应存档，旧会话不能写入新键。 */
export function HaojieGame({ storageKey = DEFAULT_STORAGE_KEY, ...props }: HaojieGameProps) {
  return <LocalMatch key={storageKey ?? ''} {...props} storageKey={storageKey} />;
}
