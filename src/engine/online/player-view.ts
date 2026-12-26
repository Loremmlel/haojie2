import { call, query, RuleError } from '../wasm';
import type { GamePosition, GameState, Player, ShrineDraft } from '../types';

/** 规则变化时更新版本；宿主还必须让两端构建固定在同一源码提交。 */
export const HAOJIE_RULESET = '3.0-feedback5-live-deployment' as const;
export const PLAYER_VIEW_VERSION = 1 as const;
export interface PlayerView {
  viewVersion: typeof PLAYER_VIEW_VERSION;
  ruleset: typeof HAOJIE_RULESET;
  viewer: Player;
  state: GamePosition;
}
export function visibleShrineDraft(d: ShrineDraft, viewer: Player): ShrineDraft {
  return call('draft', d, viewer);
}
function project<T>(s: GamePosition, viewer: Player, display: boolean): T {
  if (viewer !== 1 && viewer !== 2) throw new RuleError('玩家视图需要有效席位。');
  try {
    return query(s, 'observe', viewer, display);
  } catch (error) {
    if (!(error instanceof RuleError)) throw error;
    return call('project', s, viewer, display);
  }
}
export function publicPosition(
  s: Readonly<GamePosition>,
  viewer: Player,
): Omit<GamePosition, 'log' | 'events'> {
  return project(s, viewer, false);
}
export function getPlayerView(s: GameState, viewer: Player): PlayerView {
  return {
    viewVersion: PLAYER_VIEW_VERSION,
    ruleset: HAOJIE_RULESET,
    viewer,
    state: project(s, viewer, true),
  };
}
