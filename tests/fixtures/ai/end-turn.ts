import { applyCommand } from '../../../src/engine';
import type { Observation } from '../../../src/ai/types';
import { fixture } from '../game';
import position from './end-turn-20260915.json';

export const endTurnPosition = position as Observation;

/** 录像仅保留观察。浏览器和 Arena 从独立测试局继续，不把观察当成历史裁判状态。 */
export const beforeDeploy = () => ({ ...fixture(), ...structuredClone(endTurnPosition) });
export const beforeEnd = () =>
  applyCommand(beforeDeploy(), {
    type: 'deploy',
    cardId: 'c424',
    charge: false,
    x: 5,
    y: 12,
  });
