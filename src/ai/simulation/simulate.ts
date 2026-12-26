import { borrowPosition } from '../../engine/wasm';
import { applyCommand, applySimulationCommand, hasRandomState } from '../../engine/commands/game';
import type { RandomSource } from '../../engine/core/random';
import { RuleError } from '../../engine/core/state';
import type { Command, GamePosition } from '../../engine/types';
import { structuredKey, structuredSeed } from './structured-key';
import { positionKey } from '../observation';
export interface Outcome<S extends GamePosition = GamePosition> {
  state: S;
  weight: number;
}
export interface Distribution<S extends GamePosition = GamePosition> {
  outcomes: Outcome<S>[];
  sampled: boolean;
  attempts: number;
}
type Apply<S extends GamePosition> = (s: S, c: Command, roll: RandomSource) => S;
class Chance extends Error {
  constructor(readonly cuts: readonly number[]) {
    super('chance');
  }
}
/** 小概率树精确枚举，树过大时使用分层独立样本。搜索路径停在概率边界，不选择最幸运的子分支继续。 */
export function distribution<S extends GamePosition>(
  s: S,
  c: Command,
  limit?: number,
  samples?: number,
  salt?: number,
  sampleKey?: string,
  keyOf?: typeof positionKey,
  apply?: Apply<S>,
): Distribution<S>;
export function distribution(
  s: GamePosition,
  c: Command,
  limit = 12,
  samples = 3,
  salt = 0,
  sampleKey?: string,
  keyOf: typeof positionKey = positionKey,
  apply?: Apply<GamePosition>,
): Distribution {
  let attempts = 0;
  const run = (tape: readonly number[], fallback?: (cuts: readonly number[]) => number) => {
    let i = 0;
    attempts++;
    const roll: RandomSource = (cuts) => {
      // 概率带只存实际分叉。必定暴击仍会掷骰，但不能取走下一处免疫的分支值。
      if (i < tape.length && cuts.some((cut) => cut > 0 && cut < 1)) return tape[i++];
      if (fallback) return fallback(cuts);
      const unique = [...new Set(cuts)].sort((a, b) => a - b);
      if (unique.length === 2) return (unique[0] + unique[1]) / 2;
      throw new Chance(unique);
    };
    // 外部完整快照沿用独立输出，搜索和解码只从公开局面分支。两条路径都必须传入概率带。
    const result = apply
      ? apply(s, c, roll)
      : hasRandomState(s)
        ? applyCommand(s, c, roll)
        : applySimulationCommand(s, c, roll);
    if (hasRandomState(result)) {
      result.log = [];
      result.events = [];
      return result;
    }
    return borrowPosition(result);
  };
  const queue = [{ tape: [] as number[], weight: 1 }],
    outcomes: Outcome[] = [];
  let sampled = false;
  try {
    while (queue.length) {
      const branch = queue.shift()!;
      try {
        outcomes.push({ state: run(branch.tape), weight: branch.weight });
      } catch (e) {
        if (!(e instanceof Chance)) throw e;
        const branches = e.cuts.length - 1;
        if (
          (branches > 4 && !(c.type === 'summon' && limit >= 40 && branch.tape.length === 0)) ||
          queue.length + outcomes.length + branches > limit ||
          branch.tape.length >= 6
        ) {
          sampled = true;
          break;
        }
        for (let i = 1; i < e.cuts.length; i++) {
          queue.push({
            tape: [...branch.tape, (e.cuts[i - 1] + e.cuts[i]) / 2],
            weight: branch.weight * (e.cuts[i] - e.cuts[i - 1]),
          });
        }
      }
    }
    if (sampled) {
      outcomes.length = 0;
      const seed = structuredSeed(sampleKey ?? [keyOf(s), structuredKey(c), salt]);
      for (let lane = 0; lane < samples; lane++) {
        let index = 0;
        outcomes.push({
          state: run([], () => {
            // 使用共用的独立分层样本；不读取 state.rng，不以未来随机结果为条件。
            const jitter = (structuredSeed([seed, index++, lane]) + 0.5) / 4294967296;
            return index === 1 ? (lane + jitter) / samples : jitter;
          }),
          weight: 1 / samples,
        });
      }
    }
    const grouped = new Map<string, Outcome>();
    for (const out of outcomes) {
      const k = keyOf(out.state),
        old = grouped.get(k);
      if (old) old.weight += out.weight;
      else grouped.set(k, out);
    }
    return { outcomes: [...grouped.values()], sampled, attempts };
  } catch (e) {
    if (e instanceof RuleError) return { outcomes: [], sampled, attempts };
    throw e;
  }
}
