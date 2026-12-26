import type { Command, GamePosition } from '../../engine/types';
import type { Node } from './turn-tree';

/** 每层将每个已有场景推进一整轮，再引入一对新场景。 */
export function* schedule(layers: number) {
  for (let layer = 0; layer < layers; layer++)
    for (let sample = 0; sample < 2 * (layer + 1); sample++)
      yield { sample, depth: layer - Math.floor(sample / 2) };
}

export interface Trajectory {
  state: GamePosition;
  value: number;
  score: number;
}

/** 从己方再次取得行动权的位置比较，只加入更远一轮的增量。终局直接取胜负。 */
export function advance(
  state: GamePosition,
  value: number,
  old: Trajectory | undefined,
  depth: number,
): Trajectory {
  const score = old && !state.winner ? old.score + 0.65 ** depth * (value - old.value) : value;
  return { state, value, score };
}

/** 同一场景下相减可抵消共同抽牌造成的波动。相对当前首选的收益扣除一个标准误。 */
export function pairedValue(lines: Trajectory[], reference: Trajectory[]) {
  const n = lines.length;
  const mean = (xs: Trajectory[]) => xs.reduce((s, x) => s + x.score, 0) / n;
  const value = mean(lines);
  if (n === 1) return value;
  const gain = value - mean(reference);
  const sum = lines.reduce((s, line, i) => s + (line.score - reference[i].score - gain) ** 2, 0);
  return value - Math.sqrt(sum / (n * (n - 1)));
}

/** 单个随机样本的胜负不能像已证实的必胜一样压倒其余全部场景。 */
export const rolloutValue = (score: number) =>
  Math.abs(score) >= 90000 ? Math.sign(score) * 3200 : score / (1 + Math.abs(score) / 1800);

// 两个计划可能只调换了集火次序。先给未覆盖的行动目标留席，再按原分数补齐。
export function differentPlans(choices: Node[], count: number): Node[] {
  const goal = (c: Command) => `${c.type}:${c.targetId ?? c.unitId ?? c.cardId ?? ''}`;
  const seen = new Set<string>();
  const plans: Node[] = [];
  for (const node of choices) {
    if (plans.length === count || choices[0].score - node.score > 100) break;
    if (seen.has(goal(node.path[0].command))) continue;
    plans.push(node);
    for (const { command } of node.path) seen.add(goal(command));
  }
  for (const node of choices) {
    if (plans.length === count) break;
    if (!plans.includes(node)) plans.push(node);
  }
  return plans;
}
