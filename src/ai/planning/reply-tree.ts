import type { Command } from '../../engine/types';
import type { Node } from './turn-tree';

/** 开环蒙特卡洛树。边代表一回合的选招策略，实际命令仍根据该步公开局面产生。 */
type Arm = { visits: number; sum: number };
const arm = (): Arm => ({ visits: 0, sum: 0 });

// 两种策略分别是常规交换和优先直攻。先各试一次，再按 UCT 把样本给更有威胁的路线。
function select(arms: Arm[], sign: number): number {
  if (!arms[0].visits) return 0;
  if (!arms[1].visits) return 1;
  const log = Math.log(arms[0].visits + arms[1].visits);
  const ucb = (a: Arm) => sign * (a.sum / a.visits) + 180 * Math.sqrt(log / a.visits);
  return ucb(arms[1]) > ucb(arms[0]) ? 1 : 0;
}

export class ReplyTree {
  private readonly replies = [arm(), arm()];
  private readonly counters = [
    [arm(), arm()],
    [arm(), arm()],
  ];

  select() {
    const reply = select(this.replies, -1);
    return { reply, counter: select(this.counters[reply], 1) };
  }

  update(score: number) {
    const { reply, counter } = this.select();
    for (const a of [this.replies[reply], this.counters[reply][counter]]) {
      a.visits++;
      a.sum += score;
    }
  }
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
