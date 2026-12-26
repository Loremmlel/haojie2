import type { GamePosition, Player } from '../../engine/types';
import type { Outcome } from '../simulation/simulate';
import type { PlanStep } from '../types';
import { decisionOwner } from '../observation';

export interface Node {
  outcomes: Outcome[];
  score: number;
  path: PlanStep[];
  root: string;
  expandable: boolean;
  sampled?: boolean;
  replyTested?: boolean;
  endTested?: boolean;
}

interface Branch {
  score: number;
  visits: number;
  closed: boolean;
  won: boolean;
  child?: Choice;
}

interface Action {
  node: Node;
  branches: Branch[];
  visits: number;
  score: number;
  won: boolean;
}

interface Choice {
  actions: Action[];
  visits: number;
  sign: number;
  best: Action;
  closed: boolean;
  rush?: Action;
}

/** 每名攻击者只取一次已模拟的最低伤害。合计可斩杀时优先验证，实际胜负仍逐分支回传。 */
function directFinish(state: GamePosition, actions: Action[], side: Player) {
  if (state.active !== side || state.pending.length) return;
  const enemy = side === 1 ? 2 : 1;
  const hp = state.bases[enemy];
  const hits = new Map<string, number>();
  let first: Action | undefined;
  let total = 0;
  for (const a of actions) {
    const { path, sampled, outcomes } = a.node;
    const c = path.at(-1)!.command;
    if (
      sampled ||
      path.length !== actions[0].node.path.length ||
      c.type !== 'attack' ||
      !c.unitId ||
      c.targetId !== `base-${enemy}` ||
      a.branches.some((b) => b.closed && !b.won)
    )
      continue;
    const damage = Math.min(...outcomes.map((o) => hp - o.state.bases[enemy]));
    const previous = hits.get(c.unitId) ?? 0;
    if (damage <= previous) continue;
    first ??= a;
    hits.set(c.unitId, damage);
    total += damage - previous;
    if (total >= hp) return first;
  }
}

/** 保留已展开的分支，每次沿一条路径追算若干决策点，再向上回传期望值。 */
export function* searchTurn(
  roots: Node[],
  initial: GamePosition,
  side: Player,
  limits: {
    depth: number;
    stopped: () => boolean;
    value: (state: GamePosition) => number;
    key: (state: GamePosition) => string;
    expand: (state: GamePosition, path: PlanStep[]) => Generator<void, Node[]>;
  },
) {
  const stats = { treeExpansions: 0, chanceExpansions: 0, opposingExpansions: 0 };

  function update(t: Choice) {
    t.closed = true;
    t.best = t.actions[0];
    for (const a of t.actions) {
      if (a.branches.some((b) => !b.closed)) t.closed = false;
      if (t.sign === 1 && a.won) {
        t.best = a;
        t.closed = true;
        return;
      }
      if (t.sign * (a.score - t.best.score) > 0) t.best = a;
    }
  }

  function make(state: GamePosition, nodes: Node[]): Choice {
    const seen = new Set<string>();
    const actions: Action[] = [];
    for (const node of nodes) {
      if (!node.sampled && node.outcomes.length === 1) {
        const key = limits.key(node.outcomes[0].state);
        if (seen.has(key)) continue;
        seen.add(key);
      }
      const penalty = node.path.filter((p) => p.command.type === 'move').length * 0.2;
      const branches = node.outcomes.map(({ state: s }) => ({
        score: limits.value(s) - penalty,
        visits: 0,
        closed:
          !!s.winner ||
          !!node.sampled ||
          node.path.length >= limits.depth ||
          s.ply !== initial.ply ||
          s.phase !== 'play',
        won: !node.sampled && s.winner === side,
      }));
      actions.push({
        node,
        branches,
        score: node.score,
        visits: 0,
        won: branches.every((b) => b.won),
      });
    }
    const tree = {
      actions,
      visits: 0,
      sign: decisionOwner(state) === side ? 1 : -1,
      best: actions[0],
      closed: false,
      rush: directFinish(state, actions, side),
    };
    update(tree);
    return tree;
  }

  function* visit(tree: Choice, target: number): Generator<void> {
    const { sign, actions } = tree;
    let prior = -Infinity;
    for (const a of actions) prior = Math.max(prior, sign * a.node.score);
    // 限制不同深度之间的暂时分差。未探查过的行动会随着总访问数增长获得机会。
    let selected: Action | undefined,
      priority = -Infinity;
    const exploration = 48 * Math.sqrt(++tree.visits);
    for (const a of actions) {
      if (a.branches.every((b) => b.closed)) continue;
      const start = sign * a.node.score;
      const gain = Math.max(-120, Math.min(120, sign * a.score - start));
      const rank = start + gain * 0.5 + exploration / ((1 + a.visits) * (1 + (prior - start) / 32));
      if (rank > priority) {
        selected = a;
        priority = rank;
      }
    }
    const a = tree.rush ?? selected!;
    a.visits++;
    // 按分支概率分配工作，评分始终使用原概率，不用访问次数代替概率。
    let index = 0,
      weight = -1;
    for (const [i, b] of a.branches.entries()) {
      const share = a.node.outcomes[i].weight / (1 + b.visits);
      if (!b.closed && share > weight) {
        weight = share;
        index = i;
      }
    }
    const b = a.branches[index];
    b.visits++;
    if (b.child) yield* visit(b.child, target);
    else {
      const state = a.node.outcomes[index].state;
      const children = yield* limits.expand(state, a.node.path);
      stats.treeExpansions++;
      if (a.branches.length > 1) stats.chanceExpansions++;
      if (decisionOwner(state) !== side) stats.opposingExpansions++;
      if (children.length) {
        b.child = make(state, children);
        // 展开一条短线再回传，避免只试到第一步部署，看不到下一次集火。
        if (!b.child.closed && stats.treeExpansions < target && !limits.stopped())
          yield* visit(b.child, target);
      }
    }
    b.closed = b.child?.closed ?? true;
    if (b.child) {
      b.score = b.child.best.score;
      // 对手候选有裁剪，不能拿对手的一条应手证明我方必胜。
      b.won = b.child.sign === 1 && b.child.best.won;
    }
    a.won = a.branches.every((o) => o.won);
    // 任一分支接不上直攻就恢复通用搜索，保留已算过的结果。
    if (!b.won && !b.child?.rush) tree.rush = undefined;
    const mean = a.branches.reduce((sum, o, i) => sum + a.node.outcomes[i].weight * o.score, 0);
    a.score =
      mean -
      0.06 *
        a.branches.reduce(
          (sum, o, i) => sum + a.node.outcomes[i].weight * Math.max(0, mean - o.score),
          0,
        );
    update(tree);
  }

  const root = make(initial, roots);
  while (!root.closed && !limits.stopped()) yield* visit(root, stats.treeExpansions + 5);
  const won = root.best.won;
  const plans = new Map<string, Node>();
  for (const action of won ? [root.best] : root.actions) {
    let a = action;
    // 只缓存确定且仍归己方决策的前缀。随机和对手反应后的分支仅参与估值。
    while (a.branches.length === 1 && a.branches[0].child?.sign === 1) {
      const next = a.branches[0].child.best;
      if (!next.won && next.score <= a.node.score + 0.01) break;
      a = next;
    }
    const old = plans.get(action.node.root);
    if (!old || action.score > old.score)
      plans.set(action.node.root, { ...a.node, score: action.score });
  }
  return { plans: [...plans.values()], stats: { ...stats, provenWin: won } };
}
