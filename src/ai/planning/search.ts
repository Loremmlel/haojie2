import { draftDecision } from './shrines';
import { searchTurn, type Node } from './turn-tree';
import { differentPlans, ReplyTree, rolloutValue } from './reply-tree';
import { basePoint, deploymentRows, distance, other } from '../../engine/core/geometry';
import { applyRuntimeCommand, inspectCommand } from '../../engine/commands/game';
import { importRuntimePosition } from '../../engine/runtime/position';
import type { Command, GameState, Player, Point } from '../../engine/types';
import {
  iterateCandidateGroups,
  attackCandidates,
  deploymentCandidates,
  commandPriority,
  type CandidateGroup,
} from './candidates';
import { DIFFICULTIES } from '../difficulty';
import { analyzePayload, attackPressure, baseThreat, incoming } from '../evaluation/threats';
import { siege } from '../evaluation/exchange';
import { actionWindow, statsFor } from '../evaluation/spatial';
import { allegiance, asTarget, template } from '../../engine/core/state';
import { evaluate, explainEvaluation, materialValue } from '../evaluation/evaluate';
import { decisionOwner, imagined } from '../observation';
import { structuredKey, structuredSeed } from '../simulation/structured-key';
import { createStateKeys } from '../simulation/state-key';
import { distribution as rawDistribution } from '../simulation/simulate';
import type { Outcome } from '../simulation/simulate';
import type { Decision, Difficulty, Observation, PlanStep, SearchLimits } from '../types';
interface Context {
  keys: ReturnType<typeof createStateKeys>;
  count: number;
  candidates: number;
  sampled: number;
  replies: number;
  depth: number;
  max: number;
  stopAt: number;
  deadline: number;
  side: Player;
  difficulty: Difficulty;
  cache: Map<string, number>;
  scenarioSeed: number;
  first?: Player;
}
// 候选之间共用随机场景以降低抽样噪声，绝不使用正式 PRNG。
function scenarioKey(
  ctx: Context,
  s: GameState,
  command: import('../../engine/types').Command,
  sample: number,
): string {
  const u = s.units.find((v) => v.id === command.unitId);
  return structuredKey([
    ctx.scenarioSeed,
    sample,
    s.ply,
    s.summonSlots,
    command.type,
    command.unitId,
    command.cardId,
    u?.shots,
    u?.moves,
    u?.operations,
    u?.freeUsed,
    ...(u?.rerollUsedPly === undefined ? [] : [u.rerollUsedPly]),
  ]);
}
const time = () => (typeof performance === 'undefined' ? Date.now() : performance.now());
function stopped(ctx: Context): boolean {
  return ctx.count >= ctx.stopAt || time() >= ctx.deadline;
}
function value(ctx: Context, s: GameState): number {
  const position = ctx.keys.positionKey(s);
  const key = ctx.first ? ctx.first + position : position;
  let v = ctx.cache.get(key);
  if (v === undefined) {
    v = evaluate(s, ctx.side, ctx.first);
    if (ctx.cache.size > 3000) ctx.cache.clear();
    ctx.cache.set(key, v);
  }
  return v;
}
function expectation(ctx: Context, out: Outcome[]): number {
  const scores = out.map((o) => value(ctx, o.state));
  const mean = out.reduce((v, o, i) => v + o.weight * scores[i], 0);
  // 小幅惩罚下行风险，但不替代随机结果的期望值。
  const risk = DIFFICULTIES[ctx.difficulty].replyRoots ? 0.06 : 0;
  return mean - risk * out.reduce((v, o, i) => v + o.weight * Math.max(0, mean - scores[i]), 0);
}
/** 多张手牌连放时，威胁图按每次落子更新。保留挡线选项，并提前考虑能活到行动的落点。 */
function coverDeployment(s: GameState, commands: Command[], lean: boolean) {
  const first = commands[0];
  if (first?.type !== 'deploy' || first.charge || commands.length < 2) return;
  const card = s.hands[s.active].find((c) => c.id === first.cardId);
  if (!card || card.kind === 'u1') return;
  const u = template(card.kind, s.active, s.turns[s.active], { x: first.x!, y: first.y! });
  // 对方看得到延迟法术。推演时也要让它避开处决和策反，避免高估空场施法。
  const carriers = s.units.filter(
    (v) =>
      v.owner !== s.active && v.effects.some((e) => e.type === 'execute' || e.type === 'convert'),
  );
  const safe = (c: Command) => {
    const defender = { ...u, x: c.x!, y: c.y! };
    if (incoming(s, defender) >= defender.hp) return false;
    if (!carriers.length) return true;
    const view = { ...s, units: [...s.units, defender] };
    return !carriers.some((v) =>
      v.effects.some(
        (e) =>
          (e.type === 'execute' || e.type === 'convert') &&
          analyzePayload(view, v, e.type, (target) => Number(target.id === defender.id)).value > 0,
      ),
    );
  };
  if (!safe(first)) {
    const slot = baseThreat(s, s.active) >= s.bases[s.active] ? 1 : 0;
    const index = commands.findIndex((c, i) => i > 0 && safe(c));
    if (index > slot) commands.splice(slot, 0, ...commands.splice(index, 1));
  }
  // 保留原本的首选，在第二个名额中比较能活到下回合、又能还击进攻者的落点。
  if (lean || commands.length < 3) return;
  const foe = other(s.active),
    view = actionWindow(s, foe);
  const home = { id: `base-${s.active}`, owner: s.active, ...basePoint(s.active) };
  let raid: { id: string; at: Point; score: number } | undefined;
  for (const v of view.units) {
    if (allegiance(view, v) !== foe) continue;
    const risk = siege(view, v, home, attackPressure(view, v, home));
    if (risk && (!raid || risk.score > raid.score)) raid = { id: v.id, ...risk };
  }
  if (!raid) return;
  const { id, at } = raid;
  const counter = actionWindow(s, s.active, true);
  const victim = counter.units.find((v) => v.id === id);
  if (!victim) return;
  const target = asTarget({ ...victim, x: at.x, y: at.y });
  // 若对方还需移动，可先占住进攻落点，或者从安全位置瞄准该格。
  const index = commands.findIndex((c) => {
    const guard = { ...u, x: c.x!, y: c.y! };
    if (guard.x === at.x && guard.y === at.y) return safe(c);
    if (distance(guard, at) > statsFor(counter, guard).range + 2 * (guard.size + victim.size - 2))
      return false;
    return safe(c) && attackPressure(counter, guard, target, id) > 0;
  });
  if (index > 1) commands.splice(1, 0, ...commands.splice(index, 1));
}
/** 每次 yield 都是取消与协作调度边界；Worker 和主线程回退运行相同代码。 */
function* expand(
  ctx: Context,
  s: GameState,
  path: PlanStep[],
  level: Difficulty = ctx.difficulty,
  trial?: { sample: number; raid: boolean },
): Generator<void, Node[]> {
  const extreme = ctx.difficulty === 'extreme',
    lean = !!trial,
    salt = trial?.sample ?? 0,
    settings = DIFFICULTIES[level],
    result: Node[] = [],
    seen = new Set<string>();
  const work: (CandidateGroup & { index: number; accepted: number })[] = [];
  const base = trial?.raid && !s.pending.length ? `base-${other(s.active)}` : null;
  for (const group of iterateCandidateGroups(s, level, lean)) {
    // 根需要保底合法命令，内部节点若在生成候选时到点，直接保留上一次完整估值。
    if (extreme && (lean || path.length) && stopped(ctx)) return [];
    if (base && group.family.endsWith(':attack')) {
      // 射手已打过基地时必须保留其他选择，不能因直攻候选非法而丢掉剩余推演。
      const shot = group.commands.find(
        (c) => c.targetId === base && inspectCommand(s, c).status !== 'invalid',
      );
      if (shot) {
        work.length = 0;
        work.push({ family: group.family, commands: [shot], keep: 1, index: 0, accepted: 0 });
        break;
      }
    }
    let resolved: Command[] | undefined;
    work.push({
      family: group.family,
      priority: group.priority,
      get commands() {
        if (resolved) return resolved;
        resolved = group.commands;
        if (
          extreme &&
          lean &&
          s.mode !== 'shrine' &&
          (group.family === 'summon' || group.family === 'bonus-summon') &&
          resolved.some((c) => c.ultimate)
        )
          resolved = resolved.filter((c) => c.ultimate);
        if (extreme) coverDeployment(s, resolved, lean);
        return resolved;
      },
      keep:
        extreme && path.length && !group.family.endsWith(':move')
          ? 2
          : lean || path.length
            ? 1
            : group.keep,
      index: 0,
      accepted: 0,
    });
    yield;
  }
  // 回合推演使用窄策略，不在每条原子命令上重复完整根搜索。
  if (lean) {
    work.sort(
      (a, b) =>
        (b.priority ?? commandPriority(s, b.commands[0])) -
        (a.priority ?? commandPriority(s, a.commands[0])),
    );
    work.splice(extreme ? 5 : 3);
  } else if (extreme) work.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
  const localStart = ctx.count;
  const localLimit = lean
    ? Infinity
    : path.length
      ? extreme
        ? 36
        : 24
      : Math.max(40, Math.floor(ctx.max * 0.16));
  let live = work.length;
  while (live > 0) {
    const passStart = result.length;
    live = 0;
    for (const group of work) {
      if (group.accepted >= group.keep || group.index >= group.commands.length) continue;
      if (extreme && !result.length && (lean || path.length) && stopped(ctx)) return [];
      live++;
      if (
        (stopped(ctx) || ctx.count - localStart >= localLimit) &&
        result.length &&
        !(s.phase === 'summon' && group.family === 'summon' && group.accepted < group.keep)
      )
        return result;
      const command = group.commands[group.index++],
        key = structuredKey(command);
      if (seen.has(key)) continue;
      seen.add(key);
      const d = distribution(
        ctx,
        s,
        command,
        lean ? (extreme ? 6 : 2) : command.type === 'summon' ? 64 : settings.chanceLimit,
        lean ? 1 : settings.chanceSamples,
        salt,
        lean ? scenarioKey(ctx, s, command, salt) : undefined,
      );
      ctx.count += d.attempts;
      if (d.sampled) ctx.sampled++;
      if (d.outcomes.length) {
        ctx.candidates++;
        group.accepted++;
        if (!lean) ctx.depth = Math.max(ctx.depth, path.length + 1);
        const nextPath = [...path, { before: ctx.keys.fingerprint(s), command }];
        const only = d.outcomes.length === 1 ? d.outcomes[0].state : null;
        result.push({
          outcomes: d.outcomes,
          sampled: d.sampled,
          // 推演只有一个候选时，无须为选择它计算局面评价。到达回合边界后仍正式评分。
          score:
            lean && work.length === 1
              ? 0
              : expectation(ctx, d.outcomes) -
                nextPath.filter((p) => p.command.type === 'move').length * 0.2,
          path: nextPath,
          root: path.length ? structuredKey(path[0].command) : key,
          expandable:
            (!extreme || !d.sampled) &&
            !!only &&
            !only.winner &&
            only.active === s.active &&
            only.phase === s.phase &&
            decisionOwner(only) === decisionOwner(s),
        });
        if (extreme && !lean && provenWin(result.at(-1)!, decisionOwner(s))) return result;
      }
      yield;
    }
    if (!lean && !path.length && !stopped(ctx) && (!extreme || passStart === 0)) {
      result.push(...(yield* attackContinuations(ctx, result.slice(passStart), level)));
      result.push(...(yield* deploymentContinuations(ctx, s, result.slice(passStart))));
    }
  }
  return result;
}
/** 避免即时部署的物质收益挤掉“先移动开行、再落子”。只接续确定且无反应的移动，共用原预算；完整结果仍接受危险与对手回应评估。 */
function* deploymentContinuations(
  ctx: Context,
  before: GameState,
  roots: Node[],
): Generator<void, Node[]> {
  const added: Node[] = [];
  const rows = deploymentRows(before, before.active);
  for (const root of roots) {
    if (stopped(ctx)) break;
    if (
      root.path.at(-1)?.command.type !== 'move' ||
      !root.expandable ||
      root.sampled ||
      root.outcomes.length !== 1
    )
      continue;
    const state = root.outcomes[0].state;
    if (state.pending.length) continue;
    const gained = deploymentRows(state, state.active).filter((y) => !rows.includes(y));
    if (!gained.length) continue;
    for (const command of deploymentCandidates(state, gained).slice(0, 4)) {
      if (stopped(ctx)) break;
      const d = distribution(ctx, state, command, 1, 1);
      ctx.count += d.attempts;
      if (d.sampled) ctx.sampled++;
      if (d.outcomes.length) {
        ctx.candidates++;
        const next = d.outcomes.length === 1 ? d.outcomes[0].state : null;
        const path = [...root.path, { before: ctx.keys.fingerprint(state), command }];
        added.push({
          outcomes: d.outcomes,
          sampled: d.sampled,
          score: expectation(ctx, d.outcomes) - 0.2,
          root: root.root,
          path,
          expandable:
            (ctx.difficulty !== 'extreme' || !d.sampled) &&
            !!next &&
            !next.winner &&
            !next.pending.length &&
            next.active === state.active,
        });
        ctx.depth = Math.max(ctx.depth, path.length);
      }
      yield;
    }
  }
  return added;
}
/** 同时评估短小但完整的连射操作，避免因束深度到不了第六发而输给无收益移动。保留单发节点以允许穿插标记或治疗；遇未知随机或反应必须停止。 */
function* attackContinuations(
  ctx: Context,
  roots: Node[],
  level: Difficulty,
): Generator<void, Node[]> {
  const added: Node[] = [];
  for (const root of roots) {
    const first = root.path.at(-1)!.command;
    if (first.type !== 'attack' || !first.unitId || !root.expandable) continue;
    let current = root;
    for (let step = 0; step < 5 && !stopped(ctx); step++) {
      if (current.outcomes.length !== 1) break;
      const state = current.outcomes[0].state;
      if (state.pending.length || state.winner) break;
      let best: Node | undefined, focused: Node | undefined;
      const followups = attackCandidates(state, first.unitId);
      // 留下标记或耗尽攻击的射手可将同一目标交给友方；
      // 连招必须合法且确定，随机或反应边界仍会中断。
      if (state.units.some((u) => u.id === first.targetId) || first.targetId?.startsWith('base-'))
        for (const ally of state.units)
          if (ally.owner === state.active && ally.id !== first.unitId)
            followups.push(...attackCandidates(state, ally.id, first.targetId));
      const priorities = new Map(followups.map((c) => [c, commandPriority(state, c)]));
      followups.sort((a, b) => priorities.get(b)! - priorities.get(a)!);
      for (const command of followups.slice(
        0,
        level === 'hard' ? 6 : level === 'extreme' ? 2 : 3,
      )) {
        if (stopped(ctx)) break;
        const d = distribution(
          ctx,
          state,
          command,
          DIFFICULTIES[level].chanceLimit,
          DIFFICULTIES[level].chanceSamples,
        );
        ctx.count += d.attempts;
        if (d.sampled) ctx.sampled++;
        if (d.outcomes.length) {
          ctx.candidates++;
          const single = d.outcomes.length === 1 ? d.outcomes[0].state : null;
          const node: Node = {
            outcomes: d.outcomes,
            sampled: current.sampled || d.sampled,
            score: expectation(ctx, d.outcomes),
            root: root.root,
            path: [...current.path, { before: ctx.keys.fingerprint(state), command }],
            expandable:
              (level !== 'extreme' || !d.sampled) &&
              !!single &&
              !single.winner &&
              single.active === state.active &&
              decisionOwner(single) === decisionOwner(state),
          };
          ctx.depth = Math.max(ctx.depth, node.path.length);
          if (command.targetId === first.targetId && (!focused || node.score > focused.score))
            focused = node;
          if (!best || node.score > best.score) best = node;
        }
        yield;
      }
      best = focused ?? best;
      if (!best) break;
      current = best;
      if (best.score > root.score + 0.01) added.push(best);
      if (!best.expandable) break;
    }
  }
  return added;
}
function bestDiverse(ctx: Context, nodes: Node[], width: number, seen: Set<string>): Node[] {
  const chosen: Node[] = [],
    roots = new Map<string, number>();
  for (const node of [...nodes].sort((a, b) => b.score - a.score)) {
    if (!node.expandable) continue;
    const state = node.outcomes[0].state,
      key = ctx.keys.positionKey(state);
    if (seen.has(key) || (roots.get(node.root) ?? 0) >= Math.max(2, Math.ceil(width / 3))) continue;
    roots.set(node.root, (roots.get(node.root) ?? 0) + 1);
    seen.add(key);
    chosen.push(node);
    if (chosen.length === width) break;
  }
  return chosen;
}
function selectForOwner(nodes: Node[], ctx: Context, owner: Player): Node | undefined {
  return nodes.sort((a, b) => (owner === ctx.side ? b.score - a.score : a.score - b.score))[0];
}
/** 在预算内合法推演完整回合；对手反应按对抗处理，不能假定合作。概率节点只能在观察到该次样本结果后调整策略。 */
function* rollout(
  ctx: Context,
  initial: GameState,
  owner: Player,
  scenario: number,
  raid = false,
): Generator<void, GameState> {
  let state = initial;
  for (let i = 0; i < 100 && !state.winner; i++) {
    if (stopped(ctx)) break;
    if (state.active !== owner && !state.pending.length) break;
    const extreme = ctx.difficulty === 'extreme';
    if (extreme) ctx.first = other(owner);
    const mover = decisionOwner(state),
      nodes = yield* expand(ctx, state, [], extreme ? 'extreme' : 'easy', {
        sample: scenario,
        raid,
      });
    const choice = selectForOwner(nodes, ctx, mover);
    if (!choice) break;
    // 不按评分挑选推演样本，结果选择独立固定。
    let draw =
      (structuredSeed(scenarioKey(ctx, state, choice.path[0].command, scenario)) + 0.5) /
      4294967296;
    let selected = choice.outcomes.at(-1)!;
    for (const out of choice.outcomes) {
      draw -= out.weight;
      if (draw <= 0) {
        selected = out;
        break;
      }
    }
    state = selected.state;
  }
  return state;
}
function provenWin(node: Node, side: Player): boolean {
  return !node.sampled && node.outcomes.every((o) => o.state.winner === side);
}
/** 只比较已结算的回合结束局面；未决反应、未部署召唤和某条幸运分支都不算完整备选结果。 */
function* atTurnEnd(ctx: Context, s: GameState, node: Node): Generator<void, Node | null> {
  if (node.sampled) return null;
  const outcomes: Outcome[] = [];
  for (const out of node.outcomes) {
    if (out.state.winner) {
      outcomes.push(out);
      continue;
    }
    if (out.state.pending.length) return null;
    if (out.state.ply === s.ply + 1 && out.state.active !== s.active) {
      outcomes.push(out);
      continue;
    }
    if (out.state.ply !== s.ply || out.state.active !== s.active || stopped(ctx)) return null;
    const d = distribution(
      ctx,
      out.state,
      { type: 'end' },
      DIFFICULTIES[ctx.difficulty].chanceLimit,
    );
    ctx.count += d.attempts;
    if (d.sampled) ctx.sampled++;
    if (d.outcomes.length) ctx.candidates++;
    yield;
    if (
      d.sampled ||
      !d.outcomes.length ||
      d.outcomes.some(
        (o) =>
          !o.state.winner &&
          (o.state.pending.length || o.state.ply !== s.ply + 1 || o.state.active === s.active),
      )
    )
      return null;
    outcomes.push(...d.outcomes.map((o) => ({ ...o, weight: o.weight * out.weight })));
  }
  return {
    ...node,
    outcomes,
    score: expectation(ctx, outcomes),
    expandable: false,
    endTested: true,
  };
}
/** 结束前复查已探索的战术机会，不强迫移动。独立比较同一回合边界，不把分数混入对手回应表；只用有界精确分支，并共用原预算。 */
function* reconsiderEnd(
  ctx: Context,
  s: GameState,
  nodes: Node[],
): Generator<void, { choices: Node[]; checks: number }> {
  const end = nodes.find((n) => n.path.length === 1 && n.path[0].command.type === 'end');
  if (!end) return { choices: [], checks: 0 };
  const baseline = yield* atTurnEnd(ctx, s, end);
  if (!baseline) return { choices: [], checks: 0 };
  let best = baseline,
    checks = 0;
  const tactical = new Set<Command['type']>(['attack', 'skill', 'charge', 'cast', 'equip']);
  const seen = new Set<string>();
  const alternatives = nodes.filter(
    (n) =>
      tactical.has(n.path[0].command.type) &&
      // 抽样分支不能证明行动比等待更有利。
      !n.sampled &&
      n.outcomes.length &&
      n.path.every((step) => tactical.has(step.command.type)),
  );
  alternatives.sort(
    (a, b) =>
      commandPriority(s, b.path[0].command) - commandPriority(s, a.path[0].command) ||
      b.path.length - a.path.length,
  );
  for (const node of alternatives) {
    if (stopped(ctx)) break;
    const key = structuredKey(node.path.map((p) => p.command));
    if (seen.has(key)) continue;
    seen.add(key);
    const candidate = yield* atTurnEnd(ctx, s, node);
    checks++;
    if (candidate && candidate.score > best.score + 0.01) best = candidate;
  }
  return { choices: best === baseline ? [] : [best, baseline], checks };
}
/**
 * 简单到困难使用束搜索，极难使用含概率节点的最佳优先搜索。
 * yield 让宿主及时取消或让出线程；返回计划只代表预测，执行前仍须校验指纹。
 * work 模式的选招由工作量决定，墙钟仅在 timed 模式中截断搜索。
 */
export function* search(
  observation: Observation,
  side: Player,
  difficulty: Difficulty,
  limits: Partial<SearchLimits> = {},
): Generator<void, Decision> {
  const start = time(),
    extreme = difficulty === 'extreme',
    cfg = DIFFICULTIES[difficulty],
    mode = limits.mode ?? (extreme ? 'timed' : 'work'),
    ms = Math.max(10, limits.milliseconds ?? cfg.decisionMs),
    s = importRuntimePosition(imagined(observation)),
    replyRoots = extreme && s.units.length >= 18 ? 2 : cfg.replyRoots,
    replies = replyRoots > 0,
    max = Math.max(40, limits.simulations ?? cfg.nodes);
  const reserve = s.phase === 'play' && !s.pending.length ? Math.min(160, Math.floor(max / 5)) : 0;
  const searchMax = max - reserve;
  const keys = createStateKeys();
  const ctx: Context = {
    keys,
    count: 0,
    candidates: 0,
    sampled: 0,
    replies: 0,
    depth: 1,
    max,
    stopAt: searchMax,
    deadline:
      mode === 'timed'
        ? extreme
          ? start + Math.min(cfg.decisionMs, ms) * 0.96
          : time() + ms
        : Infinity,
    side,
    difficulty,
    cache: new Map(),
    scenarioSeed: structuredSeed(keys.positionKey(s)),
    first: extreme ? other(s.active) : undefined,
  };
  if (s.winner || decisionOwner(s) !== side)
    return {
      command: null,
      plan: [],
      stats: { simulations: 0, candidates: 0, depth: 0, replies: 0, sampled: 0, exhausted: false },
    };
  if (s.phase === 'shrine-draft') return draftDecision(s, side);
  const fullDeadline = ctx.deadline;
  const fraction = extreme ? 0.56 : 0.4;
  if (replies) {
    if (Number.isFinite(fullDeadline))
      ctx.deadline = extreme
        ? start + (fullDeadline - start) * fraction
        : time() + Math.max(10, (fullDeadline - time()) * fraction);
    ctx.stopAt = Math.min(searchMax, Math.max(40, Math.floor(max * fraction)));
  }
  const synthesisOnly = ['synthesis', 'shrine-setup'].includes(s.phase) && !s.pending.length;
  const roots = yield* expand(ctx, s, []);
  // 为真实对手回应保留预算，不能全部花在己方动作上。
  ctx.stopAt = replies
    ? Math.min(searchMax, Math.max(ctx.count, Math.floor(max * fraction)))
    : searchMax;
  let choices: Node[];
  let treeStats;
  if (difficulty === 'extreme') {
    choices = roots;
    if (roots.length && s.phase === 'play') {
      const result = yield* searchTurn(roots, s, side, {
        depth: cfg.depth,
        stopped: () => stopped(ctx),
        value: (state) => value(ctx, state),
        key: keys.positionKey,
        expand: (state, path) => expand(ctx, state, path),
      });
      choices = result.plans;
      treeStats = result.stats;
    }
  } else {
    const bestByRoot = new Map<string, Node>();
    for (const n of roots)
      if (!bestByRoot.has(n.root) || n.score > bestByRoot.get(n.root)!.score)
        bestByRoot.set(n.root, n);
    const seen = new Set<string>(),
      width = DIFFICULTIES[difficulty].width;
    let beam = bestDiverse(ctx, roots, width, seen);
    for (
      let depth = 2;
      depth <= cfg.depth && !synthesisOnly && beam.length && !stopped(ctx);
      depth++
    ) {
      const children: Node[] = [];
      for (const parent of beam) {
        if (stopped(ctx)) break;
        const next = yield* expand(ctx, parent.outcomes[0].state, parent.path);
        for (const node of next) {
          const old = bestByRoot.get(node.root);
          if (!old || node.score > old.score + 0.01) bestByRoot.set(node.root, node);
        }
        children.push(...next);
      }
      beam = bestDiverse(ctx, children, width, seen);
    }
    choices = [...bestByRoot.values()];
  }
  const won = treeStats?.provenWin;
  choices.sort((a, b) => b.score - a.score);
  if (extreme) {
    const positions = new Set<string>();
    choices = choices.filter((node) => {
      if (node.outcomes.length !== 1) return true;
      const key = keys.positionKey(node.outcomes[0].state);
      if (positions.has(key)) return false;
      positions.add(key);
      return true;
    });
  }
  // 结束回合不能进入最终候选时，收回其安全预算。
  const shortlist = extreme
    ? differentPlans(choices, replyRoots)
    : choices.slice(0, replies ? replyRoots : difficulty === 'easy' ? 3 : 1);
  const endCanWin = shortlist.some((n) => n.path[0].command.type === 'end');
  ctx.stopAt = endCanWin ? searchMax : max;
  ctx.deadline = fullDeadline;
  let replyCandidates = 0,
    replySamples = 0;
  if (
    replies &&
    !won &&
    !synthesisOnly &&
    s.phase !== 'summon' &&
    choices.length > 1 &&
    !stopped(ctx)
  ) {
    let active = shortlist.map((node) => ({ node, sum: 0, tree: new ReplyTree() }));
    const rounds = extreme ? 10 : replyRoots;
    const reacting = extreme && s.active !== side;
    // 只采用完整成对场景；即使后续场景耗尽预算，
    // 已完成的首轮仍然有效，不能混入半回合评分或数量不等的样本。
    for (let sample = 0; sample < rounds && !stopped(ctx); sample++) {
      const roundScores: number[] = [];
      const roundDeadline = ctx.deadline;
      for (let index = 0; index < active.length; index++) {
        if (stopped(ctx)) break;
        const { node, tree } = active[index];
        const deep = extreme && sample >= 2;
        const { reply, counter } = deep ? tree.select() : { reply: 0, counter: 0 };
        // 配对的两个样本相隔半个单位区间，减少重复抽到同一战斗分支。
        const pair = extreme ? Math.floor(sample / 2) : sample;
        let draw = (structuredSeed([ctx.keys.fingerprint(s), 'reply', pair]) + 0.5) / 4294967296;
        if (extreme && sample % 2 === 1) draw = (draw + 0.5) % 1;
        let state = node.outcomes.at(-1)!.state;
        for (const out of node.outcomes) {
          draw -= out.weight;
          if (draw <= 0) {
            state = out.state;
            break;
          }
        }
        if (node.outcomes.length > 1) ctx.sampled++;
        // 困难档沿用均分时间片，极难在总截止前按整轮取舍。
        if (!extreme)
          ctx.deadline = Math.min(
            roundDeadline,
            time() + (roundDeadline - time()) / (shortlist.length - index),
          );
        if (!reacting && !state.winner && state.active === side)
          state = yield* rollout(ctx, state, side, sample);
        if (!state.winner && state.active !== side)
          state = yield* rollout(ctx, state, state.active, sample, reply === 1);
        if (extreme) ctx.first = side;
        ctx.deadline = roundDeadline;
        if (
          state.winner ||
          (state.active === side &&
            state.ply >= s.ply + (reacting ? 1 : 2) &&
            !state.pending.length)
        ) {
          ctx.replies++;
          let score = value(ctx, state);
          if (extreme) score = rolloutValue(score);
          if (deep && !state.winner) {
            const nextPly = state.ply + 1;
            state = yield* rollout(ctx, state, side, sample, counter === 1);
            if (
              !state.winner &&
              (state.ply !== nextPly || state.active === side || state.pending.length)
            )
              break;
            ctx.first = other(side);
            const future = rolloutValue(value(ctx, state));
            score = state.winner ? future : score * 0.4 + future * 0.6;
          }
          roundScores.push(score);
        } else break;
      }
      if (roundScores.length !== active.length) break;
      replySamples++;
      roundScores.forEach((score, index) => {
        const row = active[index];
        row.sum += score;
        if (extreme && sample >= 2) row.tree.update(score);
      });
      const scoreOf = ({ node, sum }: (typeof active)[number]) =>
        extreme ? rolloutValue(node.score) * 0.4 + (sum / replySamples) * 0.6 : sum / replySamples;
      choices = active
        .map(({ node }, index) => ({
          ...node,
          score: scoreOf(active[index]),
          replyTested: true,
        }))
        .sort((a, b) => b.score - a.score);
      replyCandidates = shortlist.length;
      // 前两轮同场比较四条路线。只在下一整轮完成后才用决赛结果替换原表。
      if (extreme && replySamples === 2 && active.length > 2)
        active = [...active].sort((a, b) => scoreOf(b) - scoreOf(a)).slice(0, 2);
    }
  }
  if (extreme) ctx.first = other(s.active);
  let selected = choices[0];
  if (
    difficulty === 'easy' &&
    !synthesisOnly &&
    s.phase !== 'summon' &&
    selected &&
    Math.abs(selected.score) < 90000
  ) {
    const near = choices.filter((n) => selected!.score - n.score <= cfg.noise).slice(0, 3);
    selected = near[structuredSeed(ctx.keys.fingerprint(s)) % near.length];
  }
  // 缓存不能盲目执行后续结束回合；新决策再次提出结束时，
  // 即使回合内搜索和回应预算已用完，也要检查未兑现的战术收益。
  const searchExhausted = stopped(ctx);
  const nodeLimitReached = ctx.count >= ctx.stopAt;
  ctx.stopAt = max;
  let endTurnChecks = 0,
    endTurnImproved = false;
  if (selected?.path[0]?.command.type === 'end' && reserve && !stopped(ctx)) {
    const audit = yield* reconsiderEnd(ctx, s, roots);
    endTurnChecks = audit.checks;
    if (audit.choices.length) {
      choices = audit.choices;
      selected = choices[0];
      endTurnImproved = true;
      // 已完成回应仍记入 replies，但它们没有用于选择这次替换结果。
      replyCandidates = replySamples = 0;
    }
  }
  const plan = selected?.path ?? [];
  return {
    command: plan[0]?.command ?? null,
    plan,
    ...(limits.trace
      ? {
          trace: {
            initial: { ...explainEvaluation(s, side, ctx.first) },
            chosen: plan[0]?.command ?? null,
            alternatives: choices.slice(0, 12).map((node) => ({
              command: node.path[0].command,
              score: node.score,
              stage: node.endTested
                ? ('end-turn' as const)
                : node.replyTested
                  ? ('reply' as const)
                  : ('static' as const),
              line: node.path.map((step) => step.command),
              outcomes: node.outcomes.map((out) => ({
                probability: out.weight,
                score: value(ctx, out.state),
                bases: out.state.bases,
                terms: { ...explainEvaluation(out.state, side, ctx.first) },
                payloads: out.state.units.flatMap((u) =>
                  (['execute', 'convert'] as const)
                    .filter((type) => u.effects.some((e) => e.type === type))
                    .map((type) =>
                      analyzePayload(out.state, u, type, (v) => materialValue(out.state, v)),
                    ),
                ),
              })),
            })),
          },
        }
      : {}),
    stats: {
      ...treeStats,
      ...(extreme
        ? {
            replyFinalists: replyCandidates ? choices.length : 0,
            counterSamples: Math.max(0, replySamples - 2),
          }
        : {}),
      simulations: ctx.count,
      candidates: ctx.candidates,
      depth: ctx.depth,
      replies: ctx.replies,
      sampled: ctx.sampled,
      exhausted: searchExhausted || stopped(ctx),
      mode,
      stopReason:
        nodeLimitReached || ctx.count >= max
          ? 'nodes'
          : time() >= ctx.deadline
            ? 'time'
            : 'complete',
      replyCandidates,
      replySamples,
      selectedDepth: plan.length,
      endTurnChecks,
      endTurnImproved,
    },
  };
}
/** 供 Node 测试与受控基准使用的同步入口，界面不能调用。 */
export function decide(
  observation: Observation,
  side: Player,
  difficulty: Difficulty,
  limits: Partial<SearchLimits> = {},
): Decision {
  const iterator = search(observation, side, difficulty, limits);
  let step = iterator.next();
  while (!step.done) step = iterator.next();
  return step.value;
}

/** 搜索内部的已结算快照复用原字符串键，外部模拟仍默认使用原始查询。 */
function distribution(
  ctx: Context,
  s: GameState,
  c: Command,
  limit = 12,
  samples = 3,
  salt = 0,
  sampleKey?: string,
) {
  return rawDistribution(
    s,
    c,
    limit,
    samples,
    salt,
    sampleKey,
    ctx.keys.positionKey,
    applyRuntimeCommand,
  );
}
