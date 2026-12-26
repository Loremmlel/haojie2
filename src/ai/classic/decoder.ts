import { commandDomain } from './parameters';
import { classicPosition } from './options';
import { imagined } from '../observation';
import { distribution } from '../simulation/simulate';
import { SUMMON_POOL } from '../../engine/catalog';
import { applySimulationCommand } from '../../engine/commands/game';
import { emptyFor, transitUnit } from '../../engine/commands/movement';
import { hutSpawnPoints } from '../../engine/commands/reactions';
import { neighbors, occupants, targets } from '../../engine/core/geometry';
import { has, isRunner, piercing } from '../../engine/core/state';
import { anyTrait, hasTrait } from '../../engine/core/traits';
import type { Step } from './parameters';
import type { Command, GamePosition } from '../../engine/types';
import type { Observation } from '../types';

function canForceSpawn(o: Observation) {
  return o.units.some((u) => hasTrait(u, 'citadel') && !u.silenced && u.maxHp >= 10);
}

/** 小屋占位或策反独行侠都可能封死仍在移动模式的冲撞者。 */
function canBlockTransit(o: Observation, c: Command) {
  // 回合末的反应完成后直接换方，旧方不再续步。
  if (o.summonSlots === -1) return false;
  const reaction = c.type === 'react' && o.pending[0];
  if (reaction && reaction.kind !== 'bounce') {
    const s = classicPosition(o);
    const runner = transitUnit(s);
    // 队尾射击和转化伤害本身不会占住空格。若王城可能强制补位，仍须逐分支检查。
    // 策反会改变独行侠禁区，即使已有空位也要继续检查下方的攻击来源。
    if (
      runner &&
      (reaction.kind === 'hut-spawn' ||
        reaction.kind === 'hit-pull' ||
        o.pending.length > 1 ||
        canForceSpawn(o) ||
        !neighbors(runner).some((p) => emptyFor(s, runner, p)))
    )
      return true;
  }
  if (c.type === 'move') {
    const u = o.units.find((v) => v.id === c.unitId);
    if (!u || u.silenced || !hasTrait(u, 'u12p') || (u.mode === 'move' && u.moves <= 1))
      return false;
    // 仍要续步的冲撞击杀敌军后，王城可能只有一个强制落点，须在进入反应前检查。
    if (
      canForceSpawn(o) &&
      occupants(classicPosition(o), { x: c.x!, y: c.y! }).some(
        (v) => v.owner !== u.owner && v.kind !== 'grave',
      )
    )
      return true;
  }
  if (
    c.type !== 'attack' &&
    c.type !== 'skill' &&
    c.type !== 'move' &&
    c.type !== 'cast' &&
    !(reaction && (c.targetId || reaction.kind === 'bounce'))
  )
    return false;
  if (
    !o.units.some((u) => u.owner === o.active && u.mode === 'move' && isRunner(u)) ||
    !o.units.some((u) => u.owner !== o.active && hasTrait(u, 23) && !u.silenced)
  )
    return false;
  // 只有范围伤害或双祭的亡语可能引发反击。纯附魔即使反制层数超出预算也仍然合法。
  if (c.type === 'cast') {
    if (c.mode === 'double') {
      if (!o.units.some((u) => c.sacrificeIds?.includes(u.id) && anyTrait(u, ['sage', 'u21'])))
        return false;
    } else if (c.x === undefined && c.row === undefined && c.column === undefined) return false;
  }
  const s = classicPosition(o);
  // 神行突袭会主动攻击。治疗或亡语也能引爆投石标记，引发厚脸皮之王的穿透反击。
  const source =
    c.type === 'attack' || c.type === 'skill'
      ? o.units.find((v) => v.id === c.unitId)
      : reaction && reaction.kind === 'death-shot' && c.targetId && reaction.source;
  return (
    (source &&
      (c.type !== 'skill' || (c.ability ?? source.kind) === 21) &&
      has(s, source, 'convert')) ||
    o.units.some(
      (u) =>
        u.owner === o.active &&
        !u.silenced &&
        hasTrait(u, 'u18') &&
        piercing(u) &&
        has(s, u, 'convert'),
    )
  );
}

function exactLegal(s: GamePosition, c: Command, checkExit: boolean): boolean {
  // 重铸到达抽牌池时两次献祭均已完成。牌面不影响合法性与落脚，只在预检时取代表值。
  const result =
    c.type === 'cast' && c.mode === 'double'
      ? distribution(s, c, 64, 0, 0, undefined, undefined, (state, cmd, roll) =>
          applySimulationCommand(state, cmd, (cuts) =>
            cuts.length === SUMMON_POOL.length + 1 ? 0 : roll(cuts),
          ),
        )
      : distribution(s, c, 64, 0);
  return (
    !result.sampled &&
    result.outcomes.length > 0 &&
    (!checkExit || result.outcomes.every((o) => hasExit(o.state)))
  );
}

function deterministicReaction(): never {
  throw new Error('冲撞途中的确定性反应请求了随机数。');
}

function hasExit(next: GamePosition): boolean {
  const runner = transitUnit(next);
  if (next.winner || !runner) return true;
  const r = next.pending[0];
  if (r?.kind === 'bounce') return true;
  if (r) {
    // 王城有落点就必须召唤。每次扣费后都要重新读取棋盘和队列，最后十点可能腾出原格。
    const city = r.kind === 'hut-spawn' && hasTrait(r.source, 'citadel');
    const points = city ? hutSpawnPoints(next, r) : undefined;
    if (
      !points?.length &&
      hasExit(applySimulationCommand(next, { type: 'react' }, deterministicReaction))
    )
      return true;
    if (r.kind === 'hut-spawn')
      return (points ?? hutSpawnPoints(next, r)).some((at) =>
        hasExit(applySimulationCommand(next, { type: 'react', ...at }, deterministicReaction)),
      );
    // 放弃后无路时，牵引、死亡射击或伤害转化仍可能解围。任一选项的所有随机结果都须安全。
    if (r.kind === 'hit-pull') return exactLegal(next, { type: 'react', mode: 'pull' }, true);
    return targets(next).some((t) => exactLegal(next, { type: 'react', targetId: t.id }, true));
  }
  return neighbors(runner).some((at) =>
    exactLegal(next, { type: 'move', unitId: runner.id, ...at }, false),
  );
}

/** Rust 分层解码的同算法参考；各参数选择不改变实际局面。 */
function decoder(observation: Observation) {
  const { actions, inspect, expand, needsDirection } = commandDomain(observation);
  // 只有越过预检的精确模拟才需要独立运行根，同一观察的各次试走只读复用。
  let simulation: GamePosition | undefined;
  const simulationRoot = () => (simulation ??= imagined(observation));
  const steps = actions.map(
    (a) =>
      [
        ...(a.materialIds?.length
          ? Array.from({ length: 3 }, () => ({ kind: 'material' as const }))
          : []),
        ...a.steps,
        ...(a.chosenKinds?.length ? [{ kind: 'chosen' as const }] : []),
        ...(a.command.type === 'attack' &&
        !a.command.path &&
        (!a.command.targetId || needsDirection(a.command))
          ? [{ kind: 'direction' as const, label: '' }]
          : []),
      ] satisfies Step[],
  );
  type Node = {
    command: Command;
    stage: number;
    group?: number[];
    action?: number;
    offset?: number;
    depth?: number;
  };
  function nextOffset(a: number, offset: number, c: Command, repeat: boolean) {
    const next = offset + Number(!repeat);
    return next + Number(steps[a][next]?.kind === 'direction' && !needsDirection(c));
  }
  function possible(a: number, c: Command, offset: number, depth: number): boolean {
    if (depth > 256) throw new Error('命令参数深度超出规则表示');
    if (offset === steps[a].length) {
      const status = inspect(c).status;
      if (status === 'invalid') return false;
      const checkExit = canBlockTransit(observation, c);
      if (!checkExit && status !== 'uncertain') return true;
      // 冲撞落脚、破碎名刀的实时射程和射手的重复攻击限制，都可能在首次随机效果后才裁决。
      const u = c.type === 'attack' && observation.units.find((v) => v.id === c.unitId);
      const checkHits =
        u &&
        piercing(u) &&
        !u.silenced &&
        (hasTrait(u, '3p') || (hasTrait(u, 9) && u.attacked.length > 0));
      const reforge = c.type === 'cast' && c.mode === 'double';
      if (reforge && !checkExit) {
        const first = observation.units.find((v) => v.id === c.sacrificeIds?.[0]);
        if (!first || first.silenced || !anyTrait(first, ['sage', 'u21'])) return true;
        const s = simulationRoot();
        if (!s.units.some((v) => v.owner === s.active && has(s, v, 'mark'))) return true;
      }
      if (!checkExit && !reforge && c.type !== 'move' && !checkHits) return true;
      return exactLegal(simulationRoot(), c, checkExit);
    }
    return expand(c, actions[a], steps[a][offset], offset + 1 === steps[a].length).some(
      ([next, repeat]) => possible(a, next, nextOffset(a, offset, next, repeat), depth + 1),
    );
  }
  function children(node: Node): Node[] {
    if (node.stage === 0) {
      const groups = new Map<string, Node>();
      actions.forEach((a, i) => {
        if (!possible(i, a.command, 0, 0)) return;
        const c = a.command,
          key = c.unitId ? `unit:${c.unitId}` : c.cardId ? `card:${c.cardId}` : 'global';
        if (groups.has(key)) groups.get(key)!.group!.push(i);
        else
          groups.set(key, {
            command: {
              type: '',
              // 与来源分组键一致，单位来源不能绑定组内第一张手牌。
              ...(c.unitId ? { unitId: c.unitId } : c.cardId ? { cardId: c.cardId } : {}),
            } as unknown as Command,
            stage: 1,
            group: [i],
          });
      });
      return [...groups.values()];
    }
    if (node.stage === 1)
      return node.group!.map((a) => ({
        command: actions[a].command,
        stage: steps[a].length ? 2 : 3,
        action: a,
        offset: 0,
        depth: 0,
      }));
    if (node.stage === 3) return [];
    const a = node.action!,
      offset = node.offset!,
      depth = node.depth!;
    return expand(node.command, actions[a], steps[a][offset], offset + 1 === steps[a].length)
      .map(([c, repeat]) => {
        const next = nextOffset(a, offset, c, repeat);
        return {
          command: c,
          stage: next === steps[a].length ? 3 : 2,
          action: a,
          offset: next,
          depth: depth + 1,
        };
      })
      .filter((n) => possible(a, n.command, n.offset, n.depth));
  }
  const root: Node = { command: { type: '' } as unknown as Command, stage: 0 };
  function describe(node: Node, next: Node[]) {
    const step = node.stage === 2 ? steps[node.action!][node.offset!] : undefined;
    const focus =
      node.stage === 0
        ? 'source'
        : step
          ? step.kind === 'target'
            ? (step.field ?? 'targetId')
            : step.kind
          : 'action';
    return node.stage === 3
      ? { leaf: true, command: node.command }
      : { leaf: false, stage: node.stage, focus, choices: next.map((n) => n.command) };
  }
  return { root, children, describe };
}

export function decoderFrontier(observation: Observation, path: number[]) {
  const { root, children, describe } = decoder(observation);
  let node = root;
  for (const index of path) {
    const next = children(node)[index];
    if (!next) throw new Error('无效解码前缀');
    node = next;
  }
  return describe(node, children(node));
}

/** 对同一个观察逐层展开，用于逐前缀的双端差分。 */
export function decoderTree(observation: Observation) {
  const { root, children, describe } = decoder(observation);
  const queue = [root];
  const tree = [];
  for (let i = 0; i < queue.length; i++) {
    const next = children(queue[i]);
    queue.push(...next);
    tree.push(describe(queue[i], next));
  }
  return tree;
}
