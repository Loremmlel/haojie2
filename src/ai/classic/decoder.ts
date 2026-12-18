import { commandDomain } from './parameters';
import { classicPosition } from './options';
import { imagined } from '../observation';
import { distribution } from '../simulation/simulate';
import { SUMMON_POOL } from '../../engine/catalog';
import { applyCommand } from '../../engine/commands/game';
import { transitUnit } from '../../engine/commands/movement';
import { neighbors } from '../../engine/core/geometry';
import { has, isRunner, piercing } from '../../engine/core/state';
import { anyTrait, hasTrait } from '../../engine/core/traits';
import type { Step } from './parameters';
import type { Command, GameState } from '../../engine/types';
import type { Observation } from '../types';

/** 小屋占位或策反独行侠都可能封死仍在移动模式的冲撞者。 */
function canBlockTransit(o: Observation, c: Command) {
  const reaction = c.type === 'react' && o.pending[0];
  if (reaction && reaction.kind === 'hut-spawn' && c.x !== undefined)
    return !!transitUnit(classicPosition(o));
  const source =
    c.type === 'attack'
      ? o.units.find((v) => v.id === c.unitId)
      : reaction && reaction.kind === 'death-shot' && c.targetId && reaction.source;
  return (
    source &&
    has(classicPosition(o), source, 'convert') &&
    o.units.some((u) => u.mode === 'move' && isRunner(u)) &&
    o.units.some((u) => hasTrait(u, 23) && !u.silenced)
  );
}

function hasExit(next: GameState) {
  if (next.winner || !transitUnit(next)) return true;
  while (next.pending[0]?.kind === 'hut-spawn') next = applyCommand(next, { type: 'react' });
  const runner = transitUnit(next);
  if (next.pending.length || !runner) return true;
  return neighbors(runner).some((at) => {
    const result = distribution(next, { type: 'move', unitId: runner.id, ...at }, 64, 0);
    return !result.sampled && result.outcomes.length > 0;
  });
}

/** Rust 分层解码的同算法参考；各参数选择不改变实际局面。 */
function decoder(observation: Observation) {
  const { actions, inspect, expand, needsDirection } = commandDomain(observation);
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
      if (canBlockTransit(observation, c)) {
        const result = distribution(imagined(observation), c, 64, 0);
        return (
          !result.sampled &&
          result.outcomes.length > 0 &&
          result.outcomes.every((o) => hasExit(o.state))
        );
      }
      if (status !== 'uncertain') return true;
      // 冲撞落脚、破碎名刀的实时射程和射手的重复攻击限制，都可能在首次随机效果后才裁决。
      const u = c.type === 'attack' && observation.units.find((v) => v.id === c.unitId);
      const checkHits =
        u &&
        piercing(u) &&
        !u.silenced &&
        (hasTrait(u, '3p') || (hasTrait(u, 9) && u.attacked.length > 0));
      if (c.type === 'cast' && c.mode === 'double') {
        const first = observation.units.find((v) => v.id === c.sacrificeIds?.[0]);
        if (!first || first.silenced || !anyTrait(first, ['sage', 'u21'])) return true;
        const s = imagined(observation);
        if (!s.units.some((v) => v.owner === s.active && has(s, v, 'mark'))) return true;
        // 亡语治疗可能引爆投石标记。到达抽牌池时所有资格已经通过，牌面不影响合法性。
        const result = distribution(s, c, 64, 0, 0, undefined, undefined, (state, cmd, roll) =>
          applyCommand(state, cmd, (cuts) =>
            cuts.length === SUMMON_POOL.length + 1 ? 0 : roll!(cuts),
          ),
        );
        return !result.sampled && result.outcomes.length > 0;
      }
      if (c.type !== 'move' && !checkHits) return true;
      const result = distribution(imagined(observation), c, 64, 0);
      return !result.sampled && result.outcomes.length > 0;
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
