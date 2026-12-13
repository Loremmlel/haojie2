import { classicPosition } from '../../../../src/ai/classic/options';
import { classicRelations } from '../../../../src/ai/classic/relations';
import { decisionOwner } from '../../../../src/ai/observation';
import type { Observation } from '../../../../src/ai/types';
import type { Effect, Player, Unit } from '../../../../src/engine/types';

/** 从公开对象直接构造关系，独立校验 Rust 紧凑记录中的引用和方向。 */
export function learningRelations(observation: Observation) {
  const base = classicRelations(observation),
    s = classicPosition(observation),
    viewer = decisionOwner(observation),
    sides: Player[] = [viewer, (3 - viewer) as Player],
    n = base.entities;
  const rows: { id?: string; group?: string; unit?: Unit; effects?: Effect[] }[] = [
    {},
    ...sides.map((p) => ({ id: `base-${p}`, effects: s.baseEffects[p] })),
    ...s.units.map((unit) => ({ ...unit, unit })),
    ...sides.flatMap((p) => s.hands[p]),
    ...s.pending.map(({ source }) => ({ ...source, unit: source })),
  ];
  const ids = new Map<string, number>(),
    values = new Float32Array(n * n * 16);
  rows.forEach(({ id }, i) => {
    if (id && !ids.has(id)) ids.set(id, i);
  });
  function link(a: number | undefined, b: number | undefined, k: number, v = 1) {
    if (a !== undefined && b !== undefined) values[(a * n + b) * 16 + k] += v;
  }
  rows.forEach(({ group, unit, effects }, i) => {
    rows.forEach((other, j) => {
      const start = (i * n + j) * 8;
      values.set(base.relations.slice(start, start + 8), start * 2);
      if (i !== j && group && group === other.group) link(i, j, 14);
    });
    for (const src of unit?.guardSourceIds ?? []) link(ids.get(src), i, 11);
    for (const e of effects ?? []) {
      if (e.type === 'mark' && e.sourceId) link(ids.get(e.sourceId), i, 12);
    }
    for (const target of unit?.attacked ?? []) link(i, ids.get(target), 13);
  });
  for (const { fromId, toId, sourceId } of s.siphons) {
    link(ids.get(fromId), ids.get(toId), 8);
    link(ids.get(sourceId), ids.get(fromId), 9);
    link(ids.get(sourceId), ids.get(toId), 10);
  }
  s.pending.forEach(({ targetId }, j) => {
    const i = n - s.pending.length + j;
    if (targetId) link(i, ids.get(targetId), 15);
    if (j) link(i - 1, i, 15, 2);
  });
  return { ...base, relations: Array.from(values) };
}
