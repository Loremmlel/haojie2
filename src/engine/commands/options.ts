import { query, entity } from '../wasm';
import { definition } from '../catalog';
import { queryCommandError } from './game';
import type { getStats } from '../core/state';
import { captions, type ActionSpec } from './action-plans';
import type { Command, Point, Card, Unit, GamePosition } from '../types';
export type { ActionSpec, SelectionStep } from './action-plans';
function describe(s: GamePosition, a: ActionSpec, u?: Unit, card?: Card): ActionSpec {
  const id = a.id.split(':')[0],
    c = a.command;
  if (c.type === 'reroll') {
    const mage = s.units.find((v) => v.id === c.unitId);
    return {
      ...a,
      label: mage ? `改判 · (${mage.x},${mage.y})` : '改判自身 · 前5回合',
      icon: 'spark',
    };
  }
  const [title, icon, steps, hint] =
    captions[id === 'attack' && c.mode === 'damage' ? 'attack-damage' : id];
  let label = title;
  if (id === 'charge-attack' && (c.ability ?? u?.kind) === 15) label = '蓄力 · +5攻击 / +1射程';
  if (id === 'reflect') label += ' · ' + s.pending[0].amount;
  if (card) {
    const d = definition(card.kind);
    if (id === 'deploy') {
      if (card.kind === 1) label = '正常部署 · 不扣血';
      else if (d.landmark) label = '部署地标';
      else if (d.tier === 'shrine') label = '部署神龛';
    }
    if (id === 'cast') label += d.name;
  }
  if (c.ability !== undefined) label = definition(c.ability).name + ' · ' + label;
  a.steps.forEach((step, i) => {
    step.label = steps[i];
  });
  return { ...a, label, icon, ...(hint ? { hint } : {}) };
}
export function unitActions(s: GamePosition, u: Unit, _attributes?: typeof getStats) {
  const actions = query<ActionSpec[]>(s, 'unitActions', entity(s, u));
  const mixed = actions.some((a) => a.id === 'self-heal');
  return actions.map((a) => {
    const row = describe(s, a, u);
    if (mixed && a.id === 'attack' && !a.command.mode) row.label = '攻击 / 治疗';
    return row;
  });
}
export function cardActions(s: GamePosition, card: Card) {
  return query<ActionSpec[]>(s, 'cardActions', card).map((a) => describe(s, a, undefined, card));
}
export function reactionAction(s: GamePosition): ActionSpec | null {
  const action = query<ActionSpec | null>(s, 'reaction');
  return action && describe(s, action);
}
export function actionError(
  s: GamePosition,
  a: ActionSpec,
  inspectError = queryCommandError,
  _attributes?: typeof getStats,
): string | null {
  if (!a.steps.length) return inspectError(s, a.command);
  return query(s, 'actionError', a.id, a.command, !!a.free);
}

export function canSelectParameter(
  s: GamePosition,
  c: Command,
  action: string,
  target: string | undefined,
  p: Point,
) {
  return query<boolean>(s, 'partial', c, action, target, { x: p.x, y: p.y });
}
