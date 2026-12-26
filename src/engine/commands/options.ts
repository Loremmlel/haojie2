import {
  chargeFor,
  moveChargeKind,
  movingCharge,
  attackingCharge,
  allPieces,
  canDeployKind,
  hasTrait,
  isLandmark,
  signedAttack,
  healingAttack,
  hasWeapon,
} from '../core/traits';
import { canShatter } from './shrine-effects';
import { COMBAT_RULES, definition } from '../catalog';
import { siphonSlotAvailable } from './abilities';
import { rerollCommands } from '../setup/summoning';
import { queryCommandError } from './game';
import { getStats, now } from '../core/state';
import type { Card, Command, GamePosition, Kind, Unit } from '../types';
import {
  abilityPlans,
  attackPlans,
  cardPlans,
  reactionPlans,
  spellPlans,
  unitPlans,
  type ActionPlan,
  type ActionSpec,
} from './action-plans';
export type { ActionSpec, SelectionStep } from './action-plans';

/** 将不可变定义绑定到具体棋子或手牌。调用方可以独立编辑命令、路径和步骤。 */
function bind(plan: ActionPlan, source: Pick<Command, 'unitId' | 'cardId'> = {}): ActionSpec {
  const { type, aim, ...params } = plan.command;
  const command: Command = { type, ...source };
  if (aim === 'self') command.targetId = source.unitId;
  Object.assign(command, params);
  if (aim === 'path') command.path = [];
  return { ...plan, command, steps: plan.steps.map((step) => ({ ...step })) };
}
export function unitActions(
  s: GamePosition,
  u: Unit,
  attributes: typeof getStats = getStats,
): ActionSpec[] {
  if (isLandmark(u) && u.hp <= 0) return [];
  const result: ActionSpec[] = [],
    stats = attributes(s, u),
    source = { unitId: u.id };
  if (stats.move > 0) result.push(bind(unitPlans.move, source));
  if (stats.actions > 0 && (u.silenced || !hasTrait(u, 'firelord'))) {
    for (const plan of attackPlans(signedAttack(u), healingAttack(u), hasWeapon(u, 'u28')))
      result.push(bind(plan, source));
  }
  if (canShatter(s, u)) result.push(bind(unitPlans.shatter, source));
  if (u.mode === 'move' || u.mode === 'attack') result.push(bind(unitPlans.finish, source));

  function addAbilities(kind: Kind, inherited: boolean) {
    if (u.hp <= 0 && definition(kind).landmark) return;
    const start = result.length;
    if (movingCharge(kind)) result.push(bind(unitPlans.chargeMove, source));
    if (attackingCharge(kind)) result.push(bind(unitPlans.chargeAttack, source));
    if (!u.silenced) for (const plan of abilityPlans[kind] ?? []) result.push(bind(plan, source));
    if (inherited)
      for (let i = start; i < result.length; i++) {
        const a = result[i];
        a.id += `:${kind}`;
        a.label = `${definition(kind).name} · ${a.label}`;
        a.command.ability = kind;
      }
  }
  addAbilities(u.kind, false);
  if (!u.silenced) for (const kind of u.traits ?? []) addAbilities(kind, true);
  return result;
}

export function cardActions(s: GamePosition, c: Card): ActionSpec[] {
  const d = definition(c.kind);
  const plans = canDeployKind(c.kind)
    ? c.kind === 1
      ? cardPlans.charge
      : cardPlans.deploy
    : d.aura
      ? cardPlans.aura
      : d.weapon !== undefined
        ? cardPlans.weapon
        : (spellPlans[c.kind] ?? cardPlans.enchant);
  const result = plans.map((plan) => {
    const action = bind(plan, { cardId: c.id });
    if (action.id === 'deploy' && c.kind !== 1) {
      if (d.landmark) action.label = '部署地标';
      else if (d.tier === 'shrine') action.label = '部署神龛';
    }
    if (action.id === 'cast') action.label += d.name;
    return action;
  });
  for (const command of rerollCommands(s, c)) {
    const mage = s.units.find((u) => u.id === command.unitId);
    result.push({
      id: mage ? `reroll-${mage.id}` : 'self-reroll',
      label: mage ? `改判 · (${mage.x},${mage.y})` : '改判自身 · 前5回合',
      command,
      steps: [],
      icon: 'spark',
      free: false,
    });
  }
  return result;
}
export function reactionAction(s: GamePosition): ActionSpec | null {
  const r = s.pending[0];
  if (!r) return null;
  const offer = bind(reactionPlans[r.kind].action);
  if (r.kind === 'reflect') offer.label += ` · ${r.amount}`;
  return offer;
}
export function actionError(
  s: GamePosition,
  a: ActionSpec,
  inspectError = queryCommandError,
  attributes: typeof getStats = getStats,
): string | null {
  const id = a.id.split(':')[0];
  if (!a.steps.length) return inspectError(s, a.command);
  if (s.winner) return '对局已经结束。';
  if (a.command.type === 'react') return null;
  if (s.pending.length) return '先处理待结算效果。';
  if (a.command.type === 'synthesize') return s.phase === 'synthesis' ? null : '合成仅限回合开始。';
  if (s.phase === 'shrine-setup' && ['deploy', 'equip', 'activate-aura'].includes(a.command.type))
    return null;
  if (s.phase !== 'play' && a.command.type !== 'reroll' && id !== 'giant')
    return '请先完成召唤阶段。';
  const u = a.command.unitId ? allPieces(s).find((v) => v.id === a.command.unitId) : undefined;
  if (!u) return null;
  const stats = attributes(s, u);
  const reserve = chargeFor(u, a.command.ability ?? u.kind);
  const moveCharge = moveChargeKind(u);
  const usage =
    a.command.ability && a.command.ability !== u.kind
      ? u.abilityUsage?.[a.command.ability]
      : undefined;
  const onceUsed =
    a.command.ability && a.command.ability !== u.kind ? (usage?.once ?? false) : u.onceUsed;
  const freeUsed =
    a.command.ability && a.command.ability !== u.kind ? (usage?.free ?? -1) : u.freeUsed;
  if (u.owner !== s.active && id !== 'giant') return '不是该随从所属方回合。';
  if (stats.frozen || stats.stunned || (stats.sleeping && id !== 'giant'))
    return '正在疲劳、休整、冰冻或眩晕中。';
  if (a.command.type === 'attack') {
    if (!stats.remaining) return '没有可用攻击操作。';
    if (hasTrait(u, 4) && !u.silenced && chargeFor(u, 4).readyCharge < 2)
      return '回合开始需要2层攻击蓄力。';
    return null;
  }
  if (
    !a.free &&
    ((u.mode !== 'none' && !(a.command.type === 'move' && u.mode === 'move')) ||
      stats.operationsLeft <= 0)
  )
    return '本回合已选其他模式或操作已用完。';
  if (
    a.command.type === 'move' &&
    moveCharge !== undefined &&
    u.mode === 'none' &&
    chargeFor(u, moveCharge).readyCharge < 1
  )
    return '须先蓄力，下一回合开始才可移动。';
  if (id === 'dash' && (reserve.readyCharge < 2 || u.hp <= 10))
    return '需2层已就绪的技能蓄力，且生命大于10。';
  if (id === 'cross' && (reserve.readyCharge < 1 || onceUsed))
    return '需要就绪的技能蓄力，且未使用过十字浩劫。';
  if (id === 'siphon' && (freeUsed === s.ply || !siphonSlotAvailable(s, u)))
    return `本回合虹吸已用，或已有${COMBAT_RULES.siphonLimit}条连接。`;
  if (a.free && (freeUsed === now(s, u) || (id === 'giant' && onceUsed)))
    return '免费能力的次数已经用完。';
  if (
    id === 'superhook' &&
    !(u.hookReadyAt !== undefined && u.hookReadyAt <= now(s, u) && u.hookExpiresAt! > now(s, u))
  )
    return '超级牵引仅在击杀后的下个己方回合可用。';
  return null;
}
