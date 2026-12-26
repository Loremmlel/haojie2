import type { ActionSpec, Command, GamePosition, Point } from '../../../engine';
import {
  actionError,
  expansionAnchors,
  validAttackRoute,
  allPieces,
  allegiance,
  attackPath,
  selectableAttackRoutes,
  targets,
  getStats,
  canAttemptCommand,
  movementPath,
  occupants,
  targetAt,
  landmarkAt,
  liveLandmark,
  asTarget,
  isHookImmune,
} from '../../../engine';
export type TargetLayer = 'unit' | 'landmark';
/** 叠放身份只对当前一次选格有效，实际命令仍只写入目标 ID。 */
export type SelectionPoint = Point & { stackId?: string };
export type Intent =
  | { kind: 'none' }
  | {
      kind: 'select';
      action: ActionSpec;
      draft: Command;
      index: number;
      targetLayer?: TargetLayer;
    };
export const startIntent = (a: ActionSpec, targetLayer?: TargetLayer): Intent => ({
  kind: 'select',
  action: a,
  draft: { ...a.command },
  index: 0,
  ...(targetLayer ? { targetLayer } : {}),
});
const targetOwner = (s: GamePosition, i: Extract<Intent, { kind: 'select' }>) =>
  s.pending[0]?.owner ?? allPieces(s).find((u) => u.id === i.draft.unitId)?.owner ?? s.active;
function selectedTarget(s: GamePosition, i: Intent, p: SelectionPoint) {
  if (i.kind === 'select' && i.targetLayer === 'landmark') {
    const land = landmarkAt(s, p);
    return liveLandmark(land) ? asTarget(land) : undefined;
  }
  if (i.kind === 'select' && p.stackId !== undefined) {
    const stack = occupants(s, p);
    const unit = stack.find((u) => u.id === p.stackId);
    if (unit && (unit === stack[0] || allegiance(s, unit) === targetOwner(s, i)))
      return asTarget(unit);
    return;
  }
  return targetAt(s, p);
}
export function advanceIntent(i: Intent, p: SelectionPoint, s: GamePosition): Intent {
  if (i.kind === 'none') return i;
  const step = i.action.steps[i.index],
    draft = { ...i.draft };
  if (!step) return i;
  if (step.kind === 'path')
    return { ...i, draft: { ...draft, path: [...(draft.path ?? []), { x: p.x, y: p.y }] } };
  if (step.kind === 'target') {
    const t = selectedTarget(s, i, p);
    if (!t) return i;
    if (step.field === 'sacrificeIds') draft.sacrificeIds = [...(draft.sacrificeIds ?? []), t.id];
    else draft[step.field ?? 'targetId'] = t.id;
  }
  if (step.kind === 'direction') {
    const route = intentRoutes(s, i).find((r) => {
      const before = r.path.at(-2)!;
      return before.x === p.x && before.y === p.y;
    });
    if (!route) return i;
    draft.direction = route.direction;
  }
  if (step.kind === 'point') {
    draft.x = p.x;
    draft.y = p.y;
  }
  if (step.kind === 'row') draft.row = p.y;
  if (step.kind === 'column') draft.column = p.x;
  if (step.kind === 'target' && draft.type === 'attack') {
    const u = allPieces(s).find((u) => u.id === draft.unitId),
      t = selectedTarget(s, i, p);
    if (u && t && canAttemptCommand(s, draft) && selectableAttackRoutes(s, u, t).length > 1)
      return {
        ...i,
        draft,
        index: i.index + 1,
        action: {
          ...i.action,
          steps: [
            ...i.action.steps,
            { kind: 'direction', label: '选择命中方向：点击目标旁高亮格；箭头显示最后一步方向' },
          ],
        },
      };
  }
  return { ...i, draft, index: i.index + 1 };
}
export function commandFor(s: GamePosition, i: Intent, p: SelectionPoint): Command | null {
  if (i.kind === 'none' || !i.action.steps[i.index]) return null;
  const next = advanceIntent(i, p, s);
  if (next.kind === 'select' && next.index >= next.action.steps.length) return next.draft;
  return null;
}
/** 友方可逐枚选择，敌方保留原有栈顶入口。每枚均沿用同一套分步预检。 */
export function stackTargets(s: GamePosition, i: Intent, p: SelectionPoint) {
  if (
    i.kind !== 'select' ||
    i.action.steps[i.index]?.kind !== 'target' ||
    i.targetLayer === 'landmark' ||
    p.stackId !== undefined
  )
    return [];
  const stack = occupants(s, p);
  if (stack.length < 2) return [];
  const owner = targetOwner(s, i);
  return stack.flatMap((unit, index) => {
    if (index && allegiance(s, unit) !== owner) return [];
    const point = { x: p.x, y: p.y, stackId: unit.id };
    return canChooseOne(s, i, point) ? [{ unit, point, depth: index + 1 }] : [];
  });
}
export function canChoose(s: GamePosition, i: Intent, p: SelectionPoint): boolean {
  // 栈顶无效时，同格仍可能有可选棋子，例如虹吸另一个端点。
  return canChooseOne(s, i, p) || stackTargets(s, i, p).length > 0;
}
function canChooseOne(s: GamePosition, i: Intent, p: SelectionPoint): boolean {
  if (i.kind === 'none' || actionError(s, i.action)) return false;
  const step = i.action.steps[i.index];
  if (!step || step.kind === 'death') return false;
  if (step.kind === 'path') {
    const u = allPieces(s).find((u) => u.id === i.draft.unitId);
    return !!u && validAttackRoute(s, u, [...(i.draft.path ?? []), p], getStats(s, u).range);
  }
  if (step.kind === 'direction') {
    const c = commandFor(s, i, p);
    return !!c && canAttemptCommand(s, c);
  }
  const complete = commandFor(s, i, p);
  if (complete) return canAttemptCommand(s, complete);
  const u = allPieces(s).find((u) => u.id === i.draft.unitId),
    t = selectedTarget(s, i, p);
  if (step.kind === 'point') {
    if (i.action.id === 'dash' && u) return !!movementPath(s, u, p, 6);
    return true;
  }
  if (step.kind === 'target') {
    if (!t || (step.unitOnly && !t.unit)) return false;
    const owner = u?.owner ?? s.active,
      side = t.unit ? allegiance(s, t.unit) : t.owner;
    if (
      (step.relation === 'friend' && side !== owner) ||
      (step.relation === 'enemy' && side === owner)
    )
      return false;
    if (
      step.field === 'sacrificeIds' &&
      (t.unit?.kind === 'u25' ||
        !t.unit ||
        t.unit.hp * 2 < t.unit.maxHp ||
        i.draft.sacrificeIds?.includes(t.id))
    )
      return false;
    if (i.draft.type === 'attack' && !canAttemptCommand(s, { ...i.draft, targetId: t.id }))
      return false;
    const action = i.action.id.split(':')[0];
    if (action === 'hook' && t.unit && isHookImmune(t.unit)) return false;
    if (action === 'sacrifice' && (t.id === u?.id || t.unit?.kind === 'u25')) return false;
    if (action === 'giant' && (!t.unit || t.id === u?.id || !expansionAnchors(s, t.unit).length))
      return false;
    if (step.range && u && !attackPath(s, u, t, getStats(s, u).range)) return false;
    return true;
  }
  return false;
}
export function instruction(s: GamePosition, i: Intent): string {
  if (i.kind === 'select') return i.action.steps[i.index]?.label ?? i.action.hint ?? i.action.label;
  if (s.phase === 'shrine-draft')
    return '第0回合：双方各选一个神龛；对手候选可见，双方锁定后才公布。';
  if (s.phase === 'shrine-setup') return '第0回合：依次部署、装备或启用神龛，也可留在储存区。';
  if (s.phase === 'summon' && s.mode === 'shrine')
    return '常驻两次免费终极召唤；可在回合开始花3人头额外终极召唤，或2人头普通召唤。';
  if (s.phase === 'synthesis') return '回合开始：在合成区选择3个材料及落点，或不合成并进入召唤。';
  if (s.phase === 'summon') return '先决定普通或终极召唤，再查看结果；2人头可替换一次召唤。';
  return '选择随从或手牌。每个随从每回合只能选择一种操作模式；选攻击后可连击。';
}
export function intentTone(i: Intent): string {
  if (i.kind === 'none') return 'move';
  const t = i.draft.type;
  return t === 'attack' || i.action.id === 'superhook'
    ? 'attack'
    : t === 'cast' || t === 'skill' || t === 'equip'
      ? 'magic'
      : 'move';
}

export const directionLabel = {
  up: '向上命中',
  down: '向下命中',
  left: '向左命中',
  right: '向右命中',
} as const;
export const directionArrow = { up: '↑', down: '↓', left: '←', right: '→' } as const;
export function intentRoutes(s: GamePosition, i: Intent) {
  if (i.kind !== 'select' || i.action.steps[i.index]?.kind !== 'direction') return [];
  const u = allPieces(s).find((u) => u.id === i.draft.unitId),
    t = targets(s).find((t) => t.id === i.draft.targetId);
  return u && t ? selectableAttackRoutes(s, u, t) : [];
}
