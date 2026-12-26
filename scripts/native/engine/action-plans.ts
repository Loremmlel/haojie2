import {
  abilityPlans,
  attackPlans,
  cardPlans,
  reactionPlans,
  spellPlans,
  turnCommands,
  unitPlans,
  type ActionPlan,
  type SelectionStep,
} from '../../../src/engine/commands/action-plans';
import { commandKinds, timingRules } from '../../../src/engine/commands/timing';

// 只编译已知协议词和布尔字段，用户内容、中文标签与动态实例均不进入生成代码。
function word(value: string) {
  if (!/^[a-zA-Z0-9-]+$/.test(value)) throw new Error(`不支持的动作协议词 ${value}`);
  return JSON.stringify(value);
}
const variant = (value: string) =>
  value
    .split('-')
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join('');
const constant = (name: string) => name.replace(/[A-Z]/g, (c) => '_' + c).toUpperCase();

function step(s: SelectionStep) {
  if (s.kind === 'target')
    return `Step::target(${word(s.relation!)}, ${word(s.field!)}, ${s.unitOnly})`;
  return `Step::new(${word(s.kind)})`;
}

function pattern({
  id,
  command: c,
  steps,
  free,
}: Pick<ActionPlan, 'id' | 'command' | 'steps' | 'free'>) {
  const fields = [];
  if (c.mode !== undefined) fields.push(`mode: Some(${word(c.mode)})`);
  if (c.charge !== undefined) fields.push(`charge: Some(${c.charge})`);
  if (c.ultimate !== undefined) fields.push(`ultimate: Some(${c.ultimate})`);
  if (c.aim) fields.push(`aim: Aim::${c.aim === 'self' ? 'Source' : 'Path'}`);
  if (free) fields.push('free: true');
  const params = steps.length ? `const { &[${steps.map(step).join(', ')}] }` : '&[]';
  const base = `Plan::new(${word(id)}, CommandKind::${variant(c.type)}, ${params})`;
  return fields.length ? `Plan { ${fields.join(', ')}, ..${base} }` : base;
}

export function nativeActionPlans() {
  const lines = [
    '// 由 scripts/native/engine/rules-package.ts 从 TS 动作定义生成，请勿手改。',
    'use super::{Aim, CommandKind, Plan, Skip, Step};',
  ];
  const group = (items: ActionPlan[]) => `&[${items.map(pattern).join(', ')}]`;
  for (const [key, plan] of Object.entries(unitPlans))
    lines.push(`pub(super) const ${constant(key)}: Plan = ${pattern(plan)};`);
  for (const [key, plans] of Object.entries(cardPlans))
    lines.push(`pub(super) const CARD_${constant(key)}: &[Plan] = ${group(plans)};`);
  lines.push('pub(super) const TURN: &[Plan] = &[');
  for (const command of turnCommands)
    lines.push(`    ${pattern({ id: command.type, command, steps: [] })},`);
  lines.push('];');
  // 攻击模式只有三个独立事实，编译为八个静态切片，不在热路径计算规则表达式。
  lines.push(
    "pub(super) fn attacks(signed: bool, healing: bool, path: bool) -> &'static [Plan] {",
    '    match (signed, healing, path) {',
  );
  for (const signed of [false, true])
    for (const healing of [false, true])
      for (const path of [false, true])
        lines.push(
          `        (${signed}, ${healing}, ${path}) => const { ${group(attackPlans(signed, healing, path))} },`,
        );
  lines.push('    }', '}');
  for (const [name, table, otherwise] of [
    ['abilities', abilityPlans, '&[]'],
    ['spells', spellPlans, 'CARD_ENCHANT'],
  ] as const) {
    lines.push(`pub(super) fn ${name}(kind: &str) -> &'static [Plan] {`, '    match kind {');
    for (const [key, plans] of Object.entries(table)) {
      if (!plans?.length) throw new Error(`动作组为空 ${name} ${key}`);
      lines.push(`        ${word(key)} => const { ${group(plans)} },`);
    }
    lines.push(`        _ => ${otherwise},`, '    }', '}');
  }
  lines.push('pub(super) fn reaction(kind: &str) -> Option<(Plan, Skip)> {', '    match kind {');
  for (const [key, { action, skip }] of Object.entries(reactionPlans))
    lines.push(`        ${word(key)} => Some((${pattern(action)}, Skip::${variant(skip)})),`);
  lines.push('        _ => None,', '    }', '}');
  return lines.join('\n') + '\n';
}

/** 与动作模板共用命令编号。只编译规则内的阶段顺序、例外、拒绝原因和反应优先级。 */
export function nativeCommandTiming() {
  const lines = [
    '// 由 src/engine/commands/{timing,action-plans}.ts 生成，请勿手改。',
    'command_kinds! {',
    ...commandKinds.map((kind) => `    ${variant(kind)} => ${word(kind)},`),
    '}',
    'enum Condition {',
    ...timingRules.map((rule) => `    ${variant(rule.condition)},`),
    '}',
    'fn check_timing(kind: CommandKind, mut active: impl FnMut(Condition) -> bool) -> Result<(), Failure> {',
  ];
  for (const { condition, message, allowed } of timingRules) {
    const exceptions = allowed.map((kind) => 'CommandKind::' + variant(kind)).join(' | ');
    lines.push(
      `    if !matches!(kind, ${exceptions}) && active(Condition::${variant(condition)}) {`,
      `        return Err(Failure::Invalid(${JSON.stringify(message)}));`,
      '    }',
    );
  }
  const first = Object.entries(reactionPlans)
    .filter(([, r]) => r.order === 'front')
    .map(([kind]) => word(kind));
  lines.push(
    '    Ok(())',
    '}',
    'pub(crate) fn reaction_preempts(kind: &str) -> bool {',
    first.length ? `    matches!(kind, ${first.join(' | ')})` : '    false',
    '}',
  );
  return lines.join('\n') + '\n';
}
