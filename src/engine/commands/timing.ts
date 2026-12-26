/** 同一有序集合用于载荷类型、外部解析和原生命令编号。顺序沿用原生开发协议。 */
export const commandKinds = [
  'move',
  'finish-mode',
  'attack',
  'react',
  'summon',
  'extra-summon',
  'choose-summons',
  'deploy',
  'charge',
  'equip',
  'activate-aura',
  'reroll',
  'begin',
  'skip-synthesis',
  'end',
  'synthesize',
  'craft',
  'choose-shrine',
  'finish-shrine-setup',
  'skill',
  'cast',
  'clock',
  'shatter',
] as const;
export type CommandKind = (typeof commandKinds)[number];

const guard = <T extends string>(condition: T, message: string, ...allowed: CommandKind[]) => ({
  condition,
  message,
  allowed,
});

/** 首个命中的限制决定拒绝原因。例外只越过当前限制，后续阶段与动作本身仍须检查。 */
export const timingRules = [
  guard('pending', '请先处理当前待结算效果。', 'react'),
  guard('closing', '当前正在结算回合结束效果。', 'react'),
  guard('transit', '冲撞移动正在经过其他占位，必须先完成弹出或回到空地。', 'react'),
  guard('draft', '请先秘密选择神龛。', 'choose-shrine'),
  guard(
    'setup',
    '第0回合仅能部署、装备、启用或储存神龛。',
    'deploy',
    'equip',
    'activate-aura',
    'finish-shrine-setup',
  ),
  guard('offer', '请先从候选召唤中选出两个结果。', 'choose-summons'),
  guard(
    'synthesis',
    '请先选择合成，或跳过合成进入召唤。',
    'synthesize',
    'skip-synthesis',
    'craft',
    'react',
  ),
  guard(
    'beforePlay',
    '先完成回合开始的召唤选择，再进入行动阶段。',
    'choose-shrine',
    'finish-shrine-setup',
    'activate-aura',
    'extra-summon',
    'choose-summons',
    'summon',
    'begin',
    'reroll',
    'react',
    'synthesize',
    'skip-synthesis',
    'craft',
  ),
];

type Condition = (typeof timingRules)[number]['condition'];
const checks = new Map<string, typeof timingRules>(
  commandKinds.map((kind) => [kind, timingRules.filter((r) => !r.allowed.includes(kind))]),
);
export const isCommandKind = (value: string): value is CommandKind => checks.has(value);

export function timingError(type: CommandKind, active: (condition: Condition) => boolean) {
  for (const rule of checks.get(type) ?? timingRules) {
    if (active(rule.condition)) return rule.message;
  }
}
