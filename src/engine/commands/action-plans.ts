import { COMBAT_RULES } from '../catalog';
import type { Command, Kind, Reaction } from '../types';

/** 与渲染器无关的命令说明；界面负责选值，引擎负责验证。 */
export interface SelectionStep {
  kind: 'target' | 'point' | 'row' | 'column' | 'death' | 'direction' | 'path';
  field?: 'targetId' | 'secondId' | 'sacrificeIds';
  label: string;
  relation?: 'friend' | 'enemy' | 'any';
  unitOnly?: boolean;
  range?: boolean;
}
export interface ActionSpec {
  id: string;
  label: string;
  icon: string;
  command: Command;
  steps: SelectionStep[];
  free?: boolean;
  hint?: string;
}
const target = (
  label: string,
  relation: 'friend' | 'enemy' | 'any' = 'enemy',
  field: SelectionStep['field'] = 'targetId',
  range = true,
  unitOnly = true,
): SelectionStep => ({
  kind: 'target',
  label,
  relation,
  field,
  range,
  unitOnly,
});
const square = (label = '选择高亮落点'): SelectionStep => ({
  kind: 'point',
  label,
});

/** 可跨端编译的命令模板。没有局面、实例 ID、回调或随机源。 */
export type ActionPlan = Omit<ActionSpec, 'command'> & {
  command: Pick<Command, 'type' | 'mode' | 'charge' | 'ultimate'> & { aim?: 'self' | 'path' };
};
const plan = (
  id: string,
  label: string,
  command: ActionPlan['command'],
  steps: SelectionStep[] = [],
  icon = 'spark',
  free = false,
): ActionPlan => ({ id, label, command, steps, icon, free });

const attack = plan(
  'attack',
  '攻击',
  { type: 'attack' },
  [target('选择高亮目标', 'any', 'targetId', true, false)],
  'sword',
);
const damage = plan(
  'attack',
  '攻击 · 造成伤害',
  { type: 'attack', mode: 'damage' },
  [target('选择伤害目标（可选友方）', 'any', 'targetId', true, false)],
  'sword',
);
const heal = plan('heal', '攻击 · 治疗生命', { type: 'attack', mode: 'heal' }, [
  target('选择治疗目标', 'any'),
]);
const mixed = { ...attack, label: '攻击 / 治疗' };
const selfHeal = plan('self-heal', '治疗自身', { type: 'attack', aim: 'self', mode: 'heal' });
const path = plan(
  'attack-path',
  '自选穿透路径',
  { type: 'attack', mode: 'damage', aim: 'path' },
  [{ kind: 'path', label: '先选自身出发格，再逐格选择路径；可转弯，选好后确认攻击' }],
  'sword',
);

/** 同一棋子的攻击模式有序组合。生成规则包时编译全部八种事实组合。 */
export function attackPlans(signed: boolean, healing: boolean, pierce: boolean): ActionPlan[] {
  const offers = signed ? [damage, heal] : [healing ? mixed : attack];
  if (healing) offers.push(selfHeal);
  if (pierce) offers.push(path);
  return offers;
}

const chargeAttack = plan(
  'charge-attack',
  '蓄力 · 攻击',
  { type: 'charge', mode: 'attack' },
  [],
  'clock',
);
const chargeSkill = plan(
  'charge-skill',
  '蓄力 · 技能',
  { type: 'charge', mode: 'skill' },
  [],
  'clock',
);
export const unitPlans = {
  move: plan('move', '移动', { type: 'move' }, [square()], 'move'),
  shatter: plan(
    'shatter',
    '玉碎 · 自杀伤敌',
    { type: 'shatter' },
    [target('选择玉碎伤害目标；自杀不产人头', 'enemy', 'targetId', true, false)],
    'sword',
  ),
  finish: plan('finish', '结束本次操作', { type: 'finish-mode' }, [], 'check'),
  chargeMove: plan('charge-move', '蓄力 · 移动', { type: 'charge', mode: 'move' }, [], 'clock'),
  chargeAttack,
};

/** 只有主动能力会随沉默关闭。属性自带的蓄力在本体和继承能力之前单独处理。 */
const skill = { type: 'skill' } as const;
export const abilityPlans: Partial<Record<Kind, ActionPlan[]>> = {
  4: [chargeAttack],
  5: [plan('stomp', `震地 · 周围${COMBAT_RULES.giantAreaDamage}伤`, skill)],
  6: [plan('buff', '鼓舞友军', skill)],
  7: [
    plan('hook', '牵引', skill, [target('牵引 1/2：选择敌方随从'), square('牵引 2/2：选择新落点')]),
  ],
  14: [
    plan('sacrifice-summon', '献祭同类 · 获得召唤', { ...skill, mode: 'summon' }, [
      target('选择射程内另一枚献祭炮', 'friend'),
    ]),
    plan('sacrifice', '献祭射击', skill, [
      target('献祭 1/2：选择另一友方', 'friend'),
      { kind: 'column', label: '献祭 2/2：选择射击列，可命中敌方基地' },
    ]),
  ],
  15: [{ ...chargeAttack, label: '蓄力 · +5攻击 / +1射程' }],
  19: [plan('wall', '制造路障', skill, [square('选择射程内路障位置')])],
  21: [
    chargeSkill,
    plan('dash', '神行突袭', skill, [
      square('突袭 1/2：选择6格内落点'),
      target('突袭 2/2：选择落点射程内目标', 'enemy', 'targetId', true, false),
    ]),
  ],
  u2: [chargeAttack],
  u6: [
    chargeSkill,
    plan('cross', '十字浩劫 · 一生一次', skill, [square('选择11×11区域内十字交点')]),
  ],
  u7: [
    plan(
      'giant',
      '巨大化 · 免费',
      skill,
      [
        target('巨大化 1/2：选择有扩展空间的棋子（可选敌方）', 'any', 'targetId', false),
        square('巨大化 2/2：选择新2×2的左上角；预览必须包含原格'),
      ],
      'spark',
      true,
    ),
  ],
  u14: [
    plan('siphon', '虹吸 · 每回合一次', skill, [
      target(
        `虹吸 1/2：选择每回合扣${COMBAT_RULES.siphonAmount}血的目标`,
        'any',
        'targetId',
        true,
        false,
      ),
      target(
        `虹吸 2/2：选择每回合回复${COMBAT_RULES.siphonAmount}血的目标`,
        'any',
        'secondId',
        true,
        false,
      ),
    ]),
  ],
  u19: [
    plan('revive', '复活', skill, [
      { kind: 'death', label: '复活 1/2：选择阵亡记录' },
      square('复活 2/2：选择射程内落点'),
    ]),
  ],
  u21: [plan('single-buff', '鼓舞一名友方', skill, [target('选择下回合+10攻击的友方', 'friend')])],
  u23: [
    plan('superhook', '超级牵引', skill, [
      target('选择任意敌方，牵引到身前', 'enemy', 'targetId', false),
    ]),
  ],
  u24: [plan('ice-mark', '寒冰标记', skill, [square('选择11×11内标记格，下回合判定')])],
};

const deploy = plan(
  'deploy',
  '部署随从',
  { type: 'deploy', charge: false },
  [square('选择部署格；2×2以该格为左上角')],
  'plus',
);
const cast = { type: 'cast' } as const;
const enchant = (relation: 'any' | 'friend') =>
  plan('cast', '施放', cast, [target('选择法术目标', relation, 'targetId', false)]);
export const cardPlans = {
  deploy: [deploy],
  charge: [
    { ...deploy, label: '正常部署 · 不扣血' },
    plan(
      'deploy-charge',
      '扣10血 · 冲锋部署',
      { type: 'deploy', charge: true },
      [square('选择冲锋部署格；该随从本回合即可行动')],
      'sword',
    ),
  ],
  aura: [plan('activate-aura', '启用永久光环', { type: 'activate-aura' })],
  weapon: [
    plan(
      'equip',
      '装备武器',
      { type: 'equip' },
      [target('选择友方装备；已有武器会被替换', 'friend', 'targetId', false)],
      'sword',
    ),
  ],
  enchant: [enchant('friend')],
};
export const spellPlans: Partial<Record<Kind, ActionPlan[]>> = {
  8: [plan('blast', '施放爆弹', cast, [square('选择2×2爆弹区域的左上格')])],
  25: [
    plan('reforge-one', '重铸 · 召唤一次', { ...cast, mode: 'single' }),
    plan('reforge-two', '献祭两名 · 召唤两次', { ...cast, mode: 'double' }, [
      target('选择第一名至少半血的友方', 'friend', 'sacrificeIds', false),
      target('选择第二名至少半血的友方', 'friend', 'sacrificeIds', false),
    ]),
  ],
  u9: [
    plan('storm-row', '烈焰风暴 · 横排', { ...cast, mode: 'row' }, [
      { kind: 'row', label: '选择受到两次烈焰风暴的横排' },
    ]),
    plan('storm-col', '烈焰风暴 · 竖排', { ...cast, mode: 'column' }, [
      { kind: 'column', label: '选择受到两次烈焰风暴的竖排' },
    ]),
  ],
  u26: [enchant('any')],
};

const react = { type: 'react' } as const;
export const reactionPlans: Record<
  Reaction['kind'],
  {
    action: ActionPlan;
    order: 'front' | 'back';
    skip: 'never' | 'optional' | 'unlessForcedSpawn';
  }
> = {
  'hit-pull': {
    action: {
      ...plan('hit-pull', '牵引命中目标', { ...react, mode: 'pull' }),
      hint: '可将刚命中的存活棋子拉到无相勾身前，或放弃。',
    },
    order: 'back',
    skip: 'optional',
  },
  bounce: {
    action: plan('bounce', 'SZF必须弹出', react, [
      square('选择上下左右一格免费弹出；连续撞击继续弹出'),
    ]),
    order: 'front',
    skip: 'never',
  },
  'hut-spawn': {
    action: plan('hut-spawn', '小屋死亡召唤', react, [
      square('选择小屋射程内位置，召唤超级跑得快'),
    ]),
    order: 'back',
    skip: 'unlessForcedSpawn',
  },
  'death-shot': {
    action: plan('death-shot', '奶妈临终行动', react, [
      target('效果所属玩家选择无距离限制的攻击或治疗目标', 'any', 'targetId', false, false),
    ]),
    order: 'back',
    skip: 'optional',
  },
  reflect: {
    action: plan('reflect', '伤害转化', react, [
      target('选择伤害转化目标', 'any', 'targetId', false, false),
    ]),
    order: 'back',
    skip: 'optional',
  },
};

export const turnCommands = [
  { type: 'begin' },
  { type: 'end' },
  { type: 'skip-synthesis' },
  { type: 'summon', ultimate: false },
  { type: 'summon', ultimate: true },
] as const satisfies readonly Command[];
