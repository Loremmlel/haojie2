import type { Command } from '../types';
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

/** 仅供显示的名称、图标与分步提示。命令、目标关系、时序和免费资格由 Rust 提供。 */
export const captions: Record<string, [string, string, string[], string | null]> = {
  attack: ['攻击', 'sword', ['选择高亮目标'], null],
  'attack-path': [
    '自选穿透路径',
    'sword',
    ['先选自身出发格，再逐格选择路径；可转弯，选好后确认攻击'],
    null,
  ],
  'attack-damage': ['攻击 · 造成伤害', 'sword', ['选择伤害目标（可选友方）'], null],
  heal: ['攻击 · 治疗生命', 'spark', ['选择治疗目标'], null],
  'self-heal': ['治疗自身', 'spark', [], null],
  move: ['移动', 'move', ['选择高亮落点'], null],
  shatter: ['玉碎 · 自杀伤敌', 'sword', ['选择玉碎伤害目标；自杀不产人头'], null],
  finish: ['结束本次操作', 'check', [], null],
  'charge-move': ['蓄力 · 移动', 'clock', [], null],
  'charge-attack': ['蓄力 · 攻击', 'clock', [], null],
  stomp: ['震地 · 周围15伤', 'spark', [], null],
  buff: ['鼓舞友军', 'spark', [], null],
  hook: ['牵引', 'spark', ['牵引 1/2：选择敌方随从', '牵引 2/2：选择新落点'], null],
  'sacrifice-summon': ['献祭同类 · 获得召唤', 'spark', ['选择射程内另一枚献祭炮'], null],
  sacrifice: [
    '献祭射击',
    'spark',
    ['献祭 1/2：选择另一友方', '献祭 2/2：选择射击列，可命中敌方基地'],
    null,
  ],
  wall: ['制造路障', 'spark', ['选择射程内路障位置'], null],
  'charge-skill': ['蓄力 · 技能', 'clock', [], null],
  dash: ['神行突袭', 'spark', ['突袭 1/2：选择6格内落点', '突袭 2/2：选择落点射程内目标'], null],
  cross: ['十字浩劫 · 一生一次', 'spark', ['选择11×11区域内十字交点'], null],
  giant: [
    '巨大化 · 免费',
    'spark',
    [
      '巨大化 1/2：选择有扩展空间的棋子（可选敌方）',
      '巨大化 2/2：选择新2×2的左上角；预览必须包含原格',
    ],
    null,
  ],
  siphon: [
    '虹吸 · 每回合一次',
    'spark',
    ['虹吸 1/2：选择每回合扣20血的目标', '虹吸 2/2：选择每回合回复20血的目标'],
    null,
  ],
  revive: ['复活', 'spark', ['复活 1/2：选择阵亡记录', '复活 2/2：选择射程内落点'], null],
  'single-buff': ['鼓舞一名友方', 'spark', ['选择下回合+10攻击的友方'], null],
  superhook: ['超级牵引', 'spark', ['选择任意敌方，牵引到身前'], null],
  'ice-mark': ['寒冰标记', 'spark', ['选择11×11内标记格，下回合判定'], null],
  deploy: ['部署随从', 'plus', ['选择部署格；2×2以该格为左上角'], null],
  'deploy-charge': ['扣10血 · 冲锋部署', 'sword', ['选择冲锋部署格；该随从本回合即可行动'], null],
  'activate-aura': ['启用永久光环', 'spark', [], null],
  equip: ['装备武器', 'sword', ['选择友方装备；已有武器会被替换'], null],
  cast: ['施放', 'spark', ['选择法术目标'], null],
  blast: ['施放爆弹', 'spark', ['选择2×2爆弹区域的左上格'], null],
  'reforge-one': ['重铸 · 召唤一次', 'spark', [], null],
  'reforge-two': [
    '献祭两名 · 召唤两次',
    'spark',
    ['选择第一名至少半血的友方', '选择第二名至少半血的友方'],
    null,
  ],
  'storm-row': ['烈焰风暴 · 横排', 'spark', ['选择受到两次烈焰风暴的横排'], null],
  'storm-col': ['烈焰风暴 · 竖排', 'spark', ['选择受到两次烈焰风暴的竖排'], null],
  'hit-pull': ['牵引命中目标', 'spark', [], '可将刚命中的存活棋子拉到无相勾身前，或放弃。'],
  bounce: ['SZF必须弹出', 'spark', ['选择上下左右一格免费弹出；连续撞击继续弹出'], null],
  'hut-spawn': ['小屋死亡召唤', 'spark', ['选择小屋射程内位置，召唤超级跑得快'], null],
  'death-shot': ['奶妈临终行动', 'spark', ['效果所属玩家选择无距离限制的攻击或治疗目标'], null],
  reflect: ['伤害转化', 'spark', ['选择伤害转化目标'], null],
};
