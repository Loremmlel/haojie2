import type { Definition, Kind, Point } from './types';
import rules from '../../native/engine/data/rules.json';
export const RULESET_ID = rules.ruleset;
export const COMBAT_RULES = rules.combat;
export const CATALOG = rules.catalog as Definition[];
export const SUMMON_POOL = rules.summonPools.normal as Kind[];
export const ULTIMATE_POOL = rules.summonPools.ultimate as Kind[];
export const SHRINE_POOL = rules.summonPools.shrine as Kind[];
export const LIBRARY = Object.fromEntries(CATALOG.map((d) => [String(d.id), d])) as Record<
  string,
  Definition
>;
export function definition(kind: Kind): Definition {
  const d = Object.hasOwn(LIBRARY, String(kind)) ? LIBRARY[String(kind)] : undefined;
  if (!d) throw new Error(`未知棋子：${kind}`);
  return d;
}
export const FLAG_CELLS: Point[] = definition('s8').landmark!.allowed!;
export const isStored = (d: Definition) =>
  d.spell !== undefined || d.weapon !== undefined || !!d.aura || d.tier === 'shrine';
export const RULE_NOTES = [
  '伤害法术以己方基地为伤害来源，击杀计己方人头。伤害法术与法师伤害AOE只伤敌方/中立。大体型在AOE中按覆盖格逐份结算；完整爆弹对2×2造成4×20=80基础伤害。2×2移动每次选一个方向整体移动一小格，完整占位不能重叠。',
  '作者已确认：四向曼哈顿距离；3′实时40−5n与射程n；期限按己方回合且包含抽到的回合；额外部署行实时判定，该行己方棋子比敌方至少多2枚时开放，优势不足时立即关闭；随机数随悔棋恢复。',
  '新版的第四属性是攻击次数。普通棋子每回合只能选择移动、攻击、技能、蓄力中的一种模式；选攻击后可连续攻击，不能把剩余攻击改为移动或技能。',
  '主动蓄力替代旧版定炮自动蓄力。回合开始已经持有的层数才能用于分数行为；名刀虽不能攻击，仍可蓄力移动。',
  '金身免疫伤害及一切敌方技能法术，包括死吧！与策反；不阻止己方的非伤害献祭。策反要求攻击本身造成正伤害，标记爆炸不算；策反后的下一己方回合可以行动。',
  '经典模式终极召唤在回合开始、看到该次结果之前支付2人头替换一次普通召唤。终极池28个编号等概率有放回。克隆一批8枚最后死亡才计算一颗人头。',
  '冰冻保留所有权记录用于回合计时、复原、死亡归属与人头判定，但仍保留原阵营与常驻光环、被动；万法真君的反制是例外，冰冻时停用，普通法术反制小法师仍可反制。友方攻击可以穿过，敌方攻击仍被其阻挡。冰冻/眩晕持续期按被影响单位的己方回合；每回合末伤害按双方回合结束分别结算。',
  '武器采用一个装备槽；再次装备替换原武器，不返还旧武器牌。移除武器会撤销其数值，当前生命不超过新上限。每枚棋子只能同时装备一件武器。',
  '持续法术与多目标技能先确定本次目标，再逐个结算。每个目标一次免疫塔判定，单次效果内被塔挡住的目标不重复消耗塔生命上限。',
  '末日守卫两个概率采用互斥区间。精英杀手暴击率最多100%，吸血可超过100%；第5个人头只加一次射程。',
  '炎魔之心可自选射程内转弯路径，不改变原攻击/治疗模式；炎魔之王最高血并列时按棋盘行列与生成顺序确定。伤害造成的连锁反击每条链防止同源无穷循环。',
  '作者补充确认：冲锋号令储存8个己方回合。3.0新增独立神龛模式及牢千K合成，合成结果不进入随机池；善铁仍暂缓。',
  '支持同屏双人与本地AI；神龛第0回合双方候选公开、选择与玉碎奇偶保密，双方锁定后共同揭示。尚未实现联机服务。',
  '神龛模式常驻两次免费终极召唤；回合开始可额外花3人头终极、2人头普通。地标独立占格层、摧毁后休眠重建；举旗专属(4,7)/(5,7)/(6,7)。',
  '牢千K每回合可将一次召唤改为自选来源池的一个编号；确定该编号本体，不再随机判定3′、17′或小BW。随机召唤的原概率不变。',
  '2.x存档继续读写原v2格式；神龛、光环、时钟与继承技能均为可选扩展。1.x旧规则存档仍不自动迁移。',
];
