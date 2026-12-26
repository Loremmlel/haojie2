import { own } from '../runtime/position';
import { COMBAT_RULES, definition, SUMMON_POOL, ULTIMATE_POOL } from '../catalog';
import { aura, hasAura, hasTrait, passive } from '../core/traits';
import { now, ensure, emit, random, findUnit } from '../core/state';
import type { Card, Command, GamePosition, Kind, Player, Unit } from '../types';

/** 新抽牌显式保存来源池；回退推断用于兼容现有 v2 存档。 */
export function summonPool(card: Card): 'normal' | 'ultimate' | undefined {
  if (card.summonPool) return card.summonPool;
  if (SUMMON_POOL.includes(card.kind) || card.kind === '3p' || card.kind === '17p') return 'normal';
  if (ULTIMATE_POOL.includes(card.kind) || card.kind === 'u12p') return 'ultimate';
}
export function canRerollWith(s: GamePosition, mage: Unit) {
  return (
    hasTrait(mage, 'u13') &&
    mage.owner === s.active &&
    passive(s, mage) &&
    (mage.rerollUsedPly === undefined
      ? mage.freeUsed !== now(s, mage)
      : mage.rerollUsedPly !== s.ply)
  );
}
/** 引擎校验、全部 AI 难度及两个界面入口共用同一合法选项表。 */
export function rerollCommands(s: GamePosition, card: Card): Command[] {
  if (
    ['synthesis', 'shrine-draft', 'shrine-setup'].includes(s.phase) ||
    s.summonOffer ||
    s.winner ||
    s.pending.length ||
    s.summonSlots !== 0 ||
    card.summonedPly !== s.ply ||
    !s.hands[s.active].some((c) => c.id === card.id) ||
    !summonPool(card) ||
    (card.group && s.hands[s.active].filter((c) => c.group === card.group).length !== 8)
  )
    return [];
  const commands: Command[] = [];
  if (card.kind === 'u13' && s.turns[s.active] <= 5 && !card.rerolled)
    commands.push({ type: 'reroll', cardId: card.id });
  for (const mage of s.units
    .filter((u) => canRerollWith(s, u))
    .sort((a, b) => a.deployedAt - b.deployedAt))
    commands.push({ type: 'reroll', cardId: card.id, unitId: mage.id });
  return commands;
}
export function summonRerolls(s: GamePosition) {
  const groups = new Set<string>();
  return s.hands[s.active].flatMap((card) => {
    if (card.group && groups.has(card.group)) return [];
    if (card.group) groups.add(card.group);
    const commands = rerollCommands(s, card);
    return commands.length ? [{ card, commands, pool: summonPool(card)! }] : [];
  });
}

/** 不从随机召唤池抽取的命令返回 undefined。 */
export function commandSummonPool(s: GamePosition, c: Command): 'normal' | 'ultimate' | undefined {
  if (c.type === 'summon') return s.mode === 'shrine' || c.ultimate ? 'ultimate' : 'normal';
  if (c.type === 'extra-summon') return c.ultimate === false ? 'normal' : 'ultimate';
  const card = s.hands[s.active].find((v) => v.id === c.cardId);
  if (c.type === 'reroll' && card) return summonPool(card);
  if (c.type === 'cast' && card?.kind === 25) return s.mode === 'shrine' ? 'ultimate' : 'normal';
  return undefined;
}

export function selectableSummons(ultimate: boolean): Kind[] {
  return ultimate ? [...ULTIMATE_POOL] : [...SUMMON_POOL];
}
export const canChooseSummon = (s: GamePosition, p: Player = s.active) => {
  const a = aura(s, p, 'laoqian');
  return !!a && a.usedPly !== s.ply;
};
/** 重铸反制、老千K掷骰前也须验证自选资格，只有实际抽取才占用光环。 */
export function validateChosenSummon(
  s: GamePosition,
  owner: Player,
  kind: Kind,
  ultimate: boolean,
) {
  ensure(canChooseSummon(s, owner), '本回合牢千K自选召唤已使用，或尚未获得光环。');
  ensure(
    (ultimate ? ULTIMATE_POOL : SUMMON_POOL).includes(kind),
    '自选结果必须属于本次召唤的来源池。',
  );
}
function consumeChosenSummon(s: GamePosition, owner: Player, kind: Kind, ultimate: boolean) {
  validateChosenSummon(s, owner, kind, ultimate);
  own(s, 'auras');
  aura(s, owner, 'laoqian')!.usedPly = s.ply;
}

export function draw(
  s: GamePosition,
  owner: Player,
  count: number,
  ultimate = false,
  chosenKind?: Kind,
): Card[] {
  const result: Card[] = [];
  if (chosenKind !== undefined) consumeChosenSummon(s, owner, chosenKind, ultimate);
  for (let i = 0; i < count; i++) {
    const pool = ultimate ? ULTIMATE_POOL : SUMMON_POOL;
    let kind =
      i === 0 && chosenKind !== undefined
        ? chosenKind
        : pool[
            Math.floor(
              random(
                s,
                Array.from({ length: pool.length + 1 }, (_, i) => i / pool.length),
              ) * pool.length,
            )
          ];
    const chosen = i === 0 && chosenKind !== undefined;
    if (!chosen && kind === 3 && random(s, [0, 1 / 3, 1]) >= 1 / 3) kind = '3p';
    if (
      !chosen &&
      kind === 17 &&
      random(s, [0, COMBAT_RULES.goldSpellChance, 1]) >= COMBAT_RULES.goldSpellChance
    )
      kind = '17p';
    if (!chosen && kind === 'u12' && random(s, [0, 0.1, 1]) >= 0.1) kind = 'u12p';
    const group = kind === 'u25' ? `group${s.serial++}` : undefined;
    const d = definition(kind),
      limit = d.spell ?? d.weapon;
    for (let j = 0; j < (group ? 8 : 1); j++) {
      const c: Card = {
        id: `c${s.serial++}`,
        kind,
        drawnAt: s.turns[owner],
        summonedPly: s.ply,
        summonPool: ultimate ? 'ultimate' : 'normal',
        ...(limit !== undefined && limit >= 0 ? { expiresAt: s.turns[owner] + limit } : {}),
        ...(group ? { group } : {}),
      };
      own(s, 'hands')[owner].push(c);
      result.push(c);
    }
    emit(
      s,
      { type: 'summon', owner, text: d.name, ultimate },
      `${ultimate ? '终极' : '普通'}召唤：${d.name}${group ? ' ×8' : ''}`,
    );
  }
  return result;
}

export function prepareSummon(s: GamePosition, c: Command) {
  ensure(!s.summonOffer, '先从候选召唤中选出两个结果。');
  ensure(s.summonSlots > 0, '本回合召唤次数已用完。');
  const shrine = s.mode === 'shrine';
  if (shrine)
    ensure(
      c.ultimate !== false || c.mode !== 'normal',
      '常驻召唤使用终极池；普通池需消耗2人头额外召唤。',
    );
  const ultimate = shrine || !!c.ultimate;
  if (!shrine && ultimate) {
    ensure(s.heads[s.active] >= 2, '终极召唤需要2人头。');
  }
  return { shrine, ultimate };
}
export function summon(s: GamePosition, c: Command) {
  const { shrine, ultimate } = prepareSummon(s, c);
  if (!shrine && ultimate) s.heads[s.active] -= 2;
  if (shrine && (s.regularSummons ?? 0) === 2 && hasAura(s, s.active, 's13')) {
    if (c.chosenKind !== undefined) validateChosenSummon(s, s.active, c.chosenKind, true);
    const count = random(s, [0, 1 / 3, 1]) < 1 / 3 ? 4 : 3;
    const groups: Card[][] = [];
    for (let i = 0; i < count; i++)
      groups.push(draw(s, s.active, 1, true, i === 0 ? c.chosenKind : undefined));
    const ids = new Set(groups.flat().map((v) => v.id));
    own(s, 'hands')[s.active] = s.hands[s.active].filter((v) => !ids.has(v.id));
    s.summonOffer = { owner: s.active, groups, count: 2 };
    s.summonSlots -= 2;
    s.regularSummons = 0;
    return;
  }
  draw(s, s.active, 1, ultimate, c.chosenKind);
  s.summonSlots--;
  if (shrine && (s.regularSummons ?? 0) > 0) s.regularSummons!--;
}
export function chooseSummons(s: GamePosition, c: Command) {
  const offer = s.summonOffer,
    indices = c.offerIndices ?? [];
  ensure(offer && offer.owner === s.active, '当前没有待选的召唤结果。');
  ensure(
    indices.length === 2 &&
      new Set(indices).size === 2 &&
      indices.every((i) => Number.isInteger(i) && i >= 0 && i < offer.groups.length),
    '请选择两个不同的完整召唤结果。',
  );
  for (const index of indices) own(s, 'hands')[s.active].push(...offer.groups[index]);
  delete s.summonOffer;
  emit(s, { type: 'summon', owner: s.active, text: '老千K · 选定两个结果' });
}
export function prepareExtraSummon(s: GamePosition, c: Command) {
  ensure(
    s.mode === 'shrine' && s.phase === 'summon' && !s.summonOffer,
    '人头额外召唤仅限神龛模式回合开始。',
  );
  const ultimate = c.ultimate !== false,
    cost = ultimate ? 3 : 2;
  ensure(s.heads[s.active] >= cost, `本次${ultimate ? '终极' : '普通'}召唤需要${cost}人头。`);
  return { ultimate, cost };
}
export function extraSummon(s: GamePosition, c: Command) {
  const { ultimate, cost } = prepareExtraSummon(s, c);
  s.heads[s.active] -= cost;
  draw(s, s.active, 1, ultimate, c.chosenKind);
}

/** 改判在移除手牌、占用来源和抽牌前共用完整只读资格。 */
export function prepareReroll(s: GamePosition, c: Command) {
  const card = s.hands[s.active].find((v) => v.id === c.cardId);
  ensure(card && card.summonedPly === s.ply, '改判仅限本回合刚召唤的牌。');
  if (card.group)
    ensure(
      s.hands[s.active].filter((v) => v.group === card.group).length === 8,
      '已有克隆部署，不可对半批军团改判。',
    );
  ensure(s.summonSlots === 0, '请先用完本回合的召唤次数，再选择改判。');
  ensure(
    rerollCommands(s, card).some((option) => option.unitId === c.unitId),
    '需要一名本回合尚未改判的友方改判小法师，或前五回合刚抽到的自身。',
  );
  return { card, pool: summonPool(card)! };
}
export function reroll(s: GamePosition, c: Command) {
  const { card, pool } = prepareReroll(s, c);
  if (c.unitId) findUnit(s, c.unitId).rerollUsedPly = s.ply;
  own(s, 'hands')[s.active] = s.hands[s.active].filter((v) =>
    card.group ? v.group !== card.group : v.id !== card.id,
  );
  const cards = draw(s, s.active, 1, pool === 'ultimate', c.chosenKind);
  for (const v of cards) v.rerolled = true;
  emit(
    s,
    { type: 'skill', owner: s.active, text: '改判' },
    `${definition(card.kind).name}重新召唤`,
  );
}
