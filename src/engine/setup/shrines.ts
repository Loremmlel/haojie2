/** 神龛暗选、永久光环与被动修正。 */
import { own } from '../runtime/position';
import { definition, SHRINE_POOL } from '../catalog';
import { other } from '../core/geometry';
import { emit, ensure, random } from '../core/state';
import { allPieces, hasAura, hasTrait, isMage, passive } from '../core/traits';
import type { Aura, Command, GamePosition, Kind, Player, Source } from '../types';

export function damageBonus(s: GamePosition, source: Source): number {
  if (source.owner === undefined || ['sacrifice', 'expire'].includes(source.kind)) return 0;
  let bonus = hasAura(s, source.owner, 's11') ? 5 : 0;
  if (
    source.kind === 'spell' ||
    (['skill', 'status'].includes(source.kind) && source.unit && isMage(source.unit))
  )
    bonus +=
      15 *
      allPieces(s).filter((u) => u.owner === source.owner && hasTrait(u, 's14') && passive(s, u))
        .length;
  return bonus;
}
export const healingBlocked = (s: GamePosition, owner: Player) => hasAura(s, other(owner), 's11');

export function initializeShrines(s: GamePosition) {
  s.mode = 'shrine';
  s.phase = 'shrine-draft';
  s.ply = 0;
  s.summonSlots = 0;
  s.auras = { 1: [], 2: [] };
  s.landmarks = [];
  s.shrineSetupDone = [];
  const offers = {} as Record<Player, Kind[]>;
  for (const p of [1, 2] as Player[]) {
    const pool = [...SHRINE_POOL];
    offers[p] = [];
    for (let i = 0; i < 3; i++) {
      const index = Math.floor(
        random(
          s,
          Array.from({ length: pool.length + 1 }, (_, n) => n / pool.length),
        ) * pool.length,
      );
      offers[p].push(pool.splice(index, 1)[0]);
    }
  }
  s.shrineDraft = { offers, committed: { 1: false, 2: false }, choices: {}, revealed: false };
  emit(
    s,
    { type: 'turn', text: '第0回合 · 秘密选择神龛' },
    '双方各抽3个神龛；双方锁定后同时公布选择',
  );
}
export function validateShrineChoice(s: GamePosition, c: Command) {
  const d = s.shrineDraft,
    p = c.player;
  ensure(s.phase === 'shrine-draft' && d && !d.revealed, '当前不是神龛选择阶段。');
  ensure(p === 1 || p === 2, '请选择作出决定的一方。');
  ensure(!d.committed[p], '这一方已经锁定，不可改选。');
  ensure(
    c.shrineKind !== undefined && d.offers[p].includes(c.shrineKind),
    '只能选择本方三个候选中的一个。',
  );
  ensure(
    c.shrineKind !== 's9' || ['odd', 'even'].includes(c.parity ?? ''),
    '玉碎需要同时选择奇数或偶数。',
  );
  return { draft: d, player: p, kind: c.shrineKind };
}
export function chooseShrine(s: GamePosition, c: Command) {
  own(s, 'shrineDraft');
  const { draft: d, player: p, kind } = validateShrineChoice(s, c);
  d.choices[p] = { kind, ...(c.shrineKind === 's9' ? { parity: c.parity } : {}) };
  d.committed[p] = true;
  emit(s, { type: 'turn', owner: p, text: '神龛已锁定' }, '一方已锁定神龛，等待另一方');
  if (!d.committed[other(p)]) {
    s.active = other(p);
    return;
  }
  // 权威局面拥有双方提交；脱敏观察绝不能执行共同揭示。
  ensure(d.choices[1] && d.choices[2], '等待另一方的保密选择；观察视图不能代替权威对局。');
  d.revealed = true;
  s.active = 1;
  s.phase = 'shrine-setup';
  for (const owner of [1, 2] as Player[]) {
    const choice = d.choices[owner]!;
    own(s, 'hands')[owner].push({
      id: `c${s.serial++}`,
      kind: choice.kind,
      drawnAt: 0,
      summonedPly: 0,
      ...(choice.parity ? { parity: choice.parity } : {}),
    });
    emit(
      s,
      { type: 'summon', owner, text: definition(choice.kind).name, ultimate: true },
      `${owner}方揭示：${definition(choice.kind).name}${choice.parity ? (choice.parity === 'odd' ? ' · 奇数' : ' · 偶数') : ''}`,
    );
  }
}
export function activateAura(s: GamePosition, c: Command) {
  const card = s.hands[s.active].find((v) => v.id === c.cardId);
  ensure(card && definition(card.kind).aura, '请选择光环牌。');
  ensure(!hasAura(s, s.active, card.kind), '这个永久光环已经启用。');
  s.auras ??= { 1: [], 2: [] };
  const entry: Aura = { kind: card.kind, ...(card.parity ? { parity: card.parity } : {}) };
  if (card.kind === 's9') ensure(entry.parity, '玉碎的开局奇偶选择缺失。');
  own(s, 'auras')![s.active].push(entry);
  own(s, 'hands')[s.active] = s.hands[s.active].filter((v) => v.id !== card.id);
  emit(s, { type: 'skill', owner: s.active, text: `永久光环 · ${definition(card.kind).name}` });
}
export function grantLaoqian(s: GamePosition) {
  s.auras ??= { 1: [], 2: [] };
  ensure(!hasAura(s, s.active, 'laoqian'), '牢千K光环已经存在，不能重复消耗材料。');
  own(s, 'auras')![s.active].push({ kind: 'laoqian' });
  emit(
    s,
    { type: 'skill', owner: s.active, text: '合成 · 牢千K' },
    '3名改判小法师合成永久自选召唤光环牢千K',
  );
}
