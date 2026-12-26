import type { Command, GamePosition, Reaction } from '../types';
import { attackPath } from '../core/geometry';
import { addUnit } from '../setup/deployment';
import { allegiance } from '../core/traits';
import { emit, ensure, findUnit, getStats } from '../core/state';
import {
  damage,
  findTarget,
  lowerMax,
  performAttack,
  protectedEffect,
  type Resolution,
} from './combat';
import { switchTurn } from './lifecycle';
import { bounceRunner } from './movement';
import { hitPullDestination, prepareHutSpawn, takeReaction } from './reactions';

/** 只消费队首。效果可以插队或追加后继，回合结束只在最后一项成功结算后继续。 */
export function react(s: GamePosition, c: Command, ctx: Resolution) {
  resolve(s, takeReaction(s), c, ctx);
  if (!s.pending.length && s.summonSlots === -1 && s.bases[1] > 0 && s.bases[2] > 0)
    switchTurn(s, ctx);
}

function resolve(s: GamePosition, r: Reaction, c: Command, ctx: Resolution) {
  if (r.kind === 'bounce') return bounceRunner(s, r.source.id, c, ctx);
  if (r.kind === 'hit-pull') {
    if (c.mode !== 'pull') return;
    const to = hitPullDestination(s, r);
    ensure(to, '原命中目标或来源已失效，或身前没有合法完整落位。');
    const source = findUnit(s, r.source.id),
      victim = findUnit(s, r.targetId);
    if (
      !protectedEffect(
        s,
        { ...victim, unit: victim },
        { owner: r.owner, unit: source, kind: 'skill' },
        ctx,
      )
    ) {
      emit(s, {
        type: 'move',
        action: 'pull',
        stage: 'trigger',
        from: victim,
        to,
        unitId: victim.id,
        owner: victim.owner,
      });
      Object.assign(victim, to);
    }
    return;
  }
  if (r.kind === 'hut-spawn') {
    const { hut, to } = prepareHutSpawn(s, r, c);
    if (!hut) return;
    if (!to) {
      emit(s, { type: 'skill', owner: r.owner, text: '放弃召唤' });
      return;
    }
    addUnit(s, 20, r.owner, to);
    lowerMax(s, hut, 10, ctx);
    return;
  }
  if (!c.targetId) {
    emit(s, { type: 'skill', owner: r.owner, text: '放弃效果' });
    return;
  }
  const t = findTarget(s, c.targetId);
  if (r.kind === 'death-shot')
    performAttack(s, r.source, t, ctx, { reactive: true, unlimited: true });
  else {
    ensure(
      t.unit ? allegiance(s, t.unit) !== r.owner : t.owner !== r.owner,
      '伤害转化只能指向敌方或中立。',
    );
    const path = attackPath(s, r.source, t, getStats(s, r.source).range);
    ensure(path, '目标不在伤害转化器范围内。');
    emit(s, { type: 'attack', from: r.source, to: t, path, owner: r.owner, text: '伤害转化' });
    damage(s, t, r.amount, { owner: r.owner, unit: r.source, kind: 'reflect' }, ctx);
  }
}
