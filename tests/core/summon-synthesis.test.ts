import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SUMMON_POOL,
  SYNTHESIS_RECIPES,
  ULTIMATE_POOL,
  applyCommand,
  availableSyntheses,
  canRerollWith,
  commandError,
  createSession,
  definition,
  dispatch,
  getStats,
  inspectCommand,
  isLegal,
  parseSession,
  redo,
  rerollCommands,
  summonRerolls,
  synthesisDestinations,
  undo,
  type Command,
} from '../../src/engine';
import { addEffect } from '../../src/engine/core/state';
import { add, card, fixture, round, unit } from '../helpers';

test('重铸和老千K候选必须在反制、献祭与首次随机前校验牢千K自选资格', () => {
  const s = fixture(),
    cardId = card(s, 25),
    a = add(s, 1, 1, 3, 4),
    b = add(s, 20, 1, 3, 5);
  add(s, 'u3', 2, 7, 6);
  const cast: Command = { type: 'cast', cardId, chosenKind: 1 };
  const checkInvalid = (command: Command) => {
    const snapshot = structuredClone(s);
    const inspection = inspectCommand(s, command);
    assert.equal(inspection.status, 'invalid');
    assert.match(inspection.message, /牢千K|来源池/);
    assert.throws(
      () => applyCommand(s, command, () => assert.fail('非法自选不应请求随机数')),
      /牢千K|来源池/,
    );
    assert.deepEqual(s, snapshot);
  };
  checkInvalid(cast);
  s.auras = { 1: [{ kind: 'laoqian' }], 2: [] };
  checkInvalid({ ...cast, chosenKind: 'u1', mode: 'double', sacrificeIds: [a.id, b.id] });
  assert.equal(inspectCommand(s, cast).status, 'uncertain');
  const countered = applyCommand(s, cast, () => 0);
  assert.equal(countered.auras![1][0].usedPly, undefined);
  assert.equal(countered.hands[1].length, 0);
  const success = applyCommand(s, cast, () => 0.5);
  assert.equal(success.auras![1][0].usedPly, s.ply);
  assert.equal(success.hands[1][0].kind, 1);
  s.auras[1][0].usedPly = s.ply;
  checkInvalid(cast);
  s.mode = 'shrine';
  s.phase = 'summon';
  s.regularSummons = s.summonSlots = 2;
  s.auras[1] = [{ kind: 's13' }, { kind: 'laoqian' }];
  checkInvalid({ type: 'summon', chosenKind: 1 });
});

function fusionFixture(recipeId: string) {
  const s = fixture();
  const recipe = SYNTHESIS_RECIPES.find((r) => r.id === recipeId)!;
  const ids = Array.from({ length: 3 }, (_, i) =>
    recipe.source === 'board' ? add(s, recipe.material, 1, 2 + i, 3).id : card(s, recipe.material),
  );
  s.phase = 'synthesis';
  s.summonSlots = 2;
  return { s, recipe, ids };
}
const fuse = (recipeId: string, materialIds: string[], x = 2, y = 3): Command => ({
  type: 'synthesize',
  recipeId,
  materialIds,
  x,
  y,
});

test('2.5 七项单位合成原子移除三份材料、部署全新单位，且不改动普通与终极抽卡池', () => {
  assert.equal(SUMMON_POOL.length, 26);
  assert.equal(ULTIMATE_POOL.length, 28);
  for (const { id } of SYNTHESIS_RECIPES.filter((r) => !definition(r.result).aura)) {
    const { s, recipe, ids } = fusionFixture(id);
    if (recipe.source === 'board') {
      s.units[0].hp = 1;
      s.units[0].equipment = ['u16'];
      s.units[0].attackBonus = 30;
      s.units[0].kills = 8;
    }
    const before = structuredClone(s);
    const to = recipe.source === 'board' ? { x: 2, y: 3 } : { x: 2, y: 4 };
    const n = applyCommand(s, fuse(id, ids, to.x, to.y));
    assert.deepEqual(s, before, 'input state is immutable');
    const result = n.units.find((u) => u.kind === recipe.result)!;
    assert.ok(result, id);
    assert.equal(result.hp, definition(recipe.result).health);
    assert.equal(result.attackBonus, 0);
    assert.equal(result.kills, 0);
    assert.deepEqual(result.equipment, []);
    assert.deepEqual(result.effects, []);
    assert.equal(n.units.filter((u) => ids.includes(u.id)).length, 0);
    assert.equal(n.hands[1].filter((c) => ids.includes(c.id)).length, 0);
    assert.equal(n.deaths.length, 0);
    assert.equal(n.pending.length, 0);
    assert.deepEqual(n.heads, before.heads);
    assert.equal(n.rng, before.rng);
    assert.equal(n.summonSlots, 2);
    assert.equal(n.phase, 'summon');
    assert.equal(getStats(n, result).sleeping, recipe.result !== 'u12');
    assert.equal(result.deployedAt, s.ply);
  }
});

test('2.5 合成窗口仅在真实己方回合到期结算后打开，跳过关闭窗口且保留材料', () => {
  let s = fixture();
  for (let i = 0; i < 3; i++) add(s, 'u21', 1, 2 + i, 3);
  assert.equal(availableSyntheses(s).length, 1);
  assert.equal(
    isLegal(
      s,
      fuse(
        'sage',
        s.units.map((u) => u.id),
      ),
    ),
    false,
  );
  s.active = 2;
  s.ply = 4;
  s.turns = { 1: 2, 2: 2 };
  const started = applyCommand(s, { type: 'end' });
  assert.equal(started.active, 1);
  assert.equal(started.phase, 'synthesis');
  assert.equal(started.summonSlots, 2);
  for (const c of [{ type: 'summon' }, { type: 'begin' }, { type: 'end' }] as Command[])
    assert.equal(isLegal(started, c), false);
  const skipped = applyCommand(started, { type: 'skip-synthesis' });
  assert.deepEqual(skipped.units, started.units);
  assert.equal(skipped.phase, 'summon');
  assert.equal(
    isLegal(
      skipped,
      fuse(
        'sage',
        skipped.units.map((u) => u.id),
      ),
    ),
    false,
  );
  const expired = structuredClone(s);
  expired.units[0].expiresAt = 5;
  assert.equal(applyCommand(expired, { type: 'end' }).phase, 'summon');
  s = fixture();
  for (let i = 0; i < 3; i++) card(s, 'u28');
  for (const c of s.hands[1]) c.expiresAt = 4;
  s.active = 2;
  s.ply = 6;
  s.turns = { 1: 3, 2: 3 };
  assert.equal(applyCommand(s, { type: 'end' }).phase, 'summon');
});

test('2.5 合成材料身份、阵营与落点先校验后移除，不触发友方亡语或泄漏虹吸', () => {
  const { s, ids } = fusionFixture('sage');
  const friend = add(s, 26, 1, 6, 3);
  friend.hp = 1;
  add(s, 'citadel', 1, 4, 4);
  s.siphons.push({ id: 'link', sourceId: friend.id, fromId: ids[0], toId: friend.id, owner: 1 });
  const before = structuredClone(s);
  for (const c of [
    fuse('sage', [ids[0], ids[0], ids[2]]),
    fuse('sage', ids.slice(0, 2)),
    fuse('sage', [...ids, friend.id]),
    fuse('slayer', ids),
    fuse('sage', ids, 5, 1),
    fuse('sage', ids, 2, 13),
    fuse('sage', ids, 6, 3),
  ]) {
    assert.throws(() => applyCommand(s, c));
    assert.deepEqual(s, before);
  }
  const n = applyCommand(s, fuse('sage', ids));
  assert.equal(n.units.find((u) => u.id === friend.id)!.hp, 1, 'no U21 death-heal');
  assert.equal(n.pending.length, 0, 'no citadel spawn');
  assert.equal(n.siphons.length, 0);
  const frozen = structuredClone(s);
  addEffect(frozen, frozen.units[0], 'freeze', 2, 0, 4);
  assert.equal(availableSyntheses(frozen).length, 1);
  assert.equal(isLegal(frozen, fuse('sage', ids)), true);
  const enemy = structuredClone(s);
  enemy.units[0].owner = 2;
  assert.equal(isLegal(enemy, fuse('sage', ids)), false);
  const silenced = structuredClone(s);
  silenced.units[0].silenced = true;
  assert.equal(
    isLegal(silenced, fuse('sage', ids)),
    true,
    'identity remains eligible under silence',
  );
});

test('2.5 连续合成与进行中状态完整保留于存档和悔棋/重做，不消耗随机数', () => {
  const { s, ids } = fusionFixture('archmage');
  const extra = Array.from({ length: 3 }, (_, i) => add(s, 'u3', 1, 2 + i, 5).id);
  const first = dispatch(createSession(s), fuse('archmage', ids));
  assert.equal(first.present.phase, 'synthesis');
  const decoded = parseSession(JSON.stringify(first));
  const second = dispatch(decoded, fuse('archmage', extra, 2, 5));
  assert.equal(second.present.phase, 'summon');
  assert.equal(second.present.units.filter((u) => u.kind === 'archmage').length, 2);
  assert.deepEqual(undo(second).present, first.present);
  assert.deepEqual(redo(undo(second)).present, second.present);
  assert.equal(second.present.rng, s.rng);
  assert.ok(
    synthesisDestinations(s, SYNTHESIS_RECIPES.find((r) => r.id === 'archmage')!, ids).some(
      (p) => p.x === 2 && p.y === 3,
    ),
  );
});

test('U13 改判等待全部召唤完成、按来源独立消耗、号令不刷新，前五回合自改判与终极克隆整批改判', () => {
  let s = fixture();
  s.phase = 'summon';
  s.summonSlots = 1;
  const a = add(s, 'u13', 1, 2, 4),
    b = add(s, 'u13', 1, 3, 4);
  const old = card(s, 1);
  const snap = structuredClone(s);
  assert.ok(commandError(s, { type: 'reroll', cardId: old, unitId: a.id }));
  assert.equal(summonRerolls(s).length, 0);
  assert.deepEqual(s, snap);
  s = applyCommand(s, { type: 'summon' }, () => 0.05);
  assert.equal(summonRerolls(s).length, 2);
  s = applyCommand(s, { type: 'reroll', cardId: old, unitId: a.id }, () => 0.05);
  assert.equal(canRerollWith(s, unit(s, a.id)), false);
  assert.equal(canRerollWith(s, unit(s, b.id)), true);
  s = applyCommand(s, { type: 'begin' });
  const horn = card(s, 'u17');
  s = applyCommand(s, { type: 'cast', cardId: horn, targetId: a.id });
  assert.equal(canRerollWith(s, unit(s, a.id)), false);
  const target = s.hands[1][0];
  assert.ok(commandError(s, { type: 'reroll', cardId: target.id, unitId: a.id }));
  const heads = s.heads[1],
    slots = s.summonSlots;
  s = applyCommand(s, { type: 'reroll', cardId: target.id, unitId: b.id }, () => 0.05);
  assert.equal(s.heads[1], heads);
  assert.equal(s.summonSlots, slots);
  assert.equal(summonRerolls(s).length, 0);
  s = round(s);
  card(s, 1);
  assert.equal(canRerollWith(s, unit(s, a.id)), true);
  assert.equal(canRerollWith(s, unit(s, b.id)), true);

  for (const turn of [1, 5, 6]) {
    const self = fixture();
    self.turns[1] = turn;
    const id = card(self, 'u13');
    if (turn === 6) {
      assert.ok(commandError(self, { type: 'reroll', cardId: id }));
      continue;
    }
    const n = applyCommand(self, { type: 'reroll', cardId: id }, () => 12.5 / 28);
    assert.equal(n.hands[1][0].kind, 'u13');
    assert.equal(n.hands[1][0].summonPool, 'ultimate');
    assert.equal(rerollCommands(n, n.hands[1][0]).length, 0);
  }

  let batch = fixture();
  batch.phase = 'summon';
  batch.summonSlots = 1;
  const mage = add(batch, 'u13', 1, 3, 4);
  batch = applyCommand(batch, { type: 'summon', ultimate: true }, () => 24.5 / 28);
  assert.equal(batch.hands[1].length, 8);
  const choices = summonRerolls(batch);
  assert.equal(choices.length, 1);
  assert.equal(choices[0].pool, 'ultimate');
  const partial = structuredClone(batch);
  partial.hands[1].pop();
  assert.ok(
    commandError(partial, { type: 'reroll', unitId: mage.id, cardId: partial.hands[1][0].id }),
  );
  const before = createSession(batch);
  const after = dispatch(before, choices[0].commands[0]);
  assert.equal(after.present.heads[1], 4);
  assert.ok(after.present.hands[1].every((c) => c.summonPool === 'ultimate'));
  assert.ok(after.present.hands[1].every((c) => definition(c.kind).tier !== 'normal'));
  assert.deepEqual(redo(undo(after)), after);
  assert.deepEqual(parseSession(JSON.stringify(after)), after);
});
