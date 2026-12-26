import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ALL_CELLS,
  CATALOG,
  allegiance,
  applyCommand,
  applyPlayerCommand,
  asTarget,
  attackPath,
  canPlace,
  cardActions,
  commandError,
  createGame,
  createSession,
  definition,
  deploymentRows,
  dispatch,
  getPlayerView,
  getStats,
  hitPullDestination,
  now,
  other,
  parseSession,
  redo,
  template,
  undo,
  unitActions,
  type Command,
  type GameState,
  type Kind,
  type Source,
} from '../../src/engine';
import { addEffect } from '../../src/engine/core/state';
import { damage, resolution } from '../../src/engine/commands/combat';
import { withRandomSource } from '../../src/engine/core/random';
import { chargeFor } from '../../src/engine/core/traits';
import { installEquipment } from '../../src/engine/setup/equipment';
import { distribution } from '../../src/ai/simulation/simulate';
import {
  advanceIntent,
  canChoose,
  commandFor,
  stackTargets,
  startIntent,
} from '../../src/ui/game/interaction/selection';
import { combatFixtures } from '../../scripts/native/engine/fixtures/combat';
import { add, card, fixture, pass, round, seedFor, strike, unit } from '../helpers';

function assertAtomic(s: GameState, c: Command, reason?: RegExp) {
  const before = structuredClone(s);
  const error = commandError(s, c);
  assert.ok(error, JSON.stringify(c));
  if (reason) {
    assert.match(error, reason);
    assert.throws(() => applyCommand(s, c), reason);
    assert.throws(() => applyPlayerCommand(s, s.active, c), reason);
  } else {
    assert.throws(() => applyCommand(s, c));
  }
  assert.deepEqual(s, before);
}

test('棋盘、池规模、分步召唤、确定性、非法原子性与弃牌防死锁', () => {
  let s = createGame(7);
  assert.equal(ALL_CELLS.length, 117);
  assert.deepEqual(s.bases, { 1: 300, 2: 300 });
  assert.equal(s.phase, 'summon');
  assert.equal(s.hands[1].length, 0);
  s = applyCommand(s, { type: 'summon' });
  s = applyCommand(s, { type: 'summon' });
  assert.equal(s.hands[1].length, 2);
  s = applyCommand(s, { type: 'begin' });
  assert.equal(s.phase, 'play');
  assert.equal(CATALOG.filter((d) => d.tier === 'ultimate').length, 28);

  assert.deepEqual(createGame(72), createGame(72));
  assertAtomic(fixture(), { type: 'move', unitId: 'unknown', x: 1, y: 1 });

  let deploy = fixture();
  const id = card(deploy, 9);
  assert.match(commandError(deploy, { type: 'end' })!, /部署/);
  deploy = applyCommand(deploy, { type: 'deploy', cardId: id, x: 2, y: 4 });
  const u = deploy.units[0];
  assert.equal(getStats(deploy, u).operationsLeft, 0);
  deploy = round(deploy);
  assert.equal(getStats(deploy, unit(deploy, u.id)).remaining, 2);

  const big = fixture(),
    bigId = card(big, 5);
  for (const p of [
    { x: 9, y: 4 },
    { x: 2, y: 8 },
    { x: 5, y: 1 },
  ])
    assert.ok(commandError(big, { type: 'deploy', cardId: bigId, ...p }));
  assert.equal(applyCommand(big, { type: 'deploy', cardId: bigId, x: 2, y: 4 }).units[0].size, 2);

  let stored = fixture();
  const bomb = card(stored, 8);
  stored = round(round(round(stored)));
  assert.ok(stored.hands[1].some((c) => c.id === bomb));
  stored = round(stored);
  assert.equal(
    stored.hands[1].some((c) => c.id === bomb),
    false,
  );

  const full = fixture();
  for (const p of ALL_CELLS)
    if (p.y <= 8 && !(p.x === 5 && p.y === 1)) add(full, 'grave', 1, p.x, p.y);
  card(full, 1);
  const ended = applyCommand(full, { type: 'end' });
  assert.equal(ended.active, 2);
  assert.ok(ended.log.some((l) => l.includes('自动弃置')));

  const lethal = fixture(),
    finisher = add(lethal, 9, 1, 5, 10);
  lethal.bases[2] = 10;
  const won = applyCommand(lethal, { type: 'attack', unitId: finisher.id, targetId: 'base-2' });
  assert.equal(won.winner, 1);
  assert.ok(commandError(won, { type: 'end' }));
});

test('01 显式冲锋/普通部署、悔棋重做及三档互斥暴击概率', () => {
  const s = fixture(),
    id = card(s, 1);
  const choices = cardActions(s, s.hands[1][0]).filter((a) => a.command.type === 'deploy');
  assert.equal(choices.length, 2);
  assert.deepEqual(
    choices.map((a) => a.command.charge),
    [false, true],
  );
  for (const a of choices) {
    const c = commandFor(s, startIntent(a), { x: 2, y: 3 })!;
    const n = applyCommand(s, c),
      u = n.units[0];
    assert.equal(u.hp, c.charge ? 40 : 50);
    assert.equal(u.maxHp, u.hp);
    assert.equal(getStats(n, u).sleeping, !c.charge);
    assert.equal(commandError(n, { type: 'move', unitId: u.id, x: 2, y: 4 }) === null, !!c.charge);
  }
  assertAtomic(s, { type: 'deploy', cardId: id, charge: true, x: 5, y: 1 });
  const played = dispatch(createSession(s), {
    type: 'deploy',
    cardId: id,
    charge: true,
    x: 2,
    y: 3,
  });
  assert.deepEqual(redo(undo(played)).present, played.present);

  for (const [lo, hi, amount] of [
    [0, 1 / 12, 80],
    [1 / 12, 1 / 3, 40],
    [1 / 3, 1, 20],
  ]) {
    const c = fixture(),
      u = add(c, 1, 1, 2, 3),
      v = add(c, 5, 2, 3, 4);
    c.rng = seedFor(lo, hi);
    assert.equal(unit(strike(c, u, v), v.id).hp, 111 - amount);
  }
});

test('同格友方可分别施法、装备和连接虹吸，敌方仍只选栈顶', () => {
  const s = fixture(),
    top = add(s, 'u25', 1, 4, 5),
    lower = add(s, 'u25', 1, 4, 5),
    mage = add(s, 'u14', 1, 5, 5);
  top.group = lower.group = 'stack';
  lower.hp = 1;
  card(s, 17);
  card(s, 'u28');
  const cell = { x: 4, y: 5 };
  for (const state of [s, getPlayerView(s, 1).state]) {
    for (const item of state.hands[1]) {
      const intent = startIntent(cardActions(state, item)[0]);
      const choices = stackTargets(state, intent, cell);
      assert.deepEqual(
        choices.map((v) => v.unit.id),
        [top.id, lower.id],
      );
      const c = commandFor(state, intent, choices[1].point)!;
      assert.equal(c.targetId, lower.id);
      const after = applyCommand(s, c);
      if (item.kind === 17) assert.equal(after.units[1].effects[0].type, 'immune');
      else assert.deepEqual(after.units[1].equipment, ['u28']);
    }
    const first = startIntent(unitActions(state, state.units[2]).find((a) => a.id === 'siphon')!);
    const second = advanceIntent(first, stackTargets(state, first, cell)[0].point, state);
    assert.equal(canChoose(state, second, cell), true);
    const choices = stackTargets(state, second, cell);
    assert.equal(choices.length, 1);
    const link = commandFor(state, second, choices[0].point)!;
    assert.deepEqual([link.unitId, link.targetId, link.secondId], [mage.id, top.id, lower.id]);
    assert.equal(applyCommand(s, link).siphons[0].toId, lower.id);
  }
  const thief = add(s, 's5', 1, 3, 5);
  thief.traits = [14];
  const shot = startIntent(unitActions(s, thief).find((a) => a.id === 'sacrifice:14')!);
  assert.deepEqual(stackTargets(s, shot, cell), []);
  assert.equal(canChoose(s, shot, cell), false);
  s.active = 2;
  card(s, 'u26');
  const hostile = startIntent(cardActions(s, s.hands[2][0])[0]);
  assert.deepEqual(
    stackTargets(s, hostile, cell).map((v) => v.unit.id),
    [top.id],
  );
  assert.equal(commandFor(s, hostile, { ...cell, stackId: lower.id }), null);
});

test('02 与各类治疗者：上限治疗、死亡反应归属及显式自奶（含叠放带心）', () => {
  let s = fixture();
  const healer = add(s, 2, 1, 2, 3),
    friend = add(s, 1, 1, 3, 3);
  friend.hp = 42;
  s = strike(s, healer, friend);
  assert.equal(unit(s, friend.id).hp, 50);

  s = fixture();
  const a = add(s, 26, 1, 3, 4),
    b = add(s, 2, 2, 3, 5);
  b.hp = 1;
  s = strike(s, a, b);
  assert.equal(s.pending[0].owner, 2);
  assert.ok(commandError(s, { type: 'end' }));
  s = applyCommand(s, { type: 'react', targetId: a.id });
  assert.equal(unit(s, a.id).hp, 35);

  for (const kind of [2, 'u21', 'sage', 's4', 's6', 's14'] as Kind[]) {
    const m = fixture(),
      u = add(m, kind, 1, 3, 5);
    u.hp = 1;
    const action = unitActions(m, u).find((item) => item.id === 'self-heal');
    assert.ok(action, String(kind));
    const n = applyCommand(m, action.command);
    assert.ok(unit(n, u.id).hp > 1);
    assert.ok(unit(n, u.id).operations + unit(n, u.id).shots > 0);
  }

  const stacked = fixture(),
    under = add(stacked, 'u25', 1, 4, 5),
    top = add(stacked, 'u25', 1, 4, 5);
  under.traits = [2];
  under.group = top.group = 'healer-stack';
  installEquipment(under, 'u28');
  under.hp = 1;
  const healed = applyCommand(stacked, {
    type: 'attack',
    unitId: under.id,
    targetId: under.id,
    mode: 'heal',
  });
  assert.ok(unit(healed, under.id).hp > 1);
  assert.equal(unit(healed, top.id).hp, top.hp);
});

test('03 名刀与 03p 破碎名刀：蓄力移动、单次抵死与 3×3 计数', () => {
  let s = fixture();
  const u = add(s, 3, 1, 3, 4);
  assert.equal(getStats(s, u).actions, 0);
  s = applyCommand(s, { type: 'charge', unitId: u.id, mode: 'move' });
  assert.ok(commandError(s, { type: 'move', unitId: u.id, x: 3, y: 5 }));
  s = round(s);
  s = applyCommand(s, { type: 'move', unitId: u.id, x: 3, y: 5 });
  assert.equal(unit(s, u.id).y, 5);
  assert.equal(unit(s, u.id).charge, 0);

  s = fixture();
  const a = add(s, 26, 1, 3, 4);
  add(s, 3, 2, 4, 5);
  const friend = add(s, 1, 2, 3, 5);
  friend.hp = 1;
  s = strike(s, a, friend);
  assert.equal(unit(s, friend.id).hp, 1);
  assert.equal(unit(s, friend.id).guardUsed, true);
  s = round(s);
  s = strike(s, unit(s, a.id), unit(s, friend.id));
  assert.equal(
    s.units.some((v) => v.id === friend.id),
    false,
  );

  const p = fixture(),
    broken = add(p, '3p', 1, 4, 4);
  add(p, 5, 2, 5, 4);
  add(p, 'grave', 1, 3, 3);
  assert.equal(definition('3p').name, '破碎名刀');
  assert.equal(getStats(p, broken).attack, 25);
  assert.equal(getStats(p, broken).range, 3);
});

test('04 定炮：显式蓄力、移动保留、五层增程与穿透整路清空蓄力', () => {
  let s = fixture();
  const u = add(s, 4, 1, 2, 3),
    v = add(s, 5, 2, 2, 7);
  s = applyCommand(s, { type: 'charge', unitId: u.id, mode: 'attack' });
  s = round(s);
  assert.equal(unit(s, u.id).charge, 1);
  s = applyCommand(s, { type: 'move', unitId: u.id, x: 2, y: 4 });
  s = round(s);
  assert.equal(unit(s, u.id).charge, 1);
  s = applyCommand(s, { type: 'charge', unitId: u.id, mode: 'attack' });
  s = round(s);
  s = strike(s, unit(s, u.id), unit(s, v.id));
  assert.equal(unit(s, u.id).charge, 0);
  assert.equal(unit(s, v.id).hp, 11);

  const r = fixture(),
    cannon = add(r, 4, 1, 2, 3),
    far = add(r, 1, 2, 2, 8);
  cannon.charge = cannon.readyCharge = 4;
  assert.ok(commandError(r, { type: 'attack', unitId: cannon.id, targetId: far.id }));
  cannon.charge = cannon.readyCharge = 5;
  assert.equal(commandError(r, { type: 'attack', unitId: cannon.id, targetId: far.id }), null);

  for (const { name, job } of combatFixtures().filter((f) =>
    f.name.startsWith('cannon-piercing-'),
  )) {
    const before = structuredClone(job.state);
    for (const roll of [0, 0.99]) {
      const next = applyCommand(job.state, job.command!, () => roll);
      const actor = next.units[0];
      assert.equal(actor.charge, 0);
      assert.equal(actor.readyCharge, 0);
      assert.equal(chargeFor(actor, 4).readyCharge, 0);
      assert.equal(actor.operations, 1);
      assert.equal(next.units[1].hp < 1000, !name.endsWith('random') || roll === 0.99);
      assert.ok(next.units[2].hp < 1000);
    }
    const uncharged = structuredClone(job.state);
    chargeFor(uncharged.units[0], 4).readyCharge = 1;
    assert.throws(() => applyCommand(uncharged, job.command!), /定炮回合开始至少有2层蓄力/);
    assert.deepEqual(job.state, before);
  }
});

test('05 大肉比：震荡环免伤友军/冰冻/己基、可被敌策反、不可持策反、免疫所有钩子', () => {
  let s = fixture();
  const u = add(s, 5, 1, 4, 5),
    friend = add(s, 1, 1, 3, 4),
    enemy = add(s, 5, 2, 6, 6);
  s = applyCommand(s, { type: 'skill', unitId: u.id });
  assert.equal(unit(s, friend.id).hp, 50);
  assert.equal(unit(s, enemy.id).hp, 81);
  assert.equal(unit(s, u.id).hp, 111);
  assert.ok(commandError(s, { type: 'move', unitId: u.id, x: 4, y: 6 }));

  for (const owner of [1, 2] as const) {
    const ring = fixture();
    ring.active = owner;
    const y = owner === 1 ? 2 : 11;
    const big = add(ring, 5, owner, 4, y);
    const frozenAlly = add(ring, 1, owner, 3, y);
    frozenAlly.effects.push({ type: 'freeze', owner: other(owner), from: 0, until: 100 });
    const foe = add(ring, 1, other(owner), 6, y);
    const before = structuredClone(ring);
    const c: Command = { type: 'skill', unitId: big.id };
    const n = applyPlayerCommand(ring, owner, c);
    assert.equal(unit(n, frozenAlly.id).hp, frozenAlly.hp);
    assert.equal(n.bases[owner], ring.bases[owner]);
    assert.equal(unit(n, foe.id).hp, foe.hp - 15);
    assert.equal(n.rng, ring.rng);
    assert.deepEqual(ring, before);
    const history = dispatch(createSession(ring), c);
    assert.deepEqual(undo(history).present, ring);
    assert.deepEqual(redo(undo(history)).present, n);
    assert.deepEqual(parseSession(JSON.stringify(history)).present, n);
  }

  const conv = fixture(),
    a = add(conv, 9, 1, 3, 4),
    big = add(conv, 5, 2, 3, 6);
  assert.equal(definition(5).attack, 10);
  a.effects.push({ type: 'convert', from: conv.ply, until: conv.ply + 2, owner: 1 });
  for (const silenced of [false, true]) {
    big.silenced = silenced;
    const n = applyCommand(conv, { type: 'attack', unitId: a.id, targetId: big.id });
    assert.equal(unit(n, big.id).owner, 1);
    assert.equal(unit(n, big.id).hp, 101);
    assert.equal(
      unit(n, a.id).effects.some((e) => e.type === 'convert'),
      false,
    );
  }
  big.owner = 1;
  big.silenced = false;
  assert.ok(commandError(conv, { type: 'move', unitId: big.id, x: 4, y: 6 }));
  const charged = round(applyCommand(conv, { type: 'charge', unitId: big.id, mode: 'move' }));
  assert.equal(commandError(charged, { type: 'move', unitId: big.id, x: 4, y: 6 }), null);

  for (const inherited of [false, true])
    for (const silenced of [false, true]) {
      const noConv = fixture();
      const carrier = add(noConv, inherited ? 9 : 5, 1, 3, 4);
      if (inherited) carrier.traits = [5];
      carrier.silenced = silenced;
      add(noConv, 'archmage', 2, 8, 11); // 非法施法不能消耗反制随机数。
      const id = card(noConv, 22);
      assertAtomic(noConv, { type: 'cast', cardId: id, targetId: carrier.id }, /不能使用策反/);
      for (const position of [noConv, getPlayerView(noConv, 1).state]) {
        const action = cardActions(position, position.hands[1].find((c) => c.id === id)!)[0];
        assert.equal(canChoose(position, startIntent(action), carrier), false);
      }
      const victim = add(noConv, 1, 2, 3, 6);
      carrier.effects.push({ type: 'convert', owner: 1, from: 0, until: 100 });
      const n = applyCommand(noConv, { type: 'attack', unitId: carrier.id, targetId: victim.id });
      assert.equal(unit(n, victim.id).owner, 2);
      assert.ok(unit(n, victim.id).hp < victim.hp);
    }

  for (const kind of [7, 'u23'] as const)
    for (const silenced of [false, true]) {
      const h = fixture();
      const hook = add(h, kind, 1, 3, 4);
      hook.hookReadyAt = now(h, hook);
      hook.hookExpiresAt = now(h, hook) + 2;
      const target = add(h, 5, 2, 3, 6);
      target.silenced = silenced;
      const c: Command = {
        type: 'skill',
        unitId: hook.id,
        targetId: target.id,
        ...(kind === 7 ? { x: 4, y: 4 } : {}),
      };
      assertAtomic(h, c, /不能被钩子/);
      for (const position of [h, getPlayerView(h, 1).state]) {
        const action = unitActions(position, position.units.find((x) => x.id === hook.id)!).find(
          (x) => x.id === (kind === 7 ? 'hook' : 'superhook'),
        )!;
        assert.ok(action);
        assert.equal(canChoose(position, startIntent(action), target), false);
      }
      target.kind = 9;
      target.size = 1;
      target.traits = [5];
      assertAtomic(h, c, /不能被钩子/);
    }

  const fp = fixture();
  const formless = add(fp, 'formless', 1, 3, 4);
  const giant = add(fp, 5, 2, 3, 8);
  formless.charge = formless.readyCharge = 1;
  formless.chargeType = 'attack';
  const hit = applyCommand(fp, { type: 'attack', unitId: formless.id, targetId: giant.id });
  assert.equal(unit(hit, giant.id).hp, giant.hp - getStats(fp, formless).attack);
  assert.equal(hit.pending.length, 0);
  fp.pending.push({
    kind: 'hit-pull',
    owner: 1,
    source: structuredClone(formless),
    targetId: giant.id,
    amount: 0,
  });
  const loaded = parseSession(JSON.stringify(createSession(fp))).present;
  assert.equal(hitPullDestination(loaded, loaded.pending[0]), null);
  assert.throws(() => applyCommand(loaded, { type: 'react', mode: 'pull' }));
  assert.equal(applyCommand(loaded, { type: 'react' }).pending.length, 0);
});

test('06–13 常规单位规则：增攻、钩子、爆弹、射手、投石车、招魂、中立墓地与直线三格', () => {
  let s = fixture();
  const a = add(s, 6, 1, 3, 4),
    b = add(s, 1, 1, 4, 4),
    c = add(s, 10, 1, 2, 4);
  s = applyCommand(s, { type: 'skill', unitId: a.id });
  assert.equal(getStats(s, unit(s, b.id)).attack, 20);
  s = round(s);
  assert.equal(getStats(s, unit(s, b.id)).attack, 30);
  assert.equal(getStats(s, unit(s, c.id)).attack, 0);
  s = round(s);
  assert.equal(getStats(s, unit(s, b.id)).attack, 20);

  s = fixture();
  const hook = add(s, 7, 1, 3, 4),
    v = add(s, 1, 2, 3, 6);
  assert.equal(
    unit(applyCommand(s, { type: 'skill', unitId: hook.id, targetId: v.id, x: 4, y: 4 }), v.id).x,
    4,
  );
  v.effects.push({ type: 'immune', owner: 2, from: s.ply, until: s.ply + 2 });
  assert.equal(
    unit(applyCommand(s, { type: 'skill', unitId: hook.id, targetId: v.id, x: 4, y: 4 }), v.id).x,
    3,
  );

  s = fixture();
  const bigAlly = add(s, 5, 1, 2, 3);
  assert.equal(
    unit(applyCommand(s, { type: 'cast', cardId: card(s, 8), x: 2, y: 3 }), bigAlly.id).hp,
    111,
  );
  const t = fixture();
  assert.equal(applyCommand(t, { type: 'cast', cardId: card(t, 8), x: 4, y: 1 }).bases[1], 300);

  s = fixture();
  const archer = add(s, 9, 1, 3, 4),
    t1 = add(s, 5, 2, 3, 6),
    t2 = add(s, 1, 2, 5, 4);
  s = strike(s, archer, t1);
  assert.ok(commandError(s, { type: 'move', unitId: archer.id, x: 2, y: 4 }));
  assert.ok(commandError(s, { type: 'attack', unitId: archer.id, targetId: t1.id }));
  s = strike(s, unit(s, archer.id), unit(s, t2.id));
  assert.equal(unit(s, t2.id).hp, 40);
  assert.equal(getStats(s, unit(s, archer.id)).operationsLeft, 0);

  s = fixture();
  const mover = add(s, 9, 1, 3, 4),
    foe = add(s, 1, 2, 3, 6);
  s = applyCommand(s, { type: 'move', unitId: mover.id, x: 2, y: 4 });
  assert.ok(commandError(s, { type: 'attack', unitId: mover.id, targetId: foe.id }));

  s = fixture();
  const cat = add(s, 10, 1, 4, 10),
    ally = add(s, 9, 1, 6, 10);
  s = applyCommand(s, { type: 'attack', unitId: cat.id, targetId: 'base-2' });
  assert.equal(s.bases[2], 295);
  s = applyCommand(s, { type: 'attack', unitId: cat.id, targetId: 'base-2' });
  assert.equal(s.bases[2], 295);
  assert.equal(s.baseEffects[2].length, 1);
  s = applyCommand(s, { type: 'attack', unitId: ally.id, targetId: 'base-2' });
  assert.equal(s.bases[2], 280);
  assert.equal(s.baseEffects[2].length, 0);

  s = fixture();
  const k11 = add(s, 26, 1, 3, 4),
    u11 = add(s, 11, 2, 3, 5);
  s = strike(s, k11, u11);
  assert.equal(s.bonus[2], 1);
  assert.equal(pass(s).summonSlots, 3);

  // 12 邻近减速且亡语留中立墓地：重铸原子拒绝、不计行权、不吃策反、可被 14 射中。
  s = fixture();
  const u12 = add(s, 12, 1, 3, 4),
    killer = add(s, 26, 2, 3, 5);
  assert.equal(getStats(s, u12).actions, 1);
  assert.equal(getStats(s, u12).move, 1);
  s.active = 2;
  u12.hp = 1;
  s = strike(s, killer, u12);
  const grave = s.units.find((x) => x.kind === 'grave')!;
  assert.ok(grave && grave.id !== u12.id);
  assert.equal(grave.hp, 70);
  assert.equal(allegiance(s, grave), 0);
  s.active = 1;
  const gAlly = add(s, 1, 1, 7, 4);
  const reforge = card(s, 25);
  assertAtomic(
    s,
    { type: 'cast', cardId: reforge, mode: 'double', sacrificeIds: [grave.id, gAlly.id] },
    /友方/,
  );
  assert.ok(!deploymentRows(s, 1).includes(9));
  const restored = parseSession(JSON.stringify(createSession(s))).present;
  assert.equal(allegiance(restored, unit(restored, grave.id)), 0);
  const followup = add(s, 26, 2, 4, 4);
  followup.effects.push({ type: 'convert', owner: 2, from: s.ply, until: s.ply + 2 });
  const hitGrave = applyCommand(
    { ...s, active: 2 },
    { type: 'attack', unitId: followup.id, targetId: grave.id },
  );
  assert.equal(unit(hitGrave, grave.id).hp, 50);
  assert.equal(unit(hitGrave, grave.id).owner, 1);
  assert.equal(allegiance(hitGrave, unit(hitGrave, grave.id)), 0);
  assert.ok(unit(hitGrave, followup.id).effects.some((e) => e.type === 'convert'));

  const lane = fixture();
  const c14 = add(lane, 14, 1, 3, 4),
    sac = add(lane, 1, 1, 4, 4),
    ownGrave = add(lane, 'grave', 1, 3, 6);
  const laneHit = applyCommand(lane, {
    type: 'skill',
    unitId: c14.id,
    targetId: sac.id,
    column: 3,
  });
  assert.equal(unit(laneHit, ownGrave.id).hp, 50);

  const straight = fixture(),
    u13 = add(straight, 13, 1, 2, 3);
  assert.ok(commandError(straight, { type: 'move', unitId: u13.id, x: 4, y: 3 }));
  assert.ok(commandError(straight, { type: 'move', unitId: u13.id, x: 3, y: 5 }));
  assert.equal(commandError(straight, { type: 'move', unitId: u13.id, x: 5, y: 3 }), null);
  add(straight, 1, 1, 3, 3);
  assert.ok(commandError(straight, { type: 'move', unitId: u13.id, x: 5, y: 3 }));
});

test('14 与 15：作者数值、20 生命上限献祭、同类召唤、仅敌基地列及首击蓄力', () => {
  assert.deepEqual([definition(14).attack, definition(14).health], [5, 65]);
  assert.deepEqual([definition(15).attack, definition(15).health], [15, 35]);

  for (const hp of [65, 20, 19]) {
    const s = fixture(),
      cannon = add(s, 14, 1, 4, 4),
      sacrifice = add(s, 15, 1, 3, 4),
      enemy = add(s, 'grave', 2, 4, 6);
    cannon.maxHp = cannon.hp = hp;
    sacrifice.charge = sacrifice.readyCharge = 4;
    assert.equal(getStats(s, sacrifice).attack, 35);
    const command: Command = {
      type: 'skill',
      unitId: cannon.id,
      targetId: sacrifice.id,
      column: 4,
    };
    if (hp === 19) assertAtomic(s, command);
    else {
      const n = applyCommand(s, command);
      assert.equal(n.units.find((u) => u.id === cannon.id)?.maxHp, hp === 20 ? undefined : 45);
      assert.equal(unit(n, enemy.id).hp, 35);
      assert.equal(n.heads[2], s.heads[2]);
      assert.ok(!n.units.some((u) => u.id === sacrifice.id));
    }
  }

  const s = fixture(),
    a = add(s, 14, 1, 3, 4),
    b = add(s, 14, 1, 4, 4);
  const c: Command = { type: 'skill', unitId: a.id, targetId: b.id, mode: 'summon' };
  const after = applyCommand(s, c);
  assert.equal(after.summonSlots, 1);
  assert.equal(after.phase, 'play');
  assert.equal(unit(after, a.id).maxHp, 45);
  assert.ok(!after.units.some((u) => u.id === b.id));
  assert.equal(after.bonus[1], 0);
  assert.equal(after.heads[1], s.heads[1]);
  const original = structuredClone(after);
  after.heads[1] = 1;
  assert.throws(() => applyCommand(after, { type: 'summon', ultimate: true }));
  assert.equal(after.rng, original.rng);
  assert.equal(after.summonSlots, 1);
  after.heads[1] = 2;
  const drawn = applyCommand(after, { type: 'summon', ultimate: true }, () => 0.01);
  assert.equal(drawn.heads[1], 0);
  assert.equal(drawn.summonSlots, 0);
  assert.equal(drawn.hands[1][0].kind, 'u1');
  assert.equal(drawn.phase, 'play');
  assert.equal(round(original).summonSlots, 0);
  const ended = applyCommand(original, { type: 'end' });
  assert.equal(ended.summonSlots, 2);
  assert.equal(ended.bonus[1], 0);
  const session = dispatch(createSession(s), c);
  assert.deepEqual(redo(undo(session)).present, session.present);
  assert.deepEqual(parseSession(JSON.stringify(session)).present, session.present);

  const friend = add(s, 9, 1, 2, 4);
  assert.throws(() =>
    applyCommand(s, { type: 'skill', unitId: a.id, targetId: friend.id, mode: 'summon' }),
  );
  assert.throws(() =>
    applyCommand(s, { type: 'skill', unitId: a.id, targetId: friend.id, column: 3 }),
  );
  assert.throws(() =>
    applyCommand(s, { type: 'skill', unitId: a.id, targetId: a.id, mode: 'summon' }),
  );
  const enemy = add(s, 'grave', 2, 3, 6);
  const both = applyCommand(s, { type: 'skill', unitId: a.id, targetId: b.id, column: 3 });
  assert.equal(both.summonSlots, 1);
  assert.equal(unit(both, enemy.id).hp, 65);
  const normal = applyCommand(s, { type: 'skill', unitId: a.id, targetId: friend.id, column: 3 });
  assert.equal(normal.summonSlots, 0);
  assert.equal(unit(normal, enemy.id).hp, 60);

  for (const owner of [1, 2] as const) {
    const lane = fixture();
    lane.active = owner;
    const y = owner === 1 ? 10 : 4;
    const cannon = add(lane, 14, owner, 5, y);
    const sacrifice = add(lane, 1, owner, 4, y);
    const base = { x: 5, y: owner === 1 ? 13 : 1 };
    let command: Command | null = null;
    for (const position of [lane, getPlayerView(lane, owner).state]) {
      const action = unitActions(position, position.units.find((u) => u.id === cannon.id)!).find(
        (x) => x.id === 'sacrifice',
      )!;
      assert.ok(action);
      const first = startIntent(action);
      assert.ok(canChoose(position, first, sacrifice));
      const second = advanceIntent(first, sacrifice, position);
      assert.ok(canChoose(position, second, base));
      command = commandFor(position, second, base);
      assert.equal(command?.column, 5);
    }
    assert.ok(command);
    const n = applyPlayerCommand(lane, owner, command);
    assert.equal(
      n.bases[other(owner)],
      lane.bases[other(owner)] - getStats(lane, sacrifice).attack,
    );
    assert.equal(unit(n, cannon.id).maxHp, cannon.maxHp - 20);
    assert.ok(!n.units.some((u) => u.id === sacrifice.id));
    const blocker = add(lane, 1, other(owner), 5, owner === 1 ? 11 : 3);
    const blocked = applyPlayerCommand(lane, owner, command);
    assert.equal(blocked.bases[other(owner)], lane.bases[other(owner)]);
    assert.equal(unit(blocked, blocker.id).hp, blocker.hp - getStats(lane, sacrifice).attack);
    lane.units = lane.units.filter((u) => u.id !== blocker.id);
    cannon.y = owner === 1 ? 9 : 5;
    sacrifice.y = cannon.y;
    assertAtomic(lane, command, /没有射程内/);
  }

  // 15 逐层蓄力、上限 4、仅首击吃蓄力、移动保留、免疫清空。
  let acc = fixture();
  const u15 = add(acc, 15, 1, 3, 4);
  for (let layer = 1; layer <= 4; layer++) {
    acc = applyCommand(acc, { type: 'charge', unitId: u15.id, mode: 'attack' });
    const stats = getStats(acc, unit(acc, u15.id));
    assert.equal(stats.attack, 15 + layer * 5);
    assert.equal(stats.range, 2 + layer);
    assert.ok(commandError(acc, { type: 'charge', unitId: u15.id, mode: 'attack' }));
    acc = round(acc);
  }
  assert.ok(commandError(acc, { type: 'charge', unitId: u15.id, mode: 'attack' }));
  assert.ok(commandError(acc, { type: 'skill', unitId: u15.id, mode: 'attack' }));

  const f15 = fixture(),
    a15 = add(f15, 15, 1, 3, 4),
    b15 = add(f15, 'grave', 2, 3, 6);
  a15.charge = a15.readyCharge = 4;
  let n15 = applyCommand(f15, { type: 'attack', unitId: a15.id, targetId: b15.id });
  assert.equal(unit(n15, b15.id).hp, 35);
  assert.equal(unit(n15, a15.id).charge, 0);
  assert.equal(getStats(n15, unit(n15, a15.id)).range, 2);
  n15 = applyCommand(n15, { type: 'attack', unitId: a15.id, targetId: b15.id });
  assert.equal(unit(n15, b15.id).hp, 20);
  assert.equal(
    unit(applyCommand(f15, { type: 'move', unitId: a15.id, x: 4, y: 4 }), a15.id).charge,
    4,
  );
  b15.effects.push({ type: 'immune', from: f15.ply, until: f15.ply + 2, owner: 2 });
  const immune = applyCommand(f15, { type: 'attack', unitId: a15.id, targetId: b15.id });
  assert.equal(unit(immune, b15.id).hp, 70);
  assert.equal(unit(immune, a15.id).charge, 0);
  b15.effects = [];
  b15.y = 9;
  const long = applyCommand(f15, { type: 'attack', unitId: a15.id, targetId: b15.id });
  assert.ok(commandError(long, { type: 'attack', unitId: a15.id, targetId: b15.id }));
  a15.effects.push({ type: 'execute', from: f15.ply, until: f15.ply + 2, owner: 1 });
  assert.equal(
    unit(applyCommand(f15, { type: 'attack', unitId: a15.id, targetId: b15.id }), a15.id).charge,
    0,
  );
});

test('17 / 17p：1/5 条件抽牌、正伤害包独立 50% 免疫与普通池改判', () => {
  for (const [roll, kind] of [
    [0.199999, 17],
    [0.2, '17p'],
    [0.999, '17p'],
  ] as const) {
    const s = createGame(1);
    let count = 0;
    const n = applyCommand(s, { type: 'summon' }, (cuts) => {
      if (count++ === 0) {
        assert.equal(cuts.length, 27);
        return 16.5 / 26;
      }
      assert.deepEqual(cuts, [0, 0.2, 1]);
      return roll;
    });
    assert.equal(n.hands[1][0].kind, kind);
    assert.equal(count, 2);
    assert.equal(n.hands[1][0].expiresAt, kind === 17 ? n.turns[1] + 100 : undefined);
    assert.deepEqual(parseSession(JSON.stringify(createSession(n))).present, n);
  }
  const d = definition('17p');
  assert.deepEqual(
    [d.name, d.attack, d.health, d.range, d.actions, d.move],
    ['小金耶', 10, 25, 5, 1, 1],
  );

  for (const kind of ['attack', 'spell', 'skill', 'status', 'collision', 'reflect'] as const) {
    const s = fixture(),
      u = add(s, '17p', 1, 3, 4);
    let rolls = 0;
    const source: Source = { owner: 2, kind };
    withRandomSource(
      s,
      (cuts) => {
        assert.deepEqual(cuts, [0, 0.5, 1]);
        return rolls++ === 0 ? 0.4999 : 0.5;
      },
      () => {
        assert.equal(damage(s, asTarget(u), 7, source, resolution()), 0);
        assert.equal(damage(s, asTarget(u), 7, source, resolution()), 7);
        assert.equal(damage(s, asTarget(u), 0, source, resolution()), 0);
      },
    );
    assert.equal(rolls, 2);
    assert.equal(u.hp, 18);
    u.silenced = true;
    withRandomSource(
      s,
      () => {
        throw new Error('silenced passive must not roll');
      },
      () => damage(s, asTarget(u), 3, source),
    );
    assert.equal(u.hp, 15);
    u.silenced = false;
    u.effects.push({ type: 'immune', from: s.ply, until: s.ply + 2, owner: 1 });
    withRandomSource(
      s,
      () => {
        throw new Error('guaranteed immunity must not roll');
      },
      () => damage(s, asTarget(u), 3, source),
    );
    assert.equal(u.hp, 15);
  }

  const s = fixture(),
    mage = add(s, 'u13', 1, 2, 4),
    id = card(s, '17p');
  const n = applyCommand(s, { type: 'reroll', unitId: mage.id, cardId: id }, (cuts) => {
    assert.equal(cuts.length, 27);
    return 0.01;
  });
  assert.equal(n.hands[1][0].kind, 1);
  const a = add(s, 14, 1, 3, 5),
    b = add(s, '17p', 2, 3, 6);
  a.attackBonus = -5;
  applyCommand(s, { type: 'attack', unitId: a.id, targetId: b.id }, () => {
    throw new Error('zero damage must not roll');
  });
});

test('16、17–26 常规单位规则：反伤、路障、20 亡语两分支、21 蓄力技、23 独行侠、24/25/26 及冰冻被动', () => {
  let s = fixture();
  const u9 = add(s, 9, 1, 2, 4),
    mirror = add(s, 16, 1, 3, 4),
    enemy = add(s, 5, 2, 3, 5);
  mirror.hp = 5;
  s = strike(s, u9, mirror);
  assert.equal(s.pending[0].amount, 5);
  s = applyCommand(s, { type: 'react', targetId: enemy.id });
  assert.equal(unit(s, enemy.id).hp, 106);

  s = fixture();
  const wallMaker = add(s, 19, 1, 3, 4);
  s = applyCommand(s, { type: 'skill', unitId: wallMaker.id, x: 4, y: 4 });
  assert.equal(s.units.filter((v) => v.kind === 'wall').length, 1);
  assert.equal(round(s).units.filter((v) => v.kind === 'wall').length, 0);

  // 20 亡语确定性及分布两分支（含法术反伤归基地）
  for (const deny of [true, false]) {
    const r = fixture(),
      u = add(r, 26, 1, 3, 4),
      v = add(r, 20, 2, 3, 5);
    r.rng = seedFor(deny ? 0 : 0.5, deny ? 0.5 : 1);
    const n = strike(r, u, v);
    assert.equal(n.heads[1], deny ? 6 : 7);
    assert.equal(unit(n, u.id).hp, deny ? 55 : 35);
  }
  for (const spell of [false, true]) {
    const r = fixture(),
      attacker = add(r, 26, 1, 3, 4),
      runner = add(r, 20, 2, 3, 5);
    const c: Command = spell
      ? { type: 'cast', cardId: card(r, 8), x: 3, y: 5 }
      : { type: 'attack', unitId: attacker.id, targetId: runner.id };
    const before = structuredClone(r);
    const result = distribution(r, c);
    assert.equal(result.sampled, false);
    assert.deepEqual(
      result.outcomes.map((o) => o.weight),
      [0.5, 0.5],
    );
    const denied = result.outcomes.find((o) => o.state.heads[1] === 6)!.state;
    const reflected = result.outcomes.find((o) => o.state.heads[1] === 7)!.state;
    assert.equal(spell ? denied.bases[1] : unit(denied, attacker.id).hp, spell ? 300 : 55);
    assert.equal(spell ? reflected.bases[1] : unit(reflected, attacker.id).hp, spell ? 280 : 35);
    assert.deepEqual(r, before);
  }

  s = fixture();
  const u21 = add(s, 21, 1, 2, 3),
    t21 = add(s, 5, 2, 5, 8);
  s = round(applyCommand(s, { type: 'charge', unitId: u21.id, mode: 'skill' }));
  s = round(applyCommand(s, { type: 'charge', unitId: u21.id, mode: 'skill' }));
  s = applyCommand(s, { type: 'skill', unitId: u21.id, x: 5, y: 6, targetId: t21.id });
  assert.equal(unit(s, u21.id).hp, 25);
  assert.equal(unit(s, t21.id).hp, 81);
  assert.equal(unit(s, u21.id).operations, 1);

  // 22 策反后次己回合行动（含独行侠），23 独行侠初始休眠连动与八邻域禁区
  s = fixture();
  const conv = add(s, 9, 1, 3, 4),
    lone = add(s, 23, 2, 3, 6);
  conv.effects.push({ type: 'convert', owner: 1, from: s.ply, until: s.ply + 2 });
  s = strike(s, conv, lone);
  assert.equal(unit(s, lone.id).owner, 1);
  assert.equal(getStats(s, unit(s, lone.id)).operationsLeft, 0);
  assert.equal(getStats(round(s), unit(round(s), lone.id)).operationsLeft, 1);

  let l = fixture();
  l = applyCommand(l, { type: 'deploy', cardId: card(l, 23), x: 4, y: 5 });
  const lid = l.units[0].id;
  assert.equal(getStats(l, unit(l, lid)).sleeping, true);
  l = round(l);
  assert.equal(getStats(l, unit(l, lid)).sleeping, true);
  for (let i = 0; i < 4; i++) {
    l = round(l);
    assert.equal(getStats(l, unit(l, lid)).remaining, 6);
    l = applyCommand(l, { type: 'move', unitId: lid, x: 4 + (i % 2), y: 6 });
    assert.equal(getStats(l, unit(l, lid)).operationsLeft, 0);
  }
  const zone = fixture(),
    center = add(zone, 23, 1, 4, 5);
  for (let dx = -1; dx <= 1; dx++)
    for (let dy = -1; dy <= 1; dy++) {
      if (!dx && !dy) continue;
      const p = { x: center.x + dx, y: center.y + dy },
        ghost = template(9, 1, 0, p);
      assert.equal(canPlace(zone, ghost, p, true), false);
      assert.equal(canPlace(zone, ghost, p), false);
      assert.equal(canPlace(zone, { ...ghost, owner: 2 }, p), true);
    }

  // 24 正面限伤、25 双半血献祭、26 击杀循环成长、绕路路径快照
  const shield = fixture(),
    sa = add(shield, 26, 1, 3, 4),
    sb = add(shield, 24, 2, 3, 6);
  assert.equal(unit(strike(shield, sa, sb), sb.id).hp, 40);
  sa.x = 1;
  sa.y = 6;
  assert.equal(unit(strike(shield, sa, sb), sb.id).hp, 30);

  const r25 = fixture(),
    a25 = add(r25, 1, 1, 2, 4),
    b25 = add(r25, 1, 1, 3, 4),
    id25 = card(r25, 25);
  a25.hp = b25.hp = 25;
  assert.ok(
    commandError(r25, {
      type: 'cast',
      cardId: id25,
      mode: 'double',
      sacrificeIds: [a25.id, a25.id],
    }),
  );
  const after25 = applyCommand(r25, {
    type: 'cast',
    cardId: id25,
    mode: 'double',
    sacrificeIds: [a25.id, b25.id],
  });
  assert.equal(after25.units.length, 0);
  assert.equal(after25.hands[1].length, 2);

  let grow = fixture();
  const u26 = add(grow, 26, 1, 3, 4);
  for (let i = 0; i < 4; i++) {
    unit(grow, u26.id).operations = 0;
    const v = add(grow, 'wall', 2, 3, 5);
    v.hp = 1;
    grow = strike(grow, unit(grow, u26.id), v);
  }
  assert.equal(unit(grow, u26.id).maxHp, 65);
  assert.equal(getStats(grow, unit(grow, u26.id)).attack, 25);
  assert.equal(getStats(grow, unit(grow, u26.id)).range, 5);

  const detour = fixture(),
    du = add(detour, 26, 1, 1, 2),
    dv = add(detour, 1, 2, 3, 2);
  add(detour, 1, 2, 2, 2);
  assert.equal(attackPath(detour, du, asTarget(dv), 2), null);
  const p = strike(detour, du, dv).events.find((e) => e.type === 'attack')!.path!;
  assert.equal(p.length, 5);
  assert.equal(
    p.some((pt) => pt.x === 2 && pt.y === 2),
    false,
  );

  // 冻结后被动（U03 反制与 U13 改判）继续生效，主动命令仍被阻止
  const fc = fixture(),
    counter = add(fc, 'u3', 2, 8, 10),
    victim = add(fc, 1, 2, 3, 7);
  addEffect(fc, counter, 'freeze', 1, 0, 2);
  fc.rng = seedFor(0, 1 / 3);
  const blocked = applyCommand(fc, { type: 'cast', cardId: card(fc, 8), x: 3, y: 7 });
  assert.equal(unit(blocked, victim.id).hp, 50);
  assert.ok(blocked.events.some((e) => e.text === '法术反制'));
  blocked.active = 2;
  assertAtomic(blocked, { type: 'move', unitId: counter.id, x: 8, y: 9 });
  const fr = fixture(),
    mage = add(fr, 'u13', 1, 3, 4);
  addEffect(fr, mage, 'freeze', 2, 0, 2);
  card(fr, 8);
  const reroll = cardActions(fr, fr.hands[1][0]).find(
    (x) => x.command.type === 'reroll' && x.command.unitId === mage.id,
  )!;
  assert.ok(reroll);
  assert.equal(commandError(fr, reroll.command), null);
});
