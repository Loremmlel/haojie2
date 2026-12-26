import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ULTIMATE_POOL,
  allegiance,
  applyCommand,
  asTarget,
  attackPath,
  commandError,
  createGame,
  createSession,
  definition,
  dispatch,
  expansionAnchors,
  getStats,
  has,
  inspectCommand,
  parseSession,
  redo,
  undo,
  unitActions,
  validState,
  type Command,
  type GameState,
  type Kind,
} from '../../src/engine';
import { addEffect } from '../../src/engine/core/state';
import { addUnit } from '../../src/engine/setup/deployment';
import { draw } from '../../src/engine/setup/summoning';
import { damage, kill, resolution } from '../../src/engine/commands/combat';
import { withRandomSource } from '../../src/engine/core/random';
import { installEquipment } from '../../src/engine/setup/equipment';
import { candidateGroups } from '../../src/ai/planning/candidates';
import {
  advanceIntent,
  canChoose,
  commandFor,
  startIntent,
} from '../../src/ui/game/interaction/selection';
import { add, card, fixture, pass, round, seedFor, strike, unit } from '../helpers';

function rejected(s: GameState, c: Command) {
  const before = structuredClone(s);
  assert.ok(commandError(s, c), JSON.stringify(c));
  assert.throws(() => applyCommand(s, c));
  assert.deepEqual(s, before, '非法命令不能修改状态或消耗随机数');
}

function readyRunner(s: GameState, kind: 'u12' | 'u12p', x = 2, y = 5) {
  const u = add(s, kind, 1, x, y);
  u.charge = u.readyCharge = 1;
  u.chargeType = 'move';
  return u;
}

function fixtureWith(...units: any[]) {
  const s = fixture();
  s.units = structuredClone(units);
  return s;
}

test('终极召唤先扣人头再揭示，28 终极池确定性覆盖 U01–U28 与 U12p', () => {
  let s = createGame(7);
  s.heads[1] = 2;
  s = applyCommand(s, { type: 'summon', ultimate: true });
  assert.equal(s.heads[1], 0);
  assert.equal(s.summonSlots, 1);
  assert.ok(s.hands[1].every((c) => definition(c.kind).tier !== 'normal'));
  assert.ok(commandError(s, { type: 'summon', ultimate: true }));
  s = applyCommand(s, { type: 'summon' });
  assert.equal(s.summonSlots, 0);
  assert.ok(commandError(s, { type: 'summon' }));

  // 确定性遍历终极池全部 28 个切分点与 U12 的二次分支，替代大量随机抽样。
  const kinds = new Set<Kind>();
  for (let i = 0; i < ULTIMATE_POOL.length; i++) {
    for (const subRoll of [0.05, 0.9]) {
      const poolState = fixture();
      let step = 0;
      const drawn = withRandomSource(
        poolState,
        () => (step++ === 0 ? (i + 0.5) / ULTIMATE_POOL.length : subRoll),
        () => draw(poolState, 1, 1, true),
      );
      for (const c of drawn) kinds.add(c.kind);
    }
  }
  for (let n = 1; n <= 28; n++) assert.ok(kinds.has(`u${n}` as Kind), `U${n} 必须可达`);
  assert.ok(kinds.has('u12p'));
});

test('U01–U06：自带冲锋暴击、蓄力增攻、反制、沉默眩晕、寒冰法杖、冰冻与十字浩劫', () => {
  for (const [low, high, amount] of [
    [0, 0.2, 100],
    [0.2, 0.2 + 1 / 3, 60],
    [0.2 + 1 / 3, 1, 30],
  ]) {
    const s = fixture(),
      u = add(s, 'u1', 1, 3, 4),
      v = add(s, 5, 2, 3, 6);
    s.rng = seedFor(low, high);
    assert.equal(unit(strike(s, u, v), v.id).hp, 111 - amount);
  }
  const u1Deploy = fixture();
  assert.equal(
    getStats(
      applyCommand(u1Deploy, { type: 'deploy', cardId: card(u1Deploy, 'u1'), x: 2, y: 4 }),
      applyCommand(u1Deploy, { type: 'deploy', cardId: card(u1Deploy, 'u1'), x: 2, y: 4 }).units[0],
    ).operationsLeft,
    1,
  );

  let s = fixture();
  const u2 = add(s, 'u2', 1, 3, 4),
    v2 = add(s, 5, 2, 3, 7);
  s = round(applyCommand(s, { type: 'charge', unitId: u2.id, mode: 'attack' }));
  s = round(applyCommand(s, { type: 'move', unitId: u2.id, x: 3, y: 5 }));
  assert.equal(getStats(s, unit(s, u2.id)).attack, 30);
  s = strike(s, unit(s, u2.id), unit(s, v2.id));
  assert.equal(unit(s, v2.id).hp, 81);
  assert.equal(unit(s, u2.id).charge, 0);

  const c3 = fixture();
  add(c3, 'u3', 2, 8, 12);
  const t3 = add(c3, 1, 1, 3, 4);
  c3.rng = seedFor(0, 1 / 3);
  const n3 = applyCommand(c3, { type: 'cast', cardId: card(c3, 17), targetId: t3.id });
  assert.equal(unit(n3, t3.id).effects.length, 0);
  assert.equal(n3.hands[1].length, 0);
  assert.ok(n3.events.some((e) => e.text === '法术反制'));

  let s4 = fixture();
  const u4 = add(s4, 'u4', 1, 3, 4),
    v4 = add(s4, 11, 2, 3, 6);
  s4 = strike(s4, u4, v4);
  assert.ok(unit(s4, v4.id).silenced);
  assert.ok(has(s4, unit(s4, v4.id), 'stun'));
  assert.equal(getStats(s4, unit(s4, v4.id)).attack, 20);
  kill(s4, unit(s4, v4.id), { owner: 1, unit: u4, kind: 'attack' });
  assert.equal(s4.bonus[2], 0);

  const s5 = fixture(),
    mage = add(s5, 'u6', 1, 3, 4),
    notMage = add(s5, 'u3', 1, 4, 4),
    staff = card(s5, 'u5');
  assert.ok(commandError(s5, { type: 'equip', cardId: staff, targetId: notMage.id }));
  const n5 = applyCommand(s5, { type: 'equip', cardId: staff, targetId: mage.id });
  assert.equal(getStats(n5, unit(n5, mage.id)).attack, 10);
  assert.equal(getStats(n5, unit(n5, mage.id)).range, 6);

  let fr = fixture();
  const fm = add(fr, 'u6', 1, 2, 4),
    fv = add(fr, 1, 2, 3, 4),
    ff = add(fr, 26, 2, 4, 4);
  fr = applyCommand(fr, { type: 'equip', cardId: card(fr, 'u5'), targetId: fm.id });
  fr = strike(fr, unit(fr, fm.id), unit(fr, fv.id));
  assert.equal(allegiance(fr, unit(fr, fv.id)), 2);
  assert.equal(getStats(fr, unit(fr, fv.id)).operationsLeft, 0);
  assert.ok(attackPath(fr, unit(fr, ff.id), asTarget(unit(fr, fm.id)), 2));
  fr.active = 2;
  assert.ok(commandError(fr, { type: 'attack', unitId: ff.id, targetId: fv.id }));
  assert.equal(unit(fr, fv.id).hp, 40);

  let u6 = fixture();
  const m6 = add(u6, 'u6', 1, 2, 4),
    v6 = add(u6, 5, 2, 3, 5);
  u6 = strike(u6, m6, v6);
  assert.equal(unit(u6, v6.id).hp, 111);
  assert.ok(has(u6, unit(u6, v6.id), 'burn'));
  assert.equal(unit(pass(u6), v6.id).hp, 106);

  const cross = fixture(),
    cu = add(cross, 'u6', 1, 4, 4),
    center = add(cross, 5, 2, 4, 6),
    arm = add(cross, 1, 2, 6, 6);
  cu.charge = cu.readyCharge = 1;
  cu.chargeType = 'skill';
  const afterCross = applyCommand(cross, { type: 'skill', unitId: cu.id, x: 4, y: 6 });
  assert.equal(unit(afterCross, center.id).hp, 31);
  assert.equal(unit(afterCross, arm.id).hp, 30);
  assert.equal(unit(afterCross, cu.id).hp, 45);
  assert.ok(unit(afterCross, cu.id).onceUsed);
});

test('U07 巨大化：敌方回合免费、四方向锚点、预览合法占位、孤立克隆与栈禁令', () => {
  let s = fixture();
  const u = add(s, 'u7', 1, 2, 3),
    v = add(s, 1, 1, 6, 5);
  u.operations = 1;
  s = applyCommand(s, { type: 'skill', unitId: u.id, targetId: v.id });
  assert.equal(unit(s, u.id).operations, 1);
  assert.equal(getStats(s, unit(s, u.id)).attack, 10);
  assert.equal(unit(s, u.id).hp, 80);
  assert.equal(unit(s, v.id).size, 2);
  assert.equal(unit(s, v.id).hp, 55);
  assert.ok(commandError(s, { type: 'skill', unitId: u.id, targetId: v.id }));

  for (const [x, y] of [
    [5, 6],
    [6, 6],
    [5, 7],
    [6, 7],
  ]) {
    const g = fixture(),
      bw = add(g, 'u7', 1, 2, 3),
      enemy = add(g, 1, 2, 6, 7);
    g.active = 2;
    g.phase = 'summon';
    g.summonSlots = 2;
    bw.operations = 1;
    assert.equal(expansionAnchors(g, enemy).length, 4);
    const c: Command = { type: 'skill', unitId: bw.id, targetId: enemy.id, x, y };
    const session = dispatch(createSession(g), c),
      n = session.present;
    assert.deepEqual([unit(n, enemy.id).x, unit(n, enemy.id).y, unit(n, enemy.id).size], [x, y, 2]);
    assert.equal(unit(n, enemy.id).hp, 55);
    assert.equal(unit(n, bw.id).hp, 80);
    assert.equal(unit(n, bw.id).operations, 1);
    assert.equal(n.summonSlots, 2);
    assert.ok(validState(n));
    assert.deepEqual(parseSession(JSON.stringify(session)).present, n);
    assert.deepEqual(undo(session).present, g);
    assert.deepEqual(redo(undo(session)).present, n);
    rejected(n, c);
  }

  const p = fixture(),
    bw = add(p, 'u7', 1, 1, 3),
    enemy = add(p, 1, 2, 6, 7);
  add(p, 1, 1, 5, 6);
  addUnit(p, 's1', 2, { x: 7, y: 7 });
  const c: Command = { type: 'skill', unitId: bw.id, targetId: enemy.id };
  assert.deepEqual(expansionAnchors(p, enemy), [{ x: 5, y: 7 }]);
  rejected(p, { ...c, x: 5, y: 6 });
  rejected(p, { ...c, x: 6, y: 7 });
  const a = unitActions(p, bw).find((x) => x.id === 'giant')!;
  let intent = startIntent(a);
  assert.ok(canChoose(p, intent, enemy));
  intent = advanceIntent(intent, enemy, p);
  assert.ok(canChoose(p, intent, { x: 5, y: 7 }));
  assert.equal(canChoose(p, intent, { x: 6, y: 7 }), false);
  assert.deepEqual(commandFor(p, intent, { x: 5, y: 7 }), { ...c, x: 5, y: 7 });
  const blocked = add(p, 1, 1, 5, 8);
  assert.equal(canChoose(p, startIntent(a), enemy), false);
  blocked.x = 3;
  blocked.y = 1;
  const nearBase = add(p, 1, 1, 4, 1);
  rejected(p, { ...c, targetId: nearBase.id, x: 4, y: 1 });
  rejected(p, { ...c, x: 9, y: 13 });

  const solo = fixture(),
    g2 = add(solo, 'u7', 1, 1, 3),
    clone = add(solo, 'u25', 1, 4, 4);
  clone.group = 'batch';
  assert.equal(
    unit(applyCommand(solo, { type: 'skill', unitId: g2.id, targetId: clone.id }), clone.id).size,
    2,
  );
  add(solo, 'u25', 1, 4, 4);
  assert.ok(commandError(solo, { type: 'skill', unitId: g2.id, targetId: clone.id }));
});

test('U08–U11：吸血暴击成长、烈焰风暴清理区域、狂怒正伤害计数与破败首击吸血', () => {
  let s = fixture();
  const u8 = add(s, 'u8', 1, 3, 4),
    v8 = add(s, 5, 2, 3, 6);
  u8.hp = 30;
  s.rng = seedFor(0.8, 1);
  s = strike(s, u8, v8);
  assert.equal(unit(s, u8.id).hp, 32);
  assert.equal(unit(s, v8.id).hp, 101);
  u8.kills = 4;
  u8.operations = 0;
  u8.mode = 'none';
  u8.shots = 0;
  v8.hp = 1;
  const n8 = strike(fixtureWith(u8, v8), u8, v8);
  assert.equal(unit(n8, u8.id).kills, 5);
  assert.equal(getStats(n8, unit(n8, u8.id)).range, 5);

  let s9 = fixture();
  const v9 = add(s9, 5, 2, 3, 7);
  s9 = applyCommand(s9, { type: 'cast', cardId: card(s9, 'u9'), mode: 'row', row: 7 });
  assert.equal(unit(s9, v9.id).hp, 71);
  s9 = round(s9);
  assert.equal(unit(s9, v9.id).hp, 31);
  assert.equal(s9.hazards.length, 0);

  const s10 = fixture(),
    u10 = add(s10, 'u10', 2, 3, 5),
    ctx = resolution();
  damage(s10, asTarget(u10), 5, { owner: 1, kind: 'status' }, ctx);
  assert.equal(getStats(s10, u10).attack, 20);
  addEffect(s10, u10, 'immune', 2, 0, 2);
  damage(s10, asTarget(u10), 15, { owner: 1, kind: 'attack' }, ctx);
  assert.equal(getStats(s10, u10).attack, 20);

  let s11 = fixture();
  const u11 = add(s11, 9, 1, 3, 4),
    a11 = add(s11, 5, 2, 3, 6),
    b11 = add(s11, 1, 2, 5, 4);
  u11.hp = 20;
  s11 = applyCommand(s11, { type: 'equip', cardId: card(s11, 'u11'), targetId: u11.id });
  assert.equal(unit(s11, u11.id).hp, 20);
  assert.equal(unit(s11, u11.id).maxHp, 70);
  s11 = strike(s11, unit(s11, u11.id), unit(s11, a11.id));
  assert.equal(unit(s11, u11.id).hp, 35);
  s11 = strike(s11, unit(s11, u11.id), unit(s11, b11.id));
  assert.equal(unit(s11, u11.id).hp, 35);
});

test('敌方小BW先前停在空地，本回合被击退到地标后仍能正常交接回合', () => {
  let s = createGame(13417, 'shrine');
  const play = (command: Command) => {
    s = applyCommand(s, command);
  };
  const begin = () => {
    play({ type: 'summon' });
    play({ type: 'summon' });
    play({ type: 'begin' });
  };
  const deploy = (kind: Kind, x: number, y: number) => {
    const selected = s.hands[s.active].find((c) => c.kind === kind);
    assert.ok(selected);
    play({ type: 'deploy', cardId: selected.id, x, y });
  };
  play({ type: 'choose-shrine', player: 1, shrineKind: 's1' });
  play({ type: 'choose-shrine', player: 2, shrineKind: 's11' });
  deploy('s1', 4, 6);
  play({ type: 'finish-shrine-setup' });
  play({ type: 'finish-shrine-setup' });
  begin();
  deploy('u12p', 6, 5);
  deploy('u13', 1, 2);
  const runner = s.units.find((v) => v.kind === 'u12p')!.id;
  play({ type: 'charge', unitId: runner, mode: 'move' });
  play({ type: 'end' });
  begin();
  deploy('u20', 8, 6);
  const mage = s.units.find((v) => v.kind === 'u20')!.id;
  play({ type: 'end' });
  begin();
  deploy('u23', 1, 3);
  deploy('u20', 1, 4);
  play({ type: 'move', unitId: runner, x: 6, y: 6 });
  play({ type: 'end' });
  begin();
  deploy('u2', 1, 11);
  play({ type: 'attack', unitId: mage, targetId: runner, direction: 'left' });
  assert.ok(validState(s));
  assert.equal(unit(s, runner).x, 4);
  assert.equal(unit(s, runner).mode, 'move');
  assert.equal(s.transitUnitId, undefined);
  rejected(s, { type: 'move', unitId: runner, x: 4, y: 5 });
  assert.equal(inspectCommand(s, { type: 'end' }).status, 'available');
  play({ type: 'end' });
  assert.equal(s.active, 1);
  assert.equal(s.phase, 'summon');
  assert.equal(unit(s, runner).mode, 'none');
  assert.ok(validState(s));
});

test('SZF 最后一步和免费弹出只完成一次移动，靴子只奖励一次', () => {
  for (const lethal of [true, false]) {
    let s = fixture();
    const runner = readyRunner(s, 'u12');
    runner.equipment = ['u16'];
    const victim = add(s, lethal ? 2 : 1, 2, 7, 5);
    if (lethal) victim.hp = 10;
    for (let x = 3; x <= 7; x++) s = applyCommand(s, { type: 'move', unitId: runner.id, x, y: 5 });
    assert.deepEqual(
      s.pending.map((r) => r.kind),
      lethal ? ['bounce', 'death-shot'] : ['bounce'],
    );
    assert.equal(unit(s, runner.id).operations, lethal ? 1 : 0);
    assert.equal(unit(s, runner.id).moves, 0);
    assert.ok(validState(s));
    // 最后一撞清空原格时，已有 v2 存档会在弹出前完成移动并结算靴子。
    const resumed = JSON.parse(JSON.stringify(s));
    const next = applyCommand(resumed, { type: 'react', x: 7, y: 6 });
    assert.deepEqual(next, applyCommand(s, { type: 'react', x: 7, y: 6 }));
    const u = unit(next, runner.id);
    assert.deepEqual([u.mode, u.operations, u.bonusAttacks, u.charge], ['none', 1, 1, 0]);
    assert.deepEqual(
      next.pending.map((r) => r.kind),
      lethal ? ['death-shot'] : [],
    );
    assert.ok(validState(next));
  }
});

test('U12 / U12p 冲撞：免费弹出、连撞基地、穿行友栈/地标/双基地及穿行者所有权隔离', () => {
  let s = fixture();
  const u = readyRunner(s, 'u12', 2, 4),
    v = add(s, 5, 2, 3, 4);
  s = applyCommand(s, { type: 'move', unitId: u.id, x: 3, y: 4 });
  assert.equal(unit(s, v.id).hp, 81);
  assert.equal(s.pending[0].kind, 'bounce');
  assert.equal(unit(s, u.id).moves, 4);
  s = applyCommand(s, { type: 'react', x: 3, y: 3 });
  assert.equal(unit(s, u.id).moves, 4);
  assert.equal(unit(s, u.id).y, 3);
  assert.equal(s.pending.length, 0);

  let baseHit = fixture();
  const ub = readyRunner(baseHit, 'u12', 4, 12);
  baseHit = applyCommand(baseHit, { type: 'move', unitId: ub.id, x: 5, y: 12 });
  baseHit = applyCommand(baseHit, { type: 'move', unitId: ub.id, x: 5, y: 13 });
  assert.equal(baseHit.bases[2], 270);
  baseHit = applyCommand(baseHit, { type: 'react', x: 4, y: 13 });
  assert.equal(baseHit.pending.length, 0);
  assert.equal(unit(baseHit, ub.id).moves, 3);

  let lock = fixture();
  const ul = readyRunner(lock, 'u12p', 2, 4),
    vl = add(lock, 5, 2, 3, 4),
    friend = add(lock, 9, 1, 7, 4);
  lock = applyCommand(lock, { type: 'move', unitId: ul.id, x: 3, y: 4 });
  assert.equal(unit(lock, vl.id).hp, 81);
  assert.ok(commandError(lock, { type: 'end' }));
  assert.ok(commandError(lock, { type: 'move', unitId: friend.id, x: 8, y: 4 }));
  lock = applyCommand(lock, { type: 'move', unitId: ul.id, x: 3, y: 3 });
  lock = applyCommand(lock, { type: 'finish-mode', unitId: ul.id });
  assert.equal(unit(lock, ul.id).mode, 'none');

  for (const kind of ['u12p', 'u12'] as const) {
    let t = fixture();
    const runner = readyRunner(t, kind, 2, 7),
      a = add(t, 'u25', 1, 3, 7),
      b = add(t, 'u25', 1, 3, 7);
    a.group = b.group = 'pass-stack';
    installEquipment(a, 'u28');
    addUnit(t, 's1', 1, { x: 4, y: 7 });
    const resident = add(t, 1, 1, 4, 7);
    t = applyCommand(t, { type: 'move', unitId: runner.id, x: 3, y: 7 });
    assert.ok(validState(t));
    assert.deepEqual(parseSession(JSON.stringify(createSession(t))).present, t);
    rejected(t, { type: 'finish-mode', unitId: runner.id });
    rejected(t, { type: 'end' });
    t = applyCommand(t, { type: 'move', unitId: runner.id, x: 4, y: 7 });
    assert.equal(unit(t, resident.id).hp, resident.hp);
    t = applyCommand(t, { type: 'move', unitId: runner.id, x: 5, y: 7 });
    t = applyCommand(t, { type: 'finish-mode', unitId: runner.id });
    assert.equal(unit(t, runner.id).operations, 1);
    assert.ok(validState(t));
  }

  for (const y of [1, 13]) {
    let t = fixture();
    const runner = readyRunner(t, 'u12p', 4, y);
    t = applyCommand(t, { type: 'move', unitId: runner.id, x: 5, y });
    assert.ok(validState(t));
    rejected(t, { type: 'finish-mode', unitId: runner.id });
    t = applyCommand(t, { type: 'move', unitId: runner.id, x: 6, y });
    assert.equal(commandError(t, { type: 'finish-mode', unitId: runner.id }), null);
  }
  let endStep = fixture();
  const r = readyRunner(endStep, 'u12p', 2, 5),
    blocker = add(endStep, 1, 2, 7, 5);
  for (let x = 3; x <= 6; x++)
    endStep = applyCommand(endStep, { type: 'move', unitId: r.id, x, y: 5 });
  rejected(endStep, { type: 'move', unitId: r.id, x: 7, y: 5 });
  assert.equal(unit(endStep, blocker.id).hp, 50);

  for (const active of [1, 2] as const) {
    const t = fixture();
    t.active = active;
    const other = active === 1 ? 2 : 1;
    const stationary = add(t, 'u12p', other, 4, 6);
    stationary.mode = 'move';
    stationary.moves = 1;
    stationary.hp = stationary.maxHp = 1000;
    const mover = add(t, 'u12p', active, 3, 6);
    mover.charge = mover.readyCharge = 1;
    mover.chargeType = 'move';
    const entered = applyCommand(t, { type: 'move', unitId: mover.id, x: 4, y: 6 });
    assert.equal(unit(entered, stationary.id).mode, 'move');
    assert.equal(unit(entered, mover.id).mode, 'move');
    rejected(entered, { type: 'end' });
    rejected(entered, { type: 'finish-mode', unitId: mover.id });
    rejected(entered, { type: 'move', unitId: stationary.id, x: 5, y: 6 });
    const escape: Command = { type: 'move', unitId: mover.id, x: 5, y: 6 };
    assert.equal(commandError(entered, escape), null);
    const commands = candidateGroups(entered, 'hard').flatMap((group) => group.commands);
    assert.ok(commands.some((cmd) => cmd.type === 'move' && cmd.unitId === mover.id));
    assert.ok(commands.every((cmd) => cmd.unitId !== stationary.id));
    const escaped = applyCommand(entered, escape);
    assert.ok(validState(escaped));
    assert.equal(commandError(escaped, { type: 'end' }), null);
    assert.equal(applyCommand(escaped, { type: 'end' }).active, other);
  }

  for (const size of [1, 2] as const)
    for (const reversed of [false, true]) {
      const t = fixture();
      const stationary = add(t, 'u12p', 1, 4, 6);
      stationary.size = size;
      stationary.mode = 'move';
      stationary.moves = 1;
      const mover = readyRunner(t, 'u12p', 3, 6);
      if (reversed) t.units.reverse();
      const entered = applyCommand(t, { type: 'move', unitId: mover.id, x: 4, y: 6 });
      assert.equal(entered.transitUnitId, mover.id);
      assert.equal(t.transitUnitId, undefined);
      rejected(entered, { type: 'move', unitId: stationary.id, x: 4, y: 5 });
      rejected(entered, { type: 'end' });
      const restored: GameState = JSON.parse(JSON.stringify(entered));
      assert.ok(validState(restored));
      const escaped = applyCommand(restored, { type: 'move', unitId: mover.id, x: 3, y: 6 });
      assert.equal(escaped.transitUnitId, undefined);
      assert.equal(unit(escaped, stationary.id).moves, 1);
      assert.equal(commandError(escaped, { type: 'end' }), null);
    }
});

test('U14–U18：灵魂虹吸、免疫塔、神速靴、冲锋号令八回合寿命与厚脸皮之王反击边界', () => {
  let s14 = fixture();
  const u14 = add(s14, 'u14', 1, 5, 4),
    victim = add(s14, 5, 2, 5, 7);
  assert.equal(u14.hp, 40);
  s14.bases[1] = 250;
  s14 = applyCommand(s14, {
    type: 'skill',
    unitId: u14.id,
    targetId: victim.id,
    secondId: 'base-1',
  });
  assert.equal(unit(s14, u14.id).operations, 1);
  assert.equal(s14.siphons.length, 1);
  s14 = pass(s14);
  assert.equal(unit(s14, victim.id).hp, 91);
  assert.equal(s14.bases[1], 270);
  unit(s14, victim.id).y = 11;
  s14.phase = 'play';
  s14.summonSlots = 0;
  const f = add(s14, 1, 2, 8, 11);
  s14 = applyCommand(s14, { type: 'move', unitId: f.id, x: 8, y: 12 });
  assert.equal(s14.siphons.length, 0);

  const selfSiphon = fixture(),
    sm = add(selfSiphon, 'u14', 1, 5, 4);
  const sc: Command = { type: 'skill', unitId: sm.id, targetId: sm.id, secondId: 'base-1' };
  let sn = applyCommand(selfSiphon, sc);
  unit(sn, sm.id).operations = 0;
  rejected(sn, sc);
  addEffect(sn, unit(sn, sm.id), 'freeze', 2, 0, 2);
  sn = pass(sn);
  assert.equal(sn.siphons.length, 1);
  assert.equal(sn.bases[1], 300);

  const outRange = fixture(),
    om = add(outRange, 'u14', 1, 2, 5),
    ot = add(outRange, 1, 1, 7, 5);
  let on = applyCommand(outRange, {
    type: 'skill',
    unitId: om.id,
    targetId: om.id,
    secondId: ot.id,
  });
  on = applyCommand(on, { type: 'move', unitId: ot.id, x: 8, y: 5 });
  assert.equal(on.siphons.length, 0);

  const hornSiphon = fixture(),
    hm = add(hornSiphon, 'u14', 1, 3, 5),
    ht = add(hornSiphon, 1, 2, 4, 5);
  const hc: Command = { type: 'skill', unitId: hm.id, targetId: ht.id, secondId: hm.id };
  let hn = applyCommand(hornSiphon, hc);
  hn = applyCommand(hn, { type: 'cast', cardId: card(hn, 'u17'), targetId: hm.id });
  assert.equal(unit(hn, hm.id).operations, 0);
  rejected(hn, hc);

  const s15 = fixture(),
    tower = add(s15, 'u15', 2, 6, 7),
    v15 = add(s15, 1, 2, 4, 6);
  const n15 = applyCommand(s15, { type: 'cast', cardId: card(s15, 8), x: 4, y: 6 });
  assert.equal(unit(n15, v15.id).hp, 50);
  assert.equal(unit(n15, tower.id).maxHp, 45);

  let s16 = fixture();
  const u16 = add(s16, 9, 1, 3, 4),
    a16 = add(s16, 5, 2, 3, 6),
    b16 = add(s16, 1, 2, 5, 4);
  s16 = applyCommand(s16, { type: 'equip', cardId: card(s16, 'u16'), targetId: u16.id });
  s16 = applyCommand(s16, { type: 'move', unitId: u16.id, x: 2, y: 4 });
  s16 = strike(s16, unit(s16, u16.id), unit(s16, a16.id));
  s16 = strike(s16, unit(s16, u16.id), unit(s16, b16.id));
  assert.equal(unit(s16, u16.id).operations, 1);
  assert.equal(unit(s16, u16.id).bonusAttacks, 0);
  assert.ok(commandError(s16, { type: 'move', unitId: u16.id, x: 1, y: 4 }));

  let s17 = fixture();
  const deployId = card(s17, 9),
    execId = card(s17, 18),
    hornId = card(s17, 'u17'),
    enemy17 = add(s17, 5, 2, 3, 6);
  s17 = applyCommand(s17, { type: 'deploy', cardId: deployId, x: 3, y: 4 });
  const fresh = s17.units.find((u) => u.kind === 9)!;
  s17 = applyCommand(s17, { type: 'cast', cardId: execId, targetId: fresh.id });
  s17 = applyCommand(s17, { type: 'cast', cardId: hornId, targetId: fresh.id });
  assert.equal(getStats(s17, unit(s17, fresh.id)).remaining, 2);
  s17 = strike(s17, unit(s17, fresh.id), unit(s17, enemy17.id));
  assert.equal(unit(s17, enemy17.id).hp, enemy17.hp - 10);
  assert.ok(unit(s17, fresh.id).effects.some((e) => e.type === 'execute'));
  assert.equal(definition('u17').spell, 8);

  let life = fixture();
  const lu = add(life, 9, 1, 2, 4),
    lh = card(life, 'u17');
  for (let i = 0; i < 7; i++) life = round(life);
  assert.ok(life.hands[1].some((c) => c.id === lh));
  assert.doesNotThrow(() => applyCommand(life, { type: 'cast', cardId: lh, targetId: lu.id }));
  life = round(life);
  assert.equal(
    life.hands[1].some((c) => c.id === lh),
    false,
  );
  assert.throws(() => applyCommand(life, { type: 'cast', cardId: lh, targetId: lu.id }));

  const s18 = fixture(),
    low = add(s18, 9, 1, 3, 4),
    king = add(s18, 'u18', 2, 3, 6);
  assert.equal(unit(strike(s18, low, king), king.id).hp, 50);
  const duel = fixture(),
    k1 = add(duel, 'u18', 1, 3, 4),
    k2 = add(duel, 'u18', 2, 3, 6);
  const afterDuel = strike(duel, k1, k2);
  assert.ok(afterDuel.events.length < 30);
  assert.equal(unit(afterDuel, k1.id).hp, 35);
  assert.equal(unit(afterDuel, k2.id).hp, 35);

  const dot = fixture(),
    cover = add(dot, 'u25', 1, 2, 4),
    source = add(dot, 'u25', 1, 2, 4),
    k = add(dot, 'u18', 2, 2, 7);
  k.effects.push({
    type: 'burn',
    owner: 1,
    sourceId: source.id,
    from: 0,
    until: 100,
    amount: 5,
  });
  const before = structuredClone(dot);
  const ended = applyCommand(dot, { type: 'end' });
  assert.equal(ended.active, 2);
  assert.equal(unit(ended, k.id).hp, k.hp - 5);
  assert.equal(unit(ended, source.id).hp, source.hp);
  assert.equal(unit(ended, cover.id).hp, cover.hp);
  assert.ok(!ended.events.some((e) => e.type === 'attack' && e.unitId === k.id));
  assert.deepEqual(dot, before);
});

test('U19 复活：去装备/增益、消耗末次 5 血上限不送人头，且先校验记录与落点', () => {
  let s = fixture();
  const mage = add(s, 'u19', 1, 3, 4),
    first = add(s, 1, 1, 5, 4),
    second = add(s, 9, 1, 5, 5);
  first.equipment = ['u11'];
  kill(s, first, { owner: 2, kind: 'spell' });
  kill(s, second, { owner: 2, kind: 'spell' });
  s = round(s);
  s = applyCommand(s, { type: 'skill', unitId: mage.id, deathId: s.deaths[0].id, x: 4, y: 4 });
  const revived1 = s.units.find((u) => u.kind === 1)!;
  assert.equal(revived1.maxHp, 50);
  assert.deepEqual(revived1.equipment, []);
  assert.equal(unit(s, mage.id).maxHp, 5);
  assert.ok(s.deaths[0].revived);

  s = round(s);
  assert.ok(unitActions(s, unit(s, mage.id)).some((a) => a.id === 'revive'));
  const before = structuredClone(s);
  const played = dispatch(createSession(s), {
    type: 'skill',
    unitId: mage.id,
    deathId: s.deaths[1].id,
    x: 4,
    y: 5,
  });
  const after = played.present;
  assert.ok(!after.units.some((u) => u.id === mage.id));
  const revived2 = after.units.find((u) => u.kind === 9)!;
  assert.ok(revived2);
  assert.equal(revived2.hp, revived2.maxHp);
  assert.equal(getStats(after, revived2).sleeping, true);
  assert.equal(after.deaths[1].revived, true);
  assert.equal(after.deaths.filter((d) => d.kind === 'u19').length, 1);
  assert.deepEqual(after.heads, before.heads);
  assert.deepEqual(after.rng, before.rng);
  assert.deepEqual(s, before);
  assert.deepEqual(undo(played).present, before);
  assert.deepEqual(redo(undo(played)).present, after);

  const inv = fixture(),
    m = add(inv, 'u19', 1, 3, 4);
  m.hp = m.maxHp = 5;
  inv.deaths.push(
    { id: 'recent', kind: 1, owner: 1, ply: inv.ply - 1, revived: false },
    { id: 'used', kind: 1, owner: 1, ply: inv.ply - 1, revived: true },
    { id: 'old', kind: 1, owner: 1, ply: inv.ply - 5, revived: false },
    { id: 'enemy', kind: 1, owner: 2, ply: inv.ply - 1, revived: false },
    { id: 'current', kind: 1, owner: 1, ply: inv.ply, revived: false },
  );
  for (const choice of [
    { deathId: 'recent', x: 9, y: 12 },
    { deathId: 'recent', x: 3, y: 4 },
    ...['used', 'old', 'enemy', 'current', 'missing'].map((deathId) => ({ deathId, x: 4, y: 4 })),
  ])
    rejected(inv, { type: 'skill', unitId: m.id, ...choice });
});

test('U20–U27：击退推挤撞墙、U21 治疗、U22 小屋排除 20 与自毁、超级钩子、冰痕、八克隆、心灵之火与矿工', () => {
  let s = fixture();
  const u20 = add(s, 'u20', 1, 3, 4),
    v20 = add(s, 1, 2, 3, 6);
  assert.equal(unit(strike(s, u20, v20), v20.id).y, 8);
  const push = fixture(),
    pa = add(push, 'u20', 1, 3, 4),
    pb = add(push, 1, 2, 3, 6),
    pf = add(push, 1, 2, 3, 7);
  const pushed = strike(push, pa, pb);
  assert.equal(unit(pushed, pb.id).y, 7);
  assert.equal(unit(pushed, pf.id).y, 8);
  const wall = fixture(),
    wa = add(wall, 'u20', 1, 3, 10),
    wb = add(wall, 1, 2, 3, 12);
  const slammed = strike(wall, wa, wb);
  assert.equal(unit(slammed, wb.id).hp, 15);
  assert.equal(unit(slammed, wb.id).y, 12);

  let s21 = fixture();
  const u21 = add(s21, 'u21', 1, 3, 4),
    v21 = add(s21, 1, 1, 4, 4);
  v21.hp = 10;
  s21 = strike(s21, u21, v21);
  assert.equal(unit(s21, v21.id).hp, 35);
  kill(s21, unit(s21, u21.id), { owner: 2, kind: 'spell' });
  assert.equal(unit(s21, v21.id).hp, 50);

  // U22 小屋不被普通 20 / 墓地循环触发，上限归零移除，王城保留 20 触发
  for (const kind of [20, 'u20', 1, 'grave'] as const) {
    const h = fixture(),
      hut = add(h, 'u22', 2, 3, 6),
      attacker = add(h, 26, 1, 3, 4),
      victim = add(h, kind, 2, 3, 5);
    victim.hp = 1;
    const next = applyCommand(
      h,
      { type: 'attack', unitId: attacker.id, targetId: victim.id },
      () => 0,
    );
    assert.equal(next.pending.length, kind === 20 || kind === 'grave' ? 0 : 1);
    if (!next.pending.length) {
      assert.equal(unit(next, hut.id).maxHp, 50);
      continue;
    }
    const spawned = applyCommand(next, { type: 'react', x: 3, y: 5 });
    const child = spawned.units.find((u) => u.kind === 20)!;
    assert.ok(child && child.id !== victim.id);
    assert.deepEqual([getStats(spawned, child).attack, child.hp, child.maxHp], [20, 20, 20]);
    assert.equal(unit(spawned, hut.id).maxHp, 40);
    unit(spawned, child.id).hp = 1;
    const followup = add(spawned, 26, 1, 4, 4);
    assert.equal(
      applyCommand(spawned, { type: 'attack', unitId: followup.id, targetId: child.id }, () => 0)
        .pending.length,
      0,
    );
  }
  const cityCheck = fixture();
  add(cityCheck, 'citadel', 2, 3, 6);
  const ca = add(cityCheck, 26, 1, 3, 4),
    cr = add(cityCheck, 20, 2, 3, 5);
  assert.equal(
    applyCommand(cityCheck, { type: 'attack', unitId: ca.id, targetId: cr.id }, () => 0).pending
      .length,
    1,
  );
  const spendLast = fixture(),
    hutLast = add(spendLast, 'u22', 1, 3, 4),
    vLast = add(spendLast, 1, 1, 3, 5);
  hutLast.hp = hutLast.maxHp = 10;
  kill(spendLast, vLast, { owner: 2, kind: 'spell' });
  const afterSpend = applyCommand(spendLast, { type: 'react', x: 3, y: 5 });
  assert.ok(!afterSpend.units.some((u) => u.id === hutLast.id));
  assert.ok(afterSpend.units.some((u) => u.kind === 20));

  let s23 = fixture();
  const u23 = add(s23, 'u23', 1, 3, 4),
    v23 = add(s23, 1, 2, 3, 6),
    far = add(s23, 1, 2, 8, 12);
  v23.hp = 10;
  s23 = strike(s23, u23, v23);
  assert.ok(commandError(s23, { type: 'skill', unitId: u23.id, targetId: far.id }));
  s23 = round(s23);
  s23 = applyCommand(s23, { type: 'skill', unitId: u23.id, targetId: far.id });
  assert.deepEqual([unit(s23, far.id).x, unit(s23, far.id).y], [3, 5]);
  assert.ok(commandError(s23, { type: 'attack', unitId: u23.id, targetId: far.id }));

  let s24 = fixture();
  const u24 = add(s24, 'u24', 1, 4, 4),
    v24 = add(s24, 1, 2, 4, 8);
  s24 = applyCommand(s24, { type: 'skill', unitId: u24.id, x: 4, y: 8 });
  assert.equal(has(s24, unit(s24, v24.id), 'freeze'), false);
  s24 = round(s24);
  assert.ok(has(s24, unit(s24, v24.id), 'freeze'));
  assert.equal(unit(pass(s24), v24.id).hp, 40);

  let s25 = fixture();
  const killer = add(s25, 26, 1, 3, 4);
  for (let i = 0; i < 8; i++) add(s25, 'u25', 2, 3, 6).group = 'eight';
  for (let i = 0; i < 8; i++) {
    unit(s25, killer.id).operations = 0;
    const victim = s25.units.find((v) => v.kind === 'u25')!;
    s25 = strike(s25, unit(s25, killer.id), victim);
    assert.equal(s25.heads[1], i === 7 ? 7 : 6);
  }
  assert.equal(unit(s25, killer.id).kills, 1);

  const stack = fixture(),
    su = add(stack, 26, 1, 3, 4),
    sa = add(stack, 'u25', 2, 3, 6),
    sb = add(stack, 'u25', 2, 3, 6);
  sa.group = sb.group = 'g';
  assert.ok(commandError(stack, { type: 'attack', unitId: su.id, targetId: sb.id }));
  const blasted = applyCommand(stack, { type: 'cast', cardId: card(stack, 8), x: 3, y: 6 });
  assert.equal(blasted.units.filter((u) => u.kind === 'u25').length, 0);
  assert.equal(blasted.heads[1], 7);

  let s26 = fixture();
  const u26 = add(s26, 1, 1, 3, 4);
  s26 = applyCommand(s26, { type: 'cast', cardId: card(s26, 'u26'), targetId: u26.id });
  assert.equal(getStats(s26, unit(s26, u26.id)).attack, 50);
  damage(s26, asTarget(unit(s26, u26.id)), 7, { owner: 2, kind: 'status' });
  assert.equal(getStats(s26, unit(s26, u26.id)).attack, 43);

  let s27 = fixture();
  s27 = applyCommand(s27, { type: 'deploy', cardId: card(s27, 'u27'), x: 5, y: 11 });
  const miner = s27.units[0];
  s27 = round(s27);
  s27 = applyCommand(s27, { type: 'move', unitId: miner.id, x: 4, y: 11 });
  s27 = applyCommand(s27, { type: 'attack', unitId: miner.id, targetId: 'base-2' });
  assert.equal(s27.bases[2], 290);
  assert.equal(unit(s27, miner.id).operations, 2);
  assert.equal(getStats(round(s27), unit(round(s27), miner.id)).operationLimit, 1);
});

test('U28 炎魔之心与炎魔之王：装备限制、替换不叠加血量、直线/弯折穿透路径、非法路径与 craft 兼容', () => {
  let s = fixture();
  const id = card(s, 'u28'),
    mage = add(s, 'u6', 1, 3, 4),
    charge = card(s, 'u1');
  assert.ok(commandError(s, { type: 'equip', cardId: id, targetId: mage.id }));
  s = applyCommand(s, { type: 'deploy', cardId: charge, x: 4, y: 4 });
  const u = s.units.find((v) => v.kind === 'u1')!;
  assert.ok(commandError(s, { type: 'equip', cardId: id, targetId: u.id }));
  s = round(s);
  s = applyCommand(s, { type: 'equip', cardId: id, targetId: u.id });
  assert.equal(unit(s, u.id).maxHp, 55);

  // 普通随从次回合可装炎魔之心；冲锋部署当回合即使施放冲锋号令也不可装备
  let ord = fixture();
  const oCard = card(ord, 1),
    oHeart = card(ord, 'u28');
  ord = applyCommand(ord, { type: 'deploy', cardId: oCard, x: 3, y: 4 });
  const ou = ord.units[0];
  ord = round(ord);
  ord = applyCommand(ord, { type: 'equip', cardId: oHeart, targetId: ou.id });
  assert.deepEqual(unit(ord, ou.id).equipment, ['u28']);

  let ch = fixture();
  const cId = card(ch, 1),
    chHeart = card(ch, 'u28'),
    horn = card(ch, 'u17');
  ch = applyCommand(ch, { type: 'deploy', cardId: cId, x: 3, y: 4, charge: true });
  const cu = ch.units[0];
  assert.ok(commandError(ch, { type: 'equip', cardId: chHeart, targetId: cu.id }));
  ch = applyCommand(ch, { type: 'cast', cardId: horn, targetId: cu.id });
  assert.ok(commandError(ch, { type: 'equip', cardId: chHeart, targetId: cu.id }));
  assert.equal(commandError(round(ch), { type: 'equip', cardId: chHeart, targetId: cu.id }), null);

  let rep = fixture();
  const carrier = add(rep, 1, 1, 3, 4);
  for (const weapon of ['u28', 'u28', 'u16', 'u28'] as Kind[]) {
    rep = applyCommand(rep, { type: 'equip', cardId: card(rep, weapon), targetId: carrier.id });
    assert.deepEqual(unit(rep, carrier.id).equipment, [weapon]);
    assert.equal(unit(rep, carrier.id).maxHp, 50 + (weapon === 'u28' ? 5 : 0));
  }

  let ray = fixture();
  const ru = add(ray, 26, 1, 3, 3),
    ra = add(ray, 1, 2, 3, 4),
    rb = add(ray, 1, 2, 3, 6);
  ray = applyCommand(ray, { type: 'equip', cardId: card(ray, 'u28'), targetId: ru.id });
  ray = strike(ray, unit(ray, ru.id), unit(ray, rb.id));
  assert.equal(unit(ray, ra.id).hp, 30);
  assert.equal(unit(ray, rb.id).hp, 30);
  assert.ok(has(ray, unit(ray, ra.id), 'burn'));
  assert.ok(has(ray, unit(ray, rb.id), 'burn'));

  // 弯折自选穿透路径、大体型单次命中、非法路径原子拒绝
  const bent = fixture(),
    bc = add(bent, 26, 1, 2, 5),
    first = add(bent, 1, 2, 3, 5),
    last = add(bent, 1, 2, 4, 6),
    outside = add(bent, 1, 2, 5, 6),
    friend = add(bent, 1, 1, 3, 6);
  installEquipment(bc, 'u28');
  const path = [
    { x: 2, y: 5 },
    { x: 3, y: 5 },
    { x: 3, y: 6 },
    { x: 4, y: 6 },
  ];
  const original = structuredClone(bent);
  let i = startIntent(unitActions(bent, bc).find((a) => a.id === 'attack-path')!);
  for (const p of path) {
    assert.ok(canChoose(bent, i, p));
    assert.equal(commandFor(bent, i, p), null);
    i = advanceIntent(i, p, bent);
  }
  assert.deepEqual(bent, original);
  assert.ok(i.kind === 'select');
  const nb = applyCommand(bent, i.draft);
  for (const v of [first, last]) {
    assert.equal(unit(nb, v.id).hp, 30);
    assert.ok(has(nb, unit(nb, v.id), 'burn'));
  }
  assert.equal(unit(nb, friend.id).hp, 50);
  assert.equal(unit(nb, outside.id).hp, 50);
  assert.equal(unit(nb, bc.id).shots, 0);
  assert.equal(unit(nb, bc.id).operations, 1);
  assert.deepEqual(nb.events.filter((e) => e.type === 'attack').at(-1)!.path, path);

  const big = fixture(),
    bg = add(big, 26, 1, 2, 5),
    giant = add(big, 5, 2, 3, 5);
  installEquipment(bg, 'u28');
  const afterBig = applyCommand(big, {
    type: 'attack',
    unitId: bg.id,
    path: [
      { x: 2, y: 5 },
      { x: 3, y: 5 },
      { x: 4, y: 5 },
    ],
  });
  assert.equal(unit(afterBig, giant.id).hp, 91);
  assert.equal(unit(afterBig, giant.id).effects.filter((e) => e.type === 'burn').length, 1);

  const bad = fixture(),
    badC = add(bad, 26, 1, 4, 12),
    badE = add(bad, 1, 2, 6, 13);
  installEquipment(badC, 'u28');
  for (const invalidPath of [
    [],
    [
      { x: 4, y: 12 },
      { x: 6, y: 13 },
    ],
    [
      { x: 3, y: 12 },
      { x: 4, y: 12 },
    ],
    [
      { x: 4, y: 12 },
      { x: 4, y: 13 },
      { x: 4, y: 12 },
    ],
    [
      { x: 4, y: 12 },
      { x: 4, y: 13 },
      { x: 5, y: 13 },
      { x: 6, y: 13 },
    ],
    [
      { x: 4, y: 12 },
      { x: 4.5, y: 12 },
    ],
    [
      { x: 4, y: 12 },
      { x: 4, y: 11 },
      { x: 4, y: 10 },
      { x: 4, y: 9 },
      { x: 4, y: 8 },
      { x: 4, y: 7 },
    ],
  ])
    rejected(bad, { type: 'attack', unitId: badC.id, targetId: badE.id, path: invalidPath });

  // 三颗炎魔之心通过旧 craft 别名合成炎魔之王，炎魔之王穿栈并溅射
  const craft = fixture(),
    ids = [card(craft, 'u28'), card(craft, 'u28'), card(craft, 'u28')],
    start = { ...craft, phase: 'synthesis' as const, summonSlots: 2 },
    crafted = applyCommand(start, { type: 'craft', cardIds: ids, x: 2, y: 4 });
  assert.deepEqual(
    crafted,
    applyCommand(start, { type: 'synthesize', recipeId: 'firelord', materialIds: ids, x: 2, y: 4 }),
  );
  assert.equal(crafted.hands[1].length, 0);
  assert.equal(crafted.units[0].kind, 'firelord');
  assert.ok(commandError(crafted, { type: 'end' }));
  assert.throws(() => definition('shantie' as any));

  const lordState = fixture(),
    lord = add(lordState, 'firelord', 1, 3, 4),
    la = add(lordState, 'u25', 2, 3, 6),
    lb = add(lordState, 'u25', 2, 3, 6),
    splash = add(lordState, 1, 2, 4, 6);
  la.group = lb.group = 'g';
  la.hp = la.maxHp = lb.hp = lb.maxHp = 100;
  const fired = pass(lordState);
  assert.equal(unit(fired, la.id).hp, 20);
  assert.equal(unit(fired, lb.id).hp, 20);
  assert.equal(unit(fired, splash.id).hp, 40);
  assert.ok(commandError(lordState, { type: 'attack', unitId: lord.id, targetId: la.id }));
});
