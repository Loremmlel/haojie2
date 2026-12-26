import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyCommand,
  createGame,
  createSession,
  dispatch,
  undo,
  redo,
  validState,
  parseSession,
  unitActions,
  getStats,
  inspectCommand,
  type Player,
  type Kind,
} from '../../src/engine';
import { observe, decisionOwner } from '../../src/ai/observation';
import { decide } from '../../src/ai/planning/search';
import { Arena } from '../../src/match/arena';
import type { Difficulty } from '../../src/ai/types';
import { chargeFor } from '../../src/engine/core/traits';
import { add, card, fixture, round, unit } from '../helpers';

test('3.0 hidden commitment and Jade parity do not alter opponent observation, fingerprint input or AI choice', () => {
  const original = createGame(90, 'shrine');
  original.shrineDraft!.offers[1] = ['s9', 's8', 's2'];
  for (const humanFirst of [true, false]) {
    const side: Player = humanFirst ? 1 : 2,
      ai: Player = side === 1 ? 2 : 1;
    original.shrineDraft!.offers[side] = ['s9', 's8', 's2'];
    const states = [
      { kind: 's9' as Kind, parity: 'odd' as const },
      { kind: 's9' as Kind, parity: 'even' as const },
      { kind: 's8' as Kind, parity: 'odd' as const },
    ].map((choice) =>
      applyCommand(original, {
        type: 'choose-shrine',
        player: side,
        shrineKind: choice.kind,
        parity: choice.parity,
      }),
    );
    const observations = states.map((s) => observe(s, ai));
    assert.deepEqual(observations[0], observations[1]);
    assert.deepEqual(observations[0], observations[2]);
    assert.equal('rng' in observations[0], false);
    assert.equal('log' in observations[0], false);
    assert.equal(observations[0].shrineDraft!.choices[side], undefined);
    for (const difficulty of ['easy', 'medium', 'hard', 'extreme'] as const) {
      const moves = observations.map(
        (o) => decide(o, ai, difficulty, { mode: 'work', simulations: 240 }).command,
      );
      assert.deepEqual(moves[0], moves[1]);
      assert.deepEqual(moves[0], moves[2]);
      assert.ok(moves[0]);
      assert.ok(validState(applyCommand(states[0], moves[0]!)));
    }
  }
});

test('3.0 drafting persists and undo/redo restores secret commitment, reveal and PRNG exactly', () => {
  const s = createGame(90, 'shrine'),
    session = createSession(s);
  const committed = dispatch(session, {
    type: 'choose-shrine',
    player: 1,
    shrineKind: 's8',
  });
  assert.deepEqual(parseSession(JSON.stringify(committed)), committed);
  const revealed = dispatch(committed, {
    type: 'choose-shrine',
    player: 2,
    shrineKind: 's13',
  });
  assert.deepEqual(undo(revealed).present, committed.present);
  assert.deepEqual(redo(undo(revealed)).present, revealed.present);
  const broken = structuredClone(revealed);
  broken.present.shrineDraft!.choices[1] = { kind: 'laoqian' };
  assert.throws(() => parseSession(JSON.stringify(broken)), /损坏/);
  const legacy = createSession(createGame(7));
  assert.deepEqual(parseSession(JSON.stringify(legacy)), legacy);
});

test('3.0 inherited charge resources are independent from each other and native identity', () => {
  let s = fixture();
  const u = add(s, 's5', 1, 3, 4);
  u.traits = ['u2', 'u6'];
  for (const ability of ['u2', 'u6'] as Kind[]) {
    const action = unitActions(s, unit(s, u.id)).find(
      (a) => a.command.type === 'charge' && a.command.ability === ability,
    )!;
    assert.ok(action);
    s = applyCommand(s, action.command);
    s = round(s);
  }
  const v = unit(s, u.id);
  assert.equal(v.kind, 's5');
  assert.equal(v.charge, 0);
  assert.equal(chargeFor(v, 'u2').charge, 1);
  assert.equal(chargeFor(v, 'u6').charge, 1);
  assert.equal(getStats(s, v).attack, 35);
  assert.ok(validState(s));
  const action = unitActions(s, v).find(
    (a) => a.command.type === 'skill' && a.command.ability === 'u6',
  )!;
  s = applyCommand(s, { ...action.command, x: 3, y: 6 });
  assert.ok(unit(s, u.id).abilityUsage?.u6?.once);
  assert.equal(chargeFor(unit(s, u.id), 'u2').charge, 1);
});

test('继承动作只扩展技能与蓄力，保持重复能力顺序且不查询完整投影属性', () => {
  const s = fixture(),
    u = add(s, 's5', 1, 3, 4);
  u.traits = [3, 'u2', 6, 'u6', 6, 'sage', 'u7'];
  const before = structuredClone(s);
  const actions = unitActions(s, u, (position, piece) => {
    assert.equal(piece, u);
    return getStats(position, piece);
  });
  assert.deepEqual(
    actions.filter((a) => a.command.ability !== undefined).map((a) => a.id),
    [
      'charge-move:3',
      'charge-attack:u2',
      'buff:6',
      'charge-skill:u6',
      'cross:u6',
      'buff:6',
      'charge-move:u7',
      'giant:u7',
    ],
  );
  assert.ok(
    actions
      .filter((a) => a.command.ability !== undefined)
      .every((a) => a.command.unitId === u.id && ['skill', 'charge'].includes(a.command.type)),
  );
  assert.deepEqual(s, before);
});

test('3.0 Laoqian self-selection also covers rerolls and reforge without crossing pools', () => {
  let s = fixture();
  s.auras = { 1: [{ kind: 'laoqian' }], 2: [] };
  const mage = add(s, 'u13', 1, 3, 4),
    id = card(s, 25);
  s = applyCommand(s, {
    type: 'cast',
    cardId: id,
    mode: 'single',
    chosenKind: 1,
  });
  assert.equal(s.hands[1][0].kind, 1);
  assert.equal(s.auras![1][0].usedPly, s.ply);
  assert.equal(s.summonSlots, 0);
  s = round(s);
  const drawn = card(s, 'u1');
  s.hands[1].find((c) => c.id === drawn)!.summonPool = 'ultimate';
  s = applyCommand(s, {
    type: 'reroll',
    cardId: drawn,
    unitId: mage.id,
    chosenKind: 'u21',
  });
  assert.equal(s.hands[1].at(-1)!.kind, 'u21');
  assert.ok(validState(s));
});

test('强夺的武器和攻击后被动在本次命中后生效，穿透中反伤离场仍保持随机边界', () => {
  const s = fixture(),
    thief = add(s, 's5', 1, 4, 6),
    first = add(s, 's12', 2, 4, 7);
  thief.hp = 25;
  first.hp = 5;
  first.equipment = ['u11'];
  const attack = { type: 'attack', unitId: thief.id, targetId: first.id } as const;
  assert.equal(inspectCommand(s, attack).status, 'uncertain');
  const stolen = unit(
    applyCommand(s, attack, () => 0),
    thief.id,
  );
  assert.equal(stolen.hp, 30);
  assert.equal(stolen.weaponFirstUsed, true);
  assert.equal(stolen.extraOperations, 1);

  thief.equipment = ['u28'];
  thief.hp = 9;
  first.equipment = [];
  const rear = add(s, 'slayer', 2, 4, 8);
  const command = { ...attack, targetId: rear.id };
  const before = structuredClone(s);
  let rolls = 0;
  const after = applyCommand(s, command, () => {
    rolls++;
    return 0;
  });
  assert.equal(rolls, 1);
  assert.deepEqual(
    after.units.map((u) => u.id),
    [rear.id],
  );
  assert.equal(
    after.events.some((event) => event.text?.includes('先攻')),
    false,
  );
  assert.deepEqual(s, before);
});

test('3.0 inherited fractional movement has a selectable charge, not an unpayable movement lock', () => {
  let s = fixture();
  const u = add(s, 's5', 1, 3, 4);
  u.traits = [3];
  const action = unitActions(s, u).find(
    (a) => a.command.type === 'charge' && a.command.ability === 3,
  );
  assert.ok(action);
  s = applyCommand(s, action.command);
  s = round(s);
  s = applyCommand(s, { type: 'move', unitId: u.id, x: 3, y: 5 });
  assert.equal(unit(s, u.id).y, 5);
  assert.equal(chargeFor(unit(s, u.id), 3).charge, 0);
});

test('3.0 神龛四档固定预算冒烟对局使用真实 RNG 与公开观察顺利推进', () => {
  let seed = 1;
  while (
    !createGame(seed, 'shrine').shrineDraft!.offers[1].includes('s8') ||
    !createGame(seed, 'shrine').shrineDraft!.offers[2].includes('s13')
  )
    seed++;
  for (const difficulty of ['easy', 'medium', 'hard', 'extreme'] as Difficulty[]) {
    const arena = new Arena(createSession(createGame(seed, 'shrine')));
    let commands = 0;
    const act = (c: Parameters<Arena['play']>[0]) => {
      arena.play(c);
      assert.ok(
        validState(arena.session.present),
        `${difficulty}/${commands}: ${JSON.stringify(c)}`,
      );
      commands++;
    };
    act({ type: 'choose-shrine', player: 1, shrineKind: 's8' });
    act({ type: 'choose-shrine', player: 2, shrineKind: 's13' });
    act({ type: 'deploy', cardId: arena.session.present.hands[1][0].id, x: 5, y: 7 });
    act({ type: 'finish-shrine-setup' });
    act({ type: 'activate-aura', cardId: arena.session.present.hands[2][0].id });
    act({ type: 'finish-shrine-setup' });
    while (arena.session.present.ply < 9 && !arena.session.present.winner && commands < 180) {
      const s = arena.session.present;
      const d = decide(observe(s), decisionOwner(s), difficulty, {
        mode: 'work',
        simulations: 240,
      });
      assert.ok(d.command, `${difficulty}: no command at ${s.ply}/${s.phase}`);
      act(d.command);
    }
    assert.ok(arena.session.present.ply >= 9 || arena.session.present.winner, 'match stalled');
  }
});
