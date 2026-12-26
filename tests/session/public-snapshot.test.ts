import test from 'node:test';
import assert from 'node:assert/strict';
import { observe } from '../../src/ai/observation';
import {
  applyCommand,
  createGame,
  createSession,
  getPlayerView,
  parseSession,
  serializeSession,
  validState,
  type GameState,
} from '../../src/engine';
import { eventActor } from '../../src/engine/core/event-facts';
import { add, fixture } from '../helpers';

const secret = { privateExtension: { seed: 101 } };
function snapshot() {
  const s = fixture(),
    u = add(s, 1, 1, 4, 5);
  s.deaths.push({ id: 'd', kind: 1, owner: 1, ply: 3, revived: false });
  s.hazards.push({ id: 'h', owner: 1, axis: 'row', line: 5, due: 7 });
  s.pending.push({ kind: 'death-shot', source: structuredClone(u), owner: 1, amount: 5 });
  s.auras = { 1: [{ kind: 's10' }], 2: [] };
  s.clockFrames = {
    1: { current: { ply: 5, turns: { ...s.turns }, units: [structuredClone(u)] } },
    2: {},
  };
  s.events.push({
    id: 'e',
    type: 'skill',
    actor: eventActor(u),
    subject: { id: 'base-2', owner: 2, x: 5, y: 13, size: 1 },
    area: [{ x: 4, y: 5 }],
  });
  return s;
}
function reject(s: GameState) {
  assert.equal(validState(s), false);
  assert.throws(() => parseSession(JSON.stringify(createSession(s))), /损坏/);
}

test('存档与直接公开投影均拒绝藏在标量字段中的对象', () => {
  function check(select: (s: GameState) => object, key: string) {
    const s = snapshot();
    Object.assign(select(s), { [key]: secret });
    reject(s);
    assert.throws(() => observe(s), /公开字段/);
    assert.throws(() => getPlayerView(s, 2), /公开字段/);
  }
  check((s) => s.deaths[0], 'group');
  check((s) => s.hazards[0], 'sourceId');
  check((s) => s.pending[0], 'targetId');
  check((s) => s.auras![1][0], 'parity');
  check((s) => s.units[0].attacked, '0');
  check((s) => s.clockFrames![1].current!.units[0], 'kind');
  check((s) => s.clockFrames![1].current!.turns, '1');
  const initial = createGame(9, 'shrine');
  const shrineKind = initial.shrineDraft!.offers[1].find((k) => k !== 's9')!;
  const draft = applyCommand(initial, { type: 'choose-shrine', player: 1, shrineKind });
  Object.assign(draft.shrineDraft!.choices[1]!, { parity: secret });
  reject(draft);
  assert.throws(() => observe(draft, 1), /公开字段/);
  assert.equal(getPlayerView(draft, 2).state.shrineDraft!.choices[1], undefined);
});

test('宿主传入的错误揭示标志不能提前公开单方暗选', () => {
  const s = applyCommand(createGame(30, 'shrine'), {
    type: 'choose-shrine',
    player: 2,
    shrineKind: 's9',
    parity: 'even',
  });
  for (const revealed of ['false', true]) {
    Object.assign(s.shrineDraft!, { revealed });
    assert.throws(() => observe(s, 1), /神龛揭示/);
    assert.throws(() => getPlayerView(s, 1), /神龛揭示/);
  }
});

test('已声明的事件身份、因果与区域必须完整有效', () => {
  for (const patch of [
    { area: {} },
    { area: [{ x: 0, y: 5 }] },
    { action: 'unknown' },
    { stage: 'unknown' },
    { subject: { id: 'incomplete' } },
    { path: [] },
    { type: 'move', action: 'pull' },
  ]) {
    const s = snapshot();
    Object.assign(s.events[0], patch);
    reject(s);
  }
  for (const key of [
    'owner',
    'unitId',
    'ability',
    'amount',
    'ultimate',
    'causeId',
    'parentId',
    'kind',
  ]) {
    const s = snapshot();
    Object.assign(key === 'kind' ? s.events[0].actor! : s.events[0], { [key]: secret });
    reject(s);
    assert.throws(() => getPlayerView(s, 1), /公开字段/);
  }
});

test('v2 未知扩展只随权威存档往返，既有战报和基地快照仍可投影', () => {
  const s = snapshot();
  s.events.push({ id: 'old', type: 'attack', text: '攻击', to: { x: 4, y: 5 } });
  const expected = getPlayerView(s, 1);
  for (const row of [
    s.deaths[0],
    s.events[0].actor!,
    s.events[0].area![0],
    s.clockFrames![1].current!,
  ])
    Object.assign(row, secret);
  const legacy = parseSession(JSON.stringify(createSession(s)));
  const restored = parseSession(serializeSession(legacy)).present;
  assert.deepEqual(restored, s);
  assert.deepEqual(getPlayerView(restored, 1), expected);
  assert.doesNotMatch(JSON.stringify(observe(restored)), /privateExtension/);
});
