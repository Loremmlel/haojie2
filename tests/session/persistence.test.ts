import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  applyCommand,
  commandError,
  createDemoGame,
  createGame,
  createSession,
  deploymentRows,
  dispatch,
  parseSession,
  redo,
  serializeSession,
  sessionSave,
  undo,
  type Command,
  type GameState,
  type RecordedSave,
  type Session,
} from '../../src/engine';
import { addEffect } from '../../src/engine/core/state';
import { matchSettings, rewindMatch } from '../../src/match/history';
import {
  DEFAULT_STORAGE_KEY,
  readStoredSession,
  writeStoredSession,
} from '../../src/ui/session/storage';
import { replayTranscript } from '../../scripts/ai/cli/transcript';
import { add, card, fixture, seedFor, unit } from '../helpers';

const roundtrip = (s: GameState) =>
  assert.deepEqual(parseSession(JSON.stringify(createSession(s))).present, {
    ...s,
    deployRows: { 1: deploymentRows(s, 1), 2: deploymentRows(s, 2) },
  });

function currentReplay() {
  const [header, ...rows] = readFileSync(
    'docs/playtests/current/cli-feedback5-20260923.jsonl',
    'utf8',
  )
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
  let session = parseSession(JSON.stringify(header.initial));
  for (const row of rows) session = dispatch(session, row.command);
  return session;
}

test('v2 存档往返开局、演示局、多步操作、随机暴击/终极召唤与终局悔棋', () => {
  for (const s of [createGame(7), createDemoGame()]) roundtrip(s);
  let session = createSession(createGame(7));
  for (const c of [{ type: 'summon' }, { type: 'summon' }, { type: 'begin' }] as Command[])
    session = dispatch(session, c);
  const copied = parseSession(JSON.stringify(session));
  assert.deepEqual(copied, session);
  assert.deepEqual(redo(undo(copied)).present, copied.present);

  const s = fixture(),
    u = add(s, 1, 1, 3, 4),
    v = add(s, 20, 2, 3, 5);
  s.rng = seedFor(0.2, 0.3);
  const c: Command = { type: 'attack', unitId: u.id, targetId: v.id },
    start = createSession(s),
    next = dispatch(start, c);
  assert.deepEqual(undo(next).present, s);
  assert.deepEqual(dispatch(undo(next), c).present, next.present);
  assert.equal(dispatch(undo(next), c).future.length, 0);
  roundtrip(next.present);

  const terminal = fixture(),
    finisher = add(terminal, 9, 1, 5, 10);
  terminal.bases[2] = 10;
  const ended = dispatch(createSession(terminal), {
    type: 'attack',
    unitId: finisher.id,
    targetId: 'base-2',
  });
  assert.equal(ended.present.winner, 1);
  roundtrip(ended.present);
  assert.equal(undo(ended).present.winner, undefined);

  const ult = createGame(12345);
  ult.heads[1] = 4;
  const cmd: Command = { type: 'summon', ultimate: true };
  const drawn = dispatch(createSession(ult), cmd);
  assert.deepEqual(dispatch(undo(drawn), cmd).present, drawn.present);
});

test('克隆栈、冰冻、装备、虹吸、区域、冲撞反应与回合末亡语均完整序列化', () => {
  const s = fixture(),
    mage = add(s, 'u14', 1, 3, 4),
    a = add(s, 'u25', 2, 4, 5),
    b = add(s, 'u25', 2, 4, 5);
  a.group = b.group = 'one-batch';
  a.equipment = ['u16'];
  addEffect(s, a, 'freeze', 1, 0, 4, 5);
  s.siphons.push({ id: 'link-test', owner: 1, sourceId: mage.id, fromId: a.id, toId: 'base-1' });
  s.hazards.push({ id: 'fire-test', owner: 2, axis: 'row', line: 4, due: s.ply + 2 });
  s.iceMarks.push({ id: 'ice-test', owner: 1, sourceId: mage.id, x: 4, y: 6, due: s.ply + 2 });
  roundtrip(s);

  let bounce = fixture();
  const u12 = add(bounce, 'u12', 1, 3, 4);
  add(bounce, 1, 2, 3, 5);
  u12.charge = u12.readyCharge = 1;
  bounce = applyCommand(bounce, { type: 'move', unitId: u12.id, x: 3, y: 5 });
  roundtrip(bounce);
  let session = dispatch(createSession(bounce), { type: 'react', x: 4, y: 5 });
  assert.equal(unit(session.present, u12.id).moves, 4);
  session = undo(session);
  assert.equal(session.present.pending[0].kind, 'bounce');
  assert.deepEqual(parseSession(JSON.stringify(session)), session);

  let transit = fixture();
  const u12p = add(transit, 'u12p', 1, 3, 4);
  add(transit, 1, 2, 3, 5);
  const ward = card(transit, 17);
  u12p.charge = u12p.readyCharge = 1;
  transit = applyCommand(transit, { type: 'move', unitId: u12p.id, x: 3, y: 5 });
  roundtrip(transit);
  assert.ok(commandError(transit, { type: 'cast', cardId: ward, targetId: u12p.id }));
  transit = applyCommand(transit, { type: 'move', unitId: u12p.id, x: 4, y: 5 });
  assert.equal(commandError(transit, { type: 'cast', cardId: ward, targetId: u12p.id }), null);
  roundtrip(transit);

  let endTurn = fixture();
  const healer = add(endTurn, 2, 1, 3, 4);
  healer.hp = 5;
  addEffect(endTurn, healer, 'burn', 2, 0, 12, 5);
  endTurn = applyCommand(endTurn, { type: 'end' });
  assert.equal(endTurn.active, 1);
  assert.equal(endTurn.summonSlots, -1);
  roundtrip(endTurn);
  endTurn = applyCommand(endTurn, { type: 'react' });
  assert.equal(endTurn.active, 2);
  assert.equal(endTurn.phase, 'summon');
  roundtrip(endTurn);
});

test('旧版、损坏数值/图字段及增量记录篡改均被原子拒绝', () => {
  const base = createSession(createDemoGame());
  assert.throws(
    () => parseSession(JSON.stringify({ ...base, format: 'haojie2-session-v1' })),
    /旧版/,
  );
  assert.throws(() => parseSession('{oops'));
  for (const change of [
    (s: any) => (s.present.units[0].hp = -1),
    (s: any) => (s.present.units[0].kind = [9]),
    (s: any) => (s.present.units[0].kind = '9'),
    (s: any) => (s.present.units[0].offset = 1),
    (s: any) => (s.present.units[0].size = 9),
    (s: any) => (s.present.summonSlots = -1),
    (s: any) => (s.present.hazards = [{ axis: 'row', line: 200 }]),
    (s: any) => (s.present.events = [null]),
    (s: any) => (s.present.units[0].equipment = ['missing']),
    (s: any) => (s.present.units[0].deployedAt = 'now'),
  ]) {
    const bad = structuredClone(base);
    change(bad);
    assert.throws(() => parseSession(JSON.stringify(bad)));
  }
  assert.deepEqual(base.present, createDemoGame());

  const session = dispatch(createSession(createGame(7)), { type: 'summon' });
  assert.equal(sessionSave(session).origin, 'opening');
  for (const corrupt of [
    (s: RecordedSave) => {
      s.ruleset = 'older';
    },
    (s: RecordedSave) => {
      s.initial.rng++;
    },
    (s: RecordedSave) => {
      s.commands[0] = { type: 'attack', unitId: 'missing' };
    },
    (s: RecordedSave) => {
      s.present.rng++;
    },
    (s: RecordedSave) => {
      s.commands = [];
    },
  ]) {
    const bad = JSON.parse(serializeSession(session));
    corrupt(bad);
    assert.throws(() => parseSession(JSON.stringify(bad)));
  }
  const malformed: Session = structuredClone(session);
  malformed.record!.cursor = -1;
  assert.throws(() => parseSession(JSON.stringify(malformed)));
});

test('运行时游标保留重做分支并校验后续命令，导出档始终核对完整路线', () => {
  const start = createSession(createGame(7));
  const first = dispatch(start, { type: 'summon' });
  const end = dispatch(dispatch(first, { type: 'summon' }), { type: 'begin' });
  const back = undo(undo(end));
  back.future[0] = { ...back.future[0], rng: 1234 };
  const restored = parseSession(JSON.stringify(back));
  assert.deepEqual(restored.present, first.present);
  assert.deepEqual(redo(redo(restored)).present, end.present);

  const forged = { ...sessionSave(end), cursor: 1, present: first.present };
  assert.throws(() => parseSession(JSON.stringify(forged)), /当前局面不一致/);
  // 游标后的第二步结构合法，但在召唤阶段不能移动，必须在导入时发现。
  back.record!.commands[2] = { type: 'move', x: 1, y: 1, unitId: 'missing' };
  assert.throws(() => parseSession(JSON.stringify(back)), /先完成回合开始的召唤/);
  back.record!.commands[2] = { type: 'move', x: -1 };
  assert.throws(() => parseSession(JSON.stringify(back)), /命令参数/);
});

test('会话只接收可重新导入的命令，省略未设置的可选参数', () => {
  const session = createSession(createGame(7));
  const before = serializeSession(session);
  assert.throws(() => dispatch(session, JSON.parse('{"type":"summon","unknown":7}')), /unknown/);
  assert.equal(serializeSession(session), before);
  const next = dispatch(session, { type: 'summon', ultimate: undefined });
  assert.deepEqual(sessionSave(next).commands, [{ type: 'summon' }]);
  assert.deepEqual(parseSession(serializeSession(next)).present, next.present);
});

test('完整79步路线跨越60步缓存，紧凑存档重放、续玩和CLI共用结果', () => {
  const session = currentReplay();
  const text = serializeSession(session);
  const save = JSON.parse(text);
  assert.equal(save.format, 'haojie-record-v1');
  assert.equal(save.commands.length, 79);
  assert.equal(save.past, undefined);
  assert.equal(save.future, undefined);
  assert.equal(save.humanAnchor, undefined);
  assert.ok(Buffer.byteLength(text) < Buffer.byteLength(JSON.stringify(session)) / 5);
  const restored = parseSession(text);
  assert.deepEqual(restored.present, session.present);
  assert.deepEqual(restored.past, session.past);
  assert.equal(restored.past.length, 60);
  assert.deepEqual(parseSession(JSON.stringify(session)), session);
  assert.equal(serializeSession(restored), text);
  assert.deepEqual(replayTranscript(text), { state: session.present, commands: 79 });
  assert.deepEqual(redo(undo(restored)).present, session.present);
});

test('悔棋导出仅保存当前路线，另走丢弃旧分支，参数与旧v2起录互不污染', () => {
  const state = fixture();
  const piece = add(state, 1, 1, 3, 4);
  const start = createSession(state);
  const command = { type: 'move' as const, unitId: piece.id, x: 3, y: 5 };
  const first = dispatch(start, command);
  command.y = 6;
  const back = undo(first);
  assert.equal(sessionSave(back).commands.length, 0);
  assert.equal(parseSession(serializeSession(back)).future.length, 0);
  assert.deepEqual(redo(back).present, first.present);
  const branch = dispatch(back, { type: 'move', unitId: piece.id, x: 4, y: 4 });
  assert.equal(branch.future.length, 0);
  assert.equal(sessionSave(branch).commands.length, 1);
  assert.equal(sessionSave(branch).commands[0].x, 4);
  assert.deepEqual(parseSession(serializeSession(branch)).present, branch.present);
  const original = serializeSession(branch);
  assert.throws(() => dispatch(branch, { type: 'attack', unitId: 'missing', targetId: 'missing' }));
  assert.equal(serializeSession(branch), original);

  const oldFull = dispatch(createSession(createGame(7)), { type: 'summon' });
  const { record: _, ...old } = oldFull;
  const restored = parseSession(JSON.stringify(old));
  assert.deepEqual(undo(restored).present, oldFull.past[0]);
  const save = sessionSave(restored);
  assert.equal(save.origin, 'position');
  assert.equal(save.commands.length, 0);
  assert.deepEqual(save.initial, restored.present);
  const next = dispatch(restored, { type: 'summon' });
  assert.equal(sessionSave(next).commands.length, 1);
  assert.equal(sessionSave(next).origin, 'position');
  assert.deepEqual(parseSession(serializeSession(next)).present, next.present);
});

test('人机悔棋整段回退，超过60步的AI响应及旧人机档锚点均可恢复与重做', () => {
  const shortState = fixture();
  add(shortState, 9, 2, 5, 10);
  let short = createSession(shortState, { mode: 'ai', human: 1, difficulty: 'medium' });
  const beforeShort = short.present;
  for (const c of [
    { type: 'end' },
    { type: 'summon' },
    { type: 'summon' },
    { type: 'begin' },
  ] as Command[])
    short = dispatch(short, c);
  const afterShort = short.present;
  const shortBack = rewindMatch(short);
  assert.deepEqual(shortBack.present, beforeShort);
  assert.deepEqual(rewindMatch(shortBack, true).present, afterShort);

  // 70 步响应跨越 60 步缓存窗口，验证增量记录与锚点整段悔棋/重做。
  const state = fixture();
  state.bonus[2] = 80;
  let session = dispatch(createSession(state, { mode: 'ai', human: 1, difficulty: 'medium' }), {
    type: 'end',
  });
  for (let i = 0; i < 70; i++) session = dispatch(session, { type: 'summon' });
  const restored = parseSession(serializeSession(session));
  assert.equal(restored.record!.cursor, 71);
  assert.equal(restored.past.length, 60);
  const back = rewindMatch(restored);
  assert.deepEqual(back.present, state);
  assert.equal(sessionSave(back).commands.length, 0);
  const forward = rewindMatch(back, true);
  assert.deepEqual(forward.present, restored.present);
  assert.equal(serializeSession(forward), serializeSession(restored));
  assert.deepEqual(rewindMatch(forward).present, state);

  const legacyState = fixture();
  legacyState.bonus[2] = 100;
  const played = dispatch(
    createSession(legacyState, { mode: 'ai', human: 1, difficulty: 'easy' }),
    {
      type: 'end',
    },
  );
  const { record: _, humanAnchorCursor: __, ...legacy } = played;
  // 旧档中的锚点尚在缓存时，短回应也须越过新命令起点，并保留原有重做快照。
  const old = parseSession(JSON.stringify({ ...legacy, humanAnchorCursor: 9999 }));
  assert.equal(old.humanAnchorCursor, undefined);
  const resumed = dispatch(dispatch(old, { type: 'summon' }), { type: 'summon' });
  const oldBack = rewindMatch(resumed);
  assert.deepEqual(oldBack.present, legacyState);
  assert.equal(oldBack.record, undefined);
  assert.deepEqual(rewindMatch(oldBack, true).present, resumed.present);
  let legacySession = parseSession(JSON.stringify(legacy));
  for (let i = 0; i < 70; i++) legacySession = dispatch(legacySession, { type: 'summon' });
  const legacyBack = rewindMatch(legacySession);
  assert.deepEqual(legacyBack.present, legacyState);
  assert.deepEqual(parseSession(serializeSession(legacyBack)).present, legacyState);
  assert.equal(sessionSave(legacyBack).commands.length, 0);
  assert.deepEqual(rewindMatch(legacyBack, true).present, legacySession.present);
});

test('人类执后时可一次撤回与重做完整 AI 先手，未知旧历史不补命令', () => {
  const start = createSession(createGame(7), { mode: 'ai', human: 2, difficulty: 'easy' });
  const opening = dispatch(dispatch(start, { type: 'summon' }), { type: 'summon' });
  const back = rewindMatch(opening);
  assert.equal(back.record?.cursor, 0);
  assert.deepEqual(back.present, start.present);
  assert.deepEqual(rewindMatch(back, true).present, opening.present);
});

test('回合外巨大化是独立的人类决策点，导入、整段悔棋与重做均保留边界', () => {
  const s = fixture();
  const source = add(s, 'u7', 1, 2, 3);
  const target = add(s, 1, 2, 5, 7);
  const start = createSession(s, { mode: 'ai', human: 1, difficulty: 'easy' });
  let before = dispatch(start, { type: 'end' });
  before = dispatch(dispatch(before, { type: 'summon' }), { type: 'summon' });
  const after = dispatch(before, {
    type: 'skill',
    unitId: source.id,
    targetId: target.id,
    x: 4,
    y: 6,
  });
  const end = dispatch(after, { type: 'begin' });
  for (const session of [end, parseSession(serializeSession(end))]) {
    const interrupt = rewindMatch(session);
    assert.deepEqual(interrupt.present, before.present);
    const first = rewindMatch(interrupt);
    assert.deepEqual(first.present, start.present);
    const revisit = rewindMatch(first, true);
    assert.deepEqual(revisit.present, before.present);
    assert.deepEqual(rewindMatch(revisit, true).present, end.present);
  }
});

test('旧v2无限号令迁移、haojie.session.v2 本地存储、损坏保护、配额降级与AI设置往返', () => {
  const s = fixture(),
    id = card(s, 'u17');
  delete s.hands[1][0].expiresAt;
  const expired = structuredClone(s);
  expired.turns[1] += 8;
  const before = { ...createSession(s), past: [structuredClone(s)], future: [expired] };
  const after = parseSession(JSON.stringify(before));
  assert.equal(after.present.hands[1][0].expiresAt, s.turns[1] + 8);
  assert.equal(after.past[0].hands[1][0].id, id);
  assert.equal(after.past[0].hands[1][0].expiresAt, s.turns[1] + 8);
  assert.deepEqual(after.future[0].hands[1], []);
  assert.equal(after.present.rng, s.rng);
  assert.equal(before.present.hands[1][0].expiresAt, undefined);
  assert.deepEqual(parseSession(JSON.stringify(after)), after);

  const data = new Map<string, string>();
  const storage = {
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => {
      data.set(key, value);
    },
  };
  const session = dispatch(createSession(createGame(7)), { type: 'summon' });
  assert.equal(
    writeStoredSession(storage, DEFAULT_STORAGE_KEY, session, { current: null }),
    'saved',
  );
  const loaded = readStoredSession(storage, DEFAULT_STORAGE_KEY, () => {
    throw new Error('must not start a new game');
  });
  assert.equal(serializeSession(loaded.session), serializeSession(session));
  assert.deepEqual(loaded.session.past, session.past);
  assert.equal(loaded.writable, true);
  assert.equal(data.size, 1);

  let writes = 0;
  const corruptResult = readStoredSession(
    {
      getItem: () => '{corrupt',
      setItem: () => {
        writes++;
      },
    },
    DEFAULT_STORAGE_KEY,
    () => createSession(fixture()),
  );
  assert.equal(corruptResult.writable, false);
  assert.equal(writes, 0);
  assert.match(corruptResult.notice, /暂停/);

  let value = '';
  const quota = {
    getItem: () => value || null,
    setItem: (_key: string, raw: string) => {
      if (JSON.parse(raw).commands.length) throw new Error('quota');
      value = raw;
    },
  };
  const previous = { current: null as string | null };
  assert.equal(writeStoredSession(quota, DEFAULT_STORAGE_KEY, session, previous), 'snapshot');
  assert.equal(previous.current, value);
  assert.deepEqual(JSON.parse(value).present, session.present);
  assert.equal(session.past.length, 1);
  assert.equal(
    writeStoredSession(
      {
        getItem: () => null,
        setItem: () => {
          throw new Error('denied');
        },
      },
      DEFAULT_STORAGE_KEY,
      session,
      { current: null },
    ),
    'unavailable',
  );

  // AI 设置往返、旧档默认同屏本地、配额降级不丢失人机配置
  const aiSession = createSession(fixture(), { mode: 'ai', human: 2, difficulty: 'hard' });
  assert.deepEqual(parseSession(JSON.stringify(aiSession)), aiSession);
  assert.equal(matchSettings(parseSession(JSON.stringify(createSession(fixture())))).mode, 'local');
  assert.throws(() =>
    parseSession(
      JSON.stringify({ ...aiSession, match: { mode: 'ai', human: 5, difficulty: 'extra' } }),
    ),
  );
  let aiStored = '';
  writeStoredSession(
    {
      getItem: () => null,
      setItem: (_k, v) => {
        if (!aiStored) {
          aiStored = 'retry';
          throw new Error('quota');
        }
        aiStored = v;
      },
    },
    'test',
    aiSession,
    { current: null },
  );
  assert.deepEqual(JSON.parse(aiStored).match, aiSession.match);
});

test('同键旧页只认领相同结果，不覆盖新进度、删除、损坏或降级期间的外部写入', () => {
  const key = DEFAULT_STORAGE_KEY;
  const initial = createSession(createGame(42));
  const one = dispatch(initial, { type: 'summon' });
  const two = dispatch(one, { type: 'summon' });
  const next = dispatch(two, { type: 'begin' });
  let raw: string | null = serializeSession(initial);
  let writes = 0;
  const storage = {
    getItem: () => raw,
    setItem: (_key: string, value: string) => {
      writes++;
      raw = value;
    },
  };
  const first = { current: raw },
    second = { current: raw },
    stale = { current: raw };
  assert.equal(writeStoredSession(storage, key, two, first), 'saved');
  assert.equal(writeStoredSession(storage, key, one, stale), 'conflict');
  assert.equal(raw, serializeSession(two));
  assert.equal(writeStoredSession(storage, key, two, second), 'saved');
  assert.equal(writes, 1);
  assert.equal(writeStoredSession(storage, key, next, second), 'saved');
  assert.equal(raw, serializeSession(next));
  for (const replacement of [null, '', '{broken']) {
    raw = replacement;
    assert.equal(writeStoredSession(storage, key, one, second), 'conflict');
    assert.equal(raw, replacement);
    if (raw !== null) assert.equal(readStoredSession(storage, key, () => initial).writable, false);
  }
  raw = first.current;
  storage.setItem = () => {
    writes++;
    raw = serializeSession(next);
    throw new Error('quota');
  };
  assert.equal(writeStoredSession(storage, key, one, first), 'conflict');
  assert.equal(writes, 3);
  assert.equal(raw, serializeSession(next));
  storage.getItem = () => {
    throw new Error('denied');
  };
  assert.equal(writeStoredSession(storage, key, one, first), 'unavailable');
  assert.equal(writes, 3);
});
