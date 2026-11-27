import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { createSession, type Command } from '../../src/engine';
import { Arena } from '../../src/match/arena';
import { humanCommandAllowed } from '../../src/match/history';
import { fingerprint } from '../../src/ai/observation';
import { evaluate, explainEvaluation } from '../../src/ai/evaluation/evaluate';
import { appendEntry, prepareTranscript, replayTranscript } from '../../scripts/ai/cli/transcript';
import { add, fixture, unit } from '../helpers';

test('无界面对局记录真实命令、拒绝篡改回放，并防止不同存档混入旧录像', () => {
  const folder = mkdtempSync(join(tmpdir(), 'haojie-arena-'));
  try {
    const path = join(folder, 'match.jsonl'),
      arena = Arena.create(7, { mode: 'ai', human: 1, difficulty: 'hard' });
    prepareTranscript(path, arena.session, false);
    for (const command of [{ type: 'summon' }, { type: 'summon' }, { type: 'begin' }] as const)
      appendEntry(path, arena.play(command));
    const text = readFileSync(path, 'utf8'),
      replay = replayTranscript(text);
    assert.equal(replay.commands, 3);
    assert.equal(fingerprint(replay.state), fingerprint(arena.session.present));
    assert.doesNotThrow(() => prepareTranscript(path, arena.session, false));
    assert.throws(() =>
      prepareTranscript(
        path,
        Arena.create(99, { mode: 'local', human: 1, difficulty: 'medium' }).session,
        false,
      ),
    );
    assert.equal(readFileSync(path, 'utf8'), text);
    const rows = text
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    rows[1].after = 'tampered';
    assert.throws(() => replayTranscript(rows.map((r) => JSON.stringify(r)).join('\n')));
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test('命令行入口支持管道人工对局与回放，不加载或覆写无关存档', () => {
  const folder = mkdtempSync(join(tmpdir(), 'haojie-cli-'));
  try {
    const save = join(folder, 'save.json'),
      record = join(folder, 'match.jsonl');
    const play = spawnSync(
      process.execPath,
      [
        '--import',
        'tsx',
        'scripts/ai/play.ts',
        '--new',
        '--seed',
        '7',
        '--save',
        save,
        '--record',
        record,
      ],
      { input: 'summon\nsummon\nbegin\nquit\n', encoding: 'utf8', timeout: 15000 },
    );
    assert.equal(play.status, 0, play.stderr);
    assert.match(play.stdout, /P1 play/);
    const corrupt = join(folder, 'unrelated.json');
    writeFileSync(corrupt, 'not a save');
    const replay = spawnSync(
      process.execPath,
      ['--import', 'tsx', 'scripts/ai/play.ts', '--replay', record, '--save', corrupt],
      { encoding: 'utf8', timeout: 15000 },
    );
    assert.equal(replay.status, 0, replay.stderr);
    assert.match(replay.stdout, /回放 3 条命令全部匹配/);
    assert.equal(readFileSync(corrupt, 'utf8'), 'not a save');
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test('现行 79 步录像全量回放匹配，且拒绝不匹配的规则版本', () => {
  const text = readFileSync('docs/playtests/current/cli-feedback5-20260923.jsonl', 'utf8');
  assert.equal(replayTranscript(text).commands, 79);
  const [header, ...commands] = text.trim().split('\n');
  const initial = JSON.parse(header);
  initial.ruleset = 'different-ruleset';
  assert.throws(
    () => replayTranscript([JSON.stringify(initial), ...commands].join('\n')),
    /规则版本/,
  );
});

test('Arena 尊重反应归属、仅允许己方免费巨大化打断 AI 回合并产出公开决策 trace', () => {
  const s = fixture(),
    own = add(s, 'u7', 1, 2, 3),
    enemy = add(s, 'u7', 2, 7, 8),
    target = add(s, 1, 2, 5, 7);
  s.active = 2;
  const session = createSession(s, { mode: 'ai', human: 1, difficulty: 'easy' });
  const c: Command = { type: 'skill', unitId: own.id, targetId: target.id, x: 4, y: 6 };
  assert.ok(humanCommandAllowed(session, c));
  assert.equal(humanCommandAllowed(session, { type: 'move', unitId: own.id, x: 3, y: 3 }), false);
  assert.equal(humanCommandAllowed(session, { ...c, unitId: enemy.id }), false);
  const arena = new Arena(session),
    entry = arena.play(c);
  assert.equal(entry.owner, 1);
  assert.equal(entry.actor, 'human');
  assert.equal(unit(arena.session.present, target.id).size, 2);
  session.present.active = 1;
  assert.equal(humanCommandAllowed(session, { ...c, unitId: enemy.id }), false);

  const rs = fixture(),
    source = add(rs, 2, 1, 1, 1);
  rs.units = [];
  rs.active = 2;
  rs.pending.push({ kind: 'death-shot', owner: 1, source, amount: 20 });
  add(rs, 1, 2, 2, 2);
  const a = new Arena({
    ...createSession(rs),
    match: { mode: 'ai', human: 1, difficulty: 'hard' },
  });
  assert.equal(a.step(), null);
  const before = JSON.stringify(a.session);
  assert.throws(() => a.play({ type: 'end' }));
  assert.equal(JSON.stringify(a.session), before);
  a.play({ type: 'react', targetId: rs.units[0].id });
  const r = a.step({ simulations: 900, milliseconds: 100000, trace: true });
  assert.ok(r?.decision?.trace);
  assert.equal('rng' in r.decision.trace.initial, false);
  const terms = explainEvaluation(rs, 1);
  assert.ok(Math.abs(terms.total - evaluate(rs, 1)) < 1e-8);
});
