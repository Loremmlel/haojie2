import test from 'node:test';
import assert from 'node:assert/strict';
import { nativeClient } from '../native/client';
import type { Observation } from '../../src/ai/types';
import { reactionProbes } from '../fixtures/rules/combat';
import { moveProbes } from '../fixtures/rules/movement';
import { fixtures } from '../fixtures/rules/movement';
import { combatFixtures } from '../fixtures/rules/combat';
import { completeFixtures } from '../fixtures/rules/phases';
import { preparationFixtures } from '../fixtures/rules/preparation';
import {
  applyCommand,
  createCommandInspector,
  createGame,
  inspectCommand,
} from '../../src/engine/commands/game';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import type { CommandInspection } from '../../src/engine/commands/game';
import { ALL_CELLS, createPlacementQuery, movementPath } from '../../src/engine/core/geometry';
import { allPieces } from '../../src/engine/core/traits';
import { observe } from '../../src/ai/observation';
import type { GameState } from '../../src/engine/types';
import { add, card, fixture, unit } from '../helpers';

const cases = [...fixtures(), ...combatFixtures(), ...preparationFixtures(), ...completeFixtures()];
const plain = <T>(v: T): T => JSON.parse(JSON.stringify(v));
function boardLayoutKey(s: GameState) {
  return JSON.stringify([
    s.active,
    s.units.map((u) => [u.id, u.kind, u.owner, u.x, u.y, u.size, u.silenced, u.traits, u.group]),
    (s.landmarks ?? []).map((u) => [u.id, u.kind, u.owner, u.x, u.y, u.size, u.hp, u.dormantSince]),
  ]);
}

test('1193 组历史夹具的输入、批量预检、逐命令结果与原子性', async (t) => {
  const client = await nativeClient(
    'artifacts/check-target/release/haojie-engine' + (process.platform === 'win32' ? '.exe' : ''),
  );
  t.after(() => client.close());
  const {
    golden,
    network,
  }: {
    network: [Observation, { entities: number; relations: number[]; affiliations: number[][] }][];
    golden: [string, GameState, CommandInspection[], (GameState | string)[]][];
  } = JSON.parse(gunzipSync(readFileSync('tests/fixtures/rust-migration.json.gz')).toString());
  assert.equal(cases.length, golden.length);
  for (const [observation, reference] of network) {
    const row = await client.request({ op: 'classic-relations', observation });
    assert.deepEqual(row.affiliations, reference.affiliations);
    assert.equal(row.entities, reference.entities);
    assert.deepEqual(row.relations.map(Math.fround), reference.relations);
  }
  for (const [i, { name, job }] of cases.entries()) {
    const [label, input, previews, results] = golden[i];
    assert.equal(label, name);
    const s = job.state;
    assert.deepEqual(plain(s), input, name);
    assert.deepEqual(createCommandInspector(s).many(job.probes), previews, name);
    const commands = job.command ? [...job.probes, job.command] : job.probes;
    assert.equal(results.length, commands.length);
    const [batch] = await client.request({ op: 'run', jobs: [job] });
    assert.deepEqual(batch.inspections, previews, name);
    const reacted = new Set<string>();
    for (const [j, c] of commands.entries()) {
      const expected = results[j];
      let actual;
      try {
        actual = applyCommand(s, c);
      } catch (e) {
        actual = (e as Error).message;
      }
      assert.deepEqual(actual, expected, name + ' ' + j);
      if (typeof expected === 'string') continue;
      const reaction = expected.pending[0]?.kind;
      if (reaction && !reacted.has(reaction)) {
        reacted.add(reaction);
        const probes = reactionProbes(expected);
        const native = await client.request({
          op: 'run',
          jobs: probes.map((command) => ({ state: expected, command })),
        });
        assert.deepEqual(
          native.map((v: { result: unknown }) => v.result),
          probes.map((command) => {
            try {
              return { status: 'available', state: applyCommand(expected, command) };
            } catch (e) {
              return { status: 'invalid', message: (e as Error).message };
            }
          }),
          name,
        );
      }
    }
    const picked = previews.findIndex((row) => row.status === 'available');
    if (picked >= 0) {
      const next = results[picked] as GameState,
        chosen = job.probes[picked];
      const probes = chosen.type === 'move' ? moveProbes(chosen.unitId!) : job.probes;
      const [row] = await client.request({ op: 'run', jobs: [{ state: next, probes }] });
      assert.deepEqual(createCommandInspector(next).many(probes), row.inspections, name);
    }
    if (job.command)
      assert.deepEqual(batch.result.state ?? batch.result.message, results.at(-1), name);
    for (const actor of [1, 2] as const) {
      const view = observe(s, actor);
      assert.ok(!('rng' in view) && !('seed' in view) && !('log' in view) && !('events' in view));
    }
    assert.deepEqual(plain(s), input, name);
  }
});
test('覆盖局面槽后可恢复旧分支，外部同长替换不复用旧实体', () => {
  const s = fixture(),
    u = add(s, 26, 1, 4, 4),
    v = add(s, 1, 2, 4, 5);
  const attack = { type: 'attack' as const, unitId: u.id, targetId: v.id };
  const expected = applyCommand(s, attack);
  for (let i = 0; i < 140; i++) createGame(i);
  assert.deepEqual(applyCommand(s, attack), expected);
  s.units[1] = { ...v, id: 'changed' };
  s.units.reverse();
  assert.equal(inspectCommand(s, attack).status, 'invalid');
  assert.equal(inspectCommand(s, { ...attack, targetId: 'changed' }).status, 'available');
});

test('移动可达场在全部不同棋盘布局上保留精确路径、顺序和分数距离边界', () => {
  const seen = new Set<string>();
  for (const { name, job } of cases) {
    const key = boardLayoutKey(job.state);
    if (seen.has(key)) continue;
    seen.add(key);
    const query = createPlacementQuery(job.state);
    for (const u of allPieces(job.state).slice(0, 3)) {
      for (const [limit, straight] of [
        [0, false],
        [1.5, false],
        [3, false],
        [5, false],
        [0, true],
      ] as const) {
        const field = query.movementField(u, limit, straight);
        for (const to of [...ALL_CELLS, { x: 0, y: 1 }, { x: 1.5, y: 2 }]) {
          const expected = movementPath(job.state, u, to, limit, straight);
          assert.equal(
            field.has(to),
            expected !== null,
            `${name}:${u.id}:${to.x},${to.y}:${limit}:${straight}:可达性`,
          );
          assert.deepEqual(
            field(to),
            expected,
            `${name}:${u.id}:${to.x},${to.y}:${limit}:${straight}`,
          );
        }
      }
    }
  }
  assert.ok(seen.size >= 250);
});

test('导出快照与正式输入、兄弟分支完全隔离', () => {
  const opening = createGame(423470002),
    openingBefore = structuredClone(opening);
  assert.deepEqual(
    applyCommand(opening, { type: 'summon' }),
    applyCommand(opening, { type: 'summon' }),
  );
  assert.throws(() => applyCommand(opening, { type: 'move', unitId: 'missing', x: 1, y: 1 }));
  assert.deepEqual(opening, openingBefore);

  const iso = fixture();
  const attacker = add(iso, 10, 1, 4, 6);
  const target = add(iso, 14, 2, 4, 8);
  target.hp = target.maxHp = 1000;
  const idle = add(iso, 14, 1, 1, 1);
  idle.effects.push({ type: 'burn', owner: 2, from: 1, until: 10, amount: 5 });
  card(iso, 18);
  const isoBefore = structuredClone(iso);
  const command = { type: 'attack' as const, unitId: attacker.id, targetId: target.id };
  assert.equal(inspectCommand(iso, command).status, 'available');
  const a = applyCommand(iso, command);
  const b = applyCommand(iso, command);
  assert.deepEqual(a, structuredClone(a));
  assert.deepEqual(a, b);
  assert.equal(
    unit(a, target.id).effects.some((e) => e.type === 'mark'),
    false,
  );
  unit(a, idle.id).effects[0].amount = 999;
  a.hands[1][0].kind = 1;
  a.turns[1] = 99;
  a.log.push('仅修改导出快照');
  assert.equal(unit(b, idle.id).effects[0].amount, 5);
  assert.equal(b.hands[1][0].kind, 18);
  assert.deepEqual(iso, isoBefore);
});

test('结算中途遇随机边界或异常时丢弃分支，临时模拟源不泄露到后续正式执行', () => {
  const s = fixture();
  const attacker = add(s, 1, 1, 4, 6);
  const target = add(s, 14, 2, 4, 7);
  target.effects.push({ type: 'mark', owner: 1, from: s.ply, until: s.ply + 2, global: true });
  const before = structuredClone(s);
  const command = { type: 'attack' as const, unitId: attacker.id, targetId: target.id };
  assert.equal(inspectCommand(s, command).status, 'uncertain');
  assert.deepEqual(s, before);
  const interrupted = new Error('模拟源中止');
  assert.throws(
    () =>
      applyCommand(s, command, () => {
        throw interrupted;
      }),
    (e) => e === interrupted,
  );
  assert.deepEqual(s, before);
  assert.deepEqual(applyCommand(s, command), applyCommand(before, command));
  assert.deepEqual(s, before);
});

test('满死亡历史的复活与施法者死亡隔离原局面、兄弟分支和外部快照', () => {
  const s = fixture(),
    mage = add(s, 'u19', 1, 3, 4);
  mage.hp = mage.maxHp = 5;
  s.deaths = Array.from({ length: 240 }, (_, i) => ({
    id: `recent-${i}`,
    kind: 1,
    owner: 1,
    ply: s.ply - 1,
    revived: false,
  }));
  const record = Object.assign(s.deaths[239], {
    group: 'history-group',
    sourceNote: { label: '原记录扩展' },
  });
  const command = { type: 'skill' as const, unitId: mage.id, deathId: 'recent-239', x: 4, y: 4 };
  const runtime = structuredClone(s),
    sibling = structuredClone(runtime),
    before = structuredClone(runtime);
  assert.throws(() => applyCommand(runtime, { ...command, x: 3 }));
  const next = applyCommand(runtime, command);
  assert.equal(next.deaths.length, 240);
  assert.equal(next.deaths[0].id, 'recent-1');
  assert.equal(next.deaths.at(-2)!.revived, true);
  assert.deepEqual(next.deaths.at(-2), { ...record, revived: true });
  assert.equal(next.deaths.at(-1)!.kind, 'u19');
  assert.equal(next.deaths.at(-1)!.owner, 1);
  assert.equal(next.deaths.at(-1)!.ply, s.ply);
  assert.deepEqual(next.heads, s.heads);
  assert.deepEqual(runtime, before);
  assert.deepEqual(sibling, before);
  assert.deepEqual(s, before);

  const exported = applyCommand(runtime, command);
  exported.deaths[0].revived = true;
  exported.deaths.at(-2)!.kind = 9;
  assert.equal(runtime.deaths[1].revived, false);
  assert.equal(next.deaths.at(-2)!.kind, 1);

  const aliased = Object.assign(structuredClone(s), { deathAlias: s.deaths.at(-1)! });
  aliased.deaths[239] = aliased.deathAlias;
  const result = applyCommand(aliased, command) as typeof aliased;
  assert.equal(result.deathAlias.revived, false);
  assert.equal(result.deaths.at(-2)!.revived, true);
  assert.equal(aliased.deathAlias.revived, false);
});
