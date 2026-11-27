import test from 'node:test';
import assert from 'node:assert/strict';
import { fixtures } from '../../scripts/native/engine/fixtures/movement';
import { combatFixtures } from '../../scripts/native/engine/fixtures/combat';
import { completeFixtures } from '../../scripts/native/engine/fixtures/phases';
import { preparationFixtures } from '../../scripts/native/engine/fixtures/preparation';
import {
  applyCommand,
  applyRuntimeCommand,
  createCommandInspector,
} from '../../src/engine/commands/game';
import {
  importRuntimePosition,
  forkRuntimePosition,
  pieceById,
} from '../../src/engine/runtime/position';
import { observe } from '../../src/ai/observation';
import { createPlacementQuery, movementPath, ALL_CELLS } from '../../src/engine/core/geometry';
import { allPieces } from '../../src/engine/core/traits';
import type { GameState } from '../../src/engine/types';

const cases = [...fixtures(), ...combatFixtures(), ...completeFixtures(), ...preparationFixtures()];
const plain = <T>(v: T): T => JSON.parse(JSON.stringify(v));
const outcome = (fn: () => GameState) => {
  try {
    return { state: plain(fn()) };
  } catch (e) {
    return { error: (e as Error).message };
  }
};

test('运行分支实体表跨分支、同长度替换、删除与重排均指向当前实体', () => {
  const source = cases.find((c) => c.job.state.units.length >= 3)!.job.state;
  const s = importRuntimePosition(source),
    [a, b, c] = s.units;
  const next = forkRuntimePosition(s);
  next.units[0] = { ...next.units[0], hp: next.units[0].hp + 5 };
  assert.equal(pieceById(next, a.id)!.hp, a.hp + 5);
  assert.equal(pieceById(s, a.id)!.hp, a.hp);
  next.units.splice(0, 1, { ...next.units[0], id: 'kernel-replacement' });
  assert.equal(pieceById(next, 'absent'), undefined);
  assert.equal(pieceById(next, a.id), undefined);
  assert.equal(pieceById(next, 'kernel-replacement')!.id, 'kernel-replacement');
  next.units.reverse();
  assert.equal(pieceById(next, b.id)!.id, b.id);
  assert.equal(pieceById(next, 'kernel-replacement')!.id, 'kernel-replacement');
  assert.equal(pieceById(s, c.id), c);
});

test('新运行分支在全部规则夹具保留成功、失败原子性和公开观察', () => {
  for (const { name, job } of cases) {
    const original = plain(job.state);
    const runtime = importRuntimePosition(job.state);
    const before = plain(runtime);
    const oldInspect = createCommandInspector(job.state);
    const inspect = createCommandInspector(runtime);
    for (const c of job.probes) assert.deepEqual(inspect(c), oldInspect(c), name);
    if (job.command)
      assert.deepEqual(
        outcome(() => applyRuntimeCommand(runtime, job.command!)),
        outcome(() => applyCommand(job.state, job.command!)),
        name,
      );
    assert.deepEqual(plain(runtime), before, name);
    assert.deepEqual(plain(job.state), original, name);
    for (const actor of [1, 2] as const) {
      const exported = observe(runtime, actor);
      assert.deepEqual(plain(exported), plain(observe(job.state, actor)), name);
      assert.ok(!('rng' in exported) && !('seed' in exported) && !('log' in exported));
    }
    assert.deepEqual(plain(runtime), before, name);
  }
});

test('移动可达场保留所有落点的精确路径、顺序和分数距离边界', () => {
  for (const { name, job } of cases) {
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
});
