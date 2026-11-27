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
  createGame,
  inspectCommand,
} from '../../src/engine/commands/game';
import { clonePosition } from '../../src/engine/core/clone';
import { ALL_CELLS, createPlacementQuery, movementPath } from '../../src/engine/core/geometry';
import { allPieces } from '../../src/engine/core/traits';
import {
  forkRuntimePosition,
  importRuntimePosition,
  pieceById,
} from '../../src/engine/runtime/position';
import { observe } from '../../src/ai/observation';
import type { GameState } from '../../src/engine/types';
import { add, card, fixture, unit } from '../helpers';

const cases = [...fixtures(), ...combatFixtures(), ...completeFixtures(), ...preparationFixtures()];
const plain = <T>(v: T): T => JSON.parse(JSON.stringify(v));
const outcome = (fn: () => GameState) => {
  try {
    return { state: plain(fn()) };
  } catch (e) {
    return { error: (e as Error).message };
  }
};

function boardLayoutKey(s: GameState) {
  return JSON.stringify([
    s.active,
    s.units.map((u) => [u.id, u.kind, u.owner, u.x, u.y, u.size, u.silenced, u.traits, u.group]),
    (s.landmarks ?? []).map((u) => [u.id, u.kind, u.owner, u.x, u.y, u.size, u.hp, u.dormantSince]),
  ]);
}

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

test('局面复制保留嵌套引用与非普通扩展回退，输入及导出快照完全隔离', () => {
  const s = fixture();
  const u = add(s, 'u12', 1, 3, 5);
  u.abilityCharges = { u6: { charge: 2, readyCharge: 1, chargeType: 'skill', lastCharge: 1 } };
  u.effects.push({ type: 'burn', from: 1, until: 10, owner: 2, amount: 10 });
  s.pending.push({ kind: 'bounce', owner: 1, source: u, amount: 30 });
  s.summonOffer = { owner: 1, groups: [s.hands[1]], count: 2 };
  const sparse = new Array(3);
  sparse[2] = undefined;
  const extended = { ...s, optional: undefined, sparse, self: null as unknown };
  extended.self = extended;
  const before = structuredClone(extended);
  const copy = clonePosition(extended);
  assert.deepEqual(copy, before);
  assert.equal(copy.self, copy);
  assert.equal(copy.pending[0].source, copy.units[0]);
  assert.equal(copy.summonOffer!.groups[0], copy.hands[1]);
  copy.units[0].effects[0].amount = 999;
  copy.units[0].abilityCharges!.u6!.charge = 999;
  copy.hands[1].length = 0;
  assert.deepEqual(extended, before);

  const shared = { value: 1 };
  const mapped = { ...s, shared, nested: new Map([['shared', shared]]) };
  const mappedCopy = clonePosition(mapped);
  assert.deepEqual(mappedCopy, structuredClone(mapped));
  assert.equal(mappedCopy.nested.get('shared'), mappedCopy.shared);
  assert.notEqual(mappedCopy.shared, shared);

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
  const runtime = importRuntimePosition(s),
    sibling = forkRuntimePosition(runtime),
    before = structuredClone(runtime);
  assert.throws(() => applyRuntimeCommand(runtime, { ...command, x: 3 }));
  const next = applyRuntimeCommand(runtime, command);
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
  assert.equal(result.deathAlias, result.deaths.at(-2));
  assert.equal(result.deathAlias.revived, true);
  assert.equal(aliased.deathAlias.revived, false);
});
