import assert from 'node:assert/strict';
import test from 'node:test';
import { createGame } from '../../src/engine';
import { applyRuntimeCommand } from '../../src/engine/commands/game';
import { importRuntimePosition } from '../../src/engine/runtime/position';
import { planKey, positionKey } from '../../src/ai/observation';
import { structuredKey, structuredSeed } from '../../src/ai/simulation/structured-key';
import { createStateKeys } from '../../src/ai/simulation/state-key';
import { distribution } from '../../src/ai/simulation/simulate';

test('搜索快照键遵守固定字段协议，独立快照与新的搜索上下文不共享旧结果', () => {
  const s = createGame(19),
    keys = createStateKeys();
  assert.equal(keys.positionKey(s), positionKey(s));
  assert.equal(keys.fingerprint(s), planKey(s));
  const next = structuredClone(s);
  next.bases[1]--;
  assert.notEqual(keys.positionKey(next), keys.positionKey(s));
  assert.equal(keys.fingerprint(next), planKey(next));
  // 权威状态可以修改，但不得再传给旧的只读缓存；新搜索必须创建自己的上下文。
  s.bases[2]--;
  const fresh = createStateKeys();
  assert.equal(fresh.positionKey(s), positionKey(s));
  assert.equal(fresh.fingerprint(s), planKey(s));
});

test('复用结构化键不改变精确与抽样随机分布、权重或工作量', () => {
  const s = createGame(19),
    original = structuredClone(s);
  for (const limit of [2, 64]) {
    const expected = distribution(s, { type: 'summon' }, limit, 3);
    assert.ok(expected.outcomes.length > 0);
    const actual = distribution(
      s,
      { type: 'summon' },
      limit,
      3,
      0,
      undefined,
      createStateKeys().positionKey,
    );
    assert.deepEqual(actual, expected);
  }
  assert.deepEqual(s, original);
});

test('搜索内部运行分支保持精确与抽样概率、预算及后续分支隔离', () => {
  const original = createGame(19),
    saved = structuredClone(original),
    runtime = importRuntimePosition(original);
  for (const limit of [2, 64]) {
    const expected = distribution(original, { type: 'summon' }, limit, 3);
    const actual = distribution(
      runtime,
      { type: 'summon' },
      limit,
      3,
      0,
      undefined,
      positionKey,
      applyRuntimeCommand,
    );
    assert.deepEqual(actual, expected);
    const snapshots = structuredClone(actual.outcomes);
    for (const out of actual.outcomes)
      assert.deepEqual(
        distribution(
          out.state,
          { type: 'summon' },
          limit,
          3,
          0,
          undefined,
          positionKey,
          applyRuntimeCommand,
        ),
        distribution(out.state, { type: 'summon' }, limit, 3),
      );
    assert.deepEqual(actual.outcomes, snapshots);
    assert.deepEqual(runtime, saved);
  }
  assert.deepEqual(original, saved);
});

test('结构化键独立于对象插入顺序并保留数组、类型与 Unicode 差异', () => {
  assert.equal(
    structuredKey({ z: -0, '🦋': [false, null], a: undefined }),
    structuredKey({ '🦋': [false, null], z: 0 }),
  );
  assert.notEqual(structuredKey([1, '2']), structuredKey(['1', 2]));
  assert.notEqual(structuredKey({}), structuredKey({ x: null }));
  const vector = { '🦋': [false, null], é: 3.25, z: -0 };
  assert.equal(structuredKey(vector), 'ak1-4580dbb8ae103a42');
  assert.equal(structuredSeed(vector), 2920299074);
});
