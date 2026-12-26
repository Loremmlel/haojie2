import assert from 'node:assert/strict';
import test from 'node:test';
import { isDeepStrictEqual } from 'node:util';
import { add, fixture } from '../helpers';
import { classicRelations } from '../../src/ai/classic/relations';
import { ALL_CELLS, selectableAttackRoutes } from '../../src/engine/core/geometry';
import { asTarget } from '../../src/engine/core/state';
import { decoderFrontier, decoderTree } from '../../src/ai/classic/decoder';
import { observe } from '../../src/ai/observation';
import { combatFixtures } from '../../scripts/native/engine/fixtures/combat';
import { completeFixtures } from '../../scripts/native/engine/fixtures/phases';
import { preparationFixtures } from '../../scripts/native/engine/fixtures/preparation';
import { fixtures } from '../../scripts/native/engine/fixtures/movement';
import { applyCommand, inspectCommand } from '../../src/engine/commands/game';
import { hutSpawnPoints } from '../../src/engine/commands/reactions';
import type { Command, Kind } from '../../src/engine/types';

test('复活前缀与正式命令共用全局四回合窗口，个人时钟不缩短窗口', () => {
  const { state, probes } = completeFixtures().find(
    (f) => f.name === 'complete-revival-window',
  )!.job;
  const expected = ['edge', 'recent'];
  assert.deepEqual(
    probes.filter((c) => inspectCommand(state, c).status === 'available').map((c) => c.deathId),
    expected,
  );
  const choices = decoderTree(observe(state)).find((n) => n.focus === 'death')!.choices!;
  assert.deepEqual(
    choices.map((c) => c.deathId),
    expected,
  );
});

test('普通局实体分别保留实际阵营和来源，反应中的墓地仍为中立', () => {
  const s = fixture();
  add(s, 1, 1, 3, 3);
  add(s, 1, 2, 3, 5);
  const grave = add(s, 'grave', 1, 4, 3);
  s.pending.push({ kind: 'reflect', owner: 2, source: { ...grave, owner: 2 }, amount: 5 });
  const { entities, affiliations, relations } = classicRelations(observe(s, 2));
  const expected = [
    [0, 0],
    [1, 1],
    [-1, -1],
    [-1, -1],
    [1, 1],
    [0, -1],
    [0, 1],
  ];
  assert.deepEqual(affiliations, expected);
  for (const [i, [side]] of expected.entries())
    for (const [j, [other]] of expected.entries())
      assert.equal(relations[(i * entities + j) * 8 + 6], Number(side !== 0 && side === other));
});

test('冲撞解码排除随机免疫后无处落脚的命令，保留有余步的冲撞', () => {
  for (const moves of [1, 2]) {
    const { job } = fixtures().find((f) => f.name === `rush-random-immunity-${moves}`)!;
    const before = structuredClone(job.state);
    const command: Command = { type: 'move', unitId: job.state.units[0].id, x: 4, y: 7 };
    assert.equal(inspectCommand(job.state, command).status, 'uncertain');
    assert.doesNotThrow(() => applyCommand(job.state, command, () => 0.99));
    if (moves === 1) assert.throws(() => applyCommand(job.state, command, () => 0), /剩余移动次数/);
    else assert.doesNotThrow(() => applyCommand(job.state, command, () => 0));
    const observation = observe(job.state);
    const root = decoderFrontier(observation, []);
    const source = root.choices!.findIndex((c) => c.unitId === command.unitId);
    const actions = decoderFrontier(observation, [source]);
    const action = actions.choices!.findIndex((c) => c.type === 'move');
    const points = decoderFrontier(observation, [source, action]);
    assert.equal(
      points.choices!.some((c) => c.x === 4 && c.y === 7),
      moves === 2,
    );
    assert.deepEqual(job.state, before);
  }
});

test('小屋反应不能封死小BW最后一步，仍可放弃、另选格子或撞穿无保护的随从', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('rush-hut-'))) {
    const guarded = name !== 'rush-hut-open';
    const { state, probes } = job;
    const before = structuredClone(state);
    let after = applyCommand(state, probes[0]);
    if (name === 'rush-hut-queued') after = applyCommand(after, { type: 'react' });
    assert.equal(after.transitUnitId, state.units[0].id);
    assert.equal(decoderFrontier(observe(after), []).choices!.length === 0, guarded);
    const tree = decoderTree(observe(state));
    assert.ok(tree.every((f) => f.leaf || f.choices!.length > 0));
    const leaves = tree.flatMap((f) => (f.command ? [f.command] : []));
    assert.ok(leaves.some((c) => c.x === undefined));
    assert.ok(leaves.some((c) => c.x === 5 && c.y === 7));
    assert.equal(
      leaves.some((c) => c.x === 4 && c.y === 7),
      !guarded,
    );
    assert.deepEqual(state, before);
  }
});

test('小屋与王城来源耗尽后只保留无参反应，来源仍在时保留全部落点', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('hut-queue-'))) {
    const { state } = job;
    const r = state.pending[0];
    const live = name.startsWith('hut-queue-live-');
    const points = hutSpawnPoints(state, r);
    assert.equal(points.length > 0, live);
    const tree = decoderTree(observe(state));
    const leaves = tree.flatMap((f) => (f.command ? [f.command] : []));
    if (live) {
      const commands: Command[] = points.map((at) => ({ type: 'react', ...at }));
      if (r.source.kind === 'u22') commands.unshift({ type: 'react' });
      assert.deepEqual(leaves, commands);
    } else {
      const expected = applyCommand(state, { type: 'react' });
      for (const at of ALL_CELLS)
        assert.deepEqual(applyCommand(state, { type: 'react', ...at }), expected);
      assert.ok(tree.every((f) => f.leaf || f.choices!.length === 1));
      assert.deepEqual(leaves, [{ type: 'react' }]);
    }
  }
});

test('唯一王城召唤点必定堵门时须提前排除触发它的冲撞', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('rush-into-city-'))) {
    const move = job.probes[0];
    const next = applyCommand(job.state, move);
    const safe = name.endsWith('-open');
    const at = { x: 4, y: 7 };
    assert.deepEqual(hutSpawnPoints(next, next.pending[0]), [at]);
    assert.equal(inspectCommand(next, { type: 'react' }).status, 'invalid');
    const after = applyCommand(next, { type: 'react', ...at });
    assert.equal(decoderFrontier(observe(after), []).choices!.length > 0, safe);
    const tree = decoderTree(observe(job.state));
    assert.equal(
      tree.some((n) => isDeepStrictEqual(n.command, move)),
      safe,
    );
  }
});

test('王城之后还有死亡射击也须有出路，随机免疫不能只取有利分支', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('rush-before-shot-'))) {
    const { state, probes } = job;
    const before = structuredClone(state);
    const next = applyCommand(state, probes[0]);
    assert.equal(next.pending[0].kind, 'death-shot');
    if (name.endsWith('-immune')) {
      const targetId = next.units.find((u) => u.kind === '17p')!.id;
      for (const roll of [0, 0.99]) {
        const after = applyCommand(next, { type: 'react', targetId }, () => roll);
        assert.equal(decoderFrontier(observe(after), []).choices!.length > 0, roll === 0.99);
      }
    }
    const leaves = decoderTree(observe(state)).flatMap((f) => (f.command ? [f.command] : []));
    assert.ok(leaves.some((c) => isDeepStrictEqual(c, probes[1])));
    assert.equal(
      leaves.some((c) => isDeepStrictEqual(c, probes[0])),
      name.endsWith('-rescue') || name.endsWith('-terminal'),
      name,
    );
    assert.deepEqual(state, before);
  }
});

test('死亡射击或无相勾必须解围时保留唯一解，直接终局也可选', () => {
  for (const { name, job } of fixtures().filter(
    (f) => f.name.startsWith('rush-shot-') || f.name === 'rush-pull-rescue',
  )) {
    const { state, probes } = job;
    const before = structuredClone(state);
    const skipped = applyCommand(state, probes[1]);
    assert.equal(decoderFrontier(observe(skipped), []).choices!.length, 0);
    const next = applyCommand(state, probes[0]);
    if (name.endsWith('-terminal')) assert.equal(next.winner, 2);
    else assert.ok(decoderFrontier(observe(next), []).choices!.length);
    const tree = decoderTree(observe(state));
    assert.deepEqual(
      tree.flatMap((n) => (n.command ? [n.command] : [])),
      [probes[0]],
      name,
    );
    assert.deepEqual(state, before);
  }
});

test('死亡射击无法改变已有空位时保留超过枚举预算的穿透目标', () => {
  const { job } = fixtures().find((f) => f.name === 'rush-unrelated-shot')!;
  const shot = job.probes[0];
  for (const roll of [0, 0.99]) {
    const next = applyCommand(job.state, shot, () => roll);
    const move: Command = { type: 'move', unitId: next.units[0].id, x: 5, y: 6 };
    assert.equal(inspectCommand(next, move).status, 'available');
  }
  assert.ok(decoderTree(observe(job.state)).some((n) => isDeepStrictEqual(n.command, shot)));
});

test('连续王城召唤须找到能续步的落点，最后十点上限召唤后释放原格', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('rush-city-'))) {
    const { state, probes } = job;
    const before = structuredClone(state);
    const sacrifice = name === 'rush-city-sacrifice';
    const next = applyCommand(state, probes[1]);
    assert.equal(next.pending.length, sacrifice ? 2 : 1);
    assert.equal(inspectCommand(next, { type: 'react' }).status, 'invalid');
    if (!sacrifice) {
      const [first, second] = hutSpawnPoints(next, next.pending[0]);
      assert.deepEqual(first, { x: 4, y: 7 });
      for (const point of [first, second]) {
        const after = applyCommand(next, { type: 'react', ...point });
        assert.equal(decoderFrontier(observe(after), []).choices!.length > 0, point === second);
      }
    }
    const tree = decoderTree(observe(state));
    assert.ok(tree.every((f) => f.leaf || f.choices!.length > 0));
    const leaves = tree.flatMap((f) => (f.command ? [f.command] : []));
    assert.ok(leaves.every((c) => c.x !== undefined));
    assert.ok(leaves.some((c) => isDeepStrictEqual(c, probes[1])));
    assert.equal(
      leaves.some((c) => isDeepStrictEqual(c, probes[0])),
      sacrifice,
      name,
    );
    assert.deepEqual(state, before);
  }
});

test('普攻、死亡射击、突袭和治疗反击策反独行侠后须保留续步，致死突袭仍可选', () => {
  for (const { name, job } of fixtures().filter((f) => f.name.startsWith('rush-convert-'))) {
    const { state, probes } = job;
    const before = structuredClone(state);
    const tree = decoderTree(observe(state));
    assert.ok(
      tree.every((f) => f.leaf || f.choices!.length > 0),
      name,
    );
    for (const [index, command] of probes.entries()) {
      const after = applyCommand(state, command);
      const lethal = name.endsWith('-lethal');
      const beforeHeal = name.endsWith('-reforge') && index === 2;
      const safe = name.endsWith('-open') || lethal || beforeHeal;
      assert.equal(
        after.units.find((u) => u.kind === 23)?.owner,
        lethal ? undefined : beforeHeal ? 2 : 1,
      );
      assert.equal(decoderFrontier(observe(after), []).choices!.length > 0, safe, name);
      assert.equal(
        tree.some((f) => isDeepStrictEqual(f.command, command)),
        safe,
        name,
      );
    }
    assert.deepEqual(state, before);
  }
});

test('反制层数超出精确展开预算时仍保留不会触发反击的附魔', () => {
  const { job } = fixtures().find((f) => f.name === 'rush-safe-enchantment')!;
  const command = job.probes[0];
  assert.equal(inspectCommand(job.state, command).status, 'uncertain');
  for (const roll of [0, 0.99]) {
    const next = applyCommand(job.state, command, () => roll);
    assert.equal(next.units.find((u) => u.kind === 23)!.owner, 2);
  }
  assert.ok(decoderTree(observe(job.state)).some((f) => isDeepStrictEqual(f.command, command)));
});

test('穿透首击遇到随机免疫后，指定来向与逐格路径都要检查后续射程和重复攻击', () => {
  for (const kind of ['3p', 9]) {
    const { job } = combatFixtures().find((f) => f.name === `piercing-after-immunity-${kind}`)!;
    const before = structuredClone(job.state);
    const tree = decoderTree(observe(job.state));
    const leaves = tree.flatMap((f) => (f.command ? [f.command] : []));
    for (const command of job.probes) {
      assert.equal(inspectCommand(job.state, command).status, 'uncertain');
      const safe = command.path?.length === 2;
      for (const roll of [0, 0.99]) {
        const play = () => applyCommand(job.state, command, () => roll);
        if (safe || (kind === '3p' && roll === 0)) assert.doesNotThrow(play);
        else assert.throws(play, kind === '3p' ? /穿透路径不合法/ : /射手不能重复攻击/);
      }
      assert.equal(
        leaves.some((c) => isDeepStrictEqual(c, command)),
        safe,
      );
    }
    assert.deepEqual(job.state, before);
  }
});

test('重铸穿过反制后，首个祭品的亡语不能提前移除第二个祭品', () => {
  const { job } = completeFixtures().find((f) => f.name === 'complete-reforge-after-counter')!;
  const [unsafe, reverse] = job.probes;
  assert.equal(inspectCommand(job.state, unsafe).status, 'uncertain');
  assert.doesNotThrow(() => applyCommand(job.state, unsafe, () => 0));
  assert.throws(() => applyCommand(job.state, unsafe, () => 0.99), /仍在场上/);
  assert.doesNotThrow(() => applyCommand(job.state, reverse, () => 0.99));
  const choices = () =>
    decoderTree(observe(job.state)).flatMap((f) =>
      f.command?.mode === 'double' ? [f.command] : [],
    );
  assert.deepEqual(choices(), [reverse]);
  job.state.units[1].effects.pop();
  assert.deepEqual(choices(), [unsafe, reverse]);
});

test('同一改判来源可以选择任意一张当回合手牌', () => {
  const { job } = preparationFixtures().find((f) => f.name.endsWith('reroll-multiple-cards'))!;
  const observation = observe(job.state),
    root = decoderFrontier(observation, []),
    source = root.choices!.findIndex((c) => c.unitId === job.probes[0].unitId);
  assert.ok(source >= 0);
  assert.deepEqual(root.choices![source], { type: '', unitId: job.probes[0].unitId });
  const actions = decoderFrontier(observation, [source]);
  for (const command of job.probes) {
    const action = actions.choices!.findIndex((c) => c.cardId === command.cardId);
    assert.ok(action >= 0);
    assert.deepEqual(decoderFrontier(observation, [source, action]).command, command);
  }
});

test('普通攻击只有自动表示，击退和正面护甲保留全部不同来向', () => {
  for (const [kind, target, silenced, directional] of [
    [9, 13, false, false],
    ['u20', 13, false, true],
    ['u20', 13, true, false],
    [9, 24, false, true],
    [9, 24, true, false],
  ] as const) {
    const s = fixture(),
      u = add(s, kind, 1, 4, 6),
      v = add(s, target, 2, 5, 7);
    (target === 24 ? v : u).silenced = silenced;
    const choices = decoderTree(observe(s)).flatMap((n) =>
      n.command?.type === 'attack' && n.command.unitId === u.id && n.command.targetId === v.id
        ? [n.command.direction]
        : [],
    );
    const routes = selectableAttackRoutes(s, u, asTarget(v)).map((r) => r.direction);
    if (directional) assert.ok(routes.length > 1);
    assert.deepEqual(choices, directional ? routes : [undefined]);
  }
});

test('关系攻击资格与正式预检一致，涵盖治疗、反击、蓄力和基地', () => {
  function check(kind: Kind, target: Kind, owner: 1 | 2, charge: number, expected: boolean) {
    const s = fixture(),
      u = add(s, kind, 1, 5, 2),
      v = add(s, target, owner, 5, 3);
    u.readyCharge = u.charge = charge;
    u.chargeType = 'attack';
    const { entities, relations } = classicRelations(observe(s));
    for (const [column, id] of [
      [1, 'base-1'],
      [4, v.id],
    ] as const) {
      const legal =
        inspectCommand(s, { type: 'attack', unitId: u.id, targetId: id }).status !== 'invalid';
      assert.equal(
        relations[(3 * entities + column) * 8 + 7],
        Number(legal),
        String(kind) + '/' + id,
      );
      if (id === v.id) assert.equal(legal, expected);
      if (id === 'base-1') {
        assert.equal(relations[(3 * entities + column) * 8 + 4], 1);
        assert.equal(legal, false);
      }
    }
  }
  check(2, 13, 1, 0, true);
  check(9, 13, 1, 0, false);
  check(9, 16, 1, 0, true);
  check(9, '17p', 2, 0, true);
  check(9, 'slayer', 2, 0, true);
  check(4, 13, 2, 1, false);
  check(4, 13, 2, 2, true);
  check('u21', 13, 1, 0, true);
});

test('重叠占位保留独立的原地命中，u28 仍可提交逐格路径', () => {
  const s = fixture(),
    victim = add(s, 13, 2, 4, 6),
    source = add(s, 'u20', 1, 4, 6);
  source.size = 2;
  const commands = decoderTree(observe(s)).flatMap((f) =>
    f.command?.type === 'attack' &&
    f.command.unitId === source.id &&
    f.command.targetId === victim.id
      ? [f.command]
      : [],
  );
  assert.equal(commands.filter((c) => !c.direction).length, 1);
  assert.ok(commands.some((c) => c.direction));
  const { job } = combatFixtures().find((f) => f.name === 'cannon-piercing-fixed')!;
  assert.ok(
    decoderTree(observe(job.state)).some(
      (f) =>
        f.command?.path && JSON.stringify(f.command.path) === JSON.stringify(job.command?.path),
    ),
  );
});
