import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ALL_CELLS,
  applyCommand,
  applyPlayerCommand,
  asTarget,
  attackPath,
  attackRoutes,
  canPlace,
  cardActions,
  commandError,
  createSession,
  deploymentRows,
  dispatch,
  getPlayerView,
  getStats,
  hutSpawnPoints,
  movementPath,
  other,
  parseSession,
  redo,
  targets,
  template,
  undo,
  type Command,
  type GameState,
} from '../../src/engine';
import {
  adjacent,
  cells,
  createAttackQuery,
  createPlacementQuery,
  createPointAttackQuery,
  distance,
  occupant,
  occupants,
  refreshDeployment,
} from '../../src/engine/core/geometry';
import { createCommandInspector, inspectCommand } from '../../src/engine/commands/game';
import { addUnit } from '../../src/engine/setup/deployment';
import { canChoose, startIntent } from '../../src/ui/game/interaction/selection';
import { add, card, fixture, pass, round, unit } from '../helpers';

function rejected(s: GameState, c: Command) {
  const before = structuredClone(s);
  assert.ok(commandError(s, c), JSON.stringify(c));
  assert.throws(() => applyCommand(s, c));
  assert.deepEqual(s, before, '非法命令不能修改状态或消耗随机数');
}

// 同时覆盖本地和公开界面选点及权威命令，不只验证辅助函数。
function deployable(s: GameState, row: number, expected: boolean) {
  const id = card(s, 9);
  for (const position of [s, getPlayerView(s, s.active).state]) {
    const a = cardActions(position, position.hands[s.active].find((c) => c.id === id)!).find(
      (a) => a.id === 'deploy',
    )!;
    assert.ok(a);
    assert.equal(canChoose(position, startIntent(a), { x: 8, y: row }), expected);
  }
  const c: Command = { type: 'deploy', cardId: id, x: 8, y: row };
  assert.equal(commandError(s, c) === null, expected);
  if (expected)
    assert.ok(applyPlayerCommand(s, s.active, c).units.some((u) => u.x === 8 && u.y === row));
  else assert.throws(() => applyPlayerCommand(s, s.active, c));
  s.hands[s.active] = s.hands[s.active].filter((c) => c.id !== id);
}

test('直接相邻判定与占位参照一致，覆盖重叠、多格及格间坐标', () => {
  const s = fixture();
  const a = add(s, 1, 1, 4, 7),
    b = add(s, 1, 2, 4, 7);
  for (const size of [1, 2, 3])
    for (const otherSize of [1, 2, 3])
      for (let dy = -4; dy <= 4; dy += 0.5)
        for (let dx = -4; dx <= 4; dx += 0.5) {
          a.size = size;
          b.size = otherSize;
          b.x = a.x + dx;
          b.y = a.y + dy;
          const expected = cells(a).some((p) => cells(b).some((q) => distance(p, q) === 1));
          assert.equal(adjacent(a, b), expected);
        }
});

test('占位查询保持逐格匹配、叠放栈顶和独立坐标，不把格间点当作占位', () => {
  const s = fixture();
  const first = add(s, 'u25', 1, 4, 7);
  add(s, 'u25', 1, 4, 7);
  const large = add(s, 1, 2, 6, 8);
  large.size = 2;
  const before = structuredClone(s);
  for (let y = 0; y <= 14; y += 0.5)
    for (let x = 0; x <= 10; x += 0.5) {
      const expected = s.units.filter((u) => {
        for (let dy = 0; dy < u.size; dy++)
          for (let dx = 0; dx < u.size; dx++) if (u.x + dx === x && u.y + dy === y) return true;
        return false;
      });
      assert.deepEqual(occupants(s, { x, y }), expected);
      assert.equal(occupant(s, { x, y }), expected[0]);
    }
  assert.equal(occupant(s, first), first);
  assert.deepEqual(cells(large), [
    { x: 6, y: 8 },
    { x: 7, y: 8 },
    { x: 6, y: 9 },
    { x: 7, y: 9 },
  ]);
  for (const u of [first, large]) {
    const points = cells(u);
    points[0].x = -1;
    assert.equal(cells(u)[0].x, u.x);
  }
  assert.deepEqual(s, before);
  assert.equal(canPlace(s, first, { x: 7, y: 9 }), false);
  assert.equal(canPlace(s, first, { x: 8, y: 9 }), true);
});

test('大体型部署行逐行计一枚，实时移动和中立墓地不产生旧缓存行权', () => {
  const s = fixture();
  const large = add(s, 1, 1, 2, 9);
  large.size = 2;
  const support = add(s, 1, 1, 5, 9);
  add(s, 'grave', 1, 6, 10);
  assert.deepEqual(deploymentRows(s, 1), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
  support.y = 10;
  assert.deepEqual(deploymentRows(s, 1), [1, 2, 3, 4, 5, 6, 7, 8, 10]);
  support.owner = 2;
  assert.deepEqual(deploymentRows(s, 1), [1, 2, 3, 4, 5, 6, 7, 8]);
});

test('己方攻击路径可穿过己方基地，敌方路径不可穿过且仍可命中基地', () => {
  const s = fixture(),
    attacker = add(s, 26, 1, 4, 1),
    enemy = add(s, 1, 2, 6, 1);
  assert.ok(attackPath(s, attacker, asTarget(enemy), 2));
  attacker.owner = 2;
  enemy.owner = 1;
  assert.equal(attackPath(s, attacker, asTarget(enemy), 2), null);
  assert.ok(attackPath(s, attacker, { id: 'base-1', owner: 1, x: 5, y: 1 }, 1));
});

test('大体型逐小格移动，校验完整占位且仅在步数耗尽时计一次操作', () => {
  const s = fixture(),
    big = add(s, 'u4', 1, 3, 5);
  big.size = 2;
  rejected(s, { type: 'move', unitId: big.id, x: 5, y: 5 });
  let n = applyCommand(s, { type: 'move', unitId: big.id, x: 4, y: 5 });
  assert.equal(unit(n, big.id).operations, 0);
  assert.equal(unit(n, big.id).moves, 1);
  n = applyCommand(n, { type: 'move', unitId: big.id, x: 5, y: 5 });
  assert.equal(unit(n, big.id).operations, 1);
  assert.equal(unit(n, big.id).mode, 'none');
  add(s, 1, 2, 5, 6);
  rejected(s, { type: 'move', unitId: big.id, x: 4, y: 5 });
  s.units.pop();
  addUnit(s, 's1', 1, { x: 5, y: 6 });
  rejected(s, { type: 'move', unitId: big.id, x: 4, y: 5 });
});

for (const owner of [1, 2] as const) {
  test(`实时部署行需要净领先两枚棋子（玩家 ${owner}）`, () => {
    const row = owner === 1 ? 9 : 5;
    for (const [own, enemy, expected] of [
      [1, 1, false],
      [2, 0, true],
      [2, 1, false],
      [3, 1, true],
    ] as const) {
      let s = fixture();
      s.active = other(owner);
      for (let i = 0; i < own; i++) add(s, 9, owner, 1 + i * 2, row);
      for (let i = 0; i < enemy; i++) add(s, 9, other(owner), 7, row);
      s = pass(s);
      s.summonSlots = 0;
      s = applyCommand(s, { type: 'begin' });
      assert.equal(s.active, owner);
      assert.equal(s.deployRows[owner].includes(row), expected, `${own}:${enemy}`);
      deployable(s, row, expected);
    }
  });
}

test('移动即时变更部署行并在存档、公开投影及悔棋间保持一致', () => {
  const s = fixture();
  add(s, 9, 1, 1, 9);
  const second = add(s, 9, 1, 3, 9);
  refreshDeployment(s, 1);
  const moved = applyCommand(s, { type: 'move', unitId: second.id, x: 3, y: 8 });
  add(moved, 9, 2, 7, 9);
  assert.ok(!moved.deployRows[1].includes(9));
  const restored = parseSession(JSON.stringify(createSession(moved))).present;
  deployable(restored, 9, false);
  deployable(round(restored), 9, false);

  for (const owner of [1, 2] as const) {
    const g = fixture();
    g.active = owner;
    const row = owner === 1 ? 9 : 5;
    const start = owner === 1 ? 8 : 6;
    add(g, 9, owner, 1, row);
    const mover = add(g, 9, owner, 3, start);
    const id = card(g, 9);
    const deploy = { type: 'deploy' as const, cardId: id, x: 8, y: row };
    assert.throws(() => applyCommand(g, deploy), /非法部署/);
    let session = dispatch(createSession(g), { type: 'move', unitId: mover.id, x: 3, y: row });
    assert.ok(session.present.deployRows[owner].includes(row));
    assert.ok(getPlayerView(session.present, owner).state.deployRows[owner].includes(row));
    assert.ok(
      canPlace(
        getPlayerView(session.present, owner).state,
        unit(session.present, mover.id),
        { x: 8, y: row },
        true,
      ),
    );
    const loaded = parseSession(JSON.stringify(session));
    session = dispatch(loaded, deploy);
    assert.ok(session.present.units.some((u) => u.x === 8 && u.y === row));
    assert.deepEqual(redo(undo(session)).present, session.present);
    assert.ok(!deploymentRows(undo(undo(session)).present, owner).includes(row));
    assert.ok(
      applyPlayerCommand(loaded.present, owner, deploy).units.some((u) => u.x === 8 && u.y === row),
    );
  }
});

test('大体型与堆叠棋子分别计入行权，死亡即时撤回且旧档伪造行权被原子拒绝', () => {
  const s = fixture();
  const big = add(s, 5, 1, 1, 9);
  refreshDeployment(s, 1);
  assert.ok(!s.deployRows[1].includes(9) && !s.deployRows[1].includes(10));
  const ally = add(s, 9, 1, 4, 9);
  refreshDeployment(s, 1);
  assert.ok(s.deployRows[1].includes(9) && !s.deployRows[1].includes(10));
  const counter = add(s, 9, 2, 7, 9);
  refreshDeployment(s, 1);
  assert.ok(!s.deployRows[1].includes(9));
  add(s, 9, 1, ally.x, ally.y); // 统计独立棋子数量，不统计去重后的占格数。
  refreshDeployment(s, 1);
  assert.ok(s.deployRows[1].includes(9));
  assert.equal(big.size, 2);
  assert.equal(counter.owner, 2);

  const d = fixture();
  const first = add(d, 9, 1, 1, 9);
  add(d, 9, 1, 3, 9);
  const foe = add(d, 26, 2, 1, 8);
  first.hp = 1;
  d.active = 2;
  const next = applyCommand(d, { type: 'attack', unitId: foe.id, targetId: first.id });
  assert.ok(!next.deployRows[1].includes(9));
  next.active = 1;
  next.deployRows[1].push(9);
  const id = card(next, 9);
  const before = structuredClone(next);
  assert.throws(() => applyCommand(next, { type: 'deploy', cardId: id, x: 8, y: 9 }), /非法部署/);
  assert.deepEqual(next, before);
  assert.ok(!parseSession(JSON.stringify(createSession(next))).present.deployRows[1].includes(9));
});

test('决策内攻击路径复用保留自动正面偏好、方向顺序、重叠和穿透边界', () => {
  for (const owner of [1, 2] as const)
    for (const overlap of [false, true]) {
      const s = fixture();
      s.active = owner;
      const source = add(s, 26, owner, 4, owner === 1 ? 4 : 8);
      const victim = add(s, 24, owner === 1 ? 2 : 1, 4, 6);
      if (overlap) {
        source.size = 2;
        victim.x = source.x + 1;
        victim.y = source.y;
      }
      add(s, 'wall', owner === 1 ? 2 : 1, 5, 7);
      add(s, 'u25', owner === 1 ? 2 : 1, victim.x, victim.y);
      add(s, 5, owner === 1 ? 2 : 1, 6, 6);
      add(s, 'u25', owner, 6, 6);
      add(s, 'grave', owner, 3, 6);
      add(s, 26, owner === 1 ? 2 : 1, 5, owner === 1 ? 13 : 1);
      const landmark = add(s, 's1', owner === 1 ? 2 : 1, victim.x, victim.y);
      s.units.pop();
      s.landmarks = [landmark];
      const before = structuredClone(s),
        query = createAttackQuery(s),
        inspect = createCommandInspector(s);
      for (const target of [...targets(s), asTarget(source)])
        for (const limit of [0, 1.5, 4, 7, 20])
          for (const pierce of [true, false]) {
            const expected = attackRoutes(s, source, target, limit, pierce);
            const directions = expected.map((route) => route.direction);
            assert.deepEqual(query.directions(source, target, limit, pierce), directions);
            assert.deepEqual(query.routes(source, target, limit, pierce), expected);
            for (const direction of [undefined, 'down', 'up', 'right', 'left'] as const) {
              const path = attackPath(s, source, target, limit, direction, pierce);
              assert.deepEqual(query.path(source, target, limit, direction, pierce), path);
              assert.deepEqual(
                query.path(
                  { ...source, mode: 'attack', shots: 0 },
                  target,
                  limit,
                  direction,
                  pierce,
                ),
                path,
              );
              const command = {
                type: 'attack' as const,
                unitId: source.id,
                targetId: target.id,
                ...(direction ? { direction } : {}),
              };
              assert.deepEqual(inspect(command), inspectCommand(s, command));
            }
            const returned = query.routes(source, target, limit, pierce);
            if (returned[0]) {
              returned[0].path[0].x = -1;
              returned[0].direction = returned[0].direction === 'left' ? 'right' : 'left';
            }
            assert.deepEqual(query.routes(source, target, limit, pierce), expected);
            const returnedDirections = query.directions(source, target, limit, pierce);
            returnedDirections.reverse();
            returnedDirections.push('up');
            assert.deepEqual(query.directions(source, target, limit, pierce), directions);
            assert.deepEqual(query.routes(source, target, limit, pierce), expected);
            const auto = query.path(source, target, limit, undefined, pierce);
            if (auto?.[0]) auto[0].x = -1;
            assert.deepEqual(
              query.path(source, target, limit, undefined, pierce),
              attackPath(s, source, target, limit, undefined, pierce),
            );
          }
      assert.deepEqual(s, before);
      const moved = { ...source, x: 1, y: 2 };
      assert.deepEqual(
        query.path(moved, asTarget(victim), 7),
        attackPath(s, moved, asTarget(victim), 7),
      );
      for (const [from, target] of [
        [moved, asTarget(victim)],
        [source, asTarget({ ...victim, x: 1, y: 3 })],
      ] as const)
        assert.deepEqual(
          query.directions(from, target, 7),
          attackRoutes(s, from, target, 7).map((route) => route.direction),
        );
    }
});

test('基地与实体同名的兼容局面分别保持排除整枚阻挡实体与取消基地封锁', () => {
  const s = fixture(),
    source = add(s, 26, 1, 5, 10),
    blocker = add(s, 26, 2, 5, 11);
  blocker.id = 'base-2';
  const base = targets(s).find((target) => target.id === 'base-2' && !target.unit)!,
    query = createAttackQuery(s);
  const expected = attackPath(s, source, base, 4);
  assert.ok(expected?.some((point) => point.x === blocker.x && point.y === blocker.y));
  assert.deepEqual(query.path(source, base, 4), expected);
  assert.deepEqual(query.routes(source, base, 4), attackRoutes(s, source, base, 4));
  assert.deepEqual(
    query.directions(source, base, 4),
    attackRoutes(s, source, base, 4).map((route) => route.direction),
  );

  const s2 = fixture(),
    source2 = add(s2, 26, 1, 5, 12),
    victim = add(s2, 26, 2, 6, 13);
  victim.id = 'base-2';
  const target = asTarget(victim),
    query2 = createAttackQuery(s2),
    expected2 = attackPath(s2, source2, target, 4);
  assert.ok(expected2?.some((point) => point.x === 5 && point.y === 13));
  assert.deepEqual(query2.path(source2, target, 4), expected2);
  assert.deepEqual(query2.routes(source2, target, 4), attackRoutes(s2, source2, target, 4));
  assert.deepEqual(
    query2.directions(source2, target, 4),
    attackRoutes(s2, source2, target, 4).map((route) => route.direction),
  );
});

test('单来源纯落点射程场保留多格起点、敌方终点、基地封锁与分数距离', () => {
  for (const owner of [1, 2] as const)
    for (const size of [1, 2]) {
      const s = fixture(),
        source = add(s, size === 1 ? 26 : 5, owner, 3, 4);
      const opponent = owner === 1 ? 2 : 1;
      add(s, 'wall', opponent, 5, 5);
      add(s, 5, opponent, 6, 6);
      add(s, 'u25', owner, 5, 7);
      add(s, 'u25', owner, 5, 7);
      const landmark = add(s, 's1', opponent, 5, 6);
      s.units.pop();
      s.landmarks = [landmark];
      const before = structuredClone(s);
      for (const limit of [-1, 0, 0.5, 1.5, 3, 5.5, 20]) {
        const query = createPointAttackQuery(s, source, limit);
        for (const point of [...ALL_CELLS, { x: 0, y: 1 }, { x: 1.5, y: 2 }])
          assert.equal(
            query.has(point),
            attackPath(s, source, point, limit) !== null,
            `${owner}:${size}:${limit}:${point.x},${point.y}`,
          );
      }
      assert.deepEqual(s, before);
    }
});

test('小屋和王城的整批召唤格与逐格占位、射程和棋盘顺序一致', () => {
  for (const owner of [1, 2] as const)
    for (const kind of ['u22', 'citadel'] as const) {
      const s = fixture();
      const hut = add(s, kind, owner, 3, 5);
      if (kind === 'citadel') hut.size = 2;
      add(s, 'wall', other(owner), 5, 5);
      add(s, 23, owner, 7, 8);
      add(s, 'u25', owner, 2, 8);
      add(s, 'u25', owner, 2, 8);
      add(s, 'grave', other(owner), 4, 7);
      const runner = add(s, 'u12p', 1, 4, 7);
      runner.mode = 'move';
      runner.moves = 1;
      s.transitUnitId = runner.id;
      s.landmarks = [template('s1', other(owner), 0, { x: 3, y: 4 }, 'land')];
      const r = { kind: 'hut-spawn' as const, source: structuredClone(hut), owner, amount: 0 };
      for (const bonus of [-3.5, 0.5, 20]) {
        hut.rangeBonus = bonus;
        const before = structuredClone(s);
        const range = getStats(s, hut).range;
        const expected = ALL_CELLS.filter(
          (at) =>
            canPlace(s, template(20, owner, s.turns[owner], at), at) &&
            attackPath(s, hut, at, range),
        );
        assert.deepEqual(hutSpawnPoints(s, r), expected);
        assert.deepEqual(s, before);
      }
    }
});

test('批量占位与移动索引与权威查询一致，新批次不沿用旧缓存', () => {
  const s = fixture();
  add(s, 'u25', 1, 3, 5);
  add(s, 'u25', 1, 3, 5);
  add(s, 23, 1, 5, 6);
  add(s, 'grave', 1, 7, 6);
  add(s, 'u7', 2, 1, 8);
  const land = add(s, 's1', 1, 4, 7);
  s.units.pop();
  s.landmarks = [land];
  add(s, 2, 1, 4, 7);
  const before = structuredClone(s),
    q = createPlacementQuery(s);
  const units = [
    ...s.units,
    template('u27', 1, 0, { x: 1, y: 1 }),
    template('s1', 2, 0, { x: 1, y: 1 }),
  ];
  for (const u of units)
    for (const p of ALL_CELLS)
      for (const deployment of [false, true])
        for (const ignore of [[], [s.units[0].id], [s.units[0].id, s.units[1].id]])
          assert.equal(q.canPlace(u, p, deployment, ignore), canPlace(s, u, p, deployment, ignore));
  assert.deepEqual(s, before);

  const m = fixture(),
    u = add(m, 13, 1, 4, 5);
  add(m, 1, 2, 4, 6);
  add(m, 23, 1, 6, 6);
  const mq = createPlacementQuery(m);
  for (const p of ALL_CELLS)
    for (const straight of [false, true])
      assert.deepEqual(mq.movementPath(u, p, 3, straight), movementPath(m, u, p, 3, straight));

  const fresh = fixture(),
    a = add(fresh, 1, 1, 3, 9),
    b = add(fresh, 1, 1, 5, 8);
  const ghost = template(1, 1, 0, { x: 7, y: 9 });
  assert.equal(createPlacementQuery(fresh).canPlace(ghost, ghost, true), false);
  b.y = 9;
  assert.equal(canPlace(fresh, ghost, ghost, true), true);
  assert.equal(createPlacementQuery(fresh).canPlace(ghost, ghost, true), true);
  a.owner = 2;
  assert.equal(createPlacementQuery(fresh).canPlace(ghost, ghost, true), false);
});
