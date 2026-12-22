import assert from 'node:assert/strict';
import test from 'node:test';
import { isDeepStrictEqual } from 'node:util';
import {
  CATALOG,
  SYNTHESIS_RECIPES,
  applyCommand,
  asTarget,
  createGame,
  firelordStrike,
  getStats,
  isLegal,
  type GameState,
} from '../../src/engine';
import { targets } from '../../src/engine/core/geometry';
import { completeFixtures } from '../../scripts/native/engine/fixtures/phases';
import { decoderTree } from '../../src/ai/classic/decoder';
import { hitDistance } from '../../src/ai/evaluation/spatial';
import { analyzePayload, attackPressure, hitPackets } from '../../src/ai/evaluation/threats';
import { imagined, observe } from '../../src/ai/observation';
import {
  attackCandidates,
  candidateGroups,
  commandPriority,
  iterateCandidateGroups,
} from '../../src/ai/planning/candidates';
import { distribution } from '../../src/ai/simulation/simulate';
import type { Difficulty } from '../../src/ai/types';
import { add, card, fixture } from '../helpers';

const levels: Difficulty[] = ['easy', 'medium', 'hard', 'extreme'];
const options = (s: GameState, d: Difficulty) =>
  candidateGroups(imagined(observe(s)), d).flatMap((g) => g.commands);

test('虹吸的基地方向只在手工 AI 候选中筛选，玩家与神经解码保留双向合法操作', () => {
  const cases = completeFixtures().filter((f) => f.name.startsWith('complete-siphon-base-'));
  assert.equal(cases.length, 2);
  for (const { job } of cases) {
    const { state, probes } = job;
    const tree = decoderTree(observe(state));
    for (const command of probes) {
      assert.ok(isLegal(state, command));
      assert.ok(tree.some((node) => node.leaf && isDeepStrictEqual(node.command, command)));
    }
    for (const level of levels) {
      const links = options(state, level).filter((c) => c.secondId);
      assert.ok(links.every((c) => c.targetId !== 'base-1' && c.secondId !== 'base-2'));
      assert.ok(links.some((c) => c.targetId === 'base-2' || c.secondId === 'base-1'));
    }
  }
});

test('延迟落点评分与单目标续招等价于全量生成，零攻棋子仅在敌基地有己方标记时攻击基地', () => {
  const s = fixture();
  s.bases[2] = 20;
  add(s, 9, 1, 3, 5);
  add(s, 24, 2, 5, 7);
  add(s, 26, 2, 4, 7);
  add(s, 'u23', 1, 7, 4);
  for (const k of [1, 7, 'u25', 25, 8] as const) card(s, k);
  const before = structuredClone(s);
  for (const level of levels) {
    const eager = candidateGroups(s, level);
    const lazy = [...iterateCandidateGroups(s, level, true)].map((g) => ({ ...g }));
    assert.deepEqual(lazy, eager);
  }
  assert.deepEqual(s, before);

  const clones = fixture();
  for (let i = 0; i < 8; i++) {
    card(clones, 'u25');
    clones.hands[1].at(-1)!.group = 'batch';
  }
  const deployIds = (state: GameState) =>
    new Set(
      options(state, 'extreme')
        .filter((c) => c.type === 'deploy')
        .map((c) => c.cardId),
    );
  assert.deepEqual([...deployIds(clones)], [clones.hands[1][0].id]);
  const after = applyCommand(clones, { type: 'deploy', cardId: clones.hands[1][0].id, x: 5, y: 7 });
  assert.deepEqual([...deployIds(after)], [clones.hands[1][1].id]);

  const f = fixture(),
    u = add(f, 'u20', 1, 4, 6);
  add(f, 24, 2, 5, 7);
  add(f, 2, 1, 4, 7);
  add(f, 'u25', 2, 6, 7);
  add(f, 'u25', 2, 6, 7);
  const original = attackCandidates(f, u.id);
  for (const id of [...targets(f).map((t) => t.id), 'missing'])
    assert.deepEqual(
      attackCandidates(f, u.id, id),
      original.filter((c) => c.targetId === id),
    );

  for (const [owner, lifetime, kept] of [
    [1, 1, true],
    [2, 1, false],
    [1, 0, false],
  ] as const) {
    const m = fixture(),
      mage = add(m, 'u19', 1, 5, 11);
    m.bases[2] = 290;
    m.baseEffects[2].push({
      type: 'mark',
      owner,
      from: m.ply - 1,
      until: m.ply + lifetime,
      global: true,
    });
    const attack = attackCandidates(m, mage.id).find((c) => c.targetId === 'base-2');
    assert.equal(!!attack, kept);
    if (attack) assert.equal(applyCommand(m, attack).bases[2], 285);
  }
});

test('全部可召唤单位、主动技能与手牌法术/武器均能产出合法 AI 候选', () => {
  for (const d of CATALOG.filter((d) => d.spell === undefined && d.weapon === undefined)) {
    const s = fixture(),
      u = add(s, d.id, 1, 4, 4);
    add(s, 1, 2, 4, 7);
    add(s, 1, 1, 2, 4);
    u.born = 1;
    u.charge = u.readyCharge = d.id === 4 || d.id === 21 ? 2 : 1;
    u.chargeType = d.move % 1 ? 'move' : d.id === 21 || d.id === 'u6' ? 'skill' : 'attack';
    const groups = candidateGroups(imagined(observe(s)), 'medium');
    assert.ok(
      (d.actions === 0 && d.move === 0) ||
        groups.flatMap((g) => g.commands).some((c) => c.unitId === u.id && isLegal(s, c)),
      String(d.id),
    );
  }

  for (const kind of [
    5,
    6,
    7,
    14,
    19,
    21,
    'u6',
    'u7',
    'u14',
    'u19',
    'u21',
    'u23',
    'u24',
  ] as const) {
    const s = fixture(),
      u = add(s, kind, 1, 4, 4);
    add(s, 1, 2, 4, 6);
    const friend = add(s, 26, 1, 2, 4);
    friend.hp = 20;
    u.charge = u.readyCharge = 2;
    u.chargeType = 'skill';
    u.hookReadyAt = s.ply;
    u.hookExpiresAt = s.ply + 2;
    s.deaths.push({ id: 'dead-check', kind: 1, owner: 1, ply: s.ply - 2, revived: false });
    const commands = options(s, 'hard').filter((c) => c.type === 'skill' && c.unitId === u.id);
    assert.ok(
      commands.some((c) => isLegal(s, c)),
      String(kind),
    );
  }

  for (const d of CATALOG.filter((d) => d.spell !== undefined || d.weapon !== undefined)) {
    const s = fixture();
    add(s, 19, 1, 2, 3);
    add(s, 26, 1, 4, 4);
    add(s, 1, 2, 4, 5);
    const id = card(s, d.id);
    assert.ok(
      options(s, 'hard').some((c) => c.cardId === id && isLegal(s, c)),
      d.name,
    );
  }
});

test('全难度覆盖侧翼方向、双冲锋部署、14 献祭召唤、U13 改判窗口与 2.5 合成/反应候选', () => {
  for (const difficulty of levels) {
    const s = fixture(),
      a = add(s, 26, 1, 4, 4),
      b = add(s, 24, 2, 4, 6);
    const id = card(s, 1);
    const commands = options(s, difficulty);
    const attacks = commands.filter(
      (c) => c.type === 'attack' && c.unitId === a.id && c.targetId === b.id,
    );
    assert.deepEqual(new Set(attacks.map((c) => c.direction)), new Set(['down', 'left', 'right']));
    assert.ok(attacks.every((c) => isLegal(s, c)));
    assert.ok(
      commandPriority(s, attacks.find((c) => c.direction === 'left')!) >
        commandPriority(s, attacks.find((c) => c.direction === 'down')!),
    );
    const deployments = commands.filter((c) => c.type === 'deploy' && c.cardId === id);
    assert.deepEqual(new Set(deployments.map((c) => c.charge)), new Set([false, true]));
    assert.equal(new Set(deployments.map((c) => JSON.stringify(c))).size, deployments.length);

    const sac = fixture(),
      sa = add(sac, 14, 1, 3, 4),
      sb = add(sac, 14, 1, 4, 4);
    const special = options(sac, difficulty).find(
      (c) =>
        c.type === 'skill' && c.mode === 'summon' && c.unitId === sa.id && c.targetId === sb.id,
    )!;
    assert.ok(special && isLegal(sac, special));
    const afterSac = applyCommand(sac, special);
    const draws = options(afterSac, difficulty).filter((c) => c.type === 'summon');
    assert.deepEqual(new Set(draws.map((c) => c.ultimate)), new Set([false, true]));
    assert.ok(draws.every((c) => isLegal(afterSac, c)));

    let u13 = fixture();
    u13.phase = 'summon';
    u13.summonSlots = 1;
    const m1 = add(u13, 'u13', 1, 3, 4),
      m2 = add(u13, 'u13', 1, 4, 4);
    const cid = card(u13, 1);
    const rerolls = (state: GameState) =>
      options(state, difficulty).filter((c) => c.type === 'reroll');
    assert.equal(rerolls(u13).length, 0);
    u13 = applyCommand(u13, { type: 'summon' }, () => 0.05);
    assert.deepEqual(new Set(rerolls(u13).map((c) => c.unitId)), new Set([m1.id, m2.id]));
    u13 = applyCommand(u13, { type: 'reroll', cardId: cid, unitId: m1.id }, () => 0.05);
    assert.deepEqual(new Set(rerolls(u13).map((c) => c.unitId)), new Set([m2.id]));
    assert.ok(rerolls(u13).every((c) => isLegal(u13, c)));

    // 2.5 无相勾可选牵引与王城强制落点候选
    const hookState = fixture(),
      hook = add(hookState, 'formless', 1, 3, 4),
      target = add(hookState, 'grave', 2, 3, 9);
    hook.charge = hook.readyCharge = 1;
    hook.chargeType = 'attack';
    const pending = applyCommand(hookState, {
      type: 'attack',
      unitId: hook.id,
      targetId: target.id,
    });
    const pullCmds = options(pending, difficulty);
    assert.ok(pullCmds.some((c) => c.type === 'react' && c.mode === 'pull'));
    assert.ok(pullCmds.some((c) => c.type === 'react' && !c.mode));
    assert.ok(pullCmds.every((c) => isLegal(pending, c)));

    const city = fixture(),
      source = add(city, 'citadel', 1, 3, 4);
    city.pending = [{ kind: 'hut-spawn', owner: 1, source: structuredClone(source), amount: 0 }];
    const spawns = options(city, difficulty);
    assert.ok(spawns.length);
    assert.ok(spawns.every((c) => c.x !== undefined && isLegal(city, c)));
  }

  for (const recipe of SYNTHESIS_RECIPES) {
    const s = fixture();
    s.phase = 'synthesis';
    s.summonSlots = 2;
    for (let i = 0; i < 3; i++)
      recipe.source === 'board' ? add(s, recipe.material, 1, 2 + i, 3) : card(s, recipe.material);
    const before = structuredClone(s);
    for (const d of levels) {
      const commands = options(s, d);
      assert.ok(commands.some((c) => c.type === 'skip-synthesis'));
      const synth = commands.filter((c) => c.type === 'synthesize' && c.recipeId === recipe.id);
      assert.ok(synth.length, `${d}/${recipe.id}`);
      assert.ok(commands.every((c) => isLegal(s, c)));
      assert.ok(synth.every((c) => new Set(c.materialIds).size === 3));
    }
    assert.deepEqual(s, before);
    s.phase = 'play';
    s.summonSlots = 0;
    assert.ok(options(s, 'hard').every((c) => c.type !== 'synthesize' && c.type !== 'craft'));
  }
});

test('威胁与概率估值：15 首击压力、17/17p 20/80 与 50/50 分布、延迟载荷与名刀实损、2.5 几何共用', () => {
  const s = fixture(),
    a = add(s, 15, 1, 3, 4),
    b = add(s, 'grave', 2, 3, 6);
  a.charge = a.readyCharge = 4;
  assert.equal(attackPressure(s, a, asTarget(b)), 50);
  const far = structuredClone(s);
  far.units[1].y = 9;
  assert.equal(attackPressure(far, far.units[0], asTarget(far.units[1])), 35);
  const empty = fixture(),
    charger = add(empty, 15, 1, 3, 4);
  assert.ok(
    options(empty, 'medium').some(
      (c) => c.type === 'charge' && c.unitId === charger.id && isLegal(empty, c),
    ),
  );
  const giant = add(s, 5, 2, 5, 4);
  a.effects.push({ type: 'convert', owner: 1, from: s.ply, until: s.ply + 2 });
  assert.ok(
    analyzePayload(s, a, 'convert', () => 100).targets.find((t) => t.id === giant.id)!.probability >
      0,
  );

  const draw = distribution(createGame(1), { type: 'summon' }, 50);
  assert.equal(draw.sampled, false);
  const prob = (kind: number | string) =>
    draw.outcomes
      .filter((o) => o.state.hands[1][0].kind === kind)
      .reduce((n, o) => n + o.weight, 0);
  assert.ok(Math.abs(prob(17) - 0.2 / 26) < 1e-12);
  assert.ok(Math.abs(prob('17p') - 0.8 / 26) < 1e-12);
  const s17 = fixture(),
    a17 = add(s17, 26, 1, 3, 4),
    b17 = add(s17, '17p', 2, 3, 6);
  const r17 = distribution(s17, { type: 'attack', unitId: a17.id, targetId: b17.id });
  assert.equal(r17.sampled, false);
  assert.deepEqual(r17.outcomes.map((o) => o.weight).sort(), [0.5, 0.5]);
  assert.deepEqual(
    r17.outcomes.map((o) => o.state.units.find((u) => u.id === b17.id)!.hp).sort((x, y) => x - y),
    [5, 25],
  );
  assert.deepEqual(hitPackets(s17, a17, asTarget(b17)), [
    { damage: 0, probability: 0.5 },
    { damage: 20, probability: 0.5 },
  ]);

  const delay = fixture(),
    carrier = add(delay, 9, 1, 4, 4),
    victim = add(delay, 'wall', 2, 4, 6);
  carrier.offset = 2;
  carrier.effects.push({
    type: 'execute',
    owner: 1,
    from: delay.ply + 2,
    until: delay.ply + 4,
    global: true,
  });
  const pending = analyzePayload(delay, carrier, 'execute', () => 100);
  assert.equal(pending.window, delay.ply + 2);
  assert.ok(pending.targets.some((t) => t.id === victim.id && t.probability === 1));
  carrier.effects = [
    { type: 'convert', owner: 1, from: delay.ply, until: delay.ply + 2, global: true },
  ];
  const older = add(delay, 3, 2, 3, 6),
    newer = add(delay, 3, 2, 5, 6);
  victim.guardUsed = true;
  victim.guardSourceIds = [older.id];
  victim.hp = 5;
  const analyze = (hp: number, spent: string[]) => {
    const view = structuredClone(delay),
      target = view.units.find((u) => u.id === victim.id)!;
    target.hp = hp;
    target.guardSourceIds = spent;
    return analyzePayload(view, view.units[0], 'convert', () => 100).targets.find(
      (t) => t.id === victim.id,
    )!;
  };
  assert.equal(analyze(5, [older.id]).probability, 1);
  assert.equal(analyze(1, [older.id]).probability, 0);
  assert.equal(analyze(5, [older.id, newer.id]).probability, 0);
  assert.equal(
    applyCommand(delay, { type: 'attack', unitId: carrier.id, targetId: victim.id }).units.find(
      (u) => u.id === victim.id,
    )!.owner,
    1,
  );

  // 2.5 天生穿透、无相勾半速蓄力与炎魔之王几何共用
  const pierce = fixture(),
    killer = add(pierce, 'slayer', 1, 3, 4);
  add(pierce, 'grave', 2, 3, 5);
  const behind = add(pierce, 'grave', 2, 3, 7),
    side = add(pierce, 'grave', 2, 4, 6);
  assert.ok(Number.isFinite(hitDistance(pierce, killer, asTarget(behind))));
  assert.equal(Number.isFinite(hitDistance(pierce, killer, asTarget(side))), false);
  const attacks = options(pierce, 'medium').filter(
    (c) => c.type === 'attack' && c.unitId === killer.id,
  );
  assert.ok(attacks.some((c) => c.targetId === behind.id));
  assert.ok(attacks.every((c) => isLegal(pierce, c)));
  const slow = fixture(),
    hook = add(slow, 'formless', 1, 3, 4);
  add(slow, 'grave', 2, 3, 9);
  for (const d of levels) {
    assert.ok(
      options(slow, d).some(
        (c) => c.type === 'charge' && c.mode === 'attack' && c.unitId === hook.id,
      ),
    );
    assert.ok(!options(slow, d).some((c) => c.type === 'attack' && c.unitId === hook.id));
  }
  const passive = fixture(),
    lord = add(passive, 'firelord', 1, 3, 4),
    primary = add(passive, 'grave', 2, 5, 7),
    splash = add(passive, 'grave', 2, 5, 8),
    diagonal = add(passive, 'grave', 2, 6, 8);
  primary.maxHp = primary.hp = 120;
  assert.equal(getStats(passive, lord).remaining, 0);
  assert.equal(firelordStrike(passive, lord)?.target.id, primary.id);
  assert.equal(attackPressure(passive, lord, asTarget(primary)), 80);
  assert.equal(attackPressure(passive, lord, asTarget(splash)), 10);
  assert.equal(attackPressure(passive, lord, asTarget(diagonal)), 0);
});
