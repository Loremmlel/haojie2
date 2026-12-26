import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyCommand,
  commandError,
  createGame,
  isLegal,
  validState,
  type Kind,
} from '../../src/engine';
import {
  applyRuntimeCommand,
  applySimulationCommand,
  canAttemptCommand,
  inspectCommand,
} from '../../src/engine/commands/game';
import { attackProfile } from '../../src/engine/core/attack-profile';
import { basePoint } from '../../src/engine/core/geometry';
import { asTarget } from '../../src/engine/core/state';
import { importRuntimePosition, isRuntimePosition } from '../../src/engine/runtime/position';
import { allocateBudget, emptyBudget } from '../../src/ai/budget';
import { attackPressure, baseThreat, hitPackets, incoming } from '../../src/ai/evaluation/threats';
import { siege } from '../../src/ai/evaluation/exchange';
import { explainEvaluation } from '../../src/ai/evaluation/evaluate';
import {
  decisionOwner,
  fingerprint,
  imagined,
  observe,
  planKey,
  positionKey,
} from '../../src/ai/observation';
import { decide } from '../../src/ai/planning/search';
import { advance, differentPlans, pairedValue, schedule } from '../../src/ai/planning/reply-tree';
import { distribution } from '../../src/ai/simulation/simulate';
import { createStateKeys } from '../../src/ai/simulation/state-key';
import { structuredKey, structuredSeed } from '../../src/ai/simulation/structured-key';
import type { Difficulty } from '../../src/ai/types';
import { add, card, fixture } from '../helpers';

const limits = { simulations: 2200, milliseconds: 100000 };
const plan = (s: ReturnType<typeof fixture>, d: Difficulty = 'medium') =>
  decide(observe(s), decisionOwner(s), d, limits);

function focusPosition() {
  const s = fixture();
  const a = add(s, 26, 1, 4, 5),
    b = add(s, 26, 1, 4, 6);
  const fragile = add(s, 26, 2, 5, 7);
  fragile.hp = 30;
  const tank = add(s, 5, 2, 6, 6);
  return { s, a, b, fragile, tank };
}

test('公开观察白名单剥离 RNG/seed/log 与未知字段，搜索不修改权威局面', () => {
  const s = fixture();
  Object.assign(s, { futureSecret: 'not for AI' });
  s.log.push('a secret');
  const o = observe(s);
  assert.ok(!('rng' in o) && !('seed' in o) && !('log' in o) && !('futureSecret' in o));
  const twin = structuredClone(s);
  twin.rng = 918202;
  twin.seed = 8181;
  twin.events = [];
  twin.log = [];
  add(s, 9, 1, 5, 10);
  add(twin, 9, 1, 5, 10);
  assert.deepEqual(plan(s, 'easy'), plan(twin, 'easy'));
  // @ts-expect-error 完整状态与观察共享规则字段，类型和运行时都必须拒绝冒充观察。
  assert.throws(() => decide(s, 1, 'easy'), /观察禁止携带/);
  for (const key of ['seed', 'rng', 'log', 'events', 'present', 'past', 'future'])
    assert.throws(() => imagined({ ...o, [key]: undefined }), /观察禁止携带/);
  const initial = createGame(90, 'shrine');
  const locked = applyCommand(initial, {
    type: 'choose-shrine',
    player: 2,
    shrineKind: initial.shrineDraft!.offers[2][0],
    parity: 'even',
  });
  const own = observe(locked, 2);
  assert.deepEqual(imagined(own).shrineDraft, observe(locked, 1).shrineDraft);
  assert.ok(own.shrineDraft!.choices[2]);

  const imm = fixture();
  add(imm, 1, 1, 3, 4);
  add(imm, 20, 2, 3, 5);
  const before = structuredClone(imm);
  plan(imm);
  assert.deepEqual(imm, before);
});

test('无私有随机状态的搜索根只接收显式概率带，成功和中断均隔离原观察与兄弟分支', () => {
  const original = createGame(119),
    o = observe(original),
    root = imagined(o),
    command = { type: 'summon' } as const;
  assert.ok(isRuntimePosition(root));
  assert.ok(!('seed' in root) && !('rng' in root));
  assert.equal(fingerprint(root), fingerprint(o));
  assert.equal(planKey(root), planKey(o));
  assert.equal(inspectCommand(root, command).status, 'uncertain');
  assert.ok(canAttemptCommand(root, command));
  assert.throws(() => applySimulationCommand(original, command, () => 0), /禁止携带/);
  // @ts-expect-error JS 省略概率带时也必须明确失败。
  assert.throws(() => applySimulationCommand(root, command), /显式随机源/);
  // @ts-expect-error 搜索结果不能用作正式结算输入。
  assert.throws(() => applyCommand(root, command), /完整随机状态/);
  const saved = structuredClone(root);
  o.bases[1]--;
  const first = applySimulationCommand(root, command, () => 0.25);
  assert.deepEqual(observe(first), observe(applyCommand(original, command, () => 0.25)));
  const sibling = structuredClone(first);
  assert.throws(
    () =>
      applySimulationCommand(root, command, () => {
        throw new Error('带耗尽');
      }),
    /带耗尽/,
  );
  const next = applySimulationCommand(root, command, () => 0.75);
  assert.deepEqual(observe(next), observe(applyCommand(original, command, () => 0.75)));
  assert.ok(!('seed' in next) && !('rng' in next));
  assert.notDeepEqual(first.hands, next.hands);
  assert.deepEqual(first, sibling);
  assert.deepEqual(root, saved);
});

test('必定暴击不占用后续免疫的分支，正式掷骰与超限抽样仍保留原随机槽位', () => {
  const s = fixture(),
    u = add(s, 'u8', 1, 3, 3);
  u.kills = 4;
  u.equipment = ['u28'];
  u.hp = 20;
  add(s, '17p', 2, 3, 4);
  const rear = add(s, '17p', 2, 3, 5);
  const attack = {
    type: 'attack' as const,
    unitId: u.id,
    targetId: rear.id,
    path: s.units.map(({ x, y }) => ({ x, y })),
  };
  const draws: number[][] = [];
  applyCommand(s, attack, (cuts) => {
    draws.push([...cuts]);
    return 0.75;
  });
  assert.deepEqual(draws, [
    [0, 1, 1],
    [0, 0.5, 1],
    [0, 1, 1],
    [0, 0.5, 1],
  ]);
  const exact = distribution(s, attack, 4);
  assert.equal(exact.sampled, false);
  assert.equal(exact.attempts, 7);
  assert.deepEqual(
    exact.outcomes.map(({ state, weight }) => [state.units[1].hp, state.units[2].hp, weight]),
    [
      [25, 25, 0.25],
      [25, 5, 0.25],
      [5, 25, 0.25],
      [5, 5, 0.25],
    ],
  );
  const sampled = distribution(s, attack, 1, 2, 0, 'test');
  assert.equal(sampled.sampled, true);
  assert.deepEqual(
    sampled.outcomes.map(({ state, weight }) => [state.units[1].hp, state.units[2].hp, weight]),
    [[25, 5, 1]],
  );
});

test('六次独立免疫恰好落在64叶预算内，超出时不提交部分精确分布', () => {
  const s = fixture();
  for (let x = 1; x <= 6; x++)
    add(s, '17p', 2, x, 8).effects.push({ type: 'burn', owner: 1, from: 5, until: 10, amount: 5 });
  const full = distribution(s, { type: 'end' }, 64, 0);
  assert.equal(full.sampled, false);
  assert.equal(full.attempts, 127);
  assert.equal(full.outcomes.length, 64);
  assert.ok(full.outcomes.every((out) => out.weight === 1 / 64));
  const limited = distribution(s, { type: 'end' }, 63, 0);
  assert.equal(limited.sampled, true);
  assert.deepEqual(limited.outcomes, []);
});

test('概率展开精确枚举暴击、反伤、独立虚拟召唤采样，并与规则攻击轮廓一致', () => {
  const s = fixture(),
    a = add(s, 1, 1, 3, 4),
    b = add(s, 1, 2, 3, 5);
  b.hp = 30;
  const crit = distribution(s, { type: 'attack', unitId: a.id, targetId: b.id });
  assert.equal(crit.sampled, false);
  const killChance = crit.outcomes
    .filter((o) => !o.state.units.some((u) => u.id === b.id))
    .reduce((n, o) => n + o.weight, 0);
  assert.ok(Math.abs(killChance - 1 / 3) < 1e-9);
  assert.ok(Math.abs(crit.outcomes.reduce((n, o) => n + o.weight, 0) - 1) < 1e-9);

  const comp = fixture(),
    ca = add(comp, 1, 1, 3, 4),
    cb = add(comp, 20, 2, 3, 5);
  const combined = distribution(comp, { type: 'attack', unitId: ca.id, targetId: cb.id }, 20);
  assert.equal(combined.sampled, false);
  assert.ok(
    Math.abs(
      combined.outcomes
        .filter((o) => o.state.heads[1] === comp.heads[1] + 1)
        .reduce((n, o) => n + o.weight, 0) - 0.5,
    ) < 1e-9,
  );

  const drawState = createGame(77),
    before = structuredClone(drawState);
  const da = distribution(imagined(observe(drawState)), { type: 'summon' }, 12, 4);
  drawState.rng = 50001;
  const db = distribution(imagined(observe(drawState)), { type: 'summon' }, 12, 4);
  assert.deepEqual(da, db);
  assert.equal(da.sampled, true);
  assert.ok(da.outcomes.length >= 2);
  assert.deepEqual(before.units, drawState.units);

  for (const kind of [1, 'u1', 'u8'] as Kind[])
    for (const kills of [0, 2, 4, 7])
      for (const silenced of [false, true]) {
        const p = fixture(),
          att = add(p, kind, 1, 4, 5),
          target = add(p, 26, 2, 4, 6);
        att.kills = kills;
        att.silenced = silenced;
        target.hp = target.maxHp = 1000;
        const packets = hitPackets(p, att, asTarget(target));
        assert.ok(Math.abs(packets.reduce((n, item) => n + item.probability, 0) - 1) < 1e-10);
        const exact = distribution(p, { type: 'attack', unitId: att.id, targetId: target.id }, 64);
        assert.equal(exact.sampled, false);
        const expected = new Map<number, number>();
        for (const item of packets)
          if (item.probability > 0)
            expected.set(item.damage, (expected.get(item.damage) ?? 0) + item.probability);
        const actual = new Map<number, number>();
        for (const o of exact.outcomes) {
          const dmg = 1000 - o.state.units.find((u) => u.id === target.id)!.hp;
          actual.set(dmg, (actual.get(dmg) ?? 0) + o.weight);
        }
        assert.equal(actual.size, expected.size);
        for (const [dmg, prob] of expected)
          assert.ok(
            Math.abs(prob - actual.get(dmg)!) < 1e-10,
            `${kind}/${kills}/${silenced}/${dmg}`,
          );
        assert.ok(
          attackProfile(kind, 20, kills, silenced, false).packets.every((x) => x.probability >= 0),
        );
      }
});

test('工作量预算独立于墙钟、限时模式显式兜底、成对回应轮与 begin 不整段缓存', (t) => {
  const { s } = focusPosition(),
    observation = observe(s);
  const spent = { ...emptyBudget(), ply: s.ply, nodes: 120, commands: 1 };
  const fast = allocateBudget(s, 'hard', { ...spent, ms: 1 });
  const slow = allocateBudget(s, 'hard', { ...spent, ms: 1_000_000 });
  assert.deepEqual(fast, slow);
  const ordinary = decide(observation, 1, 'hard', fast);
  let clock = 0;
  const mock = t.mock.method(performance, 'now', () => (clock += 50_000));
  assert.deepEqual(decide(observation, 1, 'hard', slow), ordinary);
  assert.deepEqual(observe(s), observation);

  clock = 0;
  mock.mock.mockImplementation(() => (clock += 50));
  const timed = decide(observe(s), 1, 'hard', {
    mode: 'timed',
    simulations: 800,
    milliseconds: 10,
  });
  assert.ok(timed.command);
  assert.equal(commandError(s, timed.command), null);
  assert.equal(timed.stats.mode, 'timed');
  assert.equal(timed.stats.stopReason, 'time');
  assert.equal(timed.stats.exhausted, true);
  mock.mock.restore();

  const results = [50, 60, 70, 90, 140].map((simulations) =>
    decide(observe(s), 1, 'hard', { simulations, trace: true }),
  );
  let adopted = false,
    partialRetained = false;
  for (const r of results) {
    const stages = new Set(r.trace!.alternatives.map((a) => a.stage));
    assert.equal(stages.size, 1, 'never compare partial reply and static scores');
    assert.ok(r.stats.replyCandidates === 0 || r.stats.replyCandidates === 2);
    if (r.stats.replyCandidates) {
      adopted = true;
      assert.ok(r.stats.replySamples! >= 1);
      assert.equal(r.trace!.alternatives.length, r.stats.replyCandidates);
      if (r.stats.replySamples === 1) partialRetained = true;
    }
  }
  assert.ok(adopted);
  assert.ok(partialRetained);

  const summonPos = focusPosition().s;
  summonPos.phase = 'summon';
  const begin = decide(observe(summonPos), 1, 'hard');
  assert.deepEqual(
    begin.plan.map((p) => p.command),
    [{ type: 'begin' }],
  );
  const play = applyCommand(summonPos, begin.command!);
  const next = decide(observe(play), 1, 'hard', allocateBudget(play, 'hard', emptyBudget()));
  assert.equal(next.stats.replyCandidates, 2);
});

test('极难按先后手分配火力，一次攻击不重复计算两个击杀', () => {
  const s = fixture();
  add(s, 26, 1, 4, 5);
  add(s, 16, 2, 4, 8).hp = 20;
  const first = explainEvaluation(s, 1, 1).formation;
  const second = explainEvaluation(s, 1, 2).formation;
  assert.ok(first > second);
  // 两名伤害转化器均在杀手射程内，且都够不到杀手。
  add(s, 16, 2, 5, 7).hp = 20;
  assert.equal(explainEvaluation(s, 1, 1).formation, first);
});

test('极难预判直行侠下一次移动的射击位置，挡路和还击改变威胁，移动不算当回合伤害', () => {
  for (const owner of [1, 2] as const) {
    const side = owner === 1 ? 2 : 1;
    const base = { id: `base-${side}`, owner: side, ...basePoint(side) } as const;
    const start = () => {
      const s = fixture();
      s.active = owner;
      const u = add(s, 13, owner, 5, 7);
      return { s, u };
    };
    const y = owner === 1 ? 10 : 4;
    const open = start();
    assert.equal(attackPressure(open.s, open.u, base), 0);
    const line = siege(open.s, open.u, base, 0);
    assert.ok(line && line.score > 0);
    assert.deepEqual(line.at, { x: 5, y });
    const defended = start();
    add(defended.s, 26, side, 2, y);
    assert.ok(siege(defended.s, defended.u, base, 0)!.score < line.score);
    const blocked = start();
    add(blocked.s, 'wall', side, 5, owner === 1 ? 8 : 6);
    assert.equal(siege(blocked.s, blocked.u, base, 0), undefined);
  }
});

function homeDefense(enemy: Kind, y: number) {
  const s = fixture();
  s.active = 2;
  s.ply = 8;
  s.turns = { 1: 4, 2: 4 };
  s.heads = { 1: 0, 2: 0 };
  add(s, enemy, 1, 5, y);
  return s;
}

test('极难后手在基地满血时也会挡住持续攻击，并留下还击机会', () => {
  const s = homeDefense(26, 9);
  card(s, 5);
  assert.equal(baseThreat(s, 2), 20);
  const d = decide(observe(s), 2, 'extreme', { mode: 'work', simulations: 700 });
  assert.equal(d.command?.type, 'deploy');
  const next = applyCommand(s, d.command!);
  const guard = next.units.at(-1)!;
  assert.equal(baseThreat(next, 2), 0);
  assert.ok(incoming(next, guard) < guard.hp);
  assert.ok(incoming(next, next.units[0], true) > 0);
});

test('极难模拟射手直攻后会跳过同一目标，继续推演其余合法行动', () => {
  const s = homeDefense(13, 7);
  card(s, 9);
  const d = decide(observe(s), 2, 'extreme', { mode: 'work', simulations: 1600 });
  assert.equal(d.stats.replySamples, 6);
  assert.equal(d.stats.counterSamples, 4);
  assert.equal(d.stats.deepSamples, 2);
  assert.equal(d.stats.replies, 16);
  assert.ok(d.command && isLegal(s, d.command));
});

test('极难按暴击概率估算基地集火，最低伤害足够时才按满额威胁评分', () => {
  for (const count of [1, 2, 3]) {
    const s = fixture();
    s.bases[2] = 20 * count + 10;
    const before = explainEvaluation(s, 1, 1).bases;
    for (let i = 0; i < count; i++) add(s, 1, 1, 4 + i, 11);
    const risky = explainEvaluation(s, 1, 1).bases - before;
    // 一刀暴击就够，只有全部打出最低伤害才会失手。
    const fail = Math.pow(2 / 3, count);
    s.units[0].silenced = true;
    s.units[0].attackBonus = 20;
    const certain = explainEvaluation(s, 1, 1).bases - before;
    for (const u of s.units) {
      u.silenced = true;
      u.attackBonus = 0;
    }
    const low = explainEvaluation(s, 1, 1).bases - before;
    assert.ok(low < risky && risky < certain);
    // 未用于吃子的火力另按均伤计价，10 点差距最多影响 10 分。
    assert.ok(Math.abs(risky - (fail * low + (1 - fail) * certain)) < 10);
  }
});

test('跨回合搜索优先比较不同目标，同一组集火只有顺序不同时也能补齐名额', () => {
  const line = (score: number, ...targets: string[]) => ({
    score,
    root: targets[0],
    outcomes: [],
    expandable: false,
    path: targets.map((targetId) => ({
      before: '',
      command: { type: 'attack' as const, targetId },
    })),
  });
  const a = line(200, 'a', 'b'),
    b = line(199, 'b', 'a'),
    c = line(180, 'base-2');
  assert.deepEqual(differentPlans([a, b, c], 2), [a, c]);
  assert.deepEqual(differentPlans([a, b], 2), [a, b]);
});

test('跨回合加深复用原场景，延伸只计增量，真实终局覆盖中间估值', () => {
  const depths: number[][] = [];
  for (const { sample, depth } of schedule(3)) (depths[sample] ??= []).push(depth);
  assert.deepEqual(depths, [[0, 1, 2], [0, 1, 2], [0, 1], [0, 1], [0], [0]]);
  const s = fixture();
  const early = advance(s, 100, undefined, 0);
  const middle = advance(s, -100, early, 1);
  const late = advance(s, 100, middle, 2);
  assert.equal(early.score, 100);
  assert.equal(middle.score, -30);
  assert.ok(Math.abs(late.score - 54.5) < 1e-9);
  assert.equal(advance({ ...s, winner: 2 }, -3200, middle, 2).score, -3200);
  assert.equal(advance({ ...s, winner: 'draw' }, 0, middle, 2).score, 0);
});

test('换招看同场收益的波动，共同的抽牌起伏不影响比较', () => {
  const s = fixture();
  const lines = (...scores: number[]) => scores.map((score) => advance(s, score, undefined, 0));
  const reference = lines(-300, 300);
  assert.equal(pairedValue(lines(10), lines(0)), 10);
  assert.equal(pairedValue(lines(-290, 310), reference), 10);
  assert.equal(pairedValue(lines(-310, 330), reference), -10);
  assert.equal(pairedValue(lines(-10, 30), lines(0, 0)), -10);
});

test('极难后手挡住下一击的同时，能把破法者送到可还击基地的位置', () => {
  let s = homeDefense(26, 9);
  s.bases = { 1: 50, 2: 20 };
  add(s, 'u4', 2, 5, 6);
  card(s, 16);
  assert.equal(baseThreat(s, 2), 20);
  const d = decide(observe(s), 2, 'extreme', { mode: 'work', simulations: 1600 });
  for (const step of d.plan) s = applyCommand(s, step.command);
  if (s.active === 2) s = applyCommand(s, { type: 'end' });
  assert.equal(baseThreat(s, 2), 0);
  assert.equal(baseThreat(s, 1), 10);
});

test('极难逐步限时，固定工作量可对拍，超时仍返回合法一步', (t) => {
  const { s } = focusPosition();
  const budget = allocateBudget(s, 'extreme', {
    ply: s.ply,
    commands: 50,
    nodes: 50000,
    ms: 50000,
  });
  assert.equal(budget.mode, 'timed');
  assert.equal(budget.milliseconds, 5000);
  assert.equal(budget.simulations, 6000);
  assert.deepEqual(budget, allocateBudget(s, 'extreme', emptyBudget()));
  const view = observe(s);
  const work = { mode: 'work', simulations: 900 } as const;
  const result = decide(view, 1, 'extreme', work);
  assert.ok((result.stats.replyCandidates ?? 0) > 2 && result.stats.replySamples);
  let clock = 0;
  t.mock.method(performance, 'now', () => (clock += 4000));
  const timed = decide(view, 1, 'extreme');
  assert.equal(timed.stats.stopReason, 'time');
  assert.ok(timed.command && isLegal(s, timed.command));
  assert.deepEqual(decide(observe({ ...s, rng: 12345, seed: 99 }), 1, 'extreme', work), result);
  assert.deepEqual(view, observe(s));
  let next = s;
  for (const step of result.plan) next = applyCommand(next, step.command);
  assert.equal(
    next.units.some((u) => u.id === s.units[2].id),
    false,
  );
});

test('极难逐一验证随机攻击后的续招，计划不越过随机分叉', () => {
  const s = fixture();
  for (let i = 0; i < 3; i++) add(s, 1, 1, 4 + i, 11);
  s.bases[2] = 60;
  const solve = (state: typeof s, remaining: number) => {
    if (state.winner) {
      assert.equal(state.winner, 1);
      return;
    }
    assert.ok(remaining > 0);
    const decision = decide(observe(state), 1, 'extreme', { mode: 'work', simulations: 900 });
    assert.equal(decision.stats.provenWin, true);
    assert.equal(decision.stats.replySamples, 0);
    assert.equal(decision.plan.length, 1);
    const result = distribution(state, decision.command!);
    assert.equal(result.sampled, false);
    if (result.outcomes.some((o) => !o.state.winner)) assert.ok(decision.stats.chanceExpansions);
    for (const out of result.outcomes) solve(out.state, remaining - 1);
  };
  solve(s, 3);
  // 每次20伤害的分支仍可能出现，三刀最多只能保证60。
  s.bases[2] = 61;
  const gamble = decide(observe(s), 1, 'extreme', { mode: 'work', simulations: 900 });
  assert.equal(gamble.stats.provenWin, false);
  assert.ok(gamble.stats.chanceExpansions);
});

test('极难优先验证可拆基地的直攻路线，不被一击可杀的随从引走', () => {
  const s = fixture();
  s.bases = { 1: 20, 2: 100 };
  s.heads = { 1: 0, 2: 0 };
  for (const x of [5, 4, 6, 3, 7]) add(s, 1, 1, x, 11);
  add(s, 2, 2, 5, 9).hp = 20;
  add(s, 11, 2, 4, 9).hp = 20;
  add(s, 26, 2, 6, 9).hp = 20;
  add(s, 23, 2, 3, 9).hp = 20;
  const result = decide(observe(s), 1, 'extreme', { mode: 'work', simulations: 900 });
  assert.equal(result.command?.targetId, 'base-2');
  assert.equal(result.stats.provenWin, true);
  assert.equal(result.plan.length, 1);
});

test('极难按反应归属搜索，对方奶妈死亡反击能拆基地时避开击杀', () => {
  const s = fixture();
  add(s, 26, 1, 5, 10);
  const nurse = add(s, 2, 2, 5, 11);
  nurse.hp = 20;
  add(s, 13, 1, 5, 9);
  s.bases = { 1: 20, 2: 25 };
  const counter = applyCommand(s, { type: 'attack', unitId: s.units[0].id, targetId: nurse.id });
  assert.equal(decisionOwner(counter), 2);
  assert.equal(applyCommand(counter, { type: 'react', targetId: 'base-1' }).winner, 2);
  const result = decide(observe(s), 1, 'extreme', { mode: 'work', simulations: 900 });
  assert.ok(result.stats.opposingExpansions);
  assert.equal(result.stats.provenWin, false);
  assert.ok(result.command && isLegal(s, result.command));
  assert.ok(!result.plan.some((p) => p.command.targetId === nurse.id));
});

test('极难考虑对手能避开延迟法术，空场保留手牌，有明确目标时施放', () => {
  for (const kind of [18, 22] as const) {
    const s = fixture();
    s.ply = 1;
    s.turns = { 1: 1, 2: 0 };
    s.heads = { 1: 0, 2: 0 };
    const carrier = add(s, 14, 1, 5, 8);
    carrier.deployedAt = carrier.born = 1;
    const cardId = card(s, kind);
    const work = { mode: 'work', simulations: 1600 } as const;
    assert.equal(decide(observe(s), 1, 'extreme', work).command?.type, 'end');
    const victim = add(s, 26, 2, 5, 10);
    victim.effects.push({ type: 'freeze', owner: 1, from: 1, until: 4 });
    const result = decide(observe(s), 1, 'extreme', work);
    assert.deepEqual(result.command, { type: 'cast', cardId, targetId: carrier.id });
  }
});

test('极难连续部署保留安全落点，回应先公平比较四条路线再决选', () => {
  let s = fixture();
  s.active = 2;
  s.turns = { 1: 1, 2: 1 };
  s.ply = 2;
  s.heads = { 1: 0, 2: 0 };
  const charger = add(s, 1, 1, 5, 9);
  charger.hp = charger.maxHp = 40;
  add(s, 11, 1, 5, 7);
  card(s, 12);
  card(s, 20);
  const partial = decide(observe(s), 2, 'extreme', { mode: 'work', simulations: 450 });
  assert.equal(partial.stats.replySamples, 2);
  assert.equal(partial.stats.replyFinalists, 4);
  assert.equal(partial.stats.counterSamples, 0);
  assert.equal(partial.stats.replies, 8);
  assert.equal(partial.stats.deepSamples, 0);
  const result = decide(observe(s), 2, 'extreme', { mode: 'work', simulations: 1600 });
  assert.equal(result.stats.replyCandidates, 4);
  assert.equal(result.stats.replyFinalists, 2);
  assert.equal(result.stats.replySamples, 6);
  assert.equal(result.stats.counterSamples, 4);
  assert.equal(result.stats.deepSamples, 2);
  assert.equal(result.stats.replies, 4 * 2 + 2 * 4);
  for (const step of result.plan) s = applyCommand(s, step.command);
  assert.equal(s.hands[2].length, 0);
  for (const u of s.units.filter((u) => u.owner === 2)) assert.equal(incoming(s, u), 0);
});

test('极难为炎魔之心搜索可转弯的四目标路径，终点方向候选只够命中三个', () => {
  const s = fixture();
  const attacker = add(s, 26, 1, 3, 5);
  attacker.equipment.push('u28');
  for (const [x, y] of [
    [3, 6],
    [4, 6],
    [4, 7],
    [4, 8],
  ])
    add(s, 26, 2, x, y).hp = 20;
  const result = decide(observe(s), 1, 'extreme', { mode: 'work', simulations: 700 });
  assert.equal(result.command?.path?.length, 5);
  assert.deepEqual(
    applyCommand(s, result.command!).units.map((u) => u.id),
    [attacker.id],
  );
});

test('极难优先锁定必胜连招，拥挤战场仍保留基地爆弹和救命挡线', () => {
  const work = { mode: 'work', simulations: 900 } as const;
  const blast = fixture();
  for (let y = 4; y <= 7; y++) for (let x = 3; x <= 7; x++) add(blast, 26, 2, x, y);
  blast.bases[2] = 20;
  card(blast, 8);
  const win = decide(observe(blast), 1, 'extreme', work);
  assert.equal(applyCommand(blast, win.command!).winner, 1);
  assert.equal(win.stats.replies, 0);

  let line = fixture();
  add(line, 1, 1, 5, 10);
  add(line, 26, 1, 4, 10);
  add(line, 26, 1, 6, 10);
  line.bases[2] = 60;
  const combo = decide(observe(line), 1, 'extreme', work);
  assert.equal(combo.stats.replies, 0);
  for (const step of combo.plan) {
    assert.equal(planKey(line), step.before);
    line = applyCommand(line, step.command);
  }
  assert.equal(line.winner, 1);

  const rescue = fixture();
  add(rescue, 26, 1, 4, 6);
  add(rescue, 26, 2, 5, 4);
  rescue.bases[1] = 20;
  card(rescue, 7);
  const defense = decide(observe(rescue), 1, 'extreme', work);
  const block = defense.plan.find((step) => step.command.type === 'deploy')?.command;
  assert.ok(block && block.x === 5 && (block.y === 2 || block.y === 3));
});

test('核心搜索不变量：四档基地斩杀、延迟处决、困难真实展开对手回应、反应归属与冲撞逃脱', () => {
  for (const d of ['easy', 'medium', 'hard', 'extreme'] as Difficulty[]) {
    const s = fixture();
    add(s, 9, 1, 5, 10);
    s.bases[2] = 10;
    const result = plan(s, d);
    assert.ok(result.command);
    assert.equal(
      applyCommand(s, result.command).winner,
      1,
      `${d}: ${JSON.stringify(result.command)}`,
    );
  }

  const exec = fixture(),
    ea = add(exec, 9, 1, 4, 4),
    eb = add(exec, 5, 2, 4, 6);
  ea.born = exec.turns[1];
  ea.deployedAt = exec.ply;
  card(exec, 18);
  card(exec, 'u17');
  const execRes = plan(exec, 'medium');
  assert.ok(execRes.command);
  let execNext = exec;
  for (const step of execRes.plan) execNext = applyCommand(execNext, step.command);
  assert.equal(
    execNext.units.some((u) => u.id === eb.id),
    true,
  );

  const adv = fixture();
  add(adv, 9, 1, 3, 5);
  add(adv, 26, 1, 6, 5);
  add(adv, 26, 2, 3, 7);
  add(adv, 9, 2, 6, 8);
  const hardRes = decide(observe(adv), 1, 'hard', { simulations: 7000, milliseconds: 100000 });
  assert.ok(hardRes.stats.replies > 0);
  assert.ok(hardRes.command && isLegal(adv, hardRes.command));

  const react = fixture(),
    ru = add(react, 2, 2, 3, 5);
  react.units = [];
  react.pending.push({ kind: 'death-shot', owner: 2, source: ru, amount: 20 });
  add(react, 1, 1, 3, 4);
  assert.equal(decisionOwner(react), 2);
  assert.equal(decide(observe(react), 1, 'hard').command, null);
  const r2 = decide(observe(react), 2, 'easy', limits);
  assert.equal(r2.command?.type, 'react');
  assert.ok(isLegal(react, r2.command!));

  for (const kind of ['u12', 'u12p'] as const) {
    const s = fixture(),
      a = add(s, kind, 1, 3, 4);
    add(s, 5, 2, 3, 5);
    a.charge = a.readyCharge = 1;
    a.chargeType = 'move';
    const next = applyCommand(s, { type: 'move', unitId: a.id, x: 3, y: 5 });
    const result = plan(next, 'easy');
    assert.ok(result.command && isLegal(next, result.command));
    assert.equal(result.command.type, kind === 'u12' ? 'react' : 'move');
  }
});

test('三粒种子有界贪心自对弈无非法命令并顺利推进多回合', () => {
  for (const seed of [7, 42, 20260907]) {
    let s = createGame(seed),
      count = 0;
    while (s.ply < 9 && !s.winner && count++ < 220) {
      const decision = decide(observe(s), decisionOwner(s), 'easy', {
        simulations: 160,
        milliseconds: 100000,
      });
      assert.ok(decision.command, `no command: ${seed} ply${s.ply}`);
      s = applyCommand(s, decision.command);
      assert.ok(validState(s));
    }
    assert.ok(s.ply >= 9 || s.winner, `seed ${seed} did not progress; ply${s.ply}`);
  }
});

test('搜索快照键、结构化键向量与运行分支分布保持协议和分支隔离', () => {
  const s = createGame(19),
    keys = createStateKeys();
  assert.equal(keys.positionKey(s), positionKey(s));
  assert.equal(keys.fingerprint(s), planKey(s));
  const next = structuredClone(s);
  next.bases[1]--;
  assert.notEqual(keys.positionKey(next), keys.positionKey(s));
  assert.equal(keys.fingerprint(next), planKey(next));
  s.bases[2]--;
  const fresh = createStateKeys();
  assert.equal(fresh.positionKey(s), positionKey(s));
  assert.equal(fresh.fingerprint(s), planKey(s));

  const original = createGame(19),
    saved = structuredClone(original),
    runtime = importRuntimePosition(original),
    root = imagined(observe(original));
  for (const limit of [2, 64]) {
    const expected = distribution(original, { type: 'summon' }, limit, 3);
    assert.ok(expected.outcomes.length > 0);
    assert.deepEqual(distribution(root, { type: 'summon' }, limit, 3), {
      ...expected,
      outcomes: expected.outcomes.map(({ state: { seed, rng, ...state }, weight }) => ({
        state,
        weight,
      })),
    });
    assert.deepEqual(
      distribution(
        original,
        { type: 'summon' },
        limit,
        3,
        0,
        undefined,
        createStateKeys().positionKey,
      ),
      expected,
    );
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
