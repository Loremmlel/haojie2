import test from 'node:test';
import assert from 'node:assert/strict';
import position from '../fixtures/ai/end-turn-20260915.json';
import { add, card, fixture, round } from '../helpers';
import {
  applyCommand,
  commandError,
  createGame,
  createSession,
  type Command,
  type GameState,
} from '../../src/engine';
import { ALL_CELLS, attackPath, basePoint, cells, targets } from '../../src/engine/core/geometry';
import { getStats } from '../../src/engine/core/state';
import { Arena } from '../../src/match/arena';
import { allocateBudget, emptyBudget } from '../../src/ai/budget';
import { evaluate, materialValue } from '../../src/ai/evaluation/evaluate';
import { actionWindow, attackField, hitDistance } from '../../src/ai/evaluation/spatial';
import { incoming, payloadOpportunity } from '../../src/ai/evaluation/threats';
import { fingerprint, imagined, observe, planKey } from '../../src/ai/observation';
import { cachedDecision } from '../../src/ai/planning/plan-cache';
import { decide } from '../../src/ai/planning/search';
import { distribution } from '../../src/ai/simulation/simulate';
import type { Decision, Difficulty, Observation } from '../../src/ai/types';

const levels: Difficulty[] = ['easy', 'medium', 'hard'];
const limits = { simulations: 900, milliseconds: 100000 };
const choose = (s: ReturnType<typeof fixture>, d: Difficulty = 'hard') =>
  decide(observe(s), s.pending[0]?.owner ?? s.active, d, limits);
const execute = (s: GameState, d: Decision) => {
  for (const step of d.plan) s = applyCommand(s, step.command);
  return s;
};
const beforeDeploy = () => imagined(position as Observation);
const beforeEnd = () =>
  applyCommand(beforeDeploy(), {
    type: 'deploy',
    cardId: 'c424',
    charge: false,
    x: 5,
    y: 12,
  });
const arenaFor = (s: GameState, difficulty: Difficulty = 'hard') =>
  new Arena({
    ...createSession(s),
    match: { mode: 'ai', human: s.active === 1 ? 2 : 1, difficulty },
  });
function finishTurn(arena: Arena, max = 20) {
  const entries = [];
  const ply = arena.session.present.ply;
  while (arena.computerTurn && arena.session.present.ply === ply && entries.length < max)
    entries.push(arena.step({ trace: true })!);
  assert.ok(
    arena.session.present.ply > ply || arena.session.present.winner,
    'must actually finish',
  );
  return entries;
}

test('空间距离场与受击威胁：响应窗口、阻挡、解冻与规则最短路径逐格一致', () => {
  const s = fixture(),
    victim = add(s, 7, 1, 4, 5),
    cannon = add(s, 4, 2, 4, 8);
  assert.equal(incoming(s, victim), 0);
  cannon.charge = 2;
  const ready = structuredClone(s);
  assert.equal(incoming(ready, ready.units[0]), 100);
  const fresh = fixture(),
    v = add(fresh, 7, 1, 4, 5),
    a = add(fresh, 26, 2, 4, 7);
  a.born = fresh.turns[2];
  assert.ok(incoming(fresh, v) >= 20);

  const blk = fixture(),
    bv = add(blk, 7, 1, 4, 5);
  add(blk, 3, 2, 4, 6);
  assert.equal(incoming(blk, bv), 0);
  const bc = add(blk, 4, 2, 4, 8);
  bc.charge = 2;
  for (const x of [1, 2, 3, 4, 5, 6, 7, 8, 9]) add(blk, 'grave', 1, x, 7);
  assert.equal(incoming(structuredClone(blk), bv), 0);
  const frozen = fixture(),
    fv = add(frozen, 7, 1, 4, 5),
    fe = add(frozen, 26, 2, 4, 6);
  fe.effects.push({ type: 'freeze', owner: 1, from: 5, until: 9 });
  assert.equal(incoming(frozen, fv), 0);
  const thaw = structuredClone(frozen);
  thaw.units[1].effects[0].until = 6;
  assert.ok(incoming(thaw, thaw.units[0]) > 0);

  for (let seed = 1; seed <= 6; seed++) {
    const f = fixture();
    add(f, 9, 1, 1, 2);
    add(f, 4, 2, 7, 11).charge = 2;
    add(f, 5, 2, 4, 6);
    add(f, 7, 1, 3, 5);
    const u = add(f, 26, 1, 5, 4);
    if (seed % 2) u.effects.push({ type: 'freeze', owner: 2, from: 0, until: 100 });
    for (let i = 0; i < 6; i++)
      add(f, 'grave', ((i % 2) + 1) as 1 | 2, 1 + i, 8 + ((i + seed) % 3));
    const view = actionWindow(f, 1, true);
    for (const piece of view.units)
      for (const t of targets(view)) {
        const range =
          piece.kind === 9
            ? 5
            : piece.kind === 'grave'
              ? 0
              : piece.kind === 7
                ? 3
                : piece.kind === 5
                  ? 2
                  : 4;
        assert.equal(
          Number.isFinite(hitDistance(view, piece, t)),
          !!attackPath(view, piece, t, range),
          `${seed}/${piece.id}/${t.id}`,
        );
      }
  }

  for (const owner of [1, 2] as const)
    for (const size of [1, 2])
      for (const pierce of [false, true]) {
        const f = fixture();
        const attacker = add(f, 9, owner, 4, owner === 1 ? 10 : 2);
        attacker.size = size;
        if (pierce) attacker.equipment.push('u28');
        const enemy = owner === 1 ? 2 : 1;
        const blocker = add(f, 5, enemy, 6, 6);
        add(f, 'u25', enemy, 3, 6);
        add(f, 'u25', enemy, 3, 6);
        add(f, 'grave', owner, 4, 6);
        add(f, 1, owner, 7, 6);
        const before = structuredClone(f);
        for (const ignoreId of ['', blocker.id])
          for (const range of [0, 3, 8]) {
            const field = attackField(f, attacker, range, ignoreId);
            const view = { ...f, units: f.units.filter((u) => u.id !== ignoreId) };
            for (const [at, p] of ALL_CELLS.entries()) {
              const id = p.x === 5 && p.y === (enemy === 1 ? 1 : 13) ? `base-${enemy}` : 'point';
              const path = attackPath(
                view,
                attacker,
                { ...p, id, owner: enemy },
                range,
                undefined,
                pierce,
              );
              const origin = cells(attacker).some((q) => q.x === p.x && q.y === p.y);
              assert.equal(
                field[at],
                origin ? 0 : path ? path.length - 1 : -1,
                `${owner}/${size}/${pierce}/${ignoreId}/${range}/${at}`,
              );
            }
          }
        assert.deepEqual(f, before);
      }
});

test('开局接触、终极召唤经济、投石标记配合、第 13 行法术、策反目标与克隆多线展开', () => {
  for (const d of levels) {
    const s = createGame(20260907);
    s.phase = 'play';
    s.summonSlots = 0;
    s.active = 2;
    s.ply = 2;
    s.turns = { 1: 1, 2: 1 };
    const cannon = add(s, 4, 1, 5, 8),
      straight = add(s, 13, 1, 4, 8);
    cannon.born = straight.born = 1;
    card(s, 7);
    const before = structuredClone(s),
      result = choose(s, d);
    assert.ok(result.command);
    const deployed = applyCommand(s, result.command).units.find((u) => u.owner === 2);
    assert.ok(deployed && deployed.y <= 10);
    assert.deepEqual(s, before);

    for (const heads of [2, 4, 16]) {
      const sum = createGame(37);
      sum.heads[1] = heads;
      const picked = choose(sum, d);
      assert.equal(picked.command?.type, 'summon');
      assert.equal(picked.command?.ultimate, true, `${d}/${heads}`);
    }

    const cat = fixture();
    add(cat, 10, 1, 2, 4);
    const target = add(cat, 4, 2, 4, 7);
    target.charge = 2;
    cat.bases[2] = 295;
    const catRes = choose(cat, d);
    assert.ok(catRes.command && catRes.command.targetId !== 'base-2');
    if (catRes.command.type === 'attack') assert.equal(catRes.command.targetId, target.id);

    const line = fixture();
    add(line, 1, 2, 2, 13).hp = 20;
    add(line, 9, 2, 7, 13).hp = 20;
    const storm = card(line, 'u9');
    const lineRes = choose(line, d);
    assert.equal(lineRes.command?.type, 'cast');
    assert.equal(lineRes.command?.cardId, storm);
    assert.equal(lineRes.command?.row, 13);
  }

  const pool = createGame(4);
  pool.heads[1] = 2;
  for (const ultimate of [false, true]) {
    const d = distribution(pool, { type: 'summon', ultimate }, 64, 4);
    assert.equal(d.sampled, false);
    assert.ok(d.outcomes.length > 26);
    assert.ok(Math.abs(d.outcomes.reduce((n, o) => n + o.weight, 0) - 1) < 1e-10);
    if (ultimate)
      assert.ok(
        d.outcomes.some((o) => o.state.hands[1].filter((c) => c.kind === 'u25').length === 8),
      );
  }

  const redeem = fixture();
  add(redeem, 10, 1, 2, 4);
  add(redeem, 9, 1, 3, 4);
  const rt = add(redeem, 4, 2, 4, 7);
  rt.hp = 30;
  redeem.bases[2] = 295;
  assert.ok(execute(redeem, choose(redeem, 'medium')).units.find((u) => u.id === rt.id)!.hp <= 15);

  const conv = fixture(),
    weak = add(conv, 9, 1, 4, 4),
    strong = add(conv, 4, 1, 6, 4);
  add(conv, 4, 2, 5, 6);
  strong.charge = strong.readyCharge = 2;
  const c22 = card(conv, 22);
  for (const step of choose(conv, 'medium').plan)
    if (step.command.type === 'cast' && step.command.cardId === c22)
      assert.equal(step.command.targetId, weak.id);
  const safe = structuredClone(conv);
  safe.units = safe.units.filter((u) => u.id !== strong.id);
  const cast = choose(safe, 'medium').plan.find((p) => p.command.cardId === c22);
  assert.ok(cast && cast.command.targetId === weak.id);

  let clones = fixture();
  clones.active = 2;
  clones.ply = 6;
  clones.turns = { 1: 3, 2: 3 };
  add(clones, 9, 1, 5, 5);
  for (let i = 0; i < 8; i++) {
    const id = card(clones, 'u25');
    clones.hands[2].find((c) => c.id === id)!.group = 'batch';
  }
  for (let i = 0; i < 10 && clones.hands[2].length; i++) {
    const r = decide(observe(clones), 2, 'easy', { simulations: 200, milliseconds: 100000 });
    assert.ok(r.command);
    clones = applyCommand(clones, r.command);
  }
  const placed = clones.units.filter((u) => u.owner === 2),
    counts = new Map<string, number>();
  for (const u of placed) counts.set(`${u.x},${u.y}`, (counts.get(`${u.x},${u.y}`) ?? 0) + 1);
  assert.equal(placed.length, 8);
  assert.ok(counts.size >= 4);
  assert.ok(Math.max(...counts.values()) <= 3);

  let adv = fixture();
  const fighter = add(adv, 26, 1, 5, 3);
  const ys = [fighter.y];
  for (let turn = 0; turn < 3; turn++) {
    const r = choose(adv, 'medium');
    assert.equal(r.command?.type, 'move');
    adv = applyCommand(adv, r.command!);
    ys.push(adv.units[0].y);
    adv = round(adv);
  }
  assert.ok(ys.every((y, i) => i === 0 || y > ys[i - 1]));
});

test('核心战术决策：集火、逃生/先奶、防策反截击、破盾连招、无效零伤、献祭挡炮、推进避火线与 2.5 合成权衡', () => {
  for (const level of ['medium', 'hard'] as const) {
    const s = fixture();
    add(s, 26, 1, 4, 5);
    add(s, 26, 1, 4, 6);
    const fragile = add(s, 26, 2, 5, 7);
    fragile.hp = 30;
    const tank = add(s, 5, 2, 6, 6);
    const next = execute(s, decide(observe(s), 1, level, allocateBudget(s, level, emptyBudget())));
    assert.ok(!next.units.some((u) => u.id === fragile.id));
    assert.equal(next.units.find((u) => u.id === tank.id)?.hp, 111);
  }

  for (const healer of [false, true]) {
    const s = fixture(),
      runner = add(s, 20, 1, 4, 5);
    runner.hp = 5;
    add(s, 5, 2, 4, 7);
    if (healer) add(s, 2, 1, 3, 5);
    assert.ok(incoming(s, runner) >= runner.hp);
    const next = execute(
      s,
      decide(observe(s), 1, 'hard', allocateBudget(s, 'hard', emptyBudget())),
    );
    const survivor = next.units.find((u) => u.id === runner.id)!;
    assert.ok(survivor && incoming(next, survivor) < survivor.hp);
    if (healer) assert.ok(survivor.hp > 5);
  }

  const intercept = fixture(),
    core = add(intercept, 'u2', 1, 5, 5);
  core.charge = core.readyCharge = 5;
  core.operations = 1;
  const screen = add(intercept, 26, 1, 4, 6),
    carrier = add(intercept, 9, 2, 5, 9);
  carrier.hp = carrier.maxHp = 100;
  carrier.effects.push({ type: 'convert', owner: 2, from: 0, until: 100 });
  const beforeOpp = payloadOpportunity(intercept, carrier, 'convert', (u) =>
    materialValue(intercept, u),
  );
  const intRes = decide(
    observe(intercept),
    1,
    'hard',
    allocateBudget(intercept, 'hard', emptyBudget()),
  );
  assert.equal(intRes.command?.type, 'move');
  assert.equal(intRes.command?.unitId, screen.id);
  const afterInt = applyCommand(intercept, intRes.command!);
  assert.ok(
    payloadOpportunity(afterInt, afterInt.units.find((u) => u.id === carrier.id)!, 'convert', (u) =>
      materialValue(afterInt, u),
    ) < beforeOpp,
  );

  for (const difficulty of levels) {
    const combo = fixture(),
      gun = add(combo, 4, 1, 5, 9),
      lone = add(combo, 23, 1, 7, 9);
    gun.charge = gun.readyCharge = 2;
    lone.born = 1;
    combo.bases[2] = 100;
    for (let x = 1; x <= 9; x++) add(combo, 'grave', 2, x, 11).hp = x === 5 ? 30 : 70;
    let next = execute(
      combo,
      decide(observe(combo), 1, difficulty, { simulations: 1800, milliseconds: 100000 }),
    );
    for (let i = 0; i < 8 && !next.winner; i++) {
      const r = decide(observe(next), 1, difficulty, { simulations: 500, milliseconds: 100000 });
      if (!r.command) break;
      next = applyCommand(next, r.command);
    }
    assert.equal(next.winner, 1);

    // 献祭部署挡住基地致命定炮
    const block = fixture(),
      bg = add(block, 4, 2, 5, 5);
    bg.charge = bg.readyCharge = 2;
    block.bases[1] = 40;
    card(block, 2);
    const afterBlock = execute(
      block,
      decide(observe(block), 1, difficulty, { simulations: 600, milliseconds: 100000 }),
    );
    assert.ok(afterBlock.units.some((u) => u.owner === 1 && u.x === 5 && u.y > 1 && u.y < 5));
    assert.equal(
      attackPath(
        afterBlock,
        afterBlock.units.find((u) => u.id === bg.id)!,
        {
          id: 'base-1',
          owner: 1,
          ...basePoint(1),
        },
        4,
      ),
      null,
    );

    // 先推进再部署，但避开就绪定炮火线
    for (const danger of [false, true]) {
      const s = fixture();
      add(s, 3, 1, 3, 10).operations = 1;
      const mover = add(s, 20, 1, 5, 8);
      card(s, 1);
      s.bases[2] = 20;
      if (danger) {
        const g = add(s, 4, 2, 5, 12);
        g.charge = g.readyCharge = 2;
      }
      const original = structuredClone(s);
      const res = decide(observe(s), 1, difficulty, { simulations: 900 });
      assert.deepEqual(
        decide(observe(s), 1, difficulty, { simulations: 900 }).command,
        res.command,
      );
      assert.deepEqual(s, original);
      assert.ok(res.stats.simulations <= 900);
      const moved = execute(s, res);
      if (danger) assert.ok(moved.units.find((u) => u.id === mover.id)!.y < 10);
      else {
        assert.equal(res.command?.type, 'move');
        assert.ok(res.plan.some((p) => p.command.type === 'deploy' && p.command.y === 10));
      }
    }

    // 2.5 合成搜索权衡：合成残血小屋、保留高度强化吸血鬼
    const fuse = fixture();
    fuse.phase = 'synthesis';
    fuse.summonSlots = 2;
    for (let i = 0; i < 3; i++) {
      const u = add(fuse, 'u22', 1, 2 + i, 3);
      u.hp = 1;
      u.maxHp = 5;
    }
    const beforeFp = fingerprint(fuse);
    const chosen = decide(observe(fuse), 1, difficulty, { simulations: 400, milliseconds: 100000 });
    assert.equal(chosen.command?.type, 'synthesize');
    assert.equal(chosen.command?.recipeId, 'citadel');
    assert.equal(fingerprint(fuse), beforeFp);
    const hidden = structuredClone(fuse);
    hidden.seed = 123456;
    hidden.rng = 987654;
    assert.deepEqual(
      decide(observe(hidden), 1, difficulty, { simulations: 400, milliseconds: 100000 }).command,
      chosen.command,
    );
    const keep = fixture();
    keep.phase = 'synthesis';
    keep.summonSlots = 2;
    for (let i = 0; i < 3; i++) {
      const u = add(keep, 'u8', 1, 2 + i, 3);
      u.maxHp = u.hp = 150;
      u.attackBonus = 80;
      u.kills = 10;
    }
    assert.equal(
      decide(observe(keep), 1, difficulty, { simulations: 400, milliseconds: 100000 }).command
        ?.type,
      'skip-synthesis',
    );
  }

  // 零伤空打、估值单调、蓄力出击、临时路障挡炮
  const idle = fixture(),
    hut = add(idle, 'u22', 1, 3, 4),
    nurse = add(idle, 2, 1, 2, 4),
    king = add(idle, 'u18', 2, 3, 6),
    cat = add(idle, 10, 1, 5, 3);
  idle.bases[2] = 295;
  king.hp = king.maxHp;
  for (const step of choose(idle, 'medium').plan) {
    assert.ok(!(step.command.type === 'attack' && step.command.unitId === hut.id));
    assert.ok(
      !(
        step.command.type === 'attack' &&
        step.command.unitId === nurse.id &&
        step.command.targetId === nurse.id
      ),
    );
    assert.ok(
      !(
        step.command.type === 'attack' &&
        step.command.unitId === cat.id &&
        step.command.targetId === king.id
      ),
    );
  }

  for (const kind of ['wall', 1, 7] as const) {
    const s = fixture(),
      cannon = add(s, 4, 1, 4, 4),
      victim = add(s, kind, 2, 4, 6);
    cannon.charge = cannon.readyCharge = 2;
    const before = evaluate(s, 1),
      after = structuredClone(s);
    after.units.find((u) => u.id === victim.id)!.hp -= 5;
    assert.ok(evaluate(after, 1) > before);
  }
  const spend = fixture(),
    su = add(spend, 'u2', 1, 4, 4),
    foe = add(spend, 1, 2, 4, 6);
  su.charge = su.readyCharge = 2;
  foe.hp = 40;
  const sd = choose(spend, 'medium');
  assert.equal(sd.command?.type, 'attack');
  assert.equal(sd.command?.targetId, foe.id);

  const wallBlock = fixture();
  add(wallBlock, 19, 1, 3, 2);
  const wg = add(wallBlock, 4, 2, 5, 5);
  wg.charge = wg.readyCharge = 2;
  wallBlock.bases[1] = 40;
  assert.ok(
    execute(wallBlock, choose(wallBlock, 'medium')).units.some(
      (u) => u.owner === 1 && u.kind === 'wall' && u.x === 5 && u.y > 1 && u.y < 5,
    ),
  );
});

test('结束前复核（2026-09-15 录像）：不缓存 END、同预算同边界比较、收割/治疗/蓄力、掩护与避亏', (t) => {
  const initial = beforeDeploy();
  assert.equal(fingerprint(position as Observation), '151ngyz:14340');
  const entries = finishTurn(arenaFor(initial));
  assert.ok(entries.some((e) => e.command.type === 'deploy'));
  assert.equal(entries.at(-1)!.command.type, 'end');
  assert.notEqual(entries.at(-1)!.decision!.stats.cached, true);

  const recorded = arenaFor(beforeEnd());
  const remaining = finishTurn(recorded);
  assert.ok(remaining.some((e) => e.command.type === 'attack'));
  assert.equal(remaining.at(-1)!.command.type, 'end');
  assert.notEqual(remaining.at(-1)!.decision!.stats.cached, true);
  assert.equal(
    recorded.session.present.units.some((u) => u.id === 'u305'),
    false,
  );

  // 40 模拟预算内同边界复核
  const s = beforeEnd(),
    observation = observe(s);
  const result = decide(observation, 2, 'hard', { simulations: 40, trace: true });
  assert.equal(result.command?.type, 'attack');
  assert.ok(result.stats.endTurnImproved);
  assert.ok(result.stats.endTurnChecks! > 0);
  assert.ok(result.stats.simulations <= 40);
  const noRandom = () => {
    throw new Error('this recorded attack sequence needs no dice');
  };
  let next = s;
  for (const step of result.plan) {
    assert.equal(step.before, planKey(next));
    next = applyCommand(next, step.command, noRandom);
  }
  const wait = applyCommand(s, { type: 'end' }, noRandom);
  const attackThenEnd = applyCommand(next, { type: 'end' }, noRandom);
  assert.equal(
    attackThenEnd.units.some((u) => u.id === 'u305'),
    false,
  );
  assert.ok(evaluate(attackThenEnd, 2) > evaluate(wait, 2));
  assert.deepEqual(new Set(result.trace!.alternatives.map((a) => a.stage)), new Set(['end-turn']));
  assert.deepEqual(observe(s), observation);

  // 缓存保留战术步但绝不复用 END
  const before = planKey(s);
  const attack: Command = { type: 'attack', unitId: 'u322', targetId: 'u305' };
  const plan = [{ before, command: attack }];
  assert.deepEqual(cachedDecision(observe(s), plan)?.command, attack);
  assert.equal(cachedDecision(observe(s), [{ before, command: { type: 'end' } }]), null);
  assert.equal(cachedDecision(observe(applyCommand(s, attack)), plan), null);
  assert.deepEqual(plan, [{ before, command: attack }]);

  for (const difficulty of levels) {
    assert.ok(
      finishTurn(arenaFor(beforeEnd(), difficulty)).some((e) => e.command.type === 'attack'),
    );
    const heal = fixture(),
      nurse = add(heal, 2, 1, 4, 4),
      ally = add(heal, 5, 1, 4, 5);
    ally.hp = 30;
    ally.operations = 1;
    const h = decide(observe(heal), 1, difficulty, { simulations: 800 });
    assert.equal(applyCommand(heal, h.command!).units.find((u) => u.id === ally.id)!.hp, 50);
    assert.equal(h.command!.unitId, nurse.id);

    const charge = fixture(),
      gun = add(charge, 4, 1, 5, 7);
    add(charge, 5, 2, 5, 10);
    const c = decide(observe(charge), 1, difficulty, { simulations: 800 });
    assert.equal(c.command?.type, 'charge');
    assert.equal(applyCommand(charge, c.command!).units.find((u) => u.id === gun.id)!.charge, 1);
  }

  for (const difficulty of ['medium', 'hard'] as const) {
    const guard = fixture(),
      guardian = add(guard, 3, 1, 5, 3),
      gun = add(guard, 4, 2, 5, 5);
    guard.heads[1] = 0;
    guard.bases[1] = 40;
    guardian.charge = guardian.readyCharge = 1;
    guardian.chargeType = 'move';
    gun.charge = gun.readyCharge = 2;
    gun.chargeType = 'attack';
    assert.ok(getStats(guard, guardian).operationsLeft > 0);
    assert.equal(commandError(guard, { type: 'move', unitId: guardian.id, x: 4, y: 3 }), null);
    const res = decide(observe(guard), 1, difficulty, { simulations: 800 });
    if (!res.stats.sampled || res.command?.type !== 'move') assert.equal(res.command?.type, 'end');
    else {
      assert.equal(res.command.x, gun.x);
      assert.ok(res.command.y! > 1 && res.command.y! < gun.y);
    }
  }

  for (const kind of ['retaliation', 'rage', 'immune'] as const) {
    const f = fixture(),
      attacker = add(f, kind === 'rage' ? 23 : kind === 'immune' ? 9 : 26, 1, 4, 4);
    f.heads[1] = 0;
    attacker.mode = 'attack';
    if (kind === 'retaliation') attacker.hp = 5;
    const target = add(f, kind === 'rage' ? 'u10' : 'u18', 2, 4, 6);
    const arena = arenaFor(f);
    for (const e of finishTurn(arena).filter((v) => v.command.type === 'attack')) {
      assert.equal(kind, 'immune');
      const scores = e.decision!.trace!.alternatives;
      assert.equal(
        scores.find((v) => v.command.type === 'attack')?.score,
        scores.find((v) => v.command.type === 'finish-mode')!.score,
      );
    }
    assert.equal(arena.session.present.units.find((u) => u.id === target.id)!.hp, target.hp);
    assert.equal(arena.session.present.units.find((u) => u.id === attacker.id)!.hp, attacker.hp);
    assert.equal(arena.session.present.units.find((u) => u.id === target.id)!.attackBonus, 0);
  }

  // 结束复核在 work 模式下仅读取公开观察且独立于墙钟
  const snap = structuredClone(s);
  let clock = 0;
  t.mock.method(performance, 'now', () => (clock += 10000));
  s.seed = 98231;
  s.rng = 3321123;
  assert.deepEqual(decide(observe(s), 2, 'hard', { simulations: 40, trace: true }), result);
  assert.deepEqual(observation, observe(snap));
  assert.equal('rng' in position, false);
  assert.equal('seed' in position, false);
});
