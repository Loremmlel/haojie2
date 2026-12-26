import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyCommand,
  asTarget,
  attackPath,
  attackRoutes,
  availableGuardians,
  createSession,
  definition,
  dispatch,
  has,
  parseSession,
  redo,
  undo,
  unitActions,
  validState,
  type AttackDirection,
  type Command,
  type Point,
} from '../../src/engine';
import { addEffect } from '../../src/engine/core/state';
import { addUnit } from '../../src/engine/setup/deployment';
import { damage, kill, resolution } from '../../src/engine/commands/combat';
import {
  advanceIntent,
  canChoose,
  commandFor,
  intentRoutes,
  startIntent,
} from '../../src/ui/game/interaction/selection';
import { unitStatus } from '../../src/ui/inspector/unit-status';
import { add, card, fixture, pass, round, strike, unit } from '../helpers';

const pathDirection = (path: Point[]): AttackDirection | undefined => {
  if (path.length < 2) return undefined;
  const a = path.at(-2)!,
    b = path.at(-1)!;
  return b.y < a.y ? 'up' : b.y > a.y ? 'down' : b.x < a.x ? 'left' : 'right';
};

test('方向攻击路径：长侧翼合法、不可穿目标背面、服从阻挡/边界/2×2与击退方向', () => {
  const s = fixture(),
    a = add(s, 26, 1, 4, 4),
    b = add(s, 24, 2, 4, 6);
  const routes = attackRoutes(s, a, asTarget(b), 4);
  assert.equal(routes.find((r) => r.direction === 'down')!.path.length - 1, 2);
  assert.equal(routes.find((r) => r.direction === 'left')!.path.length - 1, 4);
  assert.equal(routes.find((r) => r.direction === 'right')!.path.length - 1, 4);
  assert.equal(
    routes.some((r) => r.direction === 'up'),
    false,
  );
  for (const r of routes) {
    assert.equal(pathDirection(r.path), r.direction);
    assert.ok(r.path.slice(0, -1).every((p) => p.x !== b.x || p.y !== b.y));
  }
  const command: Command = { type: 'attack', unitId: a.id, targetId: b.id };
  assert.equal(unit(applyCommand(s, command), b.id).hp, 40);
  assert.equal(unit(applyCommand(s, { ...command, direction: 'left' }), b.id).hp, 30);
  const original = structuredClone(s);
  assert.throws(() => applyCommand(s, { ...command, direction: 'up' }));
  assert.throws(() => applyCommand(s, { ...command, direction: 'invalid' as AttackDirection }));
  assert.deepEqual(s, original);
  a.rangeBonus = -1;
  assert.equal(attackPath(s, a, asTarget(b), 3, 'left'), null);

  // 阻挡、友方穿越、2×2 与边界
  const bfs = fixture(),
    ba = add(bfs, 26, 1, 4, 4),
    bb = add(bfs, 24, 2, 4, 6),
    blocker = add(bfs, 'wall', 2, 5, 6);
  assert.equal(attackPath(bfs, ba, asTarget(bb), 4, 'left'), null);
  blocker.owner = 1;
  assert.ok(attackPath(bfs, ba, asTarget(bb), 4, 'left'));
  bb.size = 2;
  const path = attackPath(bfs, ba, asTarget(bb), 4, 'right')!;
  assert.ok(path);
  assert.equal(path.at(-1)!.x, 4);
  assert.ok(path.slice(0, -1).every((p) => !(p.x >= 4 && p.x <= 5 && p.y >= 6 && p.y <= 7)));
  ba.x = 1;
  ba.y = 1;
  bb.x = 1;
  bb.y = 3;
  bb.size = 1;
  assert.equal(attackPath(bfs, ba, asTarget(bb), 4, 'right'), null);

  // 镜像正面护甲、携带炎魔之心以及 U20 按来向击退
  const mirror = fixture();
  mirror.active = 2;
  const ma = add(mirror, 26, 2, 4, 8),
    mb = add(mirror, 24, 1, 4, 6);
  const mc: Command = { type: 'attack', unitId: ma.id, targetId: mb.id };
  assert.equal(unit(applyCommand(mirror, { ...mc, direction: 'up' }), mb.id).hp, 40);
  assert.equal(unit(applyCommand(mirror, { ...mc, direction: 'left' }), mb.id).hp, 30);
  ma.equipment.push('u28');
  assert.equal(unit(applyCommand(mirror, { ...mc, direction: 'left' }), mb.id).hp, 30);

  const kb = fixture(),
    mage = add(kb, 'u20', 1, 4, 4),
    target = add(kb, 'grave', 2, 4, 6);
  for (const [direction, x, y] of [
    ['down', 4, 8],
    ['left', 2, 6],
    ['right', 6, 6],
  ] as const) {
    const after = applyCommand(kb, {
      type: 'attack',
      unitId: mage.id,
      targetId: target.id,
      direction,
    });
    assert.deepEqual([unit(after, target.id).x, unit(after, target.id).y], [x, y]);
    assert.equal(pathDirection(after.events.find((e) => e.type === 'attack')!.path!), direction);
  }

  // UI 选定目标后先选方向再提交，取消不改变状态
  const ui = fixture(),
    ua = add(ui, 26, 1, 4, 4),
    ub = add(ui, 24, 2, 4, 6);
  const intent = startIntent(unitActions(ui, ua).find((x) => x.id === 'attack')!);
  const uiBefore = structuredClone(ui);
  assert.equal(canChoose(ui, intent, ub), true);
  assert.equal(commandFor(ui, intent, ub), null);
  const choosing = advanceIntent(intent, ub, ui);
  const route = intentRoutes(ui, choosing).find((r) => r.direction === 'left')!;
  assert.equal(canChoose(ui, choosing, ub), false);
  assert.equal(canChoose(ui, choosing, route.path.at(-2)!), true);
  assert.equal(commandFor(ui, choosing, route.path.at(-2)!)!.direction, 'left');
  assert.deepEqual(ui, uiBefore);
});

test('投石标记叠加、基地标记过期、独立伤害包、满血治疗引爆与策反条件', () => {
  for (const separate of [false, true]) {
    let s = fixture();
    const a = add(s, 10, 1, 3, 4),
      b = separate ? add(s, 10, 1, 4, 4) : a,
      ally = add(s, 23, 1, 5, 4),
      target = add(s, 'grave', 2, 4, 6);
    target.hp = 50;
    s = strike(strike(s, a, target), b, target);
    assert.equal(unit(s, target.id).hp, 50);
    assert.equal(unit(s, target.id).effects.filter((e) => e.type === 'mark').length, 2);
    const original = structuredClone(s);
    const played = dispatch(createSession(s), {
      type: 'attack',
      unitId: ally.id,
      targetId: target.id,
    });
    assert.equal(unit(played.present, target.id).hp, 35);
    assert.equal(
      unit(played.present, target.id).effects.filter((e) => e.type === 'mark').length,
      0,
    );
    assert.equal(
      played.present.events.filter((e) => e.type === 'damage' && e.action === 'mark').length,
      2,
    );
    assert.deepEqual(s, original);
    assert.deepEqual(redo(undo(played)).present, played.present);
    assert.deepEqual(parseSession(JSON.stringify(createSession(s))).present, s);
  }

  let base = fixture();
  const catapult = add(base, 10, 1, 4, 10),
    ally = add(base, 23, 1, 6, 10);
  base.bases[2] = 290;
  const mark = { type: 'attack' as const, unitId: catapult.id, targetId: 'base-2' };
  base = applyCommand(applyCommand(base, mark), mark);
  assert.equal(base.baseEffects[2].length, 2);
  assert.equal(round(base).baseEffects[2].length, 0);
  base = applyCommand(base, { type: 'attack', unitId: ally.id, targetId: 'base-2' });
  assert.equal(base.bases[2], 275);
  assert.equal(base.baseEffects[2].length, 0);

  let lethal = fixture();
  const la = add(lethal, 10, 1, 3, 4),
    lf = add(lethal, 23, 1, 5, 4),
    lt = add(lethal, 1, 2, 4, 6);
  lt.hp = 9;
  lethal = strike(strike(lethal, la, lt), la, lt);
  const heads = lethal.heads[1];
  lethal = strike(lethal, lf, lt);
  assert.equal(
    lethal.units.some((u) => u.id === lt.id),
    false,
  );
  assert.equal(lethal.heads[1], heads + 1);
  assert.equal(lethal.deaths.filter((d) => d.kind === 1).length, 1);

  let packets = fixture();
  const pa = add(packets, 10, 1, 3, 4),
    zero = add(packets, 'u19', 1, 5, 4),
    pt = add(packets, '17p', 2, 4, 6);
  pt.hp = 20;
  packets = strike(strike(packets, pa, pt), pa, pt);
  let rolls = 0;
  packets = applyCommand(packets, { type: 'attack', unitId: zero.id, targetId: pt.id }, () =>
    ++rolls === 1 ? 0.25 : 0.75,
  );
  assert.equal(rolls, 2);
  assert.equal(unit(packets, pt.id).hp, 15);
  assert.equal(unit(packets, pt.id).effects.filter((e) => e.type === 'mark').length, 0);

  let healMark = fixture();
  const hc = add(healMark, 10, 1, 3, 4),
    hv = add(healMark, 1, 2, 4, 6),
    healer = add(healMark, 2, 2, 5, 6);
  hv.hp = 40;
  healMark = strike(strike(healMark, hc, hv), hc, hv);
  healMark.active = 2;
  healMark = strike(healMark, healer, hv);
  assert.equal(unit(healMark, hv.id).hp, 40);
  assert.equal(unit(healMark, hv.id).effects.filter((e) => e.type === 'mark').length, 0);

  // 策反须直接攻击造成正伤害，被挡则保留，击杀则消耗
  for (const full of [true, false]) {
    let s = fixture();
    const a = add(s, 10, 1, 3, 4),
      z = add(s, 'u19', 1, 5, 4),
      t = add(s, 'grave', 2, 4, 6);
    if (!full) t.hp = 50;
    for (const u of [a, z])
      u.effects.push({ type: 'convert', owner: 1, from: s.ply, until: s.ply + 2 });
    s = strike(s, a, t);
    assert.equal(unit(s, t.id).owner, 2);
    assert.ok(unit(s, a.id).effects.some((e) => e.type === 'convert'));
    if (full) s = strike(s, a, t);
    const before = unit(s, t.id).hp;
    s = strike(s, z, t);
    assert.equal(unit(s, t.id).hp, before - 5);
    assert.equal(unit(s, t.id).owner, 2);
    assert.ok(unit(s, z.id).effects.some((e) => e.type === 'convert'));
  }
  for (const isLethal of [false, true]) {
    let s = fixture();
    const a = add(s, 9, 1, 3, 4),
      king = add(s, 'u18', 2, 4, 6),
      t = add(s, 1, 2, 5, 4);
    a.effects.push({ type: 'convert', owner: 1, from: s.ply, until: s.ply + 2 });
    if (isLethal) t.hp = 5;
    s = strike(s, a, king);
    assert.equal(unit(s, king.id).hp, 50);
    assert.equal(unit(s, king.id).owner, 2);
    assert.ok(unit(s, a.id).effects.some((e) => e.type === 'convert'));
    s = strike(s, a, t);
    if (isLethal)
      assert.equal(
        s.units.some((u) => u.id === t.id),
        false,
      );
    else assert.equal(unit(s, t.id).owner, 1);
    assert.equal(
      unit(s, a.id).effects.some((e) => e.type === 'convert'),
      false,
    );
  }
});

test('18 处决与 22 策反延迟生效：双顺序号令不提前、未用按己方回合过期', () => {
  for (const spell of [18, 22] as const) {
    const type = spell === 18 ? 'execute' : 'convert';
    for (const hornFirst of [false, true]) {
      let s = fixture();
      const carrier = add(s, 9, 1, 3, 4),
        victim = add(s, 'wall', 2, 3, 6);
      victim.hp = victim.maxHp = 70;
      const enchantment = card(s, spell),
        horn = card(s, 'u17');
      for (const id of hornFirst ? [horn, enchantment] : [enchantment, horn])
        s = applyCommand(s, { type: 'cast', cardId: id, targetId: carrier.id });
      assert.equal(has(s, unit(s, carrier.id), type), false);
      assert.equal(
        unitStatus(s, unit(s, carrier.id)).find((e) => e.label === definition(spell).name)?.pending,
        true,
      );
      s = strike(s, unit(s, carrier.id), unit(s, victim.id));
      assert.equal(unit(s, victim.id).hp, 60);
      assert.equal(unit(s, victim.id).owner, 2);
      assert.ok(unit(s, carrier.id).effects.some((e) => e.type === type));
      s = round(s);
      assert.equal(has(s, unit(s, carrier.id), type), true);
      s = strike(s, unit(s, carrier.id), unit(s, victim.id));
      if (spell === 18) assert.ok(!s.units.some((u) => u.id === victim.id));
      else {
        assert.equal(unit(s, victim.id).owner, 1);
        assert.equal(unit(s, victim.id).hp, 50);
      }
      assert.ok(!unit(s, carrier.id).effects.some((e) => e.type === type));
    }

    let expire = fixture();
    const u = add(expire, 'u18', 1, 4, 4),
      id = card(expire, spell);
    expire = round(applyCommand(expire, { type: 'cast', cardId: id, targetId: u.id }));
    assert.ok(has(expire, unit(expire, u.id), type));
    expire = pass(expire);
    assert.equal(expire.active, 2);
    assert.equal(has(expire, unit(expire, u.id), type), false);
  }
});

test('U2 处决无论被金身抵挡与否都清空蓄力，穿透齐射保留整次攻击数值', () => {
  for (const mode of ['execute', 'blocked', 'pierce']) {
    const s = fixture(),
      u = add(s, 'u2', 1, 3, 4),
      first = add(s, 26, 2, 3, 5),
      rear = add(s, 5, 2, 3, 6);
    u.charge = u.readyCharge = 3;
    addEffect(s, u, 'execute', 1, 0, 1, undefined, undefined, true);
    if (mode === 'blocked') addEffect(s, first, 'immune', 2, 0, 2);
    if (mode === 'pierce') u.equipment = ['u28'];
    const n = strike(s, u, mode === 'pierce' ? rear : first);
    assert.equal(
      n.units.some((v) => v.id === first.id),
      mode === 'blocked',
    );
    assert.equal(unit(n, rear.id).hp, rear.hp - (mode === 'pierce' ? 60 : 0));
    assert.equal(unit(n, u.id).charge, 0);
    assert.equal(unit(n, u.id).readyCharge, 0);
    assert.equal(unit(n, u.id).operations, 1);
    assert.equal(u.charge, 3);
  }
});

test('弑君首击按完整攻击记账，治疗、处决和免伤均不把吸血留给第二击', () => {
  for (const mode of ['heal', 'execute', 'immune']) {
    const s = fixture(),
      u = add(s, mode === 'heal' ? 'sage' : 9, 1, 3, 4),
      first = add(s, 26, mode === 'heal' ? 1 : 2, 3, 5),
      second = add(s, 26, 2, 3, 6);
    u.hp = 25;
    first.hp = 10;
    if (mode === 'execute') addEffect(s, u, 'execute', 1, 0, 1, undefined, undefined, true);
    if (mode === 'immune') addEffect(s, first, 'immune', 2, 0, 2);
    const equipped = applyCommand(s, { type: 'equip', cardId: card(s, 'u11'), targetId: u.id });
    const n = strike(equipped, u, first);
    assert.equal(unit(n, u.id).weaponFirstUsed, true);
    assert.equal(unit(n, u.id).hp, 25);
    const next = strike(n, u, second);
    assert.ok(unit(next, second.id).hp < second.hp);
    assert.equal(unit(next, u.id).hp, 25);
  }
});

test('弑君覆盖首击的全部穿透命中，反击独立按同一首击规则结算', () => {
  const s = fixture(),
    slayer = add(s, 'slayer', 1, 3, 4),
    front = add(s, 26, 2, 3, 5);
  add(s, 26, 2, 3, 6);
  slayer.hp = 1;
  const armed = applyCommand(s, { type: 'equip', cardId: card(s, 'u11'), targetId: slayer.id });
  const first = strike(armed, slayer, front);
  assert.equal(unit(first, slayer.id).hp, 61);
  assert.equal(unit(strike(first, slayer, front), slayer.id).hp, 91);

  const counter = fixture(),
    king = add(counter, 'u18', 2, 3, 4),
    a = add(counter, 26, 1, 3, 5),
    b = add(counter, 26, 1, 3, 6);
  king.equipment = ['u11'];
  king.maxHp += 25;
  const n = strike(counter, a, king);
  assert.equal(unit(n, king.id).hp, 50);
  assert.equal(unit(n, king.id).weaponFirstUsed, true);
  assert.equal(unit(strike(n, b, king), king.id).hp, 30);
});

test('奶妈死亡射击无视距离，炎魔之心逐个命中且处决、策反各只消耗一次', () => {
  for (const mode of ['plain', 'pierce', 'effects']) {
    let s = fixture();
    const healer = add(s, 2, 1, 3, 4),
      ally = add(s, 26, 1, 4, 4),
      front = add(s, 26, 2, 3, 5),
      middle = add(s, 26, 2, 3, 7),
      rear = add(s, 26, 2, 3, 10);
    if (mode !== 'plain')
      s = applyCommand(s, { type: 'equip', cardId: card(s, 'u28'), targetId: healer.id });
    if (mode === 'effects') {
      for (const kind of [18, 22])
        s = applyCommand(s, { type: 'cast', cardId: card(s, kind), targetId: healer.id });
      s = round(s);
    }
    const dead = applyCommand(s, {
      type: 'cast',
      cardId: card(s, 25),
      mode: 'double',
      sacrificeIds: [healer.id, ally.id],
    });
    assert.equal(dead.pending[0].kind, 'death-shot');
    const before = structuredClone(dead);
    const n = applyCommand(dead, { type: 'react', targetId: rear.id });
    assert.deepEqual(dead, before);
    assert.equal(n.pending.length, 0);
    assert.equal(unit(n, rear.id).hp, 25);
    assert.equal(unit(n, rear.id).owner, 2);
    assert.equal(has(n, unit(n, rear.id), 'burn'), mode !== 'plain');
    if (mode === 'effects') {
      assert.ok(!n.units.some((u) => u.id === front.id));
      assert.equal(unit(n, middle.id).owner, 1);
    } else {
      assert.equal(unit(n, front.id).hp, mode === 'plain' ? 45 : 25);
      assert.equal(unit(n, middle.id).owner, 2);
    }
    assert.equal(unit(n, middle.id).hp, mode === 'plain' ? 45 : 25);
    assert.ok(validState(n));
  }

  const s = fixture(),
    healer = add(s, 2, 1, 3, 4),
    rear = add(s, 26, 2, 3, 6);
  add(s, 'slayer', 2, 3, 5);
  healer.equipment = ['u28'];
  healer.hp = 1;
  const interrupted = strike(s, healer, rear);
  assert.equal(interrupted.pending[0].kind, 'death-shot');
  assert.equal(unit(interrupted, rear.id).hp, rear.hp);
});

test('金身阻挡钩子/沉默/风暴/心灵之火/处决，处决无视多名刀，多名刀按最老来源消费并迁移旧档', () => {
  for (const gold of [false, true]) {
    let s = fixture();
    const a = add(s, 9, 1, 4, 4),
      v = add(s, 'wall', 2, 4, 6);
    add(s, 3, 2, 3, 6);
    add(s, 3, 2, 5, 6);
    s = round(applyCommand(s, { type: 'cast', cardId: card(s, 18), targetId: a.id }));
    if (gold)
      unit(s, v.id).effects.push({ type: 'immune', owner: 2, from: s.ply, until: s.ply + 2 });
    assert.equal(availableGuardians(s, unit(s, v.id)).length, 2);
    s = strike(s, unit(s, a.id), unit(s, v.id));
    assert.equal(
      s.units.some((u) => u.id === v.id),
      gold,
    );
    if (gold) {
      assert.equal(unit(s, v.id).hp, 50);
      assert.equal(availableGuardians(s, unit(s, v.id)).length, 2);
    }
    assert.ok(!unit(s, a.id).effects.some((e) => e.type === 'execute'));
  }

  for (const k of [7, 'u4', 'u9', 'u26'] as const) {
    let s = fixture();
    const v = add(s, 1, 2, 3, 6);
    addEffect(s, v, 'immune', 2, 0, 4);
    if (k === 7) {
      const u = add(s, k, 1, 3, 4);
      s = applyCommand(s, { type: 'skill', unitId: u.id, targetId: v.id, x: 4, y: 4 });
      assert.equal(unit(s, v.id).y, 6);
    } else if (k === 'u4') {
      const u = add(s, k, 1, 3, 4);
      s = strike(s, u, v);
      assert.equal(unit(s, v.id).hp, 50);
      assert.equal(unit(s, v.id).silenced, false);
    } else {
      const id = card(s, k);
      s = applyCommand(
        s,
        k === 'u9'
          ? { type: 'cast', cardId: id, mode: 'row', row: 6 }
          : { type: 'cast', cardId: id, targetId: v.id },
      );
      assert.equal(unit(s, v.id).hp, 50);
      assert.equal(
        unit(s, v.id).effects.some((e) => e.type === 'inner-fire'),
        false,
      );
    }
  }

  for (const lost of ['older', 'newer', 'neither'] as const) {
    const s = fixture(),
      recipient = add(s, 9, 2, 4, 6),
      older = add(s, 3, 2, 3, 6),
      newer = add(s, 3, 2, 5, 6);
    older.deployedAt = 1;
    newer.deployedAt = 3;
    recipient.hp = 20;
    const source = { kind: 'attack' as const, owner: 1 as const };
    damage(s, asTarget(recipient), 20, source, resolution());
    assert.equal(recipient.hp, 1);
    assert.deepEqual(recipient.guardSourceIds, [older.id]);
    assert.equal(s.events.find((e) => e.text === '名刀')?.actor?.id, older.id);
    if (lost !== 'neither') kill(s, lost === 'older' ? older : newer, source, resolution());
    assert.deepEqual(
      availableGuardians(s, recipient).map((u) => u.id),
      lost === 'newer' ? [] : [newer.id],
    );
    damage(s, asTarget(recipient), 20, source, resolution());
    assert.equal(s.units.includes(recipient), lost !== 'newer');
    if (lost !== 'newer') {
      assert.deepEqual(recipient.guardSourceIds, [older.id, newer.id]);
      damage(s, asTarget(recipient), 20, source, resolution());
      assert.ok(!s.units.includes(recipient));
    }
  }

  // 名刀实时沉默与离距检测、离场重进不补充、存档与旧档迁移
  const live = fixture(),
    recipient = add(live, 9, 2, 4, 6),
    src = add(live, 3, 2, 3, 6),
    otherGuard = add(live, 3, 2, 5, 6);
  recipient.hp = 10;
  damage(live, asTarget(recipient), 20, { kind: 'attack', owner: 1 }, resolution());
  assert.deepEqual(recipient.guardSourceIds, [src.id]);
  otherGuard.silenced = true;
  assert.equal(availableGuardians(live, recipient).length, 0);
  otherGuard.silenced = false;
  otherGuard.y = 13;
  assert.equal(availableGuardians(live, recipient).length, 0);
  otherGuard.y = 6;
  assert.deepEqual(
    availableGuardians(live, recipient).map((u) => u.id),
    [otherGuard.id],
  );
  src.y = 13;
  src.y = 6;
  assert.deepEqual(
    availableGuardians(live, recipient).map((u) => u.id),
    [otherGuard.id],
  );
  assert.match(unitStatus(live, recipient).find((r) => r.key === 'guards')!.detail, /已消耗.*可用/);

  const mig = fixture(),
    attacker = add(mig, 26, 1, 4, 4),
    victim = add(mig, 9, 2, 4, 6),
    gOld = add(mig, 3, 2, 3, 6),
    gNew = add(mig, 3, 2, 5, 6);
  victim.hp = 10;
  const history = dispatch(createSession(mig), {
    type: 'attack',
    unitId: attacker.id,
    targetId: victim.id,
  });
  const loaded = parseSession(JSON.stringify(history));
  assert.deepEqual(loaded.present, history.present);
  assert.deepEqual(redo(undo(loaded)).present, loaded.present);
  assert.deepEqual(
    availableGuardians(loaded.present, unit(loaded.present, victim.id)).map((u) => u.id),
    [gNew.id],
  );
  const legacy = structuredClone(history);
  delete legacy.record;
  delete legacy.humanAnchorCursor;
  delete unit(legacy.present, victim.id).guardSourceIds;
  const migrated = parseSession(JSON.stringify(legacy));
  assert.deepEqual(unit(migrated.present, victim.id).guardSourceIds, [gOld.id, gNew.id]);
  const fresh = add(migrated.present, 3, 2, 4, 7);
  assert.deepEqual(
    availableGuardians(migrated.present, unit(migrated.present, victim.id)).map((u) => u.id),
    [fresh.id],
  );
  unit(migrated.present, victim.id).guardSourceIds = [gOld.id, gOld.id];
  assert.equal(validState(migrated.present), false);
});

test('范围法术与范围技能：按格计伤、敌栈与地标、反伤归施法者基地、烈焰风暴与技能选顶层', () => {
  for (const [x, y, expected] of [
    [3, 5, 80],
    [2, 5, 40],
    [2, 4, 20],
  ]) {
    const s = fixture(),
      target = add(s, 5, 2, 3, 5);
    const n = applyCommand(s, { type: 'cast', cardId: card(s, 8), x, y });
    assert.equal(unit(n, target.id).hp, 111 - expected);
  }

  const stack = fixture(),
    a = add(stack, 'u25', 2, 3, 7),
    b = add(stack, 'u25', 2, 3, 7);
  a.group = b.group = 'enemy-stack';
  a.hp = a.maxHp = b.hp = b.maxHp = 50;
  const land = addUnit(stack, 's1', 2, { x: 3, y: 7 }),
    friend = add(stack, 1, 1, 4, 7);
  let n = applyCommand(stack, { type: 'cast', cardId: card(stack, 8), x: 3, y: 7 });
  assert.equal(unit(n, a.id).hp, 30);
  assert.equal(unit(n, b.id).hp, 30);
  assert.equal(n.landmarks!.find((u) => u.id === land.id)!.hp, land.hp - 20);
  assert.equal(unit(n, friend.id).hp, 50);
  n = applyCommand(n, { type: 'cast', cardId: card(n, 8), x: 5, y: 1 });
  assert.equal(n.bases[1], 300);

  const refl = fixture(),
    slayer = add(refl, 'slayer', 2, 3, 6),
    victim = add(refl, 1, 2, 4, 6);
  victim.hp = 20;
  const afterRefl = applyCommand(refl, { type: 'cast', cardId: card(refl, 8), x: 3, y: 6 });
  assert.equal(afterRefl.bases[1], 290);
  assert.equal(afterRefl.heads[1], 7);
  assert.ok(!afterRefl.units.some((u) => u.id === victim.id));
  assert.equal(unit(afterRefl, slayer.id).hp, slayer.hp - 20);

  const storm = fixture(),
    big = add(storm, 5, 2, 3, 6),
    ally = add(storm, 1, 1, 6, 6);
  let sAfter = applyCommand(storm, {
    type: 'cast',
    cardId: card(storm, 'u9'),
    row: 6,
    mode: 'row',
  });
  assert.equal(unit(sAfter, big.id).hp, 71);
  assert.equal(unit(sAfter, ally.id).hp, 50);
  sAfter = round(sAfter);
  assert.equal(unit(sAfter, big.id).hp, 31);
  assert.equal(unit(sAfter, ally.id).hp, 50);
  assert.equal(sAfter.hazards.length, 0);

  // 范围技能只命中克隆栈暴露的顶层，不击穿整栈
  for (const kind of [5, 'u6'] as const) {
    const sk = fixture(),
      u = add(sk, kind, 1, 3, 4),
      top = add(sk, 'u25', 2, 5, 5),
      under = add(sk, 'u25', 2, 5, 5);
    top.group = under.group = 'batch';
    u.charge = u.readyCharge = 1;
    u.chargeType = 'skill';
    const afterSk = applyCommand(sk, { type: 'skill', unitId: u.id, x: 5, y: 5 });
    assert.ok(!afterSk.units.some((v) => v.id === top.id));
    assert.ok(afterSk.units.some((v) => v.id === under.id));
    assert.equal(afterSk.heads[1], 6);
  }
});
