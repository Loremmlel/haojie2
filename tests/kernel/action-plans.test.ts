import test from 'node:test';
import assert from 'node:assert/strict';
import { CATALOG, cardActions, canDeployKind, parseCommand, unitActions } from '../../src/engine';
import { commandKinds } from '../../src/engine/commands/timing';
import { call } from '../../src/engine/wasm';
import { inspectCommand } from '../../src/engine';
import { add, card, fixture } from '../helpers';

test('命令类型与协议共源，时序按优先级判定且每项例外只放行本项', () => {
  assert.equal(new Set(commandKinds).size, commandKinds.length);
  for (const type of commandKinds) assert.deepEqual(parseCommand({ type }), { type });
  assert.deepEqual(call('commands'), commandKinds);
  const s = fixture();
  s.pending.push({ kind: 'death-shot', source: add(s, 2, 1, 4, 4), owner: 1, amount: 20 });
  s.summonSlots = -1;
  assert.deepEqual(inspectCommand(s, { type: 'end' }), {
    status: 'invalid',
    message: '请先处理当前待结算效果。',
  });
  assert.notEqual(inspectCommand(s, { type: 'react' }).status, 'invalid');
  s.summonOffer = { owner: 1, groups: [], count: 2 };
  assert.deepEqual(inspectCommand(s, { type: 'react' }), {
    status: 'invalid',
    message: '请先从候选召唤中选出两个结果。',
  });
});

test('共享动作定义只携带静态规则，返回的每份命令、路径和点选步骤独立', () => {
  const s = fixture();
  const u = add(s, 'u21', 1, 4, 5);
  u.equipment = ['u28'];
  u.traits = [14, 'u14', 'u7'];
  const first = unitActions(s, u);
  const expected = structuredClone(first);
  const attacks = first.filter((a) => a.command.type === 'attack');
  assert.deepEqual(
    attacks.map((a) => a.id),
    ['attack', 'heal', 'self-heal', 'attack-path'],
  );
  assert.deepEqual(attacks[2].command, {
    type: 'attack',
    unitId: u.id,
    mode: 'heal',
    targetId: u.id,
  });
  assert.equal(attacks[3].command.path?.length, 0);
  assert.deepEqual(
    first.filter((a) => a.command.ability !== undefined).map((a) => a.id),
    ['sacrifice-summon:14', 'sacrifice:14', 'siphon:u14', 'charge-move:u7', 'giant:u7'],
  );
  const siphon = first.find((a) => a.command.ability === 'u14')!;
  assert.deepEqual(
    siphon.steps.map((x) => x.field),
    ['targetId', 'secondId'],
  );
  assert.equal(first.find((a) => a.id === 'giant:u7')?.free, true);
  attacks[3].command.path!.push({ x: 4, y: 5 });
  siphon.steps[0].field = 'secondId';
  siphon.command.unitId = 'other';
  assert.deepEqual(unitActions(s, u), expected);
});

test('全图鉴手牌、本体和继承意图可通过外部命令协议，不夹带编译字段', () => {
  for (const d of CATALOG) {
    const s = fixture();
    card(s, d.id);
    const options = cardActions(s, s.hands[s.active].at(-1)!);
    if (canDeployKind(d.id)) {
      const u = add(s, d.id, 1, 4, 5);
      const heir = add(s, 's5', 1, 4, 6);
      heir.traits = [d.id];
      options.push(...unitActions(s, u), ...unitActions(s, heir));
    }
    for (const a of options) assert.deepEqual(parseCommand(a.command), a.command, a.id);
  }
});
