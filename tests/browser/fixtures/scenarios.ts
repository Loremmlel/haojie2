/** 仅浏览器验收使用的内存场景夹具；生产游戏不包含场景覆盖或作弊入口。 */
import assert from 'node:assert/strict';
import {
  applyCommand,
  createDemoGame,
  createGame,
  createSession,
  validState,
  type GameState,
  type Landmark,
  type Player,
  type Session,
} from '../../../src/engine';
import { addEffect, addUnit } from '../../../src/engine/core/state';
import { refreshDeployment } from '../../../src/engine/core/geometry';
import { captureClockFrame, demolish, installEquipment } from '../../../src/engine/setup/shrines';
import { imagined } from '../../../src/ai/observation';
import type { Observation } from '../../../src/ai/types';
import type { MatchSettings } from '../../../src/match/settings';
import endTurnPosition from '../../fixtures/ai/end-turn-20260915.json';
import { add, card, fixture, seedFor } from '../../helpers';

export type ScenarioMap = Record<string, Session>;

/** 统一经由 JSON 序列化返回，确保与磁盘导入的存档键结构完全一致且互不共享引用。 */
function freezeSession(session: Session): Session {
  return JSON.parse(JSON.stringify(session)) as Session;
}

function pack(
  name: string,
  state: GameState,
  match?: MatchSettings,
  validate = false,
  session?: Session,
): [string, Session] {
  if (validate) assert.ok(validState(state), `非法浏览器夹具: ${name}`);
  return [name, freezeSession(session ?? createSession(state, match))];
}

/** 游戏主流程、2.5 合成与反馈 3/4 浏览器验收场景。 */
export function gameplayScenarios(): ScenarioMap {
  const entries: [string, Session][] = [];
  const put = (
    name: string,
    state: GameState,
    validate = false,
    session?: Session,
    match?: MatchSettings,
  ) => entries.push(pack(name, state, match, validate, session));

  let s = createGame(7);
  s.heads[1] = 4;
  put('summon', s);

  s = fixture();
  add(s, 9, 1, 3, 4);
  add(s, 'grave', 2, 3, 6);
  add(s, 'grave', 2, 5, 4);
  put('archer', s);

  s = fixture();
  add(s, 'u6', 1, 4, 4);
  add(s, 26, 2, 4, 6);
  card(s, 'u5');
  put('staff', s);

  s = fixture();
  for (let i = 0; i < 3; i++) {
    const u = add(s, 'u25', 2, i < 2 ? 5 : 6, 7);
    u.group = 'test-batch';
  }
  card(s, 'u9');
  put('storm-clones', s);

  s = fixture();
  add(s, 'u19', 1, 3, 4);
  s.deaths.push({ id: 'fallen-killer', kind: 26, owner: 1, ply: 4, revived: false });
  put('revive', s);

  s = fixture();
  add(s, 'u14', 1, 3, 5);
  add(s, 'grave', 2, 5, 5);
  add(s, 1, 1, 2, 5).hp = 10;
  put('siphon', s);

  s = fixture();
  const runner = add(s, 'u12', 1, 3, 4);
  runner.charge = runner.readyCharge = 1;
  add(s, 'grave', 2, 3, 5);
  put('runner', s);

  s = fixture();
  const newborn = add(s, 9, 1, 3, 4);
  newborn.born = s.turns[1];
  newborn.deployedAt = s.ply;
  addEffect(s, newborn, 'execute', 1, 2, 2, undefined, undefined, true);
  add(s, 5, 2, 3, 6);
  card(s, 'u17');
  put('horn', s);

  s = fixture();
  add(s, 'u3', 2, 7, 10);
  add(s, 1, 1, 3, 4);
  card(s, 17);
  s.rng = seedFor(0, 1 / 3);
  put('counter', s);

  s = fixture();
  const mage = add(s, 'u6', 1, 3, 4);
  mage.charge = mage.readyCharge = 1;
  mage.chargeType = 'skill';
  add(s, 'grave', 2, 5, 5);
  add(s, 'grave', 2, 5, 6);
  put('cross', s);

  s = fixture();
  for (let i = 0; i < 3; i++) card(s, 'u28');
  s.phase = 'synthesis';
  s.summonSlots = 2;
  put('craft', s);

  s = fixture();
  add(s, 9, 1, 5, 10);
  s.bases[2] = 10;
  put('victory', s);

  s = fixture();
  s.phase = 'summon';
  s.summonSlots = 1;
  add(s, 'u13', 1, 3, 4);
  add(s, 'u13', 1, 4, 4);
  card(s, 1);
  put('reroll', s);

  s = fixture();
  for (let i = 0; i < 2; i++) {
    const u = add(s, 'u25', 1, 3, 4);
    u.group = 'own-batch';
  }
  put('clone-control', s);

  s = fixture();
  add(s, 3, 1, 3, 4);
  put('guardian', s);

  s = fixture();
  add(s, 26, 1, 4, 4);
  add(s, 24, 2, 4, 6);
  put('feedback-paths', s);

  s = fixture();
  add(s, 'u20', 1, 4, 4);
  add(s, 'grave', 2, 4, 6);
  put('feedback-knockback', s);

  s = fixture();
  add(s, 14, 1, 3, 4);
  add(s, 14, 1, 4, 4);
  put('feedback-sacrifice', s);

  s = fixture();
  const accumulator = add(s, 15, 1, 3, 4);
  accumulator.charge = accumulator.readyCharge = 4;
  add(s, 'grave', 2, 3, 6);
  put('feedback-charge', s);

  s = fixture();
  s.phase = 'summon';
  card(s, 'u13');
  put('reroll-self', s);
  s.turns[1] = 6;
  put('reroll-self-expired', s);

  s = fixture();
  const statusMage = add(s, 'u6', 1, 4, 4);
  statusMage.offset = 2;
  statusMage.equipment = ['u5'];
  addEffect(s, statusMage, 'execute', 1, 2, 2, undefined, undefined, true);
  addEffect(s, statusMage, 'attack', 1, 0, 2, 10);
  const olderGuard = add(s, 3, 1, 3, 4);
  add(s, 3, 1, 5, 4);
  statusMage.guardUsed = true;
  statusMage.guardSourceIds = [olderGuard.id];
  add(s, 'u15', 1, 4, 5);
  put('unit-status', s);

  s = fixture();
  for (let i = 0; i < 4; i++) add(s, 'u21', 1, 2 + i, 3);
  for (let i = 0; i < 3; i++) add(s, 'u3', 1, 2 + i, 5);
  add(s, 26, 1, 7, 3).hp = 1;
  s.phase = 'synthesis';
  s.summonSlots = 2;
  put('synthesis', s);

  s = fixture();
  const formless = add(s, 'formless', 1, 3, 4);
  formless.charge = formless.readyCharge = 1;
  formless.chargeType = 'attack';
  add(s, 'grave', 2, 3, 10);
  put('formless', s);

  s = fixture();
  const city = add(s, 'citadel', 1, 3, 4);
  s.pending = [{ kind: 'hut-spawn', owner: 1, source: structuredClone(city), amount: 0 }];
  put('citadel-spawn', s);

  // 反馈 3：巨大化、大体型步进、穿透路径、奶妈自疗与人机回合打断。
  {
    const g = fixture();
    add(g, 'u7', 1, 2, 3);
    add(g, 1, 2, 6, 7);
    put('giant', g, true);
    const interruptState = structuredClone(g);
    interruptState.active = 2;
    const session = createSession(interruptState, { mode: 'ai', human: 1, difficulty: 'easy' });
    // 真实悔棋边界暂停自动行动，直到新的玩家命令清空重做历史。
    session.future = [structuredClone(interruptState)];
    put('interrupt', interruptState, true, session);
  }
  {
    const l = fixture();
    add(l, 'u4', 1, 3, 5).size = 2;
    put('large', l, true);
  }
  {
    const h = fixture();
    const carrier = add(h, 26, 1, 2, 5);
    installEquipment(carrier, 'u28');
    add(h, 1, 2, 3, 5);
    add(h, 1, 2, 4, 6);
    add(h, 1, 2, 5, 6);
    add(h, 1, 1, 3, 6);
    put('heart', h, true);
  }
  {
    const healer = fixture();
    add(healer, 2, 1, 3, 5).hp = 5;
    put('healer', healer, true);
  }

  // 反馈 4：大炮献祭直击基地、实时部署行、中立墓地、钩子拒中转与正负攻/冰冻反制状态。
  for (const owner of [1, 2] as const) {
    const c = fixture();
    c.active = owner;
    const y = owner === 1 ? 10 : 4;
    add(c, 14, owner, 5, y);
    add(c, 1, owner, 4, y);
    put(`cannon-${owner}`, c, true);
  }
  for (const advantage of [false, true]) {
    const row = fixture();
    add(row, 9, 1, 1, 9);
    add(row, 9, advantage ? 1 : 2, 3, 9);
    refreshDeployment(row, 1);
    card(row, 9);
    put(advantage ? 'row-two-zero' : 'row-one-one', row, true);
  }
  {
    const live = fixture();
    add(live, 9, 1, 1, 9);
    add(live, 9, 1, 3, 8);
    card(live, 9);
    put('live-deployment', live, true);
  }
  {
    const grave = fixture();
    add(grave, 'grave', 1, 3, 5);
    add(grave, 1, 1, 5, 5);
    add(grave, 1, 1, 7, 5);
    card(grave, 25);
    put('neutral-grave', grave, true);
  }
  {
    const hook = fixture();
    add(hook, 7, 1, 3, 4);
    add(hook, 5, 2, 3, 6);
    put('hook', hook, true);
  }
  {
    const cs = fixture();
    const arch = add(cs, 'archmage', 1, 3, 4);
    addEffect(cs, arch, 'freeze', 2, 0, 4);
    addEffect(cs, arch, 'attack', 2, 0, 2, -15);
    addEffect(cs, arch, 'attack', 1, 0, 2, 10);
    put('counter-status', cs, true);
  }

  return Object.fromEntries(entries);
}

/** 本地人机、工作台布局与节奏验收场景。 */
export function aiScenarios(): ScenarioMap {
  const hard: MatchSettings = { mode: 'ai', human: 2, difficulty: 'hard' };
  const entries: [string, Session][] = [];
  const put = (name: string, state: GameState, match: MatchSettings) =>
    entries.push(pack(name, state, match));

  put('thinking', createDemoGame(), hard);

  const response = fixture();
  response.heads = { 1: 0, 2: 0 };
  add(response, 9, 2, 5, 4);
  add(response, 1, 1, 2, 3);
  put('response', response, { mode: 'ai', human: 1, difficulty: 'medium' });

  const reaction = fixture();
  const healer = add(reaction, 2, 2, 3, 5);
  reaction.units = [];
  add(reaction, 1, 1, 3, 4);
  reaction.pending.push({ kind: 'death-shot', owner: 2, source: healer, amount: 20 });
  put('human-reaction', reaction, hard);

  // 可预测的重复攻击序列，用于观察公开棋盘节奏和取消行为。
  const paced = fixture();
  paced.heads = { 1: 0, 2: 0 };
  const archer = add(paced, 23, 1, 4, 7);
  archer.born = 1; // 与部署疲劳无关，这是其能攻击六次的实际行动回合。
  const barricade = add(paced, 'wall', 2, 4, 8);
  barricade.hp = barricade.maxHp = 70;
  paced.log = ['5 · 独行侠准备攻击路障'];
  put('pacing', paced, { mode: 'ai', human: 2, difficulty: 'medium' });

  // 按录像将 c424 部署到 (5,12)，从这个分支验证结束回合前的剩余攻击。
  const afterDeploy = applyCommand(imagined(endTurnPosition as Observation), {
    type: 'deploy',
    cardId: 'c424',
    charge: false,
    x: 5,
    y: 12,
  });
  put('end-turn-value', afterDeploy, { mode: 'ai', human: 1, difficulty: 'hard' });

  const fusion = fixture();
  fusion.phase = 'synthesis';
  fusion.summonSlots = 2;
  for (let i = 0; i < 3; i++) {
    const hut = add(fusion, 'u22', 1, 2 + i, 3);
    hut.hp = 1;
    hut.maxHp = 5;
  }
  put('synthesis', fusion, hard);

  return Object.fromEntries(entries);
}

/** 3.0 神龛模式浏览器验收场景。 */
export function shrineScenarios(): ScenarioMap {
  const match: MatchSettings = { mode: 'local', human: 1, difficulty: 'easy', rules: 'shrine' };
  const entries: [string, Session][] = [];
  function base() {
    let s = createGame(90, 'shrine');
    for (const p of [1, 2] as Player[])
      s = applyCommand(s, { type: 'choose-shrine', player: p, shrineKind: p === 1 ? 's8' : 's13' });
    s = applyCommand(applyCommand(s, { type: 'finish-shrine-setup' }), {
      type: 'finish-shrine-setup',
    });
    return Object.assign(s, fixture());
  }
  const put = (name: string, state: GameState) => entries.push(pack(name, state, match, true));

  let s = base();
  card(s, 's8');
  put('flag-card', s);

  s = base();
  addUnit(s, 's8', 1, { x: 5, y: 7 });
  add(s, 1, 1, 5, 7);
  put('flag-stack', s);

  s = base();
  demolish(s, addUnit(s, 's8', 1, { x: 5, y: 7 }) as Landmark);
  put('dormant', s);

  s = base();
  addUnit(s, 's1', 1, { x: 3, y: 6 });
  card(s, 1);
  put('charge', s);

  s = base();
  s.auras = { 1: [{ kind: 's13' }], 2: [] };
  s.phase = 'summon';
  s.summonSlots = 2;
  s.regularSummons = 2;
  put('offer', s);

  s = base();
  [2, 3, 4].forEach((x) => add(s, 'u13', 1, x, 3));
  s.phase = 'synthesis';
  s.summonSlots = 2;
  s.regularSummons = 2;
  put('synthesis', s);

  s = base();
  s.auras = { 1: [{ kind: 's10' }], 2: [] };
  const clock = add(s, 'u6', 1, 3, 4);
  captureClockFrame(s);
  s.ply += 2;
  s.turns[1]++;
  captureClockFrame(s);
  clock.hp = 5;
  clock.onceUsed = true;
  clock.operations = 1;
  clock.x = 4;
  put('clock', s);

  s = base();
  s.auras = { 1: [{ kind: 's9', parity: 'odd' }], 2: [] };
  add(s, 9, 1, 3, 4).hp = 12;
  add(s, 1, 2, 3, 5);
  put('jade', s);

  s = base();
  add(s, 's4', 1, 3, 4);
  add(s, 1, 1, 3, 5).hp = 10;
  put('heal', s);

  s = base();
  card(s, 's2');
  add(s, 1, 1, 3, 4);
  put('weapon', s);

  s = base();
  addUnit(s, 's1', 2, { x: 3, y: 6 });
  add(s, 1, 2, 3, 6);
  add(s, 9, 1, 3, 4);
  card(s, 8);
  put('layer', s);

  s = base();
  addUnit(s, 's8', 2, { x: 4, y: 7 });
  add(s, 1, 1, 4, 7);
  const converter = add(s, 16, 1, 3, 7);
  const attacker = add(s, 1, 1, 2, 7);
  put(
    'layer-reflect',
    applyCommand(s, { type: 'attack', unitId: attacker.id, targetId: converter.id }),
  );

  s = base();
  const top = add(s, 'u25', 1, 4, 5),
    lower = add(s, 'u25', 1, 4, 5);
  top.group = lower.group = 'stack';
  lower.hp = 1;
  add(s, 'u14', 1, 5, 5);
  card(s, 17);
  put('friendly-stack', s);

  return Object.fromEntries(entries);
}
