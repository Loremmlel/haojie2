import { CATALOG } from '../../../../src/engine/catalog';
import { ALL_CELLS } from '../../../../src/engine/core/geometry';
import { applyCommand } from '../../../../src/engine/commands/game';
import { add, card, fixture } from '../../../../tests/helpers';
import type { Command, GameState, Unit } from '../../../../src/engine/types';

export interface Job {
  state: GameState;
  probes: Command[];
  command?: Command;
}
export function moveProbes(unitId: string): Command[] {
  return [
    ...ALL_CELLS.map((p): Command => ({ type: 'move', unitId, ...p })),
    { type: 'move', unitId, x: 0, y: 7 },
    { type: 'move', unitId, x: 4.5, y: 7 },
    { type: 'move', unitId },
    { type: 'move', unitId: 'missing', x: 4, y: 7 },
    { type: 'finish-mode', unitId },
  ];
}

/** 专项只构造规则边界，不存逐步快照；每个落点都交给正式 TS 入口作参照。 */
export function fixtures(): { name: string; job: Job }[] {
  const cases: { name: string; job: Job }[] = [];
  const push = (name: string, state: GameState, u: Unit) =>
    cases.push({ name, job: { state, probes: moveProbes(u.id) } });
  for (const owner of [1, 2] as const) {
    const state = fixture(),
      land = add(state, 's1', 2, 4, 6);
    state.landmarks = [land];
    state.units = [];
    const runner = add(state, 'u12p', owner, 4, 6);
    runner.mode = 'move';
    runner.moves = 4;
    cases.push({
      name: `rush-end-landmark-${owner}`,
      job: {
        state,
        probes: [
          { type: 'end' },
          { type: 'finish-mode', unitId: runner.id },
          { type: 'move', unitId: runner.id, x: 4, y: 5 },
        ],
      },
    });
  }
  for (const lethal of [true, false]) {
    const s = fixture(),
      u = add(s, 'u12', 1, 6, 5);
    u.mode = 'move';
    u.moves = 1;
    u.equipment = ['u16'];
    const victim = add(s, lethal ? 2 : 1, 2, 7, 5);
    if (lethal) victim.hp = 10;
    const step: Command = { type: 'move', unitId: u.id, x: 7, y: 5 };
    const name = lethal ? 'rush-boots-clear' : 'rush-boots-occupied';
    cases.push({ name, job: { state: s, probes: [step] } });
    cases.push({
      name: name + '-bounce',
      job: {
        state: applyCommand(s, step),
        probes: [{ type: 'react', x: 7, y: 6 }],
      },
    });
  }
  for (const moves of [1, 2]) {
    const s = fixture(),
      u = add(s, 'u12p', 1, 4, 6),
      target = add(s, '17p', 2, 4, 7);
    u.mode = 'move';
    u.moves = moves;
    target.hp = 30;
    push(`rush-random-immunity-${moves}`, s, u);
  }
  for (const kind of ['citadel', 'u22'] as const) {
    const state = fixture(),
      hut = add(state, kind, 1, 4, 6),
      a = add(state, 1, 1, 3, 6),
      b = add(state, 1, 1, 4, 7);
    hut.hp = hut.maxHp = 10;
    const live = applyCommand(state, {
      type: 'cast',
      cardId: card(state, 25),
      mode: 'double',
      sacrificeIds: [a.id, b.id],
    });
    // 双祭入队两次，首次召唤耗尽来源，余下反应无需选择坐标。
    const probes: Command[] = [{ type: 'react', x: 5, y: 7 }, { type: 'react' }];
    const stale = applyCommand(live, probes[0]);
    cases.push({ name: `hut-queue-live-${kind}`, job: { state: live, probes } });
    cases.push({ name: `hut-queue-stale-${kind}`, job: { state: stale, probes } });
  }
  for (const variant of ['open', 'guarded', 'queued']) {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    add(state, 12, 2, 4, 6);
    add(state, 'u22', 2, 5, 6);
    add(state, 24, 1, 3, 6);
    add(state, 24, 1, 4, 5);
    // 名刀能保护出口上的新随从，够不到留下墓地的跑得快。
    if (variant !== 'open') add(state, 3, 2, 4, 13);
    if (variant === 'queued') add(state, 'u22', 2, 6, 6);
    for (let y = 9; y >= 6; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    cases.push({
      name: `rush-hut-${variant}`,
      job: { state, probes: [{ type: 'react', x: 4, y: 7 }, { type: 'react' }] },
    });
  }
  for (const guarded of [false, true]) {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    add(state, 12, 2, 4, 6);
    add(state, 'citadel', 2, 5, 6);
    if (guarded) add(state, 3, 2, 4, 13);
    // 王城只够到一个空格 (4,7)，恰是第四次冲撞后唯一能回去的位置。
    for (const [x, y] of [
      [5, 7],
      [4, 8],
      [4, 9],
    ])
      add(state, 24, 2, x, y);
    for (const [x, y] of [
      [3, 6],
      [4, 5],
      [5, 5],
      [6, 6],
      [6, 7],
      [5, 8],
      [3, 7],
      [3, 8],
    ])
      add(state, 24, 1, x, y);
    for (let y = 9; y >= 7; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    cases.push({
      name: `rush-into-city-${guarded ? 'guarded' : 'open'}`,
      job: { state, probes: [{ type: 'move', unitId: runner.id, x: 4, y: 6 }] },
    });
  }
  for (const variant of ['blocked', 'rescue', 'immune', 'terminal']) {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    const loner = add(state, 23, 1, 3, variant === 'immune' ? 5 : 6);
    if (variant === 'rescue') loner.hp = 20;
    if (variant === 'immune') add(state, '17p', 1, 4, 7).hp = 20;
    if (variant === 'terminal') state.bases[1] = 20;
    add(state, 2, 2, 4, 6);
    add(state, 'citadel', 2, 6, 6);
    add(state, 3, 2, 5, 12);
    // 独行侠禁区内撞死奶妈。若先用名刀保护的随从堵住 (5,6)，只剩死亡射击能解围。
    for (let y = 9; y >= 6; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    const probes: Command[] = [
      { type: 'react', x: 5, y: 6 },
      { type: 'react', x: 6, y: 7 },
    ];
    cases.push({ name: `rush-before-shot-${variant}`, job: { state, probes } });
    if (variant === 'rescue' || variant === 'terminal') {
      const targetId = variant === 'rescue' ? loner.id : 'base-1';
      cases.push({
        name: `rush-shot-${variant}`,
        job: {
          state: applyCommand(state, probes[0]),
          probes: [{ type: 'react', targetId }, { type: 'react' }],
        },
      });
    }
  }
  {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    add(state, 23, 2, 5, 6);
    const blocker = add(state, 24, 2, 3, 6);
    const hook = add(state, 'formless', 1, 6, 6);
    hook.charge = hook.readyCharge = 1;
    hook.chargeType = 'attack';
    hook.equipment = ['u28'];
    hook.hp = hook.maxHp = 45;
    hook.effects.push({
      type: 'convert',
      owner: 1,
      from: state.ply,
      until: state.ply + 1,
      global: true,
    });
    for (let y = 9; y >= 6; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    // 穿透首击策反独行侠，第二击的牵引可移走唯一出口上的厚脸皮。
    state = applyCommand(state, { type: 'attack', unitId: hook.id, targetId: blocker.id });
    cases.push({
      name: 'rush-pull-rescue',
      job: { state, probes: [{ type: 'react', mode: 'pull' }, { type: 'react' }] },
    });
  }
  {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 8, 6);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    add(state, 23, 1, 3, 5);
    const healer = add(state, 2, 2, 4, 6);
    healer.equipment = ['u28'];
    healer.maxHp = 35;
    // 纵向七次免疫判定都不影响横向空位 (5,6)。
    for (let y = 7; y < 13; y++) add(state, '17p', 1, 4, y);
    const last = add(state, '17p', 1, 4, 13);
    for (let x = 7; x >= 4; x--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x, y: 6 });
    cases.push({
      name: 'rush-unrelated-shot',
      job: { state, probes: [{ type: 'react', targetId: last.id }] },
    });
  }
  for (const variant of ['pair', 'sacrifice']) {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    add(state, 12, 2, 4, 6);
    const city = add(state, 'citadel', 2, 5, 6);
    if (variant === 'sacrifice') city.hp = city.maxHp = 10;
    add(state, 'citadel', 2, 4, 9);
    add(state, 24, 1, 3, 6);
    add(state, 24, 1, 4, 5);
    // 首座选 (5,7) 后，次座的第一个落点 (4,7) 恰好堵门，后面还有可行落点。
    add(state, 24, 1, 2, 7);
    add(state, 24, 1, 3, 7);
    add(state, 3, 2, 4, 13);
    for (let y = 9; y >= 6; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    cases.push({
      name: `rush-city-${variant}`,
      job: {
        state,
        probes: [
          { type: 'react', x: 4, y: 7 },
          { type: 'react', x: 5, y: 7 },
        ],
      },
    });
  }
  for (const variant of [
    'open',
    'blocked',
    'death-shot',
    'immunity',
    'dash-open',
    'dash-blocked',
    'dash-lethal',
    'heal',
    'reforge',
  ]) {
    let state = fixture();
    const runner = add(state, 'u12p', 1, 4, 10);
    runner.charge = runner.readyCharge = 1;
    runner.chargeType = 'move';
    const loner = add(state, 23, 2, 5, 6);
    const shot = variant === 'death-shot',
      dash = variant.startsWith('dash-'),
      counter = variant === 'heal' || variant === 'reforge';
    const source = add(state, shot ? 2 : dash ? 21 : counter ? 'u18' : 26, 1, 5, 5);
    source.effects.push({
      type: 'convert',
      owner: 1,
      from: state.ply,
      until: state.ply + 1,
      global: true,
    });
    if (dash) {
      source.charge = source.readyCharge = 2;
      if (variant !== 'dash-lethal') {
        loner.equipment = ['u28'];
        loner.hp = loner.maxHp = 35;
      }
    }
    const healer = counter && add(state, variant === 'heal' ? 2 : 'u21', 1, 6, 5);
    if (counter) {
      // 治疗回满引爆投石标记，厚脸皮之王反击时穿过独行侠。
      const catapult = add(state, 10, 2, 6, 8);
      source.equipment = ['u28'];
      source.maxHp = 55;
      source.operations = 1;
      source.effects.push({
        type: 'mark',
        owner: 2,
        sourceId: catapult.id,
        from: state.ply - 1,
        until: state.ply + 1,
        global: true,
      });
    }
    if (variant === 'immunity') add(state, '17p', 2, 3, 6).hp = 30;
    else if (!variant.endsWith('open')) add(state, 24, 1, 3, 6);
    for (let y = 9; y >= 6; y--)
      state = applyCommand(state, { type: 'move', unitId: runner.id, x: 4, y });
    if (shot) {
      const other = add(state, 1, 1, 6, 4);
      state = applyCommand(state, {
        type: 'cast',
        cardId: card(state, 25),
        mode: 'double',
        sacrificeIds: [source.id, other.id],
      });
    }
    const probes: Command[] = [];
    if (shot) probes.push({ type: 'react', targetId: loner.id });
    else if (dash)
      probes.push({ type: 'skill', unitId: source.id, x: 6, y: 5, targetId: loner.id });
    else if (healer && variant === 'reforge') {
      const other = add(state, 1, 1, 7, 4);
      const cardId = card(state, 25);
      for (const sacrificeIds of [
        [healer.id, other.id],
        [other.id, healer.id],
        [source.id, healer.id],
      ])
        probes.push({ type: 'cast', cardId, mode: 'double', sacrificeIds });
    } else if (healer) probes.push({ type: 'attack', unitId: healer.id, targetId: source.id });
    else probes.push({ type: 'attack', unitId: source.id, targetId: loner.id });
    cases.push({ name: `rush-convert-${variant}`, job: { state, probes } });
    if (variant === 'heal') {
      const enchanted = structuredClone(state);
      for (let x = 1; x <= 7; x++) add(enchanted, 'u3', 2, x, 2);
      const command: Command = { type: 'cast', cardId: card(enchanted, 17), targetId: source.id };
      cases.push({ name: 'rush-safe-enchantment', job: { state: enchanted, probes: [command] } });
    }
  }
  for (const d of CATALOG.filter(
    (d) => d.spell === undefined && d.weapon === undefined && !d.aura,
  )) {
    const s = fixture(),
      u = add(s, d.id, 1, 4, 6);
    if (d.landmark) {
      s.units = [];
      s.landmarks = [u];
    }
    u.readyCharge = u.charge = 2;
    u.equipment = ['u16'];
    push(`catalog-${d.id}`, s, u);
  }
  for (const name of [
    'enemy',
    'freeze-local',
    'freeze-global',
    'expired-freeze',
    'stun',
    'sleep',
    'extra',
    'used',
    'other-mode',
    'silenced',
    'inherited',
    'giant',
    'giant-continuing',
    'clone',
    'loner',
    'landmark',
    'banner',
    'legacy-guard',
    'pending',
    'synthesis',
    'transit',
    'siphon',
    'finish-attack',
    'finish-bonus',
  ]) {
    const s = fixture(),
      u = add(
        s,
        name === 'clone'
          ? 'u25'
          : name === 'giant-continuing'
            ? 3
            : name === 'inherited'
              ? 'formless'
              : 12,
        1,
        4,
        6,
      );
    add(s, 1, 2, 4, 7);
    if (name === 'enemy') u.owner = 2;
    if (['freeze-local', 'freeze-global', 'expired-freeze', 'stun'].includes(name)) {
      u.offset = 2;
      u.effects = [
        {
          type: name === 'stun' ? 'stun' : 'freeze',
          from: 5,
          until: name === 'expired-freeze' ? 7 : 8,
          owner: 2,
          global: name === 'freeze-global',
        },
      ];
    }
    if (name === 'sleep') u.born = 3;
    if (name === 'extra') {
      u.extraOperations = 1;
      u.operations = 1;
    }
    if (name === 'used') u.operations = 1;
    if (name === 'other-mode') u.mode = 'attack';
    if (name === 'silenced') {
      u.traits = [23, 'u12'];
      u.silenced = true;
    }
    if (name === 'inherited') {
      u.traits = [3, 13];
      u.abilityCharges = {
        3: { charge: 2, readyCharge: 1, chargeType: 'move', lastCharge: 3 },
      };
    }
    if (name === 'giant' || name === 'giant-continuing') {
      u.size = 2;
      s.units.pop();
    }
    if (name === 'giant-continuing') {
      u.mode = 'move';
      u.moves = 2;
      u.charge = u.readyCharge = 0;
    }
    if (name === 'clone') add(s, 'u25', 1, 3, 6);
    if (name === 'loner') add(s, 23, 1, 2, 6);
    if (name === 'landmark' || name === 'banner') {
      const l = add(s, name === 'banner' ? 's8' : 's1', 1, 4, 7);
      s.units.pop();
      s.landmarks = [l];
      u.bannerHp = name === 'banner' ? 0 : 10;
      u.overMaxFromBanner = true;
    }
    if (name === 'legacy-guard') {
      u.guardUsed = true;
      add(s, 3, 1, 2, 6);
    }
    if (name === 'pending')
      s.pending.push({
        kind: 'death-shot',
        source: structuredClone(u),
        owner: 1,
        amount: 0,
      });
    if (name === 'synthesis') s.phase = 'synthesis';
    if (name === 'transit') {
      const runner = add(s, 'u12p', 1, 4, 7);
      runner.mode = 'move';
      runner.moves = 2;
    }
    if (name === 'siphon')
      s.siphons = [
        {
          id: 'link',
          sourceId: u.id,
          owner: 1,
          fromId: 'base-1',
          toId: 'base-2',
        },
      ];
    if (name.startsWith('finish')) {
      u.mode = 'attack';
      u.shots = 1;
      u.bonusSequence = name === 'finish-bonus';
    }
    push(name, s, u);
  }
  return cases;
}
