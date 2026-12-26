import { CATALOG } from '../../../../src/engine/catalog';
import { ALL_CELLS } from '../../../../src/engine/core/geometry';
import { createGame, applyCommand } from '../../../../src/engine/commands/game';
import { SYNTHESIS_RECIPES } from '../../../../src/engine/setup/synthesis';
import { captureClockFrame } from '../../../../src/engine/commands/shrine-effects';
import { add, card, fixture } from '../../../../tests/helpers';
import type { Command, GameState, Kind } from '../../../../src/engine/types';
import type { Job } from './movement';

/** 比较真实入口的可观察结果，覆盖历史随机采样很少触及的时钟、继承、暗选与延迟结算。 */
export function completeFixtures(): { name: string; job: Job }[] {
  const cases: { name: string; job: Job }[] = [];
  const push = (name: string, state: GameState, probes: Command[]) =>
    cases.push({ name: `complete-${name}`, job: { state, probes } });
  {
    const s = fixture();
    s.ply = 7;
    s.turns = { 1: 4, 2: 3 };
    const mage = add(s, 'u19', 1, 4, 6);
    mage.offset = 2;
    s.deaths = [
      { id: 'old', kind: 1, owner: 1, ply: 2, revived: false },
      { id: 'edge', kind: 1, owner: 1, ply: 3, revived: false },
      { id: 'other', kind: 1, owner: 2, ply: 4, revived: false },
      { id: 'used', kind: 1, owner: 1, ply: 5, revived: true },
      { id: 'recent', kind: 1, owner: 1, ply: 6, revived: false },
      { id: 'current', kind: 1, owner: 1, ply: 7, revived: false },
    ];
    push(
      'revival-window',
      s,
      s.deaths.map(({ id }) => ({
        type: 'skill',
        unitId: mage.id,
        deathId: id,
        x: 4,
        y: 7,
      })),
    );
  }
  for (const k of [5, 6, 7, 14, 19, 21, 'u6', 'u7', 'u14', 'u19', 'u21', 'u23', 'u24'] as Kind[]) {
    for (const mode of ['native', 'inherited', 'frozen', 'protected', 'last-life']) {
      const s = fixture(),
        u = add(s, mode === 'inherited' ? 's5' : k, 1, 4, 6);
      if (mode === 'inherited') {
        u.traits = [k];
        u.abilityCharges = {
          [k]: {
            charge: 2,
            readyCharge: 2,
            chargeType: 'skill' as const,
            lastCharge: -1,
          },
        };
      }
      u.charge = u.readyCharge = 2;
      u.chargeType = 'skill';
      u.hookReadyAt = s.ply;
      u.hookExpiresAt = s.ply + 2;
      if (mode === 'frozen') u.effects.push({ type: 'freeze', owner: 2, from: 0, until: 20 });
      if (mode === 'last-life') u.hp = u.maxHp = 5;
      const v = add(s, 14, 1, 5, 6),
        enemy = add(s, 26, 2, 4, 8);
      enemy.hp = enemy.maxHp = 100;
      if (mode === 'protected') add(s, 'u15', 2, 5, 8);
      s.deaths.push({
        id: 'dead-fixture',
        kind: 'u25',
        owner: 1,
        ply: s.ply - 2,
        revived: false,
      });
      const base: Command = {
        type: 'skill',
        unitId: u.id,
        ability: k,
        targetId: enemy.id,
        x: 4,
        y: 7,
        column: 4,
        secondId: v.id,
        deathId: 'dead-fixture',
      };
      push(`skill-${k}-${mode}`, s, [
        ...[u.id, v.id, enemy.id, 'base-2', 'missing'].map((targetId) => ({
          ...base,
          targetId,
        })),
        ...ALL_CELLS.map((p) => ({ ...base, ...p })),
        { ...base, targetId: v.id, mode: 'summon' },
        { ...base, x: undefined, y: undefined },
      ]);
    }
  }
  for (const kind of [10, 's7', 's5'] as const) {
    const s = fixture(),
      healer = add(s, 'u21', 1, 4, 6),
      ally = add(s, kind, 1, 4, 7),
      enemy = add(s, 26, 2, 4, 8);
    if (kind === 's5') ally.traits = [10];
    ally.effects.push({
      type: 'attack',
      owner: 1,
      sourceId: healer.id,
      from: s.ply,
      until: s.ply + 2,
      amount: 10,
    });
    push(`ineffective-buff-${kind}`, s, [
      { type: 'skill', unitId: healer.id, targetId: ally.id },
      { type: 'attack', unitId: ally.id, targetId: enemy.id },
    ]);
  }
  for (const side of [1, 2] as const) {
    const s = fixture(),
      y = side === 1 ? 3 : 11,
      mage = add(s, 'u14', 1, 5, y),
      ally = add(s, 26, 1, 4, y);
    ally.hp = 5;
    s.bases[side] = 20;
    const base = `base-${side}`;
    push(`siphon-base-${side}`, s, [
      { type: 'skill', unitId: mage.id, targetId: base, secondId: ally.id },
      { type: 'skill', unitId: mage.id, targetId: ally.id, secondId: base },
    ]);
  }
  for (const mode of ['last', 'survives', 'silenced', 'inherited'] as const) {
    const s = fixture(),
      mage = add(s, mode === 'inherited' ? 4 : 'u14', 1, 4, 5),
      ally = add(s, 1, 1, 3, 5),
      enemy = add(s, 26, 2, 4, 6),
      tower = add(s, mode === 'inherited' ? 4 : 'u15', 2, 5, 6);
    if (mode === 'inherited') mage.traits = ['u14'];
    tower.hp = tower.maxHp = mode === 'survives' ? 16 : 15;
    tower.traits = mode === 'inherited' ? ['u15', 20] : [20];
    tower.silenced = mode === 'silenced';
    const cast = { type: 'skill', unitId: mage.id, ability: 'u14' } as const;
    push(`siphon-ward-${mode}`, s, [
      { ...cast, targetId: ally.id, secondId: enemy.id },
      { ...cast, targetId: enemy.id, secondId: ally.id },
      { ...cast, targetId: tower.id, secondId: enemy.id },
      { ...cast, targetId: ally.id, secondId: ally.id },
    ]);
  }
  {
    const s = fixture(),
      healer = add(s, 'u21', 1, 4, 6),
      hut = add(s, 'u22', 1, 4, 7),
      catapult = add(s, 10, 2, 4, 10);
    add(s, 'u3', 2, 9, 10);
    hut.maxHp = 10;
    hut.hp = 5;
    for (let i = 0; i < 2; i++)
      hut.effects.push({
        type: 'mark',
        owner: 2,
        sourceId: catapult.id,
        from: s.ply - 1,
        until: s.ply + 1,
        global: true,
      });
    const cast = { type: 'cast', cardId: card(s, 25), mode: 'double' } as const;
    push('reforge-after-counter', s, [
      { ...cast, sacrificeIds: [healer.id, hut.id] },
      { ...cast, sacrificeIds: [hut.id, healer.id] },
      { ...cast, sacrificeIds: [hut.id, healer.id], chosenKind: 1 },
    ]);
    const selected = structuredClone(s);
    selected.auras = { 1: [{ kind: 'laoqian' }], 2: [] };
    push('reforge-choice-before-counter', selected, [
      { ...cast, mode: 'single', chosenKind: 1 },
      { ...cast, mode: 'single', chosenKind: 'u1' },
    ]);
  }
  for (const d of CATALOG.filter((d) => d.spell !== undefined)) {
    for (const mode of ['plain', 'counter', 'frozen-counter', 'tower', 'inherited-counter']) {
      const s = fixture(),
        cardId = card(s, d.id),
        a = add(s, 26, 1, 4, 6),
        b = add(s, 14, 1, 5, 6),
        enemy = add(s, 'slayer', 2, 4, 8);
      if (mode.includes('counter')) {
        const mage = add(s, mode === 'inherited-counter' ? 's5' : 'archmage', 2, 7, 7);
        if (mode === 'inherited-counter') mage.traits = ['archmage'];
        if (mode === 'frozen-counter')
          mage.effects.push({ type: 'freeze', owner: 1, from: 0, until: 20 });
      }
      if (mode === 'tower') add(s, 'u15', 2, 5, 8);
      enemy.size = 2;
      const command: Command = {
        type: 'cast',
        cardId,
        targetId: a.id,
        x: 4,
        y: 8,
        mode: 'row',
        row: 8,
      };
      push(`cast-${d.id}-${mode}`, s, [
        command,
        { ...command, targetId: enemy.id },
        { ...command, targetId: 'base-2' },
        { ...command, targetId: 'missing' },
        { ...command, mode: 'double', sacrificeIds: [a.id, b.id] },
      ]);
    }
  }
  for (const recipe of SYNTHESIS_RECIPES) {
    const s = fixture();
    s.phase = 'synthesis';
    const ids = Array.from({ length: 3 }, (_, i) =>
      recipe.source === 'board'
        ? add(s, recipe.material, 1, 2 + i, 5).id
        : card(s, recipe.material),
    );
    push(`synthesis-${recipe.id}`, s, [
      ...ALL_CELLS.map(
        (p): Command => ({
          type: 'synthesize',
          recipeId: recipe.id,
          materialIds: ids,
          ...p,
        }),
      ),
      {
        type: 'synthesize',
        recipeId: recipe.id,
        materialIds: [ids[0], ids[0], ids[1]],
        x: 3,
        y: 5,
      },
    ]);
  }
  for (let seed = 1; seed <= 24; seed++) {
    let s = createGame(seed, 'shrine');
    const one: Command = {
      type: 'choose-shrine',
      player: 1,
      shrineKind: s.shrineDraft!.offers[1][0],
      parity: 'odd',
    };
    push(`draft-${seed}-first`, s, [one, { ...one, player: 2 }, { ...one, shrineKind: 1 }]);
    s = applyCommand(s, one);
    const two: Command = {
      type: 'choose-shrine',
      player: 2,
      shrineKind: s.shrineDraft!.offers[2][0],
      parity: 'even',
    };
    push(`draft-${seed}-reveal`, s, [two]);
    s = applyCommand(s, two);
    push(`setup-${seed}-first`, s, [{ type: 'finish-shrine-setup' }]);
    s = applyCommand(s, { type: 'finish-shrine-setup' });
    push(`setup-${seed}-begin`, s, [{ type: 'finish-shrine-setup' }]);
  }
  for (const mode of [
    'plain',
    'burn',
    'freeze',
    'firelord',
    'shrine',
    'hut',
    'hand',
    'clock',
    'synthesis',
  ]) {
    const s = fixture(),
      u = add(s, mode === 'firelord' ? 'firelord' : 26, 1, 4, 6),
      enemy = add(s, mode === 'hut' ? 2 : 26, 2, 5, 7);
    if (mode === 'burn' || mode === 'freeze' || mode === 'hut')
      enemy.effects.push({
        type: mode === 'freeze' ? 'freeze' : 'burn',
        owner: 1,
        from: 0,
        until: 30,
        amount: 50,
        sourceId: u.id,
      });
    if (mode === 'hand') card(s, 26);
    if (mode === 'synthesis') for (let i = 0; i < 3; i++) add(s, 'u23', 2, 2 + i, 10);
    if (mode === 'shrine') {
      const l = add(s, 's8', 2, 5, 7);
      s.units = s.units.filter((v) => v.id !== l.id);
      s.landmarks = [{ ...l, hp: 0, dormantSince: s.ply - 2, rebuildTicks: 9 }];
    }
    if (mode === 'clock') {
      s.auras = { 1: [{ kind: 's10' }], 2: [] };
      captureClockFrame(s);
    }
    s.hazards.push({
      id: 'hazard-fixture',
      owner: 1,
      axis: 'row',
      line: 7,
      due: s.ply + 1,
    });
    s.iceMarks.push({
      id: 'ice-fixture',
      owner: 1,
      sourceId: u.id,
      x: 5,
      y: 7,
      due: s.ply + 1,
    });
    push(`end-${mode}`, s, [{ type: 'end' }]);
  }
  for (const mode of ['previous', 'new-enemy', 'occupied', 'tower', 'used']) {
    const s = fixture(),
      u = add(s, 26, 1, 3, 6),
      enemy = add(s, 14, 2, 5, 7);
    s.auras = { 1: [{ kind: 's10' }], 2: [] };
    if (mode !== 'new-enemy') {
      captureClockFrame(s);
      s.ply += 2;
      s.turns[1]++;
      captureClockFrame(s);
    }
    enemy.deployedAt = s.ply;
    u.hp = 5;
    u.x = 4;
    if (mode === 'occupied') add(s, 26, 1, 3, 6);
    if (mode === 'tower') add(s, 'u15', 2, 6, 7);
    if (mode === 'used') s.auras[1][0].usedPly = s.ply;
    push(`clock-${mode}`, s, [
      { type: 'clock', targetId: u.id },
      { type: 'clock', targetId: enemy.id },
    ]);
  }
  for (const k of [1, 2, 20, 'u25', 's5'] as Kind[]) {
    const s = fixture(),
      u = add(s, k, 1, 4, 6),
      enemy = add(s, 'slayer', 2, 4, 7);
    s.auras = { 1: [{ kind: 's9', parity: 'odd' }], 2: [] };
    push(`shatter-${k}`, s, [{ type: 'shatter', unitId: u.id, targetId: enemy.id }]);
  }
  {
    const s = fixture(),
      u = add(s, 14, 1, 4, 6),
      sacrificed = add(s, 20, 1, 3, 6);
    add(s, 26, 2, 4, 8);
    push('sacrifice-reflect-exclusion', s, [
      { type: 'skill', unitId: u.id, targetId: sacrificed.id, column: 4 },
    ]);
  }
  {
    const s = fixture(),
      u = add(s, 's5', 1, 4, 6),
      victim = add(s, 2, 2, 4, 7);
    victim.hp = 1;
    victim.equipment = ['s2'];
    victim.equipmentIds = { s2: 'weapon-return-identity' };
    push('steal-before-death-reaction-snapshot', s, [
      { type: 'attack', unitId: u.id, targetId: victim.id },
    ]);
  }
  {
    const s = fixture(),
      u = add(s, 's5', 1, 3, 4),
      mage = add(s, 19, 2, 3, 5);
    mage.equipment = ['s16'];
    mage.equipmentIds = { s16: 'stolen-staff' };
    mage.hp = 5;
    const equip: Command = { type: 'equip', cardId: card(s, 's16'), targetId: u.id };
    const attack: Command = { type: 'attack', unitId: u.id, targetId: mage.id };
    push('weapon-holder-before-inheritance', s, [equip, attack]);
    push('weapon-holder-after-inheritance', applyCommand(s, attack), [equip]);
  }
  for (const active of [1, 2] as const) {
    const s = fixture();
    s.active = active;
    const stationary = add(s, 'u12p', active === 1 ? 2 : 1, 4, 6);
    stationary.mode = 'move';
    stationary.moves = 1;
    stationary.hp = stationary.maxHp = 1000;
    const mover = add(s, 'u12p', active, 3, 6);
    mover.charge = mover.readyCharge = 1;
    mover.chargeType = 'move';
    const entered = applyCommand(s, { type: 'move', unitId: mover.id, x: 4, y: 6 });
    push(`transit-opponent-mode-${active}`, entered, [
      { type: 'move', unitId: mover.id, x: 5, y: 6 },
      { type: 'move', unitId: stationary.id, x: 5, y: 6 },
      { type: 'finish-mode', unitId: mover.id },
      { type: 'end' },
    ]);
  }
  for (const size of [1, 2] as const)
    for (const reversed of [false, true]) {
      const s = fixture();
      const stationary = add(s, 'u12p', 1, 4, 6);
      stationary.size = size;
      stationary.mode = 'move';
      stationary.moves = 1;
      const mover = add(s, 'u12p', 1, 3, 6);
      mover.charge = mover.readyCharge = 1;
      mover.chargeType = 'move';
      if (reversed) s.units.reverse();
      const command: Command = { type: 'move', unitId: mover.id, x: 4, y: 6 };
      cases.push({
        name: `complete-transit-friendly-entry-${size}-${reversed}`,
        job: { state: s, probes: [command], command },
      });
      const entered = applyCommand(s, command);
      const escape: Command = { type: 'move', unitId: mover.id, x: 3, y: 6 };
      cases.push({
        name: `complete-transit-friendly-escape-${size}-${reversed}`,
        job: {
          state: entered,
          probes: [escape, { type: 'end' }, { type: 'move', unitId: stationary.id, x: 4, y: 5 }],
          command: escape,
        },
      });
    }
  return cases;
}
