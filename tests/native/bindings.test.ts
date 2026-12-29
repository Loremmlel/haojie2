import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { applyRuntimeCommand, commandError, createGame } from '../../src/engine/commands/game';
import { definition } from '../../src/engine/catalog';
import { allocateBudget, emptyBudget } from '../../src/ai/budget';
import { decoderFrontier, decoderTree } from '../reference/decoder';
import { learningRelations } from './learning';
import { explainEvaluation } from '../../src/ai/evaluation/evaluate';
import { decisionOwner, imagined, observe, planKey, positionKey } from '../../src/ai/observation';
import { iterateCandidateGroups } from '../../src/ai/planning/candidates';
import { cachedDecision } from '../../src/ai/planning/plan-cache';
import { decide } from '../../src/ai/planning/search';
import type { PlanStep } from '../../src/ai/types';
import type { Player } from '../../src/engine/types';
import { combatFixtures } from '../fixtures/rules/combat';
import { fixtures } from '../fixtures/rules/movement';
import { completeFixtures } from '../fixtures/rules/phases';
import { preparationFixtures } from '../fixtures/rules/preparation';
import { nativeClient } from './client';
import { validateResidentProtocol } from './resident';
import { add, fixture } from '../helpers';

const difficulties = ['easy', 'medium', 'hard', 'extreme'] as const;
const executable = resolve(
  'artifacts/check-target/release/haojie-engine' + (process.platform === 'win32' ? '.exe' : ''),
);
test('原生开发协议、历史网络输入及 WASM 跨端结果', async (t) => {
  const client = await nativeClient(executable);
  t.after(() => client.close());
  await t.test('驻留、批量执行、恢复与公开投影', async () => {
    await validateResidentProtocol(client);
  });
  const allFixtures = [
    ...fixtures(),
    ...combatFixtures(),
    ...preparationFixtures(),
    ...completeFixtures(),
  ];
  await t.test('普通局解码、关系数值、四档候选与决策', async () => {
    let prefixes = 0,
      relationValues = 0,
      checked = 0,
      deduplicated = 0,
      invalidDomains = 0;
    const seenObservations = new Set<string>();
    for (const { name, job } of allFixtures) {
      if (job.state.phase.startsWith('shrine-')) continue;
      if (job.state.summonOffer || job.state.shrineDraft) continue;
      if (
        [...job.state.units, ...job.state.pending.map((r) => r.source)].some(
          (u) =>
            definition(u.kind).tier === 'shrine' ||
            u.equipment.some((k) => definition(k).tier === 'shrine'),
        ) ||
        job.state.deaths.some((d) => definition(d.kind).tier === 'shrine')
      )
        continue;
      if (
        job.state.mode ||
        job.state.winner ||
        job.state.landmarks?.length ||
        [...(job.state.auras?.[1] ?? []), ...(job.state.auras?.[2] ?? [])].some(
          (a) => a.kind !== 'laoqian',
        ) ||
        job.state.units.some((u) => u.traits?.length || definition(u.kind).tier === 'shrine') ||
        [1, 2].some((p) =>
          job.state.hands[p as 1 | 2].some((v) => definition(v.kind).tier === 'shrine'),
        )
      )
        continue;
      const observation = observe(job.state, decisionOwner(job.state));
      // 公开观察剥离了 RNG 和日志；仅在公开观察完全相同时跳过重复校验。
      const signature = JSON.stringify(observation);
      if (seenObservations.has(signature)) {
        deduplicated++;
        continue;
      }
      seenObservations.add(signature);
      if (job.state.summonSlots < 0) {
        // 负召唤次数是故意构造的非法状态，两端都应拒绝生成完整命令。
        const expected = { leaf: false, stage: 0, focus: 'source', choices: [] };
        assert.deepEqual(decoderFrontier(observation, []), expected, name);
        assert.deepEqual(
          await client.request({ op: 'classic-decode', observation, path: [] }),
          expected,
          name,
        );
        invalidDomains++;
        continue;
      }
      {
        const tree = decoderTree(observation);
        const nativeTree = await client.request({ op: 'classic-decode', observation, tree: true });
        assert.equal(nativeTree.length, tree.length, name);
        tree.forEach((front, i) =>
          assert.deepEqual(nativeTree[i], front, `${name} decoder prefix ${i}`),
        );
        prefixes += tree.length;
        const left = learningRelations(observation),
          right = await client.request({ op: 'classic-relations', observation });
        assert.equal(right.entities, left.entities, `${name}: compact entities`);
        assert.deepEqual(right.affiliations, left.affiliations, name);
        assert.equal(right.relations.length, left.relations.length);
        assert.deepEqual(right.relations.map(Math.fround), left.relations, name);
        relationValues += left.relations.length;
      }
      {
        const keys = await client.request({ op: 'classic-keys', observation });
        assert.equal(keys.position, positionKey(imagined(observation)), `${name}: position key`);
        assert.equal(keys.fingerprint, planKey(observation), `${name}: fingerprint`);
        for (const difficulty of difficulties) {
          const side = decisionOwner(observation),
            simulations = 40;
          const left = decide(observation, side, difficulty, { simulations, mode: 'work' });
          const right = await client.request({
            op: 'classic-decide',
            observation,
            side,
            difficulty,
            simulations,
          });
          assert.deepEqual(right, left, `${name} ${difficulty} search`);
          if (job.state.transitUnitId && !job.state.pending.length) {
            assert.ok(left.command, `${name} ${difficulty}: 冲撞必须能继续移动`);
            assert.equal(left.command.type, 'move', name);
            assert.equal(left.command.unitId, job.state.transitUnitId, name);
            assert.equal(commandError(job.state, left.command), null, name);
          }
        }
      }
      {
        for (const difficulty of ['hard', 'extreme']) {
          const left = explainEvaluation(
            imagined(observation),
            1,
            difficulty === 'extreme' ? (observation.active === 1 ? 2 : 1) : undefined,
          );
          const right = await client.request({
            op: 'classic-evaluate',
            observation,
            side: 1,
            difficulty,
          });
          for (const key of Object.keys(left) as (keyof typeof left)[])
            assert.ok(
              Math.abs(left[key] - right[key]) < 1e-7,
              `${name} ${difficulty} ${key}: TS=${left[key]}, Rust=${right[key]}`,
            );
        }
      }
      {
        for (const difficulty of difficulties) {
          const left = [...iterateCandidateGroups(imagined(observation), difficulty)].map((g) => ({
            family: g.family,
            keep: g.keep,
            priority: g.priority ?? null,
            commands: g.commands,
          }));
          const right = await client.request({ op: 'classic-candidates', observation, difficulty });
          assert.deepEqual(right, left, `${name} ${difficulty}`);
        }
      }
      checked++;
    }
    assert.ok(checked + invalidDomains > 0, '没有匹配的普通局夹具');
    console.log(
      JSON.stringify({
        stage: 'classic',

        classicFixtures: checked,
        deduplicated,
        invalidDomains,
        prefixes,
        relationValues,
      }),
    );

    assert.equal(checked, 629);
    assert.equal(prefixes, 19545);
    assert.equal(relationValues, 301104);
  });
  await t.test('大体型复活施术者在底线策反路径附近的落点预览', async () => {
    for (const kind of [1, 5] as const) {
      const s = fixture();
      s.active = 2;
      s.ply = 6;
      s.turns[2] = 3;
      add(s, 'u19', 2, 4, 10).size = 2;
      add(s, 24, 2, 6, 13);
      add(s, 1, 1, 7, 12).effects.push({ type: 'convert', from: 5, until: 9, owner: 1 });
      s.deaths.push({ id: 'old', kind, owner: 2, ply: 4, revived: false });
      const observation = observe(s, 2);
      for (const difficulty of difficulties) {
        const left = [...iterateCandidateGroups(imagined(observation), difficulty)].map((g) => ({
          family: g.family,
          keep: g.keep,
          priority: g.priority ?? null,
          commands: g.commands,
        }));
        assert.ok(left.some((g) => g.commands.some((cmd) => cmd.deathId === 'old')));
        const right = await client.request({ op: 'classic-candidates', observation, difficulty });
        assert.deepEqual(right, left, `${kind} ${difficulty}`);
      }
    }
  });
  await t.test('两粒种子四档连续搜索，预算和缓存计划与原生训练对手相同', async () => {
    let checked = 0;
    for (const difficulty of difficulties) {
      for (const seed of [731, 719]) {
        let state = createGame(seed),
          record: unknown = null;
        const budgets = { 1: emptyBudget(), 2: emptyBudget() };
        const plans: Record<Player, PlanStep[]> = { 1: [], 2: [] };
        for (let step = 0; step < 64 && !state.winner; step++) {
          const observation = observe(state),
            side = decisionOwner(observation);
          if (budgets[side].ply !== state.ply) {
            budgets[side] = { ...emptyBudget(), ply: state.ply };
            plans[side] = [];
          }
          const left =
            cachedDecision(observation, plans[side]) ??
            decide(observation, side, difficulty, {
              ...allocateBudget(state, difficulty, budgets[side]),
              mode: 'work',
            });
          const right = await client.request({
            op: 'classic-teacher',
            observation,
            difficulty,
            mode: 'work',
            record,
          });
          assert.deepEqual(
            right.decision,
            left,
            `${difficulty} seed=${seed} step=${step} ply=${state.ply}`,
          );
          record = right.record;
          plans[side] = left.plan.slice(1);
          budgets[side].nodes += left.stats.simulations;
          budgets[side].commands++;
          state = applyRuntimeCommand(state, left.command!);
          state.log = [];
          state.events = [];
          checked++;
        }
        console.log(
          JSON.stringify({
            stage: 'teacher',
            difficulty,
            seed,
            checked,
            ply: state.ply,
            winner: state.winner ?? null,
          }),
        );
      }
    }

    assert.ok(checked > 0);
  });
});
