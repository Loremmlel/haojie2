import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
  applyCommand,
  applyRuntimeCommand,
  commandError,
  createGame,
  inspectCommand,
} from '../../src/engine/commands/game';
import { definition } from '../../src/engine/catalog';
import { RuleError } from '../../src/engine/core/state';
import { allocateBudget, emptyBudget } from '../../src/ai/budget';
import { decoderFrontier, decoderTree } from '../../src/ai/classic/decoder';
import { learningRelations } from './engine/validation/learning';
import { explainEvaluation } from '../../src/ai/evaluation/evaluate';
import { decisionOwner, imagined, observe, planKey, positionKey } from '../../src/ai/observation';
import { iterateCandidateGroups } from '../../src/ai/planning/candidates';
import { cachedDecision } from '../../src/ai/planning/plan-cache';
import { decide } from '../../src/ai/planning/search';
import type { PlanStep } from '../../src/ai/types';
import type { Command, GameState, Player } from '../../src/engine/types';
import { combatFixtures, reactionProbes } from './engine/fixtures/combat';
import { fixtures, moveProbes } from './engine/fixtures/movement';
import type { Job } from './engine/fixtures/movement';
import { completeFixtures } from './engine/fixtures/phases';
import { preparationFixtures } from './engine/fixtures/preparation';
import { nativeClient } from './engine/validation/client';
import { validateResidentProtocol } from './engine/validation/resident';

const { values, positionals } = parseArgs({
  options: {
    rules: { type: 'boolean' },
    classic: { type: 'boolean' },
    teacher: { type: 'boolean' },
    decoder: { type: 'boolean' },
    search: { type: 'boolean' },
    evaluation: { type: 'boolean' },
    candidates: { type: 'boolean' },
    output: { type: 'string' },
    executable: { type: 'string' },
    match: { type: 'string' },
    case: { type: 'string' },
    steps: { type: 'string' },
    difficulty: { type: 'string' },
    seed: { type: 'string' },
  },
  allowPositionals: true,
});
assert.ok(positionals.length <= 1, '最多指定一个原生引擎路径');
const classicChecks = ['decoder', 'search', 'evaluation', 'candidates'] as const;
const selectedClassic = classicChecks.filter((name) => values[name]);
const explicitStage = Boolean(
  values.rules || values.classic || values.teacher || selectedClassic.length,
);
const runRules = !explicitStage || Boolean(values.rules);
const runClassic = !explicitStage || Boolean(values.classic || selectedClassic.length);
const runTeacher = !explicitStage || Boolean(values.teacher);
const checks = new Set(selectedClassic.length ? selectedClassic : classicChecks);
const filter = values.match ?? values.case;
const executable = resolve(
  values.executable ??
    positionals[0] ??
    `artifacts/native-target/release/haojie-engine${process.platform === 'win32' ? '.exe' : ''}`,
);
const canonical = <T>(value: T): T => JSON.parse(JSON.stringify(value));
const difficulties = ['easy', 'medium', 'hard', 'extreme'] as const;

const allFixtures =
  runRules || runClassic
    ? [...fixtures(), ...combatFixtures(), ...preparationFixtures(), ...completeFixtures()].filter(
        ({ name }) => !filter || name.includes(filter),
      )
    : [];

const client = await nativeClient(executable);
try {
  if (runRules) {
    assert.ok(allFixtures.length, `没有匹配的规则夹具 ${filter}`);
    const output = values.output
      ? resolve(values.output)
      : mkdtempSync(join(tmpdir(), 'haojie-rules-'));
    if (values.output) mkdirSync(output, { recursive: true });
    console.log(`规则差分输出目录 ${output}`);
    const save = (name: string, data: unknown) =>
      writeFileSync(join(output, name), JSON.stringify(data, null, 2));
    const counts = {
      successfulCommands: 0,
      invalidCommands: 0,
      inspections: 0,
      availableInspections: 0,
    };
    const ensureSupported = (result: any) => {
      if (result.status === 'unsupported')
        assert.fail(`完整引擎不能跳过规则：${JSON.stringify(result)}`);
    };
    function applyResult(s: GameState, c: Command) {
      try {
        return { status: 'available', state: applyCommand(s, c) };
      } catch (error) {
        if (error instanceof RuleError) return { status: 'invalid', message: error.message };
        throw error;
      }
    }
    async function compare(jobs: Job[], label: string) {
      const before = JSON.stringify(jobs);
      const actual = await client.request({ op: 'run', jobs });
      assert.equal(actual.length, jobs.length);
      for (const [i, job] of jobs.entries()) {
        const got = actual[i];
        assert.equal(got.inspections.length, job.probes.length);
        for (const [j, command] of job.probes.entries()) {
          ensureSupported(got.inspections[j]);
          counts.inspections++;
          if (got.inspections[j].status === 'available') counts.availableInspections++;
          assert.deepEqual(
            got.inspections[j],
            inspectCommand(job.state, command),
            `${label}:${i}:probe-${j}:${JSON.stringify(command)}`,
          );
        }
        if (job.command) {
          ensureSupported(got.result);
          const expected = canonical(applyResult(job.state, job.command));
          if (expected.status === 'available') counts.successfulCommands++;
          else counts.invalidCommands++;
          try {
            assert.deepEqual(
              got.result,
              expected,
              `${label}:${i}:command ${JSON.stringify(job.command)}`,
            );
          } catch {
            save('mismatch.json', { label, job, got, expected });
            throw new Error(`${label}:${i}: 完整状态不同，详见 ${join(output, 'mismatch.json')}`);
          }
        }
      }
      assert.equal(JSON.stringify(jobs), before, `${label}: 修改输入`);
      return actual;
    }

    save('resident-contract.json', await validateResidentProtocol(client));
    for (const { name, job } of allFixtures) {
      const [result] = await compare([job], name);
      // 所有可用落点都执行并比较完整状态；非法命令也经正式入口检查原子性。
      const outcomes = await compare(
        job.probes.map((command) => ({ state: job.state, probes: [], command })),
        `${name}-states`,
      );
      const reacted = new Set<string>();
      for (const outcome of outcomes) {
        if (outcome.result.status !== 'available') continue;
        const next = outcome.result.state as GameState;
        const probes = reactionProbes(next);
        const key = next.pending[0]?.kind;
        if (!probes.length || reacted.has(key)) continue;
        reacted.add(key);
        await compare([{ state: next, probes }], `${name}-reaction`);
        await compare(
          probes.map((command) => ({ state: next, probes: [], command })),
          `${name}-reaction-states`,
        );
      }
      const chosen = job.probes.find((_, i) => result.inspections[i].status === 'available');
      if (chosen) {
        const next = applyCommand(job.state, chosen);
        // 连续移动/操作耗尽在新状态上重新校验，不能沿用上一局面的查询缓存。
        await compare(
          [
            {
              state: next,
              probes: chosen.type === 'move' ? moveProbes(chosen.unitId!) : job.probes,
              command: chosen,
            },
          ],
          `${name}-next`,
        );
      }
    }
    console.log(JSON.stringify({ stage: 'rules', fixtures: allFixtures.length, ...counts }));
    save('fixtures.json', { cases: allFixtures.map((c) => c.name), ...counts });
  }

  if (runClassic) {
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
        if (!checks.has('decoder')) continue;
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
      if (checks.has('decoder')) {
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
      if (checks.has('search')) {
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
      if (checks.has('evaluation')) {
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
      if (checks.has('candidates')) {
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
        checks: [...checks],
        classicFixtures: checked,
        deduplicated,
        invalidDomains,
        prefixes,
        relationValues,
      }),
    );
  }

  if (runTeacher) {
    const steps = Number(values.steps ?? 64);
    let checked = 0;
    for (const difficulty of difficulties) {
      if (values.difficulty && values.difficulty !== difficulty) continue;
      for (const seed of [731, 719]) {
        if (values.seed && Number(values.seed) !== seed) continue;
        let state = createGame(seed),
          record: unknown = null;
        const budgets = { 1: emptyBudget(), 2: emptyBudget() };
        const plans: Record<Player, PlanStep[]> = { 1: [], 2: [] };
        for (let step = 0; step < steps && !state.winner; step++) {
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
  }
} finally {
  client.close();
}
