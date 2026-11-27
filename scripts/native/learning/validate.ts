import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { nativeClient } from '../engine/validation/client';
import { fixtures } from '../engine/fixtures/movement';
import { combatFixtures } from '../engine/fixtures/combat';
import { completeFixtures } from '../engine/fixtures/phases';
import { preparationFixtures } from '../engine/fixtures/preparation';
import { observe, decisionOwner } from '../../../src/ai/observation';
import { decoderFrontier, decoderTree } from '../../../src/ai/classic/decoder';
import { classicRelations } from '../../../src/ai/classic/relations';
import { imagined, positionKey, planKey } from '../../../src/ai/observation';
import { explainEvaluation } from '../../../src/ai/evaluation/evaluate';
import { definition } from '../../../src/engine/catalog';
import { commandError } from '../../../src/engine/commands/game';
import { iterateCandidateGroups } from '../../../src/ai/planning/candidates';
import { decide } from '../../../src/ai/planning/search';

const { values, positionals } = parseArgs({
  options: {
    decoder: { type: 'boolean' },
    search: { type: 'boolean' },
    evaluation: { type: 'boolean' },
    candidates: { type: 'boolean' },
    case: { type: 'string' },
    'baseline-relations': { type: 'string' },
  },
  allowPositionals: true,
});
assert.ok(positionals.length <= 1, '最多指定一个原生引擎路径');
const names = ['decoder', 'search', 'evaluation', 'candidates'] as const;
const selected = names.filter((name) => values[name]);
const checks = new Set(selected.length ? selected : names);
const executable =
  positionals[0] ??
  resolve(
    'artifacts/native-target/release',
    process.platform === 'win32' ? 'haojie-engine.exe' : 'haojie-engine',
  );
const native = await nativeClient(executable);
const baseline = values['baseline-relations']
  ? await nativeClient(values['baseline-relations'])
  : undefined;
let prefixes = 0,
  relationValues = 0,
  checked = 0,
  invalidDomains = 0;
try {
  for (const { name, job } of [
    ...fixtures(),
    ...combatFixtures(),
    ...completeFixtures(),
    ...preparationFixtures(),
  ]) {
    if (values.case && !name.includes(values.case)) continue;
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
    if (job.state.summonSlots < 0) {
      if (!checks.has('decoder')) continue;
      // 负召唤次数是故意构造的非法状态，两端都应拒绝生成完整命令。
      const expected = { leaf: false, stage: 0, focus: 'source', choices: [] };
      assert.deepEqual(decoderFrontier(observation, []), expected, name);
      assert.deepEqual(
        await native.request({ op: 'classic-decode', observation, path: [] }),
        expected,
        name,
      );
      invalidDomains++;
      continue;
    }
    if (checks.has('decoder')) {
      const tree = decoderTree(observation);
      const nativeTree = await native.request({ op: 'classic-decode', observation, tree: true });
      assert.equal(nativeTree.length, tree.length, name);
      tree.forEach((front, i) =>
        assert.deepEqual(nativeTree[i], front, `${name} decoder prefix ${i}`),
      );
      prefixes += tree.length;
      const left = classicRelations(observation),
        right = await native.request({ op: 'classic-relations', observation });
      assert.equal(right.entities, left.entities, `${name}: compact entities`);
      assert.deepEqual(right.affiliations, left.affiliations, name);
      assert.equal(right.relations.length, left.relations.length);
      assert.deepEqual(right.relations.map(Math.fround), left.relations, name);
      if (baseline) {
        const old = await baseline.request({ op: 'classic-relations', observation });
        if (old.affiliations) assert.deepEqual(right, old, name);
        else {
          // v5 第六通道比较来源玩家；其余七个几何通道须逐位相同。
          const width = left.entities;
          const owners = left.affiliations.map((entry) => entry[1]);
          const historical = left.relations.map((value, index) => {
            if (index % 8 !== 6) return value;
            const pair = Math.floor(index / 8);
            const owner = owners[Math.floor(pair / width)];
            return Number(owner !== 0 && owner === owners[pair % width]);
          });
          assert.equal(old.entities, width, name);
          assert.equal(old.records, right.records, name);
          assert.deepEqual(old.relations.map(Math.fround), historical, name);
        }
      }
      relationValues += left.relations.length;
    }
    if (checks.has('search')) {
      const keys = await native.request({ op: 'classic-keys', observation });
      assert.equal(keys.position, positionKey(imagined(observation)), `${name}: position key`);
      assert.equal(keys.fingerprint, planKey(observation), `${name}: fingerprint`);
      for (const difficulty of ['easy', 'medium', 'hard'] as const) {
        const side = decisionOwner(observation),
          simulations = 40;
        const left = decide(observation, side, difficulty, { simulations, mode: 'work' });
        const right = await native.request({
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
      const left = explainEvaluation(imagined(observation), 1);
      const right = await native.request({ op: 'classic-evaluate', observation, side: 1 });
      for (const key of Object.keys(left) as (keyof typeof left)[])
        assert.ok(
          Math.abs(left[key] - right[key]) < 1e-7,
          `${name} ${key}: TS=${left[key]}, Rust=${right[key]}`,
        );
    }
    if (checks.has('candidates')) {
      for (const difficulty of ['easy', 'medium', 'hard'] as const) {
        const left = [...iterateCandidateGroups(imagined(observation), difficulty)].map((g) => ({
          family: g.family,
          keep: g.keep,
          priority: g.priority ?? null,
          commands: g.commands,
        }));
        const right = await native.request({ op: 'classic-candidates', observation, difficulty });
        assert.deepEqual(right, left, `${name} ${difficulty}`);
      }
    }
    checked++;
  }
  assert.ok(checked + invalidDomains > 0, '没有匹配的普通局夹具');
  console.log(
    JSON.stringify({
      checks: [...checks],
      classicFixtures: checked,
      invalidDomains,
      prefixes,
      relationValues,
    }),
  );
} finally {
  native.close();
  baseline?.close();
}
