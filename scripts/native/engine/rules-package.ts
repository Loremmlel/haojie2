import { TRAIT_RULES } from '../../../src/engine/core/traits';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import {
  CATALOG,
  COMBAT_RULES,
  RULESET_ID,
  SUMMON_POOL,
  ULTIMATE_POOL,
  SHRINE_POOL,
} from '../../../src/engine/catalog';
import { SYNTHESIS_RECIPES } from '../../../src/engine/setup/synthesis';
import { nativeActionPlans, nativeCommandTiming } from './action-plans';

// 仅开发/CI 使用；原生引擎读取随源码提交的规则包。
export const protocol = 'haojie-native-engine-v4';
export function initialRules() {
  return {
    op: 'init',
    protocol,
    ruleset: RULESET_ID,
    catalog: CATALOG,
    combat: COMBAT_RULES,
    traits: TRAIT_RULES,
    summonPools: { normal: SUMMON_POOL, ultimate: ULTIMATE_POOL, shrine: SHRINE_POOL },
    recipes: SYNTHESIS_RECIPES,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const path = 'native/engine/data/rules.json';
  const content = JSON.stringify(initialRules()) + '\n';
  const manifest =
    JSON.stringify(
      {
        format: 'haojie-rules-package-v1',
        sha256: createHash('sha256').update(content).digest('hex'),
        ruleset: RULESET_ID,
      },
      null,
      2,
    ) + '\n';
  const outputs = [
    [path, content],
    ['native/engine/data/manifest.json', manifest],
    ['native/engine/data/action-plans.rs', nativeActionPlans()],
    ['native/engine/data/command-timing.rs', nativeCommandTiming()],
  ];
  const check = process.argv.includes('--check');
  if (!check) mkdirSync('native/engine/data', { recursive: true });
  for (const [file, value] of outputs) {
    if (check) {
      if (readFileSync(file, 'utf8') !== value)
        throw new Error(`规则包过期，请显式重新生成并提交 ${file}`);
    } else writeFileSync(file, value);
  }
}
