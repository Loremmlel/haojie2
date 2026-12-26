/** 共用 Chromium，每个领域独占上下文和存储。 */
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { launchBrowser, renderOnly } from './support/harness.mjs';
import * as gameplay from './suites/gameplay.mjs';
import * as library from './suites/library.mjs';
import * as ai from './suites/ai.mjs';
import * as shrine from './suites/shrine.mjs';
import * as vfx from './suites/vfx.mjs';
import * as pages from './suites/pages.mjs';
import * as online from './suites/online.mjs';

const SUITES = { gameplay, library, ai, shrine, vfx, pages, online };
const SUITE_NAMES = Object.keys(SUITES);

function parseArgs(argv) {
  const isCI = process.env.CI === 'true' || process.env.CI === '1';
  const selected = [];
  let screenshotDir = isCI ? 'artifacts' : null;
  let reportPath = isCI ? 'artifacts/browser-report.json' : null;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--list') {
      console.log(SUITE_NAMES.join('\n'));
      process.exit(0);
    }
    if (arg === '--screenshots') {
      const next = argv[i + 1];
      if (next && !next.startsWith('-') && !SUITES[next]) {
        screenshotDir = next;
        i++;
      } else {
        screenshotDir = 'artifacts';
      }
      continue;
    }
    if (arg === '--report') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) throw new Error('--report 需要提供输出文件路径');
      reportPath = next;
      i++;
      continue;
    }
    if (SUITES[arg]) {
      if (!selected.includes(arg)) selected.push(arg);
      continue;
    }
    throw new Error(`未知浏览器套件或参数: ${arg}（可选套件: ${SUITE_NAMES.join(', ')}）`);
  }

  return {
    suites: selected.length ? selected : SUITE_NAMES,
    screenshotDir,
    reportPath,
  };
}

const { suites, screenshotDir, reportPath } = parseArgs(process.argv.slice(2));
const browser = await launchBrowser();
const startedAt = Date.now();
const report = {
  mode: renderOnly ? 'in-memory-render-only' : 'offline-file-url',
  suites: {},
  totalChecks: 0,
  elapsedMs: 0,
};

try {
  async function runSuite(name) {
    const checks = [];
    const errors = [];
    const network = [];
    let activePage = null;
    const suiteStart = Date.now();
    console.log(`\n=== [${name}] ===`);
    const record = (label) => {
      checks.push(label);
      console.log(`✓ ${label}`);
    };
    try {
      const meta = await SUITES[name].run({
        browser,
        renderOnly,
        screenshotDir,
        record,
        errors,
        network,
        trackPage: (p) => {
          activePage = p;
        },
      });
      assert.deepEqual(errors, [], `[${name}] 存在未捕获页面错误`);
      assert.deepEqual(network, [], `[${name}] 存在意外外部网络请求`);
      const elapsedMs = Date.now() - suiteStart;
      report.suites[name] = {
        checks,
        errors,
        externalRequests: network,
        elapsedMs,
        ...(meta ? { meta } : {}),
      };
      report.totalChecks += checks.length;
      console.log(`-- [${name}] ${checks.length} 项通过 (${(elapsedMs / 1000).toFixed(1)}s)`);
    } catch (err) {
      if (activePage && !activePage.isClosed()) {
        const failDir = screenshotDir || 'artifacts';
        await mkdir(failDir, { recursive: true });
        await activePage
          .screenshot({ path: join(failDir, `${name}-failure.png`), fullPage: true })
          .catch(() => {});
      }
      report.suites[name] = { checks, errors, externalRequests: network, failed: String(err) };
      throw err;
    }
  }
  const jobs = [...suites].sort((a, b) => Number(b === 'ai') - Number(a === 'ai'));
  const failures = [];
  async function runNext() {
    while (jobs.length) {
      try {
        await runSuite(jobs.shift());
      } catch (error) {
        failures.push(error);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(3, suites.length) }, runNext));
  report.elapsedMs = Date.now() - startedAt;
  if (failures.length) throw new AggregateError(failures, '浏览器验收失败');
  console.log(
    `\n浏览器验收完成：${suites.length} 个套件共 ${report.totalChecks} 项通过，耗时 ${(report.elapsedMs / 1000).toFixed(1)}s (${report.mode})`,
  );
} finally {
  if (reportPath) {
    await mkdir(dirname(reportPath), { recursive: true });
    await writeFile(reportPath, JSON.stringify(report, null, 2));
  }
  await browser.close();
}
