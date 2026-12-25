import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { launchBrowser, testContext } from '../support/harness.mjs';

const python =
  process.env.PYTHON ||
  (process.platform === 'win32'
    ? 'training/.venv/Scripts/python.exe'
    : 'training/.venv/bin/python');
const [trainingVersion, searchVersion] = execFileSync(
  python,
  [
    '-B',
    '-c',
    'from training.haojie.runtime.config import TRAINING_VERSION, SEARCH_VERSION; print(TRAINING_VERSION, SEARCH_VERSION)',
  ],
  { encoding: 'utf8', windowsHide: true },
)
  .trim()
  .split(/\s+/);
const directory = await mkdtemp(join(tmpdir(), 'haojie-console-'));
const child = spawn(
  python,
  ['-u', '-B', '-m', 'training.haojie', 'web', '--root', directory, '--port', '0'],
  { windowsHide: true, env: { ...process.env, PYTHONIOENCODING: 'utf-8' } },
);
let output = '';
child.stdout.on('data', (data) => (output += data.toString()));
child.stderr.on('data', (data) => (output += data.toString()));
const wait = async (condition, label, timeout = 60000) => {
  const until = Date.now() + timeout;
  while (Date.now() < until) {
    if (await condition()) return;
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`等待超时：${label}\n${output}`);
};
let browser;
let url;
try {
  await wait(() => /http:\/\/127\.0\.0\.1:\d+/.test(output), '服务启动');
  url = output.match(/http:\/\/127\.0\.0\.1:\d+/)[0];
  const state = () => fetch(`${url}/api/state`).then((r) => r.json());
  browser = await launchBrowser();
  const errors = [],
    external = [];
  const context = await testContext(
    browser,
    {
      viewport: { width: 1440, height: 1080 },
      reducedMotion: 'reduce',
    },
    { errors, network: external },
    url,
  );
  const page = await context.newPage();
  await page.goto(url);
  await page.getByRole('button', { name: '开始训练' }).waitFor();
  await wait(
    async () => await page.getByRole('button', { name: '开始训练' }).isEnabled(),
    '初始连接',
  );
  await page.locator('#workers').fill('2');
  if (process.env.HAOJIE_BACKEND === 'xpu') {
    assert.equal(await page.locator('#device').inputValue(), 'xpu');
  }
  await page.locator('#games_per_worker').fill('2');
  await page.locator('#batch').fill('2');
  await page.locator('summary').filter({ hasText: /^搜索/ }).click();
  await page.locator('#simulations').fill('4');
  // 缩容断言要求四个槽都已开局，不能让课程池在第一份中盘出现前预留空槽。
  await page.locator('summary').filter({ hasText: '对局与目标' }).click();
  await page.locator('#course_fraction').fill('0');
  await page.locator('summary').filter({ hasText: '保存与停止' }).click();
  await page.locator('#chunk_commands').fill('1');
  await page.locator('#seconds').fill('90');
  await page.locator('#workers').fill('0');
  await page.getByRole('button', { name: '开始训练' }).click();
  assert.match(await page.getByRole('alert').innerText(), /搜索线程/);
  await page.locator('#workers').fill('2');
  await page.waitForTimeout(2400);
  assert.equal(await page.locator('#workers').inputValue(), '2');
  await page.getByRole('button', { name: '开始训练' }).click();
  await wait(async () => (await state()).stats.updates >= 2, '真实 GPU 学习');
  const before = await state();
  assert.equal(before.stats.active_games, 4);
  if (process.env.HAOJIE_BACKEND === 'xpu') {
    assert.equal(before.stats.backend, 'xpu');
    assert.ok(['native', 'compatible'].includes(before.stats.bf16_mode));
  }
  assert.equal(before.config.deep_value_mix, 0.75);
  assert.equal(before.stats.training_version, trainingVersion);
  assert.equal(before.stats.search_version, searchVersion);
  await page.reload();
  await wait(
    async () => await page.getByRole('button', { name: '保存并停止' }).isEnabled(),
    '刷新保留训练',
  );
  assert.equal((await state()).run, before.run);
  await page.getByRole('button', { name: /参数配置/ }).click();
  await page.locator('#deep_fraction').fill('0.03');
  await page.locator('#deep_cost_limit').fill('0.48');
  await page.locator('#deep_floor').fill('0.01');
  await page.locator('#slow_search_fraction').fill('0.35');
  await page.locator('#evaluation_share').fill('0.12');
  await page.locator('#deep_value_mix').fill('0.5');
  await page.getByRole('button', { name: '在线热应用' }).click();
  await wait(async () => {
    const s = await state();
    return (
      s.state === 'running' &&
      s.config.deep_fraction === 0.03 &&
      s.config.deep_cost_limit === 0.48 &&
      s.config.deep_floor === 0.01 &&
      s.config.slow_search_fraction === 0.35 &&
      s.config.evaluation_share === 0.12 &&
      s.config.deep_value_mix === 0.5 &&
      s.run === before.run
    );
  }, '搜索比例在线生效');
  const toggle = page.getByRole('button', { name: /参数配置/ });
  if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click();
  await page.locator('#workers').fill('1');
  await page.locator('#games_per_worker').fill('1');
  await page.getByRole('button', { name: '保存并重启应用' }).click();
  await wait(async () => {
    const s = await state();
    return s.state === 'running' && s.config.workers === 1 && s.stats.queued_games === 3;
  }, '缩容后保留三局待恢复');
  await page.getByRole('button', { name: '保存并停止' }).click();
  await wait(async () => (await state()).state === 'saved', '保存停止');
  await wait(
    async () => await page.getByRole('button', { name: '继续训练' }).isEnabled(),
    '继续按钮',
  );
  await page.locator('#workers').fill('2');
  await page.locator('#games_per_worker').fill('3');
  await page.getByRole('button', { name: '继续训练' }).click();
  await wait(async () => {
    const s = await state();
    return s.state === 'running' && s.stats.active_games === 6 && s.stats.queued_games === 0;
  }, '扩大至六局');
  await wait(
    async () => (await page.locator('.chart-panel').first().locator('.trend-line').count()) > 0,
    '真实损失观测进入曲线',
  );
  await context.setOffline(true);
  await wait(
    async () => (await page.locator('.state-pill').innerText()).includes('连接中断'),
    '断线提示',
    15000,
  );
  assert.equal(await page.getByRole('button', { name: '保存并停止' }).isEnabled(), false);
  await context.setOffline(false);
  await wait(
    async () => await page.getByRole('button', { name: '保存并停止' }).isEnabled(),
    '连接恢复',
  );
  await page.getByRole('button', { name: '保存并停止' }).click();
  await wait(async () => (await state()).state === 'saved', '最终保存');
  const final = await state();
  assert.ok(final.stats.updates > before.stats.updates);
  assert.equal(final.config.deep_fraction, 0.03);
  assert.equal(final.config.deep_cost_limit, 0.48);
  assert.equal(final.config.deep_floor, 0.01);
  assert.equal(final.config.evaluation_share, 0.12);
  assert.equal(final.config.deep_value_mix, 0.5);
  assert.equal(final.stats.device_load.eval_limit, 0.12);
  assert.ok(final.stats.model_cache.builds > 0);
  assert.ok(final.history.some((p) => p.active_versions > 0 && p.cache_requests > 0));
  if (['1', 'sample'].includes(process.env.HAOJIE_PROFILE ?? 'sample')) {
    const file = join(directory, final.run, 'profile-resources.jsonl');
    const rows = (await readFile(file, 'utf8')).trim().split('\n').map(JSON.parse);
    assert.ok(
      rows.some((r) =>
        final.history.some(
          (p) =>
            r.time === p.t &&
            p.status_time > 0 &&
            p.status_time <= p.t &&
            r.status_time === p.status_time &&
            r.commands === p.commands &&
            r.updates === p.updates,
        ),
      ),
    );
  }
  assert.ok(final.stats.compute.encodes_per_command >= 1);
  if (process.platform === 'win32') {
    assert.ok(final.stats.memory.private > 0 && final.stats.memory.commit_free > 0);
    assert.ok(final.history.some((p) => p.private > 0 && p.commit_free > 0));
  }
  assert.match(await page.getByLabel('搜索算力与产出').innerText(), /完整深搜/);
  assert.deepEqual(errors, []);
  assert.deepEqual(external, []);
  console.log(
    JSON.stringify({
      checks:
        '真实 GPU 开始、刷新、缩容排队、保存停止、扩容继续、真实损失曲线、断线恢复、无外部请求',
      firstUpdates: before.stats.updates,
      finalUpdates: final.stats.updates,
      active: final.stats.active_games,
      queued: final.stats.queued_games,
      historyPoints: final.history.length,
    }),
  );
} finally {
  if (browser) await browser.close();
  if (url) {
    const current = await fetch(`${url}/api/state`)
      .then((r) => r.json())
      .catch(() => null);
    if (current?.running && !['stopping', 'restarting'].includes(current.state)) {
      await fetch(`${url}/api/control`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Haojie-Control': '1',
        },
        body: JSON.stringify({
          action: 'stop',
          revision: current.revision,
          session: current.session,
        }),
      });
    }
    await wait(
      async () => !(await fetch(`${url}/api/state`).then((r) => r.json())).running,
      '清理前等待训练退出',
    ).catch(() => {});
  }
  child.kill();
  await new Promise((r) => child.once('exit', r));
  const target = resolve(directory);
  assert.ok(target.startsWith(resolve(tmpdir()) + (process.platform === 'win32' ? '\\' : '/')));
  await rm(target, { recursive: true });
}
