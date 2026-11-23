import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile, mkdir } from 'node:fs/promises';
import { chromium } from 'playwright';

// 图表视觉与草稿回执验收使用明确标注的合成数据，不作为训练记录。
const python =
  process.env.PYTHON ||
  (process.platform === 'win32'
    ? 'training/.venv/Scripts/python.exe'
    : 'training/.venv/bin/python');
const schema = JSON.parse(
  execFileSync(
    python,
    [
      '-B',
      '-c',
      'import json; from training.haojie.web.settings import defaults,schema; print(json.dumps(dict(defaults=defaults(),comparison=defaults("comparison"),fields=schema())))',
    ],
    { encoding: 'utf8', windowsHide: true },
  ),
);
const html = await readFile('training/haojie/web/index.html', 'utf8');
const now = Date.now() / 1000;
const history = Array.from({ length: 120 }, (_, i) => ({
  id: i + 1,
  t: now - (119 - i) * 5,
  policy: 3.4 - i * 0.012 + Math.sin(i * 2) * 0.22,
  value: 0.9 - i * 0.003 + Math.sin(i * 1.7) * 0.08,
  aux: 0.3 - i * 0.001,
  cps: 25 + Math.sin(i * 0.13) * 3 + Math.sin(i * 3) * 5,
  sps: 12 + Math.sin(i * 0.13) * 2 + Math.sin(i * 2) * 3,
  cpu: 48 + Math.sin(i * 0.2) * 10,
  gpu: 65 + Math.sin(i * 0.15) * 18,
  ram: 2.3 + i * 0.003,
  vram: 2.6 + Math.sin(i * 0.05) * 0.1,
  replay: i * 0.002,
}));
let state = {
  run: '界面验收样例',
  state: 'running',
  message: '合成数据，仅用于界面验收。',
  revision: 0,
  session: 'visual-fixture',
  config: schema.defaults,
  stats: {
    updates: 1840,
    completed: 128,
    truncated: 16,
    trained_samples: 29440,
    teacher_labeled_positions: 318,
    trained_teacher_positions: 951,
    phase: 'self',
    demonstrations: 16,
    warmup_collected: 8,
    imitation_updates: 512,
    active_games: 64,
    queued_games: 0,
  },
  running: true,
  checkpoint: true,
  sequence: 120,
  logs: [],
  runs: [{ name: '界面验收样例', updated: now }],
  cpu_count: 16,
  memory_gib: 32,
  evaluation: {
    state: 'completed',
    version: 16,
    started_at: now,
    completed: 12,
    total: 12,
    summary: Object.fromEntries(
      ['easy', 'medium', 'hard'].map((key) => [
        key,
        {
          pairs: 2,
          wins: 2,
          losses: 1,
          draws: 1,
          unknown: 0,
          errors: 0,
        },
      ]),
    ),
    results: [{ difficulty: 'easy', pair: 0, seed: 12345, learner: 1, winner: 1, steps: 200 }],
  },
  history_evaluation: {
    state: 'running',
    version: 1840,
    opponents: [512, 1536],
    games: 32,
    simulations: 64,
    depth: 16,
    pending: 1,
    started_at: now,
    completed: 32,
    total: 64,
    current: { difficulty: '1536', pair: 0, seed: 71, learner: 2, steps: 80 },
    summary: {
      512: {
        pairs: 16,
        wins: 24,
        losses: 6,
        draws: 2,
        unknown: 0,
        errors: 0,
        win_rate: 0.75,
        score_rate: 0.78125,
        score_interval: [0.4417, 1],
        verdict: 'uncertain',
      },
    },
    results: [{ difficulty: '512', pair: 0, seed: 71, learner: 1, winner: 1, steps: 1600 }],
  },
};
const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1080 },
    reducedMotion: 'reduce',
  });
  await page.route('http://127.0.0.1:48765/**', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
    if (url.pathname === '/api/schema') return route.fulfill({ json: schema });
    if (url.pathname === '/api/control') {
      const body = route.request().postDataJSON();
      assert.equal(body.action, 'apply');
      state = { ...state, state: 'restarting', revision: 1 };
      await route.fulfill({ json: { ...state, history } });
      setTimeout(() => {
        state = {
          ...state,
          state: 'running',
          config: body.config,
          revision: 2,
        };
      }, 250);
      return;
    }
    return route.fulfill({
      json: {
        ...state,
        history:
          state.session === 'restarted-service'
            ? []
            : history.filter((p) => p.id > Number(url.searchParams.get('since') || 0)),
      },
    });
  });
  await page.goto('http://127.0.0.1:48765/');
  await page.locator('.trend-line').first().waitFor();
  assert.match(await page.locator('.stage-track').innerText(), /8 \/ 8 局/);
  assert.match(
    await page.locator('.stage-track').innerText(),
    /教师标注 318 个局面 · 训练抽样 951 次/,
  );
  assert.match(
    await page.getByRole('region', { name: '手工 AI 对弈', exact: true }).innerText(),
    /12 \/ 12/,
  );
  const manual = page.getByRole('region', { name: '手工 AI 对弈', exact: true });
  const historical = page.getByRole('region', { name: '历史模型对弈', exact: true });
  assert.match(await historical.innerText(), /75.0% \/ 78.1%/);
  assert.match(await historical.innerText(), /差异未明/);
  assert.match(await historical.innerText(), /排队 1 轮/);
  await manual.getByText('逐局记录与镜像种子', { exact: true }).focus();
  await page.keyboard.press('Enter');
  await page.getByText('种子 12345 · 200 步', { exact: true }).waitFor();
  assert.ok((await page.locator('.trend-line').first().getAttribute('d')).includes('C'));
  await page.getByLabel('图表时间范围').focus();
  await page.keyboard.press('ArrowDown');
  assert.equal(await page.getByLabel('图表时间范围').inputValue(), '21600');
  const initialCurve = await page.locator('.trend-line').first().getAttribute('d');
  await page.getByLabel('曲线平滑时长').selectOption('120');
  assert.notEqual(await page.locator('.trend-line').first().getAttribute('d'), initialCurve);
  await page.getByLabel('原始线', { exact: true }).check();
  assert.ok(await page.locator('.raw-line').count());
  await page.getByRole('group', { name: /学习损失，左右/ }).focus();
  await page.keyboard.press('ArrowLeft');
  await page.locator('.chart-tooltip').waitFor();
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('.chart-tooltip').count(), 0);
  await mkdir('artifacts/training-web', { recursive: true });
  await page.screenshot({
    path: 'artifacts/training-web/fixture-desktop.png',
    fullPage: true,
  });
  const changedWorkers = schema.defaults.workers === 1 ? '2' : '1';
  await page.locator('#workers').fill(changedWorkers);
  await page.getByRole('button', { name: '保存并应用参数' }).click();
  await page.waitForTimeout(3000);
  assert.equal(await page.locator('#workers').inputValue(), changedWorkers);
  assert.equal(await page.getByRole('button', { name: '保存并应用参数' }).isDisabled(), true);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await historical.getByText('逐局记录与镜像种子', { exact: true }).focus();
  await page.keyboard.press('Enter');
  await historical.getByText('种子 71 · 1600 步', { exact: true }).waitFor();
  await page.screenshot({
    path: 'artifacts/training-web/fixture-mobile.png',
    fullPage: true,
  });
  state = {
    ...state,
    session: 'restarted-service',
    revision: 0,
    run: null,
    state: 'idle',
    running: false,
    stats: {},
    sequence: 0,
    evaluation: { state: 'failed', started_at: now, error: '合成评测失败' },
    history_evaluation: null,
  };
  await page.locator('#run-name').waitFor();
  await page.locator('#recipe').selectOption('comparison');
  assert.equal(
    Number(await page.locator('#learning_rate').inputValue()),
    schema.comparison.learning_rate,
  );
  assert.equal(await page.locator('#reply_interval').count(), 1);
  await page.locator('#recipe').selectOption('classic');
  assert.equal(
    Number(await page.locator('#learning_rate').inputValue()),
    schema.defaults.learning_rate,
  );
  assert.equal(await page.locator('#reply_interval').count(), 0);
  assert.equal(await page.getByRole('button', { name: '开始训练', exact: true }).isEnabled(), true);
  assert.equal(await page.locator('.trend-line').count(), 0);
  await page.getByRole('alert').filter({ hasText: '合成评测失败' }).waitFor();
  assert.match(await historical.innerText(), /下一次历史归档后开始对比/);
  console.log(
    '图表平滑、原始线、时间范围、键盘读数、桌面/手机布局、参数草稿和服务重启重连：通过（合成数据）。',
  );
} finally {
  await browser.close();
}
