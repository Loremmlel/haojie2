import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { launchBrowser, testContext } from '../support/harness.mjs';

const { values } = parseArgs({
  options: { output: { type: 'string' } },
});
const screenshotDir = values.output ? resolve(values.output) : null;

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
      'import json; from training.haojie.runtime.config import TRAINING_VERSION; from training.haojie.web.settings import defaults,schema; print(json.dumps(dict(defaults=defaults(),fields=schema(),training_version=TRAINING_VERSION)))',
    ],
    { encoding: 'utf8', windowsHide: true },
  ),
);
const html = await readFile('training/haojie/web/index.html', 'utf8');
const now = Date.now() / 1000;
const deviceLoad = {
  window_seconds: 60,
  active_versions: 18,
  resident_versions: 16,
  cache_limit: 16,
  history_games_active: 25,
  cache_requests: 9640,
  cache_misses: 26,
  cache_evictions: 22,
  cache_reload_ms: 32.8,
  model_builds: 0,
  model_build_ms: 0,
  eval_share: 0.118,
  eval_limit: 0.15,
  eval_next_seconds: 7150,
  mean_batch: 9.49,
  small_frozen_share: 0.365,
  paired_requests: 431,
};
const history = Array.from({ length: 120 }, (_, i) => ({
  ...deviceLoad,
  cache_misses: i === 119 ? 26 : 135,
  id: i + 1,
  t: now - (119 - i) * 5,
  status_time: now - (119 - i) * 5 - 1,
  commands: 5000 + i * 120,
  updates: 1602 + i * 2,
  policy: 3.4 - i * 0.012 + Math.sin(i * 2) * 0.22,
  value: 0.9 - i * 0.003 + Math.sin(i * 1.7) * 0.08,
  aux: 0.3 - i * 0.001,
  cps: 25 + Math.sin(i * 0.13) * 3 + Math.sin(i * 3) * 5,
  sps: 12 + Math.sin(i * 0.13) * 2 + Math.sin(i * 2) * 3,
  cpu: 48 + Math.sin(i * 0.2) * 10,
  gpu: i === 118 ? 0 : 65 + Math.sin(i * 0.15) * 18,
  vram_busy: 42,
  gpu_watts: 312,
  ram: 2.3 + i * 0.003,
  private: 4.1 + i * 0.005,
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
    device_load: deviceLoad,
    runtime_profile: {
      interval: {
        time: now,
        seconds: 30,
        backend: 'cuda',
        graph_mode: 'cuda-graph',
        rust_every: 17,
        inference_every: 32,
        batch: {
          published: {
            batches: 20,
            requests: 800,
            p50: 32,
            p95: 64,
            timed_batches: 1,
            device_ms: 3.854,
            device_share: 0.925,
            queue_ms: 1440,
            queue_share: 0.96,
          },
          frozen_small: {
            batches: 5,
            requests: 10,
            p50: 2,
            p95: 3,
            timed_batches: 1,
            device_ms: 1.25,
            device_share: 0.075,
            queue_ms: 60,
            queue_share: 0.04,
            delivered: 4,
            service_ms: 9.5,
          },
        },
        graph: { batches: 20, reuse: 19, bucket_pairs: 100, real_pairs: 35 },
        rust: { decoder: { count: 1250, ms: 250 }, worker_wait: { count: 1, ms: 2000 } },
        host: { 'inference.wait_ready': { count: 10, ms: 150 } },
        stream: { 'training.backward': { count: 8, ms: 200 } },
      },
      events: [
        { event: 'checkpoint', time: now, ms: 77, updates: 1840 },
        { event: 'publish', time: now - 5, ms: 14, updates: 1838 },
      ],
      error: null,
    },
    updates: 1840,
    memory: { private: 4.7 * 1024 ** 3, commit_free: 16.25 * 1024 ** 3 },
    compute: {
      supervised_per_second: 9.6,
      supervised_fraction: 0.805,
      mixed_samples: 24,
      t4_samples: 60,
      t6_samples: 32,
      consistency_samples: 80,
      encodes_per_command: 14.51,
      shares: [0.12, 0.4, 0.48],
      deep_per_minute: 58,
      opening_positions: 413,
      opening_deep: 11,
      deployment_comparisons: 74,
      policy_per_minute: 1693,
      natural_per_hour: 32.5,
    },
    completed: 128,
    full_completed: 100,
    endgame_completed: 28,
    slow_commands: 25,
    fast_commands: 75,
    truncated: 16,
    trained_samples: 29440,
    active_games: 64,
    curriculum: {
      phase: 'warmup',
      simulations: 4,
      step_limit: 1,
      active_limit: 24,
      max_ply: 200,
      finished_games: 3,
      target_games: 8,
      value_samples: 20,
      target_value_samples: 64,
    },
    queued_games: 0,
    learning: {
      steps: 100,
      clipped: 35,
      terminal_samples: 208,
      terminal_games: 120,
      terminal_steps: 80,
      single_game_steps: 32,
      sum: { value: 43, terminal: 36, consistency: 5, bootstrap: 2, gradient_norm: 110 },
      interval: {
        steps: 10,
        clipped: 2,
        terminal_samples: 26,
        terminal_games: 14,
        terminal_steps: 8,
        single_game_steps: 2,
        unique_games: 5,
        mean: { value: 0.24, terminal: 0.2, consistency: 0.04, bootstrap: 0, gradient_norm: 0.84 },
        peak: { value: 0.52, terminal: 0.48, consistency: 0.06, bootstrap: 0, gradient_norm: 2.01 },
      },
    },
    replay_sources: {
      terminal: { games: 12, positions: 70, draws: 120, value_weight: 120 },
      truncated: { games: 9, positions: 54, draws: 61, value_weight: 13.25 },
      running: { games: 25, positions: 90, draws: 141, value_weight: 0 },
      course: { games: 2, positions: 9, draws: 10, value_weight: 2.5 },
    },
    value_monitor: {
      games: 2,
      brier: 0.125,
      saturated: 0.63,
      wrong99: 0.025,
      top4_share: null,
      live: { roots: 126, v: 0.02, q: -0.015, gap: 0.043 },
      deep: { games: 2, roots: 56, before: 0.1234, after: 0.0832 },
      first: { games: 0, roots: 0, before: null, after: null },
      teacher: { games: 2, draws: 18, before: 0.1681, after: 0.1172 },
      multistep: { games: 2, draws: 35, before: 0.1758, after: 0.1394 },
      calibration: { games: 1, draws: 25, before: 0.125, after: 0.121 },
      value_temperature: 1.5,
      recent: [
        {
          game: 381,
          kind: 'full',
          winner: 1,
          partial: false,
          positions: 261,
          p1: 0.9,
          brier: 0.05,
          wrong99: 0,
        },
        {
          game: 377,
          kind: 'history',
          winner: 2,
          partial: true,
          positions: 534,
          p1: 0.395,
          brier: 0.2,
          wrong99: 0.05,
        },
      ],
      error: null,
    },
  },
  running: true,
  checkpoint: true,
  sequence: 120,
  history_start: 1,
  logs: ['旧目录合成日志'],
  runs: [{ name: '界面验收样例', updated: now }],
  cpu_count: 16,
  memory_gib: 32,
  evaluation: {
    state: 'completed',
    version: 16,
    simulations: 16,
    depth: 2,
    value_temperature: 1.5,
    started_at: now,
    completed: 12,
    total: 12,
    progress: {},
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
    results: [
      {
        difficulty: 'easy',
        pair: 0,
        seed: 12345,
        learner: 1,
        winner: 1,
        steps: 200,
      },
      { difficulty: 'easy', pair: 0, seed: 12345, learner: 2, winner: 'unknown', steps: 128 },
    ],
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
    progress: {
      active: [
        { difficulty: '1536', pair: 0, learner: 2, steps: 80, ply: 11 },
        { difficulty: '512', pair: 3, learner: 1, steps: 109, ply: 14 },
      ],
      elapsed: 72,
      commands: 374,
      batches: 681,
      encodes: 2053,
      queue_wait: 8.4,
      budget_wait: 44.2,
      owner_seconds: 10.5,
      graphs: { reuse_rate: 0.952, eviction: 3 },
    },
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
    results: [
      {
        difficulty: '512',
        pair: 0,
        seed: 71,
        learner: 1,
        winner: 1,
        steps: 1600,
      },
    ],
  },
};
const recent = state.stats.runtime_profile.interval;
state.stats.runtime_profile.cumulative = {
  ...recent,
  seconds: 900,
  batch: {
    published: { ...recent.batch.published, batches: 200, requests: 8000, queue_ms: 14400 },
    frozen_small: {
      ...recent.batch.frozen_small,
      batches: 50,
      requests: 100,
      delivered: 50,
      service_ms: 175,
      queue_ms: 600,
    },
  },
  rust: { decoder: { count: 10000, ms: 3500 } },
};
const browser = await launchBrowser();
try {
  const errors = [],
    external = [];
  const context = await testContext(
    browser,
    {
      viewport: { width: 1440, height: 1080 },
      reducedMotion: 'reduce',
    },
    { errors, network: external },
    'http://127.0.0.1:48765',
  );
  const page = await context.newPage();
  await page.route('http://127.0.0.1:48765/**', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
    if (url.pathname === '/api/schema')
      return route.fulfill({
        json:
          state.session === 'restarted-service'
            ? { ...schema, training_version: '重连测试版' }
            : schema,
      });
    if (url.pathname === '/api/control') {
      const body = route.request().postDataJSON();
      if (state.state === 'recovering') {
        assert.equal(body.action, 'stop');
        state = { ...state, state: 'saved', running: false, revision: state.revision + 1 };
        return route.fulfill({ json: { ...state, history } });
      }
      if (body.action === 'select') {
        assert.equal(body.name, state.run);
        state = { ...state, history_start: state.sequence + 1, revision: state.revision + 1 };
        return route.fulfill({ json: { ...state, history: [] } });
      }
      assert.equal(body.action, 'apply');
      assert.equal(body.revision, state.revision);
      assert.equal(body.since, state.sequence);
      assert.deepEqual(Object.keys(body.config), ['workers']);
      state = { ...state, state: 'restarting', revision: state.revision + 1 };
      const { evaluation, history_evaluation, ...receipt } = state;
      await route.fulfill({ json: { ...receipt, history: [] } });
      setTimeout(() => {
        state = {
          ...state,
          state: 'running',
          config: { ...state.config, ...body.config },
          revision: state.revision + 1,
        };
      }, 250);
      return;
    }
    return route.fulfill({
      json: {
        ...state,
        history: history.filter(
          (p) =>
            p.id >= state.history_start &&
            p.id <= state.sequence &&
            p.id > Number(url.searchParams.get('since') || 0),
        ),
      },
    });
  });
  await page.goto('http://127.0.0.1:48765/');
  await page.locator('.trend-line').first().waitFor();
  assert.match(await page.locator('.stage-track').innerText(), /纯自对弈/);
  assert.match(
    await page.getByLabel('训练阶段').innerText(),
    /冷启动 · 4 模拟 \/ 1 步 · 3\/8 终局 · 20\/64 真值位置/,
  );
  assert.match(await page.getByLabel('核心运行指标').innerText(), /开局 100 · 分叉 28 · 截断 16/);
  assert.match(await page.getByLabel('核心运行指标').innerText(), /本次有效 9\.6\/秒 · 80\.5%/);
  assert.match(await page.getByLabel('核心运行指标').innerText(), /GPU 312 W/);
  assert.equal(await page.getByRole('button', { name: /显存忙碌.*42/ }).count(), 1);
  assert.equal(await page.getByRole('button', { name: /带宽占用/ }).count(), 0);
  assert.match(await page.locator('.chart-panel').last().innerText(), /系统可提交余量 16\.25 GiB/);
  assert.equal(await page.getByRole('button', { name: /私有提交/ }).count(), 1);
  const curriculumBox = await page.getByLabel('训练阶段').boundingBox();
  assert.ok(curriculumBox && curriculumBox.height <= 24, '桌面冷启动阶段提示应保持单行');
  state.stats.curriculum = {
    ...state.stats.curriculum,
    phase: 'standard',
    simulations: 16,
    deep_fraction: 0.02,
    opening_deep_fraction: 0.04,
    critical_deep_fraction: 0.06,
    max_ply: 200,
  };
  state.stats.deep_commands = 5;
  state.stats.local_commands = 20;
  await page
    .getByLabel('训练阶段')
    .filter({ hasText: /正式 · 16 模拟 · 深 5 \/ 局部 20 \/ 快 75 · 深搜/ })
    .waitFor();
  assert.match(await page.getByRole('row', { name: /截断局/ }).innerText(), /13\.25/);
  const loss = page.getByRole('region', { name: '学习损失', exact: true });
  assert.equal(await loss.getByRole('button').count(), 3);
  assert.match(await loss.locator('.legend').innerText(), /策略[\s\S]*价值[\s\S]*辅助/);
  const learning = page.locator('summary').filter({ hasText: '学习区间诊断' });
  const counts = page.getByRole('table', { name: '学习更新与真值来源' });
  const valuesTable = page.getByRole('table', { name: '价值损失与梯度范数' });
  const cells = (table, name) =>
    table.getByRole('row', { name }).getByRole('cell').allTextContents();
  const profile = page.locator('summary').filter({ hasText: '运行时剖析' });
  await profile.click();
  const batches = page.getByRole('table', { name: '区间推理批量' });
  const frozen = batches.getByRole('row', { name: /冻结小批/ });
  assert.match(await frozen.innerText(), /计时 1 批\s+5\s+20%\s+10\s+1\.2%/);
  assert.match(await frozen.innerText(), /2 \/ 3\s+1\.25\s+7\.5%\s+60\s+4%/);
  assert.match(await frozen.innerText(), /2\.38\s+4 批/);
  assert.match(await batches.getByRole('row', { name: /当前版/ }).innerText(), /32 \/ 64/);
  assert.match(await profile.locator('..').innerText(), /平均排队 1\.85 ms/);
  const phases = page.getByRole('table', { name: '运行时阶段耗时' });
  assert.deepEqual(await cells(phases, /动作解码/), ['1,250', '250', '0.2']);
  assert.deepEqual(await cells(phases, /反向与梯度复制/), ['8', '200', '25']);
  assert.equal(await phases.getByText(/worker_wait/).count(), 0);
  const events = page.getByRole('table', { name: '最近发布与保存' });
  assert.match(await events.innerText(), /自动保存/);
  assert.match(await events.innerText(), /显存忙碌 42%/);
  const zeros = page.getByRole('table', { name: 'GPU 零值附近的训练进度' });
  assert.deepEqual(await cells(zeros, /权重发布/), ['5', '120', '2', '权重发布']);
  const profileRange = page.getByRole('combobox', { name: '剖析范围' });
  await profileRange.selectOption('cumulative');
  const total = page.getByRole('table', { name: '本次启动推理批量' });
  assert.match(await total.getByRole('row', { name: /冻结小批/ }).innerText(), /3\.5\s+50 批/);
  assert.match(await profile.innerText(), /本次启动 · cuda-graph · 9 请求\/秒/);
  assert.deepEqual(await cells(phases, /动作解码/), ['10,000', '3,500', '0.35']);
  await profileRange.selectOption('interval');
  assert.match(await frozen.innerText(), /2\.38\s+4 批/);
  if (screenshotDir) {
    await mkdir(screenshotDir, { recursive: true });
    await page
      .locator('details')
      .filter({ has: profile })
      .screenshot({
        path: join(screenshotDir, 'fixture-profile.png'),
      });
  }
  await profile.click();
  assert.match(await learning.innerText(), /最近 10 步 · 裁剪 20%/);
  assert.equal(await counts.count(), 0);
  await learning.focus();
  await page.keyboard.press('Enter');
  assert.deepEqual(await cells(counts, /梯度裁剪率/), ['20%', '35%']);
  assert.deepEqual(await cells(counts, /真值样本/), ['26 / 8', '208 / 80']);
  assert.deepEqual(await cells(counts, /批均真值局数/), ['1.4', '1.2']);
  assert.deepEqual(await cells(counts, /真值单局率/), ['25%', '40%']);
  assert.deepEqual(await cells(valuesTable, /价值合计/), ['0.24', '0.52', '0.43']);
  assert.deepEqual(await cells(valuesTable, /终局/), ['0.2', '0.48', '0.36']);
  assert.deepEqual(await cells(valuesTable, /在途一致性/), ['0.04', '0.06', '0.05']);
  assert.deepEqual(await cells(valuesTable, /截断自举/), ['0', '0', '0.02']);
  assert.deepEqual(await cells(valuesTable, /裁剪前范数/), ['0.84', '2.01', '1.1']);
  await page.keyboard.press('Enter');
  const monitor = page.getByRole('region', { name: '价值校准', exact: true });
  const costs = page.getByRole('region', { name: '搜索算力与产出', exact: true });
  assert.match(await costs.innerText(), /开局深搜\s*11 \/ 413/);
  assert.match(await costs.innerText(), /落点对照\s*74/);
  const load = page.getByRole('region', { name: '推理与评测', exact: true });
  assert.match(await load.innerText(), /缓存未命中 26/);
  assert.match(await load.innerText(), /11\.8% \/ 15%/);
  assert.match(await load.innerText(), /建模 0 次/);
  assert.match(await load.innerText(), /平均批量 9\.49 · 冻结小批占比 36\.5% · 同轮预取 431 次/);
  assert.match(await monitor.innerText(), /2\.5%/);
  assert.match(await monitor.innerText(), /-0\.015/);
  assert.match(await monitor.innerText(), /叶估值温度 1\.5/);
  assert.ok((await page.locator('.stage-track').innerText()).includes(schema.training_version));
  assert.match(await monitor.innerText(), /深搜混合 24 \/ 80/);
  assert.match(await monitor.innerText(), /t\+4 覆盖 75%/);
  assert.match(await monitor.innerText(), /t\+6 覆盖 40%/);
  assert.match(await monitor.innerText(), /延长回传 · 2 局 35 次抽样 · Brier 0\.1758 → 0\.1394/);
  assert.match(await monitor.innerText(), /在途校准 · 1 局 25 次抽样 · Brier 0\.125 → 0\.121/);
  assert.match(await monitor.innerText(), /0\.1681 → 0\.1172/);
  assert.match(await monitor.getByRole('row', { name: /全部深搜/ }).innerText(), /0\.0832/);
  assert.match(await monitor.getByRole('row', { name: /回合首根/ }).innerText(), /—/);
  const games = monitor.locator('summary');
  assert.match(await games.innerText(), /误差最高 #377/);
  await games.click();
  assert.match(await monitor.getByRole('row', { name: /#377/ }).innerText(), /377\*.*历史/);
  await games.click();
  assert.match(
    await page.getByRole('region', { name: '手工 AI 对弈', exact: true }).innerText(),
    /12 \/ 12/,
  );
  // 桌面运行态默认收起参数抽屉，整屏无主文档滚动即可同览四图、回放与两类评测。
  const toggle = page.getByRole('button', { name: /参数配置/ });
  assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
  for (const [w, h] of [
    [1440, 1080],
    [1440, 900],
  ]) {
    await page.setViewportSize({ width: w, height: h });
    const box = await page.evaluate(() => ({
      sw: document.documentElement.scrollWidth,
      sh: document.documentElement.scrollHeight,
      iw: window.innerWidth,
      ih: window.innerHeight,
    }));
    assert.ok(
      box.sw <= box.iw + 1 && box.sh <= box.ih + 1,
      `一屏溢出 ${w}x${h}: ${JSON.stringify(box)}`,
    );
  }
  await page.setViewportSize({ width: 1440, height: 1080 });
  const manual = page.getByRole('region', {
    name: '手工 AI 对弈',
    exact: true,
  });
  const historical = page.getByRole('region', {
    name: '历史模型对弈',
    exact: true,
  });
  assert.match(await historical.innerText(), /75.0% \/ 78.1%/);
  assert.match(await historical.innerText(), /差异未明/);
  assert.match(await historical.innerText(), /排队 1 轮/);
  assert.match(await manual.innerText(), /下轮约 120 分钟后/);
  assert.match(await manual.innerText(), /MCTS 16\/深2 · 叶估值温度 1\.5/);
  const detail = historical.getByText(/^在弈 2 局/);
  await detail.click();
  assert.match(await historical.innerText(), /图复用 95.2% · 淘汰 3/);
  assert.match(await historical.innerText(), /模型先手 · 109 步 · 第 14 回合/);
  await detail.click();
  await manual.getByText(/^逐局记录与镜像种子/).focus();
  await page.keyboard.press('Enter');
  await page.getByText('种子 12345 · 200 步', { exact: true }).waitFor();
  assert.match(await manual.innerText(), /后手：未知/);
  await page.keyboard.press('Enter');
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
  assert.equal(await page.locator('.cursor-line').count(), 4);
  assert.match(await load.innerText(), /缓存未命中 135/);
  assert.equal(await page.locator('.chart-tooltip').count(), 1);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('.chart-tooltip').count(), 0);
  assert.equal(await page.locator('.cursor-line').count(), 0);
  assert.match(await load.innerText(), /缓存未命中 26/);
  if (screenshotDir) {
    await mkdir(screenshotDir, { recursive: true });
    await page.screenshot({
      path: join(screenshotDir, 'fixture-desktop.png'),
      fullPage: true,
    });
  }
  // 打开参数抽屉，分别验证热调项文案区分、冷参数重启提交及 Escape 收起。
  await toggle.click();
  assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
  await page.locator('#learning_rate').fill('0.0005');
  await page.locator('#evaluation_share').fill('0.12');
  await page.locator('#deep_fraction').fill('0.03');
  await page.locator('#deep_final_fraction').fill('0.1');
  await page.locator('#critical_multiplier').fill('2');
  assert.match(await page.getByLabel('搜索算力与产出').innerText(), /深 48%/);
  await page.locator('#deep_cost_limit').fill('0.45');
  assert.equal(
    await page.getByRole('button', { name: '在线热应用', exact: true }).isEnabled(),
    true,
  );
  if (screenshotDir) {
    await page.screenshot({
      path: join(screenshotDir, 'fixture-drawer.png'),
      fullPage: true,
    });
  }
  // 其他页面同时修改当前草稿字段和未编辑字段，冲突应阻止提交，其余值跟随服务端。
  state = {
    ...state,
    revision: state.revision + 1,
    config: { ...state.config, learning_rate: 0.0001, temperature: 0.4 },
  };
  await page
    .getByRole('alert')
    .filter({ hasText: /学习率已在其他页面/ })
    .waitFor();
  assert.equal(await page.locator('#temperature').inputValue(), '0.4');
  assert.equal(await page.locator('#learning_rate').inputValue(), '0.0005');
  assert.ok(await page.getByRole('button', { name: '在线热应用', exact: true }).isDisabled());
  await page.getByRole('button', { name: '撤销未应用修改', exact: true }).click();
  assert.equal(await page.locator('#learning_rate').inputValue(), '0.0001');
  const changedWorkers = schema.defaults.workers === 1 ? '2' : '1';
  await page.locator('#workers').fill(changedWorkers);
  await page.getByRole('button', { name: '保存并重启应用', exact: true }).click();
  // 等待模拟重启回到运行态，并确认新配置已通过状态轮询送达且草稿未回跳。
  await page.waitForResponse(
    async (response) => {
      if (!response.url().includes('/api/state')) return false;
      const payload = await response.json().catch(() => null);
      return payload?.revision === 3 && payload?.state === 'running';
    },
    { timeout: 10000 },
  );
  await page.waitForFunction(
    (expected) => {
      const input = document.querySelector('#workers');
      const apply = [...document.querySelectorAll('button')].find(
        (button) => button.textContent?.trim() === '应用参数',
      );
      return input?.value === expected && apply?.disabled === true;
    },
    changedWorkers,
    { timeout: 10000 },
  );
  assert.equal(await page.locator('#workers').inputValue(), changedWorkers);
  assert.equal(await page.locator('#temperature').inputValue(), '0.4');
  assert.equal(
    await page.getByRole('button', { name: '应用参数', exact: true }).isDisabled(),
    true,
  );
  await page.keyboard.press('Escape');
  assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
  await page.setViewportSize({ width: 390, height: 844 });
  await learning.click();
  await valuesTable.waitFor();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const mobileFlow = await page.evaluate(() => {
    const charts = document.querySelector('.charts-pane').getBoundingClientRect();
    const overview = document.querySelector('.overview-pane').getBoundingClientRect();
    return {
      chartsBottom: charts.bottom,
      overviewTop: overview.top,
      chartsHeight: charts.height,
    };
  });
  assert.ok(
    mobileFlow.chartsHeight > 600 && mobileFlow.chartsBottom <= mobileFlow.overviewTop + 1,
    `移动端图表区塌陷或与总览重叠: ${JSON.stringify(mobileFlow)}`,
  );
  // 有累计量但本区间没有成功更新，保留过程均值，区间分母为零处显示空值。
  state.stats.learning.interval = {
    steps: 0,
    clipped: 0,
    terminal_samples: 0,
    terminal_games: 0,
    terminal_steps: 0,
    single_game_steps: 0,
    unique_games: 0,
    mean: null,
    peak: null,
  };
  state.stats.learning_error = '合成日志写入错误';
  await learning.filter({ hasText: /最近区间暂无更新/ }).waitFor();
  assert.deepEqual(await cells(counts, /真值单局率/), ['—', '40%']);
  assert.deepEqual(await cells(valuesTable, /价值合计/), ['—', '—', '0.43']);
  await learning.click();
  await page.getByRole('alert').filter({ hasText: '合成日志写入错误' }).waitFor();
  delete state.stats.learning_error;
  await historical.getByText(/^逐局记录与镜像种子/).focus();
  await page.keyboard.press('Enter');
  await historical.getByText('种子 71 · 1600 步', { exact: true }).waitFor();
  if (screenshotDir) {
    await page.screenshot({
      path: join(screenshotDir, 'fixture-mobile.png'),
      fullPage: true,
    });
  }
  state = { ...state, state: 'recovering', running: true, revision: state.revision + 1 };
  await page.getByRole('button', { name: '取消自动恢复' }).click();
  await page.getByRole('button', { name: '继续训练' }).waitFor();
  const selector = page.locator('#run-select');
  await selector.selectOption('');
  await page.locator('#run-name').waitFor();
  assert.equal(await learning.count(), 0);
  assert.equal(await page.locator('.trend-line').count(), 0);
  assert.doesNotMatch(await manual.innerText(), /12 \/ 12/);
  assert.doesNotMatch(await page.locator('.run-log').textContent(), /旧目录合成日志/);
  await selector.selectOption(state.run);
  await page.getByRole('button', { name: '继续训练' }).waitFor();
  assert.equal(await page.locator('.trend-line').count(), 0);
  assert.equal(await learning.count(), 1);

  // 新服务已经有两次采样。客户端持有旧游标 120，须重取完整窗口及服务配置。
  state = {
    ...state,
    session: 'restarted-service',
    revision: 0,
    run: '重连样例',
    runs: [{ name: '重连样例', updated: now }],
    state: 'saved',
    running: false,
    stats: { updates: 2 },
    history_start: 1,
    sequence: 2,
    evaluation: { state: 'failed', started_at: now, error: '合成评测失败' },
    history_evaluation: null,
  };
  await page.getByRole('alert').filter({ hasText: '合成评测失败' }).waitFor();
  assert.match(await page.locator('.stage-track').innerText(), /重连测试版/);
  assert.ok((await page.locator('.trend-line').first().getAttribute('d')).includes('C'));
  await selector.selectOption('');
  await page.locator('#run-name').waitFor();
  assert.equal(await learning.count(), 0);
  assert.equal(await page.locator('#device').inputValue(), 'cuda');
  await page.locator('#device').selectOption('cpu');
  assert.equal(await page.locator('#device').inputValue(), 'cpu');
  assert.equal(
    Number(await page.locator('#learning_rate').inputValue()),
    schema.defaults.learning_rate,
  );
  assert.equal(await page.getByRole('button', { name: '开始训练', exact: true }).isEnabled(), true);
  assert.equal(await page.locator('.trend-line').count(), 0);
  assert.equal(await page.getByRole('button', { name: /显存忙碌|带宽占用/ }).count(), 0);
  assert.equal(await page.getByRole('alert').filter({ hasText: '合成评测失败' }).count(), 0);
  assert.match(await historical.innerText(), /历史对弈已关闭/);
  console.log(
    '图表平滑、原始线、时间范围、键盘读数、桌面/手机布局、参数草稿和服务重启重连：通过（合成数据）。',
  );
  assert.deepEqual(errors, []);
  assert.deepEqual(external, []);
} finally {
  await browser.close();
}
