import assert from 'node:assert/strict';
import { aiScenarios } from '../fixtures/scenarios.ts';
import {
  createGameDriver,
  installExportProbe,
  maybeScreenshot,
  openFile,
  testContext,
} from '../support/harness.mjs';

/** 验证宽屏工作台与窄屏/嵌入式容器的布局契约。 */
async function verifyWorkbench(page, driver, scenarios, screenshotDir) {
  const { button, loadSession } = driver;
  const measurements = [];

  async function measure(label) {
    await page.waitForTimeout(100); // 测量前等待导入及持久化反馈稳定。
    const dismiss = button('关闭提示');
    if (await dismiss.count()) await dismiss.click();
    await page.evaluate(
      () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
    );
    const result = await page.evaluate(() => {
      const box = (selector) => {
        const el = document.querySelector(selector);
        const r = el.getBoundingClientRect();
        return {
          x: r.x,
          y: r.y,
          width: r.width,
          height: r.height,
          right: r.right,
          bottom: r.bottom,
        };
      };
      const board = document.querySelector('.board');
      const cells = [...board.querySelectorAll('[data-cell]')].map((el) => {
        const r = el.getBoundingClientRect();
        // 排除通过裁切棋盘伪装“无滚动条”的情况。
        const center = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        return {
          visible: r.x >= 0 && r.y >= 0 && r.right <= innerWidth + 1 && r.bottom <= innerHeight + 1,
          hit: center === el || el.contains(center),
          width: r.width,
          height: r.height,
        };
      });
      return {
        viewport: [innerWidth, innerHeight],
        scroll: [
          document.documentElement.scrollWidth,
          document.documentElement.scrollHeight,
          scrollX,
          scrollY,
        ],
        board: box('.board'),
        shell: box('.board-shell'),
        stage: box('.board-viewport'),
        app: box('.game-container'),
        commands: box('.command-bar'),
        hint: box('.instruction-bar'),
        save: box('.save-tools'),
        cells,
      };
    });
    const [w, h] = result.viewport;
    assert.ok(
      result.scroll[0] <= w + 1 && result.scroll[1] <= h + 1,
      `${label}: page overflow ${JSON.stringify(result.scroll)}`,
    );
    assert.ok(result.scroll[2] === 0 && result.scroll[3] === 0, `${label}: page was scrolled`);
    assert.equal(result.cells.length, 117);
    assert.ok(
      result.cells.every((c) => c.visible && c.hit),
      `${label}: every board square must be visible and hit-testable`,
    );
    assert.ok(
      result.cells.every((c) => Math.abs(c.width - c.height) < 1),
      `${label}: cells must stay square`,
    );
    for (const key of ['shell', 'commands', 'hint', 'save']) {
      const b = result[key];
      assert.ok(
        b.y >= 0 && b.bottom <= h + 1 && b.x >= 0 && b.right <= w + 1,
        `${label}: ${key} clipped`,
      );
    }
    assert.ok(result.app.width >= w - 1, `${label}: workbench must use the full horizontal space`);
    const maxGridHeight = Math.min(result.stage.height - 74, ((result.stage.width - 36) * 13) / 9);
    assert.ok(
      Math.abs(result.board.height - maxGridHeight) < 2,
      `${label}: unnecessary space reserved around board`,
    );
    measurements.push({
      label,
      viewport: result.viewport,
      board: result.board,
      scroll: result.scroll,
    });
    return result;
  }

  await button('新对局').click();
  await page.getByRole('radio', { name: '同屏双人', exact: true }).check();
  await button('载入演示棋局').click();
  if (await button('关闭提示').count()) await button('关闭提示').click();
  // 覆盖 1100/1280 关键断点边界、最小高度与常规/超宽屏视口。
  for (const [w, h] of [
    [1100, 600],
    [1101, 900],
    [1279, 900],
    [1280, 900],
    [1366, 768],
    [1440, 900],
    [1920, 1080],
    [3440, 1440],
  ]) {
    await page.setViewportSize({ width: w, height: h });
    await measure('populated-local');
  }

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.locator('[data-cell="6,6"]').click();
  assert.ok(await page.locator('.ability-copy').isVisible());
  await button('攻击').click();
  await measure('expanded-inspector-and-targeting');
  await page.locator('.hand-scroll').hover();
  await page.mouse.wheel(0, 900);
  await page.waitForTimeout(160);
  await measure('sidebar-scroll-leaves-board-fixed');
  const scrollTop = await page.locator('.hand-scroll').evaluate((el) => el.scrollTop);
  assert.ok(scrollTop > 0, 'Long hand and log should scroll locally');
  await page.locator('.hand-scroll').evaluate((el) => (el.scrollTop = 0));
  await maybeScreenshot(page, screenshotDir, 'workbench-desktop.png', { fullPage: false });

  // 真实结束局面的存档不能撑高页面或遮挡棋盘。
  const victory = structuredClone(scenarios['response']);
  victory.match.mode = 'local';
  victory.present.winner = 1;
  victory.present.bases[2] = 0;
  await loadSession(victory, { verify: false, name: 'victory.json' });
  await page.locator('.victory-banner').waitFor();
  if (await button('关闭提示').count()) await button('关闭提示').click();
  await page.setViewportSize({ width: 1100, height: 600 });
  await measure('victory');

  await button('新对局').click();
  await page.getByRole('radio', { name: '人机对战', exact: true }).check();
  await page.getByLabel('你的阵营').selectOption('1');
  await button('开始正式对局').click();
  if (await button('关闭提示').count()) await button('关闭提示').click();
  await measure('ai-summon');

  await loadSession(scenarios['human-reaction'], { verify: false, name: 'human-reaction.json' });
  if (await button('关闭提示').count()) await button('关闭提示').click();
  await measure('human-reaction');

  await button('新对局').click();
  await page.getByRole('radio', { name: '同屏双人', exact: true }).check();
  await button('载入演示棋局').click();
  if (await button('关闭提示').count()) await button('关闭提示').click();
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.locator('[data-cell="6,6"]').click();
  await maybeScreenshot(page, screenshotDir, 'workbench-laptop.png', { fullPage: false });

  // 紧凑宽度继续使用自然文档流，不锁住应用或全局溢出。
  for (const width of [1099, 900, 820, 390]) {
    await page.setViewportSize({ width, height: 844 });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1),
      `compact overflow ${width}`,
    );
    await button('新对局').click();
    await button('关闭弹窗').click();
  }

  // 公开组件响应自身容器宽度，而非宽屏宿主的视口宽度。
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.locator('.hj-game').evaluate((el) => (el.style.width = '780px'));
  await page.waitForTimeout(100);
  assert.ok(await page.locator('.board').evaluate((el) => el.getBoundingClientRect().right <= 780));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  await page.locator('.hj-game').evaluate((el) => {
    el.style.width = '';
    el.style.setProperty('--haojie-height', '700px');
  });
  await measure('host-provided-height');
  const shellBox = await page.locator('.board-shell').boundingBox();
  assert.ok(shellBox.y + shellBox.height <= 700);
  await page.locator('.hj-game').evaluate((el) => el.style.removeProperty('--haojie-height'));
  return measurements;
}

/** 观察公开格标签及导出存档，验证 AI 展示节奏与取消行为。 */
async function verifyPacing({ page, driver, scenarios, record }) {
  const { button, readSession, waitForState, loadSession } = driver;
  const load = (name) => loadSession(scenarios[name], { verify: false, name: `${name}.json` });
  const report = { firstActionMs: 0, attackIntervalsMs: [], cancellation: [] };
  const ready = () => page.getByText('AI准备行动…', { exact: true }).waitFor();
  const initial = scenarios['pacing'];

  await page.evaluate(() => {
    window.pacingHits = [];
    window.pacingStarted = performance.now();
    let last = '70';
    window.pacingObserver = new MutationObserver(() => {
      const text = document.querySelector('[data-cell="4,8"]')?.getAttribute('aria-label') ?? '';
      const hp = text.includes('路障') ? text.match(/(\d+)生命/)?.[1] : null;
      if (hp && hp !== last) {
        window.pacingHits.push({ time: performance.now(), hp: Number(hp) });
        last = hp;
      }
    });
    window.pacingObserver.observe(document.querySelector('.board'), {
      attributes: true,
      attributeFilter: ['aria-label'],
      subtree: true,
    });
  });

  try {
    await load('pacing');
    // 即使决策已经算好或来自缓存，也不能立刻执行。
    await ready();
    assert.deepEqual((await readSession()).present, initial.present);
    await page.waitForFunction(() => window.pacingHits.length >= 3, null, { timeout: 15000 });
    const { hits, start } = await page.evaluate(() => ({
      hits: window.pacingHits,
      start: window.pacingStarted,
    }));
    report.firstActionMs = Math.round(hits[0].time - start);
    report.attackIntervalsMs = hits.slice(1).map((hit, n) => Math.round(hit.time - hits[n].time));
    assert.ok(report.firstActionMs >= 1400, 'AI must leave time to notice its first decision');
    assert.ok(
      report.attackIntervalsMs.every((ms) => ms >= 1250),
      'Repeated/cached attacks must leave hit effects readable instead of flashing through',
    );

    // 验证取消已计划的落子，不仅取消进行中的 Worker 计算。
    await ready();
    await button('暂停AI').click();
    const paused = await readSession();
    await page.waitForTimeout(1800);
    assert.deepEqual(await readSession(), paused);
    report.cancellation.push('pause during ready-to-act wait');
    await button('继续AI').click();
    await waitForState((s) => s.commands.length > paused.commands.length);
    await button('暂停AI').click();
    record('AI opening and cached attacks are paced; a ready action is cancellable and resumes');

    await load('pacing');
    await ready();
    const dialogSnapshot = await readSession();
    await button('新对局').click();
    await page.waitForTimeout(1800);
    await button('关闭弹窗').click();
    assert.deepEqual(await readSession(), dialogSnapshot);
    await button('新对局').click();
    await page.getByRole('radio', { name: '同屏双人', exact: true }).check();
    await button('开始正式对局').click();
    const replaced = await readSession();
    await page.waitForTimeout(1800);
    assert.deepEqual(await readSession(), replaced);
    report.cancellation.push('dialog and new match during ready-to-act wait');

    await load('pacing');
    const logReference = page
      .locator('.battle-log')
      .getByRole('link', { name: '独行侠', exact: true })
      .first();
    await logReference.waitFor();
    await ready();
    const referenceSnapshot = await readSession();
    await logReference.click();
    await page
      .getByRole('dialog', { name: '独行侠', exact: true })
      .getByRole('link', { name: '休眠', exact: true })
      .click();
    const keyword = page.getByRole('dialog', { name: '疲劳／休眠 · 状态与特性', exact: true });
    await keyword.waitFor();
    await page.waitForTimeout(1800);
    await keyword.getByRole('button', { name: '返回上一介绍' }).click();
    await button('关闭弹窗').click();
    assert.deepEqual(await readSession(), referenceSnapshot);
    await waitForState(
      (s) => JSON.stringify(s.present) !== JSON.stringify(referenceSnapshot.present),
    );
    report.cancellation.push('单位与词条介绍及嵌套返回保持AI暂停，关闭后恢复');

    await load('pacing');
    await ready();
    await load('human-reaction');
    const imported = await readSession();
    await page.waitForTimeout(1800);
    assert.deepEqual(await readSession(), imported);
    report.cancellation.push('import while a previous match has a pending action');

    await load('response');
    const humanDecision = await readSession();
    await button('结束回合').click();
    await ready();
    await button('悔棋').click();
    assert.deepEqual((await readSession()).present, humanDecision.present);
    await page.waitForTimeout(1800);
    assert.deepEqual((await readSession()).present, humanDecision.present);
    report.cancellation.push('undo during ready-to-act wait');
    record('presentation waits are invalidated by dialogs, new games, import and human undo');
    return report;
  } finally {
    await page.evaluate(() => window.pacingObserver?.disconnect());
  }
}

export async function run({
  browser,
  renderOnly,
  screenshotDir,
  record,
  errors,
  network,
  trackPage,
}) {
  const scenarios = aiScenarios();
  const context = await testContext(
    browser,
    {
      viewport: { width: 1440, height: 1080 },
      acceptDownloads: true,
      reducedMotion: 'reduce',
    },
    { errors, network },
  );
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(10000);
    trackPage(page);
    await openFile(page);
    await page.getByRole('gridcell').first().waitFor();
    await installExportProbe(page);
    const driver = createGameDriver(page);
    const { button, readSession, waitForState, loadSession } = driver;
    const load = (name) => loadSession(scenarios[name], { verify: false, name: `${name}.json` });

    const layoutMeasurements = await verifyWorkbench(page, driver, scenarios, screenshotDir);
    record(
      'wide workbench fits all 117 square cells and controls without page scrolling; sidebars scroll independently',
    );

    await page.setViewportSize({ width: 1440, height: 1080 });

    // 四档开局相互独立，极难所在页面继续覆盖随后的人类操作和重做。
    async function opening(page, difficulty) {
      const { button, waitForState } = createGameDriver(page);
      await page.evaluate(() => {
        const Native = window.Worker;
        window.workerMessages = [];
        window.workerResults = 0;
        window.workerFailures = [];
        window.Worker = class extends Native {
          postMessage(message, ...args) {
            window.workerMessages.push({
              ...message,
              kernel: message.kernel instanceof WebAssembly.Module,
            });
            this.addEventListener('message', ({ data }) => {
              if (data.decision) window.workerResults++;
              if (data.error) window.workerFailures.push(data.error);
            });
            super.postMessage(message, ...args);
          }
        };
      });

      {
        await button('新对局').click();
        await page.getByRole('radio', { name: '人机对战', exact: true }).check();
        await page.getByLabel('AI难度').selectOption(difficulty);
        await page.getByLabel('你的阵营').selectOption('2');
        await page.getByPlaceholder('例如 20260907').fill('7');
        await button('开始正式对局').click();
        const save = await waitForState((s) => s.present.active === 2 && s.present.ply === 2);
        assert.equal(save.match.mode, 'ai');
        assert.equal(save.match.difficulty, difficulty);
        assert.equal(save.match.human, 2);
        assert.ok(save.present.units.length > 0);
        assert.equal(
          save.present.hands[1].some(
            (c) => typeof c.kind === 'number' && ![8, 17, 18, 22, 25].includes(c.kind),
          ),
          false,
        );
      }

      const status = await page.evaluate(() => ({
        messages: window.workerMessages,
        results: window.workerResults,
        failures: window.workerFailures,
      }));
      assert.deepEqual(status.failures, []);
      assert.ok(
        status.results > 0 && status.messages.every((m) => m.kernel && m.difficulty === difficulty),
      );
      return status.messages;
    }
    const messages = (
      await Promise.all(
        ['easy', 'medium', 'hard', 'extreme'].map(async (difficulty) => {
          if (difficulty === 'extreme') return opening(page, difficulty);
          const other = await testContext(
            browser,
            { viewport: { width: 1440, height: 1080 }, reducedMotion: 'reduce' },
            { errors, network },
          );
          try {
            const tab = await other.newPage();
            await openFile(tab);
            await installExportProbe(tab);
            return await opening(tab, difficulty);
          } finally {
            await other.close();
          }
        }),
      )
    ).flat();
    const extreme = messages.filter((m) => m.difficulty === 'extreme');
    assert.ok(extreme.length >= 2);
    assert.ok(extreme.every((m) => m.limits.mode === 'timed' && m.limits.milliseconds === 5000));
    assert.ok(
      messages.length > 0,
      'Production build must use its inline worker, not only fallback',
    );
    assert.ok(
      messages.every(
        (m) =>
          m.observation &&
          !('rng' in m.observation) &&
          !('seed' in m.observation) &&
          !('log' in m.observation),
      ),
    );
    record(
      'all four modes finish AI opening through the inline offline Worker without receiving true RNG',
    );

    await button('普通召唤').click();
    await button('普通召唤').click();
    const drawn = await readSession();
    await button('完成召唤，开始行动').click();
    await button('悔棋').click();
    await button('继续AI').click();
    await button('悔棋').click();
    await button('重做').click();
    assert.deepEqual(await readSession(), drawn);
    assert.ok(await button('重做').isDisabled());
    record('继续 AI 后再悔棋与重做，已经丢弃的旧命令不会恢复');

    const verifyEndTurnValue = async (backend) => {
      await load('synthesis');
      const synthesized = await waitForState((s) => s.present.active === 2);
      assert.equal(synthesized.present.units.filter((u) => u.kind === 'u22').length, 0);
      assert.ok(synthesized.present.units.some((u) => u.kind === 'citadel'));
      assert.ok(synthesized.commands.some((c) => c.type === 'synthesize'));
      record(
        `2.5 synthesis deploys its result, then completes summon and play phases through ${backend}`,
      );
      await load('end-turn-value');
      const done = await waitForState((s) => s.present.ply === 19);
      assert.equal(
        done.present.units.some((u) => u.id === 'u305'),
        false,
        'AI must collect the protected clone instead of running the cached END',
      );
      assert.ok(done.present.units.some((u) => u.owner === 2 && u.kind === 9));
      record(`recorded missed attacks are completed before END through ${backend}`);
    };

    await verifyEndTurnValue('the inline Worker');
    const pacingReport = await verifyPacing({ page, driver, scenarios, record });

    await load('thinking');
    await button('暂停AI').click();
    const frozen = await readSession();
    await page.waitForTimeout(550);
    assert.deepEqual(await readSession(), frozen);
    await maybeScreenshot(page, screenshotDir, 'ai-desktop.png');
    await button('继续AI').click();
    await waitForState((s) => s.commands.length > frozen.commands.length);
    await button('暂停AI').click();
    record('pause cancels work, leaves state stable, and continue resumes legal operations');

    await load('response');
    const before = await readSession();
    await button('结束回合').click();
    await waitForState((s) => s.present.ply >= 7 && s.present.active === 1);
    await button('悔棋').click();
    assert.deepEqual((await readSession()).present, before.present);
    await page.waitForTimeout(450);
    assert.deepEqual((await readSession()).present, before.present);
    await button('重做').click();
    assert.equal((await readSession()).present.active, 1);
    record(
      'human undo removes the complete AI response, does not immediately replay it, and redo restores it',
    );

    await load('thinking');
    const auditBefore = await page.evaluate(() => window.workerMessages.length);
    await page.waitForFunction((n) => window.workerMessages.length > n, auditBefore);
    await button('新对局').click();
    await page.getByRole('radio', { name: '同屏双人', exact: true }).check();
    await button('开始正式对局').click();
    const replaced = await readSession();
    await page.waitForTimeout(1200);
    assert.deepEqual(await readSession(), replaced);
    record('opening a dialog and replacing the match invalidates in-flight worker results');

    await load('human-reaction');
    const reaction = await readSession();
    assert.equal(reaction.present.pending[0].owner, 2);
    await page.waitForTimeout(450);
    assert.deepEqual(await readSession(), reaction);
    await button('放弃此效果').click();
    await waitForState((s) => s.present.pending.length === 0);
    record('human death reactions remain human decisions even during the computer active turn');

    if (!renderOnly) {
      await load('thinking');
      await button('暂停AI').click();
      await page.reload();
      await installExportProbe(page);
      await waitForState((s) => s.present.active === 2);
      assert.equal((await readSession()).match.difficulty, 'hard');
      record('file-origin refresh retains match settings and resumes the unfinished AI turn');
    }

    await button('新对局').click();
    await page.getByRole('radio', { name: '同屏双人', exact: true }).check();
    await button('开始正式对局').click();
    await page.evaluate(() => {
      window.Worker = function () {
        throw new Error('Worker unavailable in test host');
      };
    });
    await button('新对局').click();
    await page.getByRole('radio', { name: '人机对战', exact: true }).check();
    await page.getByLabel('你的阵营').selectOption('2');
    await page.getByLabel('AI难度').selectOption('easy');
    await button('开始正式对局').click();
    await waitForState((s) => s.present.active === 2);
    assert.match(await page.locator('.opponent-bar').innerText(), /分片/);
    record('unsupported Worker falls back to the same cooperatively scheduled planner');
    await verifyEndTurnValue('the cooperative fallback');

    await page.setViewportSize({ width: 390, height: 844 });
    await button('新对局').click();
    assert.equal(await page.getByLabel('AI难度').count(), 1);
    await maybeScreenshot(page, screenshotDir, 'ai-mobile.png');
    assert.equal(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      true,
    );
    await button('关闭弹窗').click();
    record('390px setup remains usable');
    return { layoutMeasurements, pacingReport };
  } finally {
    await context.close();
  }
}
