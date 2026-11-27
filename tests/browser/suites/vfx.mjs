import assert from 'node:assert/strict';
import { rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'esbuild';
import { gameplayScenarios } from '../fixtures/scenarios.ts';
import { maybeScreenshot, openFile, testContext } from '../support/harness.mjs';

export async function run({ browser, screenshotDir, record, errors, network, trackPage }) {
  // 在内存中打包特效工坊，仅写入临时目录并在结束时清理。
  const previewBuild = await build({
    entryPoints: ['scripts/vfx/preview.tsx'],
    bundle: true,
    write: false,
    outdir: 'vfx',
    format: 'iife',
    platform: 'browser',
    minify: true,
    define: { 'process.env.NODE_ENV': '"production"' },
  });
  const css = previewBuild.outputFiles.find((f) => f.path.endsWith('.css')).text;
  const js = previewBuild.outputFiles.find((f) => f.path.endsWith('.js')).text;
  const previewFile = join(tmpdir(), `haojie-vfx-preview-${process.pid}.html`);
  await writeFile(
    previewFile,
    `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>浩劫 · 特效工坊</title><style>body{margin:0}${css}</style><div id="root"></div><script>${js.replace(/<\/script/gi, '<\\/script')}</script></html>`,
  );

  const archerScenario = gameplayScenarios().archer;
  const context = await testContext(
    browser,
    { viewport: { width: 1280, height: 1000 }, reducedMotion: 'no-preference' },
    { errors, network },
  );
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(7000);
    trackPage(page);
    const button = (name) => page.getByRole('button', { name, exact: true });
    const sample = async (name) => {
      await button(name).click();
      await button('播放动作').click();
    };

    await openFile(page, previewFile);
    await sample('射手箭矢');
    assert.equal(await page.locator('[data-fx=arrow]').count(), 1);
    const flight = () =>
      page.locator('[data-fx=arrow] animateMotion').evaluate((node) => {
        const m = node.parentElement.getCTM();
        return { x: m.e, y: m.f };
      });
    const p0 = await flight();
    await page.waitForTimeout(140);
    const p1 = await flight();
    assert.ok(
      Math.hypot(p1.x - p0.x, p1.y - p0.y) > 5,
      'projectile must actually move, not finish before insertion',
    );
    // 冻结动画仅用于人工审查截图，不断言精确像素。
    if (screenshotDir) {
      await page.evaluate(() => {
        document.querySelector('.effects-layer').pauseAnimations();
        for (const a of document.getAnimations()) a.pause();
      });
      await maybeScreenshot(page, screenshotDir, 'vfx-arrow.png');
      await page.evaluate(() => document.querySelector('.effects-layer').unpauseAnimations());
    }
    record('arrow follows a moving SVG path even when mounted into a persistent SVG');

    for (const [name, kind, stage] of [
      ['近身斩击', 'slash'],
      ['赤焰重炮', 'cannon'],
      ['爆弹区域', 'bomb'],
      ['钩子牵引', 'hook'],
      ['策反施加', 'conversion', 'apply'],
      ['策反兑现', 'conversion', 'trigger'],
      ['处决施加', 'execution', 'apply'],
      ['处决触发', 'execution', 'trigger'],
      ['金身挡下', 'ward', 'blocked'],
      ['烈焰风暴', 'storm'],
      ['风暴再临', 'storm'],
      ['十字浩劫', 'cross'],
      ['法术反制', 'counter', 'blocked'],
    ]) {
      await sample(name);
      assert.ok(
        await page.locator(`[data-fx=${kind}]${stage ? `[data-stage=${stage}]` : ''}`).count(),
      );
      if (name === '钩子牵引') {
        assert.equal(
          await page.locator('[data-fx=hook] .vfx-contact').getAttribute('transform'),
          'translate(450 450)',
          'hook contact stays at the old victim square',
        );
        assert.equal(
          await page.locator('[data-fx=hook] .vfx-arrival').getAttribute('transform'),
          'translate(350 550)',
          'arrival is a distinct marker at the completed relocation square',
        );
      }
      if (name === '法术反制')
        assert.equal(await page.locator('[data-fx=bomb], [data-fx=damage]').count(), 0);
      if (name === '金身挡下') assert.equal(await page.locator('[data-fx=damage]').count(), 0);
      if (
        screenshotDir &&
        ['赤焰重炮', '爆弹区域', '策反施加', '烈焰风暴', '十字浩劫'].includes(name)
      ) {
        await page.waitForTimeout(name === '赤焰重炮' ? 340 : 200);
        await maybeScreenshot(page, screenshotDir, `vfx-${kind}.png`);
      }
    }
    record(
      'representative real-rule actions distinguish range, shape, pending seals, successful triggers and blocks',
    );

    // 以程序方式连续点击，避免 Playwright 为动画可操作性等待而改变时序。
    await button('近身斩击').click();
    await button('播放动作').evaluate((b) => {
      b.click();
      b.click();
    });
    assert.equal(await page.locator('[data-fx-batch]').count(), 2);
    await button('播放动作').evaluate((b) => {
      for (let n = 0; n < 30; n++) b.click();
    });
    assert.ok((await page.locator('[data-fx-batch]').count()) <= 4);
    assert.ok((await page.locator('[data-fx]').count()) <= 96);
    await button('复位 / 取消').click();
    assert.equal(await page.locator('[data-fx]').count(), 0);
    record('bursts coexist, have bounded work, and cancel without stale effects');

    await page.emulateMedia({ reducedMotion: 'reduce' });
    await sample('射手箭矢');
    assert.equal(await page.locator('animateMotion').count(), 0);
    assert.ok(await page.locator('.vfx-number').isVisible());
    const animations = await page
      .locator('.board')
      .evaluate(
        (node) =>
          node.getAnimations({ subtree: true }).filter((a) => a.playState === 'running').length,
      );
    assert.equal(animations, 0);
    await page.setViewportSize({ width: 390, height: 844 });
    await sample('爆弹区域');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await maybeScreenshot(page, screenshotDir, 'vfx-mobile-reduced.png');
    record('reduced motion retains numbers and area, has no moving projectiles, and fits mobile');

    await page.emulateMedia({ reducedMotion: 'no-preference' });
    await page.setViewportSize({ width: 1440, height: 1080 });
    await openFile(page, 'dist/index.html');
    const archerUpload = {
      name: 'archer.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(archerScenario)),
    };
    await page.locator('input[type=file]').setInputFiles(archerUpload);
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    const cell = (x, y) => page.locator(`[data-cell="${x},${y}"]`);
    await cell(3, 4).click();
    await button('攻击').click();
    await cell(3, 6).click();
    assert.match(await cell(3, 6).getAttribute('aria-label'), /60生命/);
    const first = await page.locator('[data-fx-batch]').first().getAttribute('data-fx-batch');
    await cell(5, 4).click();
    assert.equal(
      await page.locator(`[data-fx-batch="${first}"]`).count(),
      1,
      'second shot must not erase first shot',
    );
    assert.match(await cell(5, 4).getAttribute('aria-label'), /60生命/);
    await button('悔棋').click();
    assert.equal(await page.locator('[data-fx]').count(), 0);
    assert.match(await cell(5, 4).getAttribute('aria-label'), /70生命/);
    await button('重做').click();
    assert.equal(
      await page.locator('[data-fx]').count(),
      0,
      'redo replaces a snapshot, not an old animation',
    );
    await page.locator('input[type=file]').setInputFiles(archerUpload);
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    assert.equal(await page.locator('[data-fx]').count(), 0);
    await cell(3, 4).click();
    await button('攻击').click();
    await cell(3, 6).click();
    await page.waitForTimeout(1800);
    assert.equal(
      await page.locator('[data-fx]').count(),
      0,
      'independent expiry releases DOM without further input',
    );
    record(
      'production commands settle immediately; second shot, undo, redo, import and expiry are safe',
    );
  } finally {
    await context.close();
    await rm(previewFile).catch(() => {});
  }
}
