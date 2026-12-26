import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

export const renderOnly = process.env.HAOJIE_RENDER_ONLY === '1';

export function launchBrowser() {
  return chromium.launch({
    executablePath:
      process.env.BROWSER_PATH ||
      (existsSync('/usr/bin/chromium') ? '/usr/bin/chromium' : undefined),
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
}

export async function testContext(browser, options, { errors, network }, origin) {
  const context = await browser.newContext(options);
  context.on('weberror', (event) => errors.push(event.error().message));
  await context.route(
    (url) => ['http:', 'https:'].includes(url.protocol) && url.origin !== origin,
    (route) => {
      network.push(route.request().url());
      return route.abort();
    },
  );
  if (!origin) await context.setOffline(true);
  return context;
}

export async function openFile(page, file = 'dist/index.html') {
  if (renderOnly) await page.setContent(await readFile(file, 'utf8'));
  else await page.goto(pathToFileURL(resolve(file)).href);
}

/** 拦截应用导出的 JSON Blob，避免测试在本地连续触发真实下载节流。 */
export async function installExportProbe(page) {
  await page.evaluate(() => {
    if (window.__hjExportInstalled) return;
    window.__hjExportInstalled = true;
    const original = URL.createObjectURL.bind(URL);
    URL.createObjectURL = (blob) => {
      if (blob instanceof Blob && blob.type === 'application/json')
        blob.text().then((text) => (window.__hjExport = text));
      return original(blob);
    };
  });
}

/** 构造统一的游戏页面驱动：选格、按钮、内存存档导入与零等待导出读取。 */
export function createGameDriver(page) {
  const button = (name) => page.getByRole('button', { name, exact: true });
  const cell = (x, y) => page.locator(`[data-cell="${x},${y}"]`);

  async function readSession() {
    await page.evaluate(() => (window.__hjExport = null));
    await button('导出存档').click();
    await page.waitForFunction(() => window.__hjExport !== null);
    return JSON.parse(await page.evaluate(() => window.__hjExport));
  }

  async function readState() {
    return (await readSession()).present;
  }

  async function loadSession(session, { verify = true, name = 'scenario.json' } = {}) {
    await page.locator('input[type=file]').setInputFiles({
      name,
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(session)),
    });
    // 等待导入回调清空文件输入框，避免在旧局面尚未替换前导出。
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    if (!verify) return;
    for (let n = 0; n < 8; n++) {
      const actual = await readState();
      try {
        assert.deepEqual(actual, session.present);
        return;
      } catch {
        if (n === 7) assert.deepEqual(actual, session.present);
        await page.waitForTimeout(40);
      }
    }
  }

  async function waitForState(predicate, max = 1500) {
    let current;
    for (let n = 0; n < max; n++) {
      // 先等待存储变化，命中后仍经真实导出按钮验收，避免展示等待期间不断触发下载。
      current = renderOnly
        ? await readSession()
        : await page.evaluate(() => JSON.parse(localStorage.getItem('haojie.session.v2')));
      if (current && predicate(current)) {
        const exported = await readSession();
        if (predicate(exported)) return exported;
      }
      await page.waitForTimeout(90);
    }
    assert.fail(`State condition not reached: ${JSON.stringify(current?.present).slice(0, 800)}`);
  }

  async function cancel() {
    if (await button('取消当前操作').count()) await button('取消当前操作').click();
  }

  async function dismiss() {
    if (await button('关闭提示').count()) await button('关闭提示').click();
  }

  return { button, cell, readSession, readState, loadSession, waitForState, cancel, dismiss };
}

/** 仅在显式要求产出截图（如 CI 或 --screenshots）时写盘。 */
export async function maybeScreenshot(page, screenshotDir, filename, options = { fullPage: true }) {
  if (!screenshotDir) return;
  await mkdir(screenshotDir, { recursive: true });
  await page.screenshot({ ...options, path: join(screenshotDir, filename) });
}
