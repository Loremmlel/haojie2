import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'esbuild';
import { gameplayScenarios } from '../fixtures/scenarios.ts';
import { testContext } from '../support/harness.mjs';

export async function run({ browser, record, errors, network, trackPage }) {
  const html = await readFile('index.html', 'utf8');
  assert.equal(html, await readFile('dist/index.html', 'utf8'));
  assert.ok(existsSync('.nojekyll'));

  const harness = await build({
    entryPoints: ['tests/browser/fixtures/host.tsx'],
    bundle: true,
    write: false,
    outdir: 'host',
    format: 'iife',
    platform: 'browser',
    define: { 'process.env.NODE_ENV': '"production"' },
  });
  const hostHtml = `<html><head><style>${harness.outputFiles.find((f) => f.path.endsWith('.css')).text}</style></head><body><div id="root"></div><script>${harness.outputFiles.find((f) => f.path.endsWith('.js')).text}</script></body></html>`;

  let release = 'first';
  const server = createServer((request, response) => {
    response.writeHead(200, {
      'content-type': 'text/html; charset=utf-8',
      'cache-control': 'no-store',
    });
    response.end(
      request.url === '/host/'
        ? hostHtml
        : html.replace('</head>', `<meta name="test-release" content="${release}"></head>`),
    );
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const tempSave = join(tmpdir(), `haojie-pages-save-${process.pid}.json`);
  const archerScenario = gameplayScenarios().archer;

  const context = await testContext(
    browser,
    {
      viewport: { width: 1440, height: 1080 },
      acceptDownloads: true,
      reducedMotion: 'reduce',
    },
    { errors, network },
    origin,
  );
  try {
    let page = await context.newPage();
    page.setDefaultTimeout(10000);
    trackPage(page);
    const exported = async () => {
      const waiting = page.waitForEvent('download');
      await page.getByRole('button', { name: '导出存档', exact: true }).click();
      const download = await waiting;
      await download.saveAs(tempSave);
      return JSON.parse(await readFile(tempSave, 'utf8'));
    };

    await page.goto(origin + '/haojie2/');
    await page.getByRole('gridcell').first().waitFor();
    assert.equal(await page.getByRole('gridcell').count(), 117);
    await page.locator('input[type=file]').setInputFiles({
      name: 'archer.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(archerScenario)),
    });
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    const first = await exported();
    assert.equal(first.present.phase, 'play');
    await page.locator('[data-cell="3,4"]').click();
    await page.getByRole('button', { name: '攻击', exact: true }).click();
    await page.locator('[data-cell="3,6"]').click();
    const playing = await exported();
    assert.ok(playing.commands.length > 0);
    assert.equal(playing.format, 'haojie-record-v1');
    assert.equal(playing.past, undefined);
    record('main/root HTML serves the game at a project subpath, not README');

    release = 'second';
    await page.close();
    page = await context.newPage();
    page.setDefaultTimeout(10000);
    trackPage(page);
    await page.goto(origin + '/haojie2/');
    await page.getByRole('gridcell').first().waitFor();
    assert.equal(await page.locator('meta[name=test-release]').getAttribute('content'), 'second');
    assert.deepEqual(await exported(), playing);
    assert.match(await page.locator('[data-cell="3,6"]').getAttribute('aria-label'), /60生命/);
    await page.getByRole('button', { name: '悔棋', exact: true }).click();
    assert.deepEqual((await exported()).present, first.present);
    record('replacement HTML and a reopened tab retain the full match and undo history');

    const raw = '{broken-old-save';
    await page.evaluate((value) => localStorage.setItem('haojie.session.v2', value), raw);
    await page.reload();
    await page.getByRole('heading', { name: '浩劫3.0', exact: true }).waitFor();
    assert.equal(await page.evaluate(() => localStorage.getItem('haojie.session.v2')), raw);
    assert.match(await page.locator('.log-footer').innerText(), /暂停/);
    await page.getByRole('button', { name: '新对局', exact: true }).click();
    await page.getByRole('button', { name: '开始正式对局', exact: true }).click();
    const newSave = await exported();
    assert.equal(
      JSON.parse(await page.evaluate(() => localStorage.getItem('haojie.session.v2'))).format,
      newSave.format,
    );
    record('unreadable stored data is not overwritten until the player explicitly starts anew');

    await page.goto(origin + '/host/');
    await page.waitForFunction(() => window.testStates?.length === 2);
    const games = page.locator('.hj-game');
    const left = games.nth(0);
    const right = games.nth(1);
    assert.equal(await games.count(), 2);
    const initial = await page.evaluate(() => window.testStates);
    await left.locator('[data-cell="3,5"]').click();
    await left.getByRole('button', { name: '移动', exact: true }).click();
    await left.locator('[data-cell="2,5"]').click();
    const moved = await page.evaluate(() => window.testStates);
    assert.notDeepEqual(moved[0], initial[0]);
    assert.deepEqual(moved[1], initial[1]);
    await right.locator('[data-cell="3,5"]').focus();
    await page.keyboard.press('Control+z');
    assert.deepEqual(await page.evaluate(() => window.testStates), moved);
    await page.locator('#host-button').focus();
    await page.keyboard.press('Control+z');
    assert.deepEqual(await page.evaluate(() => window.testStates), moved);
    await left.getByRole('button', { name: '悔棋', exact: true }).focus();
    await page.keyboard.press('Control+z');
    assert.deepEqual(await page.evaluate(() => window.testStates), initial);
    record('two embedded games keep state and shortcuts isolated from each other and the host');

    assert.equal(
      await page.locator('#host-button').evaluate((el) => getComputedStyle(el).borderRadius),
      '0px',
    );
    record('embedded styles stay scoped');
  } finally {
    await context.close();
    await new Promise((resolve) => server.close(resolve));
    await rm(tempSave).catch(() => {});
  }
}
