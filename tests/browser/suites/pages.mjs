import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { bundlePage } from '../../../scripts/bundle-page.mjs';
import { gameplayScenarios } from '../fixtures/scenarios.ts';
import { createGameDriver, installExportProbe, testContext } from '../support/harness.mjs';

export async function run({ browser, record, errors, network, trackPage }) {
  const html = await readFile('index.html', 'utf8');
  assert.ok(html === (await readFile('dist/index.html', 'utf8')), '根发行页与本轮产物不同');
  assert.ok(existsSync('.nojekyll'));

  const { js, css } = await bundlePage('tests/browser/fixtures/host.tsx', { minify: false });
  const hostHtml = `<html><head><style>${css}</style></head><body><div id="root"></div><script>${js}</script></body></html>`;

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

    const stale = await context.newPage();
    stale.setDefaultTimeout(10000);
    await stale.goto(origin + '/haojie2/');
    await stale.getByRole('gridcell').first().waitFor();
    await installExportProbe(stale);
    const local = createGameDriver(stale);
    assert.deepEqual(await local.readSession(), first);
    await page.getByRole('button', { name: '重做', exact: true }).click();
    await page.waitForFunction(
      () => JSON.parse(localStorage.getItem('haojie.session.v2')).commands.length === 1,
    );
    const latest = await page.evaluate(() => localStorage.getItem('haojie.session.v2'));
    await local.cell(3, 4).click();
    await local.button('攻击').click();
    await local.cell(5, 4).click();
    await stale.locator('.log-footer').filter({ hasText: '存档已在别处更改' }).waitFor();
    const divergent = await local.readSession();
    assert.equal(divergent.present.units[2].hp, 60);
    assert.equal(await page.evaluate(() => localStorage.getItem('haojie.session.v2')), latest);
    await local.button('悔棋').click();
    assert.equal(await page.evaluate(() => localStorage.getItem('haojie.session.v2')), latest);
    await local.loadSession(divergent);
    await stale.locator('.log-footer').filter({ hasText: '已保存在此浏览器' }).waitFor();
    assert.deepEqual(
      await page.evaluate(() => JSON.parse(localStorage.getItem('haojie.session.v2'))),
      divergent,
    );
    await stale.close();
    record('同键旧标签分支可导出和悔棋，明确导入后才恢复写入');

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

    // 同一个宿主实例切换存储键。读取旧 v2 后保持其悔棋快照，损坏键仍应阻止自动保存。
    const legacy = JSON.stringify({
      ...archerScenario,
      present: playing.present,
      past: [first.present],
    });
    await page.evaluate((text) => {
      localStorage.setItem('slot-a', text);
      localStorage.setItem('slot-b', '{broken');
      window.renderHost('slot-a');
    }, legacy);
    await page.waitForFunction((seed) => window.testStates[0].seed === seed, playing.present.seed);
    assert.deepEqual(await page.evaluate(() => window.testStates[0]), playing.present);
    assert.equal(await page.evaluate(() => localStorage.getItem('slot-a')), legacy);
    await page.evaluate(() => window.renderHost('slot-b'));
    await left.locator('.log-footer').filter({ hasText: '暂停' }).waitFor();
    assert.equal(await page.evaluate(() => localStorage.getItem('slot-b')), '{broken');
    await page.evaluate(() => window.renderHost('slot-a'));
    await left.getByRole('button', { name: '悔棋', exact: true }).click();
    assert.deepEqual(await page.evaluate(() => window.testStates[0]), first.present);
    await page.evaluate(() => window.renderHost());
    await page.waitForFunction((seed) => window.testStates[0].seed === seed, newSave.present.seed);
    assert.deepEqual(await page.evaluate(() => window.testStates[0]), newSave.present);
    assert.equal(await page.evaluate(() => localStorage.getItem('slot-b')), '{broken');
    record('切换宿主存储键重新读取各自会话，保留只读旧档、损坏保护及默认键');

    await page.evaluate(() => window.renderHost('slot-b', true));
    await left.locator('.log-footer').filter({ hasText: '暂停' }).waitFor();
    await page.waitForFunction(() => window.testStates[0].seed === window.testStates[1].seed);
    assert.equal(await page.evaluate(() => localStorage.getItem('slot-b')), '{broken');
    await page.evaluate(() => window.renderHost('slot-a', true));
    await page.waitForFunction(
      () => JSON.parse(localStorage.getItem('slot-a')).present.seed === window.testStates[1].seed,
    );
    assert.deepEqual(
      await page.evaluate(() => JSON.parse(localStorage.getItem('slot-a')).present),
      initial[1],
    );
    record('宿主初始局面仍优先显示，正常槽可保存，损坏槽受保护');
  } finally {
    await context.close();
    await new Promise((resolve) => server.close(resolve));
    await rm(tempSave).catch(() => {});
  }
}
