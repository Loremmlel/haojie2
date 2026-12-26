import assert from 'node:assert/strict';
import { readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gameplayScenarios } from '../fixtures/scenarios.ts';
import {
  createGameDriver,
  installExportProbe,
  maybeScreenshot,
  openFile,
  testContext,
} from '../support/harness.mjs';

export async function run({
  browser,
  renderOnly,
  screenshotDir,
  record,
  errors,
  network,
  trackPage,
}) {
  assert.deepEqual(await readdir('dist'), ['index.html']);
  const html = await readFile('dist/index.html', 'utf8');
  assert.doesNotMatch(html, /<script[^>]+src\s*=|<link[^>]+rel=["']stylesheet/i);

  const scenarios = gameplayScenarios();
  const tempSave = join(tmpdir(), `haojie-browser-save-${process.pid}.json`);

  async function open(viewport, reducedMotion = 'no-preference') {
    const context = await testContext(
      browser,
      { viewport, reducedMotion, acceptDownloads: true },
      { errors, network },
    );
    const page = await context.newPage();
    page.setDefaultTimeout(10000);
    trackPage(page);
    await openFile(page);
    await page.getByRole('heading', { name: '浩劫3.0', exact: true }).waitFor();
    await installExportProbe(page);
    return { page, context, driver: createGameDriver(page) };
  }

  const desktop = await open({ width: 1440, height: 1080 });
  try {
    const { page, driver } = desktop;
    const { button, cell, readState, readSession, loadSession, cancel, dismiss } = driver;
    const choose = (x, y) => cell(x, y).click();
    const load = (name) => loadSession(scenarios[name], { name: `${name}.json` });
    const readStatus = async () => {
      const status = page.locator('.unit-status');
      if ((await status.getAttribute('open')) === null) await status.locator('summary').click();
      return status.innerText();
    };

    assert.equal(await page.getByRole('gridcell').count(), 117);
    assert.equal(await button('普通召唤').count(), 1);
    record(
      renderOnly
        ? 'in-memory rendering of the production HTML (not a file:// acceptance claim)'
        : 'file:// production HTML launches with network offline',
    );

    // 正式开局、分步召唤、冲锋部署、移动与撤销/重做，并保留 1 次真实 download 事件验收。
    await button('新对局').click();
    await page.getByPlaceholder('例如 20260907').fill('7');
    await button('开始正式对局').click();
    await button('普通召唤').click();
    await button('普通召唤').click();
    await button('完成召唤，开始行动').click();
    await button('选择冲锋怪随从').click();
    assert.equal((await readState()).units.length, 0);
    await button('扣10血 · 冲锋部署').click();
    await choose(2, 3);
    assert.match(await cell(2, 3).getAttribute('aria-label'), /40生命/);
    await button('移动').click();
    await choose(2, 4);
    assert.match(await cell(2, 4).getAttribute('aria-label'), /冲锋怪/);
    await page.keyboard.press('Control+z');
    assert.match(await cell(2, 3).getAttribute('aria-label'), /冲锋怪/);
    await button('重做').click();
    assert.match(await cell(2, 4).getAttribute('aria-label'), /冲锋怪/);
    record('formal staged summons, charge deployment, movement, keyboard undo and redo');

    const waitingDownload = page.waitForEvent('download');
    await button('导出存档').click();
    const download = await waitingDownload;
    await download.saveAs(tempSave);
    const recording = JSON.parse(await readFile(tempSave, 'utf8'));
    const savedPosition = recording.present;
    assert.equal(recording.format, 'haojie-record-v1');
    assert.equal(recording.origin, 'opening');
    assert.equal(recording.past, undefined);
    assert.ok(recording.commands.length >= 5);
    await button('悔棋').click();
    const beforeRestore = await readState();
    const restoreInput = { name: 'record.json', mimeType: 'application/json' };
    await page.locator('input[type=file]').setInputFiles({
      ...restoreInput,
      buffer: Buffer.from(JSON.stringify(recording)),
    });
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    assert.deepEqual(await readState(), savedPosition);
    await button('悔棋').click();
    assert.deepEqual(await readState(), beforeRestore);
    await button('重做').click();
    // 只挂起下一份本地文件，精确控制它在后一次导入或落子之后才完成。
    async function deferImport() {
      await page.evaluate(() => {
        const read = File.prototype.text;
        File.prototype.text = async function () {
          File.prototype.text = read;
          const text = await read.call(this);
          await new Promise((resolve) => (window.finishRead = resolve));
          return text;
        };
      });
      await page.locator('input[type=file]').setInputFiles({
        name: 'slow.json',
        mimeType: 'application/json',
        buffer: Buffer.from(JSON.stringify(scenarios.archer)),
      });
      await page.waitForFunction(() => typeof window.finishRead === 'function');
      return () =>
        page.evaluate(() => {
          window.finishRead();
          delete window.finishRead;
        });
    }
    const finishOlder = await deferImport();
    const corruptRecord = structuredClone(recording);
    corruptRecord.present.rng++;
    await page.locator('input[type=file]').setInputFiles({
      ...restoreInput,
      buffer: Buffer.from(JSON.stringify(corruptRecord)),
    });
    await page.waitForFunction(() => document.querySelector('input[type=file]')?.value === '');
    await finishOlder();
    assert.deepEqual(await readState(), savedPosition);
    assert.match(await page.locator('.toast').innerText(), /不一致|损坏/);
    record(
      'incremental JSON download restores command history and undo; mismatched replay leaves the match intact',
    );

    await load('summon');
    const finishAfterMove = await deferImport();
    await page.getByRole('button', { name: /^终极召唤/ }).click();
    await finishAfterMove();
    let state = await readState();
    assert.equal(state.heads[1], 2);
    assert.equal(state.summonSlots, 1);
    assert.ok(state.hands[1].every((c) => String(c.kind).startsWith('u')));
    record('慢文件读取不得覆盖后一次导入结果或刚执行的命令');
    await button('悔棋').click();
    assert.equal((await readState()).heads[1], 4);
    await button('重做').click();
    assert.deepEqual((await readState()).hands, state.hands);
    record('ultimate summon pays before reveal and undo restores its currency and RNG result');

    await load('archer');
    await choose(3, 4);
    await button('攻击').click();
    await choose(3, 6);
    assert.equal(await button('移动').isDisabled(), true);
    assert.match(await cell(3, 6).getAttribute('aria-label'), /60生命/);
    await choose(5, 4);
    assert.match(await cell(5, 4).getAttribute('aria-label'), /60生命/);
    assert.equal(await button('攻击').isDisabled(), true);
    record('attack mode locks out movement while preserving the remaining attack');

    await load('guardian');
    await choose(3, 4);
    assert.equal(await button('移动').isDisabled(), true);
    await button('蓄力 · 移动').click();
    state = await readState();
    assert.equal(state.units[0].charge, 1);
    assert.equal(state.units[0].operations, 1);
    record('zero-attack guardian has a real charge-move operation');

    await load('staff');
    await button('选择寒冰法杖武器').click();
    await choose(4, 4);
    await choose(4, 4);
    await button('攻击').click();
    await choose(4, 6);
    state = await readState();
    assert.deepEqual(state.units.find((u) => u.kind === 'u6').equipment, ['u5']);
    assert.equal(state.units.find((u) => u.kind === 26).hp, 35);
    assert.ok(state.units.find((u) => u.kind === 26).effects.some((e) => e.type === 'freeze'));
    assert.match(await cell(4, 6).getAttribute('aria-label'), /赤焰.*冰冻|冰冻.*赤焰/);
    record('mage-only weapon equip, on-hit frost with retained allegiance');

    await load('storm-clones');
    await button('选择烈焰风暴法术').click();
    await button('烈焰风暴 · 横排').click();
    await choose(5, 7);
    state = await readState();
    assert.equal(state.units.length, 0);
    assert.equal(state.heads[1], 7);
    assert.equal(state.hazards.length, 1);
    assert.equal(await page.locator('.hazard-row').count(), 1);
    record('firestorm affects every clone in a stack and awards one head for the entire batch');

    await load('revive');
    await choose(3, 4);
    await button('复活').click();
    await page.getByRole('button', { name: /杀手.*第2轮/ }).click();
    await choose(4, 4);
    state = await readState();
    assert.equal(state.units.find((u) => u.kind === 26).hp, 45);
    assert.equal(state.units.find((u) => u.kind === 'u19').maxHp, 5);
    assert.ok(state.deaths[0].revived);
    record('revival picker, two-step targeting, pristine revival and maximum-health payment');

    await load('siphon');
    await choose(3, 5);
    await button('虹吸 · 每回合一次').click();
    await choose(5, 5);
    await choose(2, 5);
    assert.equal(await page.locator('.siphon-thread').count(), 1);
    await button('结束回合').click();
    state = await readState();
    assert.equal(state.units.find((u) => u.kind === 'grave').hp, 50);
    assert.equal(state.units.find((u) => u.kind === 1).hp, 30);
    record('two-target operation-consuming siphon, persistent link and end-turn transfer');

    await load('runner');
    await choose(3, 4);
    await button('移动').click();
    await choose(3, 5);
    assert.ok((await readState()).pending.some((r) => r.kind === 'bounce'));
    await choose(4, 5);
    state = await readState();
    assert.equal(state.units.find((u) => u.kind === 'u12').moves, 4);
    assert.equal(state.pending.length, 0);
    await button('悔棋').click();
    assert.equal((await readState()).pending[0].kind, 'bounce');
    await choose(4, 5);
    record('mandatory SZF bounce uses no movement point and remains undoable');

    await load('horn');
    await button('选择冲锋号令法术').click();
    await choose(3, 4);
    await choose(3, 4);
    await button('攻击').click();
    await choose(3, 6);
    state = await readState();
    assert.equal(state.units.find((u) => u.kind === 5).hp, 101);
    assert.equal(state.units[0].offset, 2);
    assert.match(await readStatus(), /待生效.*死吧！/);
    record('haste readies one unit but leaves execution waiting for the actual next own turn');

    await load('counter');
    await button('选择金身法术').click();
    await choose(3, 4);
    state = await readState();
    assert.equal(state.hands[1].length, 0);
    assert.equal(state.units.find((u) => u.kind === 1).effects.length, 0);
    assert.ok(state.events.some((e) => e.text === '法术反制'));
    record('enemy counterspell consumes the spell without applying its effect');

    await load('cross');
    await choose(3, 4);
    await button('十字浩劫 · 一生一次').click();
    await choose(5, 5);
    state = await readState();
    assert.equal(state.units.find((u) => u.x === 5 && u.y === 5).hp, 30);
    assert.equal(state.units.find((u) => u.x === 5 && u.y === 6).hp, 50);
    assert.ok(state.units.find((u) => u.kind === 'u6').onceUsed);
    record('charged cross attack distinguishes center damage from arm damage');

    await load('craft');
    for (const box of await page.locator('.synthesis-controls input[type=checkbox]').all())
      await box.check();
    await button('选择落点 · 合成炎魔之王').click();
    await choose(2, 4);
    state = await readState();
    assert.equal(state.hands[1].length, 0);
    assert.equal(state.units[0].kind, 'firelord');
    record('three stored hearts synthesize a deployable firelord');

    await load('synthesis');
    const beforeFusion = await readState();
    assert.equal(await button('普通召唤').count(), 0);
    const materials = page.locator('.synthesis-controls input[type=checkbox]');
    for (let i = 0; i < 3; i++) await materials.nth(i).check();
    assert.equal(await materials.nth(3).isDisabled(), true);
    await maybeScreenshot(page, screenshotDir, 'synthesis-desktop.png');
    await button('选择落点 · 合成至圣先师').click();
    await cancel();
    assert.deepEqual(await readState(), beforeFusion);
    await button('选择落点 · 合成至圣先师').click();
    await materials.nth(0).uncheck();
    await materials.nth(3).check();
    assert.equal(await button('取消当前操作').count(), 0);
    await choose(2, 3);
    assert.deepEqual(await readState(), beforeFusion);
    await button('选择落点 · 合成至圣先师').click();
    await choose(3, 3);
    const fused = await readState();
    assert.equal(fused.units.filter((u) => u.kind === 'u21').length, 1);
    assert.equal(fused.units.find((u) => u.kind === 'u21').x, 2);
    assert.equal(fused.units.find((u) => u.kind === 'sage').hp, 100);
    assert.equal(fused.units.find((u) => u.kind === 26).hp, 1);
    assert.equal(fused.deaths.length, 0);
    assert.equal(fused.pending.length, 0);
    assert.equal(fused.phase, 'synthesis');
    assert.equal(fused.summonSlots, 2);
    assert.equal(fused.rng, beforeFusion.rng);
    await button('悔棋').click();
    assert.deepEqual(await readState(), beforeFusion);
    await button('重做').click();
    assert.deepEqual(await readState(), fused);
    await button('不再合成，进入召唤').click();
    assert.equal((await readState()).phase, 'summon');
    assert.equal(await button('普通召唤').count(), 1);
    record(
      '2.5 synthesis selects exactly three board materials, permits cancellation and atomic undo/redo, and closes before normal summons',
    );

    await load('formless');
    await choose(3, 4);
    await button('攻击').click();
    await choose(3, 10);
    const awaitingPull = await readState();
    assert.equal(awaitingPull.pending[0].kind, 'hit-pull');
    // 固定目标的反应不能将棋盘点击当作隐式确认。
    await choose(9, 9);
    assert.deepEqual(await readState(), awaitingPull);
    await button('放弃此效果').click();
    assert.equal((await readState()).units[1].y, 10);
    await button('悔棋').click();
    await button('牵引命中目标').click();
    assert.equal((await readState()).units[1].y, 5);
    record(
      '2.5 formless hit exposes optional pull and decline without retargeting or charging another attack',
    );

    await load('citadel-spawn');
    assert.equal(await button('请选择召唤落点').isDisabled(), true);
    await choose(3, 5);
    state = await readState();
    assert.equal(state.units[0].maxHp, 170);
    assert.equal(state.units[1].kind, 20);
    assert.equal(state.pending.length, 0);
    record('2.5 citadel requires a legal spawn choice and pays ten maximum health exactly once');

    await load('reroll');
    assert.equal(await page.getByRole('region', { name: '召唤改判' }).count(), 0);
    await button('普通召唤').click();
    assert.match(
      await page.getByRole('region', { name: '召唤改判' }).innerText(),
      /场上法师剩余 2 次/,
    );
    await button('完成召唤，开始行动').click();
    state = await readState();
    assert.ok(state.units.every((u) => u.rerollUsedPly === undefined));
    record('declining reroll enters play without spending a source');

    await load('reroll');
    await button('普通召唤').click();
    await page.getByText('是，选择召唤结果', { exact: true }).click();
    await page.locator('.reroll-results button').first().click();
    state = await readState();
    assert.equal(state.units[0].rerollUsedPly, state.ply);
    assert.equal(state.units[1].rerollUsedPly, undefined);
    assert.equal(state.summonSlots, 0);
    assert.equal(state.heads[1], 6);
    assert.match(
      await page.getByRole('region', { name: '召唤改判' }).innerText(),
      /场上法师剩余 1 次/,
    );
    await page.locator('.reroll-results button').first().click();
    const allRerolled = await readState();
    assert.equal(allRerolled.units[1].rerollUsedPly, allRerolled.ply);
    assert.equal(await page.getByRole('region', { name: '召唤改判' }).count(), 0);
    await button('悔棋').click();
    assert.match(
      await page.getByRole('region', { name: '召唤改判' }).innerText(),
      /场上法师剩余 1 次/,
    );
    await button('重做').click();
    assert.deepEqual(await readState(), allRerolled);
    record(
      'explicit post-summon rerolls consume each source once, preserve cost and survive undo/redo',
    );

    await load('reroll-self');
    await page.getByText('是，选择召唤结果', { exact: true }).click();
    await page.locator('.reroll-results button').first().click();
    state = await readState();
    assert.ok(state.hands[1].every((c) => c.rerolled && c.summonPool === 'ultimate'));
    assert.equal(state.units.length, 0);
    await load('reroll-self-expired');
    assert.equal(await page.getByRole('region', { name: '召唤改判' }).count(), 0);
    record(
      'self-reforge needs no deployed mage during the first five own turns, but is absent in turn six',
    );

    await load('unit-status');
    await choose(4, 4);
    const statusText = await readStatus();
    assert.match(statusText, /待生效.*死吧！/);
    assert.match(statusText, /名刀保护.*剩余 1 次/);
    assert.match(statusText, /已消耗.*可用/);
    assert.match(statusText, /装备.*寒冰法杖/);
    assert.match(statusText, /免疫塔保护/);
    await maybeScreenshot(page, screenshotDir, 'feedback-status-desktop.png');
    record('piece inspector exposes exact pending effects, equipment and individual knife sources');

    await load('clone-control');
    await choose(3, 4);
    await button('移动').click();
    await choose(3, 5);
    await choose(3, 4);
    await button('移动').click();
    await choose(4, 4);
    state = await readState();
    assert.equal(state.units.filter((u) => u.operations === 1).length, 2);
    record('individual allied clones remain separately selectable and movable');

    await load('feedback-paths');
    await choose(4, 4);
    await button('攻击').click();
    await choose(4, 6);
    assert.equal((await readState()).units.find((u) => u.kind === 24).hp, 50);
    assert.equal(await page.locator('.attack-route-preview polyline').count(), 3);
    await cell(5, 6).hover();
    assert.match(await cell(5, 6).getAttribute('aria-label'), /向左命中.*路径4格/);
    await maybeScreenshot(page, screenshotDir, 'feedback-paths.png');
    await choose(5, 6);
    assert.equal((await readState()).units.find((u) => u.kind === 24).hp, 30);
    await button('悔棋').click();
    assert.equal((await readState()).units.find((u) => u.kind === 24).hp, 50);
    record('explicit longer flank selection previews actual route and waits for confirmation');

    await load('feedback-knockback');
    await choose(4, 4);
    await button('攻击').click();
    await choose(4, 6);
    await choose(5, 6);
    state = await readState();
    assert.deepEqual([state.units[1].x, state.units[1].y], [2, 6]);
    record('selected incoming path determines knockback');

    await load('feedback-sacrifice');
    await choose(3, 4);
    await button('献祭同类 · 获得召唤').click();
    await choose(4, 4);
    assert.equal((await readState()).summonSlots, 1);
    assert.ok(await button('终极召唤 −2 人头').isVisible());
    await button('终极召唤 −2 人头').click();
    state = await readState();
    assert.equal(state.phase, 'play');
    assert.equal(state.summonSlots, 0);
    assert.equal(state.heads[1], 4);
    record('cannon sacrifice without enemies exposes same-turn ultimate summon');

    await load('feedback-charge');
    await choose(3, 4);
    assert.equal(await page.locator('.charge-meter i.filled').count(), 4);
    await button('攻击').click();
    await choose(3, 6);
    assert.equal((await readState()).units[0].charge, 0);
    assert.equal(await page.locator('.charge-meter').count(), 0);
    await choose(3, 6);
    assert.equal((await readState()).units[1].hp, 20);
    record('four-layer charge display clears after first shot and second shot uses base damage');

    await button('规则').click();
    await page.locator('.interpretations summary').click();
    assert.ok(
      await page
        .getByText(/3.0新增独立神龛模式/)
        .first()
        .isVisible(),
    );
    await button('关闭弹窗').click();
    record('rule manual exposes confirmed and deferred interpretations');

    const beforeInvalid = await readState();
    await page.locator('input[type=file]').setInputFiles({
      name: 'bad.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{oops'),
    });
    assert.deepEqual(await readState(), beforeInvalid);
    if (!renderOnly) {
      await page.reload();
      await page.getByRole('heading', { name: '浩劫3.0', exact: true }).waitFor();
      await installExportProbe(page);
      assert.deepEqual(await readState(), beforeInvalid);
      record('file:// local save reloads and malformed imports never replace the current match');
    } else {
      record(
        'JSON export and malformed import rejection (origin persistence deferred to file:// CI)',
      );
    }

    await load('victory');
    await choose(5, 10);
    await button('攻击').click();
    await choose(5, 13);
    assert.ok(await page.getByRole('heading', { name: '苍穹方获胜' }).isVisible());
    await button('悔棋').click();
    assert.equal((await readState()).winner, undefined);
    record('victory presentation and undo back into the ongoing match');

    // 反馈 3：巨大化、大体型步进、穿透路径、奶妈自疗与人机回合打断。
    await load('giant');
    await choose(2, 3);
    assert.ok(await page.locator('.ability-copy').isVisible());
    assert.match(await page.locator('.ability-copy').innerText(), /任意另一棋子/);
    assert.equal(await page.locator('.unit-status').getAttribute('open'), null);
    await page.locator('.unit-actions button').filter({ hasText: '巨大化' }).click();
    await choose(6, 7);
    await cell(5, 6).hover();
    assert.equal((await readState()).units[1].size, 1);
    await choose(5, 6);
    state = await readState();
    assert.deepEqual(
      [state.units[1].x, state.units[1].y, state.units[1].size, state.units[1].hp],
      [5, 6, 2, 55],
    );
    assert.equal(state.units[0].operations, 0);
    await button('悔棋').click();
    assert.equal((await readState()).units[1].size, 1);
    await button('重做').click();
    assert.equal((await readState()).units[1].size, 2);
    record(
      'enemy growth: target then expansion anchor, atomic undo/redo, description visible and status collapsible',
    );

    await load('large');
    await choose(3, 5);
    await button('移动').click();
    await button('→ 向右一格').click();
    state = await readState();
    assert.deepEqual(
      [state.units[0].x, state.units[0].moves, state.units[0].operations],
      [4, 1, 0],
    );
    await button('→ 向右一格').click();
    state = await readState();
    assert.deepEqual([state.units[0].x, state.units[0].operations], [5, 1]);
    record(
      'large-body direction controls move one small cell and remain available until operation finishes',
    );

    await load('heart');
    await choose(2, 5);
    await button('自选穿透路径').click();
    for (const [x, y] of [
      [2, 5],
      [3, 5],
      [3, 6],
      [4, 6],
    ])
      await choose(x, y);
    assert.equal((await readState()).units[1].hp, 50);
    await button('撤回一格').click();
    await choose(4, 6);
    assert.ok(await button('确认攻击').isEnabled());
    await maybeScreenshot(page, screenshotDir, 'feedback3-path-desktop.png', { fullPage: false });
    await button('确认攻击').click();
    state = await readState();
    assert.deepEqual(
      state.units.slice(1).map((u) => u.hp),
      [30, 30, 50, 50],
    );
    assert.ok(state.units[1].effects.some((e) => e.type === 'burn'));
    record(
      'draw/undo/confirm a bent piercing path, preview is state-free, no friendly fire or auto extension',
    );

    await load('healer');
    await choose(3, 5);
    await button('治疗自身').click();
    assert.equal((await readState()).units[0].hp, 25);
    record('self-heal is an explicit one-click action');

    await load('interrupt');
    await choose(2, 3);
    assert.ok(await page.locator('.unit-actions button').filter({ hasText: '巨大化' }).isEnabled());
    assert.equal(await button('移动').count(), 0);
    await page.locator('.unit-actions button').filter({ hasText: '巨大化' }).click();
    await choose(6, 7);
    await choose(5, 6);
    assert.equal((await readState()).units.find((u) => u.owner === 2).size, 2);
    record('human-owned free BW can interrupt AI turn without granting other actions');

    // 反馈 4：大炮献祭直击基地、实时部署行、中立墓地、钩子拒中转与正负攻/冰冻反制状态。
    for (const owner of [1, 2]) {
      await load(`cannon-${owner}`);
      const y = owner === 1 ? 10 : 4;
      await choose(5, y);
      await button('献祭射击').click();
      await choose(4, y);
      assert.match(await cell(5, owner === 1 ? 13 : 1).getAttribute('aria-label'), /可选择/);
      await choose(5, owner === 1 ? 13 : 1);
      assert.equal((await readState()).bases[owner === 1 ? 2 : 1], 280);
      await button('悔棋').click();
      assert.equal((await readState()).bases[owner === 1 ? 2 : 1], 300);
      record(`player ${owner}: sacrifice then base-only lane, damage and undo`);
    }

    for (const [name, expected] of [
      ['row-one-one', false],
      ['row-two-zero', true],
    ]) {
      await load(name);
      await page.locator('.hand-card').click();
      await button('部署随从').click();
      assert.equal((await cell(8, 9).getAttribute('aria-label')).includes('可选择'), expected);
      if (expected) {
        await choose(8, 9);
        assert.ok((await readState()).units.some((u) => u.x === 8 && u.y === 9));
      }
      record(`${name}: deployment highlighter and accepted placement`);
    }

    async function verifyLiveAndGrave(p, d, width) {
      await d.loadSession(scenarios['live-deployment'], { name: 'live-deployment.json' });
      await p.locator('.hand-card').click();
      await d.button('部署随从').click();
      assert.ok(!(await d.cell(8, 9).getAttribute('aria-label')).includes('可选择'));
      await p.keyboard.press('Escape');
      await d.cell(3, 8).click();
      await d.button('移动').click();
      await d.cell(3, 9).click();
      await p.locator('.hand-card').click();
      await d.button('部署随从').click();
      assert.match(await d.cell(8, 9).getAttribute('aria-label'), /可选择/);
      await maybeScreenshot(p, screenshotDir, `live-deployment-${width}.png`, { fullPage: false });
      await d.cell(8, 9).focus();
      await p.keyboard.press('Enter');
      assert.ok((await d.readState()).units.some((u) => u.x === 8 && u.y === 9));
      await d.button('悔棋').click();
      await d.button('悔棋').click();
      await p.locator('.hand-card').click();
      await d.button('部署随从').click();
      assert.ok(!(await d.cell(8, 9).getAttribute('aria-label')).includes('可选择'));
      await p.keyboard.press('Escape');
      record(
        `${width}px: move unlocks deployment immediately, keyboard placement and undo restore it`,
      );

      await d.loadSession(scenarios['neutral-grave'], { name: 'neutral-grave.json' });
      assert.match(await d.cell(3, 5).getAttribute('aria-label'), /中立墓地/);
      await d.cell(3, 5).click();
      assert.match(await p.locator('.role-chip').innerText(), /中立/);
      assert.equal(await p.locator('.piece-wrap.p0').count(), 1);
      await p.locator('.hand-card').click();
      await d.button('献祭两名 · 召唤两次').click();
      assert.ok(!(await d.cell(3, 5).getAttribute('aria-label')).includes('可选择'));
      assert.match(await d.cell(5, 5).getAttribute('aria-label'), /可选择/);
      await maybeScreenshot(p, screenshotDir, `neutral-grave-${width}.png`, { fullPage: false });
      assert.ok(
        await p.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1),
      );
      await p.keyboard.press('Escape');
      record(`${width}px: neutral grave is labeled and excluded from reforge`);
    }

    await verifyLiveAndGrave(page, driver, 1440);

    await load('hook');
    await choose(3, 4);
    await button('牵引').click();
    assert.ok(!(await cell(3, 6).getAttribute('aria-label')).includes('可选择'));
    await maybeScreenshot(page, screenshotDir, 'feedback4-hook.png', { fullPage: false });
    record('giant is not offered as an intermediate hook target');

    await load('counter-status');
    await choose(3, 4);
    const statuses = page.getByLabel('棋子当前状态');
    await statuses.locator('summary').click();
    const weakened = statuses.locator('li').filter({ hasText: '攻击削弱' });
    assert.match(await weakened.innerText(), /攻击 -15/);
    assert.doesNotMatch(await weakened.innerText(), /\+-/);
    assert.match(
      await statuses.locator('li').filter({ hasText: '攻击强化' }).innerText(),
      /攻击 \+10/,
    );
    assert.match(
      await statuses
        .locator('li')
        .filter({ has: page.locator('b').getByRole('link', { name: '万法反制', exact: true }) })
        .innerText(),
      /冰冻中，不参与反制/,
    );
    await maybeScreenshot(page, screenshotDir, 'counter-freeze-status.png', { fullPage: false });
    const beforeReference = await readSession();
    await weakened.getByRole('link', { name: '攻击削弱', exact: true }).click();
    const keyword = page.getByRole('dialog', { name: '攻击削弱 · 状态与特性', exact: true });
    const instance = keyword.getByRole('region', { name: '本次状态' });
    assert.match(await instance.innerText(), /攻击 -15/);
    assert.match(await instance.innerText(), /记录未保存来源/);
    await keyword.getByRole('link', { name: '万法真君', exact: true }).click();
    await page
      .getByRole('dialog', { name: '万法真君', exact: true })
      .getByRole('button', { name: '返回上一介绍' })
      .click();
    await instance.waitFor();
    await page.keyboard.press('Escape');
    assert.deepEqual(await readSession(), beforeReference);
    record('减攻与加攻分开命名，冰冻万法真君的状态明确显示反制停用');

    await button('新对局').click();
    await button('载入演示棋局').click();
    await choose(6, 6);
    await button('攻击').click();
    await dismiss();
    await maybeScreenshot(page, screenshotDir, 'desktop.png');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await desktop.context.close();

    // 390px 移动端键盘交互、溢出与常显技能说明验收。
    const mobile = await open({ width: 390, height: 844 }, 'reduce');
    try {
      const { page: mPage, driver: mDriver } = mobile;
      const mLoad = (name) => mDriver.loadSession(scenarios[name], { name: `${name}.json` });
      await mDriver.button('新对局').click();
      await mDriver.button('载入演示棋局').click();
      await mDriver.cell(7, 3).click();
      await mDriver.dismiss();
      await maybeScreenshot(mPage, screenshotDir, 'mobile.png');
      assert.ok(await mPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

      await mLoad('feedback-paths');
      await mDriver.cell(4, 4).click();
      await mDriver.button('攻击').click();
      await mDriver.cell(4, 6).click();
      await mDriver.cell(5, 6).focus();
      await mPage.keyboard.press('Enter');
      assert.equal((await mDriver.readState()).units.find((u) => u.kind === 24).hp, 30);
      record('mobile and keyboard direction selection requires no hover');

      await mLoad('synthesis');
      const mobileMaterials = mPage.locator('.synthesis-controls input[type=checkbox]');
      for (let i = 0; i < 3; i++) {
        await mobileMaterials.nth(i).focus();
        await mPage.keyboard.press('Space');
      }
      await mDriver.button('选择落点 · 合成至圣先师').focus();
      await mPage.keyboard.press('Enter');
      await mDriver.cell(2, 3).focus();
      await mPage.keyboard.press('Enter');
      assert.ok((await mDriver.readState()).units.some((u) => u.kind === 'sage'));
      await maybeScreenshot(mPage, screenshotDir, 'synthesis-mobile.png');
      assert.ok(
        await mPage.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1),
      );
      record('2.5 synthesis is operable with keyboard only at 390px without horizontal overflow');

      await mLoad('reroll');
      await mDriver.button('普通召唤').click();
      const summary = mPage.locator('.reroll-controls summary');
      await summary.focus();
      await mPage.keyboard.press('Enter');
      assert.ok(await mPage.locator('.reroll-results button').first().isVisible());
      await mPage.locator('.reroll-results button').first().focus();
      await mPage.keyboard.press('Enter');
      assert.match(
        await mPage.getByRole('region', { name: '召唤改判' }).innerText(),
        /场上法师剩余 1 次/,
      );
      assert.ok(await mPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await maybeScreenshot(mPage, screenshotDir, 'feedback-reroll-mobile.png');
      record('390px keyboard-only post-summon reroll stays within viewport');

      await mLoad('giant');
      await mDriver.cell(2, 3).click();
      await mPage.locator('.ability-copy').scrollIntoViewIfNeeded();
      assert.ok(await mPage.locator('.ability-copy').isVisible());
      assert.match(await mPage.locator('.ability-copy').innerText(), /任意另一棋子/);
      const width = await mPage.evaluate(() => ({
        w: innerWidth,
        doc: document.documentElement.scrollWidth,
      }));
      assert.ok(width.doc <= width.w + 1, JSON.stringify(width));
      await maybeScreenshot(mPage, screenshotDir, 'feedback3-inspector-mobile.png');
      record(
        '390px mobile: skill description remains visible without disclosure and no horizontal overflow',
      );

      await verifyLiveAndGrave(mPage, mDriver, 390);
    } finally {
      await mobile.context.close();
    }
  } finally {
    await desktop.context.close().catch(() => {});
    await rm(tempSave, { force: false }).catch(() => {});
  }
}
