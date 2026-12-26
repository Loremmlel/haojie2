import assert from 'node:assert/strict';
import { shrineScenarios } from '../fixtures/scenarios.ts';
import {
  createGameDriver,
  installExportProbe,
  maybeScreenshot,
  openFile,
  testContext,
} from '../support/harness.mjs';

export async function run({ browser, screenshotDir, record, errors, network, trackPage }) {
  const scenarios = shrineScenarios();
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
    await page.getByRole('heading', { name: '浩劫3.0', exact: true }).waitFor();
    await installExportProbe(page);
    const { button, cell, readState, loadSession, waitForState } = createGameDriver(page);
    const load = (name) => loadSession(scenarios[name], { name: `${name}.json` });

    // 种子 30 双方都有玉碎。同屏换席后不能从下拉框读出第一方的秘密选择。
    await button('新对局').click();
    await page.getByLabel('规则模式').selectOption('shrine');
    await page.getByPlaceholder('例如 20260907').fill('30');
    await button('开始正式对局').click();
    const jade = page.locator('.shrine-choice').filter({ hasText: '玉碎' });
    await jade.click();
    await page.getByLabel('玉碎生效序号').selectOption('even');
    await button('锁定神龛').click();
    await jade.click();
    assert.equal(await page.getByLabel('玉碎生效序号').inputValue(), 'odd');
    await button('锁定神龛').click();
    const { choices } = (await readState()).shrineDraft;
    assert.equal(choices[1].parity, 'even');
    assert.equal(choices[2].parity, 'odd');
    record('同屏双方分别选择玉碎，未揭示的奇偶草稿不跨席位');

    await button('新对局').click();
    await page.getByLabel('规则模式').selectOption('shrine');
    await page.getByPlaceholder('例如 20260907').fill('90');
    await button('开始正式对局').click();
    assert.equal((await readState()).phase, 'shrine-draft');
    assert.equal(await page.locator('.shrine-choice').count(), 3);
    record(
      'new match selects independent shrine rules with three local and three visible opponent candidates',
    );

    await page.locator('.shrine-choice').filter({ hasText: '举旗' }).click();
    await button('锁定神龛').click();
    assert.equal((await readState()).shrineDraft.revealed, false);
    await page.locator('.shrine-choice').filter({ hasText: '老千K' }).click();
    await button('锁定神龛').click();
    assert.equal((await readState()).phase, 'shrine-setup');
    await button('储存神龛，完成入场').click();
    await page.locator('.hand-card').filter({ hasText: '老千K' }).click();
    await button('启用永久光环').click();
    await button('完成神龛入场').click();
    assert.equal((await readState()).ply, 1);
    record(
      'both commitments reveal together, sequential setup can store a unit or activate an aura',
    );

    await load('flag-card');
    await page.locator('.hand-card').filter({ hasText: '举旗' }).click();
    for (const x of [4, 5, 6]) assert.match(await cell(x, 7).getAttribute('class'), /legal/);
    assert.doesNotMatch(await cell(8, 7).getAttribute('class'), /legal/);
    await cell(5, 7).click();
    assert.equal((await readState()).landmarks[0].y, 7);
    await button('悔棋').click();
    assert.equal((await readState()).landmarks.length, 0);
    await button('重做').click();
    record('flag highlights only (4,7)/(5,7)/(6,7) and supports atomic deployment undo/redo');

    await load('flag-stack');
    await cell(5, 7).click();
    assert.ok(await page.getByRole('heading', { name: '冲锋怪', exact: true }).isVisible());
    await cell(5, 7).click();
    assert.ok(await page.getByRole('heading', { name: '举旗', exact: true }).isVisible());
    record('clicking an occupied landmark cycles resident and landmark inspector');

    await load('layer');
    await cell(3, 4).click();
    await button('攻击').click();
    await button('目标：地标').click();
    assert.doesNotMatch(await cell(3, 6).getAttribute('class'), /legal/);
    await button('取消当前操作').click();
    await page.locator('.hand-card').filter({ hasText: '爆弹' }).click();
    await cell(3, 6).click();
    let s = await readState();
    assert.equal(s.landmarks[0].hp, 0);
    assert.equal(s.units.find((u) => u.owner === 2).hp, 30);
    record('target-layer switch respects occupant priority and blast damages both layers');

    await load('layer-reflect');
    assert.doesNotMatch(await cell(4, 7).getAttribute('class'), /legal/);
    await button('目标：地标').click();
    assert.match(await cell(4, 7).getAttribute('class'), /legal/);
    await load('layer-reflect');
    assert.equal(await button('目标：随从 / 基地').getAttribute('aria-pressed'), 'true');
    await button('目标：地标').click();
    await cell(4, 7).click();
    assert.equal((await readState()).landmarks[0].hp, 0);
    await button('悔棋').click();
    assert.equal(await button('目标：随从 / 基地').getAttribute('aria-pressed'), 'true');
    assert.equal((await readState()).pending[0].kind, 'reflect');
    record('伤害转化可选择己方覆盖的敌方地标，导入与悔棋恢复默认目标层');

    await load('charge');
    await page.locator('.hand-card').filter({ hasText: '冲锋怪' }).click();
    await button('扣10血 · 冲锋部署').click();
    await cell(3, 6).click();
    s = await readState();
    assert.equal(s.units[0].extraOperations, 1);
    assert.equal(s.units[0].hp, 40);
    record('Jinye charge deployment retains the health cost and grants two complete operations');

    await load('heal');
    await cell(3, 4).click();
    assert.ok(await button('攻击 · 造成伤害').isVisible());
    await button('攻击 · 治疗生命').click();
    await cell(3, 5).click();
    assert.equal((await readState()).units[1].hp, 30);
    record('signed attack exposes distinct damage and healing choices');

    await load('offer');
    await button('免费终极召唤').click();
    s = await readState();
    assert.ok(s.summonOffer.groups.length >= 3);
    await page.locator('.summon-offer input').nth(0).check();
    await page.locator('.summon-offer input').nth(1).check();
    await button('保留两个召唤结果').click();
    assert.equal((await readState()).summonOffer, undefined);
    record('Old K candidate groups are selected atomically in pairs');

    await load('synthesis');
    for (let i = 0; i < 3; i++)
      await page.locator('.synthesis-controls input[type=checkbox]').nth(i).check();
    await button('启用光环 · 合成牢千K').click();
    assert.equal((await readState()).auras[1][0].kind, 'laoqian');
    await button('免费终极召唤').click();
    await page.getByRole('dialog').getByRole('combobox').selectOption('u25');
    await button('确定自选 · 消耗本回合能力').click();
    assert.equal((await readState()).hands[1].length, 8);
    record(
      'three U13 fuse into Laoqian and one selected ultimate outcome produces its complete clone batch',
    );

    await load('clock');
    await button('时钟 · 选择回溯目标').click();
    await cell(4, 4).click();
    s = await readState();
    assert.equal(s.units[0].x, 3);
    assert.equal(s.units[0].hp, 45);
    assert.equal(s.units[0].onceUsed, false);
    assert.ok(await button('时钟 · 选择回溯目标').isDisabled());
    record('Clock restores prior own-start state and disables its used allowance');

    await load('jade');
    await cell(3, 4).click();
    await button('玉碎 · 自杀伤敌').click();
    await cell(3, 5).click();
    s = await readState();
    assert.equal(s.units.length, 1);
    assert.equal(s.units[0].hp, 35);
    assert.equal(s.heads[2], 0);
    record('Jade suicide targets an enemy without awarding a suicide head');

    await load('weapon');
    await page.locator('.hand-card').filter({ hasText: '铁吊' }).click();
    await cell(3, 4).click();
    s = await readState();
    assert.equal(s.units[0].maxHp, 70);
    record('shrine equipment uses existing targeting and updates carrier health');

    await load('dormant');
    await cell(5, 7).click();
    assert.ok(await page.getByText(/地标休眠 · 重建还需4个己方回合/).isVisible());
    await maybeScreenshot(page, screenshotDir, 'shrine-desktop.png');
    record('dormant landmarks remain inspectable with visible rebuild countdown');

    await page.setViewportSize({ width: 390, height: 844 });
    await load('flag-card');
    await page.getByRole('button', { name: '选择举旗随从', exact: true }).focus();
    await page.keyboard.press('Enter');
    await cell(6, 7).focus();
    await page.keyboard.press('Enter');
    assert.equal((await readState()).landmarks[0].y, 7);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await maybeScreenshot(page, screenshotDir, 'shrine-mobile.png');
    record(
      '390px keyboard deployment reaches corrected flag coordinates without horizontal overflow',
    );

    await load('friendly-stack');
    await page.locator('.hand-card').click();
    await cell(4, 5).focus();
    await page.keyboard.press('Enter');
    const picker = page.getByRole('dialog', { name: '选择叠放目标' });
    const target = picker.getByRole('combobox');
    await target.waitFor();
    assert.match(await picker.innerText(), /4 列 5 行/);
    assert.match(await target.locator('option').nth(1).innerText(), /第2枚.*生命 1\/10/);
    assert.ok(await picker.evaluate((d) => d.scrollWidth <= d.clientWidth));
    await page.keyboard.press('Escape');
    assert.equal((await readState()).hands[1].length, 1);
    await cell(4, 5).click();
    await target.press('End');
    await page.keyboard.press('Tab');
    await page.keyboard.press('Enter');
    await picker.waitFor({ state: 'hidden' });
    s = await readState();
    assert.equal(s.units[1].effects[0].type, 'immune');
    assert.equal(s.units[0].effects.length, 0);
    await cell(5, 5).click();
    await button('虹吸 · 每回合一次').click();
    await cell(4, 5).click();
    await button('确认目标').click();
    assert.match(await cell(4, 5).getAttribute('class'), /legal/);
    await cell(4, 5).click();
    assert.equal((await readState()).siphons[0].toId, s.units[1].id);
    record('窄屏键盘选择友方叠放内层，同格虹吸只剩一个端点时直接选定');

    await page.setViewportSize({ width: 1440, height: 1080 });
    for (const human of ['1', '2']) {
      await button('新对局').click();
      await page.getByLabel('规则模式').selectOption('shrine');
      await page.getByRole('radio', { name: '人机对战', exact: true }).check();
      await page.getByLabel('AI难度').selectOption('easy');
      await page.getByLabel('你的阵营').selectOption(human);
      await page.getByPlaceholder('例如 20260907').fill('90');
      await button('开始正式对局').click();
      await waitForState(
        (v) => v.present.phase === 'shrine-draft' && v.present.active === Number(human),
        300,
      );
      await page.locator('.shrine-choice').first().click();
      await button('锁定神龛').click();
      await waitForState(
        (v) => v.present.phase === 'shrine-setup' && v.present.active === Number(human),
        300,
      );
      await button('储存神龛，完成入场').click();
      await waitForState((v) => v.present.ply >= 1 && v.present.active === Number(human), 300);
    }
    record('AI as either side completes hidden draft, setup and summons without stalling');
  } finally {
    await context.close();
  }
}
