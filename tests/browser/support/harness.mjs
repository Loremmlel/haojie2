import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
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
