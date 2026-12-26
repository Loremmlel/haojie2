import { buildKernel } from './wasm.mjs';
import { build } from 'esbuild';
import { mkdir, writeFile, readdir, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { bundlePage } from './bundle-page.mjs';

function inlineKernel(encoded) {
  return {
    name: 'shared-kernel',
    setup(builder) {
      builder.onLoad({ filter: /[\\/]wasm[\\/]kernel\.ts$/ }, () => ({
        contents: `export default ${JSON.stringify(encoded)};`,
      }));
    },
  };
}

/** 固定内核输入时，页面、Worker 和样式在所有宿主上都应逐字节一致。 */
export async function renderGame(encoded) {
  const worker = await build({
    entryPoints: ['src/ai/worker.ts'],
    bundle: true,
    plugins: [inlineKernel('')],
    write: false,
    format: 'iife',
    platform: 'browser',
    target: ['es2022'],
    minify: true,
  });
  const { js, css } = await bundlePage('src/main.tsx', {
    plugins: encoded === undefined ? [] : [inlineKernel(encoded)],
    define: { __HAOJIE_AI_WORKER__: JSON.stringify(worker.outputFiles[0].text) },
    logLevel: 'warning',
  });
  const notices = await Promise.all(
    ['react', 'react-dom', 'scheduler'].map(
      async (name) => `${name}\n${await readFile(`node_modules/${name}/LICENSE`, 'utf8')}`,
    ),
  );
  return `<!doctype html>
<html lang="zh-CN"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#f5f4ef">
<meta name="description" content="浩劫3.0：经典与神龛模式、16神龛、26种普通召唤、28种终极召唤、117格战场，双人/四档本地AI回合制战棋。离线可玩，支持悔棋与存档。">
<title>浩劫 3.0 · 经典 / 神龛 · 双人 / AI对战</title>
<!-- 内联第三方许可声明\n${notices.join('\n\n').replace(/-->/g, '-- >')} -->
<style>html,body{margin:0;min-height:100%;background:#f5f4ef}#root{min-height:100vh}${css}</style>
</head><body><div id="root"></div><noscript>浩劫需要启用JavaScript，但不需要联网。</noscript>
<script>${js}</script>
</body></html>`;
}

/** dist 始终使用本机编译的内核，供离线浏览器和跨绑定验收。 */
export async function buildGame() {
  await buildKernel();
  const html = await renderGame();
  await mkdir('dist', { recursive: true });
  const existing = await readdir('dist');
  if (existing.some((name) => name !== 'index.html'))
    throw new Error('dist contains unrelated files; use an empty output directory.');
  await writeFile('dist/index.html', html);
  console.log(
    `Single-file build: dist/index.html (${Buffer.byteLength(html).toLocaleString()} bytes)`,
  );
  return html;
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await buildGame();
}
