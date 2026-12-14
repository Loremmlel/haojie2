import { mkdir, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { bundlePage } from '../bundle-page.mjs';

export async function buildPreview() {
  const { js, css } = await bundlePage('scripts/vfx/preview.tsx');
  return `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>浩劫 · 特效工坊</title><style>body{margin:0}${css}</style><div id="root"></div><script>${js}</script></html>`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await mkdir('artifacts', { recursive: true });
  await writeFile('artifacts/vfx-preview.html', await buildPreview());
  console.log('Developer-only preview: artifacts/vfx-preview.html');
}
