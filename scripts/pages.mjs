import { readFile, writeFile } from 'node:fs/promises';
import { buildGame, renderGame } from './build.mjs';

// Pages 从 main 根目录发布；这里只生成文件，提交并推送后才进入发布流程。
const check = process.argv.includes('--check');
const html = await buildGame();
if (check) {
  const published = await readFile('index.html', 'utf8').catch(() => '');
  // Windows 是仓库的发行构建平台。其他宿主生成的 WASM 函数布局会不同，
  // 连带改变 esbuild 的压缩命名，须用发布内核重新打包整页后比较。
  let expected = html;
  if (process.platform !== 'win32' && published !== html) {
    const [encoded] = published.match(/AGFzbQE[A-Za-z0-9+/]+=*/g) ?? [];
    if (!encoded || !WebAssembly.validate(Buffer.from(encoded, 'base64')))
      throw new Error('根发行页缺少有效的 WASM 内核。');
    expected = await renderGame(encoded);
  }
  if (published !== expected)
    throw new Error(
      'Pages index.html is missing or stale. Run npm run deploy and commit index.html with the source.',
    );
  await readFile('.nojekyll');
  console.log(
    published === html ? '发行页与本机完整构建一致。' : '使用发布内核重建的整页与发行页一致。',
  );
} else {
  await writeFile('index.html', html);
  await writeFile('.nojekyll', '');
  console.log(
    'Prepared main/(root): index.html + .nojekyll. Commit and push them with the source to publish.',
  );
}
