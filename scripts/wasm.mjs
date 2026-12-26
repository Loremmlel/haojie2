import { execFileSync } from 'node:child_process';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function buildKernel(fixtures = false) {
  const target = 'wasm32-unknown-unknown';
  const root = fixtures ? 'artifacts/fixture-target' : 'artifacts/check-target';
  const installed = execFileSync('rustup', ['target', 'list', '--installed'], { encoding: 'utf8' });
  if (!installed.includes(target))
    execFileSync('rustup', ['target', 'add', target], { stdio: 'inherit' });
  // 避免把开发机上的 Cargo 缓存绝对路径写进发行页。
  const home = process.env.CARGO_HOME ?? join(homedir(), '.cargo');
  const env = {
    ...process.env,
    CARGO_ENCODED_RUSTFLAGS: [
      process.env.CARGO_ENCODED_RUSTFLAGS,
      '--remap-path-prefix=' + home + '=/cargo',
      '--remap-path-prefix=' + resolve('.') + '=/game',
    ]
      .filter(Boolean)
      .join('\x1f'),
  };
  execFileSync(
    'cargo',
    [
      'build',
      '--manifest-path',
      'native/engine/Cargo.toml',
      '--locked',
      '--lib',
      '--profile',
      'web',
      '--target',
      target,
      '--target-dir',
      root,
      '--no-default-features',
      ...(fixtures ? ['--features', 'web-fixtures'] : []),
    ],
    { stdio: 'inherit', env },
  );
  const bytes = await readFile(`${root}/${target}/web/haojie_native.wasm`);
  const output = fixtures ? 'artifacts/wasm/fixtures.ts' : 'artifacts/wasm/kernel.ts';
  // panic 位置中的 Rust 源文件路径使用宿主分隔符。按等长 ASCII 字节统一，不移动数据段。
  const normalized = bytes
    .toString('latin1')
    .replace(/(?:\/cargo\\registry\\|src\\)[\w.\\-]+\.rs\b/g, (path) => path.replaceAll('\\', '/'));
  const source = `export default "${Buffer.from(normalized, 'latin1').toString('base64')}";\n`;
  await mkdir('artifacts/wasm', { recursive: true });
  if ((await readFile(output, 'utf8').catch(() => '')) !== source) await writeFile(output, source);
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await buildKernel(process.argv.includes('--fixtures'));
