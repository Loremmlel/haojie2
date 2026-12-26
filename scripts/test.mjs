/** 开发与 CI 共用入口。计时含依赖检查、增量构建、子进程启动和退出。 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { availableParallelism } from 'node:os';
const start = performance.now(),
  results = [];
const node = process.execPath,
  windows = process.platform === 'win32';
const venv = windows ? 'training/.venv/Scripts/python.exe' : 'training/.venv/bin/python';
const python = process.env.PYTHON || venv;
const target = 'artifacts/check-target';
const cargo = ['--locked', '--manifest-path', 'native/engine/Cargo.toml', '--target-dir', target];
const env = {
  ...process.env,
  PYTHON: python,
  PYTHONUTF8: '1',
  PYTHONDONTWRITEBYTECODE: '1',
  HAOJIE_ENGINE: resolve(target, 'release', windows ? 'haojie_native.dll' : 'libhaojie_native.so'),
};
const elapsed = (from) => ((performance.now() - from) / 1000).toFixed(2);
const argv = process.argv.slice(2);
const experiment = argv[0] === '--experiment' ? argv[1] : undefined;
const extra = argv.slice(2);

async function run(name, exe, args, detail) {
  const begin = performance.now();
  let log = '';
  console.log('开始', name);
  const code = await new Promise((done) => {
    const proc = spawn(exe, args, { env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    for (const out of [proc.stdout, proc.stderr]) {
      out.setEncoding('utf8');
      out.on('data', (data) => {
        log += data;
        if (experiment) process.stdout.write(data);
      });
    }
    proc.on('error', (err) => {
      log += String(err);
      done(1);
    });
    proc.on('close', (code) => done(code ?? 1));
  });
  const seconds = elapsed(begin);
  const summary = detail?.(log) ?? '';
  results.push({ name, seconds, code });
  console.log(code ? '失败' : '通过', name, seconds + 's', summary);
  if (code) {
    const errors = log
      .split(/\r?\n/)
      .filter((line) => /✖|^not ok|FAIL|^error|^Error|AssertionError|^Traceback/.test(line));
    console.error([...new Set(errors)].slice(0, 24).join('\n'), log.slice(-5000));
  }
  return !code;
}
const js = (name, args, detail) => run(name, node, args, detail);
const buildNative = () => run('Rust 原生库与 CLI', 'cargo', ['build', ...cargo, '--release']);
async function dependencies() {
  if (!existsSync('node_modules/tsx') || !existsSync('node_modules/playwright')) {
    if (!(await js('安装 Node 依赖', [process.env.npm_execpath, 'ci', '--no-audit', '--no-fund'])))
      return false;
  }
  if (!process.env.PYTHON && !existsSync(venv)) {
    if (
      !(await run('创建 Python 环境', windows ? 'python' : 'python3', [
        '-m',
        'venv',
        'training/.venv',
      ]))
    )
      return false;
    if (
      !(await run('安装训练依赖', python, [
        '-m',
        'pip',
        'install',
        '-r',
        'training/requirements.txt',
      ]))
    )
      return false;
  }
  if (!experiment || experiment === 'training-web') {
    const { chromium } = await import('playwright');
    if (
      !process.env.BROWSER_PATH &&
      !existsSync('/usr/bin/chromium') &&
      !existsSync(chromium.executablePath())
    )
      return js('安装 Chromium', ['node_modules/playwright/cli.js', 'install', 'chromium']);
  }
  return true;
}
async function main() {
  if (argv.length && !['native', 'pipeline', 'training-web', 'history'].includes(experiment))
    throw new Error('用法 npm test [-- --experiment native|pipeline|training-web|history ...]');
  if (experiment === 'history') {
    if (!extra.length) throw new Error('缺少原版本回放路径');
    for (const path of extra)
      await js('原版录像 ' + path, [
        process.env.npm_execpath,
        '--prefix',
        'artifacts/historical',
        'run',
        'play:cli',
        '--',
        '--replay',
        resolve(path),
      ]);
    return;
  }
  if (!(await dependencies())) return;
  if (experiment) {
    if (!(await buildNative())) return;
    if (experiment === 'training-web')
      return js('训练台真实生命周期', ['tests/browser/console/training.mjs']);
    return run('性能实验 ' + experiment, python, [
      '-B',
      '-m',
      'training.tests.bench_' + experiment,
      ...extra,
    ]);
  }
  if (process.env.HAOJIE_RENDER_ONLY === '1') throw new Error('全量测试需要真实离线文件访问');
  const native = buildNative();
  const release = js('WASM 与离线发行', ['scripts/pages.mjs', '--check']);
  const training = js('训练台发行', ['scripts/training/build-web.mjs', '--check']);
  const fixtures = release.then((ok) => ok && js('WASM 夹具', ['scripts/wasm.mjs', '--fixtures']));
  const ready = Promise.all([release, fixtures]).then((values) => values.every(Boolean));
  const count = (re) => (log) => log.match(re)?.[0] ?? '';
  await Promise.all([
    js('目录', ['scripts/check-structure.mjs']),
    js('格式', [
      'node_modules/prettier/bin/prettier.cjs',
      '--config',
      'config/prettier.json',
      '--ignore-path',
      'config/prettierignore',
      '--check',
      '.',
    ]),
    run('Rust 格式', 'cargo', ['fmt', '--manifest-path', 'native/engine/Cargo.toml', '--check']),
    run('Rust 静态检查', 'cargo', ['clippy', ...cargo, '--all-targets', '--', '-D', 'warnings']),
    run('Rust 单元', 'cargo', ['test', ...cargo, '--lib'], count(/test result: .+/)),
    ready.then((ok) => ok && js('类型', ['node_modules/typescript/bin/tsc', '--noEmit'])),
    training.then((ok) => ok && js('训练台浏览器', ['tests/browser/console/views.mjs'])),
    ready.then(
      (ok) =>
        ok &&
        js(
          '离线与联机浏览器',
          ['--import', 'tsx', 'tests/browser/run.mjs'],
          count(/浏览器验收完成.+/),
        ),
    ),
    native.then(
      (ok) =>
        ok &&
        run(
          'Python 与 C ABI',
          python,
          ['-B', '-m', 'unittest', 'discover', '-s', 'training/tests', '-v'],
          (log) =>
            [log.match(/Ran \d+ tests/)?.[0], log.match(/OK \(skipped=\d+\)/)?.[0]]
              .filter(Boolean)
              .join(' '),
        ),
    ),
    Promise.all([ready, native]).then(
      ([web, rust]) =>
        web &&
        rust &&
        js(
          'TS、WASM 与跨端',
          [
            '--import',
            'tsx',
            '--test',
            '--test-reporter=spec',
            '--test-concurrency=' + Math.min(5, availableParallelism()),
            'tests/*/*.test.ts',
          ],
          (log) => log.match(/ℹ (?:tests|pass|fail|skipped) \d+/g)?.join(' '),
        ),
    ),
  ]);
}
try {
  await main();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
const failed = results.filter((r) => r.code);
console.log(
  '\n' + (experiment ? '实验' : '全仓常规测试'),
  elapsed(start) + 's',
  results.length + ' 项',
  failed.length + ' 项失败',
);
for (const r of failed) console.error(r.name, '退出码', r.code);
if (failed.length) process.exitCode = 1;
