import { readdir } from 'node:fs/promises';
import { join } from 'node:path';

// 只统计项目维护文件；依赖、版本库及测试/构建产物不属于人工组织范围。
const excluded = new Set([
  '.git',
  '.codex-remote-attachments',
  'node_modules',
  'dist',
  'build',
  'artifacts',
  'target',
  '.venv',
  '.ruff_cache',
]);
async function inspect(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  if (!entries.length) throw new Error(`${directory} 是空目录。`);
  const files = entries.filter((entry) => entry.isFile());
  if (files.length > 10)
    throw new Error(`${directory} 有 ${files.length} 个文件，请按职责分组（上限10）。`);
  for (const entry of entries) {
    if (!entry.isDirectory() || excluded.has(entry.name) || entry.name.endsWith('.egg-info'))
      continue;
    const path = join(directory, entry.name);
    if (entry.name === '__pycache__') {
      const sources = new Set(files.filter((f) => f.name.endsWith('.py')).map((f) => f.name));
      const bytecode = (await readdir(path)).filter((name) => name.endsWith('.pyc'));
      if (
        !sources.size ||
        (bytecode.length &&
          !bytecode.some((name) => sources.has(name.replace(/\.[^.]+(?:\.opt-\d+)?\.pyc$/, '.py'))))
      )
        throw new Error(`${path} 缺少对应的 Python 源文件。`);
      continue;
    }
    await inspect(path);
  }
}
await inspect('.');
console.log('目录组织检查通过。');
