import { readdir } from 'node:fs/promises';
import { join } from 'node:path';

// 只检查项目维护目录；依赖、版本库及测试/构建产物不属于人工组织范围。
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
  for (const entry of entries) {
    if (!entry.isDirectory() || excluded.has(entry.name) || entry.name.endsWith('.egg-info'))
      continue;
    const path = join(directory, entry.name);
    if (entry.name === '__pycache__') {
      const sources = new Set(files.filter((f) => f.name.endsWith('.py')).map((f) => f.name));
      const bytecode = (await readdir(path)).filter((name) => name.endsWith('.pyc'));
      const orphans = bytecode.filter(
        (name) => !sources.has(name.replace(/\.[^.]+(?:\.opt-\d+)?\.pyc$/, '.py')),
      );
      if (!sources.size || orphans.length)
        throw new Error(
          `${path} 存在孤儿字节码或缺少对应 Python 源文件${orphans.length ? `：${orphans.join(', ')}` : ''}。`,
        );
      continue;
    }
    await inspect(path);
  }
}
await inspect('.');
console.log('目录组织检查通过。');
