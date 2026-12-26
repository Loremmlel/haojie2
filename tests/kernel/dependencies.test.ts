import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

test('公开规则入口无运行时依赖环，基础查询与部署不反向调用命令', async () => {
  // 使用发行构建实际解析的依赖，纯类型引用不会产生初始化顺序约束。
  const entry = 'src/engine/index.ts';
  const { metafile } = await build({
    entryPoints: [entry],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    packages: 'external',
    metafile: true,
    write: false,
  });
  const done = new Set<string>();
  const stack: string[] = [];
  function visit(file: string) {
    if (done.has(file)) return;
    assert.ok(!stack.includes(file), [...stack, file].join(' → '));
    stack.push(file);
    for (const { path, external } of metafile.inputs[file].imports) {
      const edge = `${file} → ${path}`;
      assert.ok(
        !external &&
          (path.startsWith('src/engine/') ||
            path === 'src/match/settings.ts' ||
            path === 'artifacts/wasm/kernel.ts' ||
            path === 'native/engine/data/rules.json'),
        edge,
      );
      if (file.startsWith('src/engine/core/'))
        assert.ok(!path.startsWith('src/engine/setup/'), edge);
      if (file.startsWith('src/engine/core/') || file.startsWith('src/engine/setup/'))
        assert.ok(!path.startsWith('src/engine/commands/'), edge);
      visit(path);
    }
    stack.pop();
    done.add(file);
  }
  visit(entry);
});
