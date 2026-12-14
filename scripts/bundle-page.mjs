import { build } from 'esbuild';

/** 离线页面和浏览器夹具共用内联边界。调用方只负责页面骨架和写入位置。 */
export async function bundlePage(entry, { define, ...options } = {}) {
  const { outputFiles, metafile } = await build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    outdir: 'dist',
    format: 'iife',
    platform: 'browser',
    target: 'es2022',
    minify: true,
    legalComments: 'inline',
    define: { 'process.env.NODE_ENV': '"production"', ...define },
    metafile: true,
    ...options,
  });
  const js = outputFiles.find((f) => f.path.endsWith('.js'))?.text;
  const css = outputFiles.find((f) => f.path.endsWith('.css'))?.text;
  if (!js || css === undefined || outputFiles.length !== 2)
    throw new Error(entry + ' 必须只生成一份脚本和一份样式。');
  if (Object.values(metafile.outputs).some((o) => o.imports.some((i) => i.external)))
    throw new Error(entry + ' 含有外部运行时依赖。');
  return {
    js: js.replace(/<\/script/gi, '<\\/script'),
    css: css.replace(/<\/style/gi, '<\\/style'),
  };
}
