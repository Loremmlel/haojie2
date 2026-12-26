import { execFileSync } from 'node:child_process';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function buildKernel(fixtures=false) {
  const target = 'wasm32-unknown-unknown';
  const root = 'artifacts/check-target';
  const installed = execFileSync('rustup', ['target','list','--installed'],{encoding:'utf8'});
  if (!installed.includes(target)) execFileSync('rustup',['target','add',target],{stdio:'inherit'});
  execFileSync('cargo', ['build','--manifest-path','native/engine/Cargo.toml','--locked','--lib',
    '--profile','web','--target',target,'--target-dir',root,'--no-default-features',...(fixtures?['--features','web-fixtures']:[])],{stdio:'inherit'});
  const bytes = await readFile(`${root}/${target}/web/haojie_native.wasm`);
  const output=fixtures?'artifacts/wasm/fixtures.ts':'artifacts/wasm/kernel.ts';
  const source = `export default "${bytes.toString('base64')}";\n`;
  await mkdir('artifacts/wasm',{recursive:true});
  if ((await readFile(output,'utf8').catch(()=>''))!==source) await writeFile(output,source);
}
if (process.argv[1] && import.meta.url===pathToFileURL(resolve(process.argv[1])).href) await buildKernel(process.argv.includes('--fixtures'));
