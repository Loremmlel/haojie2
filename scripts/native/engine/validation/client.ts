import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { initialRules, protocol } from '../rules-package';
import { RULESET_ID } from '../../../../src/engine/catalog';
export { protocol };

/** 实验用常驻进程，一次一个请求；超时或异常直接失败，禁止隐式回退到 TS。 */
export async function nativeClient(executable: string, timeoutMs = 60_000) {
  const child = spawn(executable, [], {
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
  });
  let stderr = '';
  let failure: Error | undefined;
  child.stderr.on('data', (chunk) => {
    stderr = (stderr + chunk).slice(-4096);
  });
  child.on('error', (error) => {
    failure = error;
  });
  const lines = createInterface({ input: child.stdout });
  const iterator = lines[Symbol.asyncIterator]();
  async function request(value: unknown): Promise<any> {
    if (failure) throw failure;
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        (async () => {
          await new Promise<void>((resolve, reject) =>
            child.stdin.write(JSON.stringify(value) + '\n', (error) =>
              error ? reject(error) : resolve(),
            ),
          );
          const line = await iterator.next();
          assert.ok(!line.done, `Rust 进程提前退出：${failure ?? stderr}`);
          const result = JSON.parse(line.value);
          assert.ok(!result.error, `Rust 协议失败：${result.error}`);
          return result;
        })(),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => {
            child.kill();
            reject(new Error(`Rust 请求超过${timeoutMs / 1000}秒`));
          }, timeoutMs);
        }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }
  const close = () => {
    lines.close();
    child.stdin.end();
    child.kill();
  };
  let commands: string[];
  try {
    const hello = await request(initialRules());
    assert.equal(hello.protocol, protocol);
    assert.equal(hello.ruleset, RULESET_ID);
    assert.equal(hello.completeEngine, true);
    assert.ok(
      Array.isArray(hello.commands) && hello.commands.every((c: unknown) => typeof c === 'string'),
    );
    commands = hello.commands;
  } catch (error) {
    close();
    throw error;
  }
  return { request, close, commands, pid: child.pid };
}
