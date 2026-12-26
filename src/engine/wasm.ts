import encoded from '../../artifacts/wasm/kernel';
import type { GamePosition, Unit } from './types';
import type { RandomSource } from './core/random';

export class RuleError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RuleError';
  }
}
interface Port extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  input(size: number): number;
  request(): number;
  output(): number;
}
const encoder = new TextEncoder(),
  decoder = new TextDecoder();
let module: WebAssembly.Module | undefined;
export function kernelModule() {
  return (module ??= new WebAssembly.Module(
    Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0)),
  ));
}
export function attachKernel(value: WebAssembly.Module) {
  if (module && module !== value) throw new Error('不能替换运行中的规则实例');
  module = value;
}
export function connect(compile: () => WebAssembly.Module) {
  let port: Port | undefined;
  let source: RandomSource | undefined;
  let failed: { error: unknown } | undefined;
  function createPort() {
    const host = {
      clock: () => performance.now(),
      draw(ptr: number, len: number) {
        try {
          const value = source!(Array.from(new Float64Array(port!.memory.buffer, ptr, len)));
          if (!(value >= 0 && value < 1))
            throw new Error('Random source must return a value in [0, 1).');
          return value;
        } catch (error) {
          failed = { error };
          return NaN;
        }
      },
    };
    return new WebAssembly.Instance(compile(), { host }).exports as Port;
  }
  return function request<T>(
    op: string,
    id: number | null,
    args: unknown,
    to?: number,
    roll?: RandomSource,
  ): T {
    if (source) throw new Error('随机回调不能重入规则引擎');
    const api = (port ??= createPort());
    const bytes = encoder.encode(JSON.stringify({ op, id, args, to }));
    const start = api.input(bytes.length);
    new Uint8Array(api.memory.buffer, start, bytes.length).set(bytes);
    source = roll;
    try {
      const n = api.request();
      if (failed) throw failed.error;
      const result = JSON.parse(decoder.decode(new Uint8Array(api.memory.buffer, api.output(), n)));
      if ('Err' in result)
        throw new RuleError(op === 'load' ? '局面损坏：' + result.Err : result.Err);
      return result.Ok;
    } finally {
      source = undefined;
      failed = undefined;
    }
  };
}
const request = connect(kernelModule);
export function entity(s: GamePosition, u: Unit) {
  return s.units.includes(u) ||
    s.landmarks?.some((l) => l === u && l.hp > 0 && l.dormantSince === undefined)
    ? u.id
    : u;
}
// 槽按实例循环回收。旧快照、外部编辑和跨线程副本按需重导，不能命中重用后的身份。
interface Binding {
  id: number;
  text: string;
}
const readonly = new WeakSet<GamePosition>();
/** 只标记由策略独占、查询期间不再写入的搜索分支。 */
export function borrowPosition<T extends GamePosition>(s: T): T {
  readonly.add(s);
  return s;
}
const bindings = new WeakMap<GamePosition, Binding>(),
  slots: Binding[] = [];
let cursor = 0;
function reserve() {
  const id = cursor;
  cursor = (cursor + 1) % 128;
  return id;
}
function bind(s: GamePosition, id: number, text = JSON.stringify(s)) {
  const entry = { id, text };
  bindings.set(s, entry);
  slots[id] = entry;
  return id;
}
function handle(s: GamePosition) {
  const old = bindings.get(s);
  if (old && slots[old.id] === old && readonly.has(s)) return old.id;
  const text = JSON.stringify(s);
  if (old && slots[old.id] === old && old.text === text) return old.id;
  const id = reserve();
  request('load', 0, s, id);
  return bind(s, id, text);
}
export function query<T>(s: GamePosition, op: string, ...args: unknown[]): T {
  return request(op, handle(s), args);
}
export function call<T>(op: string, ...args: unknown[]): T {
  return request(op, null, args);
}
export function commit<T extends GamePosition>(
  s: GamePosition | null,
  op: string,
  args: unknown[],
  roll?: RandomSource,
): T {
  const id = s ? handle(s) : 0,
    to = reserve();
  let result: T;
  if (!s) result = request<T>(op, id, args, to, roll);
  else {
    const before = slots[id].text;
    const { set, remove } = request<{ set: Partial<T>; remove: string[] }>(op, id, args, to, roll);
    result = JSON.parse(before);
    for (const k of remove) Reflect.deleteProperty(result, k);
    for (const k of ['units', 'landmarks', 'deaths'] as const) {
      const list = set[k],
        previous = result[k];
      if (list && previous)
        for (let i = 0; i < list.length; i++) if (list[i] === null) list[i] = previous[i];
    }
    for (const [key, value] of Object.entries(set))
      Object.defineProperty(result, key, {
        value,
        writable: true,
        enumerable: true,
        configurable: true,
      });
  }
  bind(result, to);
  return result;
}
