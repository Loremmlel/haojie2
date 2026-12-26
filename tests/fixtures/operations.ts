import encoded from '../../artifacts/wasm/fixtures';
import { connect } from '../../src/engine/wasm';
import type { RandomSource } from '../../src/engine/core/random';
import type {
  Card,
  Effect,
  GamePosition,
  Kind,
  Player,
  Point,
  Source,
  Target,
  Unit,
} from '../../src/engine/types';
import { createGame } from '../../src/engine/commands/game';

const request = connect(
  () => new WebAssembly.Module(Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0))),
);
const sources = new WeakMap<GamePosition, RandomSource>();
export function withRandomSource<T>(s: GamePosition, source: RandomSource, run: () => T) {
  sources.set(s, source);
  try {
    return run();
  } finally {
    sources.delete(s);
  }
}
// 仅用于单测直接构造中间局面，更新实体时保留夹具持有的引用。
function change<T>(s: GamePosition, name: string, ...args: unknown[]): T {
  const roll = sources.get(s);
  const { state, result } = request<{ state: GamePosition; result: T }>(
    'fixture',
    null,
    [s, name, args, !!roll],
    undefined,
    roll,
  );
  if (state) {
    const old = new Map([...s.units, ...(s.landmarks ?? [])].map((u) => [u.id, u]));
    for (const list of [state.units, state.landmarks ?? []]) {
      list.forEach((u, i) => {
        const v = old.get(u.id);
        if (!v) return;
        for (const k of Object.keys(v)) if (!(k in u)) Reflect.deleteProperty(v, k);
        list[i] = Object.assign(v, u);
      });
    }
    Object.assign(s, state);
  }
  return result;
}
export const seedFor = (min: number, max: number) =>
  change<number>(createGame(19), 'seed', min, max);
export function addUnit(
  s: GamePosition,
  k: Kind,
  p: Player,
  at: Point,
  group?: string,
  charge = false,
) {
  const id = change<string>(s, 'deploy', k, p, at, group, charge);
  return [...s.units, ...(s.landmarks ?? [])].find((u) => u.id === id)!;
}
export const draw = (s: GamePosition, _owner: Player, _count: number, ultimate: boolean) =>
  change<Card[]>(s, 'draw', ultimate);
export const resolution = () => ({});
export const damage = (s: GamePosition, t: Target, n: number, source: Source, _ctx?: object) =>
  change<number>(s, 'damage', t.id, n, source);
export const heal = (s: GamePosition, u: Unit, n: number, _ctx?: object) =>
  change(s, 'heal', u.id, n, {});
export const kill = (s: GamePosition, u: Unit, source: Source, _ctx?: object) =>
  change(s, 'kill', u.id, 0, source);
export const demolish = (s: GamePosition, u: Unit) => kill(s, u, { kind: 'expire' });
export const rebuildLandmarks = (s: GamePosition) => change(s, 'rebuild');
export const captureClockFrame = (s: GamePosition) => change(s, 'clock');
export function installEquipment(u: Unit, k: Kind, id?: string) {
  const result = change<Unit>(createGame(), 'weapon', u, k, id);
  Object.assign(u, result);
  if (!result.overMaxFromBanner) delete u.overMaxFromBanner;
}
export function addEffect(
  s: GamePosition,
  u: Unit,
  type: Effect['type'],
  owner: Player,
  delay: number,
  duration: number,
  amount?: number,
  sourceId?: string,
  global = false,
) {
  const from = s.ply + (global ? 0 : u.offset) + delay;
  u.effects.push({
    type,
    owner,
    from,
    until: from + duration,
    ...(amount === undefined ? {} : { amount }),
    ...(sourceId ? { sourceId } : {}),
    ...(global ? { global } : {}),
  });
}
export const eventActor = (u: Unit) => ({
  id: u.id,
  owner: u.owner,
  x: u.x,
  y: u.y,
  kind: u.kind,
  size: u.size,
});
