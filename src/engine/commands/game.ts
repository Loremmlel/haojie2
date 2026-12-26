import type {Command,GamePosition,GameState,Kind,Player,Point} from '../types';
import {query,commit,RuleError} from '../wasm';
import type {RandomSource} from '../core/random';
import {ensure} from '../core/state';
import {definition} from '../catalog';
import {refreshDeployment,createAttackQuery} from '../core/geometry';
import {addUnit} from '../setup/deployment';

export function createGame(seed=20260907,mode:'classic'|'shrine'='classic'):GameState{
  ensure(Number.isSafeInteger(seed),'种子须为整数。');
  return commit(null,'open',[seed>>>0,mode]);
}
export function hasRandomState(s: GamePosition): s is GameState {
  return 'seed' in s && typeof s.seed === 'number' && 'rng' in s && typeof s.rng === 'number';
}
export function applyCommand(previous:GameState,c:Command,roll?:RandomSource):GameState{
  ensure(hasRandomState(previous),'权威结算需要完整随机状态；玩家视图不能代替GameState。');
  return commit(previous,'apply',[c,!!roll],roll);
}
export const applyRuntimeCommand=applyCommand;
export function applySimulationCommand(previous:GamePosition,c:Command,roll:RandomSource):GamePosition{
  ensure(!('seed' in previous || 'rng' in previous),'模拟局面禁止携带裁判随机状态。');
  ensure(typeof roll==='function','模拟结算需要显式随机源。');
  return commit(previous,'simulate',[c,true],roll);
}
export type CommandInspection =
  | { status: 'available' | 'uncertain' }
  | { status: 'invalid'; message: string };
export function inspectCommand(s: GamePosition, c: Command): CommandInspection {
  try{return query(s,'inspect',c)}catch(e){
    if(e instanceof RuleError)return {status:'invalid',message:e.message};
    throw e;
  }
}
export function createCommandInspector(s:GamePosition,_attributes?:typeof import('../core/state').getStats) {
  return Object.assign((c:Command)=>inspectCommand(s,c),{
    attacks:createAttackQuery(s),
    many:(commands:Command[])=>query<CommandInspection[]>(s,'inspectMany',commands),
    points:(c:Command)=>query<{point:Point;inspection:CommandInspection}[]|null>(s,'points',c)??undefined,
  });
}
export function queryCommandError(s: GamePosition, c: Command): string | null {
  if (hasRandomState(s)) return commandError(s, c);
  const result = inspectCommand(s, c);
  return result.status === 'invalid' ? result.message : null;
}
export const canAttemptCommand = (s: GamePosition, c: Command) => queryCommandError(s, c) === null;
export function commandError(s: GameState, c: Command): string | null {
  try {
    return query(s,'error',c);
  } catch (e) {
    if (e instanceof RuleError) return e.message;
    throw e;
  }
}
export const isLegal = (s: GameState, c: Command) => commandError(s, c) === null;
export function createDemoGame(): GameState {
  const s = createGame(424242);
  s.phase = 'play';
  s.summonSlots = 0;
  s.ply = 5;
  s.turns = { 1: 3, 2: 2 };
  s.heads = { 1: 6, 2: 4 };
  s.bases = { 1: 268, 2: 234 };
  const setup: [Kind, Player, number, number][] = [
    [9, 1, 3, 5],
    [26, 1, 6, 6],
    [2, 1, 2, 4],
    ['u6', 1, 7, 3],
    [24, 2, 6, 8],
    [20, 2, 3, 7],
    ['u20', 2, 7, 10],
    [5, 2, 2, 10],
    ['u25', 2, 8, 8],
    ['u25', 2, 8, 8],
  ];
  for (const [kind, owner, x, y] of setup) {
    const u = addUnit(s, kind, owner, { x, y }, kind === 'u25' ? 'demo-clones' : undefined);
    u.born = 0;
    if (kind === 'u6') {
      u.charge = u.readyCharge = 1;
      u.chargeType = 'skill';
    }
  }
  for (const kind of [1, 8, 18, 'u5', 'u9', 'u17', 'u28'] as Kind[]) {
    const d = definition(kind),
      limit = d.spell ?? d.weapon;
    s.hands[1].push({
      id: `demo-${kind}`,
      kind,
      drawnAt: 3,
      summonedPly: s.ply,
      ...(limit !== undefined && limit >= 0 ? { expiresAt: 3 + limit } : {}),
    });
  }
  s.log = ['5 · 浩劫2.0演示局：试试大法师装备寒冰法杖、杀手攻击，以及回合末人头兑换终极召唤。'];
  s.events = [];
  refreshDeployment(s, 1);
  return s;
}
