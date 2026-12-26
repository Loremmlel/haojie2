/** 同一有序集合用于载荷类型、外部解析和原生命令编号。顺序沿用原生开发协议。 */
export const commandKinds = [
  'move',
  'finish-mode',
  'attack',
  'react',
  'summon',
  'extra-summon',
  'choose-summons',
  'deploy',
  'charge',
  'equip',
  'activate-aura',
  'reroll',
  'begin',
  'skip-synthesis',
  'end',
  'synthesize',
  'craft',
  'choose-shrine',
  'finish-shrine-setup',
  'skill',
  'cast',
  'clock',
  'shatter',
] as const;
export type CommandKind = (typeof commandKinds)[number];

import { call } from '../wasm';
let supported: Set<string> | undefined;
export const isCommandKind = (value: string): value is CommandKind =>
  (supported ??= new Set(call<string[]>('commands'))).has(value);
