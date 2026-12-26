import type { Kind, Player, Point } from '../types';

/** 只保存事实，不记录动画时长、渲染对象或额外游戏序号。 */
export interface EventActor extends Point {
  id: string;
  owner: Player;
  kind?: Kind;
  size: number;
}
export const EVENT_ACTIONS = [
  'attack',
  'mend',
  'charge',
  'pull',
  'rush',
  'bomb',
  'storm',
  'cross',
  'ward',
  'execution',
  'conversion',
  'freeze',
  'burn',
  'mark',
  'siphon',
  'buff',
  'equip',
  'counter',
  'judgement',
  'silence',
  'ice-mark',
  'clock',
  'inner-fire',
  'quake',
] as const;
export type EventAction = (typeof EVENT_ACTIONS)[number];
export interface EventFacts {
  action?: EventAction;
  stage?: 'apply' | 'trigger' | 'blocked';
  ability?: Kind;
  actor?: EventActor;
  subject?: EventActor;
  area?: Point[];
  causeId?: string;
  parentId?: string;
}

