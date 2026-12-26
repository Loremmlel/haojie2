import { call } from '../wasm';
import type { Kind } from '../types';
export interface DamagePacket {
  damage: number;
  probability: number;
}
export const attackProfile = (
  kind: Kind,
  attack: number,
  kills: number,
  silenced: boolean,
  base: boolean,
) =>
  call<{ packets: DamagePacket[]; cuts?: number[] }>(
    'profile',
    kind,
    attack,
    kills,
    silenced,
    base,
  );
export function combinedAttackPackets(
  kinds: readonly Kind[],
  attack: number,
  kills: number,
  silenced: boolean,
  base: boolean,
): DamagePacket[] {
  let result: DamagePacket[] = [{ damage: attack, probability: 1 }];
  for (const kind of kinds)
    result = result.flatMap((p) =>
      attackProfile(kind, p.damage, kills, silenced, base).packets.map((q) => ({
        damage: q.damage,
        probability: p.probability * q.probability,
      })),
    );
  return result;
}
