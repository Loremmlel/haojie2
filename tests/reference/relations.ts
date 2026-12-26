import { classicPosition } from './options';
import { decisionOwner } from '../../src/ai/observation';
import {
  basePoint,
  cells,
  distance,
  createAttackQuery,
  createPointAttackQuery,
  attackPath,
  topTarget,
} from '../../src/engine/core/geometry';
import {
  canAttackFriend,
  hasTrait,
  isLandmark,
  chargeFor,
  piercing,
  hasWeapon,
  allegiance,
  healingAttack,
} from '../../src/engine/core/traits';
import { transitUnit } from '../../src/engine/commands/movement';
import { getStats } from '../../src/engine/core/state';
import type { Observation } from '../../src/ai/types';
import type { Player, Target } from '../../src/engine/types';

/** 与 Rust 紧凑实体顺序相同的几何输入；完整规则查询决定射程、阻挡与当前可攻击性。 */
export function classicRelations(observation: Observation) {
  const s = classicPosition(observation),
    viewer = decisionOwner(observation),
    other = (3 - viewer) as Player;
  const entries: { side: number; target?: Target }[] = [
    { side: 0 },
    ...[viewer, other].map((p) => ({
      side: p,
      target: { id: `base-${p}`, owner: p, ...basePoint(p as Player) },
    })),
    ...s.units.map((u) => ({
      side: allegiance(s, u),
      target: { id: u.id, owner: u.owner, x: u.x, y: u.y, unit: u },
    })),
    ...[viewer, other].flatMap((p) => s.hands[p as Player].map(() => ({ side: p }))),
    ...s.pending.map((r) => ({
      side: allegiance(s, r.source),
      target: {
        id: r.source.id,
        owner: r.source.owner,
        x: r.source.x,
        y: r.source.y,
        unit: r.source,
      },
    })),
  ];
  const attacks = createAttackQuery(s),
    canAct =
      s.version === 2 &&
      !s.winner &&
      !s.pending.length &&
      s.phase === 'play' &&
      s.summonSlots !== -1 &&
      !s.summonOffer &&
      !transitUnit(s),
    top = entries.map((entry) => entry.target && topTarget(s, entry.target)),
    open = { ...s, units: [] };
  const relations: number[] = [];
  const live = new Map(s.units.map((u) => [u.id, u]));
  const ids = new Set<string>();
  const duplicated = new Set(
    s.units
      .filter((u) => {
        if (ids.has(u.id)) return true;
        ids.add(u.id);
        return false;
      })
      .map((u) => u.id),
  );
  for (let i = 0; i < entries.length; i++) {
    const source = entries[i].target?.unit;
    const stats = source && getStats(s, source);
    const range = stats?.range ?? 0;
    const ready =
      canAct &&
      source &&
      source.owner === viewer &&
      allegiance(s, source) === s.active &&
      stats!.remaining > 0 &&
      (!hasTrait(source, 4) || source.silenced || chargeFor(source, 4).readyCharge >= 2);
    let occupied: ReturnType<typeof createPointAttackQuery> | undefined;
    let empty: ReturnType<typeof createPointAttackQuery> | undefined;
    for (let j = 0; j < entries.length; j++) {
      const a = entries[i],
        b = entries[j],
        row = [0, 0, 0, 0, 0, 0, Number(a.side !== 0 && a.side === b.side), 0];
      if (a.target && b.target) {
        const from = a.target,
          to = b.target;
        row[0] = (to.x - from.x) / 9;
        row[1] = (to.y - from.y) / 13;
        const d = Math.min(
          ...(from.unit ? cells(from.unit) : [from]).flatMap((p) =>
            (to.unit ? cells(to.unit) : [to]).map((q) => distance(p, q)),
          ),
        );
        row[2] = d / 22;
        if (from.unit) {
          const u = from.unit;
          row[3] = range / 100;
          if (i !== j && d <= range) {
            const original = live.get(to.id);
            const ordinary =
              to.unit &&
              !duplicated.has(to.id) &&
              !to.id.startsWith('base-') &&
              (!original ||
                (original.x === to.x && original.y === to.y && original.size === to.unit.size));
            const field = () =>
              (occupied ??= createPointAttackQuery(piercing(u) ? open : s, u, range));
            const openField = () => (empty ??= createPointAttackQuery(open, u, range));
            const reachable = ordinary
              ? cells(to.unit!).some((p) => field().has(p))
              : attacks.path(u, to, range, undefined, piercing(u)) !== null;
            row[4] = Number(reachable);
            row[5] = Number(
              !reachable &&
                (ordinary
                  ? cells(to.unit!).some((p) => openField().has(p))
                  : attackPath(open, u, to, range, undefined, piercing(u)) !== null),
            );
            if (ready) {
              const ally = (to.unit ? allegiance(s, to.unit) : to.owner) === u.owner;
              const healing = stats!.attack < 0 || (ally && healingAttack(u));
              const excluded =
                (!to.unit && (healing || ally)) ||
                (ally && !healing && to.unit && !canAttackFriend(u, to.unit)) ||
                (to.id === u.id && !healing) ||
                (!(to.id === u.id && healing) &&
                  !top[j] &&
                  !(piercing(u) && to.unit && isLandmark(to.unit))) ||
                (!u.silenced && hasTrait(u, 9) && u.attacked.includes(to.id));
              if (!excluded) {
                if (piercing(u) && (ally || healing)) {
                  row[7] = Number(attacks.path(u, to, range, undefined, false) !== null);
                } else if (piercing(u) && !hasWeapon(u, 'u28')) {
                  row[7] = Number(
                    cells(u).some((p) =>
                      (to.unit ? cells(to.unit) : [to]).some(
                        (q) => (p.x === q.x || p.y === q.y) && distance(p, q) <= range,
                      ),
                    ),
                  );
                } else row[7] = Number(reachable);
              }
            }
          }
        }
      }
      relations.push(...row.map(Math.fround));
    }
  }
  const relative = (side: number) => (side === 0 ? 0 : side === viewer ? 1 : -1);
  const affiliations = entries.map(({ side, target }) => [
    relative(side),
    relative(target?.owner ?? side),
  ]);
  return { entities: entries.length, affiliations, relations };
}
