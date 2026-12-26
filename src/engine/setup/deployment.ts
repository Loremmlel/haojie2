/** 部署与地标生命周期共用入场和旗帜同步，不反向调用战斗。 */
import { definition } from '../catalog';
import { cells, landmarkAt, occupants } from '../core/geometry';
import { template, emit, faction, resetUnit } from '../core/state';
import {
  isLandmark,
  hasTrait,
  liveLandmark,
  allegiance,
  bannerCount,
  passive,
} from '../core/traits';
import type { Landmark, Unit, Player, GamePosition, Kind, Point } from '../types';

export function addUnit(
  s: GamePosition,
  kind: Kind,
  owner: Player,
  at: Point,
  group?: string,
  charge = false,
): Unit {
  const u = template(kind, owner, s.turns[owner], at, `u${s.serial++}`);
  u.deployedAt = s.ply;
  if (group) u.group = group;
  if (['u1', 'u12', 'u12p'].includes(String(kind))) u.born--;
  if (kind === 1 && charge) {
    u.hp -= 10;
    u.maxHp -= 10;
    u.born--;
    u.chargedOnDeploy = true;
  }
  if (isLandmark(u)) (s.landmarks ??= []).push(u);
  else s.units.push(u);
  onLandmarkDeployment(s, u);
  syncBanners(s);
  emit(
    s,
    { type: 'spawn', to: at, unitId: u.id, owner, ultimate: definition(kind).tier !== 'normal' },
    `${faction(owner)}部署${definition(kind).name}`,
  );
  return u;
}

/** 永久地标独立分层，不产生尸体或免费人头。 */
export function demolish(s: GamePosition, l: Landmark) {
  l.hp = 0;
  l.dormantSince = s.ply;
  l.rebuildTicks = 0;
  l.mode = 'none';
  emit(
    s,
    { type: 'death', to: l, unitId: l.id, owner: l.owner, text: '地标休眠' },
    `${definition(l.kind).name}被摧毁，等待重建`,
  );
  syncBanners(s);
}
export function rebuildLandmarks(s: GamePosition) {
  for (const l of s.landmarks ?? []) {
    if (l.owner !== s.active) continue;
    if (l.dormantSince !== undefined && s.ply > l.dormantSince) {
      l.rebuildTicks = Math.min(definition(l.kind).landmark!.rebuild, (l.rebuildTicks ?? 0) + 1);
      if (
        l.rebuildTicks >= definition(l.kind).landmark!.rebuild &&
        occupants(s, l).every((u) => allegiance(s, u) === l.owner)
      ) {
        delete l.dormantSince;
        delete l.rebuildTicks;
        l.hp = l.maxHp;
        l.silenced = false;
        l.effects = [];
        emit(
          s,
          { type: 'spawn', to: l, unitId: l.id, owner: l.owner, text: '地标重建' },
          `${definition(l.kind).name}已重建`,
        );
      }
    }
    if (liveLandmark(l)) resetUnit(s, l);
  }
  syncBanners(s);
}
/** 只保存实际施加的生命上限差值，攻击仍由当前局面派生。 */
export function syncBanners(s: GamePosition) {
  const counts = { 1: bannerCount(s, 1), 2: bannerCount(s, 2) };
  for (const u of [...s.units, ...(s.landmarks ?? [])]) {
    const eligible = !isLandmark(u) || liveLandmark(u as Landmark);
    const next = eligible && allegiance(s, u) === u.owner ? 10 * counts[u.owner] : 0;
    const old = u.bannerHp ?? 0;
    if (next !== old) {
      u.maxHp += next - old;
      if (next > old && u.hp > 0) u.hp += next - old;
      u.bannerHp = next;
      if (u.hp > u.maxHp) u.overMaxFromBanner = true;
    }
    if (u.hp <= u.maxHp && Object.hasOwn(u, 'overMaxFromBanner')) delete u.overMaxFromBanner;
  }
}
function onLandmarkDeployment(s: GamePosition, u: Unit) {
  if (isLandmark(u)) return;
  const l = cells(u)
    .map((p) => landmarkAt(s, p))
    .find((l) => liveLandmark(l) && l.owner === u.owner && hasTrait(l, 's1'));
  if (!liveLandmark(l) || l.owner !== u.owner || !passive(s, l) || !hasTrait(l, 's1')) return;
  const wasCharge = u.chargedOnDeploy;
  // 推进冲锋号令对应的个人时钟，与金身的伤害免疫无关。
  u.offset += 2;
  resetUnit(s, u);
  u.chargedOnDeploy = true;
  if (wasCharge) u.extraOperations = (u.extraOperations ?? 0) + 1;
  emit(s, {
    type: 'skill',
    to: u,
    owner: u.owner,
    ability: 'u17',
    action: 'clock',
    text: wasCharge ? '金晔 · 冲锋与双操作' : '金晔 · 冲锋号令',
  });
}
