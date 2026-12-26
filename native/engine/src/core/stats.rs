use crate::geometry::{AttackQuery, Target, attack_path, cell_iter, within_attack_distance};
use crate::model::{Catalog, Kind, State, Unit, extra_number};
use crate::movement::{mobility, reserve};

#[derive(Clone)]
pub struct Stats {
    pub attack: f64,
    pub range: f64,
    pub actions: f64,
    pub remaining: f64,
    pub movement: f64,
    pub operation_limit: f64,
    pub operations_left: f64,
    pub frozen: bool,
    pub stunned: bool,
    pub sleeping: bool,
}
pub fn attack_charge(u: &Unit, catalog: &Catalog) -> Option<Kind> {
    u.native_and_traits()
        .find(|k| catalog.by_kind(k).actions == 0.5)
        .cloned()
}
pub fn banner_count(s: &State, owner: usize) -> usize {
    s.landmarks()
        .iter()
        .filter(|u| u.live() && u.owner == owner && !u.silenced && u.has("s8"))
        .count()
}

/// 完整属性查询与 TS getStats 对照；攻击光环只读印刷射程，禁止递归求攻击力。
pub fn stats(s: &State, u: &Unit, catalog: &Catalog) -> Stats {
    stats_inner(s, u, catalog, None)
}

/// 同一不可变局面下复用 AttackQuery 缓存圣者光环可达性，结果与 stats 完全一致。
pub(crate) fn stats_with_attacks(
    s: &State,
    u: &Unit,
    catalog: &Catalog,
    attacks: &mut AttackQuery,
) -> Stats {
    stats_inner(s, u, catalog, Some(attacks))
}

fn stats_inner(s: &State, u: &Unit, catalog: &Catalog, attacks: Option<&mut AttackQuery>) -> Stats {
    let d = catalog.by_kind(&u.kind);
    let enabled = !u.silenced;
    let mobility = mobility(s, u, catalog);
    let crate::movement::Mobility {
        locked,
        left,
        movement,
        frozen,
        stunned,
        sleeping,
        ..
    } = mobility;
    let mut attack = d.attack + extra_number(u, "attackBonus");
    let mut range = d.range + extra_number(u, "rangeBonus");
    let mut actions = if d.landmark.is_some() || (d.actions > 0.0 && d.actions < 1.0) {
        1.0
    } else {
        d.actions
    };
    if enabled && u.has("3p") {
        let n = s
            .units
            .iter()
            .filter(|v| {
                cell_iter(v, v.at()).any(|p| (p.x - u.x).abs().max((p.y - u.y).abs()) <= 1.0)
            })
            .count() as f64;
        attack = (40.0 - 5.0 * n).max(0.0) + extra_number(u, "attackBonus");
        range = n + extra_number(u, "rangeBonus");
    }
    if enabled && u.has("4") && reserve(u, &Kind::Number(4), catalog).charge >= 5.0 {
        range += 1.0;
    }
    if enabled && u.has("15") {
        let r = reserve(u, &Kind::Number(15), catalog);
        if r.charge_type.as_str() == "attack" {
            attack += r.charge * catalog.combat.accumulator.attack;
            range += r.charge * catalog.combat.accumulator.range;
        }
    }
    if enabled && u.has("u2") {
        attack += reserve(u, &Kind::Text("u2".into()), catalog).charge * 15.0;
    }
    if enabled && u.has("u6") && u.weapon("u5") {
        attack = 10.0 + extra_number(u, "attackBonus");
    }
    if u.weapon("u5") || u.weapon("s16") {
        range += 1.0;
    }
    if u.weapon("s2") || u.weapon("s15") {
        attack += 20.0;
    }
    if u.weapon("u11") {
        attack += 5.0;
    }
    actions -= f64::from(mobility.adjacent_enemy);
    attack += mobility.attack_bonus;
    if !u.refuses_friendly_attack_buff() && u.side() == u.owner {
        let mut sources = 0;
        sage_sources(s, u, catalog, attacks, |_| sources += 1);
        attack += sources as f64 * catalog.combat.sage_aura_attack;
        attack += banner_count(s, u.owner) as f64 * 10.0;
    }
    if mobility.inner_fire {
        attack = u.hp;
    }
    let negative = d.attack < 0.0 || (enabled && u.has("s14"));
    if negative {
        attack = -20.0;
    }
    let reserve = attack_charge(u, catalog).map(|k| reserve(u, &k, catalog));
    let half_locked = reserve
        .as_ref()
        .is_some_and(|r| r.charge_type.as_str() != "attack" || r.ready_charge < 1.0);
    let remaining = if locked || half_locked || (enabled && u.has("firelord")) {
        0.0
    } else if u.mode == "attack" {
        (actions - u.shots).max(0.0)
    } else if u.mode == "none" && (left > 0.0 || u.bonus_attacks > 0.0) {
        actions
    } else {
        0.0
    };
    Stats {
        attack: if negative { -20.0 } else { attack.max(0.0) },
        range: range.max(0.0),
        actions: actions.max(0.0),
        remaining,
        movement,
        operation_limit: mobility.limit,
        operations_left: left,
        frozen,
        stunned,
        sleeping,
    }
}

pub fn prune_siphons(s: &mut State, catalog: &Catalog) {
    s.siphons = s
        .siphons
        .iter()
        .filter(|link| {
            let Some(u) = s.units.iter().find(|u| u.id == link.source_id) else {
                return false;
            };
            if u.silenced {
                return false;
            }
            let a = crate::geometry::find_target(s, &link.from_id);
            let b = crate::geometry::find_target(s, &link.to_id);
            let range = stats(s, u, catalog).range;
            a.zip(b).is_some_and(|(a, b)| {
                attack_path(s, u, &a, range, None, false).is_some()
                    && attack_path(s, u, &b, range, None, false).is_some()
            })
        })
        .cloned()
        .collect();
}

pub(crate) fn sage_sources(
    s: &State,
    u: &Unit,
    catalog: &Catalog,
    mut attacks: Option<&mut AttackQuery>,
    mut visit: impl FnMut(&Unit),
) {
    if u.refuses_friendly_attack_buff() || u.side() != u.owner {
        return;
    }
    let sages = s.units.placement().sages();

    if !sages.is_empty() {
        let mut target = None;
        for &i in sages {
            let v = &s.units[i];
            if v.owner != u.owner {
                continue;
            }
            let sage_range = catalog.by_kind(&v.kind).range
                + extra_number(v, "rangeBonus")
                + if v.weapon("u5") || v.weapon("s16") {
                    1.0
                } else {
                    0.0
                };
            // 曼哈顿距离已超射程时绝无合法攻击路径，直接跳过建目标与寻路。
            if !within_attack_distance(v, cell_iter(u, u.at()), sage_range) {
                continue;
            }
            let target_ref = target.get_or_insert_with(|| Target::from(u));
            let reachable = match attacks.as_deref_mut() {
                Some(query) => query
                    .path(s, v, target_ref, sage_range, None, false)
                    .is_some(),
                None => attack_path(s, v, target_ref, sage_range, None, false).is_some(),
            };
            if reachable {
                visit(v);
            }
        }
    }
}
