//! 极难档的交换估值。路径、攻击概率和行动窗口沿用共享查询，实际命令仍由引擎结算。
use super::{
    evaluation::material,
    spatial::{action_window, stats_for},
    threats::{hit_packets, incoming, pressure, ready},
};
use crate::{
    geometry::{self, Target},
    model::{Catalog, State, Unit},
    resolution::guardian,
};

// 尚未执行第一条命令的旧档只有总标记，视为现有保护均已用过。
fn guarded(s: &State, u: &Unit, c: &Catalog) -> bool {
    (!u.guard_used || u.extra.contains_key("guardSourceIds")) && guardian(s, u, c).is_some()
}

pub fn position(s: &State, u: &Unit, c: &Catalog) -> f64 {
    if u.kind.is("wall") {
        return -material(s, u, c);
    }
    let st = stats_for(s, u, c);
    let base = geometry::base_point(3 - u.owner);
    let gap = (geometry::distance(u.at(), base) - st.range).max(0.);
    let advance = if st.attack > 0. || u.any(&["u12", "u12p", "u14"]) {
        36. / (1. + gap * 0.24) + (9. - gap).max(0.) * 1.5
    } else {
        0.
    };
    let mut value = advance - (u.x - 5.).abs() * 1.4;
    // 友方火力可覆盖的落点提供有限的掩护收益。
    let cover = s
        .units
        .iter()
        .filter(|ally| {
            if ally.id == u.id || ally.side() != u.owner {
                return false;
            }
            let fire = stats_for(s, ally, c);
            fire.attack > 0.
                && !fire.frozen
                && !fire.stunned
                && geometry::distance(u.at(), ally.at()) <= fire.range
        })
        .take(3)
        .count();
    value += cover as f64 * 4.;
    if guarded(s, u, c) {
        value += 14. + material(s, u, c).min(120.) * 0.12;
    }
    if !u.silenced {
        // 能反复产生兵力、刷新手牌、提供多段输出的棋子值得保护。
        value += match u.kind.key_ref().as_ref() {
            "11" => 36.,
            "23" => 13.,
            "26" | "u8" => 10. + u.kills.min(5.) * 5.,
            "u1" | "u10" | "u18" => 24.,
            "u12" | "u12p" => 24. + u.reserve.charge.min(1.) * 24.,
            "u13" | "u19" | "u22" => 38.,
            "u25" => -14.,
            _ => 0.,
        };
    }
    value
}

/// 移动占用一次行动，落点只计后续站位价值，不合并进本轮可用伤害。
pub(super) fn siege(
    s: &State,
    u: &Unit,
    base: &Target,
    direct: f64,
    c: &Catalog,
) -> Option<(f64, crate::model::Point)> {
    let value = |v: &Unit, damage: f64| {
        damage.min(50.) * (0.25 + (1. - incoming(s, v, false, c) / v.hp).max(0.))
    };
    if direct > 0. {
        return Some((value(u, direct), u.at()));
    }
    let st = stats_for(s, u, c);
    if st.attack <= 0.
        || st.movement < 1.
        || u.mode != "none"
        || geometry::distance(u.at(), base.at) > st.range + st.movement + 2. * (u.size - 1.)
        || !ready(s, u, c)
    {
        return None;
    }
    let straight = u.has("13") && !u.silenced;
    let mut best = None;
    for p in geometry::all_cells() {
        if geometry::distance(p, base.at) > st.range + 2. * (u.size - 1.)
            || geometry::distance(p, u.at()) > st.movement
            || geometry::movement_path(s, u, p, st.movement, straight, c).is_none()
        {
            continue;
        }
        let mut moved = u.fork();
        moved.x = p.x;
        moved.y = p.y;
        let damage = pressure(s, &moved, base, "", c);
        if damage <= 0. {
            continue;
        }
        let score = value(&moved, damage) * 0.6;
        if best.is_none_or(|(old, at)| {
            score > old
                || (score == old
                    && geometry::distance(p, base.at) < geometry::distance(at, base.at))
        }) {
            best = Some((score, p));
        }
    }
    best
}

/// 先找可以集火的目标，再按单位火力的交换收益分配攻击者。每名攻击者只用一次，
/// 同一目标也只计一次损失。未轮到的一方按较低权重估算反击。
pub fn offense(
    s: &State,
    owner: usize,
    first: usize,
    c: &Catalog,
    exposed: &mut std::collections::HashSet<String>,
) -> (f64, f64) {
    let view = action_window(s, owner, owner != first);
    let attackers: Vec<_> = view.units.iter().filter(|u| u.side() == owner).collect();
    // 先手预计能集火打掉的棋子只保留少量还击潜力。
    let readiness: Vec<_> = attackers
        .iter()
        .map(|u| {
            if exposed.contains(u.id.as_str()) {
                0.18
            } else {
                1.
            }
        })
        .collect();
    let base = geometry::find_target(&view, &format!("base-{}", 3 - owner)).unwrap();
    let mut fire = Vec::new();
    for victim in &view.units {
        if victim.side() != 3 - owner || victim.kind.is("wall") {
            continue;
        }
        let target = Target::from(victim);
        if !geometry::top_target(&view, &target, c) {
            continue;
        }
        let mut hits: Vec<_> = attackers
            .iter()
            .enumerate()
            .filter_map(|(i, u)| {
                let damage = readiness[i] * pressure(&view, u, &target, "", c);
                (damage > 0.).then_some((i, damage))
            })
            .collect();
        if hits.is_empty() {
            continue;
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut damage = 0.;
        let mut needed = 0;
        for (_, hit) in &hits {
            damage += hit;
            needed += 1;
            if damage >= victim.hp {
                break;
            }
        }
        let asset = material(&view, victim, c);
        let protected = guarded(&view, victim, c);
        let kill = if protected { 0.22 } else { 0.85 };
        let loss = move |amount: f64| {
            let fraction = (amount / victim.hp.max(1.)).min(1.);
            fraction * (asset * 0.32 + victim.hp * 0.28)
                + if amount >= victim.hp {
                    asset * kill
                } else {
                    0.
                }
        };
        fire.push((loss(damage) / needed as f64, hits, victim, protected, loss));
    }
    fire.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut spent = vec![false; attackers.len()];
    let mut gain = 0.;
    for (_, hits, victim, protected, loss) in fire {
        let mut damage = 0.;
        for (i, hit) in hits {
            if spent[i] {
                continue;
            }
            spent[i] = true;
            damage += hit;
            if damage >= victim.hp {
                break;
            }
        }
        if owner == first && !protected && damage >= victim.hp {
            exposed.insert(victim.id.clone());
        }
        gain += loss(damage);
    }
    let hp = s.bases[3 - owner];
    let mut fixed = 0.;
    let mut free = 0.;
    let mut sustained = 0.;
    let mut spread = indexmap::IndexMap::<u64, f64>::new();
    for (i, u) in attackers.iter().enumerate() {
        let direct = pressure(&view, u, &base, "", c);
        sustained += readiness[i] * siege(&view, u, &base, direct, c).map_or(0., |r| r.0);
        let amount = readiness[i] * direct;
        if amount <= 0. {
            continue;
        }
        if !spent[i] {
            free += amount;
        }
        // 区分暴击均伤和击破基地的概率。复杂特效与预计被先手消灭的火力沿用折算值。
        let packets = hit_packets(&view, u, &base, None, c);
        let shots = stats_for(&view, u, c).remaining;
        let mean = packets
            .iter()
            .map(|p| p.damage * p.probability)
            .sum::<f64>();
        if packets.len() == 1
            || readiness[i] < 1.
            || shots.fract() != 0.
            || (mean * shots - amount).abs() > 1e-8
        {
            fixed += amount;
            continue;
        }
        if spread.is_empty() {
            spread.insert(0.0f64.to_bits(), 1.);
        }
        for _ in 0..shots as usize {
            let mut next = indexmap::IndexMap::new();
            for (damage, weight) in &spread {
                for p in &packets {
                    let hit = hp.min(f64::from_bits(*damage) + p.damage);
                    *next.entry(hit.to_bits()).or_insert(0.) += weight * p.probability;
                }
            }
            spread = next;
        }
    }
    let urgent = owner == first;
    let value = |damage: f64| {
        damage.min(hp) * 0.35
            + if damage >= hp {
                if urgent { 2400. } else { 260. }
            } else if damage > hp * 0.6 {
                if urgent { 130. } else { 50. }
            } else {
                0.
            }
    };
    let threat = if spread.is_empty() {
        value(fixed)
    } else {
        spread
            .into_iter()
            .map(|(damage, weight)| weight * value(fixed + f64::from_bits(damage)))
            .sum()
    };
    let race = hp * 0.95 + hp.min(130.) * 0.95 + hp.min(55.) * 1.5;
    (
        threat + free.min(hp) * 0.65 - race,
        gain * if urgent { 0.67 } else { 0.36 } + sustained * 0.35,
    )
}
