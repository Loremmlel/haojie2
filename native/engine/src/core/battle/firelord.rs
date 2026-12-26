//! 炎魔之王的目标、着弹格与波及顺序，对应 TS firelordStrike。
use crate::catalog::CombatRules;
use crate::geometry::{Target, inside, neighbors, targets};
use crate::model::{Point, State, Unit};

pub struct Strike {
    #[cfg(target_arch = "wasm32")]
    pub target: String,
    #[cfg(target_arch = "wasm32")]
    pub primary: usize,
    pub impact: Point,
    pub area: Vec<Point>,
    pub victims: Vec<Target>,
}
pub fn strike(s: &State, lord: &Unit, r: &CombatRules) -> Option<Strike> {
    if lord.silenced || !lord.has("firelord") || s.effect(lord, "freeze") {
        return None;
    }
    let in_area = |p: Point| {
        inside(p)
            && (p.x - lord.x).abs() <= r.firelord.radius
            && (p.y - lord.y).abs() <= r.firelord.radius
    };
    let enemies: Vec<_> = targets(s)
        .into_iter()
        .filter(|t| t.unit.as_ref().map_or(t.owner, Unit::side) != lord.owner)
        .collect();
    let hp = |t: &Target| t.unit.as_ref().map_or_else(|| s.bases[t.owner], |v| v.hp);
    let target = enemies
        .iter()
        .filter(|t| t.footprint_iter().any(in_area))
        .min_by(|a, b| {
            hp(b)
                .total_cmp(&hp(a))
                .then(a.at.y.total_cmp(&b.at.y))
                .then(a.at.x.total_cmp(&b.at.x))
                .then(a.id.cmp(&b.id))
        })?;
    let impact = target
        .footprint_iter()
        .filter(|p| in_area(*p))
        .min_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)))?;
    let area: Vec<_> = std::iter::once(impact).chain(neighbors(impact)).collect();
    #[cfg(target_arch = "wasm32")]
    let target = target.id.clone();
    let (mut victims, rest): (Vec<_>, Vec<_>) = enemies
        .into_iter()
        .partition(|t| t.footprint_iter().any(|p| p == impact));
    #[cfg(target_arch = "wasm32")]
    let primary = victims.len();
    victims.extend(
        rest.into_iter()
            .filter(|t| t.footprint_iter().any(|p| area[1..].contains(&p))),
    );
    Some(Strike {
        #[cfg(target_arch = "wasm32")]
        target,
        #[cfg(target_arch = "wasm32")]
        primary,
        impact,
        area,
        victims,
    })
}
