//! 保留最近正式落子的公开局面，跨单方回合识别无进展回环。
use crate::learning::ffi::StateKey;
use crate::model::{Effect, Unit};
use crate::runtime::PublicPosition;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::rc::Rc;

fn remaining(stamp: f64, now: f64) -> f64 {
    (stamp - now).max(0.)
}

// 使用标记区分本回合和过去。个人时钟提前时，仍保留它与实际回合的差。
fn used(stamp: f64, now: f64) -> f64 {
    (stamp - now + 1.).max(0.)
}

fn map_time(field: Option<&mut Value>, normalize: impl FnOnce(f64) -> f64) {
    if let Some(field) = field
        && let Some(stamp) = field.as_f64()
    {
        *field = json!(normalize(stamp));
    }
}

fn normalize_effect(effect: &mut Effect, clock: f64) {
    effect.from = remaining(effect.from, clock);
    // 心灵之火以最大安全整数表示永久，不随经过的回合数缩短。
    if effect.until != 9_007_199_254_740_991. {
        effect.until = remaining(effect.until, clock);
    }
}

fn normalize_unit(u: &mut Unit, ply: f64, turns: &[f64; 3], deployments: &[f64]) {
    let now = ply + u.offset;
    u.born = (turns[u.owner] + u.offset / 2. - u.born).min(2.);
    // 守护和改判会比较部署先后，冲锋装备还会判断是否刚刚部署。
    let rank = deployments.partition_point(|&t| t < u.deployed_at);
    u.deployed_at = (2 * rank) as f64 + f64::from(u.deployed_at == ply);
    u.free_used = used(u.free_used, ply);
    u.reserve.last_charge = used(u.reserve.last_charge, now);
    for charge in u.ability_charges.iter_mut().flat_map(|m| m.values_mut()) {
        charge.last_charge = used(charge.last_charge, now);
    }
    for usage in u.ability_usage.iter_mut().flat_map(|m| m.values_mut()) {
        usage.free = used(usage.free, ply);
    }
    for (field, clock) in [
        ("expiresAt", ply),
        ("hookReadyAt", now),
        ("hookExpiresAt", now),
    ] {
        map_time(u.extra.get_mut(field), |t| remaining(t, clock));
    }
    map_time(u.extra.get_mut("rerollUsedPly"), |t| used(t, ply));
    if let Some(hits) = u
        .extra
        .get_mut("receivedDamage")
        .and_then(Value::as_array_mut)
    {
        for hit in hits {
            map_time(hit.get_mut("ply"), |t| (ply - t).min(2.));
        }
    }
    for effect in &mut u.effects {
        normalize_effect(
            effect,
            if effect.global == Some(true) {
                ply
            } else {
                now
            },
        );
    }
}

pub(crate) fn repetition_key(view: &PublicPosition) -> u128 {
    let state = view.position();
    let ply = state.ply;
    let turns = [0., state.turn(1), state.turn(2)];
    let mut public = state.fork();
    public.serial = 0;
    public.ply = 0.;
    public.turns.clear();
    let mut deployments: Vec<_> = state.units.iter().map(|u| u.deployed_at).collect();
    deployments.sort_unstable_by(f64::total_cmp);
    deployments.dedup();
    for u in &mut public.units {
        normalize_unit(u, ply, &turns, &deployments);
    }
    for r in &mut public.pending {
        let last_charge = r.source.reserve.last_charge;
        normalize_unit(&mut r.source, ply, &turns, &deployments);
        if r.kind == "hut-spawn" {
            // 小屋的待决快照以流水号判断同次触发。
            r.source.reserve.last_charge = used(last_charge, state.serial as f64);
        }
    }
    for effect in public.base_effects.values_mut().flatten() {
        normalize_effect(effect, ply);
    }
    if !public.deaths.is_empty() {
        for record in Rc::make_mut(&mut public.deaths) {
            // 复活只读取此前四个单方回合的阵亡记录。
            map_time(Rc::make_mut(record).get_mut("ply"), |t| (ply - t).min(5.));
        }
    }
    for (owner, &turn) in turns.iter().enumerate().skip(1) {
        let side = owner.to_string();
        if let Some(hand) = public
            .extra
            .get_mut("hands")
            .and_then(|v| v.get_mut(&side))
            .and_then(Value::as_array_mut)
        {
            for card in hand {
                // 当回合新抽的 U13 在前五个己方回合有一次自身改判。
                if card["kind"] == "u13" && card["summonedPly"] == ply && card["rerolled"] != true {
                    public.turns.insert(side.clone(), f64::from(turn <= 5.));
                }
                map_time(card.get_mut("drawnAt"), |_| 0.);
                map_time(card.get_mut("expiresAt"), |t| remaining(t, turn));
                map_time(card.get_mut("summonedPly"), |t| used(t, ply));
            }
        }
        if let Some(auras) = public
            .extra
            .get_mut("auras")
            .and_then(|v| v.get_mut(&side))
            .and_then(Value::as_array_mut)
        {
            for aura in auras {
                map_time(aura.get_mut("usedPly"), |t| used(t, ply));
            }
        }
    }
    for field in ["hazards", "iceMarks"] {
        if let Some(rows) = public.extra.get_mut(field).and_then(Value::as_array_mut) {
            for row in rows {
                let offset = if field == "iceMarks" {
                    row["sourceId"]
                        .as_str()
                        .and_then(|id| state.unit(id))
                        .map_or(0., |u| u.offset)
                } else {
                    0.
                };
                map_time(row.get_mut("due"), |t| remaining(t, ply + offset));
            }
        }
    }
    StateKey::new(crate::canonical::bytes(&public)).short
}

#[derive(Default, Clone, Deserialize, Serialize)]
pub(crate) struct Repetitions(VecDeque<[u64; 2]>);

impl Repetitions {
    pub fn push(&mut self, key: u128) {
        self.0.push_back([key as u64, (key >> 64) as u64]);
        if self.0.len() > 128 {
            self.0.pop_front();
        }
    }
    pub fn contains(&self, key: u128) -> bool {
        self.0.contains(&[key as u64, (key >> 64) as u64])
    }
}
