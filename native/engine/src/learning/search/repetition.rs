//! 保留最近正式落子的公开局面，跨单方回合识别无进展回环。
use crate::learning::ffi::repetition_digest;
use crate::model::{Effect, Unit};
use crate::runtime::PublicPosition;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;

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
    if let Some(hits) = &mut u.received_damage {
        for hit in hits.iter_mut() {
            hit.ply = (ply - hit.ply).min(2.);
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

// 仅遍历本进程 canonical 刚写出的类型化字节。按结构跳过嵌套值，不能搜索字段名，
// 否则单位快照里的同名 ply 或字符串会被误改。只改键的临时缓冲，公开记录保持共享。
fn size(bytes: &[u8]) -> usize {
    u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize
}

fn skip(bytes: &[u8]) -> usize {
    match bytes[0] {
        0 => 1,
        1 => 2,
        2 => 9,
        3 => 9 + size(bytes),
        tag @ (4 | 5) => {
            let mut offset = 9;
            for _ in 0..size(bytes) * if tag == 5 { 2 } else { 1 } {
                offset += skip(&bytes[offset..]);
            }
            offset
        }
        _ => unreachable!("未知的规范编码类型"),
    }
}

fn field(bytes: &[u8], name: &[u8]) -> Option<usize> {
    if bytes[0] != 5 {
        return None;
    }
    let mut offset = 9;
    for _ in 0..size(bytes) {
        let end = offset + skip(&bytes[offset..]);
        if &bytes[offset + 9..end] == name {
            return Some(end);
        }
        offset = end + skip(&bytes[end..]);
    }
    None
}

fn project_deaths(bytes: &mut [u8], ply: f64) {
    let start = field(bytes, b"deaths").expect("公开局面有阵亡记录表");
    let mut offset = start + 9;
    for _ in 0..size(&bytes[start..]) {
        let record = &mut bytes[offset..];
        if let Some(at) = field(record, b"ply")
            && record[at] == 2
        {
            let value = &mut record[at + 1..at + 9];
            let age = (ply - f64::from_le_bytes(value.try_into().unwrap())).min(5.);
            value.copy_from_slice(&(if age == 0. { 0. } else { age }).to_le_bytes());
        }
        offset += skip(record);
    }
}

pub(crate) fn repetition_key(view: &PublicPosition) -> u128 {
    let state = view.position();
    let ply = state.ply;
    let turns = [0., state.turn(1), state.turn(2)];
    let mut public = state.fork();
    public.serial = 0;
    public.ply = 0.;
    // 仅写入影响当前改判的席位。
    let mut relevant_turns = std::collections::BTreeMap::new();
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
    for (owner, &turn) in turns.iter().enumerate().skip(1) {
        for card in public.hands[owner].iter_mut() {
            if card.kind.is("u13") && card.summoned_ply == Some(ply) && card.rerolled != Some(true)
            {
                relevant_turns.insert(owner.to_string(), f64::from(turn <= 5.));
            }
            if let Some(t) = card.drawn_at.as_mut() {
                *t = 0.;
            }
            if let Some(t) = card.expires_at.as_mut() {
                *t = remaining(*t, turn);
            }
            if let Some(t) = card.summoned_ply.as_mut() {
                *t = used(*t, ply);
            }
        }
        if let Some(a) = public.auras.as_mut() {
            for v in a[owner].iter_mut() {
                if let Some(t) = v.used_ply.as_mut() {
                    *t = used(*t, ply);
                }
            }
        }
    }
    for h in public.hazards.iter_mut() {
        h.due = remaining(h.due, ply);
    }
    for m in public.ice_marks.iter_mut() {
        let offset = state.unit(&m.source_id).map_or(0., |u| u.offset);
        m.due = remaining(m.due, ply + offset);
    }
    let mut bytes = public.repetition_bytes(&relevant_turns);
    if !public.deaths.is_empty() {
        project_deaths(&mut bytes, ply);
    }
    repetition_digest(&bytes)
}

#[test]
fn death_projection_matches_normalized_records_byte_for_byte() {
    use std::rc::Rc;
    let (_, mut state) = crate::runtime::play_state(17);
    let mut deaths: Vec<_> = (0..240)
        .map(|i| {
            Rc::new(json!({"id":format!("ply{i}"), "ply":i, "revived":i%2==1,
            "extra":[{"ply":19}, null, true], "unit":{"ply":42}}))
        })
        .collect();
    deaths.extend([Rc::new(json!({})), Rc::new(json!({"ply":"unknown"}))]);
    state.deaths = Rc::new(deaths);
    let turns = Default::default();
    let mut bytes = state.repetition_bytes(&turns);
    project_deaths(&mut bytes, 238.);
    let mut expected = state.fork();
    for d in Rc::make_mut(&mut expected.deaths) {
        map_time(Rc::make_mut(d).get_mut("ply"), |t| (238. - t).min(5.));
    }
    assert_eq!(state.deaths[1]["ply"], 1);
    assert!(bytes == expected.repetition_bytes(&turns));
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
