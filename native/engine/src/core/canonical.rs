//! 既有规范字节流的类型化出口。固定字段按 UTF-8 次序列出；仅动态键排序。
//! flatten 扩展的同名键仍覆盖固定字段，缺失与 null、-0 与 0 的旧语义不变。
use crate::model::*;
use serde_json::Value;
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, rc::Rc};

pub trait Sink {
    fn put(&mut self, bytes: &[u8]);

    // 一次动态派发写一个字段。搜索摘要依赖每次 put 的边界，不能把相邻片段直接拼接。
    fn tagged(&mut self, tag: u8, payload: [u8; 8]) {
        self.put(&[tag]);
        self.put(&payload);
    }

    fn text(&mut self, value: &str) {
        self.tagged(3, (value.len() as u64).to_le_bytes());
        self.put(value.as_bytes());
    }
}
impl Sink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}
struct Fnv64(u64);
impl Sink for Fnv64 {
    fn put(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
}
pub fn digest(value: &impl Canonical) -> u64 {
    let mut hash = Fnv64(0xcbf29ce484222325);
    value.write(&mut hash);
    hash.0
}
pub fn key(value: &impl Canonical) -> String {
    format!("ak1-{:016x}", digest(value))
}

pub trait Canonical {
    fn write(&self, out: &mut dyn Sink);
}
pub fn bytes(value: &impl Canonical) -> Vec<u8> {
    let mut out = Vec::new();
    value.write(&mut out);
    out
}
#[cfg(test)]
pub fn hash(value: &impl Canonical) -> String {
    format!("{:x}", Sha256::digest(bytes(value)))
}
fn size(out: &mut dyn Sink, tag: u8, size: usize) {
    out.tagged(tag, (size as u64).to_le_bytes());
}
impl Canonical for str {
    fn write(&self, out: &mut dyn Sink) {
        out.text(self);
    }
}
impl Canonical for String {
    fn write(&self, out: &mut dyn Sink) {
        self.as_str().write(out);
    }
}
impl Canonical for bool {
    fn write(&self, out: &mut dyn Sink) {
        out.put(&[1, u8::from(*self)]);
    }
}
impl Canonical for f64 {
    fn write(&self, out: &mut dyn Sink) {
        // serde_json 对非有限数值输出 null；入口规则仍负责拒绝非法状态。
        if !self.is_finite() {
            out.put(&[0]);
            return;
        }
        out.tagged(2, (if *self == 0.0 { 0.0 } else { *self }).to_le_bytes());
    }
}
macro_rules! numbers {
    ($($t:ty),*) => { $(impl Canonical for $t {
        fn write(&self, out: &mut dyn Sink) { (*self as f64).write(out); }
    })* };
}
numbers!(u8, u32, u64, usize, i32);
impl Canonical for Rc<str> {
    fn write(&self, out: &mut dyn Sink) {
        self.as_ref().write(out)
    }
}
impl<T: Canonical> Canonical for Sides<T> {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[field("1", &self.one), field("2", &self.two)],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl<T: Canonical> Canonical for Optional<T> {
    fn write(&self, out: &mut dyn Sink) {
        if let Some(v) = self.as_ref() {
            v.write(out)
        } else {
            out.put(&[0])
        }
    }
}
fn present_field<'a, T: Canonical>(key: &'a str, v: &'a Optional<T>) -> Field<'a> {
    (key, (!v.missing()).then_some(v as &dyn Canonical))
}
impl Canonical for Winner {
    fn write(&self, out: &mut dyn Sink) {
        match self {
            Self::Side(p) => p.write(out),
            Self::Draw(_) => "draw".write(out),
            Self::Legacy(b) => b.write(out),
            Self::Null(_) => out.put(&[0]),
        }
    }
}
impl<T: Canonical> Canonical for Rc<T> {
    fn write(&self, out: &mut dyn Sink) {
        self.as_ref().write(out);
    }
}
impl<T: Canonical> Canonical for Vec<T> {
    fn write(&self, out: &mut dyn Sink) {
        size(out, 4, self.len());
        for v in self {
            v.write(out);
        }
    }
}
type Field<'a> = (&'a str, Option<&'a dyn Canonical>);
fn field<'a, T: Canonical>(name: &'a str, value: &'a T) -> Field<'a> {
    (name, Some(value))
}
fn optional<'a, T: Canonical>(name: &'a str, value: &'a Option<T>) -> Field<'a> {
    (name, value.as_ref().map(|v| v as &dyn Canonical))
}
fn write_object_merged<'a>(
    out: &mut dyn Sink,
    fixed: &[Field<'a>],
    extra: &[(&'a str, &'a dyn Canonical)],
) {
    // 两侧均已按 UTF-8 升序排列，一次线性双指针扫描计算合并后字段总数，避免逐项二分查找。
    let mut count = extra.len();
    let mut at = 0;
    for &(key, value) in fixed {
        while at < extra.len() && extra[at].0 < key {
            at += 1;
        }
        if at < extra.len() && extra[at].0 == key {
            at += 1;
        } else if value.is_some() {
            count += 1;
        }
    }
    size(out, 5, count);
    let mut at = 0;
    for &(key, value) in fixed {
        while at < extra.len() && extra[at].0 < key {
            extra[at].0.write(out);
            extra[at].1.write(out);
            at += 1;
        }
        if at < extra.len() && extra[at].0 == key {
            extra[at].0.write(out);
            extra[at].1.write(out);
            at += 1;
        } else if let Some(value) = value {
            key.write(out);
            value.write(out);
        }
    }
    for &(key, value) in &extra[at..] {
        key.write(out);
        value.write(out);
    }
}
fn object<'a>(
    out: &mut dyn Sink,
    fixed: &[Field<'a>],
    mut extra: impl Iterator<Item = (&'a str, &'a dyn Canonical)>,
) {
    debug_assert!(fixed.windows(2).all(|p| p[0].0 < p[1].0));
    let Some(first) = extra.next() else {
        let count = fixed.iter().filter(|(_, v)| v.is_some()).count();
        size(out, 5, count);
        for &(key, value) in fixed {
            if let Some(value) = value {
                key.write(out);
                value.write(out);
            }
        }
        return;
    };
    // 绝大多数单位/局面扩展字段不超过 8 个，用栈数组原地排序省去堆分配。
    let mut stack = [first; 8];
    let mut len = 1usize;
    let mut spill: Option<Vec<(&'a str, &'a dyn Canonical)>> = None;
    for item in extra {
        if let Some(vec) = &mut spill {
            vec.push(item);
        } else if len < stack.len() {
            stack[len] = item;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(16);
            vec.extend_from_slice(&stack);
            vec.push(item);
            spill = Some(vec);
        }
    }
    if let Some(mut vec) = spill {
        vec.sort_unstable_by_key(|v| v.0);
        write_object_merged(out, fixed, &vec);
    } else {
        stack[..len].sort_unstable_by_key(|v| v.0);
        write_object_merged(out, fixed, &stack[..len]);
    }
}
fn fields(out: &mut dyn Sink, values: &[Field<'_>]) {
    object(out, values, std::iter::empty());
}
impl<T: Canonical> Canonical for BTreeMap<String, T> {
    fn write(&self, out: &mut dyn Sink) {
        size(out, 5, self.len());
        for (key, value) in self {
            key.write(out);
            value.write(out);
        }
    }
}
impl<T: Canonical> Canonical for indexmap::IndexMap<String, T> {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[],
            self.iter().map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for Value {
    fn write(&self, out: &mut dyn Sink) {
        match self {
            Value::Null => out.put(&[0]),
            Value::Bool(v) => v.write(out),
            Value::Number(v) => v.as_f64().unwrap().write(out),
            Value::String(v) => v.write(out),
            Value::Array(v) => v.write(out),
            Value::Object(v) => {
                size(out, 5, v.len());
                for (k, value) in v {
                    k.write(out);
                    value.write(out);
                }
            }
        }
    }
}
impl Canonical for Point {
    fn write(&self, out: &mut dyn Sink) {
        fields(out, &[field("x", &self.x), field("y", &self.y)]);
    }
}
impl Canonical for std::borrow::Cow<'_, str> {
    fn write(&self, out: &mut dyn Sink) {
        self.as_ref().write(out);
    }
}
impl Canonical for Command {
    fn write(&self, out: &mut dyn Sink) {
        let name = self.kind_name();
        let mut values: Vec<(&str, &dyn Canonical)> = vec![("type", &name)];
        macro_rules! known {
            ($f:ident,$k:literal) => {
                if let Some(v) = &self.$f {
                    values.push(($k, v));
                }
            };
        }
        crate::model::command_fields!(known);
        object(out, &[], values.into_iter());
    }
}
impl Canonical for &str {
    fn write(&self, out: &mut dyn Sink) {
        (*self).write(out);
    }
}
impl Canonical for Kind {
    fn write(&self, out: &mut dyn Sink) {
        match self {
            Self::Number(n) => n.write(out),
            Self::Text(s) => s.as_ref().write(out),
        }
    }
}
impl Canonical for ChargeMode {
    fn write(&self, out: &mut dyn Sink) {
        self.as_str().write(out);
    }
}
impl Canonical for Charge {
    fn write(&self, out: &mut dyn Sink) {
        fields(
            out,
            &[
                field("charge", &self.charge),
                field("chargeType", &self.charge_type),
                field("lastCharge", &self.last_charge),
                field("readyCharge", &self.ready_charge),
            ],
        );
    }
}
impl Canonical for AbilityUsage {
    fn write(&self, out: &mut dyn Sink) {
        fields(out, &[field("free", &self.free), field("once", &self.once)]);
    }
}
impl Canonical for Effect {
    fn write(&self, out: &mut dyn Sink) {
        fields(
            out,
            &[
                optional("amount", &self.amount),
                field("from", &self.from),
                optional("global", &self.global),
                field("owner", &self.owner),
                optional("sourceId", &self.source_id),
                field("type", &self.kind),
                field("until", &self.until),
            ],
        );
    }
}
impl Canonical for Unit {
    fn write(&self, out: &mut dyn Sink) {
        (**self).write(out);
    }
}
impl Canonical for UnitData {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                optional("abilityCharges", &self.ability_charges),
                optional("abilityUsage", &self.ability_usage),
                field("attackBonus", &self.attack_bonus),
                field("attacked", &self.attacked),
                field("bonusAttacks", &self.bonus_attacks),
                field("bonusSequence", &self.bonus_sequence),
                field("born", &self.born),
                field("charge", &self.reserve.charge),
                field("chargeType", &self.reserve.charge_type),
                field("chargedOnDeploy", &self.charged_on_deploy),
                field("deployedAt", &self.deployed_at),
                field("effects", &self.effects),
                field("equipment", &self.equipment),
                field("freeUsed", &self.free_used),
                field("guardUsed", &self.guard_used),
                field("hp", &self.hp),
                field("id", &self.id),
                field("kills", &self.kills),
                field("kind", &self.kind),
                field("lastCharge", &self.reserve.last_charge),
                field("maxHp", &self.max_hp),
                field("mode", &self.mode),
                field("moves", &self.moves),
                field("offset", &self.offset),
                field("onceUsed", &self.once_used),
                field("operations", &self.operations),
                field("owner", &self.owner),
                field("rangeBonus", &self.range_bonus),
                field("readyCharge", &self.reserve.ready_charge),
                optional("receivedDamage", &self.received_damage),
                field("shots", &self.shots),
                field("silenced", &self.silenced),
                field("size", &self.size),
                optional("traits", &self.traits),
                field("upgrades", &self.upgrades),
                field("weaponFirstUsed", &self.weapon_first_used),
                field("x", &self.x),
                field("y", &self.y),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for Reaction {
    fn write(&self, out: &mut dyn Sink) {
        fields(
            out,
            &[
                field("amount", &self.amount),
                field("kind", &self.kind),
                field("owner", &self.owner),
                field("source", &self.source),
                optional("targetId", &self.target_id),
            ],
        );
    }
}
impl Canonical for ClockFrame {
    fn write(&self, out: &mut dyn Sink) {
        fields(
            out,
            &[
                field("ply", &self.ply),
                field("turns", &self.turns),
                field("units", &self.units),
            ],
        );
    }
}
impl Canonical for ClockFrames {
    fn write(&self, out: &mut dyn Sink) {
        fields(
            out,
            &[
                optional("current", &self.current),
                optional("previous", &self.previous),
            ],
        );
    }
}
impl Canonical for ShrineDraft {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("choices", &self.choices),
                field("committed", &self.committed),
                field("offers", &self.offers),
                field("revealed", &self.revealed),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for ShrineChoice {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("kind", &self.kind),
                present_field("parity", &self.parity),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for SummonOffer {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("count", &self.count),
                field("groups", &self.groups),
                field("owner", &self.owner),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for DamageRecord {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[field("amount", &self.amount), field("ply", &self.ply)],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        );
    }
}
impl Canonical for Card {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                present_field("drawnAt", &self.drawn_at),
                present_field("expiresAt", &self.expires_at),
                present_field("group", &self.group),
                field("id", &self.id),
                field("kind", &self.kind),
                present_field("parity", &self.parity),
                present_field("rerolled", &self.rerolled),
                present_field("summonPool", &self.summon_pool),
                present_field("summonedPly", &self.summoned_ply),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        )
    }
}
impl Canonical for Aura {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("kind", &self.kind),
                present_field("parity", &self.parity),
                present_field("usedPly", &self.used_ply),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        )
    }
}
impl Canonical for Hazard {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("axis", &self.axis),
                field("due", &self.due),
                field("id", &self.id),
                field("line", &self.line),
                field("owner", &self.owner),
                present_field("sourceId", &self.source_id),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        )
    }
}
impl Canonical for IceMark {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("due", &self.due),
                field("id", &self.id),
                field("owner", &self.owner),
                field("sourceId", &self.source_id),
                field("x", &self.x),
                field("y", &self.y),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        )
    }
}
impl Canonical for Siphon {
    fn write(&self, out: &mut dyn Sink) {
        object(
            out,
            &[
                field("fromId", &self.from_id),
                field("id", &self.id),
                field("owner", &self.owner),
                field("sourceId", &self.source_id),
                field("toId", &self.to_id),
            ],
            self.extra
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn Canonical)),
        )
    }
}

impl<T: Canonical> Canonical for List<T> {
    fn write(&self, out: &mut dyn Sink) {
        size(out, 4, self.len());
        for item in self.iter() {
            item.write(out);
        }
    }
}
impl Canonical for Units {
    fn write(&self, out: &mut dyn Sink) {
        size(out, 4, self.len());
        for u in self {
            u.write(out);
        }
    }
}
pub struct PublicKey<'a> {
    pub state: &'a State,
    pub viewer: usize,
    pub serial: u64,
}
impl Canonical for PublicKey<'_> {
    fn write(&self, out: &mut dyn Sink) {
        self.state.write_fields(
            out,
            Some((self.viewer, self.serial)),
            &self.state.turns,
            &self.state.deaths,
            &self.state.units,
        );
    }
}
struct LiveRows([u16; 3]);
impl Canonical for LiveRows {
    fn write(&self, out: &mut dyn Sink) {
        size(out, 5, 2);
        for (label, raw) in [("1", self.0[1]), ("2", self.0[2])] {
            label.write(out);
            let mut bits = raw & 0x3ffe;
            size(out, 4, bits.count_ones() as usize);
            while bits != 0 {
                let y = bits.trailing_zeros() as usize;
                y.write(out);
                bits &= bits - 1;
            }
        }
    }
}

impl Canonical for State {
    fn write(&self, out: &mut dyn Sink) {
        self.write_fields(out, None, &self.turns, &self.deaths, &self.units);
    }
}
impl State {
    pub(crate) fn write_with_deaths(&self, out: &mut dyn Sink, deaths: &dyn Canonical) {
        self.write_fields(out, None, &self.turns, deaths, &self.units);
    }
    pub(crate) fn write_repetition_into(
        &self,
        out: &mut Vec<u8>,
        turns: &BTreeMap<String, f64>,
        deaths: &dyn Canonical,
        units: &dyn Canonical,
    ) {
        self.write_fields(out, None, turns, deaths, units);
    }
    #[cfg(test)]
    pub(crate) fn repetition_bytes(
        &self,
        turns: &BTreeMap<String, f64>,
        deaths: &dyn Canonical,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_fields(&mut out, None, turns, deaths, &self.units);
        out
    }
    // 阵亡记录只投影顶层数值 ply。嵌套值、未知字段和旧记录沿用原 JSON 规范顺序。
    pub(crate) fn write_death_records(&self, out: &mut dyn Sink, project: impl Fn(f64) -> f64) {
        size(out, 4, self.deaths.len());
        for record in self.deaths.iter() {
            let Some(fields) = record.as_object() else {
                record.write(out);
                continue;
            };
            size(out, 5, fields.len());
            for (key, value) in fields {
                key.write(out);
                if key == "ply"
                    && let Some(t) = value.as_f64()
                {
                    project(t).write(out);
                } else {
                    value.write(out);
                }
            }
        }
    }
    fn write_fields(
        &self,
        out: &mut dyn Sink,
        view: Option<(usize, u64)>,
        turns: &dyn Canonical,
        deaths: &dyn Canonical,
        units: &dyn Canonical,
    ) {
        let serial = view.map_or(self.serial, |v| v.1);
        let live_rows = (view.is_some() || self.deploy_rows.is_null())
            .then(|| LiveRows(self.units.placement().rows_mask()));
        let deploy_rows: &dyn Canonical = match &live_rows {
            Some(rows) => rows,
            None => &*self.deploy_rows,
        };
        let visible_draft: Optional<_> = view
            .and_then(|(p, _)| {
                self.shrine_draft
                    .as_ref()
                    .and_then(|d| d.visible(p).map(std::rc::Rc::new))
            })
            .into();
        let draft = if view.is_some() {
            &visible_draft
        } else {
            &self.shrine_draft
        };
        let winner = if view.is_some() {
            self.winner.filter(|v| v.terminal())
        } else {
            self.winner
        };
        let private = [
            field("events", &self.events),
            field("log", &self.log),
            present_field("rng", &self.rng),
            present_field("seed", &self.seed),
        ];
        let private = private.into_iter().filter_map(|(k, v)| v.map(|v| (k, v)));

        object(
            out,
            &[
                field("active", &self.active),
                if view.is_some() {
                    optional("auras", &self.auras)
                } else {
                    present_field("auras", &self.auras)
                },
                field("baseEffects", &self.base_effects),
                field("bases", &self.bases),
                field("bonus", &self.bonus),
                optional("clockFrames", &self.clock_frames),
                ("deaths", Some(deaths)),
                ("deployRows", Some(deploy_rows)),
                field("hands", &self.hands),
                field("hazards", &self.hazards),
                field("heads", &self.heads),
                field("iceMarks", &self.ice_marks),
                optional("landmarks", &self.landmarks),
                if view.is_some() {
                    optional("mode", &self.mode)
                } else {
                    present_field("mode", &self.mode)
                },
                field("pending", &self.pending),
                field("phase", &self.phase),
                field("ply", &self.ply),
                present_field("regularSummons", &self.regular_summons),
                field("serial", &serial),
                present_field("shrineDraft", draft),
                if view.is_some() {
                    optional("shrineSetupDone", &self.shrine_setup_done)
                } else {
                    present_field("shrineSetupDone", &self.shrine_setup_done)
                },
                field("siphons", &self.siphons),
                if view.is_some() {
                    optional("summonOffer", &self.summon_offer)
                } else {
                    present_field("summonOffer", &self.summon_offer)
                },
                field("summonSlots", &self.summon_slots),
                if view.is_some() {
                    optional("transitUnitId", &self.transit_unit_id)
                } else {
                    present_field("transitUnitId", &self.transit_unit_id)
                },
                ("turns", Some(turns)),
                ("units", Some(units)),
                field("version", &self.version),
                optional("winner", &winner),
            ],
            private
                .filter(|(k, _)| !self.extra.contains_key(k))
                .chain(self.extra.iter().map(|(k, v)| (k, v as &dyn Canonical)))
                .filter(|_| view.is_none()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn same(state: &State) {
        assert_eq!(hash(state), hash(&serde_json::to_value(state).unwrap()));
    }

    #[test]
    fn canonical_segments_keep_tag_length_and_payload_separate() {
        #[derive(Default)]
        struct Segments(Vec<Vec<u8>>);

        impl Sink for Segments {
            fn put(&mut self, bytes: &[u8]) {
                self.0.push(bytes.to_vec());
            }
        }

        let mut segments = Segments::default();
        json!({"棋": [-0.0, ""]}).write(&mut segments);
        assert_eq!(
            segments.0,
            [
                vec![5],
                1u64.to_le_bytes().to_vec(),
                vec![3],
                3u64.to_le_bytes().to_vec(),
                "棋".as_bytes().to_vec(),
                vec![4],
                2u64.to_le_bytes().to_vec(),
                vec![2],
                0f64.to_le_bytes().to_vec(),
                vec![3],
                0u64.to_le_bytes().to_vec(),
                vec![],
            ]
        );
    }

    #[test]
    fn typed_snapshot_roundtrips_nulls_omissions_and_record_extensions() {
        let c = crate::catalog::embedded().unwrap();
        let base = crate::runtime::create(19, false, &c).unwrap();
        let mut wire = serde_json::to_value(&base).unwrap();
        wire["winner"] = Value::Null;
        wire["mode"] = Value::Null;
        wire["transitUnitId"] = Value::Null;
        wire["regularSummons"] = Value::Null;
        wire["hands"]["1"] =
            json!([{"kind":1,"id":"c1","expiresAt":null,"extraCard":{"future":true}}]);
        let loaded: State = serde_json::from_value(wire.clone()).unwrap();
        let written = serde_json::to_value(&loaded).unwrap();
        assert_eq!(wire, written);
        assert_eq!(bytes(&loaded), bytes(&wire));
        let observed = crate::runtime::observe(&loaded, 1).unwrap();
        assert!(observed.get("seed").is_none() && observed.get("rng").is_none());
        let mut hands = wire["hands"].clone();
        hands["1"][0].as_object_mut().unwrap().remove("extraCard");
        assert_eq!(observed["hands"], hands);
        let public = crate::runtime::public_view(&loaded, 1).unwrap();
        assert_eq!(
            crate::ai::keys::fingerprint(public.position()),
            key(&observed)
        );
        assert_eq!(std::mem::size_of::<CommandKind>(), 1);
        assert_eq!(std::mem::size_of::<Phase>(), 1);
        assert_eq!(std::mem::size_of::<EffectKind>(), 1);
        assert_eq!(std::mem::size_of::<UnitMode>(), 1);
    }
    #[test]
    fn typed_stream_matches_value_tree_for_presence_extensions_snapshots_and_rollback() {
        let catalog = crate::catalog::embedded().unwrap();
        for shrine in [false, true] {
            let mut s = crate::runtime::create(8137, shrine, &catalog).unwrap();
            for (kind, owner, x) in [("u17", 1, 3.0), ("18", 2, 5.0)] {
                crate::resolution::add_unit(
                    &mut s,
                    kind,
                    owner,
                    Point { x, y: 6.0 },
                    &catalog,
                    &mut crate::resolution::Resolution::default(),
                )
                .unwrap();
            }
            let u = &mut s.units[0];
            u.x = -0.0;
            u.traits = Some(vec![Kind::Number(15), Kind::Text("u13".into())]);
            u.ability_usage = Some(indexmap::IndexMap::from_iter([(
                "u13".into(),
                AbilityUsage {
                    once: false,
                    free: 0.0,
                },
            )]));
            u.ability_charges = Some(indexmap::IndexMap::from_iter([(
                "15".into(),
                Charge {
                    charge: 1.5,
                    ready_charge: -0.0,
                    charge_type: ChargeMode::Skill,
                    last_charge: 13.0,
                },
            )]));
            u.effects.push(Effect {
                kind: "attack".into(),
                from: -0.0,
                until: 17.0,
                owner: 1,
                amount: Some(0.0),
                source_id: Some("来源🎮".into()),
                global: Some(false),
            });
            for key in ["", "0", "10", "2", "é", "\u{e000}", "😀"] {
                u.extra.insert(
                    key.into(),
                    json!({"null":null,"false":false,"zero":-0.0,"list":[1,"中",{}]}),
                );
                s.extra.insert(key.into(), json!([true, false, null, -0.0]));
            }
            s.pending.push(Reaction::new("reflect", &s.units[0], 5.0));
            s.pending[0].target_id = Some("外部目标".into());
            let frame = Rc::new(ClockFrame {
                ply: s.ply,
                turns: s.turns.clone(),
                units: s.units.to_vec(),
            });
            s.clock_frames = Some(BTreeMap::from([(
                "1".into(),
                ClockFrames {
                    current: Some(frame.clone()),
                    previous: Some(frame),
                },
            )]));
            same(&s);
            let saved = hash(&s);
            let mut snapshot = s.units[0].clone();
            let frozen = serde_json::to_value(&s).unwrap();
            snapshot.effects[0].amount = Some(99.0);
            snapshot.traits.as_mut().unwrap().clear();
            snapshot.ability_usage.as_mut().unwrap()["u13"].once = true;
            snapshot.ability_charges.as_mut().unwrap()["15"].charge = 99.0;
            snapshot.extra.get_mut("é").unwrap()["list"][1] = json!("快照独立写入");
            snapshot.equipment.push(Kind::Text("s2".into()));
            snapshot.attacked.push("目标".into());
            assert_eq!(serde_json::to_value(&s).unwrap(), frozen);
            let snapshot_value = serde_json::to_value(&snapshot).unwrap();
            s.units[0].extra.get_mut("é").unwrap()["list"][1] = json!("局面独立写入");
            assert_eq!(serde_json::to_value(&snapshot).unwrap(), snapshot_value);
            s = serde_json::from_value(frozen).unwrap();
            let mut draft = s.fork();
            draft.units[0].extra.insert("new".into(), json!(true));
            draft.units[0].effects[0].amount = None;
            draft.hands = Default::default();
            same(&draft);
            assert_ne!(hash(&draft), saved);
            assert_eq!(hash(&s), saved);
            let loaded: State = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
            assert_eq!(hash(&loaded), saved);
            for p in [1, 2] {
                same(crate::runtime::public_view(&s, p).unwrap().position());
            }
            // 显式席位和兼容扩展均独立写入，同时保留旧档的额外数据。
            s.deploy_rows = s.rows_for_wire();
            for key in ["0", "10", "3", "未知🌸"] {
                s.bases.extra.insert(key.into(), json!({"nested":[1]}));
                s.deploy_rows
                    .as_object_mut()
                    .unwrap()
                    .insert(key.into(), json!({"nested":[1]}));
            }
            let unchanged = serde_json::to_value(&s).unwrap();
            let unchanged_hash = hash(&s);
            let mut snapshot = s.clone();
            let mut branch = s.fork();
            assert!(std::ptr::eq(&*s.deploy_rows, &*branch.deploy_rows));
            snapshot.bases.extra.get_mut("未知🌸").unwrap()["nested"][0] = json!(2);
            snapshot.deploy_rows["未知🌸"]["nested"][0] = json!(2);
            branch.bases[1] = 7.;
            branch.deploy_rows["1"] = json!([3, 2, 1]);
            assert_eq!(serde_json::to_value(&s).unwrap(), unchanged);
            assert_eq!(hash(&s), unchanged_hash);
            same(&snapshot);
            same(&branch);
            let frozen_snapshot = serde_json::to_string(&snapshot).unwrap();
            s.bases[1] = 9.;
            s.deploy_rows["1"] = json!([1]);
            assert_eq!(serde_json::to_string(&snapshot).unwrap(), frozen_snapshot);
            let loaded: State = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
            assert_eq!(
                serde_json::to_string(&loaded).unwrap(),
                serde_json::to_string(&s).unwrap()
            );
            same(&s);
            // flatten 的覆盖次序也属于旧规范，即使可信调用者传入同名扩展。
            s.extra.insert("active".into(), json!(77));
            s.units[0].extra.insert("hp".into(), json!(null));
            same(&s);
        }
    }
}
