use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

mod symbols;
pub use symbols::{CatalogKind, EffectKind, KindText, Phase, UnitMode};
mod records;
pub use records::{
    Aura, Card, DamageRecord, Hazard, IceMark, List, ShrineChoice, ShrineDraft, Siphon, SummonOffer,
};
mod units;
pub use units::Units;
mod sides;
pub use sides::{Draw, Optional, Sides, Winner};
pub const RULESET: &str = "3.0-feedback5-live-deployment-2026-09-23";
pub const PROTOCOL: &str = "haojie-native-engine-v4";
pub use crate::command::{COMMANDS, CommandKind};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[repr(u8)]
#[serde(untagged)]
pub enum Kind {
    Number(i32),
    Text(KindText),
}

// 用静态存储避免 Windows Release 对动态索引反复构建栈上的整张编号表。
static NUMBER_KEYS: [&str; 27] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26",
];

impl std::hash::Hash for Kind {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match self {
            Self::Number(n) => {
                0isize.hash(h);
                n.hash(h)
            }
            Self::Text(s) => {
                1isize.hash(h);
                s.hash(h)
            }
        }
    }
}
impl Kind {
    /// 公开记录中的按棋种索引表只接受规范编号，不透传旧档自带的任意键。
    pub(crate) fn known_key(key: &str) -> bool {
        CatalogKind::parse(key).is_some() || NUMBER_KEYS[1..].contains(&key)
    }
    pub fn key(&self) -> String {
        self.key_ref().into_owned()
    }
    /// 图鉴编号直接借用静态文本，旧档扩展编号保留其原始类型。
    pub fn key_ref(&self) -> Cow<'_, str> {
        match self {
            Self::Number(n) => NUMBER_KEYS
                .get(*n as usize)
                .map_or_else(|| Cow::Owned(n.to_string()), |&s| Cow::Borrowed(s)),
            Self::Text(s) => Cow::Borrowed(s.as_ref()),
        }
    }
    #[inline]
    pub fn is(&self, key: &str) -> bool {
        match self {
            Self::Number(n) => match NUMBER_KEYS.get(*n as usize) {
                Some(&text) => text == key,
                None => n.to_string() == key,
            },
            Self::Text(s) => s.as_ref() == key,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Deserialize)]
pub struct Definition {
    pub id: Kind,
    pub name: String,
    pub tier: String,
    pub attack: f64,
    pub health: f64,
    pub range: f64,
    pub actions: f64,
    #[serde(default)]
    pub mage: bool,
    #[serde(rename = "move")]
    pub movement: f64,
    pub landmark: Option<Value>,
    pub size: Option<f64>,
    pub spell: Option<f64>,
    pub skill: Option<String>,
    pub weapon: Option<f64>,
    #[serde(default)]
    pub aura: bool,
}
pub struct Catalog {
    pub entries: BTreeMap<String, Rc<Definition>>,
    pub numbers: [Option<Rc<Definition>>; 32],
    pub named: [Option<Rc<Definition>>; CatalogKind::NAMES.len()],
    pub combat: crate::catalog::CombatRules,
    pub traits: crate::traits::TraitRules,
    pub pools: BTreeMap<String, Vec<Kind>>,
    pub recipes: Vec<Value>,
}
impl Deref for Catalog {
    type Target = BTreeMap<String, Rc<Definition>>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}
impl Definition {
    pub fn deployable(&self) -> bool {
        self.spell.is_none() && self.weapon.is_none() && !self.aura
    }
}
impl Catalog {
    /// 规则包内的数字和已登记名称均可直接索引，扩展编号仍按旧档的文本查询。
    pub fn by_kind(&self, k: &Kind) -> &Definition {
        self.get_kind(k).expect("规则包编号")
    }
    pub fn get_kind(&self, k: &Kind) -> Option<&Definition> {
        match k {
            Kind::Number(n) if *n >= 0 && (*n as usize) < self.numbers.len() => {
                self.numbers[*n as usize].as_deref()
            }
            Kind::Text(KindText::Catalog(kind)) => self.named[*kind as usize].as_deref(),
            Kind::Text(s) => self.entries.get(s.as_ref()).map(Rc::as_ref),
            _ => self.entries.get(&k.key()).map(Rc::as_ref),
        }
    }
}

/// 单个实体是分支复制单元；快照共享只读数据，任一副本写入前分离完整实体。
#[derive(Deserialize, Serialize)]
#[serde(transparent)]
pub struct Unit(Rc<UnitData>);
impl Clone for Unit {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}
impl Deref for Unit {
    type Target = UnitData;
    fn deref(&self) -> &UnitData {
        &self.0
    }
}
impl DerefMut for Unit {
    fn deref_mut(&mut self) -> &mut UnitData {
        Rc::make_mut(&mut self.0)
    }
}

/// 核心字段建类型，其余字段无损保留；只接受入口已校验的规范实体。
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum ChargeMode {
    Move,
    Attack,
    Skill,
}
impl ChargeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Attack => "attack",
            Self::Skill => "skill",
        }
    }
    pub fn parse(value: &str) -> Self {
        match value {
            "move" => Self::Move,
            "skill" => Self::Skill,
            "attack" => Self::Attack,
            _ => unreachable!("准备阶段已校验蓄力模式"),
        }
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Charge {
    pub charge: f64,
    pub ready_charge: f64,
    pub charge_type: ChargeMode,
    pub last_charge: f64,
}

impl Charge {
    pub fn ready(self, layers: f64) -> bool {
        self.ready_charge >= layers
    }
}

/// 能力附表在协议入口严格读取；运行期间只使用小型类型化记录。
fn read_charges<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<indexmap::IndexMap<String, Charge>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    #[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
    struct Entry {
        charge: f64,
        ready_charge: f64,
        charge_type: ChargeMode,
        last_charge: f64,
    }
    let values = Option::<indexmap::IndexMap<String, Entry>>::deserialize(d)?;
    Ok(values.map(|m| {
        m.into_iter()
            .map(|(key, e)| {
                (
                    key,
                    Charge {
                        charge: e.charge,
                        ready_charge: e.ready_charge,
                        charge_type: e.charge_type,
                        last_charge: e.last_charge,
                    },
                )
            })
            .collect()
    }))
}
#[derive(Clone, Copy, Deserialize, Serialize)]
#[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
pub struct AbilityUsage {
    pub once: bool,
    pub free: f64,
}
impl AbilityUsage {
    pub fn of(u: &Unit, kind: &Kind) -> Self {
        if kind == &u.kind {
            return Self {
                once: u.once_used,
                free: u.free_used,
            };
        }
        u.ability_usage
            .as_ref()
            .and_then(|m| m.get(kind.key_ref().as_ref()))
            .copied()
            .unwrap_or(Self {
                once: false,
                free: -1.0,
            })
    }
    pub fn free_at(self, ply: f64) -> bool {
        self.free != ply
    }
}

#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
pub struct Effect {
    #[serde(rename = "type")]
    pub kind: EffectKind,
    pub from: f64,
    pub until: f64,
    pub owner: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global: Option<bool>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnitData {
    pub id: String,
    pub kind: Kind,
    pub owner: usize,
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub hp: f64,
    pub max_hp: f64,
    pub mode: UnitMode,
    pub operations: f64,
    pub shots: f64,
    pub moves: f64,
    pub bonus_attacks: f64,
    pub bonus_sequence: bool,
    pub silenced: bool,
    pub offset: f64,
    pub born: f64,
    pub deployed_at: f64,
    pub charged_on_deploy: bool,
    pub attacked: Vec<String>,
    pub weapon_first_used: bool,
    pub upgrades: f64,
    pub kills: f64,
    pub attack_bonus: f64,
    pub range_bonus: f64,
    pub guard_used: bool,
    pub free_used: f64,
    pub once_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub traits: Option<Vec<Kind>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ability_usage: Option<indexmap::IndexMap<String, AbilityUsage>>,
    pub effects: Vec<Effect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub received_damage: Option<List<DamageRecord>>,
    pub equipment: Vec<Kind>,
    #[serde(flatten)]
    pub reserve: Charge,
    #[serde(
        default,
        deserialize_with = "read_charges",
        skip_serializing_if = "Option::is_none"
    )]
    pub ability_charges: Option<indexmap::IndexMap<String, Charge>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
impl Unit {
    pub fn new(data: UnitData) -> Self {
        Self(Rc::new(data))
    }
    // 内部查询与规则快照都由类型控制写入分离，不能获得共享数据的可变引用。
    pub fn fork(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
    pub fn kinds(&self) -> Vec<Kind> {
        let mut result = vec![self.kind.clone()];
        if let Some(traits) = &self.traits {
            for kind in traits {
                if !result.contains(kind) {
                    result.push(kind.clone());
                }
            }
        }
        result
    }
    /// 纯谓词查询保留本体优先和继承顺序；可能含重复，不替代规则触发用的去重 kinds。
    pub fn native_and_traits(&self) -> impl Iterator<Item = &Kind> {
        std::iter::once(&self.kind).chain(self.traits.iter().flatten())
    }
    pub fn any(&self, kinds: &[&str]) -> bool {
        kinds.iter().any(|k| self.has(k))
    }
    pub fn piercing(&self) -> bool {
        self.weapon("u28") || (!self.silenced && self.has("slayer"))
    }
    pub fn at(&self) -> Point {
        Point {
            x: self.x,
            y: self.y,
        }
    }
    pub fn has(&self, kind: &str) -> bool {
        self.kind.is(kind)
            || self
                .traits
                .as_ref()
                .is_some_and(|a| a.iter().any(|k| k.is(kind)))
    }
    pub fn weapon(&self, kind: &str) -> bool {
        self.equipment.iter().any(|k| k.is(kind))
    }
    pub fn side(&self) -> usize {
        if self.kind.is("grave") { 0 } else { self.owner }
    }
    pub fn live(&self) -> bool {
        self.hp > 0.0 && !self.extra.contains_key("dormantSince")
    }
    pub fn runner(&self) -> bool {
        !self.silenced && (self.has("u12") || self.has("u12p"))
    }
    pub fn actor_event(&self) -> Value {
        json!({"id":self.id,"owner":self.owner,"kind":self.kind,"size":self.size,"x":self.x,"y":self.y})
    }
}

/// 反应持有当时的实体快照；后续活实体修改由 Rc 写入隔离，不重新解析 JSON。
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
pub struct Reaction {
    pub kind: String,
    pub owner: usize,
    pub source: Unit,
    pub amount: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
}
impl Reaction {
    pub fn new(kind: &str, source: &Unit, amount: f64) -> Self {
        Self {
            kind: kind.into(),
            owner: source.owner,
            source: source.fork(),
            amount,
            target_id: None,
        }
    }
    pub fn fork(&self) -> Self {
        Self {
            kind: self.kind.clone(),
            owner: self.owner,
            source: self.source.fork(),
            amount: self.amount,
            target_id: self.target_id.clone(),
        }
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
pub struct ClockFrame {
    pub ply: f64,
    pub turns: Sides<f64>,
    pub units: Vec<Unit>,
}
#[derive(Clone, Default, Deserialize, Serialize)]
#[cfg_attr(not(target_arch = "wasm32"), serde(deny_unknown_fields))]
pub struct ClockFrames {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current: Option<Rc<ClockFrame>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous: Option<Rc<ClockFrame>>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(remote = "Self", rename_all = "camelCase")]
pub struct State {
    #[serde(skip)]
    pub entities: crate::entities::EntityIndex,
    pub version: u8,
    pub ply: f64,
    pub active: usize,
    pub phase: Phase,
    pub summon_slots: f64,
    pub turns: Sides<f64>,
    pub units: Units,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<Vec<Unit>>,
    pub pending: Vec<Reaction>,
    /// 历史数组和条目分别写前分离；追加记录无需复制既有 JSON 条目。
    pub deaths: Rc<Vec<Rc<Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_frames: Option<BTreeMap<String, ClockFrames>>,
    pub log: List<String>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub mode: Optional<String>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub shrine_draft: Optional<Rc<ShrineDraft>>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub summon_offer: Optional<Rc<SummonOffer>>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub shrine_setup_done: Optional<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub regular_summons: Optional<f64>,
    pub hands: Sides<List<Card>>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub auras: Optional<Sides<List<Aura>>>,
    pub hazards: List<Hazard>,
    pub ice_marks: List<IceMark>,
    pub siphons: List<Siphon>,
    pub events: Vec<Value>,
    #[serde(getter = "State::rows_for_wire")]
    pub deploy_rows: crate::shared::SharedValue,
    pub bases: Sides<f64>,
    pub heads: Sides<f64>,
    pub bonus: Sides<f64>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub seed: Optional<u32>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub rng: Optional<u32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "sides::present"
    )]
    pub winner: Option<Winner>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub transit_unit_id: Optional<Rc<str>>,
    pub base_effects: Sides<Vec<Effect>>,
    pub serial: u64,
    #[serde(flatten)]
    pub extra: crate::shared::ValueMap,
}
impl Serialize for State {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, s)
    }
}
impl<'de> Deserialize<'de> for State {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::deserialize(d)
    }
}
// 只在单测记录实际建出的两类局面副本，避免把包装函数调用次数当作复制次数。
#[cfg(test)]
thread_local! {
    static FORKS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0, 0]) };
}
#[cfg(test)]
pub(crate) fn count_forks<T>(run: impl FnOnce() -> T) -> (T, [usize; 2]) {
    let before = FORKS.get();
    let output = run();
    let after = FORKS.get();
    (output, [after[0] - before[0], after[1] - before[1]])
}
impl State {
    pub fn live_rows(&self) -> crate::shared::SharedValue {
        json!({"1":crate::geometry::deployment_rows(self,1),"2":crate::geometry::deployment_rows(self,2)}).into()
    }
    pub fn rows_for_wire(&self) -> crate::shared::SharedValue {
        if self.deploy_rows.is_null() {
            self.live_rows()
        } else {
            self.deploy_rows.clone()
        }
    }
    /// 与 TS forkPosition 相同：实体和扩展字段按需复制，小型核心容器立即隔离。
    /// 预检/失败丢弃；内部成功直接保留，外部 transition 另行导出独立快照。
    pub fn fork(&self) -> Self {
        self.fork_with_events(true)
    }
    /// 命令总会重置事件；对应 TS 浅分支后直接替换 events，不复制马上丢弃的旧事件。
    pub fn fork_command(&self) -> Self {
        self.fork_with_events(false)
    }
    fn fork_with_events(&self, copy_events: bool) -> Self {
        #[cfg(test)]
        {
            let mut counts = FORKS.get();
            counts[usize::from(!copy_events)] += 1;
            FORKS.set(counts);
        }
        Self {
            entities: self.entities.clone(),
            version: self.version,
            ply: self.ply,
            active: self.active,
            phase: self.phase,
            summon_slots: self.summon_slots,
            turns: self.turns.clone(),
            units: self.units.clone(),
            landmarks: self
                .landmarks
                .as_ref()
                .map(|values| values.iter().map(Unit::fork).collect()),
            pending: self.pending.iter().map(Reaction::fork).collect(),
            deaths: Rc::clone(&self.deaths),
            clock_frames: self.clock_frames.clone(),
            log: self.log.clone(),
            mode: self.mode.clone(),
            shrine_draft: self.shrine_draft.clone(),
            summon_offer: self.summon_offer.clone(),
            shrine_setup_done: self.shrine_setup_done.clone(),
            regular_summons: self.regular_summons,
            hands: self.hands.clone(),
            auras: self.auras.clone(),
            hazards: self.hazards.clone(),
            ice_marks: self.ice_marks.clone(),
            siphons: self.siphons.clone(),
            events: if copy_events {
                self.events.clone()
            } else {
                vec![]
            },
            deploy_rows: self.deploy_rows.clone(),
            bases: self.bases.clone(),
            heads: self.heads.clone(),
            bonus: self.bonus.clone(),
            seed: self.seed,
            rng: self.rng,
            winner: self.winner,
            transit_unit_id: self.transit_unit_id.clone(),
            base_effects: self.base_effects.clone(),
            serial: self.serial,
            extra: self.extra.fork(),
        }
    }
    pub fn unit(&self, id: &str) -> Option<&Unit> {
        self.entities.handle(self, id).and_then(|h| self.entity(h))
    }
    pub fn turn(&self, owner: usize) -> f64 {
        self.turns[owner]
    }
    pub fn entity(&self, h: crate::entities::EntityHandle) -> Option<&Unit> {
        let (landmark, index) = self.entities.location(self, h)?;
        let u = if landmark {
            self.landmarks().get(index)
        } else {
            self.units.get(index)
        }?;
        (!landmark || u.live()).then_some(u)
    }
    pub fn unit_mut(&mut self, id: &str) -> Option<&mut Unit> {
        let h = self.entities.handle(self, id)?;
        let (landmark, index) = self.entities.location(self, h)?;
        if landmark {
            self.landmarks.as_mut()?.get_mut(index).filter(|u| u.live())
        } else {
            self.units.get_mut(index)
        }
    }
    pub fn active_effect(&self, e: &Effect, u: Option<&Unit>) -> bool {
        let clock = self.ply
            + if e.global == Some(true) {
                0.0
            } else {
                u.map(|u| u.offset).unwrap_or(0.0)
            };
        e.from <= clock && e.until > clock
    }
    pub fn aura(&self, owner: usize, kind: &str) -> bool {
        self.auras(owner).iter().any(|v| v.kind.is(kind))
    }
    pub fn auras(&self, owner: usize) -> &[Aura] {
        self.auras.as_ref().map_or(&[], |a| a[owner].as_slice())
    }
    pub fn auras_mut(&mut self, owner: usize) -> &mut Vec<Aura> {
        &mut self.auras.get_or_insert_with(Default::default)[owner]
    }
    pub fn random(&mut self, preview: bool) -> Result<f64, Failure> {
        self.random_with(preview, &[0., 1.])
    }
    pub fn random_with(&mut self, preview: bool, boundaries: &[f64]) -> Result<f64, Failure> {
        if preview {
            return Err(Failure::Uncertain);
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(value) = crate::web::sample(boundaries) {
            return value;
        }
        if let Some(value) = crate::chance::supplied(boundaries) {
            return value;
        }
        let mut x = self
            .rng
            .ok_or(Failure::Unsupported("missing-authoritative-rng"))?;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = Some(x).into();
        Ok(x as f64 / 4294967296.0)
    }
    pub fn landmarks(&self) -> &[Unit] {
        self.landmarks.as_deref().unwrap_or(&[])
    }
    pub fn pieces(&self) -> impl Iterator<Item = &Unit> {
        self.units
            .iter()
            .chain(self.landmarks().iter().filter(|l| l.live()))
    }
    pub fn effect(&self, u: &Unit, name: &str) -> bool {
        u.effects.iter().any(|e| {
            let clock = self.ply
                + if e.global == Some(true) {
                    0.0
                } else {
                    u.offset
                };
            e.kind == name && e.from <= clock && e.until > clock
        })
    }
}
pub fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}
pub fn extra_number(u: &Unit, key: &str) -> f64 {
    match key {
        "deployedAt" => return u.deployed_at,
        "kills" => return u.kills,
        "attackBonus" => return u.attack_bonus,
        "rangeBonus" => return u.range_bonus,
        "freeUsed" => return u.free_used,
        _ => {}
    }
    u.extra.get(key).map(number).unwrap_or(0.0)
}

/// 对应 TS 稀疏命令对象；候选扩展常用字段内联，较少变动的参数共享并在写入前分离。
/// 序列化仍使用原平面字段与顺序，外部输入不接受内部 extra 字段作为规则参数。
#[derive(Clone, Default)]
pub struct Command {
    pub kind: CommandKind,
    pub unit_id: Option<Rc<str>>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub target_id: Option<Rc<str>>,
    pub direction: Option<Cow<'static, str>>,
    pub card_id: Option<Rc<str>>,
    pub extra: Option<Rc<CommandExtras>>,
}

#[derive(Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CommandExtras {
    #[serde(skip)]
    unknown_kind: Option<String>,
    pub mode: Option<String>,
    pub path: Option<Vec<Point>>,
    pub ability: Option<Kind>,
    pub chosen_kind: Option<Kind>,
    pub ultimate: Option<bool>,
    pub charge: Option<bool>,
    pub offer_indices: Option<Vec<f64>>,
    pub player: Option<usize>,
    pub shrine_kind: Option<Kind>,
    pub parity: Option<String>,
    pub recipe_id: Option<String>,
    pub material_ids: Option<Vec<String>>,
    pub second_id: Option<String>,
    pub death_id: Option<String>,
    pub column: Option<f64>,
    pub row: Option<f64>,
    pub card_ids: Option<Vec<String>>,
    pub sacrifice_ids: Option<Vec<String>>,
}

const EMPTY_COMMAND_EXTRAS: CommandExtras = CommandExtras {
    unknown_kind: None,
    mode: None,
    path: None,
    ability: None,
    chosen_kind: None,
    ultimate: None,
    charge: None,
    offer_indices: None,
    player: None,
    shrine_kind: None,
    parity: None,
    recipe_id: None,
    material_ids: None,
    second_id: None,
    death_id: None,
    column: None,
    row: None,
    card_ids: None,
    sacrifice_ids: None,
};
impl std::ops::Deref for Command {
    type Target = CommandExtras;
    fn deref(&self) -> &Self::Target {
        self.extra.as_deref().unwrap_or(&EMPTY_COMMAND_EXTRAS)
    }
}
impl std::ops::DerefMut for Command {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Rc::make_mut(
            self.extra
                .get_or_insert_with(|| Rc::new(CommandExtras::default())),
        )
    }
}

macro_rules! command_fields {
    ($visit:ident) => {
        $visit!(unit_id, "unitId");
        $visit!(x, "x");
        $visit!(y, "y");
        $visit!(target_id, "targetId");
        $visit!(direction, "direction");
        $visit!(mode, "mode");
        $visit!(path, "path");
        $visit!(card_id, "cardId");
        $visit!(ability, "ability");
        $visit!(chosen_kind, "chosenKind");
        $visit!(ultimate, "ultimate");
        $visit!(charge, "charge");
        $visit!(offer_indices, "offerIndices");
        $visit!(player, "player");
        $visit!(shrine_kind, "shrineKind");
        $visit!(parity, "parity");
        $visit!(recipe_id, "recipeId");
        $visit!(material_ids, "materialIds");
        $visit!(second_id, "secondId");
        $visit!(death_id, "deathId");
        $visit!(column, "column");
        $visit!(row, "row");
        $visit!(card_ids, "cardIds");
        $visit!(sacrifice_ids, "sacrificeIds");
    };
}

pub(crate) use command_fields;
impl Serialize for Command {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("type", self.kind_name())?;
        macro_rules! optional {
            ($field:ident, $name:literal) => {
                if let Some(value) = &self.$field {
                    map.serialize_entry($name, value)?;
                }
            };
        }
        command_fields!(optional);
        map.end()
    }
}
impl<'de> Deserialize<'de> for Command {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            #[serde(rename = "type")]
            kind: String,
            unit_id: Option<Rc<str>>,
            x: Option<f64>,
            y: Option<f64>,
            target_id: Option<Rc<str>>,
            direction: Option<String>,
            card_id: Option<Rc<str>>,
            #[serde(flatten)]
            extra: CommandExtras,
        }
        let mut wire = Wire::deserialize(deserializer)?;
        let kind = CommandKind::from(wire.kind.as_str());
        if kind == CommandKind::Unknown {
            wire.extra.unknown_kind = Some(wire.kind);
        }
        let e = &wire.extra;
        let empty = e.unknown_kind.is_none()
            && e.mode.is_none()
            && e.path.is_none()
            && e.ability.is_none()
            && e.chosen_kind.is_none()
            && e.ultimate.is_none()
            && e.charge.is_none()
            && e.offer_indices.is_none()
            && e.player.is_none()
            && e.shrine_kind.is_none()
            && e.parity.is_none()
            && e.recipe_id.is_none()
            && e.material_ids.is_none()
            && e.second_id.is_none()
            && e.death_id.is_none()
            && e.column.is_none()
            && e.row.is_none()
            && e.card_ids.is_none()
            && e.sacrifice_ids.is_none();
        Ok(Self {
            kind,
            unit_id: wire.unit_id,
            x: wire.x,
            y: wire.y,
            target_id: wire.target_id,
            direction: wire.direction.map(Self::shared_direction),
            card_id: wire.card_id,
            extra: (!empty).then(|| Rc::new(wire.extra)),
        })
    }
}

impl Command {
    pub fn kind_name(&self) -> &str {
        if self.kind == CommandKind::Unknown {
            self.unknown_kind.as_deref().unwrap_or("")
        } else {
            self.kind.as_str()
        }
    }
    /// 方向候选与协议输入共用静态已知值；未知方向原样保留拥有型字符串。
    pub fn shared_direction(value: String) -> Cow<'static, str> {
        match value.as_str() {
            "up" => Cow::Borrowed("up"),
            "down" => Cow::Borrowed("down"),
            "left" => Cow::Borrowed("left"),
            "right" => Cow::Borrowed("right"),
            _ => Cow::Owned(value),
        }
    }
    /// 内部构造不经过 JSON；可选参数保持缺失状态，外部边界仍独立校验。
    pub fn new(name: &str) -> Self {
        let mut c = Self {
            kind: name.into(),
            ..Self::default()
        };
        if c.kind == CommandKind::Unknown {
            c.unknown_kind = Some(name.into());
        }
        c
    }
}

#[cfg(test)]
mod command_tests {
    use super::*;

    #[test]
    fn command_fork_resets_events_and_preserves_snapshot_isolation_and_serial() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut source = crate::runtime::create(73127, false, &catalog).unwrap();
        let u = crate::resolution::template(
            &source,
            "26",
            1,
            Point { x: 3.0, y: 5.0 },
            "source",
            &catalog,
        );
        source.units.push(u);
        source.events = vec![json!({"id":"previous","nested":{"value":"旧事件"}})];
        let frozen = serde_json::to_value(&source).unwrap();
        let mut regular = source.fork();
        assert_eq!(regular.events, source.events);
        regular.events[0]["nested"]["value"] = json!("普通分支事件");

        let mut expected = source.fork();
        expected.events.clear();
        let mut command = source.fork_command();
        assert_eq!(
            serde_json::to_value(&command).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
        let serial = source.serial;
        crate::resolution::Resolution::default().emit(
            &mut command,
            json!({"type":"skill","text":"新命令事件"}),
            None,
        );
        assert_eq!(command.events.len(), 1);
        assert_eq!(command.events[0]["id"], format!("e{serial}"));
        assert_eq!(command.serial, serial + 1);
        command.units[0].hp -= 1.0;
        command.log.push("命令分支日志".into());
        assert_eq!(serde_json::to_value(&source).unwrap(), frozen);
    }

    #[test]
    fn numeric_kind_keys_keep_decimal_spelling_and_borrow_catalog_numbers() {
        for n in (-1..=27).chain([i32::MIN, i32::MAX]) {
            let kind = Kind::Number(n);
            let text = n.to_string();
            assert_eq!(kind.key_ref(), text);
            assert_eq!(
                matches!(kind.key_ref(), Cow::Borrowed(_)),
                (0..=26).contains(&n)
            );
            assert!(kind.is(&text));
            assert!(!kind.is(&format!("0{text}")));
            for other in ["", "grave", "u12", "3p", "+1", "1 ", "01", "11", "26", "-1"] {
                assert_eq!(kind.is(other), text == other);
            }
        }
    }

    #[test]
    fn kind_text_sharing_preserves_serde_keys_hashes_and_entity_cow() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        #[derive(Deserialize, Serialize, Hash)]
        #[serde(untagged)]
        enum PreviousKind {
            Number(i32),
            Text(String),
        }
        let hash = |value: &dyn Fn(&mut DefaultHasher)| {
            let mut hasher = DefaultHasher::new();
            value(&mut hasher);
            hasher.finish()
        };
        for wire in ["1", "-4", r#""u13""#, r#""3p""#, r#""编号🦋""#, r#""12""#] {
            let actual: Kind = serde_json::from_str(wire).unwrap();
            let previous: PreviousKind = serde_json::from_str(wire).unwrap();
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&previous).unwrap()
            );
            assert_eq!(hash(&|h| actual.hash(h)), hash(&|h| previous.hash(h)));
            assert_eq!(
                crate::canonical::hash(&actual),
                crate::canonical::hash(&serde_json::from_str::<Value>(wire).unwrap())
            );
            assert!(actual.is(actual.key_ref().as_ref()));
            assert_eq!(actual.key(), actual.key_ref());
            let sibling = actual.clone();
            assert_eq!(sibling, actual);
            if let Kind::Text(KindText::Extension(text)) = &actual {
                let Kind::Text(KindText::Extension(shared)) = &sibling else {
                    unreachable!()
                };
                assert!(Rc::ptr_eq(text, shared));
            }
        }
        assert_ne!(Kind::Number(12), Kind::Text("12".into()));
        let catalog = crate::catalog::embedded().unwrap();
        let state = crate::runtime::create(73127, false, &catalog).unwrap();
        let source = crate::resolution::template(
            &state,
            "u13",
            1,
            Point { x: 3.0, y: 4.0 },
            "source",
            &catalog,
        );
        let mut branch = source.fork();
        branch.hp -= 1.0;
        assert!(matches!(source.kind, Kind::Text(KindText::Catalog(_))));
        assert_eq!(branch.kind, source.kind);
        branch.kind = Kind::Text("u19".into());
        assert!(source.kind.is("u13"));
        assert!(branch.kind.is("u19"));
        assert_ne!(branch.hp, source.hp);
    }

    #[test]
    fn sparse_commands_preserve_wire_fields_and_shared_write_boundaries() {
        let full = concat!(
            r#"{"type":"move","unitId":"u1","x":2.0,"y":3.0,"targetId":"u2","direction":"down","mode":"damage","path":[{"x":1.0,"y":2.0}],"#,
            r#""cardId":"c1","ability":"u7","chosenKind":25,"ultimate":false,"charge":false,"offerIndices":[0.0,1.0],"player":1,"#,
            r#""shrineKind":"s9","parity":"odd","recipeId":"firelord","materialIds":["u3"],"secondId":"u4","deathId":"d1","column":2.0,"row":3.0,"cardIds":["c2"],"sacrificeIds":["u5","u6"]}"#,
        );
        let source: Command = serde_json::from_str(full).unwrap();
        assert_eq!(serde_json::to_string(&source).unwrap(), full);
        let mut sibling = source.clone();
        assert!(Rc::ptr_eq(
            source.unit_id.as_ref().unwrap(),
            sibling.unit_id.as_ref().unwrap()
        ));
        assert!(Rc::ptr_eq(
            source.target_id.as_ref().unwrap(),
            sibling.target_id.as_ref().unwrap()
        ));
        assert!(Rc::ptr_eq(
            source.card_id.as_ref().unwrap(),
            sibling.card_id.as_ref().unwrap()
        ));
        sibling.x = Some(4.0);
        assert!(Rc::ptr_eq(
            source.extra.as_ref().unwrap(),
            sibling.extra.as_ref().unwrap()
        ));
        sibling.direction = Some("left".into());
        assert!(Rc::ptr_eq(
            source.extra.as_ref().unwrap(),
            sibling.extra.as_ref().unwrap()
        ));
        assert!(matches!(source.direction, Some(Cow::Borrowed("down"))));
        assert!(matches!(sibling.direction, Some(Cow::Borrowed("left"))));
        assert_eq!(source.direction.as_deref(), Some("down"));
        assert_eq!(sibling.direction.as_deref(), Some("left"));
        sibling.mode = Some("heal".into());
        assert!(!Rc::ptr_eq(
            source.extra.as_ref().unwrap(),
            sibling.extra.as_ref().unwrap()
        ));
        assert_eq!(source.mode.as_deref(), Some("damage"));
        sibling.target_id = Some(Rc::from("other-target"));
        assert_eq!(source.target_id.as_deref(), Some("u2"));
        assert_eq!(sibling.target_id.as_deref(), Some("other-target"));
        assert_eq!(serde_json::to_string(&source).unwrap(), full);
        for text in [
            r#"{"type":"move","unitId":"u1","x":1,"y":2}"#,
            r#"{"type":"move","unitId":"u1","x":1,"y":2,"direction":null,"path":null,"ability":null,"unknown":3}"#,
        ] {
            let command: Command = serde_json::from_str(text).unwrap();
            assert!(command.extra.is_none());
            assert_eq!(
                serde_json::to_value(command).unwrap(),
                json!({"type":"move","unitId":"u1","x":1.0,"y":2.0})
            );
        }
        for direction in ["up", "down", "left", "right", "未知方向🌸"] {
            let wire = json!({"type":"attack","direction":direction});
            let command: Command = serde_json::from_value(wire.clone()).unwrap();
            assert!(command.extra.is_none());
            assert_eq!(command.direction.as_deref(), Some(direction));
            assert_eq!(
                matches!(command.direction, Some(Cow::Owned(_))),
                direction == "未知方向🌸"
            );
            assert_eq!(serde_json::to_value(command).unwrap(), wire);
        }
        let mut hot_direction = Command::new("attack");
        hot_direction.direction = Some("up".into());
        assert!(hot_direction.extra.is_none());
        hot_direction.direction = None;
        assert_eq!(
            serde_json::to_value(hot_direction).unwrap(),
            json!({"type":"attack"})
        );
        let empty_arrays: Command =
            serde_json::from_value(json!({"type":"attack","path":[],"charge":false})).unwrap();
        assert_eq!(
            serde_json::to_value(empty_arrays).unwrap(),
            json!({"type":"attack","path":[],"charge":false})
        );
        let unknown: Command = serde_json::from_str(r#"{"type":"unknown-command"}"#).unwrap();
        assert_eq!(unknown.kind_name(), "unknown-command");
        assert_eq!(
            serde_json::to_value(unknown).unwrap(),
            json!({"type":"unknown-command"})
        );
        for value in [
            json!({}),
            json!({"type":"move","x":"1"}),
            json!({"type":"move","path":1}),
            json!({"type":"attack","direction":1}),
            json!({"type":"cast","ultimate":1}),
        ] {
            assert!(serde_json::from_value::<Command>(value).is_err());
        }
    }
}

#[derive(Debug, Clone)]
pub enum Failure {
    Invalid(&'static str),
    InvalidOwned(String),
    Unsupported(&'static str),
    Uncertain,
}
impl Failure {
    pub fn value(&self) -> Value {
        match self {
            Self::Invalid(message) => json!({"status":"invalid", "message":message}),
            Self::InvalidOwned(message) => json!({"status":"invalid", "message":message}),
            Self::Unsupported(reason) => json!({"status":"unsupported", "reason":reason}),
            Self::Uncertain => json!({"status":"uncertain"}),
        }
    }
}
pub fn ensure(value: bool, message: &'static str) -> Result<(), Failure> {
    if value {
        Ok(())
    } else {
        Err(Failure::Invalid(message))
    }
}
