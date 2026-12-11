//! 普通局实体行与完整命令行；公开状态之外的数据不得进入网络缓冲。
use super::timing::{self, Phase};
use crate::{
    model::{Catalog, Point, State, Winner},
    options::{array, text},
};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

pub const STATE_WIDTH: usize = 128;
pub const ACTION_FEATURES: usize = 18;
pub const ACTION_IDS: usize = 22;
const UNIT_EXTRA: &[(usize, &str)] = &[
    (25, "rerollUsedPly"),
    (29, "extraOperations"),
    (30, "bannerHp"),
    (31, "overMaxFromBanner"),
    (32, "bladeQualified"),
    (33, "expiresAt"),
    (34, "hookReadyAt"),
    (35, "hookExpiresAt"),
];
const MODES: &[&str] = &[
    "none", "move", "attack", "skill", "charge", "damage", "heal", "summon", "single", "double",
    "row", "column", "pull", "normal",
];
const EFFECTS: &[&str] = &[
    "attack",
    "immune",
    "execute",
    "convert",
    "mark",
    "freeze",
    "burn",
    "stun",
    "inner-fire",
];
const REACTIONS: &[&str] = &["death-shot", "reflect", "bounce", "hut-spawn", "hit-pull"];
const COMMANDS: &[&str] = &[
    "end",
    "summon",
    "begin",
    "reroll",
    "deploy",
    "move",
    "attack",
    "charge",
    "skill",
    "cast",
    "equip",
    "craft",
    "synthesize",
    "skip-synthesis",
    "react",
    "finish-mode",
];
fn category(value: &str, values: &[&str]) -> f32 {
    values
        .iter()
        .position(|s| *s == value)
        .map_or(0., |i| (i + 1) as f32)
}
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_bool().map(|v| f64::from(u8::from(v))))
        .or_else(|| v.as_str().map(|v| category(v, MODES) as f64))
}
fn scalar(row: &mut [f32; STATE_WIDTH], index: usize, value: Option<f64>) {
    if let Some(value) = value {
        row[12 + index] = (value.signum() * value.abs().ln_1p() / 8.) as f32;
        row[64 + index] = 1.;
    }
}

pub(super) type KindIds = Arc<HashMap<String, i32>>;
pub(super) fn kind_ids(catalog: &Catalog) -> KindIds {
    Arc::new(
        catalog
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), (i + 1) as i32))
            .collect(),
    )
}

type Row = [f32; STATE_WIDTH];
struct Encoder<'a> {
    catalog: &'a Catalog,
    kinds: &'a KindIds,
    queries: &'a mut crate::inspection::Queries,
    viewer: usize,
    rows: Vec<Row>,
    identities: HashMap<String, usize>,
    indices: HashMap<String, usize>,
}

impl Encoder<'_> {
    fn relative_side(&self, side: usize) -> f32 {
        if side == 0 {
            0.
        } else if side == self.viewer {
            1.
        } else {
            -1.
        }
    }
    fn reference(&mut self, id: &str) -> f32 {
        if id.is_empty() {
            return 0.;
        }
        if let Some(&known) = self.identities.get(id) {
            return known as f32;
        }
        let index = self.identities.len() + 1;
        self.identities.insert(id.into(), index);
        index as f32
    }
    fn kind(&self, key: &str) -> f32 {
        self.kinds.get(key).copied().unwrap_or(0) as f32
    }
    fn row(
        &mut self,
        role: f32,
        owner: Option<usize>,
        id: &str,
        parent: &str,
        order: usize,
    ) -> Row {
        let mut row = [0.; STATE_WIDTH];
        row[0] = role;
        row[11] = self.relative_side(owner.unwrap_or(0));
        row[2] = row[11];
        row[3] = self.reference(id);
        row[4] = self.reference(parent);
        row[8] = order as f32;
        row
    }
    fn push(&mut self, row: Row, id: &str) {
        if !id.is_empty() {
            self.indices.entry(id.to_owned()).or_insert(self.rows.len());
        }
        self.rows.push(row);
    }
    fn json_row(
        &mut self,
        role: f32,
        v: &Value,
        parent: &str,
        order: usize,
        fields: &[&str],
        owner: Option<usize>,
    ) -> Row {
        let mut row = self.row(
            role,
            owner.or_else(|| v["owner"].as_u64().map(|p| p as usize)),
            text(&v["id"]),
            parent,
            order,
        );
        row[1] = if let Some(n) = v["kind"].as_u64() {
            self.kind(&n.to_string())
        } else {
            self.kind(text(&v["kind"]))
        };
        row[5] = self.reference(text(&v["sourceId"]));
        row[6] = self.reference(text(&v["targetId"]));
        if let Some(group) = v["group"].as_str() {
            row[7] = self.reference(&format!("group:{group}"));
        }
        for (i, key) in fields.iter().enumerate() {
            scalar(&mut row, i, number(&v[*key]));
        }
        row
    }
    fn effect(&mut self, effect: &crate::model::Effect, parent: &str, order: usize, clock: f64) {
        let mut row = self.row(5., Some(effect.owner), "", parent, order);
        row[5] = self.reference(effect.source_id.as_deref().unwrap_or(""));
        for (i, v) in [
            Some(effect.from),
            Some(effect.until),
            effect.amount,
            effect.global.map(f64::from),
            Some(category(&effect.kind, EFFECTS) as f64),
        ]
        .into_iter()
        .enumerate()
        {
            scalar(&mut row, i, v);
        }
        row[116] = ((effect.from - clock).clamp(-32., 32.) / 32.) as f32;
        row[117] = ((effect.until - clock).clamp(-32., 32.) / 32.) as f32;
        self.push(row, "");
    }
    fn unit(&mut self, u: &crate::model::Unit, parent: &str, order: usize, state: &State) {
        let id = u.id.as_str();
        let extra = |key: &str| u.extra.get(key).unwrap_or(&Value::Null);
        let mut row = self.row(2., Some(u.owner), id, parent, order);
        row[2] = self.relative_side(u.side());
        row[1] = self.kind(&u.kind.key_ref());
        row[5] = self.reference(text(extra("sourceId")));
        row[6] = self.reference(text(extra("targetId")));
        if let Some(group) = extra("group").as_str() {
            row[7] = self.reference(&format!("group:{group}"));
        }
        let v = [
            u.x,
            u.y,
            u.hp,
            u.max_hp,
            u.size,
            u.born,
            u.offset,
            u.deployed_at,
            f64::from(u.charged_on_deploy),
            category(&u.mode, MODES) as f64,
            u.operations,
            u.shots,
            u.moves,
            u.bonus_attacks,
            f64::from(u.bonus_sequence),
            f64::from(u.weapon_first_used),
            u.reserve.charge,
            u.reserve.ready_charge,
            category(u.reserve.charge_type.as_str(), MODES) as f64,
            u.reserve.last_charge,
            u.upgrades,
            u.kills,
            u.attack_bonus,
            u.range_bonus,
            f64::from(u.guard_used),
        ];
        for (i, n) in v.into_iter().enumerate() {
            scalar(&mut row, i, Some(n));
        }
        for (i, n) in [
            (26, f64::from(u.silenced)),
            (27, u.free_used),
            (28, f64::from(u.once_used)),
        ] {
            scalar(&mut row, i, Some(n));
        }
        for &(i, k) in UNIT_EXTRA {
            scalar(&mut row, i, number(extra(k)));
        }
        if let Some(live) = state.unit(id) {
            let stats = self.queries.attributes(state, live, self.catalog);
            for (i, n) in [
                stats.attack,
                stats.range,
                stats.actions,
                stats.remaining,
                stats.movement,
                stats.operation_limit,
                stats.operations_left,
                f64::from(stats.sleeping),
                f64::from(stats.frozen),
                f64::from(stats.stunned),
            ]
            .into_iter()
            .enumerate()
            {
                scalar(&mut row, 36 + i, Some(n));
            }
        }
        row[116] = (u.hp / u.max_hp.max(1.)) as f32;
        row[117] = f32::from(u.hp >= u.max_hp);
        row[118] = (u.hp / 128.) as f32;
        row[119] = ((state.ply - u.deployed_at).clamp(0., 32.) / 32.) as f32;
        self.push(row, id);
        for (i, e) in u.effects.iter().enumerate() {
            self.effect(
                e,
                id,
                i,
                state.ply + if e.global == Some(true) { 0. } else { u.offset },
            );
        }
        for (i, target) in u.attacked.iter().enumerate() {
            let mut row = self.row(7., Some(u.owner), "", id, i);
            row[6] = self.reference(target);
            self.push(row, "");
        }
        for (i, source) in array(extra("guardSourceIds")).iter().enumerate() {
            let mut row = self.row(8., Some(u.owner), "", id, i);
            row[5] = self.reference(text(source));
            self.push(row, "");
        }
        for (i, k) in u.equipment.iter().enumerate() {
            let key = k.key_ref();
            let item = text(&extra("equipmentIds")[key.as_ref()]);
            let mut row = self.row(6., Some(u.owner), item, id, i);
            row[1] = self.kind(&key);
            self.push(row, item);
        }
        if let Some(hits) = &u.received_damage {
            for (i, hit) in hits.iter().enumerate() {
                let mut row = self.row(9., None, "", id, i);
                scalar(&mut row, 0, Some(hit.ply));
                scalar(&mut row, 1, Some(hit.amount));
                self.push(row, "");
            }
        }
    }
}

fn detailed(
    view: &crate::runtime::PublicPosition,
    catalog: &Catalog,
    kinds: &KindIds,
    queries: &mut crate::inspection::Queries,
) -> Result<(Vec<Row>, HashMap<String, usize>), String> {
    let s = view.position();
    let viewer = view.viewer;
    let mut e = Encoder {
        catalog,
        kinds,
        queries,
        viewer,
        rows: vec![[0.; STATE_WIDTH]],
        identities: HashMap::new(),
        indices: HashMap::new(),
    };
    for (i, n) in [
        s.ply,
        if s.active == viewer { 1. } else { -1. },
        category(&s.phase, &["synthesis", "summon", "play"]) as f64,
        s.summon_slots,
        s.turn(viewer),
        s.turn(3 - viewer),
        s.serial as f64,
    ]
    .into_iter()
    .enumerate()
    {
        scalar(&mut e.rows[0], i, Some(n));
    }
    e.rows[0][116] = (s.ply / 256.) as f32;
    e.rows[0][117] = (s.ply.rem_euclid(16.) / 16.) as f32;
    for side in [viewer, 3 - viewer] {
        let id = format!("base-{side}");
        let mut row = e.row(1., Some(side), &id, "", side);
        for (i, v) in [s.bases[side], s.heads[side], s.bonus[side]]
            .into_iter()
            .enumerate()
        {
            scalar(&mut row, i, Some(v));
        }
        row[116] = (s.bases[side] / 300.) as f32;
        row[117] = f32::from(s.bases[side] == 300.);
        e.push(row, &id);
        for (i, eff) in s.base_effects[side].iter().enumerate() {
            e.effect(eff, &id, i, s.ply);
        }
    }
    for (i, u) in s.units.iter().enumerate() {
        if u.traits.is_some() || u.ability_charges.is_some() {
            return Err("shrine-only unit in classic training".into());
        }
        e.unit(u, "", i, s);
    }
    for side in [viewer, 3 - viewer] {
        for (i, card) in s.hands[side].iter().enumerate() {
            let mut row = e.row(3., Some(side), &card.id, "", i);
            row[1] = e.kind(&card.kind.key_ref());
            if let Some(g) = card.group.as_ref() {
                row[7] = e.reference(&format!("group:{g}"));
            }
            for (j, n) in [
                *card.drawn_at,
                *card.expires_at,
                card.rerolled.map(f64::from),
                *card.summoned_ply,
            ]
            .into_iter()
            .enumerate()
            {
                scalar(&mut row, j, n);
            }
            scalar(
                &mut row,
                4,
                Some(category(
                    card.summon_pool.as_deref().unwrap_or(""),
                    &["normal", "ultimate"],
                ) as f64),
            );
            if let Some(t) = card.expires_at.as_ref() {
                row[116] = ((*t - s.turn(side)).clamp(-1., 128.) / 128.) as f32;
            }
            e.push(row, &card.id);
        }
    }
    for (i, d) in s.deaths.iter().enumerate() {
        // 保留负索引查表。超过窗口或已经使用的记录不再汇入全局槽。
        let age = s.ply - d["ply"].as_f64().unwrap_or(f64::NEG_INFINITY);
        let recent = super::parameters::revivable(s, d);
        let mut row = e.json_row(
            if recent { 4. } else { 15. },
            d,
            "",
            i,
            &["ply", "revived"],
            None,
        );
        row[116] = (age.clamp(0., 5.) / 5.) as f32;
        e.push(row, text(&d["id"]));
    }
    for (i, h) in s.hazards.iter().enumerate() {
        let mut row = e.row(10., Some(h.owner), &h.id, "", i);
        row[5] = e.reference(h.source_id.as_deref().unwrap_or(""));
        scalar(&mut row, 0, Some(h.line));
        scalar(&mut row, 1, Some(h.due));
        scalar(
            &mut row,
            2,
            Some(category(&h.axis, &["row", "column"]) as f64),
        );
        e.push(row, &h.id);
    }
    for (i, v) in s.siphons.iter().enumerate() {
        let mut row = e.row(11., Some(v.owner), &v.id, "", i);
        row[5] = e.reference(&v.source_id);
        row[9] = e.reference(&v.from_id);
        row[10] = e.reference(&v.to_id);
        e.push(row, &v.id);
    }
    for (i, v) in s.ice_marks.iter().enumerate() {
        let mut row = e.row(12., Some(v.owner), &v.id, "", i);
        row[5] = e.reference(&v.source_id);
        for (j, n) in [v.x, v.y, v.due].into_iter().enumerate() {
            scalar(&mut row, j, Some(n));
        }
        e.push(row, &v.id);
    }
    for side in [viewer, 3 - viewer] {
        for (i, v) in s.auras(side).iter().enumerate() {
            let mut row = e.row(14., Some(side), "", "", i);
            row[1] = e.kind(&v.kind.key_ref());
            scalar(&mut row, 0, *v.used_ply);
            e.push(row, "");
        }
    }
    for (i, r) in s.pending.iter().enumerate() {
        let mut row = e.row(13., Some(r.owner), "", "", i);
        row[1] = e.kind(&r.kind);
        row[6] = e.reference(r.target_id.as_deref().unwrap_or(""));
        scalar(&mut row, 0, Some(r.amount));
        scalar(&mut row, 1, Some(category(&r.kind, REACTIONS) as f64));
        let parent = format!("reaction-{i}");
        row[3] = e.reference(&parent);
        e.push(row, "");
        e.unit(&r.source, &parent, i, s);
    }
    e.rows[0][9] = e.reference(s.transit_unit_id.as_deref().unwrap_or(""));
    Ok((e.rows, e.indices))
}

pub const RELATION_WIDTH: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Point, Reaction};

    #[test]
    fn affiliation_columns_and_relations_keep_neutral_origins() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut s = crate::runtime::create(19, false, &catalog).unwrap();
        for (id, kind, owner, x) in [
            ("friend", "1", 1, 3.),
            ("enemy", "1", 2, 4.),
            ("neutral", "grave", 1, 5.),
        ] {
            let unit =
                crate::resolution::template(&s, kind, owner, Point { x, y: 5. }, id, &catalog);
            s.units.push(unit);
        }
        let mut snap = s.units[2].fork();
        snap.owner = 2;
        s.pending.push(Reaction::new("reflect", &snap, 5.));
        let view = crate::runtime::public_view(&s, 2).unwrap();
        let (_, bundle) = Compact::new(&view, &catalog).unwrap();
        let (rows, _) = bundle.states.as_chunks::<STATE_WIDTH>();
        let sides = [
            (0., 0.),
            (1., 1.),
            (-1., -1.),
            (-1., -1.),
            (1., 1.),
            (0., -1.),
            (0., 1.),
        ];
        assert_eq!(rows.len(), sides.len());
        for (i, &(side, owner)) in sides.iter().enumerate() {
            assert_eq!((rows[i][2], rows[i][11]), (side, owner));
            for (j, &(other, _)) in sides.iter().enumerate() {
                assert_eq!(
                    bundle.relations[(i * rows.len() + j) * 8 + 6],
                    f32::from(side != 0. && side == other)
                );
            }
        }
        assert_eq!(rows[1][3], 1. / 256.);
        assert_ne!(rows[6][4], 0.);
        let (records, _) = bundle.records.as_chunks::<STATE_WIDTH>();
        let reaction = records.iter().find(|r| r[0] == 13.).unwrap();
        assert_eq!((reaction[2], reaction[11]), (1., 1.));
    }
}

#[derive(Default)]
pub struct Options {
    pub features: Arc<[f32]>,
    pub ids: Arc<[i32]>,
    // 每个实际路径点携带候选号、坐标和路径顺序。
    pub paths: Arc<[i32]>,
}

pub struct Bundle {
    pub states: Arc<[f32]>,
    pub records: Arc<[f32]>,
    pub owners: Arc<[i32]>,
    pub state_ids: Arc<[i32]>,
    pub record_ids: Arc<[i32]>,
    pub relations: Arc<[f32]>,
    pub relation_shape: [usize; 2],
}

pub struct Compact {
    indices: HashMap<String, usize>,
    kinds: KindIds,
    mapping: Vec<i32>,
    attacks: Vec<f64>,
}
impl Compact {
    pub fn new(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
    ) -> Result<(Self, Bundle), String> {
        Self::with_kinds(state, catalog, &kind_ids(catalog))
    }
    pub(super) fn with_kinds(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
        kinds: &KindIds,
    ) -> Result<(Self, Bundle), String> {
        let _scope = timing::scope(Phase::StateEncoding);
        let public = state.position();
        let mut queries = crate::inspection::Queries::default();
        let (raw, indices) = detailed(state, catalog, kinds, &mut queries)?;
        let entities: Vec<_> = raw
            .iter()
            .enumerate()
            .filter(|(i, r)| *i == 0 || [1., 2., 3.].contains(&r[0]))
            .map(|(i, _)| i)
            .collect();
        let mut identities = HashMap::new();
        for (i, r) in entities.iter().enumerate() {
            if raw[*r][3] > 0. {
                identities.entry(raw[*r][3] as usize).or_insert(i);
            }
        }
        let mut mapping = vec![0; raw.len()];
        for (i, r) in entities.iter().enumerate() {
            mapping[*r] = i as i32;
        }
        let mut records = vec![];
        let mut owners = vec![];
        let mut record_ids = vec![];
        let scaled = |mut row: Row| {
            for v in &mut row[3..11] {
                *v /= 256.;
            }
            row
        };
        {
            for (i, row) in raw.iter().enumerate() {
                if i == 0 || matches!(row[0], 1. | 2. | 3.) {
                    continue;
                }
                let owner = identities.get(&(row[4] as usize)).copied().unwrap_or(0);
                mapping[i] = -(owners.len() as i32) - 1;
                records.extend_from_slice(&scaled(*row));
                record_ids.extend([row[0] as i32, row[1] as i32, i as i32]);
                owners.push(owner as i32);
            }
        }
        let geometry_scope = timing::scope(Phase::Geometry);
        let mut targets = vec![];
        let mut units = vec![];
        let mut unit_index = 0;
        for index in &entities {
            let row = &raw[*index];
            if row[0] == 1. {
                let owner = if row[2] > 0. {
                    crate::runtime::viewer(public)
                } else {
                    3 - crate::runtime::viewer(public)
                };
                targets.push(Some(crate::geometry::Target {
                    id: format!("base-{owner}"),
                    owner,
                    at: crate::geometry::base_point(owner),
                    unit: None,
                }));
                units.push(None);
            } else if row[0] == 2. {
                let unit = public.units.get(unit_index).or_else(|| {
                    public
                        .pending
                        .get(unit_index - public.units.len())
                        .map(|r| &r.source)
                });
                unit_index += 1;
                targets.push(unit.map(crate::geometry::Target::from));
                units.push(unit);
            } else {
                targets.push(None);
                units.push(None);
            }
        }
        let n = entities.len();
        let (columns, channels) = (n, RELATION_WIDTH);
        let mut relations = vec![0.; n * columns * channels];
        let mut known = std::collections::HashSet::new();
        let duplicate = public
            .units
            .iter()
            .filter_map(|u| (!known.insert(u.id.as_str())).then_some(u.id.as_str()))
            .collect::<std::collections::HashSet<_>>();
        let can_act = public.version == 2
            && !public.winner.is_some_and(Winner::terminal)
            && public.pending.is_empty()
            && public.phase == "play"
            && public.summon_slots != -1.0
            && public.summon_offer.is_none()
            && crate::movement::transit(public, catalog).is_none();
        let top: Vec<bool> = targets
            .iter()
            .map(|t| {
                t.as_ref()
                    .is_some_and(|t| crate::geometry::top_target(public, t, catalog))
            })
            .collect();
        let mut attacks = Vec::with_capacity(n);
        for i in 0..n {
            let attributes = units[i].map(|u| queries.attributes(public, u, catalog));
            attacks.push(attributes.as_ref().map_or(0., |a| a.attack));
            let ready = can_act
                && units[i].zip(attributes.as_ref()).is_some_and(|(u, stats)| {
                    u.owner == state.viewer
                        && u.side() == public.active
                        && crate::combat::attacks_left(stats)
                        && crate::combat::cannon_ready(u, catalog)
                });
            let occupied = std::cell::OnceCell::new();
            let empty = std::cell::OnceCell::new();
            for j in 0..columns {
                let row =
                    &mut relations[(i * columns + j) * channels..(i * columns + j + 1) * channels];
                let side = raw[entities[i]][2];
                row[6] = u8::from(side != 0. && side == raw[entities[j]][2]) as f32;
                if let (Some(from), Some(to)) = (&targets[i], &targets[j]) {
                    row[0] = ((to.at.x - from.at.x) / 9.) as f32;
                    row[1] = ((to.at.y - from.at.y) / 13.) as f32;
                    let distance = from
                        .footprint_iter()
                        .flat_map(|a| {
                            to.footprint_iter()
                                .map(move |b| crate::geometry::distance(a, b))
                        })
                        .fold(f64::INFINITY, f64::min);
                    row[2] = (distance / 22.) as f32;
                    if let (Some(unit), Some(stats)) = (units[i], &attributes) {
                        let range = stats.range;
                        row[3] = (range / 100.) as f32;
                        if i != j && distance <= range {
                            // 基地及同 ID 的异位反应快照需按目标排除整枚实体，沿用精确路径。
                            let ordinary = to.unit.as_ref().is_some_and(|target| {
                                !duplicate.contains(target.id.as_str())
                                    && !target.id.starts_with("base-")
                                    && public.unit(&target.id).is_none_or(|v| {
                                        v.at() == target.at() && v.size == target.size
                                    })
                            });
                            let reachable = if ordinary {
                                let field = occupied.get_or_init(|| {
                                    crate::geometry::PointAttackQuery::for_source(
                                        public,
                                        unit,
                                        range,
                                        unit.piercing(),
                                    )
                                });
                                to.footprint_iter().any(|p| field.has(p))
                            } else {
                                queries
                                    .attacks
                                    .path(public, unit, to, range, None, unit.piercing())
                                    .is_some()
                            };
                            row[4] = u8::from(reachable) as f32;
                            row[5] = u8::from(
                                !reachable
                                    && if ordinary {
                                        let field = empty.get_or_init(|| {
                                            crate::geometry::PointAttackQuery::for_source(
                                                public, unit, range, true,
                                            )
                                        });
                                        to.footprint_iter().any(|p| field.has(p))
                                    } else {
                                        crate::geometry::attack_path(
                                            public, unit, to, range, None, true,
                                        )
                                        .is_some()
                                    },
                            ) as f32;
                            if ready {
                                let ally =
                                    to.unit.as_ref().map_or(to.owner, |v| v.side()) == unit.owner;
                                let healing = stats.attack < 0.0
                                    || (ally && crate::combat::healing_attack(unit, catalog));
                                if (to.unit.is_none() && (healing || ally))
                                    || (ally
                                        && !healing
                                        && to.unit.as_ref().is_some_and(|v| {
                                            !catalog.traits.friendly(unit, v, catalog)
                                        }))
                                    || (to.id == unit.id && !healing)
                                    || !(top[j]
                                        || (to.id == unit.id && healing)
                                        || (unit.piercing()
                                            && to.unit.as_ref().is_some_and(|v| {
                                                catalog.by_kind(&v.kind).landmark.is_some()
                                            })))
                                    || (!unit.silenced
                                        && unit.has("9")
                                        && unit.attacked.contains(&to.id))
                                {
                                    continue;
                                }
                                let legal = if unit.piercing() && (ally || healing) {
                                    queries
                                        .attacks
                                        .path(public, unit, to, range, None, false)
                                        .is_some()
                                } else if unit.piercing() && !unit.weapon("u28") {
                                    from.footprint_iter().any(|p| {
                                        to.footprint_iter().any(|q| {
                                            (p.x == q.x || p.y == q.y)
                                                && crate::geometry::distance(p, q) <= range
                                        })
                                    })
                                } else {
                                    reachable
                                };
                                row[7] = u8::from(legal) as f32;
                            }
                        }
                    }
                }
            }
        }
        drop(geometry_scope);
        let bundle = Bundle {
            states: entities.iter().flat_map(|i| scaled(raw[*i])).collect(),
            state_ids: entities
                .iter()
                .flat_map(|&i| [raw[i][0] as i32, raw[i][1] as i32, i as i32])
                .collect(),
            record_ids: record_ids.into(),
            records: records.into(),
            owners: owners.into(),
            relations: relations.into(),
            relation_shape: [columns, channels],
        };
        Ok((
            Self {
                indices,
                kinds: Arc::clone(kinds),
                mapping,
                attacks,
            },
            bundle,
        ))
    }
    pub fn options(
        &self,
        catalog: &Catalog,
        view: &crate::runtime::PublicPosition,
        front: &super::decoder::Choices,
    ) -> Result<Options, String> {
        let _scope = timing::scope(Phase::OptionEncoding);
        let commands = &front.commands;
        let stage = front.stage;
        let focus = front.focus;
        let s = view.position();
        let index = |id: Option<&str>| {
            id.and_then(|s| self.indices.get(s))
                .map_or(0, |&i| self.mapping[i])
        };
        let kind =
            |k: &crate::model::Kind| self.kinds.get(k.key_ref().as_ref()).copied().unwrap_or(0);
        let mut features = Vec::with_capacity(commands.len() * ACTION_FEATURES);
        let mut ids = Vec::with_capacity(commands.len() * ACTION_IDS);
        let mut paths = vec![];
        for (j, c) in commands.iter().enumerate() {
            let mut f = [0.; ACTION_FEATURES];
            f[0] = c.charge.map_or(-1., |v| f32::from(u8::from(v)));
            f[1] = c.ultimate.map_or(-1., |v| f32::from(u8::from(v)));
            for (i, coord) in [c.x, c.y, c.row, c.column].into_iter().enumerate() {
                if let Some(v) = coord {
                    f[2 + i] = v as f32 / 13.;
                    f[6 + i] = 1.;
                }
            }
            if let Some(path) = &c.path {
                if path.len() > 256 {
                    return Err("路径超出规则上限".into());
                }
                f[10] = path.len() as f32 / 256.;
                for (step, p) in path.iter().enumerate() {
                    paths.extend([j as i32, p.x as i32, p.y as i32, step as i32]);
                }
            }
            let source = c.unit_id.as_deref().or(c.card_id.as_deref());
            f[11] = f32::from(front.leaves[j]);
            let target = c
                .target_id
                .as_deref()
                .and_then(|id| crate::geometry::find_target(s, id));
            if let Some(at) =
                c.x.zip(c.y)
                    .map(|(x, y)| Point { x, y })
                    .or_else(|| target.as_ref().map(|t| t.at))
            {
                for (i, side) in [view.viewer, 3 - view.viewer].into_iter().enumerate() {
                    f[12 + i] = (crate::geometry::distance(at, crate::geometry::base_point(side))
                        / 22.) as f32;
                }
            }
            // 爆弹按实际覆盖格计数，风暴按行列，其他选点只看该格。
            if c.x.is_some() || c.row.is_some() || c.column.is_some() {
                let blast = c.kind == "cast"
                    && crate::preparation::card(s, c).is_some_and(|v| v.kind.is("8"));
                let span = if blast { 2. } else { 1. };
                for u in &s.units {
                    if u.side() == 0 {
                        continue;
                    }
                    for p in crate::geometry::cell_iter(u, u.at()) {
                        if c.row == Some(p.y)
                            || c.column == Some(p.x)
                            || c.x.zip(c.y).is_some_and(|(x, y)| {
                                (0.0..span).contains(&(p.x - x)) && (0.0..span).contains(&(p.y - y))
                            })
                        {
                            f[14 + usize::from(u.side() == view.viewer)] += 0.125;
                        }
                    }
                }
            }
            if c.kind == "attack"
                && let Some(t) = &target
            {
                let hp = t.unit.as_ref().map_or_else(|| s.bases[t.owner], |u| u.hp);
                // 只提示面板差值，不预言随机伤害、免疫和连锁结算。
                let attack = usize::try_from(index(source))
                    .ok()
                    .and_then(|i| self.attacks.get(i))
                    .copied()
                    .unwrap_or(0.);
                let margin = attack - hp;
                f[16] = (margin.clamp(-128., 128.) / 128.) as f32;
                f[17] = f32::from(margin >= 0.);
            }
            features.extend(f);
            let selected = match focus {
                "source" => source,
                "material" => c
                    .material_ids
                    .as_ref()
                    .and_then(|v| v.last())
                    .map(String::as_str),
                "sacrificeIds" => c
                    .sacrifice_ids
                    .as_ref()
                    .and_then(|v| v.last())
                    .map(String::as_str),
                "secondId" => c.second_id.as_deref(),
                _ => c.target_id.as_deref(),
            };
            ids.extend([
                category(&c.kind, COMMANDS) as i32,
                c.ability.as_ref().map_or(0, kind),
                catalog
                    .recipes
                    .iter()
                    .position(|r| r["id"].as_str() == c.recipe_id.as_deref())
                    .map_or(0, |i| i as i32 + 1),
                category(c.mode.as_deref().unwrap_or(""), MODES) as i32,
                category(
                    c.direction.as_deref().unwrap_or(""),
                    &["up", "down", "left", "right"],
                ) as i32,
                c.chosen_kind.as_ref().map_or(0, kind),
                stage as i32,
                index(source),
                index(c.target_id.as_deref()),
                index(c.card_id.as_deref()),
                index(c.death_id.as_deref()),
                index(c.second_id.as_deref()),
                index(selected),
            ]);
            for group in [&c.material_ids, &c.card_ids, &c.sacrifice_ids] {
                let mut refs = [0; 3];
                if let Some(list) = group {
                    if list.len() > 3 {
                        return Err("命令引用超过三项".into());
                    }
                    for (to, id) in refs.iter_mut().zip(list) {
                        *to = index(Some(id));
                    }
                }
                ids.extend(refs);
            }
        }
        Ok(Options {
            features: features.into(),
            ids: ids.into(),
            paths: paths.into(),
        })
    }
}
