//! 普通局实体行与完整命令行；公开状态之外的数据不得进入网络缓冲。
use super::timing::{self, Phase};
use crate::{
    model::{Catalog, Point, State, Winner},
    options::{array, text},
};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use serde_json::Value;
use std::sync::Arc;

// 棋盘锚点与 1×1、2×2 足迹共 234 类。只缓存静态距离，射线、遮挡、攻击合法性仍查当前状态。
const CELLS: usize = 117;
const SPANS: usize = 2 * CELLS;
fn gap(a: usize, b: usize, sa: usize, sb: usize) -> usize {
    a.saturating_sub(b + sb) + b.saturating_sub(a + sa)
}
static DISTANCE: std::sync::LazyLock<Vec<[u8; SPANS]>> = std::sync::LazyLock::new(|| {
    (0..SPANS)
        .map(|a| {
            std::array::from_fn(|b| {
                let (sa, sb) = (a / CELLS, b / CELLS);
                let (i, j) = (a % CELLS, b % CELLS);
                (gap(i % 9, j % 9, sa, sb) + gap(i / 9, j / 9, sa, sb)) as u8
            })
        })
        .collect()
});

fn footprint_at(at: Point, size: f64) -> Option<usize> {
    (crate::geometry::inside(at) && (size == 1. || size == 2.))
        .then(|| (size as usize - 1) * CELLS + (at.y as usize - 1) * 9 + at.x as usize - 1)
}

#[derive(Clone, Copy)]
struct TargetRef<'a> {
    id: &'a str,
    owner: usize,
    at: Point,
    size: f64,
    unit: Option<&'a crate::model::Unit>,
    from_live_units: bool,
}

impl<'a> TargetRef<'a> {
    fn footprint_iter(self) -> impl Iterator<Item = Point> {
        let size = if self.unit.is_some() {
            self.size as usize
        } else {
            1
        };
        let at = self.at;
        (0..size).flat_map(move |dy| {
            (0..size).map(move |dx| Point {
                x: at.x + dx as f64,
                y: at.y + dy as f64,
            })
        })
    }

    fn reached_by(
        self,
        field: &crate::geometry::PointAttackQuery,
        source: &crate::model::Unit,
    ) -> bool {
        if self.unit.is_none() && self.owner == 3 - source.owner {
            field.reaches_enemy_base()
        } else {
            self.footprint_iter().any(|p| field.has(p))
        }
    }

    fn to_target(self) -> crate::geometry::Target {
        if let Some(unit) = self.unit {
            crate::geometry::Target::from(unit)
        } else {
            crate::geometry::Target {
                id: self.id.to_owned(),
                owner: self.owner,
                at: self.at,
                unit: None,
            }
        }
    }
}

#[test]
fn distance_table_matches_all_anchors_and_footprints() {
    for i in 0..SPANS {
        for j in 0..SPANS {
            let points = |a: usize| {
                (0..=a / CELLS).flat_map(move |dy| {
                    (0..=a / CELLS).map(move |dx| Point {
                        x: (a % 9 + 1 + dx) as f64,
                        y: (a % CELLS / 9 + 1 + dy) as f64,
                    })
                })
            };
            let expected = points(i)
                .flat_map(|a| points(j).map(move |b| crate::geometry::distance(a, b)))
                .fold(f64::INFINITY, f64::min);
            assert_eq!(f64::from(DISTANCE[i][j]), expected);
        }
    }
}

pub const STATE_WIDTH: usize = 128;
pub const ACTION_FEATURES: usize = 32;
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
    "activate-aura",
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

// 先在裁判时钟上作差。普通局 200 ply 窗口内相邻整数经 BF16 后仍能区分。
fn remaining(stamp: f64, clock: f64) -> f32 {
    ((stamp - clock).clamp(-256., 256.) / 16.) as f32
}

pub(super) type KindIds = Arc<HashMap<String, i32>>;
pub(super) fn kind_ids(catalog: &Catalog) -> KindIds {
    Arc::new(
        catalog
            .iter()
            // 老千属于神龛层级，但经典合成也可取得。编号只分配给经典可达种类。
            .filter(|(key, d)| {
                d.tier != "shrine" || catalog.recipes.iter().any(|r| r["result"] == **key)
            })
            .enumerate()
            .map(|(i, (k, _))| (k.clone(), (i + 1) as i32))
            .collect(),
    )
}

/// 与实体、装备及死亡记录共用编号。只查结构化定义与运行时特性，不解析图鉴文案。
pub(super) fn attributes(s: &State, catalog: &Catalog, kinds: &KindIds) -> Vec<[f32; 16]> {
    let mut rows = vec![[0.; 16]; kinds.len() + 1];
    for (key, &id) in kinds.iter() {
        let d = &catalog[key];
        let u = crate::resolution::template(s, key, 1, Point { x: 1., y: 1. }, "preview", catalog);
        rows[id as usize] = [
            d.attack as f32 / 100.,
            d.health as f32 / 128.,
            d.range as f32 / 10.,
            d.actions as f32 / 6.,
            d.movement as f32 / 5.,
            (u.size - 1.) as f32,
            f32::from(d.mage),
            f32::from(d.skill.is_some()),
            f32::from(d.aura),
            f32::from(d.spell.is_some()),
            f32::from(d.weapon.is_some()),
            d.spell.or(d.weapon).unwrap_or(0.) as f32 / 100.,
            f32::from(u.charged_on_deploy),
            f32::from(u.piercing()),
            f32::from(crate::combat::healing_attack(&u, catalog)),
            f32::from(catalog.traits.hook_immune(&u)),
        ];
    }
    rows
}

type Row = [f32; STATE_WIDTH];

// 直接写入网络所需的两块连续内存。映射仍按公开观察的原始顺序编号，负数指向附属记录。
struct Rows {
    states: Vec<Row>,
    records: Vec<Row>,
    owners: Vec<i32>,
    state_ids: Vec<i32>,
    record_ids: Vec<i32>,
    mapping: Vec<i32>,
}

impl Rows {
    fn new(s: &State) -> Self {
        let n = 3 + s.units.len() + s.hands[1].len() + s.hands[2].len() + s.pending.len();
        Self {
            states: Vec::with_capacity(n),
            records: Vec::with_capacity(n),
            owners: Vec::with_capacity(n),
            state_ids: Vec::with_capacity(n * 3),
            record_ids: Vec::with_capacity(n * 3),
            mapping: Vec::with_capacity(n * 2),
        }
    }

    fn push(&mut self, row: Row) -> i32 {
        let ids = [row[0] as i32, row[1] as i32, self.mapping.len() as i32];
        let index = if self.mapping.is_empty() || matches!(row[0], 1. | 2. | 3.) {
            self.state_ids.extend(ids);
            self.states.push(row);
            self.states.len() as i32 - 1
        } else {
            // 基地或单位的子记录紧跟所属实体，其余记录归全局槽。
            self.owners.push(if row[4] == 0. {
                0
            } else {
                self.states.len() as i32 - 1
            });
            self.record_ids.extend(ids);
            self.records.push(row);
            -(self.records.len() as i32)
        };
        self.mapping.push(index);
        index
    }

    fn in_order(&self) -> impl Iterator<Item = &Row> {
        self.mapping.iter().map(|&i| {
            if i < 0 {
                &self.records[(-i - 1) as usize]
            } else {
                &self.states[i as usize]
            }
        })
    }

    fn finish(mut self, relations: Vec<f32>) -> Bundle {
        // 几何与跨行引用使用未缩放的身份编号，只在交给网络前缩放一次。
        for row in self.states.iter_mut().chain(&mut self.records) {
            for v in &mut row[3..11] {
                *v /= 256.;
            }
        }
        let n = self.states.len();
        Bundle {
            states: self.states.into_flattened(),
            records: self.records.into_flattened(),
            owners: self.owners,
            state_ids: self.state_ids,
            record_ids: self.record_ids,
            relations,
            relation_shape: [n, RELATION_WIDTH],
        }
    }
}

// 引用号按首次提及分配，动作下标按首次实际出现的行填写。外部来源沿用全局槽 0。
struct Identity {
    reference: f32,
    index: i32,
}

struct Encoder<'a> {
    catalog: &'a Catalog,
    kinds: &'a KindIds,
    queries: &'a mut crate::inspection::Queries,
    viewer: usize,
    rows: Rows,
    identities: HashMap<String, Identity>,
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
        if let Some(known) = self.identities.get(id) {
            return known.reference;
        }
        let reference = (self.identities.len() + 1) as f32;
        self.identities.insert(
            id.into(),
            Identity {
                reference,
                index: 0,
            },
        );
        reference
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
        let index = self.rows.push(row);
        if !id.is_empty() {
            let entry = self.identities.get_mut(id).expect("实体行必须先登记引用");
            if entry.index == 0 {
                entry.index = index;
            }
        }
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
        row[127] = f32::from(effect.kind == "mark");
        self.push(row, "");
    }
    fn unit(
        &mut self,
        u: &crate::model::Unit,
        parent: &str,
        order: usize,
        state: &State,
        live: Option<&crate::model::Unit>,
    ) {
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
        if let Some(live) = live {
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
        let logical = state.ply + u.offset;
        row[120] = f32::from(
            number(extra("rerollUsedPly")).map_or(u.free_used == logical, |v| v == state.ply),
        );
        row[121] = f32::from(u.free_used == if u.kind.is("u14") { state.ply } else { logical });
        row[122] = f32::from(u.reserve.last_charge == logical);
        for (col, field, now) in [
            (123, "hookReadyAt", logical),
            (124, "hookExpiresAt", logical),
            (125, "expiresAt", state.ply),
        ] {
            if let Some(stamp) = number(extra(field)) {
                row[col] = remaining(stamp, now);
            }
        }
        row[126] = f32::from(u.deployed_at == state.ply);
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
) -> Result<(Rows, HashMap<String, Identity>), String> {
    let s = view.position();
    let viewer = view.viewer;
    let mut e = Encoder {
        catalog,
        kinds,
        queries,
        viewer,
        rows: Rows::new(s),
        identities: HashMap::default(),
    };
    e.rows.push([0.; STATE_WIDTH]);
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
        scalar(&mut e.rows.states[0], i, Some(n));
    }
    e.rows.states[0][116] = (s.ply / 256.) as f32;
    e.rows.states[0][117] = (s.ply.rem_euclid(16.) / 16.) as f32;
    for side in [viewer, 3 - viewer] {
        let id = crate::geometry::base_id(side);
        let mut row = e.row(1., Some(side), id, "", side);
        for (i, v) in [s.bases[side], s.heads[side], s.bonus[side]]
            .into_iter()
            .enumerate()
        {
            scalar(&mut row, i, Some(v));
        }
        row[116] = (s.bases[side] / 300.) as f32;
        row[117] = f32::from(s.bases[side] == 300.);
        e.push(row, id);
        for (i, eff) in s.base_effects[side].iter().enumerate() {
            e.effect(eff, id, i, s.ply);
        }
    }
    for (i, u) in s.units.iter().enumerate() {
        if u.traits.is_some() || u.ability_charges.is_some() {
            return Err("shrine-only unit in classic training".into());
        }
        e.unit(u, "", i, s, Some(u));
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
            row[120] = f32::from(card.summoned_ply == Some(s.ply));
            e.push(row, &card.id);
        }
    }
    // 仅压缩网络输入，裁判的完整历史不变。与复活参数共用窗口并重新建立负索引。
    for (i, d) in s
        .deaths
        .iter()
        .filter(|d| super::parameters::revivable(s, d))
        .enumerate()
    {
        let age = s.ply - d["ply"].as_f64().unwrap_or(f64::NEG_INFINITY);
        let mut row = e.json_row(
            4.,
            d,
            "",
            i,
            &["ply", "revived"],
            d["owner"].as_u64().map(|side| side as usize),
        );
        row[116] = (age.clamp(0., 5.) / 5.) as f32;
        e.push(row, text(&d["id"]));
    }
    for (i, h) in s.hazards.iter().enumerate() {
        let mut row = e.row(10., Some(h.owner), &h.id, "", i);
        row[5] = e.reference(h.source_id.as_deref().unwrap_or(""));
        scalar(&mut row, 0, Some(h.line));
        scalar(&mut row, 1, Some(h.due));
        row[120] = remaining(h.due, s.ply);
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
        let source = s.unit(&v.source_id);
        row[120] = remaining(v.due, s.ply + source.map_or(0., |u| u.offset));
        row[121] = f32::from(source.is_none());
        e.push(row, &v.id);
    }
    for side in [viewer, 3 - viewer] {
        for (i, v) in s.auras(side).iter().enumerate() {
            let mut row = e.row(14., Some(side), "", "", i);
            row[1] = e.kind(&v.kind.key_ref());
            scalar(&mut row, 0, *v.used_ply);
            row[120] = f32::from(v.used_ply == Some(s.ply));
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
        e.unit(&r.source, &parent, i, s, s.unit(&r.source.id));
    }
    e.rows.states[0][9] = e.reference(s.transit_unit_id.as_deref().unwrap_or(""));
    Ok((e.rows, e.identities))
}

pub const RELATION_WIDTH: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Point, Reaction};

    #[test]
    fn split_rows_keep_wire_order_and_scale_references_only_at_finish() {
        let (_, state) = crate::runtime::play_state(87);
        let mut rows = Rows::new(&state);
        let mut source = Vec::new();
        for (role, parent) in [(0., 0.), (1., 0.), (5., 1.), (13., 0.), (2., 7.), (8., 2.)] {
            let mut row = [0.; STATE_WIDTH];
            row[0] = role;
            row[3] = 9.;
            row[4] = parent;
            row[11] = 1.;
            source.push(row);
            rows.push(row);
        }
        assert!(rows.in_order().eq(&source));
        assert_eq!(rows.mapping, [0, 1, -1, -2, 2, -3]);
        let bundle = rows.finish(vec![0.; 9 * RELATION_WIDTH]);
        assert_eq!(bundle.owners, [1, 0, 2]);
        assert_eq!(bundle.state_ids, [0, 0, 0, 1, 0, 1, 2, 0, 4]);
        assert_eq!(bundle.record_ids, [5, 0, 2, 13, 0, 3, 8, 0, 5]);
        for data in [&bundle.states, &bundle.records] {
            for row in data.as_chunks::<STATE_WIDTH>().0 {
                assert_eq!((row[3], row[11]), (9. / 256., 1.));
            }
        }
    }

    #[test]
    fn classic_attributes_and_exact_area_footprint() {
        let (catalog, mut s) = crate::runtime::play_state(87);
        let ids = kind_ids(&catalog);
        assert_eq!(ids.len(), 66);
        assert!(!ids.contains_key("s1"));
        let attrs = attributes(&s, &catalog, &ids);
        assert_eq!(attrs[ids["laoqian"] as usize][8], 1.);
        assert_eq!(attrs[ids["5"] as usize][5], 1.);
        assert_eq!(attrs[ids["u21"] as usize][14], 1.);
        s.hands[1].push(serde_json::from_value(serde_json::json!({"kind":8,"id":"bomb"})).unwrap());
        let mut cast = crate::model::Command::new("cast");
        cast.card_id = Some("bomb".into());
        cast.x = Some(4.);
        cast.y = Some(12.);
        let mut f = [0.; ACTION_FEATURES];
        spatial_features(&s, 1, &cast, &catalog, &mut f);
        assert_eq!((f[18], f[20]), (1., 0.25));
        cast.y = Some(5.);
        let u = crate::runtime::place_unit(&mut s, "5", 2, 4., 5., "big", &catalog);
        u.hp = 75.;
        f.fill(0.);
        spatial_features(&s, 1, &cast, &catalog, &mut f);
        assert_eq!(
            (f[14], f[18], f[19], f[20], f[21]),
            (0.5, 0., 0.25, 75. / 80., 0.25)
        );
    }

    #[test]
    fn movement_can_open_a_real_deployment_row() {
        let (catalog, mut s) = crate::runtime::play_state(22);
        crate::runtime::place_unit(&mut s, "9", 1, 5., 8., "mover", &catalog);
        crate::runtime::place_unit(&mut s, "2", 1, 4., 9., "ally", &catalog);
        s.hands[1].push(serde_json::from_value(serde_json::json!({"kind":9,"id":"card"})).unwrap());
        let mut c = crate::model::Command::new("move");
        c.unit_id = Some("mover".into());
        c.x = Some(5.);
        c.y = Some(9.);
        let mut f = [0.; ACTION_FEATURES];
        spatial_features(&s, 1, &c, &catalog, &mut f);
        assert_eq!(&f[22..25], &[1., 0., 1.]);
        assert!(!crate::geometry::deployment_rows(&s, 1).contains(&9));
    }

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
        s.units[0].attacked.push("enemy".into());
        s.units[0].attacked.push("missing".into());
        let mut snap = s.units[2].fork();
        snap.owner = 2;
        s.pending.push(Reaction::new("reflect", &snap, 5.));
        let view = crate::runtime::public_view(&s, 2).unwrap();
        let (compact, bundle) = Compact::new(&view, &catalog).unwrap();
        assert_eq!(compact.indices["enemy"].index, 4);
        assert_eq!(compact.indices["missing"].index, 0);
        assert_eq!(compact.indices["neutral"].index, 5);
        assert_eq!(compact.indices["reaction-0"].index, 0);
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
                    bundle.relations[(i * rows.len() + j) * RELATION_WIDTH + 6],
                    f32::from(side != 0. && side == other)
                );
            }
        }
        assert_eq!(rows[1][3], 1. / 256.);
        assert_ne!(rows[6][4], 0.);
        let (records, _) = bundle.records.as_chunks::<STATE_WIDTH>();
        assert_eq!(records[0][6], rows[4][3]);
        assert_ne!(records[1][6], 0.);
        let reaction = records.iter().find(|r| r[0] == 13.).unwrap();
        assert_eq!((reaction[2], reaction[11]), (1., 1.));
    }
}

#[derive(Default)]
pub struct Options {
    pub features: Vec<f32>,
    pub ids: Vec<i32>,
    // 每个实际路径点携带候选号、坐标和路径顺序。
    pub paths: Vec<i32>,
}

// 以整个编码为共享单位。搜索、推理和回放都只读，避免每列再分配并复制进独立的 Arc。
pub struct Bundle {
    pub states: Vec<f32>,
    pub records: Vec<f32>,
    pub owners: Vec<i32>,
    pub state_ids: Vec<i32>,
    pub record_ids: Vec<i32>,
    pub relations: Vec<f32>,
    pub relation_shape: [usize; 2],
}

pub struct Compact {
    indices: HashMap<String, Identity>,
    kinds: KindIds,
    attacks: Vec<f64>,
}

// 普通移动只投影占格，不虚构随机冲撞的结果。行权限和大体型合法落点沿用裁判查询。
fn row_change(s: &State, c: &crate::model::Command, at: Point, catalog: &Catalog, f: &mut [f32]) {
    let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
        return;
    };
    if u.runner()
        || u.y == at.y
        || (u.owner == 1 && u.y.max(at.y) + u.size - 1. <= 8.)
        || (u.owner == 2 && u.y.min(at.y) >= 6.)
    {
        return;
    }
    // 直接基于已缓存的行计数推算移动后的部署行掩码，绝大多数移动无需 State::fork()。
    let placement = s.units.placement();
    let before_mask = placement.rows_mask()[u.owner];
    let mut counts = *placement.row_counts();
    let side = u.side();
    if side == 1 || side == 2 {
        let delta = if side == 1 { 1 } else { -1 };
        let size = u.size as usize;
        for dy in 0..size {
            if let Some(slot) = counts.get_mut(u.y as usize + dy) {
                *slot -= delta;
            }
            if let Some(slot) = counts.get_mut(at.y as usize + dy) {
                *slot += delta;
            }
        }
    }
    let mut after_mask = 0u16;
    for (y, &n) in counts.iter().enumerate().skip(1) {
        let allowed = if u.owner == 1 {
            y <= 8 || n >= 2
        } else {
            y >= 6 || n <= -2
        };
        if allowed {
            after_mask |= 1 << y;
        }
    }
    let gained_mask = after_mask & !before_mask;
    let lost_mask = before_mask & !after_mask;
    f[22] = gained_mask.count_ones() as f32;
    f[23] = lost_mask.count_ones() as f32;
    if gained_mask != 0
        && s.hands[u.owner].iter().any(|card| {
            let d = catalog.by_kind(&card.kind);
            d.spell.is_none() && d.weapon.is_none() && !d.aura
        })
    {
        let mut moved = s.fork();
        let v = moved.unit_mut(&u.id).unwrap();
        v.x = at.x;
        v.y = at.y;
        f[24] = f32::from(s.hands[u.owner].iter().any(|card| {
            let d = catalog.by_kind(&card.kind);
            if d.spell.is_some() || d.weapon.is_some() || d.aura {
                return false;
            }
            let ghost = crate::resolution::template(
                s,
                &card.kind.key_ref(),
                u.owner,
                at,
                "preview",
                catalog,
            );
            let span_mask = (1u16 << (ghost.size as usize)) - 1;
            crate::geometry::all_cells().any(|p| {
                ((gained_mask >> (p.y as usize)) & span_mask) != 0
                    && crate::geometry::can_deploy(&moved, &ghost, p, catalog)
            })
        }));
    }
}

/// 只计算公开面板和足迹，实际反制、免疫与逐包伤害留给模拟裁判。
pub(super) fn spatial_features(
    s: &State,
    viewer: usize,
    c: &crate::model::Command,
    catalog: &Catalog,
    f: &mut [f32],
) {
    let card = (c.kind == "cast")
        .then(|| crate::preparation::card(s, c))
        .flatten();
    let blast = card.as_ref().is_some_and(|v| v.kind.is("8"));
    let storm = card.is_some_and(|v| v.kind.is("u9"));
    let span = if blast { 2. } else { 1. };
    let covers = |p: Point| {
        c.row == Some(p.y)
            || c.column == Some(p.x)
            || c.x.zip(c.y).is_some_and(|(x, y)| {
                (0.0..span).contains(&(p.x - x)) && (0.0..span).contains(&(p.y - y))
            })
    };
    if (blast || storm) && covers(crate::geometry::base_point(3 - viewer)) {
        f[18] = 1.;
        f[20] = s.bases[3 - viewer].min(20.) as f32 / 80.;
    }
    for u in &s.units {
        if u.side() == 0 {
            let n = crate::geometry::cell_iter(u, u.at())
                .filter(|&p| covers(p))
                .count();
            f[29] += n as f32 / 4.;
            if blast || storm {
                f[31] += (20. * n as f64).min(u.hp) as f32 / 80.;
            }
            continue;
        }
        let n = crate::geometry::cell_iter(u, u.at())
            .filter(|&p| covers(p))
            .count();
        if n == 0 {
            continue;
        }
        let friend = u.side() == viewer;
        f[14 + usize::from(friend)] += n as f32 / 8.;
        if !friend {
            f[19] += 0.25;
            if blast || storm {
                let amount = n as f64 * 20.;
                f[20] += amount.min(u.hp) as f32 / 80.;
                f[21] += f32::from(amount >= u.hp) / 4.;
            }
        }
    }
    if let Some((x, y)) = c.x.zip(c.y) {
        let at = Point { x, y };
        if c.kind == "move" {
            row_change(s, c, at, catalog, f);
        }
        if c.kind == "move" || c.kind == "deploy" {
            let size = c
                .unit_id
                .as_deref()
                .and_then(|id| s.unit(id))
                .map(|u| u.size)
                .or_else(|| {
                    crate::preparation::card(s, c).and_then(|card| catalog.by_kind(&card.kind).size)
                })
                .unwrap_or(1.);
            f[25] = f32::from(
                s.hazards.iter().any(|h| {
                    h.owner != viewer
                        && (0.0..size).contains(&(h.line - if h.axis == "row" { y } else { x }))
                }) || s.ice_marks.iter().any(|m| {
                    m.owner != viewer
                        && (0.0..size).contains(&(m.x - x))
                        && (0.0..size).contains(&(m.y - y))
                }),
            );
        }
    }
}
impl Compact {
    pub fn new(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
    ) -> Result<(Self, Bundle), String> {
        Self::with_kinds(state, catalog, &kind_ids(catalog), &mut Default::default())
    }
    pub(super) fn with_kinds(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
        kinds: &KindIds,
        queries: &mut crate::inspection::Queries,
    ) -> Result<(Self, Bundle), String> {
        let _scope = timing::scope(Phase::StateEncoding);
        let public = state.position();
        let (rows, indices) = detailed(state, catalog, kinds, queries)?;
        let entities = &rows.states;
        let max_ident = entities.iter().map(|r| r[3] as usize).max().unwrap_or(0);
        // 用稠密数组按身份号直接下标查找，替换 SipHash HashMap。
        let mut identities = vec![None; max_ident + 1];
        for (i, r) in entities.iter().enumerate() {
            // 跨实体引用优先指向在场实体；同 ID 的反应快照各有自己的附属记录。
            let id = r[3] as usize;
            if id > 0 && identities[id].is_none() {
                identities[id] = Some(i);
            }
        }
        let geometry_scope = timing::scope(Phase::Geometry);
        let mut targets: Vec<Option<TargetRef<'_>>> = Vec::with_capacity(entities.len());
        let mut units = Vec::with_capacity(entities.len());
        let mut unit_index = 0;
        let viewer = crate::runtime::viewer(public);
        for row in entities {
            if row[0] == 1. {
                let owner = if row[2] > 0. { viewer } else { 3 - viewer };
                targets.push(Some(TargetRef {
                    id: crate::geometry::base_id(owner),
                    owner,
                    at: crate::geometry::base_point(owner),
                    size: 1.,
                    unit: None,
                    from_live_units: false,
                }));
                units.push(None);
            } else if row[0] == 2. {
                let (unit, from_live_units) = if let Some(u) = public.units.get(unit_index) {
                    (Some(u), true)
                } else {
                    (
                        public
                            .pending
                            .get(unit_index - public.units.len())
                            .map(|r| &r.source),
                        false,
                    )
                };
                unit_index += 1;
                targets.push(unit.map(|u| TargetRef {
                    id: u.id.as_str(),
                    owner: u.owner,
                    at: u.at(),
                    size: u.size,
                    unit: Some(u),
                    from_live_units,
                }));
                units.push(unit);
            } else {
                targets.push(None);
                units.push(None);
            }
        }
        let n = entities.len();
        let (columns, channels) = (n, RELATION_WIDTH);
        let mut relations = vec![0.; n * columns * channels];
        // 把记录中的引用解析为真实实体下标。缺失的外部来源不指向全局槽。
        let resolve = |id: f32| identities.get(id as usize).copied().flatten();
        let mut link = |a: Option<usize>, b: Option<usize>, channel: usize, amount: f32| {
            if let (Some(i), Some(j)) = (a, b) {
                relations[(i * n + j) * channels + channel] += amount;
            }
        };
        let mut previous = None;
        let mut owner = None;
        for (idx, r) in rows.in_order().enumerate() {
            match r[0] as usize {
                // 反应来源可以与在场单位同 ID。子记录归属紧邻的快照实体。
                1 | 2 => owner = Some(rows.mapping[idx] as usize),
                11 => {
                    link(resolve(r[9]), resolve(r[10]), 8, 1.);
                    link(resolve(r[5]), resolve(r[9]), 9, 1.);
                    link(resolve(r[5]), resolve(r[10]), 10, 1.);
                }
                8 => link(resolve(r[5]), owner, 11, 1.),
                5 if r[127] == 1. => link(resolve(r[5]), owner, 12, 1.),
                7 => link(owner, resolve(r[6]), 13, 1.),
                13 => {
                    // 每条反应记录紧邻它的独立来源快照。位 0 指目标，位 1 指队列下一项。
                    let snapshot = Some(rows.mapping[idx + 1] as usize);
                    link(snapshot, resolve(r[6]), 15, 1.);
                    link(previous, snapshot, 15, 2.);
                    previous = snapshot;
                }
                _ => {}
            }
        }
        let mut known = HashSet::default();
        let duplicate = public
            .units
            .iter()
            .filter_map(|u| (!known.insert(u.id.as_str())).then_some(u.id.as_str()))
            .collect::<HashSet<_>>();
        let can_act = public.version == 2
            && !public.winner.is_some_and(Winner::terminal)
            && public.pending.is_empty()
            && public.phase == "play"
            && public.summon_slots != -1.0
            && public.summon_offer.is_none()
            && crate::movement::transit(public, catalog).is_none();
        let spans: Vec<_> = targets
            .iter()
            .map(|target| target.and_then(|t| footprint_at(t.at, t.size)))
            .collect();
        let top: Vec<bool> = targets
            .iter()
            .map(|t| {
                t.is_some_and(|t| {
                    let Some(u) = t.unit else {
                        return true;
                    };
                    crate::geometry::top_unit_target(public, u, t.at, t.owner, t.id, catalog)
                })
            })
            .collect();
        // 外提与源无关的目标属性，避免在 O(N²) 关系循环内重复查重复 ID 与 public.unit。
        let ordinary: Vec<bool> = targets
            .iter()
            .map(|t| {
                t.is_some_and(|t| match t.unit {
                    None => public.unit(t.id).is_none(),
                    Some(target) => {
                        !duplicate.contains(target.id.as_str())
                            && !target.id.starts_with("base-")
                            && (t.from_live_units
                                || public
                                    .unit(&target.id)
                                    .is_none_or(|v| v.at() == target.at() && v.size == target.size))
                    }
                })
            })
            .collect();
        let blocked_by_owner = crate::geometry::PointAttackQuery::blocked_by_owner(public);
        let sides: Vec<f32> = entities.iter().map(|row| row[2]).collect();
        let groups: Vec<f32> = entities.iter().map(|row| row[7]).collect();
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
            let side_i = sides[i];
            let group_i = groups[i];
            let from_ref = targets[i];
            let unit_i = units[i];
            let piercing_i = unit_i.is_some_and(|u| u.piercing());
            let can_reuse_blocked = unit_i.is_some_and(|u| {
                !piercing_i
                    && (u.owner == 1 || u.owner == 2)
                    && u.side() == u.owner
                    && !duplicate.contains(u.id.as_str())
            });
            let healing_unit = unit_i.is_some_and(|u| crate::combat::healing_attack(u, catalog));
            let has_9_active = unit_i.is_some_and(|u| !u.silenced && u.has("9"));
            let has_u28 = unit_i.is_some_and(|u| u.weapon("u28"));
            let occupied = std::cell::OnceCell::new();
            let empty = std::cell::OnceCell::new();
            for j in 0..columns {
                let row =
                    &mut relations[(i * columns + j) * channels..(i * columns + j + 1) * channels];
                row[6] = u8::from(side_i != 0. && side_i == sides[j]) as f32;
                row[14] = f32::from(i != j && group_i > 0. && group_i == groups[j]);
                if let (Some(from), Some(to)) = (from_ref, targets[j]) {
                    row[0] = ((to.at.x - from.at.x) / 9.) as f32;
                    row[1] = ((to.at.y - from.at.y) / 13.) as f32;
                    let distance = if let (Some(a), Some(b)) = (spans[i], spans[j]) {
                        f64::from(DISTANCE[a][b])
                    } else {
                        from.footprint_iter()
                            .flat_map(|a| {
                                to.footprint_iter()
                                    .map(move |b| crate::geometry::distance(a, b))
                            })
                            .fold(f64::INFINITY, f64::min)
                    };
                    row[2] = (distance / 22.) as f32;
                    if let (Some(unit), Some(stats)) = (unit_i, &attributes) {
                        let range = stats.range;
                        row[3] = (range / 100.) as f32;
                        if i != j && distance <= range {
                            // 反应快照可能与当前同名棋子的阵营或站位不同，基地仍走完整目标判断。
                            let is_ordinary =
                                ordinary[j] && (to.unit.is_some() || from.from_live_units);
                            let mut to_owned = None;
                            let reachable = if is_ordinary {
                                let field = occupied.get_or_init(|| {
                                    if can_reuse_blocked {
                                        crate::geometry::PointAttackQuery::from_blocked(
                                            blocked_by_owner[unit.owner],
                                            unit,
                                            range,
                                        )
                                    } else {
                                        crate::geometry::PointAttackQuery::for_source(
                                            public, unit, range, piercing_i,
                                        )
                                    }
                                });
                                to.reached_by(field, unit)
                            } else {
                                let target = to_owned.get_or_insert_with(|| to.to_target());
                                queries
                                    .attacks
                                    .path(public, unit, target, range, None, piercing_i)
                                    .is_some()
                            };
                            row[4] = u8::from(reachable) as f32;
                            row[5] = u8::from(
                                !reachable
                                    && if is_ordinary {
                                        let field = empty.get_or_init(|| {
                                            crate::geometry::PointAttackQuery::for_source(
                                                public, unit, range, true,
                                            )
                                        });
                                        to.reached_by(field, unit)
                                    } else {
                                        let target = to_owned.get_or_insert_with(|| to.to_target());
                                        crate::geometry::attack_path(
                                            public, unit, target, range, None, true,
                                        )
                                        .is_some()
                                    },
                            ) as f32;
                            if ready {
                                let ally =
                                    to.unit.map_or(to.owner, |v| v.side()) == unit.owner;
                                let healing = stats.attack < 0.0 || (ally && healing_unit);
                                if (to.unit.is_none() && (healing || ally))
                                    || (ally
                                        && !healing
                                        && to.unit.is_some_and(|v| {
                                            !catalog.traits.friendly(unit, v, catalog)
                                        }))
                                    || (to.id == unit.id && !healing)
                                    || !(top[j]
                                        || (to.id == unit.id && healing)
                                        || (piercing_i
                                            && to.unit.is_some_and(|v| {
                                                catalog.by_kind(&v.kind).landmark.is_some()
                                            })))
                                    || (has_9_active && unit.attacked.iter().any(|id| id == to.id))
                                {
                                    continue;
                                }
                                let legal = if piercing_i && (ally || healing) {
                                    let target = to_owned.get_or_insert_with(|| to.to_target());
                                    queries
                                        .attacks
                                        .path(public, unit, target, range, None, false)
                                        .is_some()
                                } else if piercing_i && !has_u28 {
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
        let bundle = rows.finish(relations);
        Ok((
            Self {
                indices,
                kinds: Arc::clone(kinds),
                attacks,
            },
            bundle,
        ))
    }
    #[cfg(test)]
    pub fn options(
        &self,
        catalog: &Catalog,
        view: &crate::runtime::PublicPosition,
        front: &super::decoder::Choices,
    ) -> Result<Options, String> {
        self.options_iter(
            catalog,
            view,
            front.commands.len(),
            front.stage,
            front.focus,
            front.commands.iter().zip(front.leaves.iter().copied()),
        )
    }

    pub(super) fn options_expanded(
        &self,
        catalog: &Catalog,
        view: &crate::runtime::PublicPosition,
        expanded: &super::decoder::Expanded<'_>,
    ) -> Result<Options, String> {
        self.options_iter(
            catalog,
            view,
            expanded.children.len(),
            expanded.stage,
            expanded.focus,
            expanded
                .children
                .iter()
                .map(|&id| (&expanded.nodes[id].command, expanded.nodes[id].is_leaf())),
        )
    }

    fn options_iter<'a>(
        &self,
        catalog: &Catalog,
        view: &crate::runtime::PublicPosition,
        count: usize,
        stage: usize,
        focus: &'static str,
        items: impl Iterator<Item = (&'a crate::model::Command, bool)>,
    ) -> Result<Options, String> {
        let _scope = timing::scope(Phase::OptionEncoding);
        let s = view.position();
        let index = |id: Option<&str>| id.and_then(|s| self.indices.get(s)).map_or(0, |r| r.index);
        let kind =
            |k: &crate::model::Kind| self.kinds.get(k.key_ref().as_ref()).copied().unwrap_or(0);
        let mut features = Vec::with_capacity(count * ACTION_FEATURES);
        let mut ids = Vec::with_capacity(count * ACTION_IDS);
        let mut paths = vec![];
        for (j, (c, is_leaf)) in items.enumerate() {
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
                if let Some(at) = path.last() {
                    f[26] = at.x as f32 / 13.;
                    f[27] = at.y as f32 / 13.;
                    f[28] = 1.;
                    // 用 117 格位掩码记录前置路径点，避免对每个单位线性重扫整条路径。
                    let mut prior_mask = 0u128;
                    let mut outside_prior = false;
                    for &p in &path[..path.len() - 1] {
                        if crate::geometry::inside(p) {
                            prior_mask |= 1u128 << ((p.y as usize - 1) * 9 + p.x as usize - 1);
                        } else {
                            outside_prior = true;
                        }
                    }
                    // 延伸到同一枚大体型的第二格不会再次命中。
                    for u in &s.units {
                        if u.side() == view.viewer || !crate::geometry::covers(u, *at) {
                            continue;
                        }
                        if u.side() == 0 {
                            f[29] += 0.25;
                        }
                        let visited = if !outside_prior && crate::geometry::inside(u.at()) {
                            crate::geometry::cell_iter(u, u.at()).any(|p| {
                                crate::geometry::inside(p)
                                    && (prior_mask
                                        & (1u128 << ((p.y as usize - 1) * 9 + p.x as usize - 1)))
                                        != 0
                            })
                        } else {
                            path[..path.len() - 1]
                                .iter()
                                .any(|&p| crate::geometry::covers(u, p))
                        };
                        if !visited {
                            f[30] += 1.;
                        }
                    }
                    if *at == crate::geometry::base_point(3 - view.viewer) {
                        f[30] += 1.;
                    }
                }
            }
            let source = c.unit_id.as_deref().or(c.card_id.as_deref());
            f[11] = f32::from(is_leaf);
            // 直接借用查找目标坐标与血量，省去每条候选命令克隆 Target 与 Unit。
            let target_info = c.target_id.as_deref().and_then(|id| {
                if let Some(u) = s.unit(id) {
                    Some((u.at(), u.owner, u.hp, true))
                } else {
                    match id {
                        "base-1" => Some((crate::geometry::base_point(1), 1, s.bases[1], false)),
                        "base-2" => Some((crate::geometry::base_point(2), 2, s.bases[2], false)),
                        _ => None,
                    }
                }
            });
            if let Some(at) =
                c.x.zip(c.y)
                    .map(|(x, y)| Point { x, y })
                    .or_else(|| target_info.map(|t| t.0))
            {
                for (i, side) in [view.viewer, 3 - view.viewer].into_iter().enumerate() {
                    f[12 + i] = (crate::geometry::distance(at, crate::geometry::base_point(side))
                        / 22.) as f32;
                }
            }
            if c.x.is_some() || c.row.is_some() || c.column.is_some() {
                spatial_features(s, view.viewer, c, catalog, &mut f);
            }
            if c.kind == "attack"
                && let Some((_, t_owner, hp, is_unit)) = target_info
            {
                // 只提示面板差值，不预言随机伤害、免疫和连锁结算。
                let attack = usize::try_from(index(source))
                    .ok()
                    .and_then(|i| self.attacks.get(i))
                    .copied()
                    .unwrap_or(0.);
                let margin = attack - hp;
                f[16] = (margin.clamp(-128., 128.) / 128.) as f32;
                f[17] = f32::from(margin >= 0.);
                f[18] = f32::from(!is_unit && t_owner != view.viewer);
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
                c.recipe_id
                    .as_deref()
                    .and_then(|rid| {
                        catalog
                            .recipes
                            .iter()
                            .position(|r| r["id"].as_str() == Some(rid))
                    })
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
            features,
            ids,
            paths,
        })
    }
}
