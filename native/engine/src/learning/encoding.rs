//! 普通局实体行与完整命令行；公开状态之外的数据不得进入网络缓冲。
use super::timing::{self, Phase};
use crate::{
    model::{Catalog, Command, State},
    options::{array, text},
};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

pub const STATE_WIDTH: usize = 128;
pub const ACTION_WIDTH: usize = 576;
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

type Row = [f32; STATE_WIDTH];
struct Encoder<'a> {
    catalog: &'a Catalog,
    viewer: usize,
    rows: Vec<Row>,
    identities: HashMap<String, usize>,
    indices: HashMap<String, usize>,
    board_only: bool,
}

impl Encoder<'_> {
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
        self.catalog
            .keys()
            .position(|k| k == key)
            .map_or(0., |i| (i + 1) as f32)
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
        row[2] = owner.map_or(0., |p| if p == self.viewer { 1. } else { -1. });
        row[3] = self.reference(id);
        row[4] = self.reference(parent);
        row[8] = order as f32;
        row
    }
    fn push(&mut self, row: Row, id: &str) {
        if self.board_only && !matches!(row[0], 1. | 2. | 3.) {
            return;
        }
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
    fn effect(&mut self, effect: &crate::model::Effect, parent: &str, order: usize) {
        let mut row = self.row(5., Some(effect.owner), "", parent, order);
        row[5] = self.reference(effect.source_id.as_deref().unwrap_or(""));
        if self.board_only {
            return;
        }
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
        self.push(row, "");
    }
    fn unit(&mut self, u: &crate::model::Unit, parent: &str, order: usize, state: &State) {
        let id = u.id.as_str();
        let extra = |key: &str| u.extra.get(key).unwrap_or(&Value::Null);
        let mut row = self.row(2., Some(u.owner), id, parent, order);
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
            let stats = crate::stats::stats(state, live, self.catalog);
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
        self.push(row, id);
        for (i, e) in u.effects.iter().enumerate() {
            self.effect(e, id, i);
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
        for (i, hit) in array(extra("receivedDamage")).iter().enumerate() {
            let row = self.json_row(9., hit, id, i, &["ply", "amount"], None);
            self.push(row, text(&hit["id"]));
        }
    }
}

fn detailed(
    view: &crate::runtime::PublicPosition,
    catalog: &Catalog,
    board_only: bool,
) -> Result<(Vec<Row>, HashMap<String, usize>), String> {
    let s = view.position();
    let viewer = view.viewer;
    let mut e = Encoder {
        catalog,
        viewer,
        board_only,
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
    let extra = |key: &str| s.extra.get(key).unwrap_or(&Value::Null);
    for side in [viewer, 3 - viewer] {
        let id = format!("base-{side}");
        let key = side.to_string();
        let mut row = e.row(1., Some(side), &id, "", side);
        for (i, v) in [&s.bases[&key], &extra("heads")[&key], &extra("bonus")[&key]]
            .into_iter()
            .enumerate()
        {
            scalar(&mut row, i, number(v));
        }
        e.push(row, &id);
        for (i, eff) in s.base_effects.get(&key).into_iter().flatten().enumerate() {
            e.effect(eff, &id, i);
        }
    }
    for (i, u) in s.units.iter().enumerate() {
        if u.traits.is_some() || u.ability_charges.is_some() {
            return Err("shrine-only unit in classic training".into());
        }
        e.unit(u, "", i, s);
    }
    for side in [viewer, 3 - viewer] {
        for (i, card) in array(&extra("hands")[side.to_string()]).iter().enumerate() {
            let mut row = e.json_row(
                3.,
                card,
                "",
                i,
                &["drawnAt", "expiresAt", "rerolled", "summonedPly"],
                Some(side),
            );
            scalar(
                &mut row,
                4,
                Some(category(text(&card["summonPool"]), &["normal", "ultimate"]) as f64),
            );
            e.push(row, text(&card["id"]));
        }
    }
    for (i, d) in s.deaths.iter().enumerate() {
        let row = e.json_row(4., d, "", i, &["ply", "revived"], None);
        e.push(row, text(&d["id"]));
    }
    for (i, h) in array(extra("hazards")).iter().enumerate() {
        let mut row = e.json_row(10., h, "", i, &["line", "due"], None);
        scalar(
            &mut row,
            2,
            Some(category(text(&h["axis"]), &["row", "column"]) as f64),
        );
        e.push(row, text(&h["id"]));
    }
    for (i, v) in s.siphons.iter().enumerate() {
        let mut row = e.json_row(11., v, "", i, &[], None);
        row[9] = e.reference(text(&v["fromId"]));
        row[10] = e.reference(text(&v["toId"]));
        e.push(row, text(&v["id"]));
    }
    for (i, v) in array(extra("iceMarks")).iter().enumerate() {
        let row = e.json_row(12., v, "", i, &["x", "y", "due"], None);
        e.push(row, text(&v["id"]));
    }
    for side in [viewer, 3 - viewer] {
        for (i, v) in array(&extra("auras")[side.to_string()]).iter().enumerate() {
            let row = e.json_row(14., v, "", i, &["usedPly"], Some(side));
            e.push(row, text(&v["id"]));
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
    e.rows[0][9] = e.reference(text(extra("transitUnitId")));
    Ok((e.rows, e.indices))
}

fn command_rows(
    catalog: &Catalog,
    commands: &[Command],
    indices: &HashMap<String, usize>,
    width: usize,
) -> Result<Vec<f32>, String> {
    let kind = |k: &crate::model::Kind| {
        catalog
            .keys()
            .position(|v| *v == k.key_ref())
            .map_or(0., |i| (i + 1) as f32)
    };
    let mut actions = vec![0.; commands.len() * width];
    let index = |id: Option<&str>| id.and_then(|id| indices.get(id)).copied().unwrap_or(0) as f32;
    for (c, row) in commands.iter().zip(actions.chunks_exact_mut(width)) {
        row[0] = category(&c.kind, COMMANDS);
        row[1] = index(c.unit_id.as_deref().or(c.card_id.as_deref()));
        row[2] = index(c.target_id.as_deref());
        row[3] = index(c.card_id.as_deref());
        row[4] = index(c.death_id.as_deref());
        row[5] = index(c.second_id.as_deref());
        row[6] = c.ability.as_ref().map_or(0., kind);
        row[7] = catalog
            .recipes
            .iter()
            .position(|r| r["id"].as_str() == c.recipe_id.as_deref())
            .map_or(0., |i| (i + 1) as f32);
        row[8] = category(c.mode.as_deref().unwrap_or(""), MODES);
        row[9] = category(
            c.direction.as_deref().unwrap_or(""),
            &["up", "down", "left", "right"],
        );
        row[10] = c.charge.map_or(-1., |v| f32::from(u8::from(v)));
        row[11] = c.ultimate.map_or(-1., |v| f32::from(u8::from(v)));
        row[12] = c.chosen_kind.as_ref().map_or(0., kind);
        for (field, ids) in [
            (16, c.material_ids.as_deref()),
            (20, c.card_ids.as_deref()),
            (24, c.sacrifice_ids.as_deref()),
        ] {
            if let Some(ids) = ids {
                if ids.len() > 3 {
                    return Err("classic command list exceeds three".into());
                }
                for (i, id) in ids.iter().enumerate() {
                    row[field + i] = index(Some(id)) / 256.;
                }
            }
        }
        for (i, n) in [c.x, c.y, c.row, c.column].into_iter().enumerate() {
            if let Some(n) = n {
                row[32 + i] = n as f32 / 13.;
                row[36 + i] = 1.;
            }
        }
        if let Some(path) = &c.path {
            if path.len() > 256 {
                return Err("path exceeds rule limit".into());
            }
            row[40] = path.len() as f32 / 256.;
            for (i, p) in path.iter().enumerate() {
                row[64 + i * 2] = p.x as f32 / 9.;
                row[65 + i * 2] = p.y as f32 / 13.;
            }
        }
    }
    Ok(actions)
}

pub const RELATION_WIDTH: usize = 8;
pub const OPTION_WIDTH: usize = ACTION_WIDTH + STATE_WIDTH;
pub struct Bundle {
    pub states: Arc<[f32]>,
    pub records: Arc<[f32]>,
    pub owners: Arc<[f32]>,
    pub relations: Arc<[f32]>,
    pub relation_shape: [usize; 2],
}

pub struct Compact {
    indices: HashMap<String, usize>,
    raw: Vec<[f32; STATE_WIDTH]>,
    mapping: Vec<usize>,
}
impl Compact {
    pub fn new(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
    ) -> Result<(Self, Bundle), String> {
        Self::build(state, catalog, false)
    }

    pub fn board_bundle(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
    ) -> Result<Bundle, String> {
        Self::build(state, catalog, true).map(|(_, bundle)| bundle)
    }

    fn build(
        state: &crate::runtime::PublicPosition,
        catalog: &Catalog,
        board_only: bool,
    ) -> Result<(Self, Bundle), String> {
        let _scope = timing::scope(Phase::StateEncoding);
        let public = state.position();
        let (raw, indices) = detailed(state, catalog, board_only)?;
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
            mapping[*r] = i;
        }
        let mut records = vec![];
        let mut owners = vec![];
        if !board_only {
            for (i, row) in raw.iter().enumerate() {
                if i == 0 || matches!(row[0], 1. | 2. | 3.) {
                    continue;
                }
                let owner = identities.get(&(row[4] as usize)).copied().unwrap_or(0);
                mapping[i] = owner;
                records.extend_from_slice(row);
                owners.push(owner as f32);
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
                let unit = public.units.get(unit_index).cloned().or_else(|| {
                    public
                        .pending
                        .get(unit_index - public.units.len())
                        .map(|r| r.source.clone())
                });
                unit_index += 1;
                targets.push(unit.as_ref().map(crate::geometry::Target::from));
                units.push(unit);
            } else {
                targets.push(None);
                units.push(None);
            }
        }
        let n = entities.len();
        // 棋盘价值只读取到前两座基地的距离和射程，直接省去其余实体对及攻击合法域计算。
        let [columns, channels] = if board_only {
            [3, 4]
        } else {
            [n, RELATION_WIDTH]
        };
        let mut relations = vec![0.; n * columns * channels];
        let mut queries = crate::inspection::Queries::default();
        let mut known = std::collections::HashSet::new();
        let duplicate = public
            .units
            .iter()
            .filter_map(|u| (!known.insert(u.id.as_str())).then_some(u.id.as_str()))
            .collect::<std::collections::HashSet<_>>();
        for i in 0..n {
            let range = units[i]
                .as_ref()
                .map(|u| queries.attributes(public, u, catalog).range);
            let occupied = std::cell::OnceCell::new();
            let empty = std::cell::OnceCell::new();
            for j in 0..columns {
                let row =
                    &mut relations[(i * columns + j) * channels..(i * columns + j + 1) * channels];
                if !board_only {
                    row[6] = u8::from(
                        raw[entities[i]][2] != 0. && raw[entities[i]][2] == raw[entities[j]][2],
                    ) as f32;
                }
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
                    if let (Some(unit), Some(range)) = (&units[i], range) {
                        row[3] = (range / 100.) as f32;
                        if !board_only && i != j && distance <= range {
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
                            if !public.pending.is_empty()
                                || public.phase != "play"
                                || public
                                    .unit(&unit.id)
                                    .is_none_or(|v| v.owner != state.viewer)
                            {
                                continue;
                            }
                            let mut command = Command::new("attack");
                            command.unit_id = Some(std::rc::Rc::from(unit.id.as_str()));
                            command.target_id = Some(std::rc::Rc::from(to.id.as_str()));
                            row[7] = u8::from(options_available(
                                public,
                                &command,
                                catalog,
                                &mut queries,
                            )?) as f32;
                        }
                    }
                }
            }
        }
        drop(geometry_scope);
        let bundle = Bundle {
            states: entities.iter().flat_map(|i| raw[*i]).collect(),
            records: records.into(),
            owners: owners.into(),
            relations: relations.into(),
            relation_shape: [columns, channels],
        };
        Ok((
            Self {
                indices,
                raw,
                mapping,
            },
            bundle,
        ))
    }
    pub fn options(
        &self,
        catalog: &Catalog,
        commands: &[Command],
        stage: usize,
        focus: &str,
    ) -> Result<Vec<f32>, String> {
        let _scope = timing::scope(Phase::OptionEncoding);
        let width = commands
            .iter()
            .map(|c| {
                if c.death_id
                    .as_ref()
                    .is_some_and(|id| self.indices.contains_key(id))
                {
                    OPTION_WIDTH
                } else {
                    c.path
                        .as_ref()
                        .filter(|p| !p.is_empty())
                        .map_or(48, |p| (64 + 2 * p.len().min(256)).next_multiple_of(8))
                }
            })
            .max()
            .unwrap_or(48);
        let mut result = command_rows(catalog, commands, &self.indices, width)?;
        for (command, row) in commands.iter().zip(result.chunks_exact_mut(width)) {
            for cell in &mut row[1..=5] {
                *cell = self.mapping[*cell as usize] as f32;
            }
            row[41] = stage as f32;
            let selected = match focus {
                "source" => command.unit_id.as_deref().or(command.card_id.as_deref()),
                "material" => command
                    .material_ids
                    .as_ref()
                    .and_then(|v| v.last())
                    .map(String::as_str),
                "sacrificeIds" => command
                    .sacrifice_ids
                    .as_ref()
                    .and_then(|v| v.last())
                    .map(String::as_str),
                "secondId" => command.second_id.as_deref(),
                _ => command.target_id.as_deref(),
            };
            row[42] = selected
                .and_then(|id| self.indices.get(id))
                .map_or(0., |id| self.mapping[*id] as f32);
            // 被压入实体记录池的死亡对象仍在参数评分时提供完整描述。
            if let Some(id) = command
                .death_id
                .as_ref()
                .and_then(|id| self.indices.get(id))
            {
                row[ACTION_WIDTH..].copy_from_slice(&self.raw[*id]);
            }
        }
        Ok(result)
    }
}
fn options_available(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    queries: &mut crate::inspection::Queries,
) -> Result<bool, String> {
    Ok(crate::options::inspect(s, crate::runtime::viewer(s), c, catalog, queries)? != "invalid")
}
