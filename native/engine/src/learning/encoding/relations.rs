//! 从公开实体和附属记录构建有向关系。动作编码复用每个来源的攻击值。
use super::{RELATION_WIDTH, Row, Rows};
use crate::{
    learning::timing::{self, Phase},
    model::{Catalog, Point, State, Winner},
};
use rustc_hash::FxHashSet as HashSet;
use std::{collections::BTreeMap, sync::OnceLock};

pub(crate) const GEOMETRY: usize = 8;
pub(crate) const LINKS: usize = RELATION_WIDTH - GEOMETRY;
type Directed = BTreeMap<usize, [f32; LINKS]>;

/// 直接按几何与稀疏引用构建。仅存档样本、开发差分与环境导出需要连续的原始 FP32。
#[derive(Default)]
pub struct Relations {
    geometry: Vec<[f32; GEOMETRY]>,
    links: Directed,
    dense: OnceLock<Vec<f32>>,
}

impl Relations {
    pub(crate) fn new(geometry: Vec<[f32; GEOMETRY]>, links: Directed) -> Self {
        Self {
            geometry,
            links,
            dense: OnceLock::new(),
        }
    }

    pub(crate) fn geometry(&self) -> &[[f32; GEOMETRY]] {
        &self.geometry
    }

    pub(crate) fn links(&self) -> &Directed {
        &self.links
    }

    /// 视图生命周期与原生样本共用。同一批多次获取 C 指针不会重新分配。
    pub fn dense(&self) -> &[f32] {
        self.dense.get_or_init(|| {
            let mut pairs = vec![[0.; RELATION_WIDTH]; self.geometry.len()];
            for (pair, geo) in pairs.iter_mut().zip(&self.geometry) {
                pair[..GEOMETRY].copy_from_slice(geo);
            }
            for (&index, channels) in &self.links {
                pairs[index][GEOMETRY..].copy_from_slice(channels);
            }
            pairs.into_flattened()
        })
    }
}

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
fn sparse_links_accumulate_and_only_exports_materialize_all_channels() {
    let (_, s) = crate::runtime::play_state(87);
    let mut rows = Rows::new(&s);
    rows.push([0.; super::STATE_WIDTH]);
    for id in 1..=2 {
        let mut unit = [0.; super::STATE_WIDTH];
        unit[0] = 2.;
        unit[3] = id as f32;
        rows.push(unit);
    }
    let mut link = [0.; super::STATE_WIDTH];
    link[0] = 11.;
    link[5] = 2.;
    link[9] = 1.;
    link[10] = 2.;
    rows.push(link);
    rows.push(link);
    let mut channels = Directed::new();
    write_links(&rows, &[None, Some(1), Some(2)], &mut channels);
    assert_eq!(channels.keys().copied().collect::<Vec<_>>(), [5, 7, 8]);
    let relations = Relations::new(vec![[0.25; GEOMETRY]; 9], channels);
    assert!(relations.dense.get().is_none());
    let dense = relations.dense();
    assert_eq!(dense.as_ptr(), relations.dense().as_ptr());
    for (i, pair) in dense.as_chunks::<RELATION_WIDTH>().0.iter().enumerate() {
        assert_eq!(&pair[..GEOMETRY], &[0.25; GEOMETRY]);
        let mut tail = [0.; LINKS];
        if let Some(field) = [5, 7, 8].iter().position(|&idx| idx == i) {
            tail[field] = 2.;
        }
        assert_eq!(&pair[GEOMETRY..], &tail);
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

// 同一目标的足迹、遮挡与快照归属只决定一次。手牌和全局槽只参与阵营与组别通道。
struct Column<'a> {
    target: Option<TargetRef<'a>>,
    side: f32,
    group: f32,
    span: Option<usize>,
    top: bool,
    ordinary: bool,
}

fn columns<'a>(
    public: &'a State,
    entities: &[Row],
    catalog: &Catalog,
    duplicate: &HashSet<&str>,
    can_act: bool,
) -> Vec<Column<'a>> {
    let viewer = crate::runtime::viewer(public);
    // 在场实体先于反应快照。即使两者同名，也要分别读取各自的属性。
    let mut units = public
        .units
        .iter()
        .map(|unit| (unit, true))
        .chain(public.pending.iter().map(|r| (&r.source, false)));
    let mut columns = Vec::with_capacity(entities.len());
    for row in entities {
        let target = if row[0] == 1. {
            let owner = if row[2] > 0. { viewer } else { 3 - viewer };
            Some(TargetRef {
                id: crate::geometry::base_id(owner),
                owner,
                at: crate::geometry::base_point(owner),
                size: 1.,
                unit: None,
                from_live_units: false,
            })
        } else if row[0] == 2. {
            units.next().map(|(u, from_live_units)| TargetRef {
                id: u.id.as_str(),
                owner: u.owner,
                at: u.at(),
                size: u.size,
                unit: Some(u),
                from_live_units,
            })
        } else {
            None
        };
        let top = can_act
            && target.is_some_and(|t| {
                t.unit.is_none_or(|u| {
                    crate::geometry::top_unit_target(public, u, t.at, t.owner, t.id, catalog)
                })
            });
        let ordinary = target.is_some_and(|t| match t.unit {
            None => public.unit(t.id).is_none(),
            Some(u) => {
                !duplicate.contains(t.id)
                    && !t.id.starts_with("base-")
                    && (t.from_live_units
                        || public
                            .unit(t.id)
                            .is_none_or(|v| v.at() == u.at() && v.size == u.size))
            }
        });
        columns.push(Column {
            target,
            side: row[2],
            group: row[7],
            span: target.and_then(|t| footprint_at(t.at, t.size)),
            top,
            ordinary,
        });
    }
    columns
}

fn write_links(rows: &Rows, identities: &[Option<usize>], links: &mut Directed) {
    let n = rows.states.len();
    // 把记录中的引用解析为真实实体下标。缺失的外部来源不指向全局槽。
    let resolve = |id: f32| identities.get(id as usize).copied().flatten();
    let mut link = |a: Option<usize>, b: Option<usize>, channel: usize, amount: f32| {
        if let (Some(i), Some(j)) = (a, b) {
            links.entry(i * n + j).or_default()[channel - GEOMETRY] += amount;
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
}

pub(super) fn encode(
    rows: &Rows,
    state: &crate::runtime::PublicPosition,
    catalog: &Catalog,
    queries: &mut crate::inspection::Queries,
) -> (Relations, Vec<f64>) {
    let public = state.position();
    let entities = &rows.states;
    let max_ident = entities.iter().map(|r| r[3] as usize).max().unwrap_or(0);
    // 引用号从 1 开始，0 不绑定实体。
    let mut identities = vec![None; max_ident + 1];
    for (i, r) in entities.iter().enumerate() {
        // 跨实体引用优先指向在场实体；同 ID 的反应快照各有自己的附属记录。
        let id = r[3] as usize;
        if id > 0 && identities[id].is_none() {
            identities[id] = Some(i);
        }
    }
    let _scope = timing::scope(Phase::Geometry);
    let n = entities.len();
    let mut geometry = vec![[0.; GEOMETRY]; n * n];
    let mut links = Directed::new();
    write_links(rows, &identities, &mut links);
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
    let columns = columns(public, entities, catalog, &duplicate, can_act);
    let blocked_by_owner = crate::geometry::PointAttackQuery::blocked_by_owner(public);
    let distances = &*DISTANCE;
    let mut attacks = Vec::with_capacity(n);
    for (i, (source, line)) in columns.iter().zip(geometry.chunks_exact_mut(n)).enumerate() {
        let unit_i = source.target.and_then(|t| t.unit);
        let attributes = unit_i.map(|u| queries.attributes(public, u, catalog));
        attacks.push(attributes.as_ref().map_or(0., |a| a.attack));
        let ready = can_act
            && unit_i.zip(attributes.as_ref()).is_some_and(|(u, stats)| {
                u.owner == state.viewer
                    && u.side() == public.active
                    && crate::combat::attacks_left(stats)
                    && crate::combat::cannon_ready(u, catalog)
            });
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
        for (j, (dest, row)) in columns.iter().zip(line).enumerate() {
            row[6] = f32::from(source.side != 0. && source.side == dest.side);
            if i != j && source.group > 0. && source.group == dest.group {
                links.entry(i * n + j).or_default()[14 - GEOMETRY] = 1.;
            }
            let (Some(from), Some(to)) = (source.target, dest.target) else {
                continue;
            };
            row[0] = ((to.at.x - from.at.x) / 9.) as f32;
            row[1] = ((to.at.y - from.at.y) / 13.) as f32;
            let distance = if let (Some(a), Some(b)) = (source.span, dest.span) {
                f64::from(distances[a][b])
            } else {
                from.footprint_iter()
                    .flat_map(|a| {
                        to.footprint_iter()
                            .map(move |b| crate::geometry::distance(a, b))
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            row[2] = (distance / 22.) as f32;
            let (Some(unit), Some(stats)) = (unit_i, &attributes) else {
                continue;
            };
            let range = stats.range;
            row[3] = (range / 100.) as f32;
            let in_range = i != j && distance <= range;
            if !in_range {
                continue;
            }
            // 同名反应快照可能站位不同。基地仅对来自实际在场单位的查询复用可达位。
            let is_ordinary = dest.ordinary && (to.unit.is_some() || from.from_live_units);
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
                            crate::geometry::PointAttackQuery::for_source(public, unit, range, true)
                        });
                        to.reached_by(field, unit)
                    } else {
                        let target = to_owned.get_or_insert_with(|| to.to_target());
                        crate::geometry::attack_path(public, unit, target, range, None, true)
                            .is_some()
                    },
            ) as f32;
            if ready {
                let ally = to.unit.map_or(to.owner, |v| v.side()) == unit.owner;
                let healing = stats.attack < 0.0 || (ally && healing_unit);
                if (to.unit.is_none() && (healing || ally))
                    || (ally
                        && !healing
                        && to
                            .unit
                            .is_some_and(|v| !catalog.traits.friendly(unit, v, catalog)))
                    || (to.id == unit.id && !healing)
                    || !(dest.top
                        || (to.id == unit.id && healing)
                        || (piercing_i
                            && to
                                .unit
                                .is_some_and(|v| catalog.by_kind(&v.kind).landmark.is_some())))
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
                            (p.x == q.x || p.y == q.y) && crate::geometry::distance(p, q) <= range
                        })
                    })
                } else {
                    reachable
                };
                row[7] = u8::from(legal) as f32;
            }
        }
    }
    (Relations::new(geometry, links), attacks)
}
