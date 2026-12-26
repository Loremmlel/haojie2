use crate::model::{Catalog, Point, State, Unit};
use rustc_hash::FxHashMap as HashMap;

pub fn inside(p: Point) -> bool {
    p.x.fract() == 0.0
        && p.y.fract() == 0.0
        && (1.0..=9.0).contains(&p.x)
        && (1.0..=13.0).contains(&p.y)
}
pub fn distance(a: Point, b: Point) -> f64 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}
pub fn cells(u: &Unit, at: Point) -> Vec<Point> {
    cell_iter(u, at).collect()
}
/// 与 TS 数值逐格判定同序；只读遍历不需要创建拥有型坐标列表。
pub fn cell_iter(u: &Unit, at: Point) -> impl Iterator<Item = Point> + Clone + use<> {
    square_cells(u.size as usize, at)
}
pub(crate) fn square_cells(size: usize, at: Point) -> impl Iterator<Item = Point> + Clone {
    (0..size).flat_map(move |y| {
        (0..size).map(move |x| Point {
            x: at.x + x as f64,
            y: at.y + y as f64,
        })
    })
}
pub fn adjacent(a: &Unit, b: &Unit) -> bool {
    cell_iter(a, a.at()).any(|p| cell_iter(b, b.at()).any(|q| distance(p, q) == 1.0))
}
pub fn covers(u: &Unit, p: Point) -> bool {
    let dx = p.x - u.x;
    let dy = p.y - u.y;
    dx.fract() == 0.0 && dy.fract() == 0.0 && dx >= 0.0 && dy >= 0.0 && dx < u.size && dy < u.size
}
pub fn ring(u: &Unit, points: &[Point]) -> bool {
    let own = cells(u, u.at());
    own.iter().any(|a| {
        points
            .iter()
            .any(|b| (a.x - b.x).abs().max((a.y - b.y).abs()) == 1.0)
    }) && !own.iter().any(|a| points.contains(a))
}
pub fn square(u: &Unit, p: Point) -> bool {
    inside(p) && (p.x - u.x).abs() <= 5.0 && (p.y - u.y).abs() <= 5.0
}
pub fn point_target(p: Point) -> Target {
    Target {
        id: String::new(),
        owner: 0,
        at: p,
        unit: None,
    }
}
pub fn valid_attack_route(u: &Unit, path: &[Point], limit: f64) -> bool {
    if path.is_empty()
        || path.len() as f64 > (limit + 1.0).min(117.0)
        || path.iter().any(|p| !inside(*p))
        || !covers(u, path[0])
    {
        return false;
    }
    for i in 1..path.len() {
        if path[..i].contains(&path[i])
            || distance(path[i - 1], path[i]) != 1.0
            || covers(u, path[i])
            || (i < path.len() - 1 && path[i] == base_point(3 - u.owner))
        {
            return false;
        }
    }
    true
}
pub fn piercing_targets(
    s: &State,
    u: &Unit,
    path: &[Point],
    catalog: &Catalog,
) -> Vec<(Target, Vec<Point>)> {
    let available: Vec<_> = targets(s)
        .into_iter()
        .filter(|t| {
            t.id != u.id
                && t.unit.as_ref().map(Unit::side).unwrap_or(t.owner) != u.owner
                && (top_target(s, t, catalog)
                    || t.unit
                        .as_ref()
                        .is_some_and(|v| catalog.by_kind(&v.kind).landmark.is_some()))
        })
        .collect();
    let mut hits: Vec<(Target, Vec<Point>)> = vec![];
    for i in 1..path.len() {
        for t in &available {
            if !hits.iter().any(|(v, _)| v.id == t.id) && t.footprint().contains(&path[i]) {
                hits.push((t.clone(), path[..=i].to_vec()));
            }
        }
    }
    hits
}

pub struct Target {
    pub id: String,
    pub owner: usize,
    pub at: Point,
    pub unit: Option<Unit>,
}
impl Clone for Target {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            owner: self.owner,
            at: self.at,
            unit: self.unit.as_ref().map(Unit::fork),
        }
    }
}
impl Target {
    pub(crate) fn base(owner: usize) -> Self {
        Self {
            id: base_id(owner).into(),
            owner,
            at: base_point(owner),
            unit: None,
        }
    }

    pub fn from(u: &Unit) -> Self {
        Self {
            id: u.id.clone(),
            owner: u.owner,
            at: u.at(),
            unit: Some(u.fork()),
        }
    }
    pub fn footprint(&self) -> Vec<Point> {
        self.footprint_iter().collect()
    }
    pub(crate) fn footprint_iter(&self) -> impl Iterator<Item = Point> + Clone + use<> {
        self.unit
            .as_ref()
            .map(|u| square_cells(u.size as usize, u.at()))
            .unwrap_or_else(|| square_cells(1, self.at))
    }
    pub fn actor(&self) -> serde_json::Value {
        let mut actor = serde_json::json!({"id":self.id,"owner":self.owner,"x":self.at.x,"y":self.at.y,"size":self.unit.as_ref().map(|u|u.size).unwrap_or(1.0)});
        if let Some(u) = &self.unit {
            actor["kind"] = serde_json::json!(u.kind);
        }
        actor
    }
}
pub fn targets(s: &State) -> Vec<Target> {
    s.pieces()
        .map(Target::from)
        .chain((1..=2).map(Target::base))
        .collect()
}
/// 先按占格过滤，再为命中者保留快照。顺序与 targets 一致，重叠单位各自计入。
pub(crate) fn area_targets(
    s: &State,
    owner: usize,
    hit: impl Fn(Point) -> bool + Copy,
) -> impl Iterator<Item = Target> {
    let units = s
        .pieces()
        .filter(move |u| u.side() != owner && cell_iter(u, u.at()).any(hit))
        .map(Target::from);
    let bases = (1..=2)
        .filter(move |&side| side != owner && hit(base_point(side)))
        .map(Target::base);
    units.chain(bases)
}

/// 当前目标持有只读 Rc 句柄；写入自动分离，规则需要冻结的死亡/反击快照仍由规则入口创建。
/// 保持普通棋子、地标、基地的查找顺序。
pub fn find_target(s: &State, id: &str) -> Option<Target> {
    if let Some(unit) = s.unit(id) {
        return Some(Target::from(unit));
    }
    let owner = match id {
        "base-1" => 1,
        "base-2" => 2,
        _ => return None,
    };
    Some(Target::base(owner))
}
pub(crate) fn base_id(owner: usize) -> &'static str {
    match owner {
        1 => "base-1",
        2 => "base-2",
        _ => "",
    }
}
pub fn base_point(owner: usize) -> Point {
    Point {
        x: 5.0,
        y: if owner == 1 { 1.0 } else { 13.0 },
    }
}
pub fn frontal(path: &[Point], owner: usize) -> bool {
    path.len() >= 2
        && if owner == 1 {
            path[path.len() - 1].y < path[path.len() - 2].y
        } else {
            path[path.len() - 1].y > path[path.len() - 2].y
        }
}
pub fn direction_sensitive(u: &Unit, t: &Target) -> bool {
    (!u.piercing() || u.weapon("u28"))
        && (u.piercing()
            || (u.has("u20") && !u.silenced)
            || t.unit.as_ref().is_some_and(|v| v.has("24") && !v.silenced))
}
pub(crate) fn top_unit_target(
    s: &State,
    u: &Unit,
    at: Point,
    owner: usize,
    id: &str,
    catalog: &Catalog,
) -> bool {
    let over = if inside(at) && s.units.len() < u16::MAX as usize {
        let idx = s.units.placement().0.top[index(at)];
        (idx != u16::MAX).then(|| &s.units[idx as usize])
    } else {
        s.units.iter().find(|v| covers(v, at))
    };
    if catalog.by_kind(&u.kind).landmark.is_some() {
        over.is_none_or(|v| v.side() != owner)
    } else {
        over.is_some_and(|v| v.id == id)
    }
}
pub fn top_target(s: &State, t: &Target, catalog: &Catalog) -> bool {
    let Some(u) = &t.unit else {
        return true;
    };
    top_unit_target(s, u, t.at, t.owner, &t.id, catalog)
}
fn index(p: Point) -> usize {
    (p.y as usize - 1) * 9 + p.x as usize - 1
}

/// 完全沿用 TS 最短路径/方向候选顺序；正面优先只影响普通攻击的路径选择。
pub fn attack_path(
    s: &State,
    u: &Unit,
    t: &Target,
    limit: f64,
    wanted: Option<&str>,
    pierce: bool,
) -> Option<Vec<Point>> {
    attack_search(s, u, t, limit, pierce, wanted, false, None).0
}

/// 同一来源的纯落点共用一次广搜；敌方占位可作终点，敌方基地仍封锁。
pub struct PointAttackQuery {
    reached: Bitboard,
    enemy_base: bool,
}
impl PointAttackQuery {
    pub fn new(s: &State, u: &Unit, limit: f64) -> Self {
        Self::for_source(s, u, limit, false)
    }
    pub fn for_source(s: &State, u: &Unit, limit: f64, pierce: bool) -> Self {
        let mut blocked = Bitboard::default();
        if !pierce {
            for v in s.pieces() {
                if v.id != u.id && v.side() != u.owner {
                    blocked.0 |= Bitboard::footprint(v, v.at()).0;
                }
            }
        }
        Self::from_blocked(blocked, u, limit)
    }
    /// 只给无重名、归属与阵营一致且不穿透的攻击者复用。
    pub(crate) fn blocked_by_owner(s: &State) -> [Bitboard; 3] {
        let mut blocked = [Bitboard::default(); 3];
        for piece in s.pieces() {
            let side = piece.side();
            let cells = Bitboard::footprint(piece, piece.at());
            if side != 1 {
                blocked[1].0 |= cells.0;
            }
            if side != 2 {
                blocked[2].0 |= cells.0;
            }
        }
        blocked
    }
    pub(crate) fn from_blocked(blocked: Bitboard, u: &Unit, limit: f64) -> Self {
        let enemy_base = 1u128 << index(base_point(3 - u.owner));
        let mut reached = Bitboard::footprint(u, u.at());
        let mut hits_base = reached.0 & enemy_base != 0;
        let mut frontier = reached;
        let mut depth = 0;
        // 这里只查询是否可达，同层四邻一起扩展。需要路径和方向的接口继续使用有序队列。
        while frontier.0 != 0 {
            if f64::from(depth) >= limit {
                break;
            }
            let adjacent = frontier.neighbors().0;
            hits_base |= adjacent & enemy_base != 0;
            let next = adjacent & !reached.0 & !enemy_base;
            reached.0 |= next;
            frontier = Bitboard(next & !blocked.0);
            depth += 1;
        }
        Self {
            reached,
            enemy_base: hits_base,
        }
    }
    pub fn has(&self, to: Point) -> bool {
        inside(to) && self.reached.0 & (1u128 << index(to)) != 0
    }
    /// 敌方基地只在它自己是目标时可以抵达，不能作为穿行格或普通点目标。
    pub(crate) fn reaches_enemy_base(&self) -> bool {
        self.enemy_base
    }
}

/// 与逐格广搜的停止条件一致，分数射程按最后可达的整步计算。
pub(crate) fn within_attack_distance(
    u: &Unit,
    mut ends: impl Iterator<Item = Point>,
    limit: f64,
) -> bool {
    let steps = limit.ceil().max(0.);
    ends.any(|to| cell_iter(u, u.at()).any(|from| distance(from, to) <= steps))
}

fn base(p: Point) -> bool {
    p.x == 5.0 && (p.y == 1.0 || p.y == 13.0)
}
fn near(a: Point, b: Point) -> bool {
    (a.x - b.x).abs().max((a.y - b.y).abs()) <= 1.0
}
pub fn neighbors(p: Point) -> impl Iterator<Item = Point> {
    [
        Point {
            x: p.x,
            y: p.y + 1.0,
        },
        Point {
            x: p.x,
            y: p.y - 1.0,
        },
        Point {
            x: p.x + 1.0,
            y: p.y,
        },
        Point {
            x: p.x - 1.0,
            y: p.y,
        },
    ]
    .into_iter()
    .filter(|p| inside(*p))
}
pub fn all_cells() -> impl DoubleEndedIterator<Item = Point> {
    (1..=13).flat_map(|y| {
        (1..=9).map(move |x| Point {
            x: x as f64,
            y: y as f64,
        })
    })
}
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct AttackRoute {
    pub direction: &'static str,
    pub path: Vec<Point>,
}
fn attack_route_paths(
    s: &State,
    u: &Unit,
    t: &Target,
    limit: f64,
    pierce: bool,
) -> Vec<AttackRoute> {
    attack_search(s, u, t, limit, pierce, None, true, None).1
}

#[cfg(test)]
mod attack_query_tests {
    use super::*;

    #[test]
    fn bitboard_neighbors_match_ordered_grid_at_every_edge() {
        for cell in 0..117 {
            let mask = (0..4)
                .filter_map(|dir| neighbor_cell(cell, dir))
                .fold(0u128, |bits, index| bits | (1 << index));
            assert_eq!(Bitboard(1 << cell).neighbors().0, mask, "格 {cell}");
        }
    }

    #[test]
    fn point_field_matches_paths_for_both_sides_sizes_blockers_and_fractional_range() {
        let catalog = crate::catalog::embedded().unwrap();
        for owner in [1, 2] {
            for size in [1, 2] {
                let mut state = crate::runtime::create(73127, false, &catalog).unwrap();
                let source = crate::resolution::template(
                    &state,
                    if size == 1 { "26" } else { "5" },
                    owner,
                    Point { x: 3.0, y: 4.0 },
                    "source",
                    &catalog,
                );
                state.units = vec![source.clone()].into();
                for (kind, side, at, id) in [
                    ("wall", 3 - owner, Point { x: 5.0, y: 5.0 }, "wall"),
                    ("5", 3 - owner, Point { x: 6.0, y: 6.0 }, "giant"),
                    ("u25", owner, Point { x: 5.0, y: 7.0 }, "clone-a"),
                    ("u25", owner, Point { x: 5.0, y: 7.0 }, "clone-b"),
                ] {
                    let unit = crate::resolution::template(&state, kind, side, at, id, &catalog);
                    state.units.push(unit);
                }
                state.landmarks = Some(vec![crate::resolution::template(
                    &state,
                    "s1",
                    3 - owner,
                    Point { x: 5.0, y: 6.0 },
                    "landmark",
                    &catalog,
                )]);
                let before = serde_json::to_value(&state).unwrap();
                let blocks = PointAttackQuery::blocked_by_owner(&state);
                for limit in [-1.0, 0.0, 0.5, 1.5, 3.0, 5.5, 20.0] {
                    let query = PointAttackQuery::new(&state, &source, limit);
                    let shared = PointAttackQuery::from_blocked(blocks[owner], &source, limit);
                    let pierce = PointAttackQuery::for_source(&state, &source, limit, true);
                    let base = find_target(&state, base_id(3 - owner)).unwrap();
                    for (field, piercing) in [(&query, false), (&shared, false), (&pierce, true)] {
                        assert_eq!(
                            field.reaches_enemy_base(),
                            attack_path(&state, &source, &base, limit, None, piercing).is_some()
                        );
                        assert!(!field.has(base.at));
                    }
                    for at in
                        all_cells().chain([Point { x: 0.0, y: 1.0 }, Point { x: 1.5, y: 2.0 }])
                    {
                        assert_eq!(
                            query.has(at),
                            attack_path(&state, &source, &point_target(at), limit, None, false)
                                .is_some(),
                            "{owner}:{size}:{limit}:{at:?}"
                        );
                        assert_eq!(shared.has(at), query.has(at));
                        assert_eq!(
                            pierce.has(at),
                            attack_path(&state, &source, &point_target(at), limit, None, true)
                                .is_some(),
                            "穿透 {owner}:{size}:{limit}:{at:?}"
                        );
                    }
                }
                assert_eq!(serde_json::to_value(&state).unwrap(), before);
            }
        }
    }

    #[test]
    fn shared_routes_preserve_auto_front_overlap_piercing_and_owned_results() {
        let catalog = crate::catalog::embedded().unwrap();
        for owner in [1, 2] {
            for overlap in [false, true] {
                let mut state = crate::runtime::create(73127, false, &catalog).unwrap();
                let mut source = crate::resolution::template(
                    &state,
                    "26",
                    owner,
                    Point {
                        x: 4.0,
                        y: if owner == 1 { 4.0 } else { 8.0 },
                    },
                    "source",
                    &catalog,
                );
                let mut victim = crate::resolution::template(
                    &state,
                    "24",
                    3 - owner,
                    Point { x: 4.0, y: 6.0 },
                    "victim",
                    &catalog,
                );
                if overlap {
                    source.size = 2.0;
                    victim.x = source.x + 1.0;
                    victim.y = source.y;
                }
                state.units = vec![
                    source.clone(),
                    victim.clone(),
                    crate::resolution::template(
                        &state,
                        "wall",
                        3 - owner,
                        Point { x: 5.0, y: 7.0 },
                        "blocker",
                        &catalog,
                    ),
                ]
                .into();
                for (kind, side, at, id) in [
                    ("u25", 3 - owner, victim.at(), "stacked"),
                    ("5", 3 - owner, Point { x: 6.0, y: 6.0 }, "giant"),
                    ("u25", owner, Point { x: 6.0, y: 6.0 }, "friend"),
                    ("grave", owner, Point { x: 3.0, y: 6.0 }, "neutral"),
                    ("26", 3 - owner, base_point(3 - owner), "base-overlay"),
                ] {
                    let unit = crate::resolution::template(&state, kind, side, at, id, &catalog);
                    state.units.push(unit);
                }
                state.landmarks = Some(vec![crate::resolution::template(
                    &state,
                    "s1",
                    3 - owner,
                    victim.at(),
                    "landmark",
                    &catalog,
                )]);
                let mut query = AttackQuery::default();
                for target in targets(&state) {
                    for pierce in [true, false] {
                        let mut verified_owned = false;
                        for limit in [0.0, 1.5, 5.0, 20.0] {
                            let expected =
                                attack_route_paths(&state, &source, &target, limit, pierce);
                            let directions: Vec<_> =
                                expected.iter().map(|route| route.direction).collect();
                            assert_eq!(
                                query.directions(&state, &source, &target, limit, pierce),
                                directions
                            );
                            assert_eq!(
                                query.routes(&state, &source, &target, limit, pierce),
                                expected
                            );
                            for direction in
                                [None, Some("down"), Some("up"), Some("right"), Some("left")]
                            {
                                let expected =
                                    attack_path(&state, &source, &target, limit, direction, pierce);
                                assert_eq!(
                                    query.path(&state, &source, &target, limit, direction, pierce),
                                    expected
                                );
                                let mut projected = source.clone();
                                projected.mode = "attack".into();
                                projected.shots = 0.0;
                                assert_eq!(
                                    query.path(
                                        &state, &projected, &target, limit, direction, pierce
                                    ),
                                    expected
                                );
                            }
                            if !verified_owned && !expected.is_empty() {
                                verified_owned = true;
                                if let Some(mut path) =
                                    query.path(&state, &source, &target, limit, None, pierce)
                                    && let Some(point) = path.first_mut()
                                {
                                    point.x = -1.0;
                                }
                                assert_eq!(
                                    query.path(&state, &source, &target, limit, None, pierce),
                                    attack_path(&state, &source, &target, limit, None, pierce)
                                );
                                let mut changed =
                                    query.routes(&state, &source, &target, limit, pierce);
                                if let Some(route) = changed.first_mut() {
                                    route.path[0].x = -1.0;
                                    route.direction = if route.direction == "left" {
                                        "right"
                                    } else {
                                        "left"
                                    };
                                }
                                assert_eq!(
                                    query.routes(&state, &source, &target, limit, pierce),
                                    expected
                                );
                                let mut changed =
                                    query.directions(&state, &source, &target, limit, pierce);
                                changed.reverse();
                                changed.push("up");
                                assert_eq!(
                                    query.directions(&state, &source, &target, limit, pierce),
                                    directions
                                );
                            }
                        }
                    }
                }
                let mut moved = source.clone();
                moved.x = 1.0;
                moved.y = 2.0;
                let target = Target::from(&victim);
                assert_eq!(
                    query.path(&state, &moved, &target, 7.0, None, false),
                    attack_path(&state, &moved, &target, 7.0, None, false)
                );
                assert_eq!(
                    query.directions(&state, &moved, &target, 7.0, false),
                    attack_route_paths(&state, &moved, &target, 7.0, false)
                        .iter()
                        .map(|route| route.direction)
                        .collect::<Vec<_>>()
                );
                let mut projected = victim.clone();
                projected.x = 1.0;
                projected.y = 3.0;
                let projected = Target::from(&projected);
                assert_eq!(
                    query.directions(&state, &source, &projected, 7.0, false),
                    attack_route_paths(&state, &source, &projected, 7.0, false)
                        .iter()
                        .map(|route| route.direction)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn base_id_collision_keeps_the_original_whole_entity_exclusion() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut state = crate::runtime::create(73127, false, &catalog).unwrap();
        let source = crate::resolution::template(
            &state,
            "26",
            1,
            Point { x: 5.0, y: 10.0 },
            "source",
            &catalog,
        );
        let blocker = crate::resolution::template(
            &state,
            "26",
            2,
            Point { x: 5.0, y: 11.0 },
            "base-2",
            &catalog,
        );
        state.units = vec![source.clone(), blocker.clone()].into();
        let base = targets(&state)
            .into_iter()
            .find(|target| target.id == "base-2" && target.unit.is_none())
            .unwrap();
        let mut query = AttackQuery::default();
        let expected = attack_path(&state, &source, &base, 4.0, None, false);
        assert!(expected.as_ref().unwrap().contains(&blocker.at()));
        assert_eq!(
            query.path(&state, &source, &base, 4.0, None, false),
            expected
        );
        assert_eq!(
            query.routes(&state, &source, &base, 4.0, false),
            attack_route_paths(&state, &source, &base, 4.0, false)
        );
        for target in [base, Target::from(&blocker)] {
            assert_eq!(
                query.directions(&state, &source, &target, 4.0, false),
                attack_route_paths(&state, &source, &target, 4.0, false)
                    .iter()
                    .map(|route| route.direction)
                    .collect::<Vec<_>>()
            );
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum AttackTarget {
    Unit(crate::entities::EntityHandle),
    Base(usize),
}
#[derive(Default)]
struct AttackPaths {
    routes: Option<Vec<AttackRoute>>,
    auto: Option<Option<Vec<Point>>>,
}
type AttackKey = (crate::entities::EntityHandle, AttackTarget, u64, bool);
/// 对应 TS createAttackQuery；只服务同一不可变局面，允许仅修改操作预算的攻击者投影。
/// 方向共享完整路径，自动选路保留原正面优先与重叠规则；返回值拥有独立路径。
#[derive(Default)]
pub struct AttackQuery {
    paths: HashMap<AttackKey, AttackPaths>,
    blockers: HashMap<crate::entities::EntityHandle, std::cell::OnceCell<[bool; 117]>>,
}
impl AttackQuery {
    fn entry(
        &mut self,
        s: &State,
        u: &Unit,
        t: &Target,
        limit: f64,
        pierce: bool,
    ) -> Option<(&mut AttackPaths, &std::cell::OnceCell<[bool; 117]>)> {
        let source = s.entities.handle(s, &u.id)?;
        let original = s.entity(source)?;
        if original.owner != u.owner
            || original.x != u.x
            || original.y != u.y
            || original.size != u.size
        {
            return None;
        }
        let target = if let Some(unit) = &t.unit {
            let target = s.entities.handle(s, &t.id)?;
            let original = s.entity(target)?;
            if !std::ptr::eq::<crate::model::UnitData>(&**original, &**unit)
                || t.owner != unit.owner
            {
                return None;
            }
            AttackTarget::Unit(target)
        } else {
            let expected = base_id(t.owner);
            if expected.is_empty()
                || t.id != expected
                || t.at != base_point(t.owner)
                || s.entities.handle(s, &t.id).is_some()
            {
                return None;
            }
            AttackTarget::Base(t.owner)
        };
        let range = if limit == 0.0 {
            0
        } else if limit.is_nan() {
            f64::NAN.to_bits()
        } else {
            limit.to_bits()
        };
        Some((
            self.paths
                .entry((source, target, range, pierce))
                .or_default(),
            self.blockers.entry(source).or_default(),
        ))
    }
    pub fn directions(
        &mut self,
        s: &State,
        u: &Unit,
        t: &Target,
        limit: f64,
        pierce: bool,
    ) -> Vec<&'static str> {
        let Some((paths, blockers)) = self.entry(s, u, t, limit, pierce) else {
            return attack_route_paths(s, u, t, limit, pierce)
                .into_iter()
                .map(|route| route.direction)
                .collect();
        };
        paths
            .routes
            .get_or_insert_with(|| {
                attack_search(s, u, t, limit, pierce, None, true, Some(blockers)).1
            })
            .iter()
            .map(|route| route.direction)
            .collect()
    }
    pub fn routes(
        &mut self,
        s: &State,
        u: &Unit,
        t: &Target,
        limit: f64,
        pierce: bool,
    ) -> Vec<AttackRoute> {
        let Some((paths, blockers)) = self.entry(s, u, t, limit, pierce) else {
            return attack_route_paths(s, u, t, limit, pierce);
        };
        paths
            .routes
            .get_or_insert_with(|| {
                attack_search(s, u, t, limit, pierce, None, true, Some(blockers)).1
            })
            .clone()
    }
    pub fn path(
        &mut self,
        s: &State,
        u: &Unit,
        t: &Target,
        limit: f64,
        wanted: Option<&str>,
        pierce: bool,
    ) -> Option<Vec<Point>> {
        let Some((paths, blockers)) = self.entry(s, u, t, limit, pierce) else {
            return attack_path(s, u, t, limit, wanted, pierce);
        };
        if let Some(direction) = wanted {
            return paths
                .routes
                .get_or_insert_with(|| {
                    attack_search(s, u, t, limit, pierce, None, true, Some(blockers)).1
                })
                .iter()
                .find(|route| route.direction == direction)
                .map(|route| route.path.clone());
        }
        paths
            .auto
            .get_or_insert_with(|| {
                attack_search(s, u, t, limit, pierce, None, false, Some(blockers)).0
            })
            .clone()
    }
}
/// 与 TS attackSearch 相同的数字前驱广搜；路径仅在确定结果时展开。
#[allow(clippy::too_many_arguments)]
fn attack_search(
    s: &State,
    u: &Unit,
    t: &Target,
    limit: f64,
    pierce: bool,
    wanted: Option<&str>,
    all_routes: bool,
    source: Option<&std::cell::OnceCell<[bool; 117]>>,
) -> (Option<Vec<Point>>, Vec<AttackRoute>) {
    let ends = t.footprint_iter();
    let starts = cell_iter(u, u.at());
    if !within_attack_distance(u, ends.clone(), limit) {
        return (None, vec![]);
    }
    let mut end = [false; 117];
    let mut blocked = [false; 117];
    for p in ends.clone() {
        if inside(p) {
            end[index(p)] = true;
        }
    }
    if let Some(source) = source {
        if !pierce {
            // 来源阻挡场不含目标例外；复制后仍按原顺序清目标格和封锁基地。
            blocked = *source.get_or_init(|| {
                let mut blocked = [false; 117];
                for v in s.pieces() {
                    if v.id != u.id && v.side() != u.owner {
                        for p in cell_iter(v, v.at()) {
                            blocked[index(p)] = true;
                        }
                    }
                }
                blocked
            });
        }
    } else {
        for v in s.pieces() {
            if !pierce && v.id != u.id && v.id != t.id && v.side() != u.owner {
                for p in cell_iter(v, v.at()) {
                    blocked[index(p)] = true;
                }
            }
        }
    }
    for p in ends {
        if inside(p) {
            blocked[index(p)] = false;
        }
    }
    if t.id != base_id(3 - u.owner) {
        blocked[index(base_point(3 - u.owner))] = true;
    }
    let directional = all_routes || wanted.is_some();
    let mut parent = [-1_i16; 117];
    let mut depth = [0_u8; 117];
    let mut queue = [0_usize; 117];
    let mut tail = 0;
    for p in starts {
        let cell = index(p);
        if directional && end[cell] {
            continue;
        }
        parent[cell] = cell as i16;
        queue[tail] = cell;
        tail += 1;
    }
    let mut best = None;
    let mut routes = vec![];
    let mut directions = 0_u8;
    let mut fallback_depth = usize::MAX;
    let mut head = 0;
    while head < tail {
        let cell = queue[head];
        head += 1;
        let n = depth[cell] as usize;
        if !directional && end[cell] {
            return (Some(grid_path(&parent, cell, None)), routes);
        }
        if n as f64 >= limit || (!directional && n >= fallback_depth) {
            continue;
        }
        for dir in 0..4 {
            let Some(next) = neighbor_cell(cell, dir) else {
                continue;
            };
            if blocked[next] {
                continue;
            }
            if end[next] {
                if directional {
                    if directions & (1 << dir) == 0 {
                        directions |= 1 << dir;
                        let direction = ["down", "up", "right", "left"][dir];
                        if wanted == Some(direction) {
                            return (Some(grid_path(&parent, cell, Some(next))), routes);
                        }
                        routes.push(AttackRoute {
                            direction,
                            path: if all_routes {
                                grid_path(&parent, cell, Some(next))
                            } else {
                                vec![]
                            },
                        });
                        if directions == 15 {
                            return (best, routes);
                        }
                    }
                } else {
                    if best.is_none() {
                        best = Some(grid_path(&parent, cell, Some(next)));
                        fallback_depth = n + 1;
                    }
                    if t.unit.as_ref().is_none_or(|v| {
                        !v.has("24") || v.silenced || if t.owner == 1 { dir == 1 } else { dir == 0 }
                    }) {
                        return (Some(grid_path(&parent, cell, Some(next))), routes);
                    }
                }
            } else if parent[next] == -1 {
                parent[next] = cell as i16;
                depth[next] = depth[cell] + 1;
                queue[tail] = next;
                tail += 1;
            }
        }
    }
    (best, routes)
}
fn neighbor_cell(cell: usize, dir: usize) -> Option<usize> {
    match dir {
        0 => (cell < 108).then(|| cell + 9),
        1 => (cell >= 9).then(|| cell - 9),
        2 => (cell % 9 < 8).then(|| cell + 1),
        _ => (!cell.is_multiple_of(9)).then(|| cell - 1),
    }
}
fn grid_point(cell: usize) -> Point {
    Point {
        x: (cell % 9 + 1) as f64,
        y: (cell / 9 + 1) as f64,
    }
}
fn grid_path(parent: &[i16; 117], mut cell: usize, end: Option<usize>) -> Vec<Point> {
    let mut path = vec![];
    if let Some(end) = end {
        path.push(grid_point(end));
    }
    loop {
        path.push(grid_point(cell));
        if parent[cell] == cell as i16 {
            break;
        }
        cell = parent[cell] as usize;
    }
    path.reverse();
    path
}
pub struct MovementField {
    parent: [i16; 117],
    depth: [u8; 117],
    source: usize,
    straight: bool,
}
impl MovementField {
    pub fn new(u: &Unit, limit: f64, straight: bool, place: impl Fn(Point) -> bool) -> Self {
        Self::build(u, limit, straight, place, None)
    }
    fn build(
        u: &Unit,
        limit: f64,
        straight: bool,
        place: impl Fn(Point) -> bool,
        destination: Option<usize>,
    ) -> Self {
        let mut f = Self {
            parent: [-1; 117],
            depth: [0; 117],
            source: index(u.at()),
            straight,
        };
        let mut queue = [0; 117];
        queue[0] = f.source;
        f.parent[f.source] = f.source as i16;
        let mut tail = 1;
        let mut head = 0;
        while head < tail {
            let cell = queue[head];
            head += 1;
            if if straight {
                f.depth[cell] >= 3
            } else {
                f.depth[cell] as f64 >= limit
            } {
                continue;
            }
            for dir in 0..4 {
                let Some(next) = neighbor_cell(cell, dir) else {
                    continue;
                };
                let p = grid_point(next);
                if (straight && p.x != u.x && p.y != u.y) || f.parent[next] != -1 || !place(p) {
                    continue;
                }
                f.parent[next] = cell as i16;
                f.depth[next] = f.depth[cell] + 1;
                if Some(next) == destination {
                    return f;
                }
                queue[tail] = next;
                tail += 1;
            }
        }
        f
    }
    pub fn has(&self, to: Point) -> bool {
        if !inside(to) {
            return false;
        }
        let cell = index(to);
        cell != self.source && self.parent[cell] != -1 && (!self.straight || self.depth[cell] == 3)
    }
    pub fn path(&self, to: Point) -> Option<Vec<Point>> {
        if !self.has(to) {
            return None;
        }
        Some(grid_path(&self.parent, index(to), None))
    }
}

pub fn expansion_anchors(s: &State, u: &Unit, catalog: &Catalog) -> Vec<Point> {
    if u.size != 1.0 || catalog.by_kind(&u.kind).landmark.is_some() {
        return vec![];
    }
    let mut giant = u.clone();
    giant.size = 2.0;
    [
        u.at(),
        Point {
            x: u.x - 1.0,
            y: u.y,
        },
        Point {
            x: u.x,
            y: u.y - 1.0,
        },
        Point {
            x: u.x - 1.0,
            y: u.y - 1.0,
        },
    ]
    .into_iter()
    .filter(|p| can_place(s, &giant, *p, catalog))
    .collect()
}
pub fn deployment_rows(s: &State, owner: usize) -> Vec<usize> {
    let mask = s.units.placement().0.rows[owner];
    (1..=13).filter(|y| mask & (1 << y) != 0).collect()
}

/// 与 TS placement 共用部署/移动判定顺序；地标单独占层，克隆和禁区按原数组判定。
pub fn can_place(s: &State, u: &Unit, at: Point, catalog: &Catalog) -> bool {
    s.units.placement().can_place(s, u, at, catalog)
}
pub fn can_deploy(s: &State, u: &Unit, at: Point, catalog: &Catalog) -> bool {
    s.units.placement().can_deploy(s, u, at, catalog)
}
/// 与 TS createPlacementQuery 对齐；索引只属于单一不可变观察，不限制每格实体数量。
#[derive(Default, Clone, Copy)]
pub(crate) struct Bitboard(u128);
impl Bitboard {
    fn neighbors(self) -> Self {
        const BOARD: u128 = (1 << 117) - 1;
        // 每行九位。每行最左格为 1，横移前剔除边界以免串到相邻行。
        const LEFT: u128 = BOARD / ((1 << 9) - 1);
        const RIGHT: u128 = LEFT << 8;
        let horizontal = ((self.0 & !LEFT) >> 1) | ((self.0 & !RIGHT) << 1);
        Self(((self.0 >> 9) | (self.0 << 9) | horizontal) & BOARD)
    }

    fn footprint(u: &Unit, at: Point) -> Self {
        Self(
            cell_iter(u, at)
                .filter(|&p| inside(p))
                .fold(0, |mask, p| mask | 1u128 << index(p)),
        )
    }
    fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}
#[derive(Clone)]
pub struct PlacementQuery(std::rc::Rc<Board>);
struct Board {
    occupied: Bitboard,
    pieces: Vec<Bitboard>,
    friends: [Vec<usize>; 3],
    loners: [Vec<usize>; 3],
    rows: [u16; 3],
    counts: [i32; 14],
    top: [u16; 117],
    sages: Vec<usize>,
    banner_changes: bool,
}
impl PlacementQuery {
    pub fn new(s: &State) -> Self {
        s.units.placement().clone()
    }
    pub fn sages(&self) -> &[usize] {
        &self.0.sages
    }
    pub fn banner_changes(&self) -> bool {
        self.0.banner_changes
    }
    pub(crate) fn rows_mask(&self) -> [u16; 3] {
        self.0.rows
    }
    fn deployment_masks(counts: &[i32; 14]) -> [u16; 3] {
        let mut rows = [0; 3];
        for (y, &n) in counts.iter().enumerate().skip(1) {
            if y <= 8 || n >= 2 {
                rows[1] |= 1 << y;
            }
            if y >= 6 || n <= -2 {
                rows[2] |= 1 << y;
            }
        }
        rows
    }
    /// 训练特征只投影普通移动的占行变化，不提交命令。
    pub(crate) fn rows_after_move(&self, u: &Unit, to: Point) -> u16 {
        let mut counts = self.0.counts;
        let delta = match u.side() {
            1 => 1,
            2 => -1,
            _ => return self.0.rows[u.owner],
        };
        for dy in 0..u.size as usize {
            if let Some(n) = counts.get_mut(u.y as usize + dy) {
                *n -= delta;
            }
            if let Some(n) = counts.get_mut(to.y as usize + dy) {
                *n += delta;
            }
        }
        Self::deployment_masks(&counts)[u.owner]
    }
    pub(crate) fn build(units: &[Unit]) -> Self {
        let mut counts = [0i32; 14];
        let mut top = [u16::MAX; 117];
        let mut q = Board {
            banner_changes: false,
            sages: vec![],
            occupied: Bitboard::default(),
            pieces: Vec::with_capacity(units.len()),
            friends: Default::default(),
            loners: Default::default(),
            rows: Default::default(),
            counts,
            top,
        };
        for (i, u) in units.iter().enumerate() {
            if u.has("sage") && !u.silenced {
                q.sages.push(i);
            }
            q.banner_changes |=
                u.extra.contains_key("bannerHp") || u.extra.contains_key("overMaxFromBanner");
            let mask = Bitboard::footprint(u, u.at());
            q.occupied.0 |= mask.0;
            q.pieces.push(mask);
            if i < u16::MAX as usize {
                for p in cell_iter(u, u.at()) {
                    if inside(p) {
                        let cell = index(p);
                        if top[cell] == u16::MAX {
                            top[cell] = i as u16;
                        }
                    }
                }
            }
            let side = u.side();
            if side == 1 || side == 2 {
                for dy in 0..u.size as usize {
                    if let Some(count) = counts.get_mut(u.y as usize + dy) {
                        *count += if side == 1 { 1 } else { -1 };
                    }
                }
                q.friends[side].push(i);
                if u.has("23") && !u.silenced {
                    q.loners[side].push(i);
                }
            }
        }
        q.rows = Self::deployment_masks(&counts);
        q.counts = counts;
        q.top = top;
        Self(std::rc::Rc::new(q))
    }
    pub fn can_place(&self, s: &State, u: &Unit, at: Point, catalog: &Catalog) -> bool {
        placement(s, u, at, catalog, false, &self.0)
    }
    pub fn can_deploy(&self, s: &State, u: &Unit, at: Point, catalog: &Catalog) -> bool {
        placement(s, u, at, catalog, true, &self.0)
    }
    pub(crate) fn deployment_cells<'a>(
        &'a self,
        s: &'a State,
        u: &'a Unit,
        catalog: &'a Catalog,
    ) -> impl DoubleEndedIterator<Item = Point> + 'a {
        // 普通部署的锚点也必须在部署行内。特殊部署和地标仍走完整判定。
        let filter_rows = !u.has("u27")
            && catalog.by_kind(&u.kind).landmark.is_none()
            && s.landmarks().is_empty();
        let rows = self.0.rows[u.owner];
        all_cells().filter(move |&at| {
            (!filter_rows || rows & (1 << at.y as usize) != 0) && self.can_deploy(s, u, at, catalog)
        })
    }
}
fn placement(
    s: &State,
    u: &Unit,
    at: Point,
    catalog: &Catalog,
    deployment: bool,
    query: &Board,
) -> bool {
    let footprint = cell_iter(u, at);
    if footprint.clone().any(|p| !inside(p) || base(p)) {
        return false;
    }
    if let Some(rule) = &catalog.by_kind(&u.kind).landmark {
        if !deployment {
            return u.at() == at;
        }
        let square = landmark_square(rule, at);
        if !square || s.landmarks().iter().any(|l| l.at() == at) {
            return false;
        }
        let over: Vec<_> = s.units.iter().filter(|v| covers(v, at)).collect();
        return over.len() <= 1 && over.iter().all(|v| v.side() == u.owner);
    }
    let rows = query.rows[u.owner];
    if deployment
        && !u.has("u27")
        && footprint.clone().any(|p| {
            rows & (1 << p.y as usize) == 0
                && !s
                    .landmarks()
                    .iter()
                    .any(|l| l.at() == p && l.live() && l.side() == u.owner)
        })
    {
        return false;
    }
    for p in footprint.clone() {
        if let Some(l) = s.landmarks().iter().find(|l| l.at() == p)
            && (u.size > 1.0
                || (deployment && l.live() && l.side() != u.owner)
                || s.units.iter().any(|v| v.id != u.id && covers(v, p)))
        {
            return false;
        }
    }
    let overlapping = |v: &Unit| {
        v.id != u.id
            && footprint.clone().any(|p| covers(v, p))
            && !(u.kind.is("u25")
                && v.kind.is("u25")
                && u.owner == v.owner
                && u.size == 1.0
                && v.size == 1.0)
    };
    let area = Bitboard::footprint(u, at);
    if query.occupied.intersects(area) {
        if u.size == 1.0 && !u.kind.is("u25") && s.units.len() < u16::MAX as usize && {
            let idx = query.top[index(at)];
            idx != u16::MAX && s.units[idx as usize].id != u.id
        } {
            return false;
        }
        if query
            .pieces
            .iter()
            .enumerate()
            .any(|(i, mask)| mask.intersects(area) && overlapping(&s.units[i]))
        {
            return false;
        }
    }
    let isolated = |v: &Unit| {
        v.id != u.id
            && v.side() == u.owner
            && ((v.has("23") && !v.silenced) || (u.has("23") && !u.silenced))
            && cell_iter(v, v.at()).any(|a| footprint.clone().any(|b| near(a, b)))
    };
    let indices = if u.has("23") && !u.silenced {
        &query.friends[u.owner]
    } else {
        &query.loners[u.owner]
    };
    !indices.iter().any(|i| isolated(&s.units[*i]))
}
pub fn empty_for(s: &State, u: &Unit, catalog: &Catalog) -> bool {
    can_place(s, u, u.at(), catalog)
        && cells(u, u.at()).iter().all(|&p| {
            !s.landmarks().iter().any(|l| l.at() == p)
                && s.units.iter().all(|v| v.id == u.id || !covers(v, p))
        })
}

/// 四向顺序、最短路径和分数上限保留 TS 语义；117格访问表只替换字符串 Set 的表示。
pub fn movement_path(
    s: &State,
    u: &Unit,
    to: Point,
    limit: f64,
    straight: bool,
    catalog: &Catalog,
) -> Option<Vec<Point>> {
    let place = |p| can_place(s, u, p, catalog);
    if !inside(to) || u.at() == to || !place(to) {
        return None;
    }
    if straight {
        if distance(u.at(), to) != 3.0 || (u.x != to.x && u.y != to.y) {
            return None;
        }
        let dx = if to.x == u.x {
            0.0
        } else {
            (to.x - u.x).signum()
        };
        let dy = if to.y == u.y {
            0.0
        } else {
            (to.y - u.y).signum()
        };
        let path: Vec<_> = (0..4)
            .map(|i| Point {
                x: u.x + dx * i as f64,
                y: u.y + dy * i as f64,
            })
            .collect();
        return path.iter().skip(1).all(|&p| place(p)).then_some(path);
    }
    if distance(u.at(), to) > limit.ceil().max(0.0) {
        return None;
    }
    MovementField::build(u, limit, false, place, Some(index(to))).path(to)
}

pub(crate) fn landmark_square(rule: &serde_json::Value, at: Point) -> bool {
    inside(at)
        && rule
            .get("allowed")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter().any(|p| {
                    crate::model::number(&p["x"]) == at.x && crate::model::number(&p["y"]) == at.y
                })
            })
            .unwrap_or((6.0..=8.0).contains(&at.y))
}
