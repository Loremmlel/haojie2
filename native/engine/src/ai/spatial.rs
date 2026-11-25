use crate::{
    entities::EntityHandle,
    geometry::{self, Target},
    inspection::Queries,
    model::{Catalog, Point, State, Unit, UnitData, extra_number},
    stats,
};
use std::{
    cell::{OnceCell, RefCell},
    collections::HashMap,
    ops::Deref,
    ptr,
    rc::Rc,
};

type FieldKey = (u64, Option<EntityHandle>);
type AttackField = [i16; 117];
#[derive(Default)]
pub(super) struct UnitCache {
    stats: OnceCell<stats::Stats>,
    fields: RefCell<HashMap<FieldKey, AttackField>>,
    pub material: OnceCell<f64>,
    pub release: OnceCell<f64>,
}
#[derive(Default)]
pub(super) struct Cache {
    units: HashMap<*const UnitData, UnitCache>,
    windows: RefCell<HashMap<(usize, u8), Rc<State>>>,
    queries: RefCell<Queries>,
    pub base_cover: [OnceCell<super::threats::BaseCover>; 3],
    pub payload_cover: [OnceCell<super::threats::PayloadCover>; 3],
}
impl Cache {
    pub fn unit(&self, u: &Unit) -> Option<&UnitCache> {
        self.units.get(&ptr::from_ref(&**u))
    }
}
type Positions = HashMap<*const State, Rc<Cache>>;
thread_local! {static POSITIONS: RefCell<Positions> = RefCell::default();}
pub(super) fn cache(s: &State) -> Option<Rc<Cache>> {
    POSITIONS.with_borrow(|positions| positions.get(&ptr::from_ref(s)).cloned())
}
fn register(s: &State) {
    let data = Cache {
        units: s
            .units
            .iter()
            .map(|u| (ptr::from_ref(&**u), UnitCache::default()))
            .collect(),
        ..Cache::default()
    };
    POSITIONS.with_borrow_mut(|positions| positions.insert(ptr::from_ref(s), Rc::new(data)));
}
/// 根局面由调用者借用，投影由窗口表持有。两者在作用域内地址稳定，临时落点局面不入表。
pub fn with_cache<T>(s: &State, run: impl FnOnce() -> T) -> T {
    if cache(s).is_some() {
        return run();
    }
    struct Restore(Positions);
    impl Drop for Restore {
        fn drop(&mut self) {
            POSITIONS.set(std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(POSITIONS.take());
    register(s);
    run()
}
pub(super) fn with_queries<T>(s: &State, run: impl FnOnce(&mut Queries) -> T) -> T {
    match cache(s) {
        Some(data) => run(&mut data.queries.borrow_mut()),
        None => run(&mut Queries::default()),
    }
}
pub fn stats_for(s: &State, u: &Unit, catalog: &Catalog) -> stats::Stats {
    let compute = || stats::stats(s, u, catalog);
    match cache(s).as_ref().and_then(|data| data.unit(u)) {
        Some(unit) => unit.stats.get_or_init(compute).clone(),
        None => compute(),
    }
}

fn index(p: Point) -> usize {
    ((p.y - 1.) * 9. + p.x - 1.) as usize
}
pub enum Window<'a> {
    Current(&'a State),
    Projected(Rc<State>),
}
impl Deref for Window<'_> {
    type Target = State;
    fn deref(&self) -> &State {
        match self {
            Self::Current(s) => s,
            Self::Projected(s) => s,
        }
    }
}
pub fn action_window(s: &State, side: usize, next: bool) -> Window<'_> {
    let delta = if s.active != side {
        1
    } else {
        2 * u8::from(next)
    };
    if delta == 0 && s.phase == "play" {
        return Window::Current(s);
    }
    let build = || Rc::new(make_window(s, side, delta));
    let Some(data) = cache(s) else {
        return Window::Projected(build());
    };
    let mut windows = data.windows.borrow_mut();
    let view = windows.entry((side, delta)).or_insert_with(|| {
        let view = build();
        register(&view);
        view
    });
    Window::Projected(Rc::clone(view))
}
fn make_window(s: &State, side: usize, delta: u8) -> State {
    let mut view = s.fork();
    view.ply += f64::from(delta);
    view.active = side;
    view.phase = "play".into();
    view.pending.clear();
    view.turns
        .insert(side.to_string(), s.turn(side) + f64::from(delta != 0));
    view.units
        .retain(|u| !u.extra.contains_key("expiresAt") || extra_number(u, "expiresAt") > view.ply);
    if delta != 0 {
        for u in &mut view.units {
            if u.owner == side {
                crate::resolution::reset_unit(view.ply, u);
            }
        }
    }
    view
}
pub fn attack_field(s: &State, u: &Unit, range: f64, ignore: &str) -> AttackField {
    let data = cache(s);
    let Some(unit) = data.as_ref().and_then(|data| data.unit(u)) else {
        return make_field(s, u, range, ignore);
    };
    let key = (range.to_bits(), s.entities.handle(s, ignore));
    *unit
        .fields
        .borrow_mut()
        .entry(key)
        .or_insert_with(|| make_field(s, u, range, ignore))
}
fn make_field(s: &State, u: &Unit, range: f64, ignore: &str) -> AttackField {
    let mut distances = [-1; 117];
    let mut queue = Vec::new();
    let mut blocked = [false; 117];
    blocked[index(geometry::base_point(3 - u.owner))] = true;
    if !u.weapon("u28") {
        for v in &s.units {
            if v.id != u.id && v.id != ignore && v.side() != u.owner {
                for p in geometry::cell_iter(v, v.at()).filter(|p| geometry::inside(*p)) {
                    blocked[index(p)] = true;
                }
            }
        }
    }
    for p in geometry::cell_iter(u, u.at()).filter(|p| geometry::inside(*p)) {
        let i = index(p);
        distances[i] = 0;
        queue.push(p);
    }
    let mut cursor = 0;
    while cursor < queue.len() {
        let from = queue[cursor];
        cursor += 1;
        let depth = distances[index(from)];
        if f64::from(depth) >= range {
            continue;
        }
        for p in geometry::neighbors(from) {
            let i = index(p);
            if distances[i] >= 0 {
                continue;
            }
            distances[i] = depth + 1;
            if !blocked[i] {
                queue.push(p);
            }
        }
    }
    distances
}
pub fn hit_distance(s: &State, u: &Unit, t: &Target, ignore: &str, c: &Catalog) -> f64 {
    let range = stats_for(s, u, c).range;
    let ends = t.footprint();
    if u.piercing() && !u.weapon("u28") {
        let mut shortest = f64::INFINITY;
        for a in geometry::cell_iter(u, u.at()) {
            for b in &ends {
                let d = geometry::distance(a, *b);
                if (a.x == b.x || a.y == b.y) && (d > 0. || t.id != u.id) {
                    shortest = shortest.min(d);
                }
            }
        }
        return if shortest <= range {
            shortest
        } else {
            f64::INFINITY
        };
    }
    let field = attack_field(s, u, range, ignore);
    ends.iter()
        .filter(|p| geometry::inside(**p))
        .map(|p| field[index(*p)])
        .filter(|d| *d >= 0)
        .map(f64::from)
        .fold(f64::INFINITY, f64::min)
}
pub fn front_hit(s: &State, u: &Unit, t: &Target, ignore: &str, c: &Catalog) -> bool {
    if !u.piercing() || u.weapon("u28") {
        let range = stats_for(s, u, c).range;
        let pierce = u.weapon("u28");
        let routes = if ignore.is_empty() {
            with_queries(s, |queries| queries.attacks.routes(s, u, t, range, pierce))
        } else {
            let mut view = s.fork();
            view.units.retain(|v| v.id != ignore);
            geometry::AttackQuery::default().routes(&view, u, t, range, pierce)
        };
        return !routes.is_empty() && routes.iter().all(|r| geometry::frontal(&r.path, t.owner));
    }
    let d = hit_distance(s, u, t, ignore, c);
    if !d.is_finite() || d < 1. {
        return false;
    }
    let field = attack_field(s, u, stats_for(s, u, c).range, ignore);
    t.footprint().iter().any(|p| {
        let before = Point {
            x: p.x,
            y: p.y + if t.owner == 1 { 1. } else { -1. },
        };
        geometry::inside(before) && f64::from(field[index(before)]) == d - 1.
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_share_queries_without_reusing_root_or_preview_stats() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut s = crate::runtime::create(19, false, &catalog).unwrap();
        s.phase = "play".into();
        s.active = 1;
        let mut attacker =
            crate::resolution::template(&s, "14", 2, Point { x: 4., y: 6. }, "attacker", &catalog);
        attacker.operations = 1.;
        s.units.push(attacker);
        with_cache(&s, || {
            assert!(ptr::eq(&*action_window(&s, 1, false), &s));
            let view = action_window(&s, 2, false);
            assert!(ptr::eq(&*view, &*action_window(&s, 2, true)));
            let u = view.unit("attacker").unwrap();
            let root = s.unit("attacker").unwrap();
            assert!(
                stats_for(&view, u, &catalog).operations_left
                    > stats_for(&s, root, &catalog).operations_left
            );
            let field = attack_field(&view, u, 2., "");
            assert_eq!(field, make_field(&view, u, 2., ""));
            let data = cache(&view).unwrap();
            let unit = data.unit(u).unwrap();
            assert!(unit.stats.get().is_some());
            assert_eq!(unit.fields.borrow().len(), 1);
            let mut preview = u.fork();
            preview.x += 1.;
            assert!(data.unit(&preview).is_none());
            assert_ne!(attack_field(&view, &preview, 2., ""), field);
        });
        assert!(cache(&s).is_none());
    }
}
