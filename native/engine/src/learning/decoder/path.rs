//! 炎魔之心只在实际展开前缀时创建子节点。存在性查询复用一条临时路径。
use crate::geometry::{base_point, cell_iter, covers, neighbors, targets, top_target};
use crate::inspection::Queries;
use crate::model::{Catalog, Command, Point, State, Unit};
use crate::options;

fn index(p: Point) -> usize {
    (p.y as usize - 1) * 9 + p.x as usize - 1
}

struct Probe<'a> {
    state: &'a State,
    catalog: &'a Catalog,
    unit: &'a Unit,
    queries: &'a mut Queries,
    limit: usize,
    targets: [bool; 117],
}

impl Probe<'_> {
    fn valid(&mut self, c: &Command) -> Result<bool, String> {
        Ok(options::inspect(
            self.state,
            crate::runtime::viewer(self.state),
            c,
            self.catalog,
            self.queries,
        )? != "invalid")
    }

    // 已走格和自身占位不可再进。以剩余射程广搜，敌方基地只作终点。
    // 命中可能受来向、叠放或先前命中影响，找到的最短路仍须交给裁判。
    fn witness(&self, path: &mut Vec<Point>) -> bool {
        let start = *path.last().unwrap();
        let mut seen = [false; 117];
        for &p in path.iter() {
            seen[index(p)] = true;
        }
        let mut queue = [(start, 0usize, 0usize); 117];
        let (mut head, mut tail) = (0, 1);
        while head < tail {
            let (at, depth, _) = queue[head];
            if path.len() + depth >= self.limit {
                break;
            }
            for next in neighbors(at) {
                if seen[index(next)] || covers(self.unit, next) {
                    continue;
                }
                seen[index(next)] = true;
                if self.targets[index(next)] {
                    let n = path.len();
                    path.push(next);
                    let mut i = head;
                    while i != 0 {
                        path.push(queue[i].0);
                        i = queue[i].2;
                    }
                    path[n..].reverse();
                    return true;
                }
                if next != base_point(3 - self.unit.owner) {
                    queue[tail] = (next, depth + 1, head);
                    tail += 1;
                }
            }
            head += 1;
        }
        false
    }

    fn extend(&mut self, c: &mut Command) -> Result<bool, String> {
        crate::learning::pool::interrupt::check()?;
        let path = c.path.as_mut().unwrap();
        let n = path.len();
        let at = path[n - 1];
        if n >= self.limit || at == base_point(3 - self.unit.owner) || !self.witness(path) {
            return Ok(false);
        }
        let valid = self.valid(c)?;
        c.path.as_mut().unwrap().truncate(n);
        if valid {
            return Ok(true);
        }
        // 最短见证被规则拒绝时不能据此否掉其他走法。仅在栈内回溯，不缓存失败后缀。
        for next in neighbors(at) {
            let path = c.path.as_mut().unwrap();
            if covers(self.unit, next) || path.contains(&next) {
                continue;
            }
            path.push(next);
            let found = (self.targets[index(next)] && self.valid(c)?) || self.extend(c)?;
            c.path.as_mut().unwrap().pop();
            if found {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

pub(super) fn completable(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<bool, String> {
    let u = c
        .unit_id
        .as_deref()
        .and_then(|id| s.unit(id))
        .ok_or("穿透攻击缺少来源")?;
    let path = c.path.as_deref().ok_or("穿透攻击缺少路径")?;
    crate::learning::pool::interrupt::path(&u.id, path.len());
    if path.len() > 1
        && options::inspect(s, crate::runtime::viewer(s), c, catalog, queries)? != "invalid"
    {
        return Ok(true);
    }
    let stats = queries.attributes(s, u, catalog);
    // 治疗攻击和未完成过境等全局限制与选哪条路径无关。
    if stats.attack < 0. || u.side() != s.active || crate::movement::stage(s, c, catalog).is_err() {
        return Ok(false);
    }
    let limit = (stats.range + 1.).min(117.) as usize;
    if path.len() >= limit {
        return Ok(false);
    }
    let mut probe = Probe {
        state: s,
        catalog,
        unit: u,
        queries,
        limit,
        targets: [false; 117],
    };
    // 与 piercing_targets 同一敌我和栈顶口径。已穿过的多格目标不会再成为新命中。
    for t in targets(s) {
        if t.id == u.id
            || t.unit.as_ref().map_or(t.owner, Unit::side) == u.owner
            || (!top_target(s, &t, catalog)
                && !t
                    .unit
                    .as_ref()
                    .is_some_and(|v| catalog.by_kind(&v.kind).landmark.is_some()))
            || (u.has("9") && !u.silenced && u.attacked.contains(&t.id))
            || t.footprint_iter()
                .any(|p| path.iter().skip(1).any(|&x| x == p))
        {
            continue;
        }
        for p in t.footprint_iter() {
            probe.targets[index(p)] = true;
        }
    }
    let mut trial = c.clone();
    if !path.is_empty() {
        return probe.extend(&mut trial);
    }
    for at in cell_iter(u, u.at()) {
        trial.path = Some(vec![at]);
        if probe.extend(&mut trial)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};

    // 只对短射程做完整穷举。逐前缀核对能停、可继续和整枝无解三种情况。
    fn compare(s: &State, catalog: &Catalog, c: &Command, q: &mut Queries) -> bool {
        let u = s.unit("archer").unwrap();
        let path = c.path.as_ref().unwrap();
        let mut expected =
            !path.is_empty() && options::inspect(s, s.active, c, catalog, q).unwrap() != "invalid";
        let points: Vec<_> = match path.last() {
            None => cell_iter(u, u.at()).collect(),
            Some(p) => neighbors(*p).collect(),
        };
        let range = q.attributes(s, u, catalog).range;
        for p in points {
            let mut next = c.clone();
            let route = next.path.as_mut().unwrap();
            route.push(p);
            if crate::geometry::valid_attack_route(u, route, range) {
                expected |= compare(s, catalog, &next, q);
            }
        }
        assert_eq!(completable(s, c, catalog, q).unwrap(), expected, "{path:?}");
        expected
    }

    #[test]
    fn matches_exhaustive_routes_from_both_sides() {
        for side in [1, 2] {
            let (catalog, mut s) = play_state(15);
            s.active = side;
            let y = if side == 1 { 10. } else { 2. };
            let u = place_unit(&mut s, "9", side, 4., y, "archer", &catalog);
            u.size = 2.;
            u.equipment.push(crate::model::Kind::Text("u28".into()));
            u.attacked.push("old".into());
            place_unit(&mut s, "1", 3 - side, 3., y, "old", &catalog);
            place_unit(&mut s, "1", 3 - side, 6., y, "new", &catalog).size = 2.;
            let mut c = Command::new("attack");
            c.unit_id = Some("archer".into());
            c.mode = Some("damage".into());
            c.path = Some(vec![]);
            assert!(compare(&s, &catalog, &c, &mut Queries::default()));
        }
    }
}
