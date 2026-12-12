//! 只在正式根寻找战术候选。候选路径完全来自同一个合法解码器，不扩充命令域。
use super::{Decoder, Stage};
use crate::geometry::{base_point, cell_iter, distance};
use crate::model::{Catalog, Command, Point, State, Winner};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counterspell_is_not_a_proof_and_attack_is() {
        let (catalog, mut s) = crate::runtime::play_state(77);
        s.bases[2] = 10.;
        s.hands[1].push(serde_json::from_value(serde_json::json!({"id":"b","kind":8})).unwrap());
        crate::runtime::place_unit(&mut s, "u3", 2, 2., 7., "mage", &catalog);
        let before = s.rng;
        let a = Decoder::new(&s, &catalog)
            .unwrap()
            .tactics(&s, &catalog)
            .unwrap();
        assert!(a.win.is_none() && !a.path.is_empty());
        crate::runtime::place_unit(&mut s, "9", 1, 5., 12., "archer", &catalog);
        let b = Decoder::new(&s, &catalog)
            .unwrap()
            .tactics(&s, &catalog)
            .unwrap();
        assert_eq!(b.win.unwrap().target_id.as_deref(), Some("base-2"));
        assert_eq!(*before, *s.rng);
    }
}

#[derive(Default)]
pub(crate) struct Tactics {
    pub win: Option<Command>,
    pub path: Vec<usize>,
    pub damage: f64,
}

struct Scan<'a> {
    state: &'a State,
    catalog: &'a Catalog,
    actor: usize,
    base: String,
    at: Point,
    detour: Option<Vec<Point>>,
    best: Tactics,
}

impl Scan<'_> {
    fn consider(&mut self, c: &Command, path: &[usize]) {
        // 空概率带使第一次需要随机数的结算立即停止。即使一次抽样碰巧获胜也不能认证。
        let ((next, _), drew) = crate::chance::track_draws(|| {
            crate::chance::using(&[], None, || {
                crate::resolution::without_presentation(|| {
                    crate::command::apply_runtime(self.state, c, self.catalog)
                })
            })
        });
        if !drew && let Ok(next) = next {
            let foe = 3 - self.actor;
            let damage = self.state.bases[foe] - next.bases[foe];
            if next.winner == Some(Winner::Side(self.actor)) {
                self.best.win = Some(c.clone());
                self.best.path = path.to_vec();
            } else if damage > self.best.damage && !next.winner.is_some_and(Winner::terminal) {
                self.best.damage = damage;
                self.best.path = path.to_vec();
            }
        } else if drew && self.best.path.is_empty() && c.kind != "end" {
            // 随机边只获得一次比较机会，后续使用真实模拟分布。
            self.best.path = path.to_vec();
        }
    }

    fn useful(&self, c: &Command) -> bool {
        let s = self.state;
        let direct = c.target_id.as_deref() == Some(self.base.as_str());
        let source = c.unit_id.as_deref().and_then(|id| s.unit(id));
        match c.kind.as_str() {
            "end" => true,
            "react" => direct || c.target_id.is_none() || s.summon_slots == -1.,
            "attack" => {
                if let Some(path) = &c.path {
                    // 自动穿透之外也查绕开敌方占位的路径，避免直接穿过随机免伤或反击单位。
                    return self
                        .detour
                        .as_ref()
                        .is_some_and(|route| route.starts_with(path))
                        || path
                            .windows(2)
                            .all(|p| distance(p[1], self.at) < distance(p[0], self.at));
                }
                direct || c.target_id.is_none() || source.is_some_and(|u| u.piercing())
            }
            "move" => source.is_some_and(|u| u.runner()),
            "skill" => source.is_some_and(|u| match u.kind.key_ref().as_ref() {
                "5" => true,
                "14" => c.column.is_none_or(|x| x == self.at.x),
                "21" => c.target_id.is_none() || direct,
                "u6" => c.x.is_none() || c.x == Some(self.at.x) || c.y == Some(self.at.y),
                _ => false,
            }),
            "cast" => crate::preparation::card(s, c).is_some_and(|card| {
                if card.kind.is("8") {
                    c.x.zip(c.y).is_none_or(|(x, y)| {
                        (0.0..2.).contains(&(self.at.x - x)) && (0.0..2.).contains(&(self.at.y - y))
                    })
                } else {
                    card.kind.is("u9")
                        && c.row.is_none_or(|y| y == self.at.y)
                        && c.column.is_none_or(|x| x == self.at.x)
                }
            }),
            _ => false,
        }
    }
}

impl Decoder {
    pub(crate) fn tactics(&mut self, s: &State, catalog: &Catalog) -> Result<Tactics, String> {
        if s.phase != "play" && s.pending.is_empty() {
            return Ok(Tactics::default());
        }
        let actor = crate::runtime::viewer(s);
        let mut scan = Scan {
            state: s,
            catalog,
            actor,
            base: format!("base-{}", 3 - actor),
            at: base_point(3 - actor),
            detour: None,
            best: Tactics::default(),
        };
        let sources = self.front(s, catalog, 0)?;
        for p in sources.children {
            let Stage::Source(group) = &self.nodes[p].stage else {
                unreachable!()
            };
            // 大部分单位离基地很远，跳过这些来源，保留冲撞、技能、反应及回合末。
            let possible = group.iter().any(|&a| {
                let c = &self.actions[a].command;
                if c.kind == "attack"
                    && let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id))
                {
                    let range = self.queries.attributes(s, u, catalog).range;
                    cell_iter(u, u.at()).any(|at| distance(at, scan.at) <= range)
                } else {
                    scan.useful(c)
                }
            });
            if possible {
                scan.detour = self.nodes[p]
                    .command
                    .unit_id
                    .as_deref()
                    .and_then(|id| s.unit(id))
                    .filter(|u| u.weapon("u28"))
                    .and_then(|u| {
                        let t = crate::geometry::find_target(s, &scan.base)?;
                        let range = self.queries.attributes(s, u, catalog).range;
                        crate::geometry::attack_path(s, u, &t, range, None, false)
                    });
                self.scan_tactics(&mut scan, &mut vec![p])?;
                if scan.best.win.is_some() {
                    break;
                }
            }
        }
        Ok(scan.best)
    }

    fn scan_tactics(&mut self, scan: &mut Scan, path: &mut Vec<usize>) -> Result<(), String> {
        let f = self.front(scan.state, scan.catalog, *path.last().unwrap())?;
        for ((id, c), leaf) in f.children.into_iter().zip(f.commands).zip(f.leaves) {
            if !scan.useful(&c) {
                continue;
            }
            path.push(id);
            if leaf {
                if c.path.as_ref().is_none_or(|p| p.last() == Some(&scan.at)) {
                    scan.consider(&c, path);
                }
            } else {
                self.scan_tactics(scan, path)?;
            }
            path.pop();
            if scan.best.win.is_some() {
                break;
            }
        }
        Ok(())
    }
}
