//! 正式根的战术候选与内节点的直接致胜证明，共用合法解码器和公开裁判。
use super::{Decoder, Stage};
use crate::geometry::{base_id, base_point, cell_iter, distance};
use crate::model::{Catalog, Command, Point, State, Winner};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grave_replacing_runner_keeps_archer_win_in_public_decoder() {
        let (catalog, mut s) = crate::runtime::play_state(77);
        s.bases[2] = 10.;
        let runner = crate::runtime::place_unit(&mut s, "12", 2, 6., 12., "runner", &catalog);
        runner.hp = 1.;
        crate::runtime::place_unit(&mut s, "9", 1, 5., 8., "archer", &catalog);
        s.hands[1].push(serde_json::from_value(serde_json::json!({"id":"bomb","kind":8})).unwrap());
        // 父局面已经建过索引。爆弹令首个单位死亡，墓地追加在射手后面，单位数不变。
        let archer = s.entities.handle(&s, "archer").unwrap();
        let mut cast = Command::new("cast");
        cast.card_id = Some("bomb".into());
        cast.x = Some(6.);
        cast.y = Some(11.);
        let next = crate::command::apply_runtime(&s, &cast, &catalog).unwrap();
        assert_eq!(next.units.len(), 2);
        assert_eq!(next.units[0].id, "archer");
        assert!(next.units[1].has("grave"));
        let view = crate::runtime::public_view(&next, 1).unwrap();
        let public = view.position();
        let mut d = Decoder::default();
        let win = immediate_win(public, &catalog, &mut d.queries).unwrap();
        assert_eq!(win.unit_id.as_deref(), Some("archer"));
        assert_eq!(win.target_id.as_deref(), Some("base-2"));
        assert!(d.try_trace(public, &catalog, &win).unwrap().is_some());
        assert!(public.unit("runner").is_none());
        assert!(public.unit(&next.units[1].id).unwrap().has("grave"));
        assert_eq!(public.entity(archer).unwrap().id, "archer");
        assert_eq!(s.entity(archer).unwrap().id, "archer");
        assert!(s.unit("runner").is_some());
    }
    #[test]
    fn deployment_pair_keeps_card_and_square_and_only_switches_mode() {
        let (catalog, mut s) = crate::runtime::play_state(15);
        s.hands[1].push(serde_json::from_value(serde_json::json!({"id":"a","kind":1})).unwrap());
        let mut d = Decoder::default();
        assert!(d.known_choice(&s, &catalog).unwrap());
        assert!(d.nodes.is_empty());
        let root = d.front(&s, &catalog, 0).unwrap();
        let source = root.children[root
            .commands
            .iter()
            .position(|c| c.card_id.as_deref() == Some("a"))
            .unwrap()];
        let actions = d.front(&s, &catalog, source).unwrap();
        for &id in &actions.children {
            let points = d.front(&s, &catalog, id).unwrap();
            let first = points
                .commands
                .iter()
                .find(|c| c.x == Some(9.) && c.y == Some(8.))
                .unwrap();
            let pair = d
                .deployment_pair(&s, &catalog, source, first)
                .unwrap()
                .unwrap();
            let other = &d.nodes[pair[2]].command;
            assert_eq!(pair[0], source);
            assert_eq!(other.card_id, first.card_id);
            assert_ne!(other.charge, first.charge);
            assert_eq!((other.x, other.y), (first.x, first.y));
        }
    }

    #[test]
    fn decision_witness_never_concludes_from_a_single_legal_command() {
        let (catalog, mut s) = crate::runtime::play_state(37);
        let rng = s.rng;
        assert!(!Decoder::default().known_choice(&s, &catalog).unwrap());
        crate::runtime::place_unit(&mut s, "1", 1, 4., 6., "unit", &catalog);
        let mut d = Decoder::default();
        assert!(d.known_choice(&s, &catalog).unwrap());
        assert!(d.nodes.is_empty());
        assert!(d.front(&s, &catalog, 0).unwrap().children.len() >= 2);
        assert_eq!(*s.rng, *rng);
    }
    #[test]
    fn internal_lethal_has_a_legal_prefix_for_signed_attacks_and_storm() {
        for kind in ["u21", "sage", "u9", "4"] {
            let (catalog, mut s) = crate::runtime::play_state(77);
            s.bases[2] = if kind == "4" { 100. } else { 1. };
            if kind == "u9" {
                s.hands[1].push(
                    serde_json::from_value(serde_json::json!({"id":"storm","kind":"u9"})).unwrap(),
                );
            } else {
                let u = crate::runtime::place_unit(&mut s, kind, 1, 5., 12., "actor", &catalog);
                if kind == "4" {
                    u.reserve.charge = 2.;
                    u.reserve.ready_charge = 2.;
                    u.reserve.charge_type = crate::model::ChargeMode::parse("attack");
                }
            }
            let rng = s.rng;
            let c = immediate_win(&s, &catalog, &mut Default::default())
                .unwrap_or_else(|| panic!("未发现 {kind} 直接胜招"));
            let mut decoder = Decoder::new(&s, &catalog).unwrap();
            decoder
                .trace(&s, &catalog, &c)
                .unwrap_or_else(|e| panic!("{kind} {e}"));
            if matches!(kind, "u21" | "sage") {
                assert_eq!(c.mode.as_deref(), Some("damage"));
            }
            assert_eq!(*s.rng, *rng);
        }
    }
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

    #[test]
    fn random_base_attack_must_win_on_every_roll() {
        let (catalog, mut s) = crate::runtime::play_state(37);
        crate::runtime::place_unit(&mut s, "1", 1, 5., 9., "u", &catalog);
        let before = s.rng;
        for (hp, proven) in [(20., true), (21., false)] {
            s.bases[2] = hp;
            let t = Decoder::new(&s, &catalog)
                .unwrap()
                .tactics(&s, &catalog)
                .unwrap();
            assert_eq!(t.win.is_some(), proven);
            assert!(!t.path.is_empty());
            assert_eq!(*before, *s.rng);
        }
    }

    #[test]
    fn clear_corner_scan_keeps_all_routes_in_the_legal_decoder() {
        use crate::runtime::{place_unit, play_state};
        for owner in [1, 2] {
            let (catalog, mut s) = play_state(37);
            s.active = owner;
            let base = base_point(3 - owner);
            let y = 14. - base.y;
            let u = place_unit(&mut s, "formless", owner, 9., y, "hook", &catalog);
            u.equipment.push(crate::model::Kind::Text("u28".into()));
            u.reserve.ready_charge = 1.;
            u.reserve.charge = 1.;
            u.reserve.charge_type = crate::model::ChargeMode::parse("attack");
            let mut d = Decoder::default();
            let t = d.tactics(&s, &catalog).unwrap();
            assert!(t.damage > 0. && t.win.is_none());
            let mut paths = d.nodes.iter().filter_map(|n| {
                let p = n.command.path.as_ref()?;
                (matches!(n.stage, Stage::Leaf) && p.last() == Some(&base)).then_some(p)
            });
            let first = paths.next().unwrap();
            assert_eq!(first[1].x, 9.);
            assert!(paths.next().is_none());
            // 先横走再纵走的另一条合法路径仍可按原前缀展开。
            let mut c = Command::new("attack");
            c.unit_id = Some("hook".into());
            c.mode = Some("damage".into());
            c.path = Some(
                (5..=9)
                    .rev()
                    .map(|x| Point { x: x as f64, y })
                    .chain((1..=12).map(|i| Point {
                        x: 5.,
                        y: y + (base.y - y).signum() * f64::from(i),
                    }))
                    .collect(),
            );
            assert!(d.trace(&s, &catalog, &c).is_ok());

            // 只要最短路矩形内有中立占位，就保留逐路检查。
            let step = (base.y - y).signum();
            let u = s.unit_mut("hook").unwrap();
            u.x = 6.;
            u.y = base.y - step * 3.;
            place_unit(&mut s, "grave", owner, 6., base.y - step, "grave", &catalog);
            let mut d = Decoder::default();
            d.tactics(&s, &catalog).unwrap();
            let checked = d.nodes.iter().filter(|n| {
                matches!(n.stage, Stage::Leaf)
                    && n.command
                        .path
                        .as_ref()
                        .is_some_and(|p| p.last() == Some(&base))
            });
            assert_eq!(checked.count(), 4);
        }
    }

    #[test]
    fn clear_and_face_are_separate_legal_blast_proposals() {
        let (catalog, mut s) = crate::runtime::play_state(37);
        s.hands[1].push(serde_json::from_value(serde_json::json!({"id":"bomb","kind":8})).unwrap());
        crate::runtime::place_unit(&mut s, "1", 2, 6., 6., "a", &catalog).hp = 10.;
        crate::runtime::place_unit(&mut s, "9", 2, 7., 7., "b", &catalog).hp = 20.;
        let mut d = Decoder::new(&s, &catalog).unwrap();
        let t = d.tactics(&s, &catalog).unwrap();
        assert_eq!(t.damage, 20.);
        assert!(t.win.is_none() && t.area != t.path && !t.end.is_empty());
        let c = &d.nodes[*t.area.last().unwrap()].command;
        assert_eq!((c.x, c.y), (Some(6.), Some(6.)));
    }

    #[test]
    fn an_unspent_charge_and_a_kill_get_an_attack_path() {
        let (catalog, mut s) = crate::runtime::play_state(37);
        let ply = s.ply;
        let u = crate::runtime::place_unit(&mut s, "1", 1, 5., 6., "u", &catalog);
        u.charged_on_deploy = true;
        u.deployed_at = ply;
        crate::runtime::place_unit(&mut s, "9", 2, 6., 6., "target", &catalog).hp = 10.;
        let mut d = Decoder::new(&s, &catalog).unwrap();
        let t = d.tactics(&s, &catalog).unwrap();
        assert_eq!(t.rush.as_deref(), Some("u"));
        let c = &d.nodes[*t.strike.last().unwrap()].command;
        assert_eq!(c.target_id.as_deref(), Some("target"));
        assert!(t.win.is_none() && !t.end.is_empty());
    }
}

#[derive(Default)]
pub(crate) struct Tactics {
    pub win: Option<Command>,
    pub path: Vec<usize>,
    pub damage: f64,
    pub end: Vec<usize>,
    pub strike: Vec<usize>,
    pub area: Vec<usize>,
    pub rush: Option<String>,
    pub blocks: Vec<Vec<usize>>,
}

struct Scan<'a> {
    state: &'a State,
    catalog: &'a Catalog,
    actor: usize,
    base: &'static str,
    at: Point,
    detour: Option<Vec<Point>>,
    only_base: bool,
    strike_score: (bool, bool, bool),
    area_score: (f32, f32, f32),
    best: Tactics,
}

impl<'a> Scan<'a> {
    fn new(s: &'a State, catalog: &'a Catalog, actor: usize) -> Self {
        Self {
            state: s,
            catalog,
            actor,
            base: base_id(3 - actor),
            at: base_point(3 - actor),
            detour: None,
            only_base: false,
            strike_score: (false, false, false),
            area_score: (0., 0., 0.),
            best: Tactics::default(),
        }
    }
    // 命中、免伤和反击仍由裁判决定。这里只给可能清场的落点争取一个比较机会。
    fn area(&mut self, c: &Command, path: &[usize]) {
        if c.kind != "cast"
            || !crate::preparation::card(self.state, c)
                .is_some_and(|v| v.kind.is("8") || v.kind.is("u9"))
        {
            return;
        }
        let mut f = [0.; super::super::encoding::ACTION_FEATURES];
        super::super::encoding::spatial_features(self.state, self.actor, c, self.catalog, &mut f);
        let score = (f[21], f[20], f[19]);
        if f[19] > 0. && score > self.area_score {
            self.area_score = score;
            self.best.area = path.to_vec();
        }
    }

    fn strike(&mut self, c: &Command, path: &[usize], queries: &mut crate::inspection::Queries) {
        if c.kind != "attack" || c.mode.as_deref() == Some("heal") {
            return;
        }
        let Some(u) = c.unit_id.as_deref().and_then(|id| self.state.unit(id)) else {
            return;
        };
        let Some(v) = c.target_id.as_deref().and_then(|id| self.state.unit(id)) else {
            return;
        };
        if v.side() != 3 - self.actor {
            return;
        }
        let attack = queries.attributes(self.state, u, self.catalog).attack;
        let score = (
            self.best.rush.as_deref() == Some(u.id.as_str()),
            attack >= v.hp,
            u.shots > 0.,
        );
        if attack > 0. && score > self.strike_score {
            self.strike_score = score;
            self.best.strike = path.to_vec();
        }
    }

    fn consider(&mut self, c: &Command, path: &[usize], queries: &mut crate::inspection::Queries) {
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
        } else if drew {
            // 暴击会掷骰，但输赢可能与骰点无关。面板仅用于筛选，必须由裁判完整枚举证明。
            if c.kind == "attack"
                && c.target_id.as_deref() == Some(self.base)
                && let Some(u) = c.unit_id.as_deref().and_then(|id| self.state.unit(id))
                && queries.attributes(self.state, u, self.catalog).attack
                    >= self.state.bases[3 - self.actor]
                && let Ok(d) =
                    crate::ai::distribution::distribution(self.state, c, 8, None, self.catalog)
                && !d.sampled
                && !d.outcomes.is_empty()
                && d.outcomes
                    .iter()
                    .all(|o| o.state.winner == Some(Winner::Side(self.actor)))
            {
                self.best.win = Some(c.clone());
                self.best.path = path.to_vec();
            } else if self.best.path.is_empty() && c.kind != "end" {
                self.best.path = path.to_vec();
            }
        }
    }

    fn useful(&self, c: &Command) -> bool {
        let s = self.state;
        let direct = c.target_id.as_deref() == Some(self.base);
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
                        || (!self.only_base
                            && path
                                .windows(2)
                                .all(|p| distance(p[1], self.at) < distance(p[0], self.at)));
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

// 内节点只试常见的直接攻城及覆盖基地的法术，绝不枚举完整动作树。
// 面板与距离只作廉价预筛。空概率带或完整概率分布证明后才可短路。
pub(crate) fn immediate_win(
    s: &State,
    catalog: &Catalog,
    queries: &mut crate::inspection::Queries,
) -> Option<Command> {
    if s.phase != "play" || !s.pending.is_empty() || s.summon_slots == -1. {
        return None;
    }
    let hp = s.bases[3 - s.active];
    let mut scan = Scan::new(s, catalog, s.active);
    let mut base_rc: Option<std::rc::Rc<str>> = None;
    for u in &s.units {
        if u.owner != s.active
            || u.side() != s.active
            || !u.live()
            || !matches!(u.mode.as_str(), "none" | "attack")
            || (!u.silenced && u.has("firelord"))
            || !crate::combat::cannon_ready(u, catalog)
        {
            continue;
        }
        // 在求完整属性（含移动力和圣者光环）前先做严格保守的射程与动作数上界预筛。
        let d = catalog.by_kind(&u.kind);
        if d.actions <= 0. && d.landmark.is_none() {
            continue;
        }
        if !u.has("3p") && !u.has("15") {
            let max_range = d.range
                + crate::model::extra_number(u, "rangeBonus")
                + f64::from(u.has("4"))
                + f64::from(u.weapon("u5") || u.weapon("s16"));
            if !cell_iter(u, u.at()).any(|p| distance(p, scan.at) <= max_range) {
                continue;
            }
        }
        let stats = queries.attributes(s, u, catalog);
        if stats.attack < hp
            || stats.actions <= 0.
            || !crate::combat::attacks_left(&stats)
            || !cell_iter(u, u.at()).any(|p| distance(p, scan.at) <= stats.range)
        {
            continue;
        }
        let mut c = Command::new("attack");
        c.unit_id = Some(u.id.as_str().into());
        c.target_id = Some(std::rc::Rc::clone(
            base_rc.get_or_insert_with(|| std::rc::Rc::from(scan.base)),
        ));
        if catalog.traits.signed(u) {
            c.mode = Some("damage".into());
        }
        scan.consider(&c, &[], queries);
        if scan.best.win.is_some() {
            return scan.best.win;
        }
    }
    if hp <= 20. {
        for card in s.hands[s.active]
            .iter()
            .filter(|c| c.kind.is("8") || c.kind.is("u9"))
        {
            for col in [false, true] {
                let mut c = Command::new("cast");
                c.card_id = Some(card.id.as_str().into());
                if card.kind.is("8") {
                    c.x = Some(scan.at.x - f64::from(col));
                    c.y = Some(scan.at.y.min(12.));
                } else if col {
                    c.mode = Some("column".into());
                    c.column = Some(scan.at.x);
                } else {
                    c.mode = Some("row".into());
                    c.row = Some(scan.at.y);
                }
                scan.consider(&c, &[], queries);
                if scan.best.win.is_some() {
                    return scan.best.win;
                }
            }
        }
    }
    None
}

impl Decoder {
    // 只探测刚落地的那枚棋子的首个可用攻击，后续按原搜索分配。不可跨过反应或换手。
    pub(crate) fn rush_attack(
        &mut self,
        s: &State,
        catalog: &Catalog,
        c: &Command,
    ) -> Result<Vec<usize>, String> {
        if s.phase != "play" || !s.pending.is_empty() {
            return Ok(vec![]);
        }
        let Some(u) = s.units.iter().rev().find(|u| {
            u.owner == s.active
                && u.kind.is("1")
                && u.charged_on_deploy
                && u.deployed_at == s.ply
                && Some(u.x) == c.x
                && Some(u.y) == c.y
        }) else {
            return Ok(vec![]);
        };
        let sources = self.front(s, catalog, 0)?;
        let Some(index) = sources
            .commands
            .iter()
            .position(|src| src.unit_id.as_deref() == Some(u.id.as_str()))
        else {
            return Ok(vec![]);
        };
        let source = sources.children[index];
        let actions = self.front(s, catalog, source)?;
        let mut choice = vec![];
        let mut best = None;
        for (id, a) in actions.children.into_iter().zip(actions.commands) {
            if a.kind != "attack" {
                continue;
            }
            let front = self.front(s, catalog, id)?;
            for (i, attack) in front.commands.iter().enumerate() {
                let Some(t) = attack
                    .target_id
                    .as_deref()
                    .and_then(|tid| crate::geometry::find_target(s, tid))
                else {
                    continue;
                };
                if t.unit.as_ref().map_or(t.owner, |v| v.side()) != 3 - u.owner {
                    continue;
                }
                let hp = t.unit.as_ref().map_or(s.bases[t.owner], |v| v.hp);
                let lethal = hp <= self.queries.attributes(s, u, catalog).attack;
                let score = (lethal, t.unit.is_none(), -hp);
                if best.is_none_or(|v| score > v) {
                    best = Some(score);
                    let target = front.children[i];
                    choice = vec![source, id, target];
                    if !front.leaves[i] {
                        choice.push(self.front(s, catalog, target)?.children[0]);
                    }
                }
            }
        }
        Ok(choice)
    }

    pub(crate) fn tactics(&mut self, s: &State, catalog: &Catalog) -> Result<Tactics, String> {
        if s.phase != "play" && s.pending.is_empty() {
            return Ok(Tactics::default());
        }
        let actor = crate::runtime::viewer(s);
        let mut scan = Scan::new(s, catalog, actor);
        scan.best.rush = s
            .units
            .iter()
            .rev()
            .find(|u| {
                u.owner == actor
                    && u.kind.is("1")
                    && u.charged_on_deploy
                    && u.deployed_at == s.ply
                    && u.mode == "none"
                    && u.operations == 0.
            })
            .map(|u| u.id.clone());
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
                    let stats = self.queries.attributes(s, u, catalog);
                    let range = stats.range;
                    cell_iter(u, u.at()).any(|at| distance(at, scan.at) <= range)
                        || scan.best.rush.as_deref() == Some(u.id.as_str())
                        || u.shots > 0.
                        || (stats.attack > 0.
                            && !scan.strike_score.1
                            && s.units.iter().any(|v| {
                                v.side() == 3 - actor
                                    && v.hp <= stats.attack
                                    && cell_iter(u, u.at()).any(|a| {
                                        cell_iter(v, v.at()).any(|b| distance(a, b) <= range)
                                    })
                            }))
                } else {
                    scan.useful(c)
                }
            });
            if possible {
                scan.only_base = false;
                scan.detour = self.nodes[p]
                    .command
                    .unit_id
                    .as_deref()
                    .and_then(|id| s.unit(id))
                    .filter(|u| u.weapon("u28"))
                    .and_then(|u| {
                        let t = crate::geometry::find_target(s, scan.base)?;
                        let range = self.queries.attributes(s, u, catalog).range;
                        let route = crate::geometry::attack_path(s, u, &t, range, None, false)?;
                        // 单格来源的所有最短路都在起点与基地的矩形内。若不会穿过敌方或
                        // 中立占位，则只会命中同一基地，来向无关。沿用原邻格顺序的首条
                        // 见证，仍由裁判结算；只缩减战术扫描，不裁剪策略可展开的合法路径。
                        let length = distance(u.at(), scan.at);
                        scan.only_base = u.size == 1.
                            && route.len() as f64 == length + 1.
                            && !s.pieces().any(|v| {
                                v.side() != u.owner
                                    && cell_iter(v, v.at()).any(|p| {
                                        distance(u.at(), p) + distance(p, scan.at) == length
                                    })
                            });
                        Some(route)
                    });
                self.scan_tactics(&mut scan, &mut vec![p])?;
                if scan.best.win.is_some() {
                    break;
                }
            }
        }
        if scan.best.win.is_none() && s.pending.is_empty() {
            scan.best.blocks = self.blocking_paths(s, catalog)?;
        }
        Ok(scan.best)
    }

    fn scan_tactics(&mut self, scan: &mut Scan, path: &mut Vec<usize>) -> Result<(), String> {
        let f = self.front(scan.state, scan.catalog, *path.last().unwrap())?;
        for ((id, c), leaf) in f.children.into_iter().zip(f.commands).zip(f.leaves) {
            path.push(id);
            if leaf {
                if c.kind == "end" {
                    scan.best.end = path.clone();
                }
                scan.area(&c, path);
                scan.strike(&c, path, &mut self.queries);
            }
            let useful = scan.useful(&c);
            if leaf && useful {
                if c.path.as_ref().is_none_or(|p| p.last() == Some(&scan.at)) {
                    scan.consider(&c, path, &mut self.queries);
                }
            } else if !leaf && (useful || (c.kind == "attack" && c.path.is_none())) {
                // 指定来向的攻击还差最后一层，不能把未完成的目标当作可执行命令。
                self.scan_tactics(scan, path)?;
            }
            path.pop();
            if scan.best.win.is_some() {
                break;
            }
        }
        Ok(())
    }

    // 仅查同牌同格的另一种合法部署方式。落点探索由搜索复用已展开的前缀。
    pub(crate) fn deployment_pair(
        &mut self,
        s: &State,
        catalog: &Catalog,
        source: usize,
        c: &Command,
    ) -> Result<Option<Vec<usize>>, String> {
        let actions = self.front(s, catalog, source)?;
        for (id, cmd) in actions.children.into_iter().zip(actions.commands) {
            if cmd.kind != "deploy" || cmd.card_id != c.card_id || cmd.charge == c.charge {
                continue;
            }
            let points = self.front(s, catalog, id)?;
            if let Some(i) = points
                .commands
                .iter()
                .position(|v| (v.x, v.y) == (c.x, c.y))
            {
                return Ok(Some(vec![source, id, points.children[i]]));
            }
        }
        Ok(None)
    }
}
