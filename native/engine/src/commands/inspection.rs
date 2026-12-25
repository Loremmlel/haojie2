//! 对应 TS inspectionQueries。每个实例只服务一个不可变局面，缓存成功与规则拒绝；不保存正式 RNG。
use crate::model::{Catalog, Command, Failure, Kind, Point, State, Unit};
use crate::stats::Stats;
use crate::{abilities, combat, geometry, lifecycle, movement, preparation, reactions};
use rustc_hash::FxHashMap as HashMap;
use std::cell::OnceCell;
use std::rc::Rc;

type Id = Option<Rc<str>>;
type SkillKey = (Id, Option<Kind>);
type ChargeKey = (Id, Option<Kind>, Option<String>);

#[derive(Default)]
pub struct Queries {
    pub attacks: geometry::AttackQuery,
    // 只读原局面的实体地址作键；临时能力/模式投影不能写入这份属性缓存。
    attributes: HashMap<*const Unit, Rc<Stats>>,
    transit: OnceCell<Option<String>>,
    moves: HashMap<Id, Result<movement::MoveSource, Failure>>,
    attackers: HashMap<Id, Result<(Unit, Rc<Stats>), Failure>>,
    charges: HashMap<ChargeKey, Result<(), Failure>>,
    skills: HashMap<SkillKey, Result<abilities::SkillInspection, Failure>>,
    deployments: HashMap<Id, Result<Unit, Failure>>,
    hut: OnceCell<Vec<Point>>,
    deterministic_attacks: OnceCell<bool>,
}

impl Queries {
    pub fn attributes(&mut self, s: &State, u: &Unit, catalog: &Catalog) -> Rc<Stats> {
        let attacks = &mut self.attacks;
        Rc::clone(
            self.attributes
                .entry(u as *const Unit)
                .or_insert_with(|| Rc::new(crate::stats::stats_with_attacks(s, u, catalog, attacks))),
        )
    }
    fn stage(&self, s: &State, c: &Command, catalog: &Catalog) -> Result<(), Failure> {
        movement::stage_with_transit(s, c, || {
            self.transit
                .get_or_init(|| movement::transit(s, catalog).map(str::to_owned))
                .clone()
        })
    }

    // 部署点域每个落点都是完整命令。搜索见证可以在第二个落点停下。
    pub(crate) fn deployment_cells<'a>(
        &'a mut self,
        s: &'a State,
        c: &Command,
        catalog: &'a Catalog,
    ) -> Result<impl DoubleEndedIterator<Item = Point> + 'a, Failure> {
        self.stage(s, c, catalog)?;
        let query = s.units.placement();
        let ghost = self
            .deployments
            .entry(c.card_id.clone())
            .or_insert_with(|| {
                let card = preparation::deploy_card(s, c, catalog)?;
                Ok(crate::resolution::template(
                    s,
                    &card.kind.key(),
                    s.active,
                    Point { x: 1.0, y: 1.0 },
                    "preview",
                    catalog,
                ))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let rows = query.rows_mask()[s.active];
        let row_filter = !ghost.has("u27")
            && ghost.size == 1.0
            && catalog.by_kind(&ghost.kind).landmark.is_none()
            && s.landmarks().is_empty();
        Ok((1..=13)
            .filter(move |&y| !row_filter || rows & (1 << y) != 0)
            .flat_map(|y| {
                (1..=9).map(move |x| Point {
                    x: x as f64,
                    y: y as f64,
                })
            })
            .filter(move |&at| query.can_deploy(s, ghost, at, catalog)))
    }

    /// 快速判定是否存在至少一个合法部署格；二号方自底向上扫描以尽快命中己方部署行。
    pub(crate) fn has_deployment_cell(
        &mut self,
        s: &State,
        c: &Command,
        catalog: &Catalog,
    ) -> Result<bool, Failure> {
        let mut cells = self.deployment_cells(s, c, catalog)?;
        Ok(if s.active == 2 {
            cells.next_back().is_some()
        } else {
            cells.next().is_some()
        })
    }

    fn move_source(
        &mut self,
        s: &State,
        c: &Command,
        catalog: &Catalog,
    ) -> Result<&movement::MoveSource, Failure> {
        self.moves
            .entry(c.unit_id.clone())
            .or_insert_with(|| {
                let u = movement::actor(s, c, catalog)?;
                movement::move_source(s, u.fork(), catalog)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// 非穿透普通攻击通过 prepare_inspection 后不会再触发规则拒绝，可直接判定合法性。
    pub(crate) fn attack_legal(
        &mut self,
        s: &State,
        actor: usize,
        c: &Command,
        catalog: &Catalog,
    ) -> Result<Option<bool>, String> {
        if !crate::options::permitted_command(s, actor, c) {
            return Ok(Some(false));
        }
        match self.stage(s, c, catalog) {
            Ok(()) => {}
            Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => return Ok(Some(false)),
            Err(Failure::Uncertain) => return Ok(None),
            Err(Failure::Unsupported(r)) => {
                return Err(format!("unsupported rule inspection: {r}"));
            }
        }
        let raw_attributes = &mut self.attributes;
        let attacks = &mut self.attacks;
        let (u, attributes) = match self.attackers.entry(c.unit_id.clone()).or_insert_with(|| {
            combat::projected_attacker(s, c, catalog, |raw| {
                Rc::clone(raw_attributes.entry(raw as *const Unit).or_insert_with(|| {
                    Rc::new(crate::stats::stats_with_attacks(s, raw, catalog, attacks))
                }))
            })
        }) {
            Ok(pair) => pair,
            Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => return Ok(Some(false)),
            Err(Failure::Uncertain) => return Ok(None),
            Err(Failure::Unsupported(r)) => {
                return Err(format!("unsupported rule inspection: {r}"));
            }
        };
        let deterministic_attacks = &self.deterministic_attacks;
        match combat::prepare_inspection(s, c, u, catalog, &mut self.attacks, attributes, || {
            *deterministic_attacks.get_or_init(|| combat::deterministic_attack_position(s))
        }) {
            Ok(None) => Ok(Some(true)),
            Ok(Some(prepared)) if !prepared.can_pierce() && !u.piercing() => Ok(Some(true)),
            Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => Ok(Some(false)),
            Err(Failure::Uncertain) if !u.piercing() => Ok(Some(true)),
            Ok(Some(_)) | Err(Failure::Uncertain) => Ok(None),
            Err(Failure::Unsupported(r)) => Err(format!("unsupported rule inspection: {r}")),
        }
    }

    /// 与 TS points 共用来源和精确落点判定；false 表示冲撞仍须完整预检。
    pub fn points(
        &mut self,
        s: &State,
        c: &Command,
        catalog: &Catalog,
    ) -> Result<Option<Vec<(Point, bool)>>, Failure> {
        if c.kind != "move" && c.kind != "deploy" && c.kind != "skill" && c.kind != "cast" {
            return Ok(None);
        }
        if c.kind == "deploy" {
            return Ok(Some(
                self.deployment_cells(s, c, catalog)?
                    .map(|at| (at, true))
                    .collect(),
            ));
        }
        self.stage(s, c, catalog)?;
        if c.kind == "cast" {
            return crate::spells::points(s, c, catalog);
        }
        if c.kind == "skill" {
            let kind = match &c.ability {
                Some(kind) => kind,
                None => {
                    &s.unit(c.unit_id.as_deref().unwrap_or(""))
                        .ok_or(Failure::Invalid("请选择仍在场上的随从。"))?
                        .kind
                }
            };
            if !kind.is("u19") && !kind.is("19") && !kind.is("u24") {
                return Ok(None);
            }
            return self
                .skills
                .entry((c.unit_id.clone(), c.ability.clone()))
                .or_insert_with(|| abilities::prepare_inspection(s, c, catalog))
                .as_mut()
                .map_err(|error| error.clone())?
                .points(c, catalog);
        }
        let source = self.move_source(s, c, catalog)?;
        Ok(Some(movement::move_points(
            s,
            source,
            catalog,
            s.units.placement(),
        )?))
    }
    pub fn inspect(&mut self, s: &State, c: &Command, catalog: &Catalog) -> Result<(), Failure> {
        self.stage(s, c, catalog)?;
        match c.kind.as_str() {
            "deploy" => {
                preparation::prepare_deploy(s, c, catalog)?;
                return Ok(());
            }
            "equip" => {
                preparation::prepare_equip(s, c, catalog)?;
                return Ok(());
            }
            "finish-mode" => return movement::prepare_finish(s, c, catalog),
            "charge" => {
                return self
                    .charges
                    .entry((c.unit_id.clone(), c.ability.clone(), c.mode.clone()))
                    .or_insert_with(|| preparation::prepare_charge(s, c, catalog).map(|_| ()))
                    .clone();
            }
            "move" => {
                let to = crate::shrines::point(c).or_else(|error| {
                    // 正式入口先检查行动者，再检查坐标，最后才验证移动模式和资源。
                    movement::actor(s, c, catalog)?;
                    Err(error)
                })?;
                let source = self.move_source(s, c, catalog)?;
                if movement::move_contains(s, source, to, catalog, s.units.placement())? {
                    return Ok(());
                }
            }
            "skill" => {
                abilities::skill_coordinate(s, c)?;
                if self
                    .skills
                    .entry((c.unit_id.clone(), c.ability.clone()))
                    .or_insert_with(|| abilities::prepare_inspection(s, c, catalog))
                    .as_mut()
                    .map_err(|e| e.clone())?
                    .inspect(c, catalog)?
                {
                    return Ok(());
                }
            }
            "cast" => {
                if crate::spells::prepare_inspection(s, c, catalog)? {
                    return Ok(());
                }
            }
            "attack" => {
                let raw_attributes = &mut self.attributes;
                let attacks = &mut self.attacks;
                let (u, attributes) =
                    self.attackers
                        .entry(c.unit_id.clone())
                        .or_insert_with(|| {
                            combat::projected_attacker(s, c, catalog, |raw| {
                                Rc::clone(raw_attributes.entry(raw as *const Unit).or_insert_with(
                                    || {
                                        Rc::new(crate::stats::stats_with_attacks(
                                            s, raw, catalog, attacks,
                                        ))
                                    },
                                ))
                            })
                        })
                        .as_ref()
                        .map_err(Clone::clone)?;
                // 同批预检复用模式选择原时点的属性；正式结算和连锁攻击仍按自身状态计算。
                let Some(prepared) = combat::prepare_inspection(
                    s,
                    c,
                    u,
                    catalog,
                    &mut self.attacks,
                    attributes,
                    || {
                        *self
                            .deterministic_attacks
                            .get_or_init(|| combat::deterministic_attack_position(s))
                    },
                )?
                else {
                    return Ok(());
                };
                return combat::apply_prepared(s, c, catalog, true, Some(prepared)).map(|_| ());
            }
            "react" => {
                if let Some(r) = s.pending.first().filter(|r| r.kind == "hut-spawn") {
                    let points = self
                        .hut
                        .get_or_init(|| reactions::hut_points(s, r, catalog));
                    reactions::prepare_hut(s, r, c, points)?;
                }
            }
            "summon" => {
                preparation::prepare_summon(s, c)?;
                // 对应 TS：未自选时，共同资格后必先进入首次随机边界。
                if c.chosen_kind.is_none() {
                    return Err(Failure::Uncertain);
                }
            }
            "extra-summon" => {
                preparation::prepare_extra(s, c)?;
                if c.chosen_kind.is_none() {
                    return Err(Failure::Uncertain);
                }
            }
            "reroll" => {
                preparation::prepare_reroll(s, c, catalog)?;
                if c.chosen_kind.is_none() {
                    return Err(Failure::Uncertain);
                }
            }
            "end" => {
                lifecycle::prepare_end(s, catalog)?;
                if lifecycle::end_is_deterministic(s) {
                    return Ok(());
                }
            }
            "clock" => {
                crate::shrines::prepare_clock(s, c, catalog)?;
            }
            "begin" | "skip-synthesis" => {
                preparation::prepare_phase(s, &c.kind)?;
                return Ok(());
            }
            "finish-shrine-setup" => preparation::prepare_phase(s, &c.kind)?,
            _ => {}
        }
        // 攻击、技能、反应、冲撞和随机边界仍由相同完整规则结算，不能拿公共资格代替后果。
        crate::command::execute(s, c, catalog, true).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};
    use serde_json::json;

    #[test]
    fn deployment_witness_and_enumeration_match_individual_inspection_for_both_sides() {
        for side in [1, 2] {
            let (catalog, mut s) = play_state(172);
            s.active = side;
            s.hands[side].push(serde_json::from_value(json!({"id":"card","kind":1})).unwrap());
            let mut deploy = Command::new("deploy");
            deploy.card_id = Some("card".into());
            for blocked in [false, true] {
                if blocked {
                    for (i, p) in geometry::all_cells().enumerate() {
                        place_unit(&mut s, "1", side, p.x, p.y, &format!("u{i}"), &catalog);
                    }
                }
                let mut queries = Queries::default();
                let expected: Vec<_> = geometry::all_cells()
                    .filter(|p| {
                        let mut candidate = deploy.clone();
                        candidate.x = Some(p.x);
                        candidate.y = Some(p.y);
                        preparation::prepare_deploy(&s, &candidate, &catalog).is_ok()
                    })
                    .collect();
                assert_eq!(expected.is_empty(), blocked);
                assert_eq!(
                    queries.has_deployment_cell(&s, &deploy, &catalog).unwrap(),
                    !blocked
                );
                let cells = queries.deployment_cells(&s, &deploy, &catalog).unwrap();
                assert_eq!(cells.collect::<Vec<_>>(), expected);
            }
        }
    }

    #[test]
    fn move_preview_keeps_actor_coordinate_and_mode_error_order_after_enumeration() {
        let (catalog, mut s) = play_state(173);
        place_unit(&mut s, "1", 1, 4., 4., "mover", &catalog);
        place_unit(&mut s, "1", 1, 5., 4., "busy", &catalog).mode = "attack".into();
        place_unit(&mut s, "1", 2, 6., 4., "other", &catalog);
        let mut queries = Queries::default();
        for id in ["mover", "busy", "other", "missing"] {
            let mut c = Command::new("move");
            c.unit_id = Some(id.into());
            assert_eq!(queries.points(&s, &c, &catalog).is_ok(), id == "mover");
            for x in [None, Some(4.5), Some(4.)] {
                c.x = x;
                c.y = Some(5.);
                let expected = movement::prepare_move(&s, &c, &catalog).map(|_| ());
                let actual = queries.inspect(&s, &c, &catalog);
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{id} {x:?}");
            }
        }
    }

    #[test]
    fn raw_attributes_share_root_and_attack_without_crossing_state_or_projection() {
        let (catalog, mut state) = play_state(731280049);
        let source = place_unit(&mut state, "26", 1, 4.0, 4.0, "source", &catalog);
        source.kills = 1.0;
        source.extra.insert("extraOperations".into(), json!(1));
        place_unit(&mut state, "1", 2, 4.0, 5.0, "victim", &catalog).hp = 1.0;
        place_unit(&mut state, "20", 2, 5.0, 4.0, "runner", &catalog);
        place_unit(&mut state, "2", 1, 3.0, 4.0, "healer", &catalog);
        let attack = crate::stats::stats(&state, state.unit("source").unwrap(), &catalog).attack;
        state.unit_mut("runner").unwrap().hp = attack + 1.0;
        let before = serde_json::to_value(&state).unwrap();
        let mut queries = Queries::default();
        let source = state.unit("source").unwrap();
        let original = queries.attributes(&state, source, &catalog);
        let mut kill = Command::new("attack");
        kill.unit_id = Some(Rc::from("source"));
        kill.target_id = Some(Rc::from("victim"));
        let mut probe = kill.clone();
        probe.target_id = Some(Rc::from("runner"));
        let mut invalid = probe.clone();
        invalid.mode = Some("invalid".into());
        for command in [&probe, &kill, &invalid, &probe] {
            let expected = crate::command::execute(&state, command, &catalog, true).map(|_| ());
            assert_eq!(
                format!("{:?}", queries.inspect(&state, command, &catalog)),
                format!("{expected:?}"),
            );
        }
        let projected = queries
            .attackers
            .get(&kill.unit_id)
            .unwrap()
            .as_ref()
            .unwrap();
        assert!(Rc::ptr_eq(&original, &projected.1));
        assert_eq!(queries.attributes.len(), 1);
        assert!(
            queries
                .attributes
                .keys()
                .all(|key| state.pieces().any(|u| std::ptr::eq(*key, u)))
        );

        let next = crate::command::apply_runtime(&state, &kill, &catalog).unwrap();
        let mut next_queries = Queries::default();
        let changed = next_queries.attributes(&next, next.unit("source").unwrap(), &catalog);
        assert_eq!(changed.attack, original.attack + 5.0);
        assert!(!Rc::ptr_eq(&original, &changed));
        assert!(matches!(
            next_queries.inspect(&next, &probe, &catalog),
            Err(Failure::Uncertain)
        ));
        assert!(queries.inspect(&state, &probe, &catalog).is_ok());
        assert_eq!(serde_json::to_value(&state).unwrap(), before);
    }
}
