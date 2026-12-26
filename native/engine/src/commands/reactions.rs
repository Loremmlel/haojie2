use crate::combat::{Options, perform};
use crate::damage::{Source, damage, kill, protected};
use crate::geometry::{PlacementQuery, PointAttackQuery, Target, attack_path, can_place};
use crate::model::{Catalog, Command, Failure, Point, State, ensure};
use crate::resolution::{Resolution, add_unit, template};
use crate::shrines::point;
use crate::stats::stats;
use serde_json::json;

impl State {
    /// 反应持有触发时的独立来源。优先级只在入队时生效，读档不重排历史队列。
    pub(crate) fn enqueue_reaction(&mut self, reaction: crate::model::Reaction) {
        if crate::command::reaction_preempts(&reaction.kind) {
            self.pending.insert(0, reaction);
        } else {
            self.pending.push(reaction);
        }
    }
}

/// 与 TS hutSpawnPoints 共用规则顺序；同一公开局面的参数树可复用落点结果。
pub fn hut_points(s: &State, r: &crate::model::Reaction, catalog: &Catalog) -> Vec<Point> {
    let Some(hut) = s.units.iter().find(|u| r.source.id == u.id) else {
        return vec![];
    };
    let owner = r.owner;
    if hut.silenced || hut.owner != owner || hut.max_hp < 10.0 {
        return vec![];
    }
    let ghost = template(s, "20", owner, Point { x: 1.0, y: 1.0 }, "preview", catalog);
    // 整个点域共享当前占位和射程场。下一次反应须按扣费、离场和新随从重新计算。
    let occupied = PlacementQuery::new(s);
    let reachable = PointAttackQuery::new(s, hut, stats(s, hut, catalog).range);
    crate::geometry::all_cells()
        .filter(|&p| reachable.has(p) && occupied.can_place(s, &ghost, p, catalog))
        .collect()
}
pub fn prepare_hut(
    s: &State,
    r: &crate::model::Reaction,
    c: &Command,
    destinations: &[Point],
) -> Result<(), Failure> {
    let Some(hut) = s.units.iter().find(|u| r.source.id == u.id) else {
        return Ok(());
    };
    if destinations.is_empty() {
        return Ok(());
    }
    if c.x.is_none() {
        return ensure(!hut.has("citadel"), "王城死亡召唤必须选择合法落点。");
    }
    let to = point(c)?;
    ensure(
        destinations.contains(&to),
        "小屋召唤须在其范围内的合法空地。",
    )?;
    ensure(hut.max_hp >= 10.0, "小屋生命上限不足。")
}
/// 从权威队首反应读取来源和固定目标，不信任命令替换目标；修改外层命令副本。
/// 小屋/死亡射击/弹出可继续排队；结束效果的最后一个反应完成后才切换实际回合。
pub fn react(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    ensure(!s.pending.is_empty(), "没有待结算反应。")?;
    let r = s.pending.remove(0);
    let source = r.source.fork();
    let owner = r.owner;
    match r.kind.as_str() {
        "bounce" => crate::movement::rush::bounce(s, &source.id, c, catalog, ctx)?,
        "hit-pull" => {
            if c.mode.as_deref() == Some("pull") {
                let u = s.unit(&source.id).cloned();
                let victim = r.target_id.as_deref().and_then(|id| s.unit(id)).cloned();
                let pair = u.zip(victim).filter(|(u, v)| {
                    !catalog.traits.hook_immune(v)
                        && u.owner == owner
                        && !u.silenced
                        && v.side() != owner
                });
                let destination = pair.and_then(|(u, v)| {
                    let to = Point {
                        x: u.x,
                        y: if u.owner == 1 {
                            u.y + u.size
                        } else {
                            u.y - v.size
                        },
                    };
                    can_place(s, &v, to, catalog).then_some((u, v, to))
                });
                let (u, v, to) = destination.ok_or(Failure::Invalid(
                    "原命中目标或来源已失效，或身前没有合法完整落位。",
                ))?;
                if !protected(
                    s,
                    &Target::from(&v),
                    &Source::new(&u, "skill"),
                    catalog,
                    ctx,
                )? {
                    ctx.emit(s,json!({"type":"move","action":"pull","stage":"trigger","from":v.actor_event(),"to":to,"unitId":v.id,"owner":v.owner}),None);
                    let v = s.unit_mut(&v.id).unwrap();
                    v.x = to.x;
                    v.y = to.y;
                }
            }
        }
        "hut-spawn" => {
            let destinations = hut_points(s, &r, catalog);
            prepare_hut(s, &r, c, &destinations)?;
            if let Some(hut) = s.unit(&source.id).cloned()
                && !destinations.is_empty()
            {
                if c.x.is_none() {
                    ctx.emit(
                        s,
                        json!({"type":"skill","owner":owner,"text":"放弃召唤"}),
                        None,
                    );
                } else {
                    let to = point(c)?;
                    add_unit(s, "20", owner, to, catalog, ctx)?;
                    let u = s.unit_mut(&hut.id).unwrap();
                    u.max_hp = (u.max_hp - 10.0).max(0.0);
                    u.hp = u.hp.min(u.max_hp);
                    let u = u.clone();
                    if u.hp <= 0.0 {
                        kill(s, &u, &Source::new(&u, "sacrifice"), catalog, ctx)?;
                    }
                }
            }
        }
        "death-shot" | "reflect" => {
            if let Some(target) = c.target_id.as_ref().filter(|id| !id.is_empty()) {
                let t = crate::geometry::find_target(s, target)
                    .ok_or(Failure::Invalid("请选择有效的目标。"))?;
                if r.kind == "death-shot" {
                    perform(
                        s,
                        &source,
                        &t,
                        &Options {
                            reactive: true,
                            unlimited: true,
                            ..Default::default()
                        },
                        catalog,
                        ctx,
                    )?;
                } else {
                    ensure(
                        t.unit
                            .as_ref()
                            .map(|u| u.side() != owner)
                            .unwrap_or(t.owner != owner),
                        "伤害转化只能指向敌方或中立。",
                    )?;
                    let path = attack_path(
                        s,
                        &source,
                        &t,
                        stats(s, &source, catalog).range,
                        None,
                        false,
                    )
                    .ok_or(Failure::Invalid("目标不在伤害转化器范围内。"))?;
                    ctx.emit(s,json!({"type":"attack","from":source.actor_event(),"to":t.actor(),"path":path,"owner":owner,"text":"伤害转化"}),None);
                    damage(
                        s,
                        &t,
                        r.amount,
                        &Source::new(&source, "reflect"),
                        catalog,
                        ctx,
                    )?;
                }
            } else {
                ctx.emit(
                    s,
                    json!({"type":"skill","owner":owner,"text":"放弃效果"}),
                    None,
                );
            }
        }
        _ => return Err(Failure::Unsupported("reaction-kind")),
    }
    if s.pending.is_empty() && s.summon_slots == -1.0 && s.bases[1] > 0.0 && s.bases[2] > 0.0 {
        crate::lifecycle::switch(s, catalog, ctx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};

    #[test]
    fn hut_points_match_individual_placement_and_paths_in_board_order() {
        for owner in [1, 2] {
            for kind in ["u22", "citadel"] {
                let (catalog, mut s) = play_state(19);
                let hut = place_unit(&mut s, kind, owner, 3., 5., "hut", &catalog);
                if kind == "citadel" {
                    hut.size = 2.;
                }
                let r = crate::model::Reaction::new("hut-spawn", hut, 0.);
                place_unit(&mut s, "wall", 3 - owner, 5., 5., "wall", &catalog);
                place_unit(&mut s, "23", owner, 7., 8., "loner", &catalog);
                place_unit(&mut s, "u25", owner, 2., 8., "a", &catalog);
                place_unit(&mut s, "u25", owner, 2., 8., "b", &catalog);
                place_unit(&mut s, "grave", 3 - owner, 4., 7., "grave", &catalog);
                let runner = place_unit(&mut s, "u12p", 1, 4., 7., "runner", &catalog);
                runner.mode = "move".into();
                runner.moves = 1.;
                s.landmarks = Some(vec![template(
                    &s,
                    "s1",
                    3 - owner,
                    Point { x: 3., y: 4. },
                    "land",
                    &catalog,
                )]);
                for bonus in [-3.5, 0.5, 20.] {
                    s.unit_mut("hut").unwrap().range_bonus = bonus;
                    let hut = s.unit("hut").unwrap();
                    let range = stats(&s, hut, &catalog).range;
                    let expected: Vec<_> = crate::geometry::all_cells()
                        .filter(|&at| {
                            let ghost = template(&s, "20", owner, at, "preview", &catalog);
                            can_place(&s, &ghost, at, &catalog)
                                && attack_path(
                                    &s,
                                    hut,
                                    &crate::geometry::point_target(at),
                                    range,
                                    None,
                                    false,
                                )
                                .is_some()
                        })
                        .collect();
                    assert_eq!(hut_points(&s, &r, &catalog), expected);
                }
            }
        }
    }
}
