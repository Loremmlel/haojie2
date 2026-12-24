//! 实际回合与个人时钟分别推进。结束效果保留反应队列，清空后才切换玩家。
use crate::damage::{Source, alive, area_damage, damage, freeze, heal, kill};
use crate::geometry::{PlacementQuery, Target, all_cells, covers, empty_for, find_target, targets};
use crate::model::{Catalog, Failure, Point, State, Unit, ensure, number};
use crate::preparation::{hand, hand_mut};
use crate::resolution::{Resolution, faction, reset_unit, template};
use crate::stats::prune_siphons;
use serde_json::json;

pub fn stored(catalog: &Catalog, k: &str) -> bool {
    let d = &catalog[k];
    d.spell.is_some() || d.weapon.is_some() || d.aura || d.tier == "shrine"
}
pub fn ice_marks(
    s: &mut State,
    only: Option<&str>,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    for mark in s.ice_marks.clone().iter() {
        if only.is_some_and(|id| mark.source_id != id) {
            continue;
        }
        let u = s.units.iter().find(|u| mark.source_id == u.id).cloned();
        if u.as_ref().is_some_and(|u| mark.due > s.ply + u.offset) {
            continue;
        }
        s.ice_marks.retain(|m| m.id != mark.id);
        let Some(u) = u.filter(|u| !u.silenced) else {
            continue;
        };
        ctx.token += 1;
        let p = Point {
            x: mark.x,
            y: mark.y,
        };
        if let Some(v) = s
            .units
            .iter()
            .find(|v| covers(v, p))
            .filter(|v| v.side() != u.owner)
            .cloned()
        {
            freeze(
                s,
                &Target::from(&v),
                &Source::new(&u, "skill"),
                5.0,
                catalog,
                ctx,
            )?;
        }
    }
    Ok(())
}
pub fn advance(
    s: &mut State,
    id: &str,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let ply = s.ply;
    let u = s.unit_mut(id).unwrap();
    u.offset += 2.0;
    reset_unit(ply, u);
    let u = u.clone();
    ice_marks(s, Some(id), catalog, ctx)?;
    ctx.emit(
        s,
        json!({"type":"skill","to":u.actor_event(),"owner":u.owner,"text":"独立推进回合"}),
        Some(format!(
            "{}提前进入自己的下一回合",
            catalog.by_kind(&u.kind).name
        )),
    );
    Ok(())
}
pub fn begin(s: &mut State, catalog: &Catalog, ctx: &mut Resolution) -> Result<(), Failure> {
    let owner = s.active;
    let key = owner.to_string();
    s.turns[owner] += 1.0;
    crate::shrines::rebuild(s, catalog, ctx);
    for old in s.units.clone() {
        let ply = s.ply;
        let u = s.unit_mut(&old.id).unwrap();
        let offset = u.offset;
        u.effects
            .retain(|e| e.until > ply + if e.global == Some(true) { 0.0 } else { offset });
        let u = u.clone();
        if u.extra.get("expiresAt").is_some_and(|v| number(v) <= ply) {
            kill(s, &u, &Source::effect(0, "expire"), catalog, ctx)?;
        }
        if old.owner == owner
            && let Some(u) = s.unit_mut(&old.id)
        {
            reset_unit(ply, u);
        }
    }
    for effects in s.base_effects.values_mut() {
        effects.retain(|e| e.until > s.ply);
    }
    for c in hand(s).to_vec() {
        if c.expires_at.is_some_and(|v| v <= s.turns[owner]) {
            ctx.emit(
                s,
                json!({"type":"skill","owner":owner,"text":"储存到期"}),
                Some(format!("{}已过期", catalog[&c.kind.key()].name)),
            );
        }
    }
    let turn = s.turns[owner];
    hand_mut(s).retain(|c| c.expires_at.is_none_or(|v| v > turn));
    for h in s.hazards.clone().iter() {
        if h.due > s.ply {
            continue;
        }
        s.hazards.retain(|v| v.id != h.id);
        ctx.token += 1;
        let owner = h.owner;
        let hit = |p: Point| {
            if h.axis == "row" {
                p.y == h.line
            } else {
                p.x == h.line
            }
        };
        let victims: Vec<_> = targets(s)
            .into_iter()
            .filter(|t| {
                t.unit.as_ref().map(Unit::side).unwrap_or(t.owner) != owner
                    && t.footprint().into_iter().any(&hit)
            })
            .collect();
        let prev = ctx.replace_facts(|| json!({"action":"storm","stage":"trigger","ability":"u9","actor":find_target(s,&format!("base-{owner}")).unwrap().actor(),"area":all_cells().filter(|p|hit(*p)).collect::<Vec<_>>()}));
        ctx.emit(
            s,
            json!({"type":"skill","owner":owner,"text":"烈焰风暴 · 再临"}),
            None,
        );
        area_damage(
            s,
            &victims,
            |p| if hit(p) { 20.0 } else { 0.0 },
            &Source::effect(owner, "spell"),
            catalog,
            ctx,
        )?;
        ctx.facts = prev;
    }
    ice_marks(s, None, catalog, ctx)?;
    if !s.deploy_rows.is_null() {
        s.deploy_rows[key.clone()] = json!(crate::geometry::deployment_rows(s, owner));
    }
    prune_siphons(s, catalog);
    s.phase = if crate::synthesis::available(s, catalog) {
        "synthesis"
    } else {
        "summon"
    }
    .into();
    s.summon_slots = 2.0 + s.bonus[owner];
    s.bonus[owner] = 0.;
    if s.mode.as_deref() == Some("shrine") {
        s.regular_summons = Some(2.).into();
    }
    crate::movement::sync_banners(s, catalog);
    crate::shrines::capture_clock(s);
    ctx.emit(s,json!({"type":"turn","owner":owner,"text":format!("{} · {}",faction(owner),if s.phase=="synthesis"{"合成阶段"}else{"召唤阶段"})}),Some(format!("{}第{}回合开始，可召唤{}次",faction(owner),s.turns[owner],s.summon_slots)));
    Ok(())
}
pub fn switch(s: &mut State, catalog: &Catalog, ctx: &mut Resolution) -> Result<(), Failure> {
    s.active = 3 - s.active;
    s.ply += 1.0;
    begin(s, catalog, ctx)
}
pub fn prepare_end(s: &State, catalog: &Catalog) -> Result<Vec<crate::model::Card>, Failure> {
    ensure(s.phase == "play", "请先完成召唤并进入行动阶段。")?;
    for u in &s.units {
        ensure(
            !(u.has("u12") || u.has("u12p")) || u.mode != "move" || empty_for(s, u, catalog),
            "冲撞棋子必须离开棋子、地标或基地占位后才能结束回合。",
        )?;
    }
    let discarded = hand(s)
        .iter()
        .filter(|c| !stored(catalog, &c.kind.key()))
        .cloned()
        .collect::<Vec<_>>();
    let places = std::cell::OnceCell::new();
    for c in &discarded {
        let k = c.kind.key();
        let ghost = template(
            s,
            &k,
            s.active,
            Point { x: 1.0, y: 1.0 },
            "preview",
            catalog,
        );
        let places = places.get_or_init(|| PlacementQuery::new(s));
        let rows = places.rows_mask()[s.active];
        let row_filter =
            !ghost.has("u27") && catalog.by_kind(&ghost.kind).landmark.is_none() && s.landmarks().is_empty();
        let found = if s.active == 2 {
            (1..=13).rev().any(|y| {
                (!row_filter || ghost.size > 1.0 || rows & (1 << y) != 0)
                    && (1..=9).any(|x| {
                        places.can_deploy(
                            s,
                            &ghost,
                            Point {
                                x: x as f64,
                                y: y as f64,
                            },
                            catalog,
                        )
                    })
            })
        } else {
            (1..=13).any(|y| {
                (!row_filter || ghost.size > 1.0 || rows & (1 << y) != 0)
                    && (1..=9).any(|x| {
                        places.can_deploy(
                            s,
                            &ghost,
                            Point {
                                x: x as f64,
                                y: y as f64,
                            },
                            catalog,
                        )
                    })
            })
        };
        if found {
            return Err(Failure::InvalidOwned(format!(
                "请先部署{}，随从不能储存。",
                catalog[&k].name
            )));
        }
    }
    Ok(discarded)
}
/// 保守判定结束回合是否不含任何可能触发随机结算或失效分支的持续效果。
pub fn end_is_deterministic(s: &State) -> bool {
    s.siphons.is_empty()
        && s.hazards.is_empty()
        && s.ice_marks.is_empty()
        && !s.units.iter().chain(s.landmarks()).any(|u| {
            u.has("firelord")
                || u.has("s4")
                || u.extra.contains_key("expiresAt")
                || u.effects.iter().any(|e| {
                    (e.kind == "burn" || e.kind == "freeze") && s.active_effect(e, Some(u))
                })
        })
}
pub fn end(s: &mut State, catalog: &Catalog, ctx: &mut Resolution) -> Result<(), Failure> {
    for c in prepare_end(s, catalog)? {
        let k = c.kind.key();
        ctx.emit(
            s,
            json!({"type":"skill","owner":s.active,"text":"无处部署"}),
            Some(format!("{}无合法格，自动弃置", catalog[&k].name)),
        );
    }
    hand_mut(s).retain(|c| stored(catalog, &c.kind.key()));
    for u in s.pieces().cloned().collect::<Vec<_>>() {
        for e in &u.effects {
            if (e.kind == "burn" || e.kind == "freeze") && s.active_effect(e, Some(&u)) {
                ctx.token += 1;
                let mut source = Source::effect(e.owner, "status");
                source.unit = s
                    .units
                    .iter()
                    .find(|v| e.source_id.as_deref() == Some(v.id.as_str()))
                    .cloned();
                damage(
                    s,
                    &Target::from(&u),
                    e.amount.unwrap_or(5.0),
                    &source,
                    catalog,
                    ctx,
                )?;
            }
        }
    }
    prune_siphons(s, catalog);
    for link in s.siphons.clone().iter() {
        let source = s.units.iter().find(|u| link.source_id == u.id).cloned();
        let from = find_target(s, &link.from_id);
        let to = find_target(s, &link.to_id);
        if let (Some(source), Some(from), Some(to)) = (source, from, to) {
            ctx.token += 1;
            let prev = ctx.replace_facts(|| json!({"action":"siphon","stage":"trigger","actor":from.actor(),"subject":to.actor()}));
            let mut packet = Source::new(&source, "skill");
            packet.owner = link.owner;
            damage(s, &from, 20.0, &packet, catalog, ctx)?;
            heal(s, &to, 20.0, catalog, ctx)?;
            ctx.facts = prev;
        }
    }
    for lord in s.units.clone() {
        if !alive(s, &lord.id) || lord.owner != s.active {
            continue;
        }
        let Some(crate::firelord::Strike {
            impact,
            area,
            victims,
        }) = crate::firelord::strike(s, &lord, &catalog.combat)
        else {
            continue;
        };
        ctx.token += 1;
        let prev = ctx
            .replace_facts(|| json!({"action":"judgement","actor":lord.actor_event(),"area":area}));
        ctx.emit(s,json!({"type":"attack","from":lord.actor_event(),"to":impact,"owner":lord.owner,"text":"末日审判","ultimate":true}),None);
        area_damage(
            s,
            &victims,
            |p| {
                if p == impact {
                    catalog.combat.firelord.damage
                } else if area.contains(&p) {
                    catalog.combat.firelord.splash
                } else {
                    0.0
                }
            },
            &Source::new(&lord, "skill"),
            catalog,
            ctx,
        )?;
        ctx.facts = prev;
    }
    crate::shrines::end(s, catalog, ctx)?;
    if !s.pending.is_empty() {
        s.phase = "play".into();
        s.summon_slots = -1.0;
        ctx.emit(s, json!({"type":"turn","text":"回合结束效果结算"}), None);
        return Ok(());
    }
    if s.bases[1] > 0.0 && s.bases[2] > 0.0 {
        switch(s, catalog, ctx)?;
    }
    Ok(())
}
