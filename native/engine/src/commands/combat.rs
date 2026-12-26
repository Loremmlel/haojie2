use crate::damage::{Source, alive, damage, heal, protected, set_effects};
use crate::geometry::{Target, attack_path, find_target, top_target};
use crate::model::{Catalog, Command, Failure, Kind, State, Unit, ensure, extra_number};
use crate::movement::{actor, consume, finish, reserve, sync};
use crate::resolution::{Resolution, active_target, add_effect, normalize_guards, terminal};
use crate::stats::{Stats, attack_charge, stats};
use serde_json::json;
use std::borrow::Cow;
use std::rc::Rc;

#[derive(Default, Clone)]
pub struct Options {
    pub reactive: bool,
    pub unlimited: bool,
    pub force_hostile: bool,
    pub mode: Option<String>,
    pub direction: Option<Cow<'static, str>>,
    pub path: Option<Vec<crate::model::Point>>,
    pub no_pierce: bool,
    pub amount: Option<f64>,
    pub weapon_first: Option<bool>,
}
pub struct Prepared {
    ally: bool,
    healing: bool,
    attack: f64,
    path: Vec<crate::model::Point>,
    can_pierce: bool,
    source_stats: Option<Rc<Stats>>,
}
impl Prepared {
    pub(super) fn can_pierce(&self) -> bool {
        self.can_pierce
    }
}
pub fn healing_attack(u: &Unit, catalog: &Catalog) -> bool {
    catalog.by_kind(&u.kind).attack < 0.0
        || catalog.traits.signed(u)
        || (!u.silenced && u.any(&["2", "u21", "s14"]))
}
pub fn cannon_ready(u: &Unit, catalog: &Catalog) -> bool {
    !u.has("4") || u.silenced || reserve(u, &Kind::Number(4), catalog).ready(2.0)
}
pub fn attacks_left(computed: &Stats) -> bool {
    computed.remaining > 0.0
}
fn prepare(
    s: &State,
    u: &Unit,
    t: &Target,
    o: &Options,
    catalog: &Catalog,
    query: Option<&mut crate::geometry::AttackQuery>,
    attributes: Option<&Stats>,
) -> Result<Prepared, Failure> {
    let ally = t
        .unit
        .as_ref()
        .map(|v| v.side() == u.owner)
        .unwrap_or(t.owner == u.owner);
    let healing = !o.force_hostile
        && (catalog.by_kind(&u.kind).attack < 0.0
            || (!u.silenced && u.has("s14"))
            || if catalog.traits.signed(u) {
                o.mode.as_deref() == Some("heal") || (o.mode.is_none() && ally)
            } else {
                healing_attack(u, catalog) && ally
            });
    ensure(
        o.mode
            .as_deref()
            .is_none_or(|v| ["heal", "damage"].contains(&v)),
        "请选择伤害或治疗。",
    )?;
    ensure(!healing || t.unit.is_some(), "治疗攻击只能选择棋子。")?;
    ensure(
        o.mode.as_deref() != Some("heal")
            || healing_attack(u, catalog)
            || catalog.by_kind(&u.kind).attack < 0.0,
        "该棋子不能选择治疗。",
    )?;
    let friendly = t
        .unit
        .as_ref()
        .is_some_and(|v| catalog.traits.friendly(u, v, catalog));
    ensure(
        !ally || o.force_hostile || (t.unit.is_some() && (friendly || healing)),
        "该棋子不能对所选友方进行这种攻击。",
    )?;
    ensure(
        t.id != u.id || healing,
        "不能通过普通攻击自杀；玉碎使用独立命令。",
    )?;
    ensure(
        (t.id == u.id && healing)
            || top_target(s, t, catalog)
            || (u.piercing()
                && t.unit
                    .as_ref()
                    .is_some_and(|v| catalog.by_kind(&v.kind).landmark.is_some())),
        "非穿透攻击优先命中地标上的友方棋子或叠放栈顶。",
    )?;
    let local_attributes;
    // 预检只复用模式选择前的攻击力与射程，不将其余字段当作投影后的完整属性。
    let computed = match attributes {
        Some(computed) => computed,
        None => {
            local_attributes = stats(s, u, catalog);
            &local_attributes
        }
    };
    ensure(
        u.silenced || !u.has("firelord"),
        "炎魔之王不能普通攻击；沉默会移除此限制。",
    )?;
    if !o.reactive {
        if !o.no_pierce
            && let Some(kind) = attack_charge(u, catalog)
        {
            let r = reserve(u, &kind, catalog);
            ensure(
                r.ready_charge >= 1.0 && r.charge_type.as_str() == "attack",
                "半速攻击需要在回合开始已有1层攻击蓄力。",
            )?;
        }
        ensure(
            o.no_pierce || cannon_ready(u, catalog),
            "定炮回合开始至少有2层蓄力才可开炮。",
        )?;
        ensure(
            !u.has("9") || u.silenced || !u.attacked.contains(&t.id),
            "射手不能重复攻击本回合的同一目标。",
        )?;
    }
    let can_pierce = u.piercing() && !ally && !healing;
    let limit = if o.unlimited { 117.0 } else { computed.range };
    let path = if let Some(path) = &o.path {
        ensure(
            can_pierce && crate::geometry::valid_attack_route(u, path, limit),
            "穿透路径不合法：须从自身边缘逐格延伸，不得回绕、超距或穿过敌方基地。",
        )?;
        ensure(
            o.no_pierce
                || crate::geometry::piercing_targets(s, u, path, catalog)
                    .iter()
                    .any(|(v, _)| v.id == t.id),
            "路径必须命中选定敌方目标。",
        )?;
        Some(path.clone())
    } else if can_pierce && !u.weapon("u28") {
        let mut rays = vec![];
        for from in crate::geometry::cells(u, u.at()) {
            for to in t.footprint() {
                let length = crate::geometry::distance(from, to);
                if (from.x == to.x || from.y == to.y) && length > 0.0 && length <= limit {
                    rays.push((from, to, length));
                }
            }
        }
        rays.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut path = if t.footprint().iter().any(|p| crate::geometry::covers(u, *p)) {
            Some(vec![t.at])
        } else {
            None
        };
        if let Some((from, to, _)) = rays.first() {
            let dx = if to.x == from.x {
                0.0
            } else {
                (to.x - from.x).signum()
            };
            let dy = if to.y == from.y {
                0.0
            } else {
                (to.y - from.y).signum()
            };
            let mut route = vec![*from];
            for i in 1..=limit.floor() as usize {
                let p = crate::model::Point {
                    x: from.x + dx * i as f64,
                    y: from.y + dy * i as f64,
                };
                if !crate::geometry::inside(p) {
                    break;
                }
                route.push(p);
                if p == crate::geometry::base_point(3 - u.owner) {
                    break;
                }
            }
            path = Some(route);
        }
        path
    } else {
        match query {
            Some(query) => query.path(s, u, t, limit, o.direction.as_deref(), can_pierce),
            None => attack_path(s, u, t, limit, o.direction.as_deref(), can_pierce),
        }
    }
    .ok_or(Failure::Invalid("目标不在射程内，或所选攻击路径被阻挡。"))?;
    Ok(Prepared {
        ally,
        healing,
        attack: computed.attack,
        path,
        can_pierce,
        source_stats: None,
    })
}
fn attack_roll(
    s: &mut State,
    u: &Unit,
    mut amount: f64,
    base: bool,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<f64, Failure> {
    if !u.silenced {
        for k in u.kinds() {
            let profile =
                crate::attack_profile::attack_profile(&catalog.combat, &k, amount, u.kills, base);
            let draw = if let Some(cuts) = profile.cuts() {
                s.random_with(ctx.preview, cuts)?
            } else {
                0.
            };
            amount = profile.roll(draw);
        }
    }
    Ok(amount)
}
fn convert_target(s: &mut State, id: &str, owner: usize) {
    let turn = s.turns[owner];
    let ply = s.ply;
    if let Some(v) = s.unit_mut(id) {
        v.owner = owner;
        v.offset = 0.0;
        v.born = turn - if v.has("23") { 1.0 } else { 0.0 };
        v.effects.clear();
        crate::resolution::reset_unit(ply, v);
        v.operations = 1.0;
    }
}
fn knockback(
    s: &mut State,
    u: &Unit,
    t: &Target,
    path: &[crate::model::Point],
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    use crate::geometry::{can_place, cells, covers};
    use crate::model::Point;
    let Some(v) = s.unit(&t.id).cloned().filter(|_| path.len() >= 2) else {
        return Ok(());
    };
    if protected(s, t, &Source::new(u, "skill"), catalog, ctx)? {
        return Ok(());
    }
    let a = path[path.len() - 2];
    let b = path[path.len() - 1];
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let first = Point {
        x: v.x + dx,
        y: v.y + dy,
    };
    let second = Point {
        x: v.x + 2.0 * dx,
        y: v.y + 2.0 * dy,
    };
    let mut behind: Vec<Unit> = vec![];
    for p in cells(&v, first).into_iter().chain(cells(&v, second)) {
        for other in s.units.iter().filter(|x| x.id != v.id && covers(x, p)) {
            if !behind.iter().any(|x| x.id == other.id) {
                behind.push(other.clone());
            }
        }
    }
    if behind.len() > 1 || behind.iter().any(|v| v.size > 1.0) {
        return Ok(());
    }
    if let Some(follower) = behind.first() {
        let to = Point {
            x: follower.x + dx,
            y: follower.y + dy,
        };
        // 仅过滤占位的只读视图；对应 TS canPlace 的忽略列表，不导出快照。
        let mut view = s.fork();
        view.units.retain(|v| v.id != follower.id);
        let can_first = can_place(&view, &v, first, catalog);
        let mut view = s.fork();
        view.units.retain(|x| x.id != v.id);
        if can_first && can_place(&view, follower, to, catalog) {
            ctx.emit(s,json!({"type":"move","from":follower.actor_event(),"to":to,"unitId":follower.id,"owner":follower.owner,"text":"连带击退"}),None);
            let f = s.unit_mut(&follower.id).unwrap();
            f.x = to.x;
            f.y = to.y;
            ctx.emit(s,json!({"type":"move","from":v.actor_event(),"to":first,"unitId":v.id,"owner":v.owner,"text":"击退"}),None);
            let v = s.unit_mut(&v.id).unwrap();
            v.x = first.x;
            v.y = first.y;
        }
        return Ok(());
    }
    if cells(&v, second)
        .iter()
        .any(|p| !crate::geometry::inside(*p))
    {
        damage(s, t, 30.0, &Source::new(u, "skill"), catalog, ctx)?;
        return Ok(());
    }
    if can_place(s, &v, first, catalog) && can_place(s, &v, second, catalog) {
        ctx.emit(s,json!({"type":"move","from":v.actor_event(),"to":second,"unitId":v.id,"owner":v.owner,"text":"击退"}),None);
        let v = s.unit_mut(&v.id).unwrap();
        v.x = second.x;
        v.y = second.y;
    }
    Ok(())
}

/// 在命令副本内结算一次攻击与后续被动；反击复用此入口，按对记录阻止递归环。
/// 随机预检和未移植能力向外返回错误，由命令入口丢弃所有中间变化。
pub fn perform(
    s: &mut State,
    u: &Unit,
    t: &Target,
    o: &Options,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let p = prepare(s, u, t, o, catalog, None, None)?;
    perform_prepared(s, u, t, o, catalog, ctx, p)
}
fn attacker<'a>(s: &'a State, id: &str, ctx: &'a Resolution) -> Option<&'a Unit> {
    s.unit(id)
        .or_else(|| ctx.departed_attackers.iter().find(|v| v.id == id))
}
fn attacker_mut<'a>(s: &'a mut State, id: &str, ctx: &'a mut Resolution) -> Option<&'a mut Unit> {
    s.unit_mut(id)
        .or_else(|| ctx.departed_attackers.iter_mut().find(|v| v.id == id))
}
/// TS 持有可变棋子引用。Rust 在可能发生反击、强夺的伤害链后按身份重取。
fn attacker_after_hit<'a>(s: &State, u: &'a Unit, ctx: &Resolution) -> Cow<'a, Unit> {
    // 普通单次命中尚无反击，也没有强夺改变能力或装备，直接复用攻击入口。
    if ctx.retaliations.len() <= 1 && ctx.departed_attackers.is_empty() && !u.has("s5") {
        return Cow::Borrowed(u);
    }
    attacker(s, &u.id, ctx).map_or(Cow::Borrowed(u), |v| Cow::Owned(v.fork()))
}

// 预检已经算出的属性和路径直接进入同一次结算；连锁攻击仍各自准备。
fn perform_prepared(
    s: &mut State,
    u: &Unit,
    t: &Target,
    o: &Options,
    catalog: &Catalog,
    ctx: &mut Resolution,
    p: Prepared,
) -> Result<(), Failure> {
    let hit_start = ctx.attack_hits.len();
    let previous = ctx.enter(|| {
        json!({"actor":u.actor_event(),"subject":t.actor(),"action":if p.healing { "mend" } else { "attack" }})
    });
    let result = resolve(s, u, t, &p, o, catalog, ctx);
    ctx.facts = previous;
    result?;
    if !o.no_pierce
        && let Some(current) = s.unit_mut(&u.id)
    {
        // 首击与蓄力按整次攻击记账，包含治疗、处决和免伤。穿透的子命中不单独消费。
        if current.weapon("u11") {
            current.weapon_first_used = true;
        }
        if !current.silenced && current.has("u2") {
            consume(current, &Kind::Text("u2".into()), catalog);
        }
        if !current.silenced && current.has("4") {
            consume(current, &Kind::Number(4), catalog);
        }
        if current.has("15") {
            consume(current, &Kind::Number(15), catalog);
        }
        if let Some(k) = attack_charge(current, catalog) {
            consume(current, &k, catalog);
        }
    }
    if !o.no_pierce && !o.reactive && u.any(&["s3", "s12", "s5"]) {
        let actor = attacker_after_hit(s, u, ctx);
        let u = actor.as_ref();
        if u.silenced {
            return Ok(());
        }
        if u.has("s3") {
            let convert = s.random_with(ctx.preview, &[0., 1. / 3., 1.])? < 1.0 / 3.0;
            let victim = s.unit(&t.id).cloned();
            if convert
                && !u.has("5")
                && victim.as_ref().is_some_and(|v| {
                    v.side() == 3 - u.owner && catalog.by_kind(&v.kind).tier != "shrine"
                })
                && ctx.attack_hits[hit_start..]
                    .iter()
                    .any(|(actor, id, actual)| actor == &u.id && id == &t.id && *actual > 0.0)
                && !protected(s, t, &Source::new(u, "skill"), catalog, ctx)?
            {
                convert_target(s, &t.id, u.owner);
                let v = s.unit(&t.id).unwrap();
                ctx.emit(s,json!({"type":"skill","to":v.actor_event(),"owner":u.owner,"action":"conversion","text":"CX · 策反"}),None);
            }
            if s.random_with(ctx.preview, &[0., 0.25, 1.])? < 0.25 {
                s.summon_slots += 1.0;
                ctx.emit(
                    s,
                    json!({"type":"summon","owner":u.owner,"text":"CX · 本回合额外召唤+1"}),
                    None,
                );
            }
        }
        if u.has("s12")
            && s.random_with(ctx.preview, &[0., 3. / 5., 1.])? < 3.0 / 5.0
            && alive(s, &u.id)
        {
            let current = s.unit_mut(&u.id).unwrap();
            let extra_operations = extra_number(current, "extraOperations") + 1.0;
            current
                .extra
                .insert("extraOperations".into(), json!(extra_operations));
            let actor = current.actor_event();
            ctx.emit(
                s,
                json!({"type":"skill","to":actor,"owner":u.owner,"text":"先攻 · 额外完整操作+1"}),
                None,
            );
        }
    }
    Ok(())
}
fn resolve(
    s: &mut State,
    u: &Unit,
    t: &Target,
    p: &Prepared,
    o: &Options,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    if p.can_pierce && !o.no_pierce && p.path.len() > 1 {
        // 死亡射击各次命中共用一份反应副本，已消耗的处决、策反不能在下一格再次生效。
        let death_shot = o.reactive && o.unlimited && !alive(s, &u.id);
        if death_shot {
            ctx.departed_attackers.push(u.fork());
        }
        for (victim, prefix) in crate::geometry::piercing_targets(s, u, &p.path, catalog) {
            if (death_shot || alive(s, &u.id)) && (victim.unit.is_none() || alive(s, &victim.id)) {
                let current = attacker(s, &u.id, ctx).unwrap().fork();
                let victim = active_target(s, &victim);
                perform(
                    s,
                    &current,
                    &victim,
                    &Options {
                        direction: None,
                        path: Some(prefix),
                        no_pierce: true,
                        amount: Some(p.attack),
                        weapon_first: Some(!u.weapon_first_used),
                        ..o.clone()
                    },
                    catalog,
                    ctx,
                )?;
            }
        }
        return Ok(());
    }
    ctx.retaliations.insert(format!("{}>{}", u.id, t.id));
    ctx.emit(s,json!({"type":"attack","from":u.actor_event(),"to":t.actor(),"path":p.path,"unitId":u.id,"owner":u.owner,"text":if p.healing{"治疗"}else{"攻击"},"ultimate":catalog.by_kind(&u.kind).tier!="normal"}),None);
    let skill = Source::new(u, "skill");
    if p.healing && !o.force_hostile {
        if !protected(s, t, &skill, catalog, ctx)? {
            let amount = if catalog.by_kind(&u.kind).attack < 0.0 || u.has("s14") {
                20.0
            } else if catalog.traits.signed(u) {
                catalog.by_kind(&u.kind).attack.abs()
            } else if u.has("2") {
                20.0
            } else {
                25.0
            };
            heal(s, t, amount, catalog, ctx)?;
            if t.unit.is_some() && alive(s, &t.id) && u.weapon("s16") {
                add_effect(
                    s,
                    &t.id,
                    "attack",
                    u.owner,
                    2.0,
                    Some(-15.0),
                    Some(&u.id),
                    true,
                );
            }
        }
        return Ok(());
    }
    if !p.ally
        && let Some(victim) = &t.unit
        && s.effect(u, "execute")
    {
        let effect = u
            .effects
            .iter()
            .find(|e| e.kind == "execute" && s.active_effect(e, Some(u)))
            .unwrap()
            .clone();
        if let Some(u) = attacker_mut(s, &u.id, ctx)
            && let Some(i) = u.effects.iter().position(|e| *e == effect)
        {
            u.effects.remove(i);
        }
        if !protected(s, t, &skill, catalog, ctx)? {
            let start = s.events.len();
            crate::damage::kill(s, victim, &skill, catalog, ctx)?;
            if let Some(e) = s.events[start..]
                .iter_mut()
                .find(|e| e["type"] == "death" && e["unitId"] == t.id)
            {
                e["action"] = json!("execution");
                e["stage"] = json!("trigger");
            }
        }
        return Ok(());
    }
    let target_effects = t
        .unit
        .as_ref()
        .map(|v| v.effects.clone())
        .unwrap_or_else(|| s.base_effects[t.owner].clone());
    let marks: Vec<_> = if !p.ally && !u.has("10") {
        target_effects
            .iter()
            .filter(|e| {
                e.kind == "mark"
                    && e.owner as f64 == u.owner as f64
                    && s.active_effect(e, t.unit.as_ref())
            })
            .cloned()
            .collect()
    } else {
        vec![]
    };
    if !marks.is_empty() {
        set_effects(
            s,
            t,
            target_effects
                .into_iter()
                .filter(|e| !marks.contains(e))
                .collect(),
        );
    }
    let amount = attack_roll(
        s,
        u,
        o.amount.unwrap_or(p.attack),
        t.unit.is_none(),
        catalog,
        ctx,
    )?;
    let wounded = t
        .unit
        .as_ref()
        .map(|v| (v.max_hp - v.hp).max(0.0))
        .unwrap_or(300.0 - s.bases[t.owner]);
    let reflected = if !u.silenced && u.has("s6") {
        u.received_damage
            .as_ref()
            .into_iter()
            .flat_map(|rs| rs.iter())
            .filter(|r| r.ply >= s.ply - 1.)
            .map(|r| r.amount)
            .sum()
    } else {
        0.0
    };
    let lifesteal = if u.silenced {
        0.0
    } else if u.has("slayer") {
        1.0
    } else if u.has("u8") {
        crate::attack_profile::vampire_rate(&catalog.combat, u.kills)
    } else {
        0.0
    };
    let mut packet = Source::new(u, "attack");
    packet.path = p.path.clone();
    packet.credit_friendly = p.ally && (catalog.traits.signed(u) || u.has("s5"));
    let attack_loss = damage(s, t, amount, &packet, catalog, ctx)?;
    ctx.attack_hits
        .push((u.id.clone(), t.id.clone(), attack_loss));
    let mut loss = attack_loss;
    if wounded > 0.0 && attacker_after_hit(s, u, ctx).weapon("s15") {
        loss += damage(s, t, wounded, &packet, catalog, ctx)?;
    }
    if reflected > 0.0 {
        loss += damage(s, t, reflected, &packet, catalog, ctx)?;
    }
    // 暴击、吸血率和反射量按命中前确定。武器与命中后技能可能已被这次击杀改变。
    let initial = u;
    let mut current = attacker_after_hit(s, initial, ctx);
    let u = current.as_ref();
    if t.unit.is_some()
        && alive(s, &t.id)
        && u.weapon("s16")
        && !protected(s, t, &skill, catalog, ctx)?
    {
        add_effect(
            s,
            &t.id,
            "attack",
            u.owner,
            2.0,
            Some(-15.0),
            Some(&u.id),
            true,
        );
    }
    if u.has("10") && !u.silenced && !p.ally {
        let e = crate::model::Effect {
            kind: "mark".into(),
            owner: u.owner,
            source_id: Some(u.id.clone()),
            from: s.ply,
            until: s.ply + 2.0,
            global: Some(true),
            amount: None,
        };
        let full = t
            .unit
            .as_ref()
            // TS 保留离场对象的扣血结果；不能拿攻击前快照把已死目标误判为满血。
            .map(|v| {
                s.unit(&v.id)
                    .is_some_and(|current| current.hp >= current.max_hp)
            })
            .unwrap_or(s.bases[t.owner] >= 300.0);
        if full {
            loss += damage(
                s,
                t,
                catalog.combat.catapult_mark_damage,
                &packet,
                catalog,
                ctx,
            )?;
            current = attacker_after_hit(s, initial, ctx);
        } else {
            if let Some(v) = s.unit_mut(&t.id) {
                v.effects.push(e);
            } else if t.unit.is_none() {
                s.base_effects[t.owner].push(e);
            }
            ctx.emit(s,json!({"type":"skill","to":t.actor(),"owner":u.owner,"action":"mark","stage":"apply","text":"标记"}),None);
        }
    }
    for _ in marks {
        let start = s.events.len();
        loss += damage(
            s,
            t,
            catalog.combat.catapult_mark_damage,
            &Source::new(&current, "status"),
            catalog,
            ctx,
        )?;
        current = attacker_after_hit(s, initial, ctx);
        if let Some(e) = s.events[start..]
            .iter_mut()
            .find(|e| e["type"] == "damage" && e["unitId"] == t.id)
        {
            e["action"] = json!("mark");
            e["stage"] = json!("trigger");
        }
    }
    let u = current.as_ref();
    let drain = lifesteal
        + if u.weapon("u11") && o.weapon_first.unwrap_or(!u.weapon_first_used) {
            1.0
        } else {
            0.0
        };
    if loss > 0.0 && drain > 0.0 {
        let start = s.events.len();
        heal(s, &Target::from(u), loss * drain, catalog, ctx)?;
        for e in &mut s.events[start..] {
            if e["type"] == "heal" {
                e["action"] = json!("siphon");
                e["actor"] = t.actor();
                e["from"] = json!(t.at);
            }
        }
        // 吸血回满也可能引爆标记，触发新的反击或强夺。
        current = attacker_after_hit(s, initial, ctx);
    }
    let u = current.as_ref();
    if t.unit.is_some() && alive(s, &t.id) && !p.ally {
        let victim = active_target(s, t).unit.unwrap();
        if s.effect(u, "convert") && victim.side() != 0 && !u.has("5") && attack_loss > 0.0 {
            let effect = u
                .effects
                .iter()
                .find(|e| e.kind == "convert" && s.active_effect(e, Some(u)))
                .unwrap()
                .clone();
            if let Some(u) = attacker_mut(s, &u.id, ctx)
                && let Some(i) = u.effects.iter().position(|e| *e == effect)
            {
                u.effects.remove(i);
            }
            if !protected(s, t, &skill, catalog, ctx)? {
                convert_target(s, &t.id, u.owner);
                let v = s.unit(&t.id).unwrap();
                ctx.emit(s,json!({"type":"skill","to":v.actor_event(),"owner":u.owner,"action":"conversion","stage":"trigger","text":"策反"}),Some(format!("{}加入{}",catalog.by_kind(&v.kind).name,crate::resolution::faction(u.owner))));
                return Ok(());
            }
        }
        if !u.silenced && u.has("u4") && !protected(s, t, &skill, catalog, ctx)? {
            s.unit_mut(&t.id).unwrap().silenced = true;
            add_effect(s, &t.id, "stun", u.owner, 2.0, None, Some(&u.id), false);
            ctx.emit(s,json!({"type":"skill","to":t.actor(),"owner":u.owner,"action":"silence","stage":"trigger","text":"沉默 · 眩晕"}),None);
        }
        if u.weapon("u5") {
            crate::damage::freeze(s, t, &skill, 0., catalog, ctx)?;
        }
        if (u.weapon("u28") || (!u.silenced && u.has("u6") && !u.weapon("u5")))
            && !protected(s, t, &skill, catalog, ctx)?
        {
            s.unit_mut(&t.id)
                .unwrap()
                .effects
                .retain(|e| e.kind != "burn");
            add_effect(
                s,
                &t.id,
                "burn",
                skill.owner,
                12.0,
                Some(5.0),
                Some(&u.id),
                false,
            );
            ctx.emit(s,json!({"type":"skill","to":t.actor(),"owner":skill.owner,"action":"burn","stage":"trigger","text":"灼烧"}),None);
        }
        if !u.silenced && u.has("u20") {
            knockback(s, u, t, &p.path, catalog, ctx)?;
        }
        if u.has("formless")
            && !u.silenced
            && alive(s, &u.id)
            && !catalog.traits.hook_immune(&victim)
        {
            let source = s.unit(&u.id).unwrap();
            s.pending.push(crate::model::Reaction {
                target_id: Some(t.id.clone()),
                ..crate::model::Reaction::new("hit-pull", source, 0.0)
            });
        }
    } else if t.unit.as_ref().is_some_and(|v| v.side() != 0) && !p.ally && attack_loss > 0.0 {
        let effects: Vec<_> = attacker(s, &u.id, ctx)
            .map(|u| {
                u.effects
                    .iter()
                    .filter(|e| !(e.kind == "convert" && s.active_effect(e, Some(u))))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if let Some(u) = attacker_mut(s, &u.id, ctx) {
            u.effects = effects;
        }
    }
    Ok(())
}
pub fn retaliate(
    s: &mut State,
    u: &Unit,
    t: &Target,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let pair = format!("{}>{}", u.id, t.id);
    if ctx.retaliations.contains(&pair)
        || attack_path(s, u, t, stats(s, u, catalog).range, None, false).is_none()
    {
        return Ok(());
    }
    let options = Options {
        reactive: true,
        force_hostile: true,
        ..Default::default()
    };
    let prepared = match prepare(s, u, t, &options, catalog, None, None) {
        Err(Failure::Invalid(_)) => return Ok(()),
        Err(e) => return Err(e),
        Ok(prepared) => prepared,
    };
    ctx.retaliations.insert(pair);
    perform_prepared(s, u, t, &options, catalog, ctx, prepared)
}
fn choose_attack(mut u: Unit, computed: &Stats) -> Result<Unit, Failure> {
    ensure(
        u.mode == "none" || u.mode == "attack",
        "本回合已选择另一操作模式，剩余攻击不能换成移动或技能。",
    )?;
    if u.mode == "none" {
        if computed.operations_left <= 0.0 && u.bonus_attacks > 0.0 {
            u.bonus_attacks -= 1.0;
            u.bonus_sequence = true;
        } else {
            ensure(computed.operations_left > 0.0, "本回合操作已用完。")?;
        }
        u.mode = "attack".into();
        u.shots = 0.0;
        u.moves = 0.0;
    }
    // 与 TS chooseMode 同式：模式重置不改变剩余攻击是否为正，无须重算整份属性。
    ensure(attacks_left(computed), "本次攻击操作次数已用完。")?;
    Ok(u)
}
/// 只投影攻击者的本次操作，并保留 TS chooseMode 原时点的只读属性。
pub fn projected_attacker(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    attributes: impl FnOnce(&Unit) -> Rc<Stats>,
) -> Result<(Unit, Rc<Stats>), Failure> {
    let raw = actor(s, c, catalog)?;
    let computed = attributes(raw);
    Ok((choose_attack(raw.fork(), &computed)?, computed))
}
fn attack_target(
    s: &State,
    c: &Command,
    u: &Unit,
    catalog: &Catalog,
    range: Option<f64>,
) -> Result<Target, Failure> {
    if let Some(path) = &c.path {
        ensure(
            u.weapon("u28")
                && crate::geometry::valid_attack_route(
                    u,
                    path,
                    range.unwrap_or_else(|| stats(s, u, catalog).range),
                ),
            "所选穿透路径不合法。",
        )?;
    }
    let t = c
        .target_id
        .as_deref()
        .and_then(|id| find_target(s, id))
        .or_else(|| {
            if c.target_id.is_none() {
                c.path.as_ref().and_then(|path| {
                    crate::geometry::piercing_targets(s, u, path, catalog)
                        .last()
                        .map(|(t, _)| t.clone())
                })
            } else {
                None
            }
        })
        .ok_or(Failure::Invalid("请选择有效的目标。"))?;
    Ok(t)
}
fn command_attack(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    attributes: Option<&Stats>,
) -> Result<(Unit, Target), Failure> {
    let u = actor(s, c, catalog)?.clone();
    let local_attributes;
    let computed = match attributes {
        Some(computed) => computed,
        None => {
            local_attributes = stats(s, &u, catalog);
            &local_attributes
        }
    };
    let u = choose_attack(u, computed)?;
    let t = attack_target(s, c, &u, catalog, attributes.map(|v| v.range))?;
    Ok((u, t))
}
/// 沉默能力仍可能被击杀继承；与 TS 一样保守检查全部实体，包含休眠地标。
pub fn deterministic_attack_position(s: &State) -> bool {
    !s.units.iter().chain(s.landmarks()).any(|u| {
        u.native_and_traits().any(|kind| {
            ["s3", "s12", "17p", "20", "u18"]
                .iter()
                .any(|key| kind.is(key))
        })
    })
}
pub fn prepare_inspection(
    s: &State,
    c: &Command,
    u: &Unit,
    catalog: &Catalog,
    query: &mut crate::geometry::AttackQuery,
    attributes: &Rc<Stats>,
    deterministic: impl FnOnce() -> bool,
) -> Result<Option<Prepared>, Failure> {
    let t = attack_target(s, c, u, catalog, Some(attributes.range))?;
    let mut prepared = prepare(
        s,
        u,
        &t,
        &Options {
            mode: c.mode.clone(),
            direction: c.direction.clone(),
            path: c.path.clone(),
            ..Default::default()
        },
        catalog,
        Some(query),
        Some(attributes),
    )?;
    // 必须先通过全部资格与几何校验，再判断这两个不会越过规则拒绝的窄分支。
    if prepared.ally && prepared.healing {
        let effects = t
            .unit
            .as_ref()
            .map(|v| &v.effects)
            .unwrap_or_else(|| &s.base_effects[t.owner]);
        if !effects
            .iter()
            .any(|e| e.kind == "mark" && s.active_effect(e, t.unit.as_ref()))
            && (u.silenced || (!u.has("s3") && !u.has("s12")))
        {
            return Ok(None);
        }
    } else if !prepared.can_pierce
        && !prepared.healing
        && !u.silenced
        && !u
            .effects
            .iter()
            .any(|e| e.kind == "execute" && s.active_effect(e, Some(u)))
        && u.native_and_traits()
            .any(crate::attack_profile::random_attack)
    {
        return Err(Failure::Uncertain);
    }
    if !prepared.can_pierce
        && deterministic()
        && !u
            .native_and_traits()
            .any(crate::attack_profile::random_attack)
    {
        return Ok(None);
    }
    prepared.source_stats = Some(Rc::clone(attributes));
    Ok(Some(prepared))
}
/// 只接受经 TS 重建的规范局面；阶段校验后复制，反应/攻击失败均不提交副本。
/// 成功后统一刷新保护、光环、虹吸与部署行，再检查终局，不驱动 UI 或选招。
pub fn apply(
    previous: &State,
    c: &Command,
    catalog: &Catalog,
    preview: bool,
) -> Result<State, Failure> {
    apply_prepared(previous, c, catalog, preview, None)
}
pub fn apply_prepared(
    previous: &State,
    c: &Command,
    catalog: &Catalog,
    preview: bool,
    prepared: Option<Prepared>,
) -> Result<State, Failure> {
    let mut s = previous.fork_command();
    normalize_guards(&mut s);
    let mut ctx = Resolution {
        preview,
        ..Default::default()
    };
    if c.kind == "react" {
        crate::reactions::react(&mut s, c, catalog, &mut ctx)?;
    } else {
        let source_stats = if preview {
            prepared.as_ref().and_then(|p| p.source_stats.as_deref())
        } else {
            None
        };
        let (u, t) = command_attack(&s, c, catalog, source_stats)?;
        *s.unit_mut(&u.id).unwrap() = u.clone();
        let options = Options {
            mode: c.mode.clone(),
            direction: c.direction.clone(),
            path: c.path.clone(),
            ..Default::default()
        };
        let p = match prepared {
            Some(p) => p,
            None => prepare(&s, &u, &t, &options, catalog, None, None)?,
        };
        let mut hit_ids = vec![];
        if !preview {
            hit_ids.push(t.id.clone());
            if p.can_pierce && p.path.len() > 1 {
                for (v, _) in crate::geometry::piercing_targets(&s, &u, &p.path, catalog) {
                    if !hit_ids.contains(&v.id) {
                        hit_ids.push(v.id);
                    }
                }
            }
        }
        perform_prepared(&mut s, &u, &t, &options, catalog, &mut ctx, p)?;
        // 预检在完整攻击链返回后只读取合法性，尾部操作记账不会再触发规则拒绝或随机。
        if !preview {
            if let Some(current) = s.unit_mut(&u.id) {
                current.attacked.extend(hit_ids);
                current.shots += 1.0;
            }
            if let Some(current) = s.unit(&u.id).cloned()
                && current.shots >= stats(&s, &current, catalog).actions
            {
                finish(s.unit_mut(&u.id).unwrap());
            }
        }
    }
    // 预检调用者只读取合法性与随机边界，不消费派生后的局面。
    if !preview {
        sync(&mut s, catalog);
        terminal(&mut s, &mut ctx);
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};

    #[test]
    fn slayer_records_the_back_rank_only_on_commit() {
        let (catalog, mut s) = play_state(19);
        for (kind, owner, x, y, id) in [
            ("slayer", 1, 3., 4., "slayer"),
            ("grave", 2, 3., 6., "front"),
            ("grave", 2, 3., 8., "rear"),
            ("grave", 2, 5., 6., "diagonal"),
        ] {
            place_unit(&mut s, kind, owner, x, y, id, &catalog);
        }
        let before = serde_json::to_value(&s).unwrap();
        let mut attack = Command::new("attack");
        attack.unit_id = Some("slayer".into());
        attack.target_id = Some("front".into());
        let preview = apply(&s, &attack, &catalog, true).unwrap();
        assert!(preview.unit("slayer").unwrap().attacked.is_empty());
        assert_eq!(preview.rng, s.rng);

        let hit = crate::command::apply_runtime(&s, &attack, &catalog).unwrap();
        let slayer = hit.unit("slayer").unwrap();
        assert_eq!(slayer.attacked, ["front", "rear"]);
        assert_eq!(slayer.shots, 1.);
        assert_eq!(hit.unit("rear").unwrap().hp, 60.);
        attack.target_id = Some("diagonal".into());
        assert!(matches!(
            crate::command::apply_runtime(&s, &attack, &catalog),
            Err(Failure::Invalid(_))
        ));
        assert_eq!(serde_json::to_value(&s).unwrap(), before);
    }
}
