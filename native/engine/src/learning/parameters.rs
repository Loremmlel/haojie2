use crate::{
    geometry,
    inspection::Queries,
    model::{Catalog, Command, Point, State},
    options::{self, Action, Step},
};
use std::borrow::Cow;
use std::rc::Rc;

// 同一不可变局面先排除几何上不可能完成的组合。继承技能有资源投影，仍走通用预检。
fn skill_target(
    s: &State,
    c: &Command,
    action: &str,
    t: &geometry::Target,
    catalog: &Catalog,
    queries: &mut Queries,
) -> bool {
    if !matches!(
        action,
        "dash" | "siphon" | "hook" | "sacrifice" | "sacrifice-summon"
    ) {
        return true;
    }
    let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
        return false;
    };
    let range = queries.attributes(s, u, catalog).range;
    match action {
        "dash" => {
            let mut moved = u.fork();
            moved.x = c.x.unwrap();
            moved.y = c.y.unwrap();
            // 原位置的遮挡语义与正式神行突袭一致，只移动射程查询的来源。
            return geometry::attack_path(s, &moved, t, range, None, false).is_some();
        }
        "siphon" => {
            if c.target_id.as_deref() == Some(t.id.as_str())
                || (t.owner != u.owner && !geometry::top_target(s, t, catalog))
            {
                return false;
            }
        }
        "hook" => {
            if !geometry::top_target(s, t, catalog)
                || t.unit
                    .as_ref()
                    .is_none_or(|v| catalog.traits.hook_immune(v))
            {
                return false;
            }
        }
        _ => {
            if t.id == u.id
                || u.max_hp < catalog.combat.sacrifice_max_hp_cost
                || t.unit.as_ref().is_none_or(|v| {
                    v.kind.is("u25") || (action == "sacrifice-summon" && !v.kind.is("14"))
                })
            {
                return false;
            }
        }
    }
    queries.attacks.path(s, u, t, range, None, false).is_some()
}

pub(super) fn needs_direction(s: &State, c: &Command) -> bool {
    c.unit_id
        .as_deref()
        .and_then(|id| s.unit(id))
        .zip(
            c.target_id
                .as_deref()
                .and_then(|id| geometry::find_target(s, id)),
        )
        .is_some_and(|(u, t)| geometry::direction_sensitive(u, &t))
}

/// 同一路径只保留显式方向；重叠格上的原地命中可以没有等价来向。
pub(super) fn attack_directions(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> (Vec<Option<&'static str>>, Option<&'static str>) {
    let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
        return (vec![], None);
    };
    let Some(t) = c
        .target_id
        .as_deref()
        .and_then(|id| geometry::find_target(s, id))
    else {
        return (vec![], None);
    };
    let stats = queries.attributes(s, u, catalog);
    let side = t.unit.as_ref().map_or(t.owner, |v| v.side());
    let pierce =
        u.piercing() && side != u.owner && stats.attack >= 0.0 && c.mode.as_deref() != Some("heal");
    let routes = queries.attacks.routes(s, u, &t, stats.range, pierce);
    let auto = queries.attacks.path(s, u, &t, stats.range, None, pierce);
    let equivalent = routes
        .iter()
        .find(|r| Some(&r.path) == auto.as_ref())
        .map(|r| r.direction);
    let mut choices = Vec::new();
    if auto.is_some() && equivalent.is_none() {
        choices.push(None);
    }
    choices.extend(routes.iter().map(|r| Some(r.direction)));
    (choices, equivalent)
}

pub(super) fn revivable(s: &State, record: &serde_json::Value) -> bool {
    let ply = crate::model::number(&record["ply"]);
    record["kind"] != "grave" && record["revived"] != true && ply < s.ply && ply >= s.ply - 4.
}

// 小屋可能堵住唯一出口。独行侠被策反后，原本停在空地的冲撞者也会落入友方禁区。
fn can_block_transit(s: &State, c: &Command, catalog: &Catalog) -> bool {
    let source = match c.kind.as_str() {
        "react" => match s.pending.first() {
            Some(r) if r.kind == "hut-spawn" && c.x.is_some() => {
                return crate::movement::transit(s, catalog).is_some();
            }
            Some(r) if r.kind == "death-shot" && c.target_id.is_some() => Some(&r.source),
            _ => None,
        },
        "attack" => c.unit_id.as_deref().and_then(|id| s.unit(id)),
        _ => None,
    };
    source.is_some_and(|u| s.effect(u, "convert"))
        && s.units.iter().any(|u| u.mode == "move" && u.runner())
        && s.units.iter().any(|u| u.has("23") && !u.silenced)
}

fn has_exit(s: &State, catalog: &Catalog) -> Result<bool, String> {
    if s.winner.is_some_and(crate::model::Winner::terminal) {
        return Ok(true);
    }
    let Some(id) = crate::movement::transit(s, catalog) else {
        return Ok(true);
    };
    // 普通局后续小屋可逐个放弃。其他反应（如免费弹出）本身就是后继。
    let mut projected;
    let mut next = s;
    while next.pending.first().is_some_and(|r| r.kind == "hut-spawn") {
        projected = crate::resolution::without_presentation(|| {
            crate::command::apply_runtime(next, &Command::new("react"), catalog)
        })
        .map_err(|error| format!("小屋放弃试走失败: {error:?}"))?;
        next = &projected;
    }
    if !next.pending.is_empty() {
        return Ok(true);
    }
    // 最后一步可能撞死新随从，也可能触发名刀或随机免疫，不能只数空格。
    let u = next.unit(id).ok_or("冲撞来源不存在")?;
    let mut step = Command::new("move");
    step.unit_id = Some(id.into());
    for at in geometry::neighbors(u.at()) {
        step.x = Some(at.x);
        step.y = Some(at.y);
        if crate::ai::distribution::exact(next, &step, 64, catalog, None)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// 预检停在第一次随机效果。只对之后仍可能被拒绝的命令展开概率分支。
pub(super) fn legal(
    s: &State,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<bool, String> {
    let actor = crate::runtime::viewer(s);
    let check_exit = can_block_transit(s, c, catalog);
    let status = if c.kind == "attack" && !check_exit {
        options::attack_legality(s, actor, c, catalog, queries)?
    } else {
        options::inspect(s, actor, c, catalog, queries)?
    };
    if status == "invalid" {
        return Ok(false);
    }
    if check_exit {
        let mut result = crate::ai::distribution::Distribution::default();
        if !crate::ai::distribution::exact(s, c, 64, catalog, Some(&mut result))? {
            return Ok(false);
        }
        for outcome in result.outcomes {
            if !has_exit(&outcome.state, catalog)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if status != "uncertain" {
        return Ok(true);
    }
    let check_hits = c.kind == "attack"
        && c.unit_id
            .as_deref()
            .and_then(|id| s.unit(id))
            .is_some_and(|u| {
                u.piercing()
                    && !u.silenced
                    && (u.has("3p") || (u.has("9") && !u.attacked.is_empty()))
            });
    // 重铸先献祭治疗者时，亡语回满血会引爆投石标记，可能提前移除第二个祭品。
    let check_reforge = c.kind == "cast"
        && c.mode.as_deref() == Some("double")
        && c.sacrifice_ids
            .as_ref()
            .and_then(|ids| ids.first())
            .and_then(|id| s.unit(id))
            .is_some_and(|u| !u.silenced && u.any(&["sage", "u21"]))
        && s.units
            .iter()
            .any(|u| u.owner == s.active && s.effect(u, "mark"));
    if c.kind != "move" && !check_hits && !check_reforge {
        return Ok(true);
    }
    crate::ai::distribution::exact(s, c, 64, catalog, None)
}

/// 路径可能继续延伸。目标和方向先找一条合法见证，选中前缀时再验完其余候选。
pub(super) fn deferred(step: Step) -> bool {
    matches!(step.kind, "path" | "target" | "direction")
}

/// 枚举一个参数的规则域。延迟项由解码器逐项预检，随机边界仍保留。
pub(super) fn expand(
    s: &State,
    c: &Command,
    action: &Action,
    step: Step,
    last: bool,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<Vec<(Command, bool)>, String> {
    let actor = crate::runtime::viewer(s);
    if step.kind == "point"
        && last
        && let Some(points) = options::points(s, actor, c, catalog, queries)?
    {
        return Ok(points
            .into_iter()
            .map(|(at, _)| {
                (
                    Command {
                        x: Some(at.x),
                        y: Some(at.y),
                        ..c.clone()
                    },
                    false,
                )
            })
            .collect());
    }
    let mut values = Vec::new();
    match step.kind {
        "chosen" => {
            values.push((c.clone(), false));
            for kind in &action.chosen {
                let mut next = c.clone();
                next.chosen_kind = Some(kind.clone());
                values.push((next, false));
            }
        }
        "material" => {
            let selected = c.material_ids.as_deref().unwrap_or(&[]);
            // 合成材料是集合；只生成原数组顺序下递增的组合。
            let after = selected
                .last()
                .and_then(|id| action.materials.iter().position(|v| v == id))
                .map_or(0, |i| i + 1);
            for id in &action.materials[after..] {
                let mut next = c.clone();
                next.material_ids
                    .get_or_insert_with(Vec::new)
                    .push(id.clone());
                values.push((next, false));
            }
        }
        "target" => {
            if c.kind == "attack" && c.path.is_none() {
                let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
                    return Ok(values);
                };
                if !u.silenced && u.has("firelord") {
                    return Ok(values);
                }
                let stats = queries.attributes(s, u, catalog);
                let max_dist = stats.range.ceil().max(0.0);
                let base_attack = catalog.by_kind(&u.kind).attack;
                let s14 = !u.silenced && u.has("s14");
                let signed = catalog.traits.signed(u);
                let healing_atk = crate::combat::healing_attack(u, catalog);
                let mode = c.mode.as_deref();
                let piercing = u.piercing();
                let no_repeat = u.has("9") && !u.silenced;
                let u_x2 = u.x + u.size - 1.0;
                let u_y2 = u.y + u.size - 1.0;
                let dist_lb = |tx: f64, ty: f64, tsize: f64| {
                    let dx = if u_x2 < tx {
                        tx - u_x2
                    } else if tx + tsize - 1.0 < u.x {
                        u.x - (tx + tsize - 1.0)
                    } else {
                        0.0
                    };
                    let dy = if u_y2 < ty {
                        ty - u_y2
                    } else if ty + tsize - 1.0 < u.y {
                        u.y - (ty + tsize - 1.0)
                    } else {
                        0.0
                    };
                    dx + dy
                };
                for v in s.pieces() {
                    let side = v.side();
                    if (step.relation == "friend" && side != actor)
                        || (step.relation == "enemy" && side == actor)
                    {
                        continue;
                    }
                    let ally = side == u.owner;
                    let healing = base_attack < 0.0
                        || s14
                        || if signed {
                            mode == Some("heal") || (mode.is_none() && ally)
                        } else {
                            healing_atk && ally
                        };
                    if ally && !healing && !catalog.traits.friendly(u, v, catalog) {
                        continue;
                    }
                    if v.id == u.id && !healing {
                        continue;
                    }
                    if !(v.id == u.id && healing)
                        && !geometry::top_unit_target(s, v, v.at(), v.owner, &v.id, catalog)
                        && !(piercing && catalog.by_kind(&v.kind).landmark.is_some())
                    {
                        continue;
                    }
                    if no_repeat && u.attacked.iter().any(|id| id == &v.id) {
                        continue;
                    }
                    if dist_lb(v.x, v.y, v.size) > max_dist {
                        continue;
                    }
                    let mut next = c.clone();
                    match step.field {
                        "secondId" => next.second_id = Some(v.id.clone()),
                        "sacrificeIds" => {
                            if next
                                .sacrifice_ids
                                .as_deref()
                                .unwrap_or(&[])
                                .contains(&v.id)
                            {
                                continue;
                            }
                            next.sacrifice_ids
                                .get_or_insert_with(Vec::new)
                                .push(v.id.clone());
                        }
                        _ => next.target_id = Some(Rc::from(v.id.as_str())),
                    }
                    values.push((next, false));
                }
                if !step.unit_only {
                    for owner in 1..=2 {
                        if (step.relation == "friend" && owner != actor)
                            || (step.relation == "enemy" && owner == actor)
                        {
                            continue;
                        }
                        let ally = owner == u.owner;
                        let healing = base_attack < 0.0
                            || s14
                            || if signed {
                                mode == Some("heal") || (mode.is_none() && ally)
                            } else {
                                healing_atk && ally
                            };
                        if ally || healing {
                            continue;
                        }
                        let id = geometry::base_id(owner);
                        if no_repeat && u.attacked.iter().any(|a| a == id) {
                            continue;
                        }
                        let at = geometry::base_point(owner);
                        if dist_lb(at.x, at.y, 1.0) > max_dist {
                            continue;
                        }
                        let mut next = c.clone();
                        match step.field {
                            "secondId" => next.second_id = Some(id.to_owned()),
                            "sacrificeIds" => {
                                if next
                                    .sacrifice_ids
                                    .as_deref()
                                    .unwrap_or(&[])
                                    .iter()
                                    .any(|x| x == id)
                                {
                                    continue;
                                }
                                next.sacrifice_ids
                                    .get_or_insert_with(Vec::new)
                                    .push(id.to_owned());
                            }
                            _ => next.target_id = Some(Rc::from(id)),
                        }
                        values.push((next, false));
                    }
                }
            } else {
                // 先按阵营过滤再构造 Target，避免为无关棋子克隆 ID 与 Unit。
                for u in s.pieces() {
                    let side = u.side();
                    if (step.relation == "friend" && side != actor)
                        || (step.relation == "enemy" && side == actor)
                    {
                        continue;
                    }
                    let t = geometry::Target::from(u);
                    if !skill_target(s, c, &action.id, &t, catalog, queries) {
                        continue;
                    }
                    let mut next = c.clone();
                    match step.field {
                        "secondId" => next.second_id = Some(t.id),
                        "sacrificeIds" => {
                            if next.sacrifice_ids.as_deref().unwrap_or(&[]).contains(&t.id) {
                                continue;
                            }
                            next.sacrifice_ids.get_or_insert_with(Vec::new).push(t.id);
                        }
                        _ => next.target_id = Some(Rc::from(t.id.as_str())),
                    }
                    values.push((next, false));
                }
                if !step.unit_only {
                    for owner in 1..=2 {
                        if (step.relation == "friend" && owner != actor)
                            || (step.relation == "enemy" && owner == actor)
                        {
                            continue;
                        }
                        let id = geometry::base_id(owner);
                        let t = geometry::Target {
                            id: id.to_owned(),
                            owner,
                            at: geometry::base_point(owner),
                            unit: None,
                        };
                        if !skill_target(s, c, &action.id, &t, catalog, queries) {
                            continue;
                        }
                        let mut next = c.clone();
                        match step.field {
                            "secondId" => next.second_id = Some(t.id),
                            "sacrificeIds" => {
                                if next.sacrifice_ids.as_deref().unwrap_or(&[]).contains(&t.id) {
                                    continue;
                                }
                                next.sacrifice_ids.get_or_insert_with(Vec::new).push(t.id);
                            }
                            _ => next.target_id = Some(Rc::from(id)),
                        }
                        values.push((next, false));
                    }
                }
            }
        }
        "point" => {
            let points: Vec<Point> = if c.kind == "synthesize" {
                let recipe = catalog
                    .recipes
                    .iter()
                    .find(|r| r["id"].as_str() == c.recipe_id.as_deref())
                    .ok_or("unknown recipe")?;
                crate::synthesis::destinations(
                    s,
                    recipe,
                    c.material_ids.as_deref().unwrap_or(&[]),
                    catalog,
                )
            } else if action.id == "dash" {
                let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
                    return Ok(values);
                };
                // 落点与目标无关。先做一次六格广搜，再按原棋盘顺序展开。
                let field = geometry::MovementField::new(u, 6., false, |at| {
                    geometry::can_place(s, u, at, catalog)
                });
                geometry::all_cells().filter(|&at| field.has(at)).collect()
            } else if action.id == "hook" {
                let Some(v) = c.target_id.as_deref().and_then(|id| s.unit(id)) else {
                    return Ok(values);
                };
                geometry::all_cells()
                    .filter(|&at| at != v.at() && geometry::can_place(s, v, at, catalog))
                    .collect()
            } else if action.id == "giant" && c.target_id.is_some() {
                s.unit(c.target_id.as_deref().unwrap())
                    .map(|u| geometry::expansion_anchors(s, u, catalog))
                    .unwrap_or_default()
            } else {
                geometry::all_cells().collect()
            };
            for at in points {
                values.push((
                    Command {
                        x: Some(at.x),
                        y: Some(at.y),
                        ..c.clone()
                    },
                    false,
                ));
            }
        }
        "death" => {
            let Some(unit) = c.unit_id.as_deref().and_then(|id| s.unit(id)) else {
                return Ok(values);
            };
            for record in s.deaths.iter() {
                if !revivable(s, record)
                    || crate::model::number(&record["owner"]) != unit.owner as f64
                {
                    continue;
                }
                let mut next = c.clone();
                next.death_id = record["id"].as_str().map(str::to_owned);
                values.push((next, false));
            }
        }
        "row" | "column" => {
            for value in 1..=if step.kind == "row" { 13 } else { 9 } {
                let mut next = c.clone();
                if step.kind == "row" {
                    next.row = Some(value as f64)
                } else {
                    next.column = Some(value as f64)
                };
                values.push((next, false));
            }
        }
        "direction" => {
            for dir in attack_directions(s, c, catalog, queries).0 {
                let mut next = c.clone();
                next.direction = dir.map(Cow::Borrowed);
                values.push((next, false));
            }
        }
        "path" => {
            if let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id)) {
                let path = c.path.as_deref().unwrap_or(&[]);
                if !path.is_empty() {
                    values.push((c.clone(), false));
                }
                let points: Vec<_> = path
                    .last()
                    .map(|p| geometry::neighbors(*p).collect())
                    .unwrap_or_else(|| geometry::cells(u, u.at()));
                let range = queries.attributes(s, u, catalog).range;
                for at in points {
                    let mut route = path.to_vec();
                    route.push(at);
                    if geometry::valid_attack_route(u, &route, range) {
                        let mut next = c.clone();
                        next.path = Some(route);
                        values.push((next, true));
                    }
                }
            }
        }
        _ => return Err(format!("unsupported classic parameter {}", step.kind)),
    }
    if last && !deferred(step) {
        let mut valid = Vec::new();
        for value in values {
            if legal(s, &value.0, catalog, queries)? {
                valid.push(value);
            }
        }
        Ok(valid)
    } else {
        Ok(values)
    }
}
