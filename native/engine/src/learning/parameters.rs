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

/// 与 TS commandDomain 一致。只有需要训练专用参数的动作才分离静态步骤。
pub(super) fn bind_steps(s: &State, a: &mut Action) {
    let materials = if a.materials.is_empty() { 0 } else { 3 };
    let chosen = !a.chosen.is_empty();
    let c = &a.command;
    let direction =
        c.kind == "attack" && c.path.is_none() && (c.target_id.is_none() || needs_direction(s, c));
    let extra = materials + usize::from(chosen) + usize::from(direction);
    if extra == 0 {
        return;
    }
    let mut steps = Vec::with_capacity(a.steps.len() + extra);
    steps.extend(std::iter::repeat_n(Step::new("material"), materials));
    steps.extend_from_slice(&a.steps);
    if chosen {
        steps.push(Step::new("chosen"));
    }
    if direction {
        steps.push(Step::new("direction"));
    }
    a.steps = Cow::Owned(steps);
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

fn can_force_spawn(s: &State) -> bool {
    s.units
        .iter()
        .any(|u| u.has("citadel") && !u.silenced && u.max_hp >= 10.)
}

// 小屋可能堵住唯一出口。独行侠被策反后，原本停在空地的冲撞者也会落入友方禁区。
fn can_block_transit(s: &State, c: &Command, catalog: &Catalog) -> bool {
    // 回合末的反应完成后直接换方，旧方不再续步。
    if s.summon_slots == -1. {
        return false;
    }
    let actor = || c.unit_id.as_deref().and_then(|id| s.unit(id));
    let source = match c.kind.as_str() {
        "react" => {
            let Some(r) = s.pending.first() else {
                return false;
            };
            // 队尾射击和转化伤害本身不会占住空格。王城强制补位和策反禁区仍须检查。
            if r.kind != "bounce"
                && let Some(runner) = crate::movement::transit(s, catalog).and_then(|id| s.unit(id))
                && (matches!(r.kind.as_str(), "hut-spawn" | "hit-pull")
                    || s.pending.len() > 1
                    || can_force_spawn(s)
                    || !geometry::neighbors(runner.at()).any(|at| {
                        let mut moved = runner.fork();
                        moved.x = at.x;
                        moved.y = at.y;
                        geometry::empty_for(s, &moved, catalog)
                    }))
            {
                return true;
            }
            if r.kind != "bounce" && c.target_id.is_none() {
                return false;
            }
            (r.kind == "death-shot").then_some(&r.source)
        }
        "attack" => actor(),
        "skill" => actor().filter(|u| c.ability.as_ref().unwrap_or(&u.kind).is("21")),
        "move" => {
            let Some(u) = actor() else {
                return false;
            };
            if u.silenced || !u.has("u12p") || (u.mode == "move" && u.moves <= 1.) {
                return false;
            }
            // 仍要续步的冲撞击杀敌军后，王城可能只有一个强制落点，须在进入反应前检查。
            if can_force_spawn(s)
                && let Ok(at) = crate::shrines::point(c)
                && s.units
                    .iter()
                    .any(|v| v.owner != u.owner && !v.kind.is("grave") && geometry::covers(v, at))
            {
                return true;
            }
            None
        }
        // 只有范围伤害或双祭的亡语可能引发反击。纯附魔即使反制层数超出预算也仍然合法。
        "cast" if c.x.is_some() || c.row.is_some() || c.column.is_some() => None,
        "cast" if c.mode.as_deref() == Some("double") => None,
        _ => return false,
    };
    // 神行突袭会主动攻击。治疗或亡语也能引爆投石标记，引发厚脸皮之王的穿透反击。
    s.units
        .iter()
        .any(|u| u.owner == s.active && u.mode == "move" && u.runner())
        && s.units
            .iter()
            .any(|u| u.owner != s.active && u.has("23") && !u.silenced)
        && (c.kind != "cast"
            || c.mode.as_deref() != Some("double")
            || c.sacrifice_ids.as_ref().is_some_and(|ids| {
                ids.iter()
                    .any(|id| s.unit(id).is_some_and(|u| u.any(&["sage", "u21"])))
            }))
        && (source.is_some_and(|u| s.effect(u, "convert"))
            || s.units.iter().any(|u| {
                u.owner == s.active
                    && !u.silenced
                    && u.has("u18")
                    && u.piercing()
                    && s.effect(u, "convert")
            }))
}

fn has_exit(s: &State, catalog: &Catalog) -> Result<bool, String> {
    if s.winner.is_some_and(crate::model::Winner::terminal) {
        return Ok(true);
    }
    let Some(id) = crate::movement::transit(s, catalog) else {
        return Ok(true);
    };
    if let Some(r) = s.pending.first() {
        if r.kind == "bounce" {
            return Ok(true);
        }
        // 王城有落点就必须召唤。逐次扣费后重新读取棋盘和队列，最后十点可能腾出原格。
        let try_reaction = |c: &Command| {
            super::interrupt::check()?;
            if c.target_id.is_some() || c.mode.is_some() {
                return crate::ai::distribution::exact_legal(s, c, 64, catalog, Some(has_exit));
            }
            let next = crate::resolution::without_presentation(|| {
                crate::command::apply_runtime(s, c, catalog)
            })
            .map_err(|error| format!("冲撞途中反应试走失败: {error:?}"))?;
            has_exit(&next, catalog)
        };
        let mut reaction = Command::new("react");
        let points = (r.kind == "hut-spawn" && r.source.has("citadel"))
            .then(|| crate::reactions::hut_points(s, r, catalog));
        if points.as_ref().is_none_or(Vec::is_empty) && try_reaction(&reaction)? {
            return Ok(true);
        }
        if r.kind == "hut-spawn" {
            for at in points.unwrap_or_else(|| crate::reactions::hut_points(s, r, catalog)) {
                reaction.x = Some(at.x);
                reaction.y = Some(at.y);
                if try_reaction(&reaction)? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        // 放弃后无路时，牵引、死亡射击或伤害转化仍可能解围。所有随机结果都须安全。
        if r.kind == "hit-pull" {
            reaction.mode = Some("pull".into());
            return try_reaction(&reaction);
        }
        for target in s
            .pieces()
            .map(|u| Rc::<str>::from(u.id.as_str()))
            .chain((1..=2).map(|owner| geometry::base_id(owner).into()))
        {
            reaction.target_id = Some(target);
            if try_reaction(&reaction)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    // 最后一步可能撞死新随从，也可能触发名刀或随机免疫，不能只数空格。
    let u = s.unit(id).ok_or("冲撞来源不存在")?;
    let mut step = Command::new("move");
    step.unit_id = Some(id.into());
    for at in geometry::neighbors(u.at()) {
        step.x = Some(at.x);
        step.y = Some(at.y);
        if crate::ai::distribution::exact_legal(s, &step, 64, catalog, None)? {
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
        return crate::ai::distribution::exact_legal(s, c, 64, catalog, Some(has_exit));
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
    crate::ai::distribution::exact_legal(s, c, 64, catalog, None)
}

/// 枚举一个参数的规则域；最后参数执行完整预检，随机边界仍保留。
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
            // 先按阵营和普通攻击的距离下界筛选，再构造目标。保留棋子、地标、基地的原顺序。
            let attack = c
                .unit_id
                .as_deref()
                .filter(|_| c.kind == "attack" && c.path.is_none())
                .and_then(|id| s.unit(id))
                .map(|u| (u, queries.attributes(s, u, catalog).range));
            let eligible = |side, at: Point, size| {
                (step.relation != "friend" || side == actor)
                    && (step.relation != "enemy" || side != actor)
                    && attack.is_none_or(|(u, limit)| {
                        geometry::within_attack_distance(u, geometry::square_cells(size, at), limit)
                    })
            };
            let pieces = s
                .pieces()
                .filter(|v| eligible(v.side(), v.at(), v.size as usize))
                .map(geometry::Target::from);
            let bases = (1..=2)
                .filter(|&owner| !step.unit_only && eligible(owner, geometry::base_point(owner), 1))
                .map(|owner| geometry::Target {
                    id: geometry::base_id(owner).into(),
                    owner,
                    at: geometry::base_point(owner),
                    unit: None,
                });
            for t in pieces.chain(bases) {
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
            } else if action.id == "hut-spawn" {
                // 来源离场或没有落点时，规则忽略坐标，解码只保留无参数的反应。
                crate::reactions::hut_points(s, &s.pending[0], catalog)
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
                if !crate::abilities::revivable(s, record, Some(unit.owner), catalog) {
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
    if last && step.kind != "path" {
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
