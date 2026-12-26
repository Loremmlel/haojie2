use crate::geometry::{adjacent, can_place, distance, empty_for};
use crate::model::{
    COMMANDS, Catalog, Command, Failure, Kind, Point, State, Unit, ensure, extra_number,
};
use serde_json::json;

pub struct Prepared {
    pub to: Point,
    pub source: MoveSource,
    pub path: Option<Vec<Point>>,
}
pub struct MoveSource {
    pub unit: Unit,
    pub starting: bool,
    pub charge: Option<Kind>,
    pub moves: f64,
    runner: bool,
    limit: f64,
    field: std::cell::OnceCell<crate::geometry::MovementField>,
}

pub fn move_charge_available(r: crate::model::Charge) -> bool {
    r.ready(1.0)
}
pub fn charge_kind(u: &Unit, catalog: &Catalog) -> Option<Kind> {
    u.native_and_traits()
        .find(|k| {
            let m = catalog.by_kind(k).movement;
            m > 0.0 && m.fract() != 0.0
        })
        .cloned()
}
pub fn reserve(u: &Unit, kind: &Kind, catalog: &Catalog) -> crate::model::Charge {
    if *kind == u.kind {
        u.reserve
    } else {
        u.ability_charges
            .as_ref()
            .and_then(|r| r.get(kind.key_ref().as_ref()))
            .copied()
            .unwrap_or_else(|| crate::model::Charge {
                charge: 0.0,
                ready_charge: 0.0,
                charge_type: if catalog.by_kind(kind).movement.fract() != 0.0 {
                    crate::model::ChargeMode::Move
                } else if kind.is("21") {
                    crate::model::ChargeMode::Skill
                } else {
                    crate::model::ChargeMode::Attack
                },
                last_charge: -1.0,
            })
    }
}

/// getStats 的移动依赖投影：只计算睡眠、冻结、眩晕、操作预算和移动力。
/// 公式和时钟来自 TS，不计算移动入口不读取的攻击、治疗和攻击光环字段。
pub struct Mobility {
    pub locked: bool,
    pub left: f64,
    pub movement: f64,
    pub limit: f64,
    pub sleeping: bool,
    pub adjacent_enemy: bool,
    pub frozen: bool,
    pub stunned: bool,
    pub attack_bonus: f64,
    pub inner_fire: bool,
}
pub fn movement_stats(s: &State, u: &Unit, catalog: &Catalog) -> (bool, f64, f64) {
    let q = mobility(s, u, catalog);
    (q.locked, q.left, q.movement)
}
pub fn mobility(s: &State, u: &Unit, catalog: &Catalog) -> Mobility {
    let age = s.turn(u.owner) + u.offset / 2.0 - u.born;
    let sleeping = if catalog.by_kind(&u.kind).landmark.is_some() {
        u.hp <= 0.0
    } else {
        age <= 0.0 || (!u.silenced && u.has("23") && age < 2.0)
    };
    let (mut frozen, mut stunned, mut inner_fire, mut attack_bonus) = (false, false, false, 0.);
    for e in &u.effects {
        if s.active_effect(e, Some(u)) {
            match e.kind {
                crate::model::EffectKind::Freeze => frozen = true,
                crate::model::EffectKind::Stun => stunned = true,
                crate::model::EffectKind::InnerFire => inner_fire = true,
                crate::model::EffectKind::Attack => attack_bonus += u.attack_effect_amount(e),
                _ => {}
            }
        }
    }
    let locked = sleeping || frozen || stunned;
    let limit = (if !u.silenced && u.has("u27") && age == 1.0 {
        2.0
    } else {
        1.0
    }) + extra_number(u, "extraOperations");
    let left = if locked {
        0.0
    } else {
        (limit - u.operations).max(0.0)
    };
    let adjacent_enemy = !u.silenced
        && u.has("12")
        && s.units
            .iter()
            .any(|v| v.side() != u.owner && v.id != u.id && adjacent(u, v));
    let movement = catalog.by_kind(&u.kind).movement - f64::from(adjacent_enemy);
    Mobility {
        locked,
        left,
        movement,
        limit,
        sleeping,
        adjacent_enemy,
        frozen,
        stunned,
        attack_bonus,
        inner_fire,
    }
}
pub fn stage(s: &State, c: &Command, catalog: &Catalog) -> Result<(), Failure> {
    stage_with_transit(s, c, || transit(s, catalog).map(str::to_owned))
}
pub fn transit<'a>(s: &'a State, catalog: &Catalog) -> Option<&'a str> {
    if let Some(id) = s.transit_unit_id.as_deref() {
        return Some(id);
    }
    s.units
        .iter()
        .find(|u| {
            u.owner == s.active
                && (u.has("u12") || u.has("u12p"))
                && u.mode == "move"
                && !empty_for(s, u, catalog)
        })
        .map(|u| u.id.as_str())
}
/// 正式移动指定过渡占位归属；反应、死亡或回到空地后清除。
pub fn refresh_transit(s: &mut State, c: &Command, catalog: &Catalog) {
    let id = if c.kind == "move" {
        c.unit_id.as_deref()
    } else {
        s.transit_unit_id.as_deref()
    };
    let moving = id
        .and_then(|id| s.unit(id))
        .filter(|u| {
            u.owner == s.active
                && u.mode == "move"
                && (u.has("u12") || u.has("u12p"))
                && !empty_for(s, u, catalog)
        })
        .map(|u| u.id.clone());
    s.transit_unit_id = moving.map(Into::into).into();
}
pub fn stage_with_transit(
    s: &State,
    c: &Command,
    transit: impl FnOnce() -> Option<String>,
) -> Result<(), Failure> {
    if !COMMANDS.contains(&c.kind.as_str()) {
        return Err(Failure::Unsupported("command-kind"));
    }
    ensure(
        s.version == 2,
        "此命令只接受浩劫2.0局面；旧版对局不会被静默迁移。",
    )?;
    ensure(
        !s.winner.is_some_and(crate::model::Winner::terminal),
        "对局已经结束，可悔棋或开新局。",
    )?;
    ensure(
        s.pending.is_empty() || c.kind == "react",
        "请先处理当前待结算效果。",
    )?;
    ensure(
        s.summon_slots != -1.0 || c.kind == "react",
        "当前正在结算回合结束效果。",
    )?;
    let transit = transit();
    ensure(
        c.kind == "react"
            || transit
                .as_deref()
                .is_none_or(|id| c.kind == "move" && c.unit_id.as_deref() == Some(id)),
        "冲撞移动正在经过其他占位，必须先完成弹出或回到空地。",
    )?;
    let giant = c.kind == "skill"
        && c.ability
            .as_ref()
            .or_else(|| s.unit(c.unit_id.as_deref().unwrap_or("")).map(|u| &u.kind))
            .is_some_and(|k| k.is("u7"));
    ensure(
        s.phase != "shrine-draft" || c.kind == "choose-shrine",
        "请先秘密选择神龛。",
    )?;
    ensure(
        s.phase != "shrine-setup"
            || ["deploy", "equip", "activate-aura", "finish-shrine-setup"]
                .contains(&c.kind.as_str()),
        "第0回合仅能部署、装备、启用或储存神龛。",
    )?;
    ensure(
        s.summon_offer.is_none() || c.kind == "choose-summons",
        "请先从候选召唤中选出两个结果。",
    )?;
    ensure(
        s.phase != "synthesis"
            || giant
            || ["react", "skip-synthesis", "synthesize", "craft"].contains(&c.kind.as_str()),
        "请先选择合成，或跳过合成进入召唤。",
    )?;
    ensure(
        giant
            || s.phase == "play"
            || s.phase == "shrine-setup"
            || [
                "activate-aura",
                "extra-summon",
                "choose-summons",
                "summon",
                "begin",
                "reroll",
                "react",
                "skip-synthesis",
                "choose-shrine",
                "finish-shrine-setup",
                "synthesize",
                "craft",
            ]
            .contains(&c.kind.as_str()),
        "先完成回合开始的召唤选择，再进入行动阶段。",
    )?;
    Ok(())
}
pub fn actor<'a>(s: &'a State, c: &Command, catalog: &Catalog) -> Result<&'a Unit, Failure> {
    let u = s
        .pieces()
        .find(|u| c.unit_id.as_deref() == Some(&u.id))
        .ok_or(Failure::Invalid("请选择仍在场上的随从。"))?;
    ensure(s.phase == "play", "请先完成回合开始阶段。")?;
    ensure(u.side() == s.active, "不是该随从的回合。")?;
    ensure(
        !movement_stats(s, u, catalog).0,
        "该随从正在疲劳、休整、冰冻或眩晕中。",
    )?;
    Ok(u)
}
pub fn prepare_finish(s: &State, c: &Command, catalog: &Catalog) -> Result<(), Failure> {
    let u = actor(s, c, catalog)?;
    ensure(
        u.mode == "attack" || (u.mode == "move" && (u.runner() || u.size > 1.0)),
        "没有可提前结束的连续操作。",
    )?;
    ensure(
        !u.runner() || empty_for(s, u, catalog),
        "必须先移到空地，不能结束在另一个棋子、地标或基地内。",
    )
}
/// 模式和资源只在当前观察内准备；规则执行复用相同函数，目标和路径仍逐个精确验证。
pub fn move_source(s: &State, u: Unit, catalog: &Catalog) -> Result<MoveSource, Failure> {
    ensure(
        catalog.by_kind(&u.kind).landmark.is_none(),
        "地标不能移动。",
    )?;
    ensure(
        u.mode == "none" || u.mode == "move",
        "本回合已选择另一操作模式，剩余攻击不能换成移动或技能。",
    )?;
    let starting = u.mode == "none";
    let (_, left, mut limit) = movement_stats(s, &u, catalog);
    if starting {
        ensure(left > 0.0, "本回合操作已用完。")?;
    }
    let charge = charge_kind(&u, catalog);
    let ready = charge.as_ref().is_some_and(|k| {
        let r = reserve(&u, k, catalog);
        move_charge_available(r) && r.charge_type.as_str() == "move"
    });
    let mut moves = if starting { 0.0 } else { u.moves };
    let runner = u.runner();
    if runner {
        if starting {
            ensure(ready, "需要在回合开始已有1层移动蓄力。")?;
            moves = 5.0;
        }
    } else if u.size > 1.0 {
        if starting {
            if charge.is_some() {
                ensure(ready, "分数移动须先蓄力。")?;
                if limit.fract() != 0.0 {
                    limit *= 2.0;
                }
            }
            moves = limit.floor();
        }
    } else if charge.is_some() {
        ensure(ready, "分数移动需要在回合开始已有1层移动蓄力。")?;
        if limit.fract() != 0.0 {
            limit *= 2.0;
        }
    }
    Ok(MoveSource {
        unit: u,
        starting,
        charge,
        moves,
        runner,
        limit,
        field: Default::default(),
    })
}
/// 单格冲撞者可穿过占位，大体型始终校验整块占位。
pub(super) fn can_enter(s: &State, u: &Unit, p: Point, catalog: &Catalog) -> bool {
    if u.size > 1.0 {
        can_place(s, u, p, catalog)
    } else {
        crate::geometry::inside(p)
    }
}

const INVALID_MOVE: &str = "移动距离、路径、占位或独行侠禁区不合法。";

/// 冲撞和大体型都逐格移动。冲撞不走普通占位索引，后续仍须模拟碰撞与离场。
fn check_step(
    s: &State,
    source: &MoveSource,
    to: Point,
    catalog: &Catalog,
    query: Option<&crate::geometry::PlacementQuery>,
) -> Result<(), Failure> {
    let u = &source.unit;
    let step = source.moves > 0.0 && distance(u.at(), to) == 1.0;
    if source.runner {
        ensure(
            step && can_enter(s, u, to, catalog),
            "每次沿四向移动一格，不能越界或使大体型重叠。",
        )
    } else {
        ensure(
            step && query.map_or_else(
                || can_place(s, u, to, catalog),
                |q| q.can_place(s, u, to, catalog),
            ),
            "2×2每次整体向一个方向移动一小格，四格均须合法且不能重叠。",
        )
    }
}

/// 对应 TS moveDestinations.contains；点域和批量预检只验证可达性，正式移动才展开路径。
/// 返回是否可直接判为 available；冲撞保留后续完整规则模拟。
pub fn move_contains(
    s: &State,
    source: &MoveSource,
    to: Point,
    catalog: &Catalog,
    query: &crate::geometry::PlacementQuery,
) -> Result<bool, Failure> {
    let u = &source.unit;
    if source.runner || u.size > 1.0 {
        check_step(s, source, to, catalog, Some(query))?;
        return Ok(!source.runner);
    }
    // 普通一步尚未建场时，只需检查相邻终点。直线三格仍须检查整条路径。
    let straight = u.has("13") && !u.silenced;
    if !straight && source.limit > 0. && source.field.get().is_none() && distance(u.at(), to) == 1.
    {
        ensure(query.can_place(s, u, to, catalog), INVALID_MOVE)?;
        return Ok(true);
    }
    let field = source.field.get_or_init(|| {
        crate::geometry::MovementField::new(u, source.limit, straight, |at| {
            query.can_place(s, u, at, catalog)
        })
    });
    ensure(field.has(to), INVALID_MOVE)?;
    Ok(true)
}

/// 与可达场按步扩展的上限一致，按原行序筛选候选，实际合法性仍由 move_contains 判定。
pub(super) fn move_candidates(source: &MoveSource) -> impl Iterator<Item = Point> + use<> {
    let u = &source.unit;
    let radius = if source.runner || u.size > 1. {
        1
    } else if u.has("13") && !u.silenced {
        3
    } else {
        source.limit.ceil().clamp(0., 22.) as i32
    };
    let (x0, y0) = (u.x as i32, u.y as i32);
    ((y0 - radius).max(1)..=(y0 + radius).min(13)).flat_map(move |y| {
        let dx = radius - (y - y0).abs();
        ((x0 - dx).max(1)..=(x0 + dx).min(9))
            .filter(move |&x| (x, y) != (x0, y0))
            .map(move |x| Point {
                x: x as f64,
                y: y as f64,
            })
    })
}
pub fn prepare_move(s: &State, c: &Command, catalog: &Catalog) -> Result<Prepared, Failure> {
    let u = actor(s, c, catalog)?.fork();
    let to = crate::shrines::point(c)?;
    let source = move_source(s, u, catalog)?;
    let u = &source.unit;
    let path = if source.runner || u.size > 1.0 {
        check_step(s, &source, to, catalog, None)?;
        (!source.runner).then(|| vec![u.at(), to])
    } else {
        Some(
            crate::geometry::movement_path(
                s,
                u,
                to,
                source.limit,
                u.has("13") && !u.silenced,
                catalog,
            )
            .ok_or(Failure::Invalid(INVALID_MOVE))?,
        )
    };
    Ok(Prepared { source, to, path })
}
pub fn finish(u: &mut Unit) {
    if !u.bonus_sequence {
        u.operations += 1.0;
    }
    u.bonus_sequence = false;
    u.mode = "none".into();
    u.shots = 0.0;
    u.moves = 0.0;
}
pub fn choose_skill(s: &mut State, id: &str, catalog: &Catalog) -> Result<(), Failure> {
    let u = s
        .unit(id)
        .ok_or(Failure::Invalid("请选择仍在场上的随从。"))?;
    ensure(
        u.mode == "none" || u.mode == "skill",
        "本回合已选择另一操作模式，剩余攻击不能换成移动或技能。",
    )?;
    if u.mode == "none" {
        ensure(
            crate::stats::stats(s, u, catalog).operations_left > 0.0,
            "本回合操作已用完。",
        )?;
        let u = s.unit_mut(id).unwrap();
        u.mode = "skill".into();
        u.shots = 0.0;
        u.moves = 0.0;
    }
    Ok(())
}
pub fn consume(u: &mut Unit, kind: &Kind, catalog: &Catalog) {
    let mut r = reserve(u, kind, catalog);
    r.charge = 0.0;
    r.ready_charge = 0.0;
    if *kind == u.kind {
        u.reserve = r;
    } else {
        u.ability_charges
            .get_or_insert_with(Default::default)
            .insert(kind.key(), r);
    }
}

pub fn sync(s: &mut State, catalog: &Catalog) {
    crate::resolution::normalize_guards(s);
    sync_banners(s, catalog);
    crate::stats::prune_siphons(s, catalog);
    s.deploy_rows = Default::default();
}
pub fn sync_banners(s: &mut State, catalog: &Catalog) {
    if s.landmarks.is_none() && !s.units.placement().banner_changes() {
        return;
    }
    let mut banners = [0.0; 3];
    for l in s.landmarks() {
        if l.live() && !l.silenced && l.has("s8") {
            banners[l.owner] += 10.0;
        }
    }
    for u in s.units.iter_mut().chain(s.landmarks.iter_mut().flatten()) {
        let eligible = catalog.by_kind(&u.kind).landmark.is_none() || u.live();
        let next = if eligible && u.side() == u.owner {
            banners[u.owner]
        } else {
            0.0
        };
        let old = extra_number(u, "bannerHp");
        if next != old {
            u.max_hp += next - old;
            if next > old && u.hp > 0.0 {
                u.hp += next - old;
            }
            u.extra.insert("bannerHp".into(), json!(next));
            if u.hp > u.max_hp {
                u.extra.insert("overMaxFromBanner".into(), json!(true));
            }
        }
        if u.hp <= u.max_hp && u.extra.contains_key("overMaxFromBanner") {
            u.extra.remove("overMaxFromBanner");
        }
    }
}

/// 完整的切片命令：先只读准备，再复制并结算；任何失败不改输入，也不执行 TS 回退。
pub fn apply(previous: &State, c: &Command, catalog: &Catalog) -> Result<State, Failure> {
    let prepared = if c.kind == "finish-mode" {
        prepare_finish(previous, c, catalog)?;
        None
    } else {
        Some(prepare_move(previous, c, catalog)?)
    };
    let mut s = previous.fork_command();
    if c.kind == "finish-mode" {
        let u = s.unit_mut(c.unit_id.as_deref().unwrap()).unwrap();
        let was_move = u.mode == "move";
        finish(u);
        if was_move && u.weapon("u16") {
            u.bonus_attacks += 1.0;
        }
    } else {
        let p = prepared.unwrap();
        let u = s
            .units
            .iter_mut()
            .find(|u| u.id == p.source.unit.id)
            .unwrap();
        let from = u.at();
        let actor = u.actor_event();
        if p.source.starting {
            u.mode = "move".into();
            u.shots = 0.0;
            u.moves = 0.0;
        }
        let id = format!("e{}", s.serial);
        s.serial += 1;
        s.events.push(json!({"type":"move","id":id,"causeId":id,"actor":actor,"subject":actor,"from":from,"to":p.to,"path":p.path,"unitId":u.id,"owner":u.owner}));
        u.x = p.to.x;
        u.y = p.to.y;
        if let Some(kind) = &p.source.charge
            && (u.size == 1.0 || p.source.starting)
        {
            consume(u, kind, catalog);
        }
        if u.size > 1.0 {
            u.moves = p.source.moves - 1.0;
        }
        if u.size == 1.0 || u.moves == 0.0 {
            finish(u);
            if u.weapon("u16") {
                u.bonus_attacks += 1.0;
            }
        }
    }
    sync(&mut s, catalog);
    crate::resolution::terminal(&mut s, &mut crate::resolution::Resolution::default());
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};

    #[test]
    fn bounded_moves_match_the_full_field_in_row_order() {
        for (kind, size, limit) in [
            ("1", 1., 0.5),
            ("1", 1., 2.5),
            ("13", 1., 1.),
            ("1", 2., 2.),
            ("u12p", 1., 5.),
        ] {
            let (catalog, mut s) = play_state(713);
            place_unit(&mut s, kind, 1, 2., 3., "a", &catalog).size = size;
            place_unit(&mut s, "1", 2, 2., 2., "b", &catalog);
            let u = s.unit("a").unwrap();
            let q = s.units.placement();
            let source = MoveSource {
                unit: u.fork(),
                starting: true,
                charge: None,
                moves: 2.,
                runner: u.runner(),
                limit,
                field: Default::default(),
            };
            let field = crate::geometry::MovementField::new(u, limit, u.has("13"), |p| {
                q.can_place(&s, u, p, &catalog)
            });
            let expected: Vec<_> = crate::geometry::all_cells()
                .filter(|&p| {
                    if source.runner || size > 1. {
                        check_step(&s, &source, p, &catalog, Some(q)).is_ok()
                    } else {
                        field.has(p)
                    }
                })
                .collect();
            let actual: Vec<_> = move_candidates(&source)
                .filter(|&p| move_contains(&s, &source, p, &catalog, q).is_ok())
                .collect();
            assert_eq!(actual, expected, "{kind} {size} {limit}");
        }
    }

    #[test]
    fn runner_transit_survives_serialization_order_and_inactive_mode() {
        for size in [1.0, 2.0] {
            for reversed in [false, true] {
                let (catalog, mut s) = play_state(731280053);
                let stationary = place_unit(&mut s, "u12p", 1, 4.0, 6.0, "stationary", &catalog);
                stationary.size = size;
                stationary.mode = "move".into();
                stationary.moves = 1.0;
                let mover = place_unit(&mut s, "u12p", 1, 3.0, 6.0, "mover", &catalog);
                mover.reserve.charge = 1.0;
                mover.reserve.ready_charge = 1.0;
                mover.reserve.charge_type = crate::model::ChargeMode::Move;
                if reversed {
                    s.units.reverse();
                }
                let mut c = Command::new("move");
                c.unit_id = Some("mover".into());
                c.x = Some(4.0);
                c.y = Some(6.0);
                let entered = crate::command::apply_runtime(&s, &c, &catalog).unwrap();
                assert_eq!(transit(&entered, &catalog), Some("mover"));
                let restored: State =
                    serde_json::from_slice(&serde_json::to_vec(&entered).unwrap()).unwrap();
                c.x = Some(3.0);
                let escaped = crate::command::apply_runtime(&restored, &c, &catalog).unwrap();
                assert_eq!(transit(&escaped, &catalog), None);
                assert!(escaped.transit_unit_id.is_none());
                assert_eq!(escaped.unit("stationary").unwrap().moves, 1.0);
                assert!(crate::lifecycle::prepare_end(&escaped, &catalog).is_ok());
            }
        }
        for active in [1, 2] {
            let (catalog, mut state) = play_state(731280053);
            state.active = active;
            for (owner, id) in [(3 - active, "stationary"), (active, "mover")] {
                let unit = place_unit(&mut state, "u12p", owner, 4.0, 6.0, id, &catalog);
                unit.mode = "move".into();
                unit.moves = 1.0;
            }
            assert_eq!(transit(&state, &catalog), Some("mover"));
            let mut command = Command::new("move");
            command.unit_id = Some("mover".into());
            command.x = Some(5.0);
            command.y = Some(6.0);
            let next = crate::command::apply_runtime(&state, &command, &catalog).unwrap();
            assert_eq!(state.unit("mover").unwrap().x, 4.0);
            assert_eq!(next.unit("mover").unwrap().x, 5.0);
            assert!(crate::lifecycle::prepare_end(&next, &catalog).is_ok());
        }
    }
}
