//! 操作资格与参数域，供交互、预检及策略共用。
use crate::command::CommandKind;
use crate::inspection::{AttackGoal, Queries};
use crate::model::{AbilityUsage, Catalog, Command, Failure, Point, State, Unit, Winner};
use crate::movement::{charge_kind, reserve};
use crate::preparation::kind;
use crate::stats::Stats;
use crate::{abilities, combat, geometry};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::rc::Rc;

#[derive(Clone, Copy)]
pub struct Step {
    pub kind: &'static str,
    pub field: &'static str,
    pub relation: &'static str,
    pub unit_only: bool,
}
impl Step {
    pub const fn new(kind: &'static str) -> Self {
        Self {
            kind,
            field: "targetId",
            relation: "any",
            unit_only: false,
        }
    }
    const fn target(relation: &'static str, field: &'static str, unit_only: bool) -> Self {
        Self {
            kind: "target",
            field,
            relation,
            unit_only,
        }
    }
}
#[derive(Clone)]
pub struct Action {
    pub id: Cow<'static, str>,
    pub command: Command,
    pub steps: Cow<'static, [Step]>,
    pub free: bool,
    pub materials: Vec<String>,
    pub chosen: Vec<crate::model::Kind>,
}
fn action(id: impl Into<Cow<'static, str>>, c: Command, steps: &'static [Step]) -> Action {
    Action {
        id: id.into(),
        command: c,
        steps: Cow::Borrowed(steps),
        free: false,
        materials: vec![],
        chosen: vec![],
    }
}
/// 只绑定运行时实体。参数顺序、命令模式与免费标记来自内核动作表。
#[derive(Clone, Copy)]
enum Aim {
    None,
    Source,
    Path,
}
#[derive(Clone, Copy)]
enum Skip {
    Never,
    Optional,
    UnlessForcedSpawn,
}
#[derive(Clone, Copy)]
struct Plan {
    id: &'static str,
    kind: CommandKind,
    steps: &'static [Step],
    mode: Option<&'static str>,
    aim: Aim,
    charge: Option<bool>,
    ultimate: Option<bool>,
    free: bool,
}
impl Plan {
    const fn new(id: &'static str, kind: CommandKind, steps: &'static [Step]) -> Self {
        Self {
            id,
            kind,
            steps,
            mode: None,
            aim: Aim::None,
            charge: None,
            ultimate: None,
            free: false,
        }
    }
    fn bind(&self, unit: Option<&Rc<str>>, card: Option<&Rc<str>>) -> Action {
        let mut command = Command {
            kind: self.kind,
            unit_id: unit.cloned(),
            card_id: card.cloned(),
            ..Command::default()
        };
        // 仅在存在扩展参数时才分配 CommandExtras。
        if let Some(mode) = self.mode {
            command.mode = Some(mode.into());
        }
        if self.charge.is_some() {
            command.charge = self.charge;
        }
        if self.ultimate.is_some() {
            command.ultimate = self.ultimate;
        }
        match self.aim {
            Aim::None => {}
            Aim::Source => command.target_id = unit.cloned(),
            Aim::Path => command.path = Some(vec![]),
        }
        let mut a = action(self.id, command, self.steps);
        a.free = self.free;
        a
    }
}

mod plans {
    include!("../../data/action-plans.rs");
}

pub(crate) fn can_skip_reaction(s: &State, catalog: &Catalog) -> bool {
    let Some(r) = s.pending.first() else {
        return false;
    };
    match plans::reaction(&r.kind).map(|(_, skip)| skip) {
        Some(Skip::Optional) => true,
        Some(Skip::UnlessForcedSpawn) => {
            !r.source.has("citadel") || crate::reactions::hut_points(s, r, catalog).is_empty()
        }
        _ => false,
    }
}

pub fn array(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
/// 拒绝权威私有字段；预检使用无 RNG 的公开局面，首次概率分支返回 uncertain。
pub fn position(observation: &Value) -> Result<State, String> {
    for key in ["seed", "rng", "log", "events", "past", "future", "present"] {
        if observation.get(key).is_some() {
            return Err(format!("public observation contains {key}"));
        }
    }
    let mut value = observation.clone();
    value["log"] = json!([]);
    value["events"] = json!([]);
    let state: State = serde_json::from_value(value).map_err(|e| e.to_string())?;
    Ok(crate::runtime::public_view(&state, crate::runtime::viewer(&state))?.into_position())
}
pub fn actor_error(s: &State, actor: usize, c: &Command) -> Option<&'static str> {
    if ![1, 2].contains(&actor) {
        return Some("操作者必须是已认证的对局席位。");
    }
    if c.player.is_some_and(|v| v != actor) {
        return Some("命令阵营与已认证席位不一致。");
    }
    if s.winner.is_some_and(Winner::terminal) {
        return Some("对局已经结束。");
    }
    if let Some(r) = s.pending.first() {
        return (c.kind != "react" || r.owner != actor).then_some("请由效果所属玩家处理当前反应。");
    }
    if s.phase == crate::model::Phase::Draft {
        if c.kind != "choose-shrine" {
            return Some("请先秘密选择神龛。");
        }
        return s
            .shrine_draft
            .as_ref()
            .is_some_and(|d| d.committed[actor])
            .then_some("本方已经锁定神龛。");
    }
    let u = c.unit_id.as_deref().and_then(|id| s.unit(id));
    if c.unit_id.is_some() && u.is_none_or(|u| u.owner != actor) {
        return Some("不能操纵另一方或不存在的棋子。");
    }
    if actor == s.active
        || (c.kind == "skill"
            && u.is_some_and(|u| c.ability.as_ref().unwrap_or(&u.kind).is("u7") && u.has("u7")))
    {
        None
    } else {
        Some("当前操作不属于你的席位。")
    }
}
pub fn permitted_command(s: &State, actor: usize, c: &Command) -> bool {
    actor_error(s, actor, c).is_none()
}
pub fn inspect(
    s: &State,
    actor: usize,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<&'static str, String> {
    if !permitted_command(s, actor, c) {
        return Ok("invalid");
    }
    inspection_status(queries.inspect(s, c, catalog))
}
/// 仅用于确认攻击能否提交。需检查冲撞出口等后果时，调用方应使用完整预览。
pub(crate) fn attack_legality(
    s: &State,
    actor: usize,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<&'static str, String> {
    debug_assert_eq!(c.kind.as_str(), "attack");
    if !permitted_command(s, actor, c) {
        return Ok("invalid");
    }
    inspection_status(queries.inspect_attack(s, c, catalog, AttackGoal::Legality))
}
fn inspection_status(result: Result<(), Failure>) -> Result<&'static str, String> {
    match result {
        Ok(_) => Ok("available"),
        Err(Failure::Uncertain) => Ok("uncertain"),
        Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => Ok("invalid"),
        Err(Failure::Unsupported(r)) => Err(format!("unsupported rule inspection: {r}")),
    }
}
pub fn points(
    s: &State,
    actor: usize,
    c: &Command,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<Option<Vec<(Point, &'static str)>>, String> {
    if c.kind != "move" && c.kind != "deploy" && c.kind != "skill" && c.kind != "cast" {
        return Ok(None);
    }
    if !permitted_command(s, actor, c) {
        return Ok(Some(vec![]));
    }
    let domain = match queries.points(s, c, catalog) {
        Ok(Some(domain)) => domain,
        Ok(None) => return Ok(None),
        Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => return Ok(Some(vec![])),
        Err(error) => return Err(format!("point preparation failed: {error:?}")),
    };
    let mut points = vec![];
    for (at, complete) in domain {
        let status = if complete {
            "available"
        } else {
            inspection_status(queries.inspect(
                s,
                &Command {
                    x: Some(at.x),
                    y: Some(at.y),
                    ..c.clone()
                },
                catalog,
            ))?
        };
        if status != "invalid" {
            points.push((at, status));
        }
    }
    Ok(Some(points))
}
pub(crate) fn allowed(
    s: &State,
    actor: usize,
    a: &mut Action,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<bool, String> {
    if !permitted_command(s, actor, &a.command) {
        return Ok(false);
    }
    if !a.materials.is_empty() {
        return Ok(true);
    }
    if a.steps.is_empty() {
        let status = inspect(s, actor, &a.command, catalog, queries)?;
        return Ok(status != "invalid");
    }
    Ok(action_error(s, a, catalog, queries).is_none())
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn reaction_action(s: &State) -> Option<Action> {
    Some(
        plans::reaction(&s.pending.first()?.kind)?
            .0
            .bind(None, None),
    )
}
pub(crate) fn action_error(
    s: &State,
    a: &Action,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Option<&'static str> {
    if s.winner.is_some_and(Winner::terminal) {
        return Some("对局已经结束。");
    }
    let c = &a.command;
    let id = a.id.split(':').next().unwrap();
    let command = c.kind.as_str();
    if command == "react" {
        return None;
    }
    if !s.pending.is_empty() {
        return Some("先处理待结算效果。");
    }
    if command == "synthesize" {
        return (s.phase != "synthesis").then_some("合成仅限回合开始。");
    }
    if s.phase == "shrine-setup" && matches!(command, "deploy" | "equip" | "activate-aura") {
        return None;
    }
    if s.phase != "play" && command != "reroll" && id != "giant" {
        return Some("请先完成召唤阶段。");
    }
    let u = c.unit_id.as_deref().and_then(|id| s.unit(id))?;
    let stats = queries.attributes(s, u, catalog);
    let ability = c.ability.as_ref().unwrap_or(&u.kind);
    let r = reserve(u, ability, catalog);
    let usage = AbilityUsage::of(u, ability);
    if u.owner != s.active && id != "giant" {
        return Some("不是该随从所属方回合。");
    }
    if stats.frozen || stats.stunned || (stats.sleeping && id != "giant") {
        return Some("正在疲劳、休整、冰冻或眩晕中。");
    }
    if command == "attack" {
        if !combat::attacks_left(&stats) {
            return Some("没有可用攻击操作。");
        }
        return (!combat::cannon_ready(u, catalog)).then_some("回合开始需要2层攻击蓄力。");
    }
    if !a.free
        && ((u.mode != "none" && !(command == "move" && u.mode == "move"))
            || stats.operations_left <= 0.0)
    {
        return Some("本回合已选其他模式或操作已用完。");
    }
    if command == "move"
        && u.mode == "none"
        && charge_kind(u, catalog)
            .is_some_and(|k| !crate::movement::move_charge_available(reserve(u, &k, catalog)))
    {
        return Some("须先蓄力，下一回合开始才可移动。");
    }
    if id == "dash" && (!abilities::dash_charge_available(r) || abilities::dash_cost(u).is_err()) {
        return Some("需2层已就绪的技能蓄力，且生命大于10。");
    }
    if id == "cross" && !abilities::cross_available(r, usage.once) {
        return Some("需要就绪的技能蓄力，且未使用过十字浩劫。");
    }
    if id == "siphon" && (!usage.free_at(s.ply) || !abilities::siphon_slot_available(s, u, catalog))
    {
        return Some("本回合虹吸已用，或已有3条连接。");
    }
    if a.free
        && (!usage.free_at(s.ply + u.offset)
            || (id == "giant" && abilities::giant_once(usage.once).is_err()))
    {
        return Some("免费能力的次数已经用完。");
    }
    if id == "superhook"
        && !abilities::superhook_window(s, u, u.extra.get("hookReadyAt").and_then(Value::as_f64))
    {
        return Some("超级牵引仅在击杀后的下个己方回合可用。");
    }
    None
}
pub(crate) fn unit_actions(s: &State, u: &Unit, catalog: &Catalog, st: &Stats) -> Vec<Action> {
    if catalog.by_kind(&u.kind).landmark.is_some() && u.hp <= 0.0 {
        return vec![];
    }
    let mut result = vec![];
    let unit_id: Rc<str> = Rc::from(u.id.as_str());
    let bind = |p: &Plan| p.bind(Some(&unit_id), None);
    if st.movement > 0.0 {
        result.push(bind(&plans::MOVE));
    }
    if st.actions > 0.0 && (u.silenced || !u.has("firelord")) {
        let offers = plans::attacks(
            catalog.traits.signed(u),
            crate::combat::healing_attack(u, catalog),
            u.weapon("u28"),
        );
        result.extend(offers.iter().map(bind));
    }
    let d = catalog.by_kind(&u.kind);
    let ordinal = u
        .kind
        .key_ref()
        .trim_start_matches(['u', 's'])
        .trim_end_matches('p')
        .parse::<u32>()
        .ok();
    if d.spell.is_none()
        && d.weapon.is_none()
        && !d.aura
        && d.landmark.is_none()
        && !u.any(&["grave", "wall"])
        && ordinal.is_some_and(|n| {
            s.auras(u.owner).iter().any(|a| {
                a.kind.is("s9")
                    && a.parity.as_deref() == Some(if n % 2 == 1 { "odd" } else { "even" })
            })
        })
    {
        result.push(bind(&plans::SHATTER));
    }
    if ["move", "attack"].contains(&u.mode.as_str()) {
        result.push(bind(&plans::FINISH));
    }
    let mut add_abilities = |k: &crate::model::Kind, inherited: bool| {
        let d = catalog.by_kind(k);
        if d.landmark.is_some() && u.hp <= 0.0 {
            return;
        }
        let start = result.len();
        if d.movement > 0.0 && d.movement.fract() != 0.0 {
            result.push(bind(&plans::CHARGE_MOVE));
        }
        if d.actions == 0.5 {
            result.push(bind(&plans::CHARGE_ATTACK));
        }
        if !u.silenced {
            result.extend(plans::abilities(k.key_ref().as_ref()).iter().map(bind));
        }
        if inherited {
            for a in &mut result[start..] {
                a.id = format!("{}:{}", a.id, k.key_ref()).into();
                a.command.ability = Some(k.clone());
            }
        }
    };
    add_abilities(&u.kind, false);
    if !u.silenced {
        for k in u.traits.iter().flatten() {
            add_abilities(k, true);
        }
    }
    result
}
pub(crate) fn card_actions(s: &State, card: &crate::model::Card, catalog: &Catalog) -> Vec<Action> {
    let k = &card.kind;
    let d = catalog.by_kind(k);
    let card_id: Rc<str> = Rc::from(card.id.as_str());
    let plans = if d.spell.is_none() && d.weapon.is_none() && !d.aura {
        if k.is("1") {
            plans::CARD_CHARGE
        } else {
            plans::CARD_DEPLOY
        }
    } else if d.aura {
        plans::CARD_AURA
    } else if d.weapon.is_some() {
        plans::CARD_WEAPON
    } else {
        plans::spells(k.key_ref().as_ref())
    };
    let mut result: Vec<_> = plans.iter().map(|p| p.bind(None, Some(&card_id))).collect();
    for command in crate::preparation::reroll_commands(s, card, catalog) {
        let id: Cow<'static, str> = command
            .unit_id
            .as_deref()
            .map(|id| Cow::Owned(format!("reroll-{id}")))
            .unwrap_or_else(|| "self-reroll".into());
        result.push(action(id, command, &[]));
    }
    result
}
pub(crate) fn pool<'a>(s: &State, c: &Command, catalog: &'a Catalog) -> Option<&'a str> {
    let card = s.hands[s.active]
        .iter()
        .find(|v| Some(v.id.as_str()) == c.card_id.as_deref());
    match c.kind.as_str() {
        "summon" => Some(
            if s.mode.as_deref() == Some("shrine") || c.ultimate == Some(true) {
                "ultimate"
            } else {
                "normal"
            },
        ),
        "extra-summon" => Some(if c.ultimate == Some(false) {
            "normal"
        } else {
            "ultimate"
        }),
        "cast" if card.is_some_and(|v| v.kind.is("25")) => {
            Some(if s.mode.as_deref() == Some("shrine") {
                "ultimate"
            } else {
                "normal"
            })
        }
        "reroll" => card
            .and_then(|v| crate::preparation::summon_pool(v, catalog))
            .map(|pool| {
                if pool == "ultimate" {
                    "ultimate"
                } else {
                    "normal"
                }
            }),
        _ => None,
    }
}
pub fn actions(
    s: &State,
    actor: usize,
    catalog: &Catalog,
    queries: &mut Queries,
) -> Result<Vec<Action>, String> {
    let mut candidates = vec![];
    if s.winner.is_some_and(Winner::terminal) {
        return Ok(vec![]);
    }
    if let Some(r) = s.pending.first() {
        let (plan, _) = plans::reaction(&r.kind).ok_or("未知反应类型")?;
        candidates.push(plan.bind(None, None));
        candidates.push(action("react", Command::new("react"), &[]));
    } else {
        candidates.extend(plans::TURN.iter().map(|p| p.bind(None, None)));
        for u in s.pieces().filter(|u| u.owner == actor) {
            let giant = u.has("u7");
            if !giant && (actor != s.active || s.phase != "play") {
                continue;
            }
            let stats = queries.attributes(s, u, catalog);
            // 巨大化免操作预算；手牌改判独立生成，连续操作仍保留结束入口。
            if !giant && u.mode == "none" && stats.operations_left <= 0.0 && stats.remaining <= 0.0
            {
                continue;
            }
            candidates.extend(unit_actions(s, u, catalog, &stats));
        }
        if actor == s.active {
            for c in s.hands[actor].iter() {
                candidates.extend(card_actions(s, c, catalog));
            }
            if s.phase == "synthesis" {
                for r in &catalog.recipes {
                    let ids = crate::synthesis::materials(s, r);
                    if ids.len() < 3 {
                        continue;
                    }
                    let mut a = action(
                        format!("synthesize:{}", text(&r["id"])),
                        {
                            let mut command = Command::new("synthesize");
                            command.recipe_id = Some(text(&r["id"]).into());
                            command
                        },
                        if catalog[&kind(&r["result"]).key()].aura {
                            &[]
                        } else {
                            const { &[Step::new("point")] }
                        },
                    );
                    a.materials = ids;
                    candidates.push(a);
                }
            }
        }
    }
    let can_choose = crate::preparation::choice_slot(s, actor).is_some();
    let mut result = vec![];
    for mut a in candidates {
        if allowed(s, actor, &mut a, catalog, queries)? {
            if can_choose && let Some(p) = pool(s, &a.command, catalog) {
                a.chosen = catalog.pools[p].clone();
            }
            result.push(a);
        }
    }
    Ok(result)
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn turn_commands() -> Vec<Command> {
    plans::TURN
        .iter()
        .map(|p| p.bind(None, None).command)
        .collect()
}

// 同一不可变局面先排除几何上不可能完成的组合。继承技能有资源投影，仍走通用预检。
pub(crate) fn skill_target(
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

#[cfg(target_arch = "wasm32")]
pub(crate) fn known_reaction(name: &str) -> bool {
    plans::reaction(name).is_some()
}
