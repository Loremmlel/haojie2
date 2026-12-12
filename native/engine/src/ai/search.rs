mod reply_tree;
mod turn_tree;
use super::{
    candidates,
    distribution::{self, Distribution, Outcome},
    evaluation,
    keys::{self, SearchState},
    ranking::command_priority,
    settings::Difficulty,
};
use crate::{
    geometry,
    model::{Catalog, Command, State, Winner},
    runtime,
};
use reply_tree::{ReplyTree, rollout_value};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Clone)]
struct Step {
    before: String,
    command: Command,
}
#[derive(Clone)]
struct Node {
    outcomes: Vec<Outcome>,
    score: f64,
    path: Vec<Step>,
    root: String,
    expandable: bool,
    sampled: bool,
}
struct Context<'a> {
    catalog: &'a Catalog,
    count: usize,
    candidates: usize,
    sampled: usize,
    replies: usize,
    depth: usize,
    max: usize,
    stop_at: usize,
    side: usize,
    difficulty: Difficulty,
    cache: HashMap<(Rc<str>, usize), f64>,
    scenario_seed: u32,
    first: usize,
    deadline: Option<Instant>,
}
impl Context<'_> {
    fn stopped(&self) -> bool {
        self.count >= self.stop_at || self.deadline.is_some_and(|until| Instant::now() >= until)
    }
    fn value(&mut self, s: &SearchState) -> f64 {
        let key = (s.position(), self.first);
        if let Some(v) = self.cache.get(&key) {
            return *v;
        }
        let v = if self.difficulty == Difficulty::Extreme {
            evaluation::extreme(s, self.side, self.first, self.catalog)["total"]
                .as_f64()
                .unwrap()
        } else {
            evaluation::evaluate(s, self.side, self.catalog)
        };
        if self.cache.len() > 3000 {
            self.cache.clear();
        }
        self.cache.insert(key, v);
        v
    }
    fn expectation(&mut self, out: &[Outcome]) -> f64 {
        let scores: Vec<_> = out.iter().map(|o| self.value(&o.state)).collect();
        let mean = out
            .iter()
            .zip(&scores)
            .map(|(o, s)| o.weight * s)
            .sum::<f64>();
        mean - if matches!(self.difficulty, Difficulty::Hard | Difficulty::Extreme) {
            0.06
        } else {
            0.
        } * out
            .iter()
            .zip(&scores)
            .map(|(o, s)| o.weight * (mean - s).max(0.))
            .sum::<f64>()
    }
    fn scenario(&self, s: &State, c: &Command, sample: usize) -> String {
        let u = c.unit_id.as_deref().and_then(|id| s.unit(id));
        let mut values = vec![
            json!(self.scenario_seed),
            json!(sample),
            json!(s.ply),
            json!(s.summon_slots),
            json!(c.kind),
            json!(c.unit_id),
            json!(c.card_id),
            json!(u.map(|u| u.shots)),
            json!(u.map(|u| u.moves)),
            json!(u.map(|u| u.operations)),
            json!(u.map(|u| u.free_used)),
        ];
        if let Some(value) = u.and_then(|u| u.extra.get("rerollUsedPly")) {
            values.push(value.clone());
        }
        crate::canonical::key(&json!(values))
    }
    fn simulate(
        &mut self,
        s: &SearchState,
        c: &Command,
        limit: usize,
        samples: usize,
        salt: usize,
        key: Option<&str>,
    ) -> Result<Distribution, String> {
        let seed = || match key {
            Some(key) => crate::canonical::digest(&json!(key)) as u32,
            None => crate::canonical::digest(&json!([s.position(), keys::command(c), salt])) as u32,
        };
        let d = distribution::distribution(s, c, limit, Some((samples, &seed)), self.catalog)?;
        self.count += d.attempts;
        if d.sampled {
            self.sampled += 1;
        }
        Ok(d)
    }
}
fn terminal(s: &State) -> bool {
    s.winner.is_some_and(Winner::terminal)
}
/// 窄推演也要保留能活到下一回合的部署格，必须挡线时优先保住基地。
fn cover_deployment(s: &State, commands: &mut [Command], lean: bool, catalog: &Catalog) {
    if commands.len() < 2 || commands[0].kind != "deploy" || commands[0].charge == Some(true) {
        return;
    }
    let Some(card) = crate::preparation::card(s, &commands[0]) else {
        return;
    };
    if card.kind.is("u1") {
        return;
    }
    let at = |c: &Command| crate::model::Point {
        x: c.x.unwrap(),
        y: c.y.unwrap(),
    };
    let mut u = super::ranking::ghost(
        s,
        &card.kind.key(),
        s.active,
        s.turn(s.active),
        at(&commands[0]),
        catalog,
    );
    // 对方看得到延迟法术，模拟部署也要避开下一回合能兑现的处决和策反。
    let carriers: Vec<_> = s
        .units
        .iter()
        .filter(|v| {
            v.owner != s.active
                && v.effects
                    .iter()
                    .any(|e| e.kind == "execute" || e.kind == "convert")
        })
        .collect();
    let safe = |defender: &crate::model::Unit| {
        if super::threats::incoming(s, defender, false, catalog) >= defender.hp {
            return false;
        }
        if carriers.is_empty() {
            return true;
        }
        let mut view = s.fork();
        view.units.push(defender.fork());
        !carriers.iter().any(|v| {
            v.effects.iter().any(|e| {
                (e.kind == "execute" || e.kind == "convert")
                    && super::threats::payload(
                        &view,
                        v,
                        &e.kind,
                        &|target| if target.id == defender.id { 1. } else { 0. },
                        catalog,
                    ) > 0.
            })
        })
    };
    if !safe(&u) {
        let slot =
            usize::from(super::threats::base_threat(s, s.active, catalog) >= s.bases[s.active]);
        for i in 1..commands.len() {
            let p = at(&commands[i]);
            u.x = p.x;
            u.y = p.y;
            if safe(&u) {
                if i > slot {
                    commands[slot..=i].rotate_right(1);
                }
                break;
            }
        }
    }
    // 保留原首选，另给可以存活并还击威胁基地者的部署位置一个名额。
    if lean || commands.len() < 3 {
        return;
    }
    let foe = 3 - s.active;
    let view = super::spatial::action_window(s, foe, false);
    let home = geometry::find_target(&view, &format!("base-{}", s.active)).unwrap();
    let mut raider = None;
    let mut danger = 0.;
    for v in view.units.iter().filter(|v| v.side() == foe) {
        let risk = super::exchange::siege(
            &view,
            v,
            &home,
            super::threats::pressure(&view, v, &home, "", catalog),
            catalog,
        );
        if let Some((score, landing)) = risk
            && score > danger
        {
            danger = score;
            raider = Some((v, landing));
        }
    }
    let Some((raider, landing)) = raider else {
        return;
    };
    let counter = super::spatial::action_window(s, s.active, true);
    let Some(victim) = counter.unit(&raider.id) else {
        return;
    };
    let mut moved = victim.fork();
    moved.x = landing.x;
    moved.y = landing.y;
    let target = geometry::Target::from(&moved);
    // 若对方还需移动，可先占住进攻落点，或者从安全位置瞄准该格。
    for i in 0..commands.len() {
        let p = at(&commands[i]);
        u.x = p.x;
        u.y = p.y;
        let range = super::spatial::stats_for(&counter, &u, catalog).range;
        if geometry::distance(p, target.at) <= range + 2. * (u.size + victim.size - 2.)
            && safe(&u)
            && (p == landing
                || super::threats::pressure(&counter, &u, &target, &victim.id, catalog) > 0.)
        {
            if i > 1 {
                commands[1..=i].rotate_right(1);
            }
            break;
        }
    }
}
fn expand(
    ctx: &mut Context,
    s: &SearchState,
    path: &[Step],
    level: Difficulty,
    trial: Option<(usize, bool)>,
) -> Result<Vec<Node>, String> {
    super::spatial::with_cache(s, || expand_inner(ctx, s, path, level, trial))
}
fn expand_inner(
    ctx: &mut Context,
    s: &SearchState,
    path: &[Step],
    level: Difficulty,
    trial: Option<(usize, bool)>,
) -> Result<Vec<Node>, String> {
    let lean = trial.is_some();
    let (salt, raid) = trial.unwrap_or_default();
    let settings = level.settings();
    let extreme = ctx.difficulty == Difficulty::Extreme;
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    let mut work: Vec<_> = candidates::groups(s, level, lean, ctx.catalog)?
        .into_iter()
        .map(|mut g| {
            if lean || !path.is_empty() {
                g.keep = 1;
            }
            if extreme {
                if lean
                    && matches!(g.family.as_str(), "summon" | "bonus-summon")
                    && g.commands.iter().any(|cmd| cmd.ultimate == Some(true))
                {
                    g.commands.retain(|cmd| cmd.ultimate == Some(true));
                }
                if !path.is_empty() && !g.family.ends_with(":move") {
                    g.keep = 2;
                }
            }
            (g, 0usize, 0usize)
        })
        .collect();
    // 根要保底合法命令，内部节点若在生成候选时到点，保留上一次完整估值。
    if extreme && (lean || !path.is_empty()) && ctx.stopped() {
        return Ok(result);
    }
    if raid && s.pending.is_empty() {
        let base = format!("base-{}", 3 - s.active);
        // 与 TS 一样先预检直攻，射手不能重复打基地时保留常规选择。
        let mut shot = None;
        'groups: for (i, (g, _, _)) in work.iter().enumerate() {
            if !g.family.ends_with(":attack") {
                continue;
            }
            for (j, cmd) in g.commands.iter().enumerate() {
                if cmd.target_id.as_deref() == Some(base.as_str())
                    && super::spatial::with_queries(s, |q| {
                        crate::options::inspect(s, s.active, cmd, ctx.catalog, q)
                    })? != "invalid"
                {
                    shot = Some((i, j));
                    break 'groups;
                }
            }
        }
        if let Some((i, index)) = shot {
            work.swap(0, i);
            work.truncate(1);
            work[0].0.commands.swap(0, index);
            work[0].0.commands.truncate(1);
        }
    }
    if lean {
        let mut priorities = Vec::new();
        for (g, _, _) in &mut work {
            priorities.push(g.priority.unwrap_or_else(|| {
                command_priority(s, &g.commands(s, ctx.catalog)[0], ctx.catalog)
            }));
        }
        let mut order: Vec<_> = (0..work.len()).collect();
        order.sort_by(|a, b| priorities[*b].total_cmp(&priorities[*a]));
        work = order
            .into_iter()
            .take(if extreme { 5 } else { 3 })
            .map(|i| work[i].clone())
            .collect();
    } else if extreme {
        work.sort_by(|a, b| {
            b.0.priority
                .unwrap_or(0.)
                .total_cmp(&a.0.priority.unwrap_or(0.))
        });
    }
    let local_start = ctx.count;
    let forced = lean && work.len() == 1;
    let local_limit = if lean {
        usize::MAX
    } else if !path.is_empty() {
        if extreme { 36 } else { 24 }
    } else {
        40.max((ctx.max as f64 * 0.16).floor() as usize)
    };
    let mut live = work.len();
    while live > 0 {
        let pass_start = result.len();
        live = 0;
        for (g, index, accepted) in &mut work {
            if *accepted >= g.keep {
                continue;
            }
            let length = g.commands(s, ctx.catalog).len();
            if extreme && *index == 0 {
                cover_deployment(s, &mut g.commands, lean, ctx.catalog);
            }
            if *index >= length {
                continue;
            }
            if extreme && result.is_empty() && (lean || !path.is_empty()) && ctx.stopped() {
                return Ok(result);
            }
            live += 1;
            if (ctx.stopped() || ctx.count - local_start >= local_limit)
                && !result.is_empty()
                && !(s.phase == "summon" && g.family == "summon" && *accepted < g.keep)
            {
                return Ok(result);
            }
            let command = g.commands[*index].clone();
            *index += 1;
            let key = keys::command(&command);
            if !seen.insert(key.clone()) {
                continue;
            }
            let scenario = lean.then(|| ctx.scenario(s, &command, salt));
            let d = ctx.simulate(
                s,
                &command,
                if lean && extreme {
                    6
                } else if lean {
                    2
                } else if command.kind == "summon" {
                    64
                } else {
                    settings.chance_limit
                },
                if lean { 1 } else { settings.samples },
                salt,
                scenario.as_deref(),
            )?;
            if !d.outcomes.is_empty() {
                ctx.candidates += 1;
                *accepted += 1;
                if !lean {
                    ctx.depth = ctx.depth.max(path.len() + 1);
                }
                let mut next_path = path.to_vec();
                next_path.push(Step {
                    before: s.fingerprint().to_owned(),
                    command,
                });
                let only = if d.outcomes.len() == 1 {
                    Some(&d.outcomes[0].state)
                } else {
                    None
                };
                let expandable = (!extreme || !d.sampled)
                    && only.is_some_and(|v| {
                        !terminal(v)
                            && v.active == s.active
                            && v.phase == s.phase
                            && runtime::viewer(v) == runtime::viewer(s)
                    });
                // 推演中只有一个候选就直接执行，回合边界仍正常评分。
                let score = if forced {
                    0.
                } else {
                    ctx.expectation(&d.outcomes)
                        - next_path
                            .iter()
                            .filter(|p| p.command.kind == "move")
                            .count() as f64
                            * 0.2
                };
                result.push(Node {
                    outcomes: d.outcomes,
                    sampled: d.sampled,
                    score,
                    path: next_path,
                    root: if path.is_empty() {
                        key
                    } else {
                        keys::command(&path[0].command)
                    },
                    expandable,
                });
                if extreme && !lean && proven_win(result.last().unwrap(), runtime::viewer(s)) {
                    return Ok(result);
                }
            }
        }
        if !lean && path.is_empty() && !ctx.stopped() && (!extreme || pass_start == 0) {
            let new = result[pass_start..].to_vec();
            result.extend(attack_continuations(ctx, &new, level)?);
            let new = result[pass_start..].to_vec();
            result.extend(deployment_continuations(ctx, s, &new)?);
        }
    }
    Ok(result)
}
fn deployment_continuations(
    ctx: &mut Context,
    before: &State,
    roots: &[Node],
) -> Result<Vec<Node>, String> {
    let rows = geometry::deployment_rows(before, before.active);
    let mut added = Vec::new();
    for root in roots {
        if ctx.stopped() {
            break;
        }
        if root.path.last().is_none_or(|p| p.command.kind != "move")
            || !root.expandable
            || root.sampled
            || root.outcomes.len() != 1
        {
            continue;
        }
        let state = &root.outcomes[0].state;
        if !state.pending.is_empty() {
            continue;
        }
        let gained: Vec<_> = geometry::deployment_rows(state, state.active)
            .into_iter()
            .filter(|y| !rows.contains(y))
            .collect();
        if gained.is_empty() {
            continue;
        }
        for command in candidates::deployment_candidates(state, &gained, ctx.catalog)
            .into_iter()
            .take(4)
        {
            if ctx.stopped() {
                break;
            }
            let d = ctx.simulate(state, &command, 1, 1, 0, None)?;
            if d.outcomes.is_empty() {
                continue;
            }
            ctx.candidates += 1;
            let expandable = (ctx.difficulty != Difficulty::Extreme || !d.sampled)
                && d.outcomes.len() == 1
                && !terminal(&d.outcomes[0].state)
                && d.outcomes[0].state.pending.is_empty()
                && d.outcomes[0].state.active == state.active;
            let mut path = root.path.clone();
            path.push(Step {
                before: state.fingerprint().to_owned(),
                command,
            });
            ctx.depth = ctx.depth.max(path.len());
            added.push(Node {
                score: ctx.expectation(&d.outcomes) - 0.2,
                outcomes: d.outcomes,
                sampled: d.sampled,
                root: root.root.clone(),
                path,
                expandable,
            });
        }
    }
    Ok(added)
}
fn attack_continuations(
    ctx: &mut Context,
    roots: &[Node],
    level: Difficulty,
) -> Result<Vec<Node>, String> {
    let mut added = Vec::new();
    for root in roots {
        let first = &root.path.last().unwrap().command;
        if first.kind != "attack" || first.unit_id.is_none() || !root.expandable {
            continue;
        }
        let mut current = root.clone();
        for _ in 0..5 {
            if ctx.stopped() || current.outcomes.len() != 1 {
                break;
            }
            let state = &current.outcomes[0].state;
            if !state.pending.is_empty() || terminal(state) {
                break;
            }
            let mut ranked: Vec<_> = super::spatial::with_cache(state, || {
                let mut followups = candidates::attack_candidates(
                    state,
                    first.unit_id.as_deref().unwrap(),
                    None,
                    ctx.catalog,
                );
                if first
                    .target_id
                    .as_deref()
                    .is_some_and(|id| state.unit(id).is_some() || id.starts_with("base-"))
                {
                    for ally in &state.units {
                        if ally.owner == state.active
                            && Some(ally.id.as_str()) != first.unit_id.as_deref()
                        {
                            followups.extend(candidates::attack_candidates(
                                state,
                                &ally.id,
                                first.target_id.as_deref(),
                                ctx.catalog,
                            ));
                        }
                    }
                }
                followups
                    .into_iter()
                    .map(|c| {
                        let priority = command_priority(state, &c, ctx.catalog);
                        (c, priority)
                    })
                    .collect()
            });
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut best: Option<Node> = None;
            let mut focused: Option<Node> = None;
            for (command, _) in ranked.into_iter().take(match level {
                Difficulty::Hard => 6,
                Difficulty::Extreme => 2,
                _ => 3,
            }) {
                if ctx.stopped() {
                    break;
                }
                let d = ctx.simulate(
                    state,
                    &command,
                    level.settings().chance_limit,
                    level.settings().samples,
                    0,
                    None,
                )?;
                if d.outcomes.is_empty() {
                    continue;
                }
                ctx.candidates += 1;
                let expandable = (level != Difficulty::Extreme || !d.sampled)
                    && d.outcomes.len() == 1
                    && !terminal(&d.outcomes[0].state)
                    && d.outcomes[0].state.active == state.active
                    && runtime::viewer(&d.outcomes[0].state) == runtime::viewer(state);
                let target = command.target_id == first.target_id;
                let mut path = current.path.clone();
                path.push(Step {
                    before: state.fingerprint().to_owned(),
                    command,
                });
                ctx.depth = ctx.depth.max(path.len());
                let node = Node {
                    score: ctx.expectation(&d.outcomes),
                    outcomes: d.outcomes,
                    sampled: current.sampled || d.sampled,
                    root: root.root.clone(),
                    path,
                    expandable,
                };
                if target && focused.as_ref().is_none_or(|v| node.score > v.score) {
                    focused = Some(node.clone());
                }
                if best.as_ref().is_none_or(|v| node.score > v.score) {
                    best = Some(node);
                }
            }
            let Some(best) = focused.or(best) else {
                break;
            };
            current = best.clone();
            if best.score > root.score + 0.01 {
                added.push(best.clone());
            }
            if !best.expandable {
                break;
            }
        }
    }
    Ok(added)
}
fn diverse(nodes: &[Node], width: usize, seen: &mut HashSet<Rc<str>>) -> Vec<Node> {
    let mut sorted = nodes.to_vec();
    sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut chosen = Vec::new();
    let mut roots = HashMap::<String, usize>::new();
    for node in sorted {
        if !node.expandable {
            continue;
        }
        let key = node.outcomes[0].state.position();
        if seen.contains(&key) || *roots.get(&node.root).unwrap_or(&0) >= 2.max(width.div_ceil(3)) {
            continue;
        }
        *roots.entry(node.root.clone()).or_default() += 1;
        seen.insert(key);
        chosen.push(node);
        if chosen.len() == width {
            break;
        }
    }
    chosen
}
fn rollout(
    ctx: &mut Context,
    initial: &Rc<SearchState>,
    owner: usize,
    scenario: usize,
    raid: bool,
) -> Result<Rc<SearchState>, String> {
    let mut state = Rc::clone(initial);
    for _ in 0..100 {
        if terminal(&state) || ctx.stopped() || state.active != owner && state.pending.is_empty() {
            break;
        }
        let mover = runtime::viewer(&state);
        let level = if ctx.difficulty == Difficulty::Extreme {
            ctx.first = 3 - owner;
            Difficulty::Extreme
        } else {
            Difficulty::Easy
        };
        let mut nodes = expand(ctx, &state, &[], level, Some((scenario, raid)))?;
        nodes.sort_by(|a, b| {
            if mover == ctx.side {
                b.score.total_cmp(&a.score)
            } else {
                a.score.total_cmp(&b.score)
            }
        });
        let Some(choice) = nodes.first() else {
            break;
        };
        let mut draw = (f64::from(crate::canonical::digest(&json!(ctx.scenario(
            &state,
            &choice.path[0].command,
            scenario,
        ))) as u32)
            + 0.5)
            / 4294967296.;
        let mut selected = choice.outcomes.last().unwrap();
        for out in &choice.outcomes {
            draw -= out.weight;
            if draw <= 0. {
                selected = out;
                break;
            }
        }
        state = Rc::clone(&selected.state);
    }
    Ok(state)
}
fn proven_win(node: &Node, side: usize) -> bool {
    !node.sampled
        && node
            .outcomes
            .iter()
            .all(|o| o.state.winner == Some(Winner::Side(side)))
}
fn at_turn_end(ctx: &mut Context, s: &State, node: &Node) -> Result<Option<Node>, String> {
    if node.sampled {
        return Ok(None);
    }
    let mut outcomes = Vec::new();
    for out in &node.outcomes {
        if terminal(&out.state) {
            outcomes.push(out.clone());
            continue;
        }
        if !out.state.pending.is_empty() {
            return Ok(None);
        }
        if out.state.ply == s.ply + 1. && out.state.active != s.active {
            outcomes.push(out.clone());
            continue;
        }
        if out.state.ply != s.ply || out.state.active != s.active || ctx.stopped() {
            return Ok(None);
        }
        let d = ctx.simulate(
            &out.state,
            &Command::new("end"),
            ctx.difficulty.settings().chance_limit,
            3,
            0,
            None,
        )?;
        if !d.outcomes.is_empty() {
            ctx.candidates += 1;
        }
        if d.sampled
            || d.outcomes.is_empty()
            || d.outcomes.iter().any(|o| {
                !terminal(&o.state)
                    && (!o.state.pending.is_empty()
                        || o.state.ply != s.ply + 1.
                        || o.state.active == s.active)
            })
        {
            return Ok(None);
        }
        outcomes.extend(d.outcomes.into_iter().map(|mut o| {
            o.weight *= out.weight;
            o
        }));
    }
    Ok(Some(Node {
        score: ctx.expectation(&outcomes),
        outcomes,
        expandable: false,
        ..node.clone()
    }))
}

fn reconsider(ctx: &mut Context, s: &State, nodes: &[Node]) -> Result<(Vec<Node>, usize), String> {
    let Some(end) = nodes
        .iter()
        .find(|n| n.path.len() == 1 && n.path[0].command.kind == "end")
    else {
        return Ok((vec![], 0));
    };
    let Some(baseline) = at_turn_end(ctx, s, end)? else {
        return Ok((vec![], 0));
    };
    let mut best = baseline.clone();
    let mut improved = false;
    let mut checks = 0;
    let tactical = ["attack", "skill", "charge", "cast", "equip"];
    let mut alternatives: Vec<_> = nodes
        .iter()
        .filter(|n| {
            !n.sampled
                && !n.outcomes.is_empty()
                && n.path
                    .iter()
                    .all(|p| tactical.contains(&p.command.kind.as_str()))
        })
        .collect();
    alternatives.sort_by(|a, b| {
        command_priority(s, &b.path[0].command, ctx.catalog)
            .total_cmp(&command_priority(s, &a.path[0].command, ctx.catalog))
            .then(b.path.len().cmp(&a.path.len()))
    });
    let mut seen = HashSet::new();
    for node in alternatives {
        if ctx.stopped() {
            break;
        }
        let key = crate::canonical::key(&json!(
            node.path.iter().map(|p| &p.command).collect::<Vec<_>>()
        ));
        if !seen.insert(key) {
            continue;
        }
        let candidate = at_turn_end(ctx, s, node)?;
        checks += 1;
        if let Some(candidate) = candidate
            && candidate.score > best.score + 0.01
        {
            best = candidate;
            improved = true;
        }
    }
    Ok((
        if improved {
            vec![best, baseline]
        } else {
            vec![]
        },
        checks,
    ))
}
pub fn decide(
    observation: &Value,
    side: usize,
    difficulty: Difficulty,
    budget: Option<usize>,
    catalog: &Catalog,
) -> Result<Value, String> {
    let extreme = difficulty == Difficulty::Extreme;
    let timed = extreme && budget.is_none();
    let start = Instant::now();
    // 一次引擎结算不可抢占，预留尾部时间给最后一批和返回值。
    let deadline = timed.then(|| start + Duration::from_millis(5000 - 200));
    let s = SearchState::new(crate::options::position(observation)?);
    if s.mode.is_some() {
        return Err("Rust AI supports classic only".into());
    }
    let cfg = difficulty.settings();
    let max = budget.unwrap_or(cfg.nodes).max(40);
    let reserve = if s.phase == "play" && s.pending.is_empty() {
        160.min(max / 5)
    } else {
        0
    };
    let search_max = max - reserve;
    let scenario_seed = crate::canonical::digest(&json!(s.position())) as u32;
    let mut ctx = Context {
        catalog,
        count: 0,
        candidates: 0,
        sampled: 0,
        replies: 0,
        depth: 1,
        max,
        stop_at: search_max,
        side,
        difficulty,
        cache: HashMap::new(),
        scenario_seed,
        first: 3 - s.active,
        deadline,
    };
    if terminal(&s) || runtime::viewer(&s) != side {
        return Ok(
            json!({"command":null,"plan":[],"stats":{"simulations":0,"candidates":0,"depth":0,"replies":0,"sampled":0,"exhausted":false}}),
        );
    }
    // 大盘面先保证能完成可比较的整轮回应，再增加随机场景。
    let reply_roots = if extreme && s.units.len() >= 18 {
        2
    } else {
        cfg.reply_roots
    };
    let replies = reply_roots > 0;
    let fraction = if extreme { 0.56 } else { 0.4 };
    if replies {
        ctx.stop_at = search_max.min(40.max((max as f64 * fraction).floor() as usize));
        ctx.deadline = deadline.map(|v| start + (v - start).mul_f64(fraction));
    }
    let synthesis = s.phase == "synthesis" && s.pending.is_empty();
    let roots = expand(&mut ctx, &s, &[], difficulty, None)?;
    ctx.stop_at = if replies {
        search_max.min(ctx.count.max((max as f64 * fraction).floor() as usize))
    } else {
        search_max
    };
    let mut tree_stats = None;
    let mut choices = if extreme {
        if !roots.is_empty() && s.phase == "play" {
            let (options, stats) = turn_tree::search(&mut ctx, &s, &roots)?;
            tree_stats = Some(stats);
            options
        } else {
            roots.clone()
        }
    } else {
        let mut by_root = indexmap::IndexMap::<String, Node>::new();
        for n in &roots {
            if by_root.get(&n.root).is_none_or(|old| n.score > old.score) {
                by_root.insert(n.root.clone(), n.clone());
            }
        }
        let mut seen = HashSet::new();
        let mut beam = diverse(&roots, cfg.width, &mut seen);
        for _ in 2..=cfg.depth {
            if synthesis || beam.is_empty() || ctx.stopped() {
                break;
            }
            let mut children = Vec::new();
            for parent in &beam {
                if ctx.stopped() {
                    break;
                }
                let next = expand(
                    &mut ctx,
                    &parent.outcomes[0].state,
                    &parent.path,
                    difficulty,
                    None,
                )?;
                for node in &next {
                    if by_root
                        .get(&node.root)
                        .is_none_or(|old| node.score > old.score + 0.01)
                    {
                        by_root.insert(node.root.clone(), node.clone());
                    }
                }
                children.extend(next);
            }
            beam = diverse(&children, cfg.width, &mut seen);
        }
        by_root.into_values().collect()
    };
    let won = tree_stats.as_ref().is_some_and(|stats| stats.proven_win);
    choices.sort_by(|a, b| b.score.total_cmp(&a.score));
    if extreme {
        let mut positions = HashSet::new();
        choices
            .retain(|n| n.outcomes.len() != 1 || positions.insert(n.outcomes[0].state.position()));
    }
    let indices = if extreme {
        reply_tree::different_plans(&choices, reply_roots)
    } else {
        let count = if replies {
            reply_roots
        } else if difficulty == Difficulty::Easy {
            3
        } else {
            1
        };
        (0..count.min(choices.len())).collect()
    };
    let end_can_win = indices
        .iter()
        .any(|i| choices[*i].path[0].command.kind == "end");
    ctx.stop_at = if end_can_win { search_max } else { max };
    ctx.deadline = deadline;
    let mut reply_candidates = 0;
    let mut reply_samples = 0;
    if replies && !won && !synthesis && s.phase != "summon" && choices.len() > 1 && !ctx.stopped() {
        let shortlist: Vec<_> = indices.iter().map(|i| choices[*i].clone()).collect();
        let mut active: Vec<_> = shortlist
            .iter()
            .map(|n| (n, 0., ReplyTree::default()))
            .collect();
        let rounds = if extreme { 10 } else { reply_roots };
        let reacting = extreme && s.active != side;
        for sample in 0..rounds {
            if ctx.stopped() {
                break;
            }
            let mut round = Vec::new();
            let deep = extreme && sample >= 2;
            for (node, _, tree) in &active {
                if ctx.stopped() {
                    break;
                }
                let pair = if extreme { sample / 2 } else { sample };
                let (reply, counter) = if deep { tree.select() } else { (0, 0) };
                let mut draw =
                    (f64::from(
                        crate::canonical::digest(&json!([s.fingerprint(), "reply", pair])) as u32,
                    ) + 0.5)
                        / 4294967296.;
                if extreme && sample % 2 == 1 {
                    draw = (draw + 0.5) % 1.;
                }
                let mut state = Rc::clone(&node.outcomes.last().unwrap().state);
                for out in &node.outcomes {
                    draw -= out.weight;
                    if draw <= 0. {
                        state = Rc::clone(&out.state);
                        break;
                    }
                }
                if node.outcomes.len() > 1 {
                    ctx.sampled += 1;
                }
                if !reacting && !terminal(&state) && state.active == side {
                    state = rollout(&mut ctx, &state, side, sample, false)?;
                }
                if !terminal(&state) && state.active != side {
                    state = rollout(&mut ctx, &state, state.active, sample, reply == 1)?;
                }
                if extreme {
                    ctx.first = side;
                }
                if terminal(&state)
                    || (state.active == side
                        && state.ply >= s.ply + if reacting { 1. } else { 2. }
                        && state.pending.is_empty())
                {
                    ctx.replies += 1;
                    let mut score = ctx.value(&state);
                    if extreme {
                        score = rollout_value(score);
                    }
                    if deep && !terminal(&state) {
                        let next_ply = state.ply + 1.;
                        state = rollout(&mut ctx, &state, side, sample, counter == 1)?;
                        if !terminal(&state)
                            && (state.ply != next_ply
                                || state.active == side
                                || !state.pending.is_empty())
                        {
                            break;
                        }
                        ctx.first = 3 - side;
                        let future = rollout_value(ctx.value(&state));
                        score = if terminal(&state) {
                            future
                        } else {
                            score * 0.4 + future * 0.6
                        };
                    }
                    round.push(score);
                } else {
                    break;
                }
            }
            if round.len() != active.len() {
                break;
            }
            reply_samples += 1;
            for (i, score) in round.iter().enumerate() {
                active[i].1 += score;
                if deep {
                    active[i].2.update(*score);
                }
            }
            let score_of = |(n, sum, _): &(&Node, f64, ReplyTree)| {
                if extreme {
                    rollout_value(n.score) * 0.4 + sum / reply_samples as f64 * 0.6
                } else {
                    sum / reply_samples as f64
                }
            };
            choices = active
                .iter()
                .map(|row| Node {
                    score: score_of(row),
                    ..row.0.clone()
                })
                .collect();
            choices.sort_by(|a, b| b.score.total_cmp(&a.score));
            reply_candidates = shortlist.len();
            // 首轮淘汰后若只完成一部分决赛，沿用上一次完整的比较。
            if extreme && reply_samples == 2 && active.len() > 2 {
                active.sort_by(|a, b| score_of(b).total_cmp(&score_of(a)));
                active.truncate(2);
            }
        }
    }
    ctx.first = 3 - s.active;
    let mut selected = choices.first().cloned();
    if difficulty == Difficulty::Easy
        && !synthesis
        && s.phase != "summon"
        && selected.as_ref().is_some_and(|n| n.score.abs() < 90000.)
    {
        let near: Vec<_> = choices
            .iter()
            .filter(|n| selected.as_ref().unwrap().score - n.score <= cfg.noise)
            .take(3)
            .collect();
        selected = Some(
            near[(crate::canonical::digest(&json!(s.fingerprint())) as u32) as usize % near.len()]
                .clone(),
        );
    }
    let exhausted = ctx.stopped();
    let node_limit = ctx.count >= ctx.stop_at;
    ctx.stop_at = max;
    let mut checks = 0;
    let mut improved = false;
    if selected
        .as_ref()
        .is_some_and(|n| n.path[0].command.kind == "end")
        && reserve > 0
        && !ctx.stopped()
    {
        let (audit, count) = reconsider(&mut ctx, &s, &roots)?;
        checks = count;
        if !audit.is_empty() {
            selected = Some(audit[0].clone());
            improved = true;
            reply_candidates = 0;
            reply_samples = 0;
        }
    }
    let plan = selected.map(|n| n.path).unwrap_or_default();
    let mut result = json!({"command":plan.first().map(|p|&p.command),"plan":plan.iter().map(|p|json!({"before":p.before,"command":&p.command})).collect::<Vec<_>>(),
        "stats":{"simulations":ctx.count,"candidates":ctx.candidates,"depth":ctx.depth,"replies":ctx.replies,"sampled":ctx.sampled,"exhausted":exhausted||ctx.stopped(),"mode":if timed{"timed"}else{"work"},"stopReason":if node_limit||ctx.count>=max{"nodes"}else if ctx.stopped(){"time"}else{"complete"},"replyCandidates":reply_candidates,"replySamples":reply_samples,"selectedDepth":plan.len(),"endTurnChecks":checks,"endTurnImproved":improved}});
    if let Some(stats) = tree_stats {
        result["stats"]
            .as_object_mut()
            .unwrap()
            .append(json!(stats).as_object_mut().unwrap());
    }
    if extreme {
        result["stats"]["counterSamples"] = json!((reply_samples as usize).saturating_sub(2));
        result["stats"]["replyFinalists"] = json!(if reply_candidates > 0 {
            choices.len()
        } else {
            0
        });
    }
    Ok(result)
}
/// 与 TS budget + plan-cache 对照；跨命令保留已用工作量和确定性计划。
pub fn teacher_next(
    observation: &Value,
    difficulty: Difficulty,
    record: &mut Value,
    catalog: &Catalog,
    fixed_work: bool,
) -> Result<Value, String> {
    let state = crate::options::position(observation)?;
    let side = runtime::viewer(&state);
    let key = side.to_string();
    if record.is_null() {
        *record = json!({"budgets":{"1":{"ply":-1,"nodes":0,"commands":0},"2":{"ply":-1,"nodes":0,"commands":0}},"plans":{"1":[],"2":[]}});
    }
    if record["budgets"][&key]["ply"] != state.ply {
        record["budgets"][&key] = json!({"ply":state.ply,"nodes":0,"commands":0});
        record["plans"][&key] = json!([]);
    }
    let plan = record["plans"][&key]
        .as_array()
        .ok_or("invalid teacher plans")?;
    let cached = plan.first().filter(|p| {
        p["command"]["type"] != "end" && p["before"] == crate::canonical::key(observation)
    });
    let decision = if let Some(next) = cached {
        json!({"command":next["command"],"plan":plan,"stats":{"simulations":0,"candidates":0,"depth":0,"replies":0,"sampled":0,"exhausted":false,"cached":true}})
    } else if difficulty == Difficulty::Extreme {
        decide(
            observation,
            side,
            difficulty,
            fixed_work.then(|| difficulty.settings().nodes),
            catalog,
        )?
    } else {
        let active = state
            .units
            .iter()
            .filter(|u| {
                let st = crate::stats::stats(&state, u, catalog);
                u.owner == side
                    && !u.any(&["grave", "wall"])
                    && !st.sleeping
                    && !st.frozen
                    && !st.stunned
                    && (st.operations_left > 0. || u.mode == "attack" || u.mode == "move")
            })
            .count();
        let settings = difficulty.settings();
        let remaining =
            settings.turn_nodes as f64 - record["budgets"][&key]["nodes"].as_f64().unwrap_or(0.);
        let minimum = match difficulty {
            Difficulty::Hard | Difficulty::Extreme => 240.,
            Difficulty::Medium => 120.,
            Difficulty::Easy => 60.,
        };
        let budget = (remaining / active.div_ceil(3).max(1) as f64)
            .min(settings.nodes as f64)
            .max(minimum)
            .floor() as usize;
        decide(observation, side, difficulty, Some(budget), catalog)?
    };
    if decision["command"].is_null() {
        return Err("hand AI has no command".into());
    }
    record["plans"][&key] = json!(&decision["plan"].as_array().unwrap()[1..]);
    let nodes = record["budgets"][&key]["nodes"].as_u64().unwrap_or(0)
        + decision["stats"]["simulations"].as_u64().unwrap_or(0);
    let commands = record["budgets"][&key]["commands"].as_u64().unwrap_or(0) + 1;
    record["budgets"][&key]["nodes"] = json!(nodes);
    record["budgets"][&key]["commands"] = json!(commands);
    Ok(decision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{inspection::Queries, options};

    #[test]
    fn null_winner_keeps_legal_moves_evaluation_and_search() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut base = runtime::create(19, false, &catalog).unwrap();
        let side = base.active;
        base.bases[side] -= 10.;
        let mut observation = runtime::observe(&base, side).unwrap();
        let choose =
            |view: &Value| decide(view, side, Difficulty::Easy, Some(40), &catalog).unwrap();
        let expected_decision = choose(&observation);
        let expected_score = evaluation::breakdown(&base, side, &catalog);
        assert_ne!(expected_score["total"].as_f64().unwrap(), 0.);
        assert_eq!(expected_decision["command"]["type"], "summon");
        let summon: Command = serde_json::from_value(expected_decision["command"].clone()).unwrap();

        for marker in [Value::Null, json!(false), json!(0)] {
            observation["winner"] = marker;
            let state = options::position(&observation).unwrap();
            assert_eq!(
                evaluation::breakdown(&state, side, &catalog),
                expected_score
            );
            assert!(options::permitted_command(&state, side, &summon));
            let actions =
                options::actions(&state, side, &catalog, &mut Queries::default()).unwrap();
            assert!(actions.iter().any(|a| a.command.kind == "summon"));
            let groups = candidates::groups(&state, Difficulty::Easy, false, &catalog).unwrap();
            assert!(groups.iter().any(|g| g.family == "summon"));
            assert_eq!(choose(&observation), expected_decision);
        }

        for (winner, score) in [(json!(side), 100000.), (json!("draw"), 0.)] {
            observation["winner"] = winner;
            let state = options::position(&observation).unwrap();
            assert_eq!(evaluation::evaluate(&state, side, &catalog), score);
            assert!(choose(&observation)["command"].is_null());
        }
    }
}
