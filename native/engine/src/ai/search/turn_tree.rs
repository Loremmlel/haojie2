//! 极难回合树，与 TS 的 turn-tree.ts 共用选择、概率分配和回传次序。
use super::{
    Context, Difficulty, HashMap, HashSet, Node, SearchState, State, Winner, expand, runtime,
    terminal,
};

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Stats {
    tree_expansions: usize,
    chance_expansions: usize,
    opposing_expansions: usize,
    pub proven_win: bool,
}

struct Branch {
    score: f64,
    visits: usize,
    closed: bool,
    won: bool,
    child: Option<Choice>,
}

struct Action {
    node: Node,
    branches: Vec<Branch>,
    visits: usize,
    score: f64,
    won: bool,
}

struct Choice {
    actions: Vec<Action>,
    visits: usize,
    sign: f64,
    best: usize,
    closed: bool,
    rush: Option<usize>,
}

/// 每名攻击者只计一次已模拟的最低伤害，只决定验证次序，不预判胜负。
fn direct_finish(state: &State, actions: &[Action], side: usize) -> Option<usize> {
    if state.active != side || !state.pending.is_empty() {
        return None;
    }
    let enemy = 3 - side;
    let hp = state.bases[enemy];
    let base = format!("base-{enemy}");
    let mut hits = HashMap::new();
    let mut first = None;
    let mut total = 0.;
    for (i, a) in actions.iter().enumerate() {
        let node = &a.node;
        let cmd = &node.path.last().unwrap().command;
        let Some(id) = cmd.unit_id.as_deref() else {
            continue;
        };
        if node.sampled
            || node.path.len() != actions[0].node.path.len()
            || cmd.kind != "attack"
            || cmd.target_id.as_deref() != Some(base.as_str())
            || a.branches.iter().any(|b| b.closed && !b.won)
        {
            continue;
        }
        let damage = node
            .outcomes
            .iter()
            .map(|o| hp - o.state.bases[enemy])
            .fold(f64::INFINITY, f64::min);
        let previous = hits.entry(id).or_insert(0.);
        if damage <= *previous {
            continue;
        }
        first.get_or_insert(i);
        total += damage - *previous;
        *previous = damage;
        if total >= hp {
            return first;
        }
    }
    None
}

impl Choice {
    fn update(&mut self) {
        self.closed = true;
        self.best = 0;
        for (i, a) in self.actions.iter().enumerate() {
            if a.branches.iter().any(|b| !b.closed) {
                self.closed = false;
            }
            if self.sign == 1. && a.won {
                self.best = i;
                self.closed = true;
                return;
            }
            if self.sign * (a.score - self.actions[self.best].score) > 0. {
                self.best = i;
            }
        }
    }

    fn new(ctx: &mut Context, state: &State, nodes: Vec<Node>) -> Self {
        let mut seen = HashSet::new();
        let mut actions = vec![];
        for node in nodes {
            if !node.sampled
                && node.outcomes.len() == 1
                && !seen.insert(node.outcomes[0].state.position())
            {
                continue;
            }
            let penalty = node
                .path
                .iter()
                .filter(|p| p.command.kind == "move")
                .count() as f64
                * 0.2;
            let branches: Vec<_> = node
                .outcomes
                .iter()
                .map(|out| {
                    let s = &out.state;
                    Branch {
                        score: ctx.value(s) - penalty,
                        visits: 0,
                        closed: terminal(s)
                            || node.sampled
                            || node.path.len() >= Difficulty::Extreme.settings().depth
                            || s.ply != state.ply
                            || s.phase != "play",
                        won: !node.sampled && s.winner == Some(Winner::Side(ctx.side)),
                        child: None,
                    }
                })
                .collect();
            actions.push(Action {
                score: node.score,
                visits: 0,
                won: branches.iter().all(|b| b.won),
                node,
                branches,
            });
        }
        let mut tree = Self {
            rush: direct_finish(state, &actions, ctx.side),
            actions,
            visits: 0,
            sign: if runtime::viewer(state) == ctx.side {
                1.
            } else {
                -1.
            },
            best: 0,
            closed: false,
        };
        tree.update();
        tree
    }

    fn visit(&mut self, ctx: &mut Context, stats: &mut Stats, target: usize) -> Result<(), String> {
        let sign = self.sign;
        let prior = self
            .actions
            .iter()
            .map(|a| sign * a.node.score)
            .fold(f64::NEG_INFINITY, f64::max);
        self.visits += 1;
        let exploration = 48. * (self.visits as f64).sqrt();
        let mut priority = f64::NEG_INFINITY;
        let mut selected = 0;
        // 进度差过大会让较早展开的路线独占预算，探索分按访问次数衰减。
        for (i, a) in self.actions.iter().enumerate() {
            if a.branches.iter().all(|b| b.closed) {
                continue;
            }
            let start = sign * a.node.score;
            let gain = (sign * a.score - start).clamp(-120., 120.);
            let rank = start
                + gain * 0.5
                + exploration / ((1 + a.visits) as f64 * (1. + (prior - start) / 32.));
            if rank > priority {
                priority = rank;
                selected = i;
            }
        }
        let a = &mut self.actions[self.rush.unwrap_or(selected)];
        a.visits += 1;
        let mut index = 0;
        let mut weight = -1.;
        for (i, b) in a.branches.iter().enumerate() {
            let share = a.node.outcomes[i].weight / (1 + b.visits) as f64;
            if !b.closed && share > weight {
                weight = share;
                index = i;
            }
        }
        let b = &mut a.branches[index];
        b.visits += 1;
        if let Some(child) = &mut b.child {
            child.visit(ctx, stats, target)?;
        } else {
            let state = &a.node.outcomes[index].state;
            let children = expand(ctx, state, &a.node.path, Difficulty::Extreme, false, 0)?;
            stats.tree_expansions += 1;
            if a.node.outcomes.len() > 1 {
                stats.chance_expansions += 1;
            }
            if runtime::viewer(state) != ctx.side {
                stats.opposing_expansions += 1;
            }
            if !children.is_empty() {
                let mut child = Self::new(ctx, state, children);
                // 优先跟进刚展开的路线，短线完成后恢复探索。
                if !child.closed && stats.tree_expansions < target && !ctx.stopped() {
                    child.visit(ctx, stats, target)?;
                }
                b.child = Some(child);
            }
        }
        b.closed = b.child.as_ref().is_none_or(|t| t.closed);
        if let Some(child) = &b.child {
            let best = &child.actions[child.best];
            b.score = best.score;
            // 对方的合法反应可能多于搜索候选，不能用裁剪后的集合证明必胜。
            b.won = child.sign == 1. && best.won;
        }
        // 任一分支接不上直攻就恢复通用搜索，保留已算过的结果。
        if !b.won && b.child.as_ref().is_none_or(|t| t.rush.is_none()) {
            self.rush = None;
        }
        a.won = a.branches.iter().all(|o| o.won);
        let mean = a
            .branches
            .iter()
            .zip(&a.node.outcomes)
            .map(|(b, o)| o.weight * b.score)
            .sum::<f64>();
        a.score = mean
            - 0.06
                * a.branches
                    .iter()
                    .zip(&a.node.outcomes)
                    .map(|(b, o)| o.weight * (mean - b.score).max(0.))
                    .sum::<f64>();
        self.update();
        Ok(())
    }
}

pub(super) fn search(
    ctx: &mut Context,
    s: &SearchState,
    roots: &[Node],
) -> Result<(Vec<Node>, Stats), String> {
    let mut root = Choice::new(ctx, s, roots.to_vec());
    let mut stats = Stats::default();
    while !root.closed && !ctx.stopped() {
        let target = stats.tree_expansions + 5;
        root.visit(ctx, &mut stats, target)?;
    }
    stats.proven_win = root.actions[root.best].won;
    let mut plans = indexmap::IndexMap::<String, Node>::new();
    for (i, action) in root.actions.iter().enumerate() {
        if stats.proven_win && i != root.best {
            continue;
        }
        let mut a = action;
        // 只输出可在真实公开局面逐步核对的前缀。
        while a.branches.len() == 1
            && let Some(child) = &a.branches[0].child
            && child.sign == 1.
        {
            let next = &child.actions[child.best];
            if !next.won && next.score <= a.node.score + 0.01 {
                break;
            }
            a = next;
        }
        if plans
            .get(&action.node.root)
            .is_none_or(|old| action.score > old.score)
        {
            plans.insert(
                action.node.root.clone(),
                Node {
                    score: action.score,
                    ..a.node.clone()
                },
            );
        }
    }
    Ok((plans.into_values().collect(), stats))
}
