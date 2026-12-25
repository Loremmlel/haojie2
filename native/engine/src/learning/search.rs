//! 公开信息上的完整命令搜索。在条件策略前缀上按需展开 Gumbel 排名。
mod decision;
mod deployment;
mod horizon;
#[cfg(feature = "search-probe")]
mod probe;
mod repetition;
mod tree;
use super::{
    ffi::{Bundle, Front, Host, Info, Options, StateKey, TransitionOrigin},
    policy::Context,
    random::Random,
};
use crate::model::Command;
use indexmap::IndexMap;
pub(crate) use repetition::{RepetitionProjection, Repetitions, repetition_key};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::Arc;
pub(crate) use tree::Tree;
use tree::{Halving, Stats};

// 仅在完整根命令或分组排名时弱化一次先验。候选竞赛、内部 PUCT 与策略回投保留原概率。
const ROOT_PRIOR_SCALE: f64 = 0.75;
const ROOT_Q_SCALE: f64 = 4.0;

// 只校准网络边界。均势区保留原有 Q 尺度，两侧分别在剩余区间内做对称温度变换。
fn leaf_value(value: f64, temperature: f64) -> f64 {
    const CENTER: f64 = 0.2;
    let magnitude = value.abs();
    if temperature == 1. || magnitude <= CENTER || magnitude >= 1. {
        return value;
    }
    let tail = (magnitude - CENTER) / (1. - CENTER);
    (CENTER + (1. - CENTER) * (tail.atanh() / temperature).tanh()).copysign(value)
}

pub(crate) trait Environment {
    fn known_choice(&mut self, _id: u64) -> Result<bool, String> {
        Ok(false)
    }
    fn immediate_win(
        &mut self,
        _id: u64,
        _want_labels: bool,
    ) -> Result<Option<Vec<(usize, usize)>>, String> {
        Ok(None)
    }
    fn rush_attack(&mut self, _id: u64, _c: &Command) -> Result<Vec<usize>, String> {
        Ok(vec![])
    }
    fn tactics(&mut self) -> Result<super::decoder::Tactics, String> {
        Ok(Default::default())
    }
    fn deployment_pair(
        &mut self,
        _source: usize,
        _c: &Command,
    ) -> Result<Option<Vec<usize>>, String> {
        Ok(None)
    }
    fn release_scratch(&mut self, _id: u64, _complete: bool) {}
    fn info(&self, id: u64) -> Result<Info, String>;
    fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String>;
    fn decode(&mut self, id: u64, p: usize) -> Result<Front, String>;
    fn transition(
        &mut self,
        id: u64,
        c: &Command,
        key: &str,
        seed: u32,
    ) -> Result<(Info, TransitionOrigin), String>;
    fn retain_child(&mut self, parent: u64, command: &str, child: u64);
    fn discard_sample(&mut self, id: u64);
    fn repetition(&self, id: u64) -> Result<u128, String>;
    fn canonical_board_digests(&self, _id: u64) -> Result<(u64, u64), String> {
        Ok((0, 0))
    }
}
impl Environment for Host {
    fn known_choice(&mut self, id: u64) -> Result<bool, String> {
        self.known_choice(id)
    }
    fn immediate_win(
        &mut self,
        id: u64,
        want_labels: bool,
    ) -> Result<Option<Vec<(usize, usize)>>, String> {
        self.immediate_win(id, want_labels)
    }
    fn rush_attack(&mut self, id: u64, c: &Command) -> Result<Vec<usize>, String> {
        self.rush_attack(id, c)
    }
    fn deployment_pair(
        &mut self,
        source: usize,
        c: &Command,
    ) -> Result<Option<Vec<usize>>, String> {
        self.deployment_pair(source, c)
    }
    fn tactics(&mut self) -> Result<super::decoder::Tactics, String> {
        self.tactics()
    }
    fn release_scratch(&mut self, id: u64, complete: bool) {
        self.release_scratch(id, complete)
    }
    fn info(&self, id: u64) -> Result<Info, String> {
        self.info_typed(id)
    }
    fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
        Ok(self.encode_typed(id)?.1)
    }
    fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
        self.decode_search(id, p)
    }
    fn transition(
        &mut self,
        id: u64,
        c: &Command,
        key: &str,
        seed: u32,
    ) -> Result<(Info, TransitionOrigin), String> {
        self.search_transition(id, c, key, seed)
    }
    fn retain_child(&mut self, parent: u64, command: &str, child: u64) {
        self.retain_child(parent, command, child);
    }
    fn discard_sample(&mut self, id: u64) {
        self.discard_sample(id);
    }
    fn repetition(&self, id: u64) -> Result<u128, String> {
        self.repetition_key(id)
    }
    fn canonical_board_digests(&self, id: u64) -> Result<(u64, u64), String> {
        Host::canonical_board_digests(self, id)
    }
}
#[derive(Clone)]
pub struct Request {
    pub context: u64,
    pub bundle: Arc<Bundle>,
    pub boundary: bool,
}
pub struct Reply {
    pub values: [f32; 4],
    pub context: Context,
    pub cost: f64,
}
pub enum Progress {
    Request(Request),
    Batch(Vec<Request>),
    Done(Box<SearchResult>),
    Blocked { context: u64, reason: String },
}
#[derive(Clone)]
pub struct Supervision {
    pub options: Arc<Options>,
    pub target: Arc<[f32]>,
    pub weight: f64,
    pub kl: f64,
    pub tv: f64,
    pub deployment: bool,
}
pub struct SearchResult {
    pub root_wdl: Option<[f32; 3]>,
    pub root_return_sum: f64,
    pub simulations: usize,
    pub decision: bool,
    pub info: Info,
    pub bundle: Option<Arc<Bundle>>,
    pub command: Command,
    pub supervision: Vec<Supervision>,
    pub proven: bool,
    pub comparison: Option<(Arc<Bundle>, Vec<Supervision>)>,
    pub version: i64,
    pub tree: Tree,
    pub audit: serde_json::Value,
    pub encodes: usize,
    pub cost: f64,
    pub boundaries: usize,
    pub policy_quality: f64,
}

#[derive(Clone)]
struct Branch {
    prefix: usize,
    path: Vec<(usize, usize)>,
    log_prior: f64,
    score: f64,
}
struct Prefix {
    options: Arc<Options>,
    prior: Vec<f64>,
}
#[derive(Clone, Copy)]
enum Child {
    Node(usize),
    Terminal { actor: usize, value: f64 },
}
struct Edge {
    command: Command,
    key: String,
    paths: Vec<Branch>,
    stats: Stats,
    horizon_q: Option<f64>,
    repeats: bool,
    cached: Option<Child>,
}
impl Edge {
    fn effective_q(&self, fallback: f64) -> f64 {
        let base = self.stats.q(fallback);
        match self.horizon_q {
            Some(h) if self.stats.visits > 0 => 0.5 * base + 0.5 * h,
            Some(h) => h,
            None => base,
        }
    }
    fn outcome(&self, actor: usize) -> Option<f64> {
        match self.cached {
            Some(Child::Terminal {
                actor: owner,
                value,
            }) => Some(if actor == owner { value } else { -value }),
            _ => None,
        }
    }

    fn log_prior(&self) -> f64 {
        self.paths
            .iter()
            .map(|b| b.log_prior)
            .reduce(log_add_exp)
            .unwrap()
    }
    fn prior(&self) -> f64 {
        self.log_prior().exp()
    }
    fn repeat_penalty(&self, winning: bool) -> f64 {
        if winning && self.repeats { 100. } else { 0. }
    }
    fn rank(&self, completion: f64, temperature: f64, winning: bool) -> f64 {
        let logp = self.log_prior();
        let prior_score = if temperature <= 0. {
            ROOT_PRIOR_SCALE * logp
        } else {
            // 竞赛队列首先弹出的别名得分最高。
            let first = self.paths[0].score;
            if !logp.is_finite() || !first.is_finite() || !temperature.is_finite() {
                return f64::NEG_INFINITY;
            }
            temperature.mul_add(first - logp, ROOT_PRIOR_SCALE * logp)
        };
        let rank = prior_score + ROOT_Q_SCALE * self.effective_q(completion)
            - self.repeat_penalty(winning);
        if rank.is_finite() {
            rank
        } else {
            f64::NEG_INFINITY
        }
    }
}

#[cfg(test)]
mod tests;
struct Node {
    info: Info,
    key: String,
    value: Option<f64>,
    context: Option<Context>,
    deferred: Option<Front>,
    agenda: Vec<Branch>,
    prefixes: IndexMap<usize, Prefix>,
    edges: Vec<Edge>,
    visits: u64,
    tried_attack: u16,
    stop: Option<decision::StopDecision>,
    checked_win: bool,
    choice_witness: bool,
    immediate: bool,
}
impl Node {
    fn new(info: Info, noise: bool, rng: &mut Random) -> Self {
        let key = format!("{:032x}", info.key.short);
        let branch = Branch {
            prefix: 0,
            path: vec![],
            log_prior: 0.,
            score: if noise { -exponential(rng).ln() } else { 0. },
        };
        Self {
            info,
            key,
            value: None,
            context: None,
            deferred: None,
            agenda: vec![branch],
            prefixes: IndexMap::new(),
            edges: vec![],
            visits: 0,
            tried_attack: 0,
            stop: None,
            checked_win: false,
            choice_witness: false,
            immediate: false,
        }
    }
    fn root_rank(&self, i: usize, completion: f64, temperature: f64, winning: bool) -> f64 {
        let edge = &self.edges[i];
        if edge.outcome(self.info.actor) == Some(1.) {
            return f64::INFINITY;
        }
        if self.lost(i) {
            return f64::NEG_INFINITY;
        }
        edge.rank(completion, temperature, winning)
    }
    fn lost(&self, i: usize) -> bool {
        self.edges[i].outcome(self.info.actor) == Some(-1.)
    }
    fn needs_expansion(&self, width: usize, allow_escape: bool) -> bool {
        !self.agenda.is_empty()
            && (self.edges.len() < width
                || (allow_escape
                    && self
                        .edges
                        .iter()
                        .all(|e| e.outcome(self.info.actor) == Some(-1.))))
    }
    // 有必胜着即可证明胜利。必败或和局需要穷尽全部合法前缀。
    fn solved(&self) -> Option<f64> {
        if self.immediate {
            return Some(1.);
        }
        let mut known = self.agenda.is_empty() && !self.edges.is_empty();
        let mut best = -1.0_f64;
        for e in &self.edges {
            match e.outcome(self.info.actor) {
                Some(1.) => return Some(1.),
                Some(v) => best = best.max(v),
                None => known = false,
            }
        }
        known.then_some(best)
    }
    fn select(&self) -> usize {
        if self.edges.len() == 1 {
            return 0;
        }
        let prior: f64 = self
            .edges
            .iter()
            .filter(|e| e.stats.visits > 0)
            .map(Edge::prior)
            .sum();
        let fpu = self.value.unwrap() - 0.25 * prior.sqrt();
        let scale = (1. + self.visits as f64).sqrt();
        let score =
            |e: &Edge| e.stats.q(fpu) + 1.5 * scale * e.prior() / (1. + e.stats.visits as f64);
        best(self.edges.len(), |i| {
            match self.edges[i].outcome(self.info.actor) {
                Some(1.) => f64::INFINITY,
                Some(-1.) => f64::NEG_INFINITY,
                _ => score(&self.edges[i]),
            }
        })
    }
    fn branch(
        &mut self,
        branch: Branch,
        next: Vec<usize>,
        options: Arc<Options>,
        log_probs: Vec<f64>,
        noise: bool,
        rng: &mut Random,
    ) -> Result<(), String> {
        // 指数竞赛的最早到达者继承父到达时间，其余时钟用无记忆性继续。
        let prior: Vec<_> = log_probs.iter().map(|p| p.exp()).collect();
        let first = if prior.len() == 1 {
            Some(0)
        } else if noise {
            Some(rng.choice(&prior)?)
        } else {
            None
        };
        for (i, conditional) in log_probs.into_iter().enumerate() {
            let log_prior = branch.log_prior + conditional;
            let score = match first {
                None => log_prior,
                Some(w) if w == i => branch.score,
                Some(_) => -log_add_exp(-branch.score, exponential(rng).ln() - log_prior),
            };
            let mut path = branch.path.clone();
            path.push((branch.prefix, i));
            self.agenda.push(Branch {
                prefix: next[i],
                path,
                log_prior,
                score,
            });
        }
        if self.info.id == 0 {
            self.prefixes
                .insert(branch.prefix, Prefix { options, prior });
        }
        Ok(())
    }
    fn mixed_value(&self) -> f64 {
        let value = self.value.unwrap();
        let visited = || {
            self.edges
                .iter()
                .filter(|e| e.stats.visits > 0 && e.outcome(self.info.actor) != Some(-1.))
        };
        let mass: f64 = visited().map(Edge::prior).sum();
        if mass == 0. {
            return value;
        }
        // 先归一化已访问先验，避免用访问数直接除以极小质量时溢出。
        let mean: f64 = visited()
            .map(|e| (e.prior() / mass) * e.effective_q(value))
            .sum();
        let visits = visited().map(|e| e.stats.visits).sum::<u64>() as f64;
        (value + visits * mean) / (1. + visits)
    }
    fn targets(&self, completion: f64, trials: &deployment::Trials) -> Vec<Supervision> {
        if self
            .edges
            .iter()
            .all(|e| e.outcome(self.info.actor) == Some(-1.))
            && self.agenda.is_empty()
        {
            return vec![];
        }
        let mut masses: IndexMap<usize, Vec<f64>> = IndexMap::new();
        let mut eliminated = HashMap::<usize, usize>::default();
        let mut log_reach = HashMap::default();
        // 所有合法命令以混合完成值为基线，只回投实测叶相对基线的增量。
        for edge in &self.edges {
            let result = edge.outcome(self.info.actor);
            let gain = match result {
                Some(-1.) => -1.,
                outcome => (ROOT_Q_SCALE
                    * (outcome.unwrap_or_else(|| edge.effective_q(completion)) - completion))
                    .exp_m1(),
            };
            for path in &edge.paths {
                // 先按原路径顺序登记标签，再从叶向根累乘条件质量，深前缀无需相除。
                let mut log_mass = 0.;
                for &(p, i) in &path.path {
                    let prefix = &self.prefixes[&p];
                    if prefix.prior.len() > 1 {
                        log_reach.insert(p, log_mass);
                        masses.entry(p).or_insert_with(|| prefix.prior.clone());
                    }
                    log_mass += prefix.prior[i].max(f64::MIN_POSITIVE).ln();
                }
                let mut change = gain;
                let mut dead = result == Some(-1.);
                for &(p, i) in path.path.iter().rev() {
                    change *= self.prefixes[&p].prior[i];
                    if let Some(row) = masses.get_mut(&p) {
                        if dead {
                            // 证败子树按合法子项数精确清零，保留极小但仍合法的先验质量。
                            row[i] = 0.;
                            let count = eliminated.entry(p).or_default();
                            *count += 1;
                            dead = *count == row.len();
                        } else {
                            row[i] += change;
                        }
                    }
                }
            }
        }
        // 前缀的目标质量正比于先验到达概率乘局部归一常数，公共根分母在步内约去。
        let mut labels: Vec<_> = masses
            .into_iter()
            .filter_map(|(p, mut mass)| {
                let prefix = &self.prefixes[&p];
                for v in &mut mass {
                    *v = v.max(0.);
                }
                let sum: f64 = mass.iter().sum();
                if sum == 0. {
                    return None;
                }
                let target: Vec<_> = mass.iter().map(|x| (x / sum) as f32).collect();
                target
                    .iter()
                    .zip(&prefix.prior)
                    .any(|(a, b)| (*a - *b as f32).abs() > 1e-7)
                    .then(|| {
                        let (mut kl, mut tv) = (0., 0.);
                        for (x, &prior) in mass.iter().zip(&prefix.prior) {
                            let t = x / sum;
                            if t > 0. {
                                kl += t * (t.ln() - prior.max(f64::MIN_POSITIVE).ln());
                            }
                            tv += 0.5 * (t - prior).abs();
                        }
                        (
                            p,
                            Supervision {
                                deployment: false,
                                kl: kl.max(0.),
                                tv,
                                options: prefix.options.clone(),
                                target: target.into(),
                                weight: 0.5 * (log_reach[&p] + sum.ln()),
                            },
                        )
                    })
            })
            .collect();
        let max = labels
            .iter()
            .map(|(_, r)| r.weight)
            .fold(f64::NEG_INFINITY, f64::max);
        for (_, row) in &mut labels {
            row.weight = (row.weight - max).exp().max(1e-12);
        }
        trials.split(self, &mut labels);
        // 根分布确有变化时，归一化后至少占本步策略梯度的三分之一。
        let suffix: f64 = labels
            .iter()
            .filter(|(p, _)| *p != 0)
            .map(|(_, r)| r.weight)
            .sum();
        labels
            .into_iter()
            .map(|(p, mut r)| {
                if p == 0 {
                    r.weight = r.weight.max(suffix * 0.5);
                }
                r
            })
            .collect()
    }
}

fn best(n: usize, score: impl Fn(usize) -> f64) -> usize {
    (1..n).fold(0, |a, b| if score(b) > score(a) { b } else { a })
}

// 首格已从队列取走。即使它来自战术提议，也只在同牌同模式的剩余合法格中
// 取最早的策略到达时间 T。由指数分布的无记忆性，其余 pᵢ(tᵢ−T) 独立同分布，
// 取最小两项就是均匀无放回抽样。复用原竞赛，不抽新随机数、不改变分数。
fn deployment_sites(agenda: &[Branch], mode: usize) -> [Option<usize>; 3] {
    let siblings = agenda
        .iter()
        .filter(|b| b.path.last().is_some_and(|&(parent, _)| parent == mode));
    let Some(policy) = siblings
        .clone()
        .reduce(|a, b| if b.score > a.score { b } else { a })
    else {
        return [None; 3];
    };
    let mut uniform = [(f64::INFINITY, None); 2];
    for b in siblings {
        if b.prefix == policy.prefix {
            continue;
        }
        // score = −ln(t)。在对数域求差，避免极小先验下溢及相近到达时间相减失精。
        let gap = (-(b.score - policy.score).exp_m1()).max(f64::MIN_POSITIVE);
        let key = b.log_prior - b.score + gap.ln();
        if key < uniform[1].0 {
            uniform[1] = (key, Some(b.prefix));
            if key < uniform[0].0 {
                uniform.swap(0, 1);
            }
        }
    }
    [uniform[0].1, Some(policy.prefix), uniform[1].1]
}

fn exponential(rng: &mut Random) -> f64 {
    -rng.random().clamp(f64::MIN_POSITIVE, 1.).ln()
}
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == b {
        return a + std::f64::consts::LN_2;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}
fn log_softmax(logits: &[f32]) -> Result<Vec<f64>, String> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("条件策略输出无效".into());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut shifted: Vec<_> = logits.iter().map(|&v| f64::from(v) - max).collect();
    let normalizer = shifted.iter().map(|v| v.exp()).sum::<f64>().ln();
    for v in &mut shifted {
        *v -= normalizer;
    }
    Ok(shifted)
}

pub const DEFAULT_STEP_LIMIT: usize = 96;

#[derive(Default)]
struct RootScenarios {
    visits: [usize; Halving::MAX_CANDIDATES],
    seeds: HashMap<(crate::command::CommandKind, usize), u32>,
}
impl RootScenarios {
    fn paired(&mut self, choice: usize, command: &Command, fresh: u32) -> u32 {
        // 根内同类命令的第 k 次新转移共用场景，继承访问不占本轮名额。
        let index = self.visits[choice];
        self.visits[choice] += 1;
        *self.seeds.entry((command.kind, index)).or_insert(fresh)
    }
}

#[derive(Default)]
struct TranspositionAudit {
    edge_cache_hits: usize,
    graph_hits: usize,
    graph_misses: usize,
    serial_free_extra_hits: usize,
    canon_board_extra_hits: usize,
    canon_boundary_extra_hits: usize,
    seen_serial_free: HashSet<u64>,
    seen_canon_board: HashSet<u64>,
}

pub struct Search {
    #[cfg(feature = "search-probe")]
    inner_rng: Option<Random>,
    #[cfg(feature = "search-probe")]
    probe: Option<probe::Probe>,
    warmup: bool,
    tactics: super::decoder::Tactics,
    proposals: Vec<Vec<usize>>,
    rush_trial: Option<(usize, Vec<usize>)>,
    comparison: Option<(Arc<Bundle>, Vec<Supervision>)>,
    policy: bool,
    learning: bool,
    budget: usize,
    ply_depth: usize,
    step_limit: usize,
    temperature: f64,
    value_temperature: f64,
    horizon_cfg: horizon::HorizonConfig,
    horizon: Option<horizon::HorizonRunner>,
    horizon_audit: Option<serde_json::Value>,
    nodes: Vec<Node>,
    graph: HashMap<std::rc::Rc<StateKey>, usize>,
    node: usize,
    path: Vec<(usize, usize)>,
    decisions: usize,
    seen: HashSet<u128>,
    pending: Option<bool>,
    prepared: Option<(usize, Info, TransitionOrigin)>,
    prefetched: Option<(Request, Option<Front>)>,
    encodes: usize,
    cost: f64,
    plan: Option<Halving>,
    review: Option<decision::Review>,
    scenarios: RootScenarios,
    deployment: deployment::Trials,
    root_bundle: Option<Arc<Bundle>>,
    root_wdl: Option<[f32; 3]>,
    version: i64,
    completed: usize,
    max_depth: usize,
    max_decisions: usize,
    depth_sum: usize,
    root_return_sum: f64,
    inherited: usize,
    inherited_edges: usize,
    cycles: usize,
    boundaries: usize,
    cutoffs: usize,
    transpositions: TranspositionAudit,
    audit: bool,
}
impl Search {
    pub fn new(budget: usize, depth: usize, temperature: f64, audit: bool) -> Self {
        Self {
            #[cfg(feature = "search-probe")]
            inner_rng: None,
            #[cfg(feature = "search-probe")]
            probe: None,
            warmup: false,
            tactics: Default::default(),
            proposals: vec![],
            rush_trial: None,
            comparison: None,
            budget: budget.max(1),
            policy: true,
            learning: true,
            ply_depth: depth.max(1),
            step_limit: DEFAULT_STEP_LIMIT,
            temperature,
            value_temperature: 1.,
            horizon_cfg: horizon::HorizonConfig::default(),
            horizon: None,
            horizon_audit: None,
            nodes: vec![],
            graph: HashMap::default(),
            node: 0,
            path: vec![],
            decisions: 0,
            seen: HashSet::default(),
            pending: None,
            prepared: None,
            prefetched: None,
            encodes: 0,
            cost: 0.,
            plan: None,
            review: None,
            scenarios: RootScenarios::default(),
            deployment: deployment::Trials::default(),
            root_bundle: None,
            root_wdl: None,
            version: -1,
            completed: 0,
            max_depth: 0,
            max_decisions: 0,
            depth_sum: 0,
            root_return_sum: 0.,
            inherited: 0,
            inherited_edges: 0,
            cycles: 0,
            boundaries: 0,
            cutoffs: 0,
            transpositions: TranspositionAudit::default(),
            audit,
        }
    }
    pub fn with_horizon(mut self, depth: usize, candidates: usize, scenarios: usize) -> Self {
        self.horizon_cfg = horizon::HorizonConfig {
            depth,
            candidates: candidates.max(2),
            scenarios: scenarios.max(1),
        };
        self
    }
    pub fn with_step_limit(mut self, limit: usize) -> Self {
        self.step_limit = limit.max(1);
        self
    }
    pub fn with_warmup(mut self, warmup: bool) -> Self {
        self.warmup = warmup;
        self
    }
    pub fn with_policy(mut self, policy: bool) -> Self {
        self.policy = policy;
        self
    }
    // 只决定是否生成回放。绝不能用学习方身份改变预算键、搜索树或随机流。
    pub fn with_learning(mut self, learning: bool) -> Self {
        self.learning = learning;
        self
    }
    pub fn with_value_temperature(mut self, value: f64) -> Self {
        self.value_temperature = value;
        self
    }
    fn budget_key(&self) -> (usize, usize, usize, bool, u64) {
        (
            self.budget,
            self.ply_depth,
            self.step_limit,
            self.policy,
            self.value_temperature.to_bits(),
        )
    }
    fn backup(&mut self, mut actor: usize, mut value: f64, complete: bool) {
        self.max_depth = self.max_depth.max(self.path.len());
        self.max_decisions = self.max_decisions.max(self.decisions);
        let mut proof = self.nodes[self.node].immediate.then_some(1.);
        for &(n, e) in self.path.iter().rev() {
            let parent = &mut self.nodes[n];
            // 只有确定性转移才会缓存子节点。随机抽样、估值、环和截断一律不能传递证明。
            if let Some(v) = proof
                && matches!(parent.edges[e].cached, Some(Child::Node(_)))
            {
                parent.edges[e].cached = Some(Child::Terminal { actor, value: v });
            }
            if parent.info.actor != actor {
                value = -value;
            }
            actor = parent.info.actor;
            parent.visits += 1;
            parent.edges[e].stats.total += value;
            parent.edges[e].stats.visits += 1;
            proof = if matches!(parent.edges[e].cached, Some(Child::Terminal { .. })) {
                parent.solved()
            } else {
                None
            };
        }
        self.node = 0;
        self.decisions = 0;
        // 已换算回根决策者视角，仅统计本次模拟（含复核），不重复计入继承访问。
        self.root_return_sum += value;
        if self.deployment.active {
            self.deployment.record(self.path[0].1, value, complete);
        }
        if self.audit {
            self.depth_sum += self.path.len();
        }
        self.path.clear();
        self.seen.clear();
        self.completed += 1;
    }
    pub fn advance(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        reply: Option<Reply>,
        past: &Tree,
        history: &Repetitions,
    ) -> Result<Progress, String> {
        let _scope = super::timing::scope(super::timing::Phase::Search);
        let noise = self.temperature > 0.;
        if self.nodes.is_empty() {
            let info = host.info(0)?;
            if self.audit {
                let (sf, cb) = host.canonical_board_digests(0)?;
                self.transpositions.seen_serial_free.insert(sf);
                self.transpositions.seen_canon_board.insert(cb);
            }
            self.graph.insert(info.key.clone(), 0);
            self.nodes.push(Node::new(info, noise, rng));
        }
        if let Some(pending) = self.pending.take() {
            let answer = reply.ok_or("缺少神经回应")?;
            let node = &mut self.nodes[self.node];
            let version = answer.context.head.version;
            if self.version < 0 {
                self.version = version;
            }
            if version != self.version {
                return Err("搜索中途切换权重".into());
            }
            if !answer.values.iter().all(|x| x.is_finite()) {
                return Err("叶估值非有限".into());
            }
            self.encodes += 1;
            self.cost += answer.cost;
            if self.node == 0 {
                self.root_wdl = Some(answer.values[1..4].try_into().unwrap());
                self.tactics = host.tactics()?;
                let t = &self.tactics;
                // 先保证证明路径。其余名额只改变准入顺序，复核独立于准入。
                let width = Halving::candidates(self.budget);
                if t.win.is_some() || width == 1 {
                    self.proposals.push(t.path.clone());
                } else {
                    // 战术只影响准入。快根留一席、带噪声的宽根至少留一半给原策略。
                    let end = (!t.end.is_empty()).then_some(&t.end);
                    let paths = [&t.path]
                        .into_iter()
                        .chain(t.blocks.first())
                        .chain(end.filter(|_| width > 2))
                        .chain([&t.area, &t.strike])
                        .chain(t.blocks.iter().skip(1))
                        .chain(end.filter(|_| width == 2));
                    for path in paths {
                        if !path.is_empty() && !self.proposals.contains(path) {
                            self.proposals.push(path.clone());
                            if self.proposals.len() == width / 2 {
                                break;
                            }
                        }
                    }
                }
            }
            node.value = Some(answer.values[0] as f64);
            node.context = pending.then_some(answer.context);
        }
        let reuse = past.version == self.version
            && past.root == self.nodes[0].key
            && past.budget == self.budget_key();
        loop {
            super::pool::interrupt::check()?;
            let root_ply = self.nodes[0].info.ply;
            let node = &mut self.nodes[self.node];
            let id = node.info.id;
            let fuse = self.path.len() >= DEFAULT_STEP_LIMIT;
            let horizon = node.info.ply >= root_ply + self.ply_depth as f64;
            // 先前模拟仍要按原顺序回传；只在真正到达下一席的新节点时接管预取结果。
            // 非视野边界已排除立即胜招，且已取得多选见证或首层的完整候选。
            let mut prefetched = None;
            if let Some((request, first)) = self.prefetched.take_if(|(r, _)| r.context == id) {
                node.checked_win = !horizon;
                node.choice_witness = !horizon && request.boundary;
                node.deferred = first;
                prefetched = Some(request.bundle);
            }
            if self.node != 0 && !fuse && !horizon && !self.warmup {
                if !node.checked_win {
                    node.checked_win = true;
                    let want_labels = self.learning && self.policy && self.comparison.is_none();
                    if let Some(path) = host.immediate_win(id, want_labels)? {
                        node.immediate = true;
                        if want_labels {
                            let labels = proof_labels(host, id, &path)?;
                            if !labels.is_empty() {
                                self.comparison = Some((host.encode(id)?, labels));
                            }
                        }
                        host.release_scratch(id, true);
                    }
                }
                if node.immediate {
                    let actor = node.info.actor;
                    self.backup(actor, 1., true);
                    continue;
                }
            }
            // 局部深度只计多选决策。预算用尽时仍须沿单选前缀查到下一处选择或终局。
            let at_limit = self.decisions >= self.step_limit && !node.info.reaction;
            if at_limit
                && !fuse
                && !horizon
                && !self.warmup
                && !node.choice_witness
                && node.deferred.is_none()
                && node.context.is_none()
                && node.edges.is_empty()
                && node.agenda.first().is_some_and(|a| a.prefix == 0)
            {
                node.choice_witness = host.known_choice(id)?;
            }
            let has_choice =
                node.deferred.is_some() || node.context.is_some() || node.choice_witness;
            let boundary = fuse
                || horizon
                || if self.warmup {
                    self.path.len() >= self.step_limit
                } else {
                    at_limit && has_choice
                };
            // 内部先沿唯一前缀走到底。只有出现分支才需要上下文，视野边界始终读取真实估值。
            if (boundary && node.value.is_none())
                || (!boundary
                    && node.context.is_none()
                    && (self.node == 0 || node.deferred.is_some()))
            {
                let bundle = match prefetched {
                    Some(bundle) => bundle,
                    None => host.encode(id)?,
                };
                if self.node == 0 && self.learning {
                    self.root_bundle = Some(bundle.clone());
                }
                self.pending = Some(!boundary);
                return Ok(Progress::Request(Request {
                    context: id,
                    bundle,
                    boundary,
                }));
            }
            if boundary {
                let actor = node.info.actor;
                let value = leaf_value(node.value.unwrap(), self.value_temperature);
                host.release_scratch(id, node.agenda.is_empty());
                if fuse || !horizon {
                    self.cutoffs += 1;
                } else {
                    self.boundaries += 1;
                }
                self.backup(actor, value, horizon && !fuse);
                continue;
            }
            let width = if self.node == 0 && self.tactics.win.is_some() {
                1
            } else if self.node == 0 {
                Halving::candidates(self.budget)
            } else {
                1 + (node.visits as f64).sqrt() as usize
            };
            // 已入围的着法全部有败证时，允许优先取出下一个未证明的合法选项。
            // 不追加模拟，也不把尚未搜索的候选当成胜着。
            if node.needs_expansion(width, self.node != 0 || self.completed >= self.budget) {
                // 沿合法前缀逐层取真实条件概率。走过的路径已从队列移除，自然去重。
                let preferred = if self.node == 0 {
                    self.proposals
                        .iter()
                        .flatten()
                        .find_map(|p| node.agenda.iter().position(|b| b.prefix == *p))
                } else if let Some((child, path)) = &self.rush_trial
                    && *child == self.node
                    && node.edges.is_empty()
                {
                    path.iter()
                        .find_map(|p| node.agenda.iter().position(|b| b.prefix == *p))
                } else {
                    None
                };
                let index =
                    preferred.unwrap_or_else(|| best(node.agenda.len(), |i| node.agenda[i].score));
                let branch = node.agenda.swap_remove(index);
                let front = match node.deferred.take() {
                    Some(front) => front,
                    None => host.decode(id, branch.prefix)?,
                };
                if let Some(command) = front.command {
                    let key = serde_json::to_string(&command).map_err(|e| e.to_string())?;
                    if let Some(edge) = node.edges.iter_mut().find(|e| e.key == key) {
                        edge.paths.push(branch);
                    } else {
                        // 还有空位才补同格对照。最后一席保留原策略竞赛选中的部署方式。
                        let cap = if noise || width <= 2 {
                            width / 2
                        } else {
                            width - 2
                        };
                        if self.node == 0
                            && self.proposals.len() < cap
                            && node.edges.len() + 1 < width
                            && command.kind == "deploy"
                            && !node.edges.iter().any(|e| e.command.kind == "deploy")
                            && let &[_, (source, _), (mode, _)] = branch.path.as_slice()
                        {
                            let mut slots =
                                (cap - self.proposals.len()).min(width - node.edges.len() - 1);
                            if let Some(pair) = host.deployment_pair(source, &command)?
                                && !self.proposals.contains(&pair)
                            {
                                self.proposals.push(pair);
                                slots -= 1;
                            }
                            if noise && width >= 4 && slots > 0 {
                                let sites = deployment_sites(&node.agenda, mode);
                                for site in sites.into_iter().flatten().take(slots) {
                                    self.proposals.push(vec![source, mode, site]);
                                }
                            }
                        }
                        let stats = if reuse {
                            past.nodes
                                .get(&node.key)
                                .and_then(|es| es.get(&key))
                                .cloned()
                                .unwrap_or_default()
                        } else {
                            Stats::default()
                        };
                        node.visits += stats.visits;
                        self.inherited += stats.visits as usize;
                        if self.audit && stats.visits > 0 {
                            self.inherited_edges += 1;
                        }
                        node.edges.push(Edge {
                            command,
                            key,
                            paths: vec![branch],
                            stats,
                            horizon_q: None,
                            repeats: false,
                            cached: None,
                        });
                    }
                } else if front.next.len() == 1 {
                    node.branch(branch, front.next, front.options, vec![0.], false, rng)?;
                } else {
                    if front.next.is_empty() {
                        let (ply, actor) = (node.info.ply, node.info.actor);
                        let previous = self.path.last().map_or("根局面", |&(parent, edge)| {
                            self.nodes[parent].edges[edge].key.as_str()
                        });
                        return Ok(Progress::Blocked {
                            context: id,
                            reason: format!(
                                "合法前缀没有后继（ply={ply}，行动方={actor}，前缀={}，阶段={}/{}，上一步={previous}）",
                                branch.prefix, front.stage, front.focus
                            ),
                        });
                    }
                    if node.context.is_none() {
                        node.deferred = Some(front);
                        node.agenda.push(branch);
                        continue;
                    }
                    let ctx = node.context.as_ref().unwrap();
                    let options = &front.options;
                    let logits = ctx.score(&options.features, &options.ids, &options.paths)?;
                    if logits.len() != front.next.len() {
                        return Err("策略长度与前缀不符".into());
                    }
                    #[cfg(feature = "search-probe")]
                    let (noise, rng) = if self.node != 0
                        && let Some(inner) = &mut self.inner_rng
                    {
                        (true, inner)
                    } else {
                        (noise, &mut *rng)
                    };
                    node.branch(
                        branch,
                        front.next,
                        front.options,
                        log_softmax(&logits)?,
                        noise,
                        rng,
                    )?;
                }
                continue;
            }
            if node.edges.is_empty() {
                return Err("非终局没有完整合法命令".into());
            }
            let choice = if self.node == 0 {
                if let Some(win) = &self.tactics.win {
                    if serde_json::to_string(win).map_err(|e| e.to_string())? != node.edges[0].key {
                        return Err("战术证明与合法前缀不一致".into());
                    }
                    let labels = if self.learning {
                        proof_labels(host, id, &node.edges[0].paths[0].path)?
                    } else {
                        vec![]
                    };
                    return Ok(self.finish(0, labels, past, reuse));
                }
                if node.agenda.is_empty() && node.edges.len() == 1 {
                    return Ok(self.finish(0, vec![], past, reuse));
                }
                let plan = self
                    .plan
                    .get_or_insert_with(|| Halving::new(node.edges.len(), self.budget));
                let completion = node.mixed_value();
                // 重复惩罚沿用网络对当前根的胜势判断。
                let winning = node.value.unwrap() > 0.;
                // 停止保留到最后一轮；其他命令仍按真实 Q 和原竞赛逐轮减半。
                let stop = (!self.tactics.end.is_empty())
                    .then(|| node.edges.iter().position(|e| e.command.kind == "end"))
                    .flatten()
                    .filter(|&i| !node.lost(i));
                if let Some(pair) = plan.finalists() {
                    // 正常筛选已用完原预算。仅完整深搜的两名决赛者有分歧时追加一次复核；
                    // S1a 单回合模式下若双方边均已确定性缓存，则跳过冗余复核。
                    let stochastic_or_deep = self.ply_depth >= 2
                        || pair.iter().any(|&i| node.edges[i].cached.is_none());
                    if self.completed == self.budget
                        && self.step_limit == DEFAULT_STEP_LIMIT
                        && self.budget >= 16
                        && !self.warmup
                        && stochastic_or_deep
                    {
                        self.review = node.review_conflict(pair, stop);
                    }
                    let extra = self.completed.checked_sub(self.budget);
                    #[cfg(feature = "search-probe")]
                    let extra =
                        extra.filter(|&n| self.probe.as_ref().is_none_or(|p| n < p.review_limit));
                    if let Some(review) = &mut self.review
                        && !review.resolved(node)
                        && let Some(extra) = extra
                        && let Some(i) = review.next(extra)
                    {
                        self.descend(host, rng, history, i)?;
                        continue;
                    }
                    if let Some(end) = stop.filter(|i| pair.contains(i)) {
                        let play = if end == pair[0] { pair[1] } else { pair[0] };
                        node.stop = Some(node.stop_decision(end, play, self.temperature));
                    }
                }
                match plan.next(stop, |i| {
                    node.root_rank(i, completion, self.temperature, winning)
                }) {
                    Some(i) => i,
                    None => {
                        // S2：对 S1a 选出的 Top-k 根候选执行批量 0-搜索策略贪心长视野推演。
                        if self.horizon.is_none()
                            && self.horizon_audit.is_none()
                            && self.horizon_cfg.depth > self.ply_depth
                            && self.step_limit == DEFAULT_STEP_LIMIT
                            && !self.warmup
                            && self.tactics.win.is_none()
                        {
                            let mut ranked: Vec<usize> = (0..node.edges.len())
                                .filter(|&i| !node.lost(i))
                                .collect();
                            if ranked.len() >= 2 {
                                ranked.sort_by(|&a, &b| {
                                    node.root_rank(b, completion, 0., winning)
                                        .total_cmp(&node.root_rank(a, completion, 0., winning))
                                });
                                ranked.truncate(self.horizon_cfg.candidates);
                                let candidates: Vec<_> = ranked
                                    .into_iter()
                                    .map(|i| {
                                        let e = &node.edges[i];
                                        (i, e.stats.q(completion), e.command.clone(), e.key.clone())
                                    })
                                    .collect();
                                let root_actor = node.info.actor;
                                let root_ply = node.info.ply;
                                let mut runner = horizon::HorizonRunner::start(
                                    self.horizon_cfg,
                                    root_actor,
                                    root_ply,
                                    self.value_temperature,
                                    candidates,
                                    host,
                                    rng,
                                )?;
                                match runner.step(host, rng, vec![])? {
                                    Some(progress) => {
                                        self.horizon = Some(runner);
                                        return Ok(progress);
                                    }
                                    None => {
                                        return Ok(self.complete_horizon(runner, past, reuse, rng));
                                    }
                                }
                            }
                        }
                        return Ok(self.select_and_finish(past, reuse, rng));
                    }
                }
            } else {
                node.select()
            };
            if let Some((child, path)) = &self.rush_trial
                && *child == self.node
            {
                if self.path.len() == 1
                    && node.edges[choice]
                        .paths
                        .iter()
                        .any(|b| Some(&b.prefix) == path.last())
                {
                    self.nodes[0].tried_attack |= 1 << self.path[0].1;
                }
                self.rush_trial = None;
            }
            self.descend(host, rng, history, choice)?;
        }
    }

    fn root_transition(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        choice: usize,
    ) -> Result<(Info, TransitionOrigin), String> {
        let root = &self.nodes[0];
        let edge = &root.edges[choice];
        let seed = self
            .scenarios
            .paired(choice, &edge.command, rng.simulation_seed());
        host.transition(root.info.id, &edge.command, &edge.key, seed)
    }

    /// 当前请求只取边界价值，归根前不会再抽随机数。同轮下一席无需本次 Q
    /// 就能确定，故可提前做一次根转移。排序、证明、访问统计仍按串行顺序执行。
    pub(super) fn prefetch(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
    ) -> Result<Option<Request>, String> {
        if self.pending != Some(false) || self.warmup || self.review.is_some() {
            return Ok(None);
        }
        let Some(choice) = self.plan.as_ref().and_then(Halving::next_in_round) else {
            return Ok(None);
        };
        let root = &self.nodes[0];
        if root.info.reaction || root.edges[choice].cached.is_some() {
            return Ok(None);
        }
        // 即便后继没有预取资格也保留已执行的转移，不重复消耗场景或模拟随机流。
        let (next, origin) = self.root_transition(host, rng, choice)?;
        self.prepared = Some((choice, next.clone(), origin));
        let root = &self.nodes[0];
        if next.winner.is_some()
            || self.graph.contains_key(&next.key)
            || host.repetition(next.id)? == host.repetition(root.info.id)?
        {
            return Ok(None);
        }
        let horizon = next.ply >= root.info.ply + self.ply_depth as f64;
        // 根已排除强制反应，且本轮至少有两条候选，因此这次转移消耗一个决策步。
        let boundary = horizon || (self.step_limit == 1 && !next.reaction);
        let mut first = None;
        if !horizon {
            if next.reaction || host.immediate_win(next.id, false)?.is_some() {
                return Ok(None);
            }
            if boundary {
                if !host.known_choice(next.id)? {
                    return Ok(None);
                }
            } else {
                let front = host.decode(next.id, 0)?;
                if front.next.len() <= 1 {
                    return Ok(None);
                }
                first = Some(front);
            }
        }
        let request = Request {
            context: next.id,
            bundle: host.encode(next.id)?,
            boundary,
        };
        self.prefetched = Some((request.clone(), first));
        Ok(Some(request))
    }

    fn descend(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        history: &Repetitions,
        choice: usize,
    ) -> Result<(), String> {
        let parent = self.node;
        let id = self.nodes[parent].info.id;
        let node = &self.nodes[parent];
        if !node.info.reaction && (node.edges.len() > 1 || !node.agenda.is_empty()) {
            self.decisions += 1;
        }
        self.seen.insert(host.repetition(id)?);
        self.path.push((parent, choice));
        let edge = &self.nodes[parent].edges[choice];
        if parent == 0 {
            #[cfg(feature = "search-probe")]
            if let Some(probe) = &mut self.probe {
                let extra = self
                    .review
                    .as_ref()
                    .and(self.completed.checked_sub(self.budget));
                probe.begin(choice, extra, &mut self.inner_rng)?;
            }
            // 逐轮减半首次顺序走过所有根边。只配对首遍，绝不混入继承访问或晋级后的额外模拟。
            self.deployment.active = choice == self.completed
                && self.learning
                && self.policy
                && !self.warmup
                && self.step_limit == DEFAULT_STEP_LIMIT
                && edge.command.kind == "deploy";
        }
        let (next, origin) = match edge.cached {
            Some(Child::Terminal { actor, value }) => {
                self.backup(actor, value, true);
                return Ok(());
            }
            Some(Child::Node(n)) => (self.nodes[n].info.clone(), TransitionOrigin::Retained),
            None => {
                if let Some(review) = &mut self.review {
                    let sampled =
                        host.transition(id, &edge.command, &edge.key, review.seed(rng))?;
                    review.observe(sampled.1);
                    sampled
                } else if parent == 0 {
                    match self.prepared.take() {
                        Some((expected, next, origin)) if expected == choice => (next, origin),
                        Some(_) => return Err("同轮预取候选与实际选择不一致".into()),
                        None => self.root_transition(host, rng, choice)?,
                    }
                } else {
                    let seed = self
                        .deployment
                        .seed(self.path.len() - 2, rng.simulation_seed());
                    #[cfg(feature = "search-probe")]
                    let seed = self.probe.as_mut().map_or(seed, |probe| probe.seed(seed));
                    let sampled = host.transition(id, &edge.command, &edge.key, seed)?;
                    #[cfg(feature = "search-probe")]
                    if let Some(probe) = &mut self.probe {
                        probe.observe(sampled.1);
                    }
                    sampled
                }
            }
        };
        if parent == 0 {
            self.nodes[parent].edges[choice].repeats = false;
        }
        let fresh = origin != TransitionOrigin::Retained;
        if let Some(winner) = &next.winner {
            let actor = next.actor;
            let value = if winner == "draw" {
                0.
            } else if winner.as_u64() == Some(actor as u64) {
                1.
            } else {
                -1.
            };
            if fresh {
                host.discard_sample(next.id);
            }
            if origin == TransitionOrigin::Deterministic {
                if parent != 0
                    && self.learning
                    && self.policy
                    && self.comparison.is_none()
                    && winner.as_u64() == Some(self.nodes[parent].info.actor as u64)
                {
                    let labels =
                        proof_labels(host, id, &self.nodes[parent].edges[choice].paths[0].path)?;
                    if !labels.is_empty() {
                        self.comparison = Some((host.encode(id)?, labels));
                    }
                }
                self.nodes[parent].edges[choice].cached = Some(Child::Terminal { actor, value });
            }
            self.backup(actor, value, true);
            return Ok(());
        }
        let key = host.repetition(next.id)?;
        if parent == 0 && history.contains(key) {
            self.nodes[parent].edges[choice].repeats = true;
        }
        if self.seen.contains(&key) {
            if fresh {
                host.discard_sample(next.id);
            }
            self.cycles += 1;
            self.backup(next.actor, 0., false);
            return Ok(());
        }
        if let Some(Child::Node(n)) = self.nodes[parent].edges[choice].cached {
            if self.audit {
                self.transpositions.edge_cache_hits += 1;
            }
            self.node = n;
            return Ok(());
        }
        let child = if let Some(&n) = self.graph.get(&next.key) {
            if self.audit {
                self.transpositions.graph_hits += 1;
            }
            if fresh && next.id != self.nodes[n].info.id {
                host.discard_sample(next.id);
            }
            n
        } else {
            if self.audit {
                self.transpositions.graph_misses += 1;
                let (sf, cb) = host.canonical_board_digests(next.id)?;
                if !self.transpositions.seen_serial_free.insert(sf) {
                    self.transpositions.serial_free_extra_hits += 1;
                }
                if !self.transpositions.seen_canon_board.insert(cb) {
                    self.transpositions.canon_board_extra_hits += 1;
                    let is_horizon = next.ply >= self.nodes[0].info.ply + self.ply_depth as f64;
                    if is_horizon {
                        self.transpositions.canon_boundary_extra_hits += 1;
                    }
                }
            }
            let n = self.nodes.len();
            self.graph.insert(next.key.clone(), n);
            let noise = self.temperature > 0.;
            #[cfg(feature = "search-probe")]
            let (noise, rng) = if let Some(inner) = &mut self.inner_rng {
                (true, inner)
            } else {
                (noise, &mut *rng)
            };
            self.nodes.push(Node::new(next, noise, rng));
            n
        };
        // 在现有模拟预算内试走即时攻击。只引导第一条延伸，不向正式环境提交后续计划。
        if parent == 0
            && self.review.is_none()
            && self.step_limit > 1
            && self.nodes[child].edges.is_empty()
        {
            let command = &self.nodes[parent].edges[choice].command;
            if command.kind == "deploy" && command.charge == Some(true) {
                let path = host.rush_attack(self.nodes[child].info.id, command)?;
                if !path.is_empty() {
                    self.rush_trial = Some((child, path));
                }
            }
        }
        if origin != TransitionOrigin::Stochastic {
            let child_id = self.nodes[child].info.id;
            let child_key = self.nodes[child].key.clone();
            let edge = &mut self.nodes[parent].edges[choice];
            // 转置边只引用已入图的规范节点，抽样副本在上面就已释放。
            host.retain_child(id, &edge.key, child_id);
            edge.stats.child = Some(child_key);
            edge.cached = Some(Child::Node(child));
        }
        host.release_scratch(id, self.nodes[parent].agenda.is_empty());
        self.node = child;
        Ok(())
    }

    pub fn advance_batch(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        replies: Vec<Reply>,
        past: &Tree,
        _history: &Repetitions,
    ) -> Result<Progress, String> {
        let _scope = super::timing::scope(super::timing::Phase::Search);
        let mut runner = self.horizon.take().ok_or("未处于长视野批推演阶段")?;
        let reuse = past.version == self.version
            && past.root == self.nodes[0].key
            && past.budget == self.budget_key();
        match runner.step(host, rng, replies)? {
            Some(progress) => {
                self.horizon = Some(runner);
                Ok(progress)
            }
            None => Ok(self.complete_horizon(runner, past, reuse, rng)),
        }
    }

    fn complete_horizon(
        &mut self,
        runner: horizon::HorizonRunner,
        past: &Tree,
        reuse: bool,
        rng: &mut Random,
    ) -> Progress {
        self.encodes += runner.encodes;
        self.cost += runner.cost;
        for (edge_idx, q) in runner.results() {
            self.nodes[0].edges[edge_idx].horizon_q = Some(q);
        }
        if self.audit {
            self.horizon_audit = Some(runner.audit());
        }
        let node = &mut self.nodes[0];
        if let Some(stop_dec) = &node.stop {
            let (end, play) = (stop_dec.stop, stop_dec.play);
            node.stop = Some(node.stop_decision(end, play, self.temperature));
        }
        self.select_and_finish(past, reuse, rng)
    }

    fn select_and_finish(&mut self, past: &Tree, reuse: bool, rng: &mut Random) -> Progress {
        let node = &self.nodes[0];
        let completion = node.mixed_value();
        let winning = node.value.unwrap() > 0.;
        let plan = self.plan.as_ref().unwrap();
        let mut winner = if node.edges.iter().any(|e| e.horizon_q.is_some()) {
            if let Some(d) = &node.stop {
                let top_other = best(node.edges.len(), |i| {
                    if i == d.stop {
                        f64::NEG_INFINITY
                    } else {
                        node.root_rank(i, completion, self.temperature, winning)
                    }
                });
                node.stop_decision(d.stop, top_other, self.temperature).winner
            } else {
                best(node.edges.len(), |i| {
                    node.root_rank(i, completion, self.temperature, winning)
                })
            }
        } else {
            node.stop.as_ref().map_or(plan.winner(), |d| d.winner)
        };
        // 决赛后才证明两边都输时，回看更早被淘汰、尚未判负的边。
        if node.lost(winner) {
            winner = best(node.edges.len(), |i| {
                node.root_rank(i, completion, self.temperature, winning)
            });
        }
        let i = if self.warmup
            && self.tactics.damage > 0.
            && !node.lost(0)
            && node.root_rank(winner, completion, self.temperature, winning) != f64::INFINITY
            && rng.random() < 0.5
        {
            0
        } else {
            winner
        };
        let supervision = if self.learning && self.policy {
            node.targets(completion, &self.deployment)
        } else {
            vec![]
        };
        self.finish(i, supervision, past, reuse)
    }

    fn finish(
        &mut self,
        choice: usize,
        supervision: Vec<Supervision>,
        past: &Tree,
        reuse: bool,
    ) -> Progress {
        let tree = self.updated_tree(past, reuse);
        let root = &self.nodes[0];
        let resolved = root
            .edges
            .iter()
            .any(|e| matches!(e.cached, Some(Child::Terminal { .. })));
        // 只用到达完整视野或终局的比例衡量搜索质量，标签差异只作观测。
        let policy_quality = if self.tactics.win.is_some() || resolved {
            1.
        } else {
            0.25 + 0.75 * (1. - (self.cutoffs + self.cycles) as f64 / self.completed.max(1) as f64)
        };
        let audit = if self.audit {
            serde_json::json!({
                "proven": self.tactics.win.is_some(), "proposed": !self.tactics.path.is_empty(),
                "visits": self.completed, "depth_sum": self.depth_sum, "max_depth": self.max_depth,
                "max_decisions": self.max_decisions,
                "root_value": root.value, "root_return_sum": self.root_return_sum,
                "completed_value": root.mixed_value(),
                "stop": root.stop.as_ref().map(|d| serde_json::json!({
                    "end":d.stop,"continue":d.play,"log_odds":d.log_odds,"winner":d.winner
                })),
                "charge_trials":root.tried_attack,
                "proposal_count":self.proposals.len(), "blocks":self.tactics.blocks.len(),
                "review":self.review.as_ref().map(|r| r.audit(root)),
                "boundaries": self.boundaries, "cutoffs": self.cutoffs, "cycles": self.cycles,
                "inherited": self.inherited, "inherited_edges": self.inherited_edges,
                "transpositions": {
                    "edge_cache_hits": self.transpositions.edge_cache_hits,
                    "graph_hits": self.transpositions.graph_hits,
                    "graph_misses": self.transpositions.graph_misses,
                    "serial_free_extra_hits": self.transpositions.serial_free_extra_hits,
                    "canon_board_extra_hits": self.transpositions.canon_board_extra_hits,
                    "canon_boundary_extra_hits": self.transpositions.canon_boundary_extra_hits,
                },
                "horizon": self.horizon_audit,
                "edges": root.edges.iter().map(|e| serde_json::json!({
                "command": e.command, "prior": e.prior(), "visits": e.stats.visits,
                "outcome": e.outcome(root.info.actor),
                    "total": e.stats.total, "horizon_q": e.horizon_q, "repeat": e.repeats
                })).collect::<Vec<_>>()
            })
        } else {
            serde_json::Value::Null
        };
        #[cfg(feature = "search-probe")]
        let audit = if self.audit && self.probe.is_some() {
            let mut audit = audit;
            audit["scenario_probe"] = true.into();
            audit
        } else {
            audit
        };
        Progress::Done(Box::new(SearchResult {
            policy_quality,
            root_wdl: self.root_wdl,
            root_return_sum: self.root_return_sum,
            simulations: self.completed,
            encodes: self.encodes,
            cost: self.cost,
            boundaries: self.boundaries,
            decision: self.completed > 0 || !supervision.is_empty(),
            proven: self.tactics.win.is_some(),
            comparison: self.comparison.take(),
            info: root.info.clone(),
            command: root.edges[choice].command.clone(),
            bundle: self.root_bundle.take(),
            supervision,
            version: self.version,
            tree,
            audit,
        }))
    }
    fn updated_tree(&self, past: &Tree, reuse: bool) -> Tree {
        let mut tree = if reuse { past.clone() } else { Tree::default() };
        tree.root.clone_from(&self.nodes[0].key);
        tree.version = self.version;
        tree.budget = self.budget_key();
        for node in &self.nodes {
            let edges = tree.nodes.entry(node.key.clone()).or_default();
            for e in &node.edges {
                if e.stats.visits > 0 {
                    edges.insert(e.key.clone(), e.stats.clone());
                }
            }
        }
        tree
    }
}

// 确定性取胜是独立的充分监督。没有选择的前缀不计入损失，不把证明写成访问率或 WDL。
fn proof_labels(
    host: &mut impl Environment,
    id: u64,
    path: &[(usize, usize)],
) -> Result<Vec<Supervision>, String> {
    let mut rows = vec![];
    for &(p, i) in path {
        let front = host.decode(id, p)?;
        if front.next.len() > 1 {
            let mut target = vec![0.; front.next.len()];
            target[i] = 1.;
            rows.push(Supervision {
                deployment: false,
                kl: 0.,
                tv: 0.,
                options: front.options,
                target: target.into(),
                weight: 1.,
            });
        }
    }
    Ok(rows)
}
