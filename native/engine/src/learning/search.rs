//! 公开信息上的完整命令搜索。在条件策略前缀上按需展开 Gumbel 排名。
mod repetition;
mod tree;
use super::{
    ffi::{Bundle, Front, Host, Info, Options, StateKey, TransitionOrigin},
    random::Random,
};
use crate::model::Command;
use indexmap::IndexMap;
pub(crate) use repetition::{Repetitions, repetition_key};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
pub(crate) use tree::Tree;
use tree::{Halving, Stats};

pub(crate) trait Environment {
    fn info(&self, id: u64) -> Result<Info, String>;
    fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String>;
    fn decode(&mut self, id: u64, p: usize) -> Result<Front, String>;
    fn transition(
        &mut self,
        id: u64,
        c: &Command,
        seed: u32,
    ) -> Result<(Info, TransitionOrigin), String>;
    fn retain_child(&mut self, parent: u64, command: &str, child: u64);
    fn discard_sample(&mut self, id: u64);
    fn repetition(&self, id: u64) -> Result<u128, String>;
}
impl Environment for Host {
    fn info(&self, id: u64) -> Result<Info, String> {
        self.info_typed(id)
    }
    fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
        Ok(self.encode_typed(id, true)?.1)
    }
    fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
        self.decode_typed(id, p)
    }
    fn transition(
        &mut self,
        id: u64,
        c: &Command,
        seed: u32,
    ) -> Result<(Info, TransitionOrigin), String> {
        self.search_transition(id, c, seed)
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
}
#[derive(Clone)]
pub struct Request {
    pub option_count: usize,
    pub kind: u32,
    pub context: u64,
    pub key: Arc<StateKey>,
    pub bundle: Option<Arc<Bundle>>,
    pub options: Arc<Options>,
}
pub struct Reply {
    pub values: Vec<f32>,
    pub version: i64,
}
pub enum Progress {
    Request(Request),
    Done(Box<SearchResult>),
}
#[derive(Clone)]
pub struct Supervision {
    pub options: Arc<Options>,
    pub target: Arc<[f32]>,
    pub weight: f64,
}
pub struct SearchResult {
    pub info: Info,
    pub bundle: Option<Arc<Bundle>>,
    pub command: Command,
    pub supervision: Vec<Supervision>,
    pub version: i64,
    pub tree: Tree,
    pub audit: serde_json::Value,
}

#[derive(Clone)]
struct Branch {
    prefix: usize,
    path: Vec<(usize, usize)>,
    prior: f64,
    score: f64,
}
struct Prefix {
    options: Arc<Options>,
    prior: Vec<f64>,
    reach: f64,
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
    repeats: bool,
    cached: Option<Child>,
}
impl Edge {
    fn prior(&self) -> f64 {
        self.paths.iter().map(|b| b.prior).sum()
    }
    fn rank(&self, value: f64, temperature: f64) -> f64 {
        let logp = self.prior().ln();
        let score = logp + temperature * (self.paths[0].score - logp) + 4. * self.stats.q(value);
        if value > 0. && self.repeats {
            score - 100.
        } else {
            score
        }
    }
}

#[cfg(test)]
mod tests;
struct Node {
    info: Info,
    key: String,
    value: Option<f64>,
    context_ready: bool,
    agenda: Vec<Branch>,
    prefixes: IndexMap<usize, Prefix>,
    edges: Vec<Edge>,
    visits: u64,
}
impl Node {
    fn new(info: Info, noise: bool, rng: &mut Random) -> Self {
        let key = format!("{:032x}", info.key.short);
        let branch = Branch {
            prefix: 0,
            path: vec![],
            prior: 1.,
            score: if noise { -exponential(rng).ln() } else { 0. },
        };
        Self {
            info,
            key,
            value: None,
            context_ready: false,
            agenda: vec![branch],
            prefixes: IndexMap::new(),
            edges: vec![],
            visits: 0,
        }
    }
    fn select(&self) -> usize {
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
        best(self.edges.len(), |i| score(&self.edges[i]))
    }
    fn branch(
        &mut self,
        branch: Branch,
        next: Vec<usize>,
        options: Arc<Options>,
        prior: Vec<f64>,
        noise: bool,
        rng: &mut Random,
    ) -> Result<(), String> {
        // 指数竞赛的最早到达者继承父到达时间，其余时钟用无记忆性继续。
        let first = if noise {
            Some(rng.choice(&prior)?)
        } else {
            None
        };
        for (i, &p) in prior.iter().enumerate() {
            let joint = branch.prior * p;
            let score = match first {
                None => joint.ln(),
                Some(w) if w == i => branch.score,
                Some(_) => -((-branch.score).exp() + exponential(rng) / joint).ln(),
            };
            let mut path = branch.path.clone();
            path.push((branch.prefix, i));
            self.agenda.push(Branch {
                prefix: next[i],
                path,
                prior: joint,
                score,
            });
        }
        self.prefixes.insert(
            branch.prefix,
            Prefix {
                options,
                prior,
                reach: branch.prior,
            },
        );
        Ok(())
    }
    fn targets(&self) -> Vec<Supervision> {
        let value = self.value.unwrap();
        let mut delta: IndexMap<usize, Vec<f64>> = IndexMap::new();
        // 基线是所有合法完整命令的先验乘 exp(4V)。只需回投已访问叶相对基线的增量。
        for edge in &self.edges {
            let gain = (4. * (edge.stats.q(value) - value)).exp_m1();
            for path in &edge.paths {
                for &(p, i) in &path.path {
                    let prefix = &self.prefixes[&p];
                    if prefix.prior.len() > 1 {
                        delta
                            .entry(p)
                            .or_insert_with(|| vec![0.; prefix.prior.len()])[i] +=
                            path.prior * gain / prefix.reach;
                    }
                }
            }
        }
        delta
            .into_iter()
            .filter_map(|(p, d)| {
                let prefix = &self.prefixes[&p];
                let mass: Vec<_> = prefix
                    .prior
                    .iter()
                    .zip(d)
                    .map(|(base, d)| (base + d).max(1e-30))
                    .collect();
                let sum: f64 = mass.iter().sum();
                let target: Vec<_> = mass.iter().map(|x| (x / sum) as f32).collect();
                target
                    .iter()
                    .zip(&prefix.prior)
                    .any(|(a, b)| (*a - *b as f32).abs() > 1e-7)
                    .then(|| Supervision {
                        options: prefix.options.clone(),
                        target: target.into(),
                        weight: 1.,
                    })
            })
            .collect()
    }
}

fn best(n: usize, score: impl Fn(usize) -> f64) -> usize {
    (1..n).fold(0, |a, b| if score(b) > score(a) { b } else { a })
}
fn exponential(rng: &mut Random) -> f64 {
    -rng.random().clamp(f64::MIN_POSITIVE, 1.).ln()
}
fn probabilities(logits: &[f32]) -> Result<Vec<f64>, String> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("条件策略输出无效".into());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut p: Vec<_> = logits
        .iter()
        .map(|v| (f64::from(*v) - max).exp().max(1e-30))
        .collect();
    let sum: f64 = p.iter().sum();
    for v in &mut p {
        *v /= sum;
    }
    Ok(p)
}
enum Pending {
    Encode(bool),
    Decode(Branch, Vec<usize>, Arc<Options>),
}

pub struct Search {
    budget: usize,
    ply_depth: usize,
    temperature: f64,
    nodes: Vec<Node>,
    graph: HashMap<Arc<StateKey>, usize>,
    node: usize,
    path: Vec<(usize, usize)>,
    seen: HashSet<u128>,
    pending: Option<Pending>,
    plan: Option<Halving>,
    root_bundle: Option<Arc<Bundle>>,
    version: i64,
    completed: usize,
    max_depth: usize,
    inherited: usize,
    cycles: usize,
    boundaries: usize,
    cutoffs: usize,
    audit: bool,
}
impl Search {
    pub fn new(budget: usize, depth: usize, temperature: f64, audit: bool) -> Self {
        Self {
            budget: budget.max(1),
            ply_depth: depth.max(2),
            temperature,
            nodes: vec![],
            graph: HashMap::new(),
            node: 0,
            path: vec![],
            seen: HashSet::new(),
            pending: None,
            plan: None,
            root_bundle: None,
            version: -1,
            completed: 0,
            max_depth: 0,
            inherited: 0,
            cycles: 0,
            boundaries: 0,
            cutoffs: 0,
            audit,
        }
    }
    fn backup(&mut self, mut actor: usize, mut value: f64) {
        self.max_depth = self.max_depth.max(self.path.len());
        for &(n, e) in self.path.iter().rev() {
            let parent = &mut self.nodes[n];
            if parent.info.actor != actor {
                value = -value;
            }
            actor = parent.info.actor;
            parent.visits += 1;
            parent.edges[e].stats.total += value;
            parent.edges[e].stats.visits += 1;
        }
        self.node = 0;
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
            self.graph.insert(info.key.clone(), 0);
            self.nodes.push(Node::new(info, noise, rng));
        }
        if let Some(pending) = self.pending.take() {
            let answer = reply.ok_or("缺少神经回应")?;
            let node = &mut self.nodes[self.node];
            match pending {
                Pending::Encode(context) => {
                    node.context_ready = context;
                    let value = *answer.values.first().ok_or("缺少真实估值")? as f64;
                    if !value.is_finite() {
                        return Err("叶估值非有限".into());
                    }
                    node.value = Some(value);
                    if self.version < 0 {
                        self.version = answer.version;
                    }
                }
                Pending::Decode(branch, next, options) => {
                    if answer.values.len() != next.len() {
                        return Err("策略长度与前缀不符".into());
                    }
                    node.branch(
                        branch,
                        next,
                        options,
                        probabilities(&answer.values)?,
                        noise,
                        rng,
                    )?;
                }
            }
            if answer.version != self.version {
                return Err("搜索中途切换权重".into());
            }
        }
        let reuse = past.version == self.version && past.root == self.nodes[0].key;
        loop {
            let root_ply = self.nodes[0].info.ply;
            let node = &mut self.nodes[self.node];
            let id = node.info.id;
            let boundary =
                node.info.ply >= root_ply + self.ply_depth as f64 || self.path.len() >= 96;
            if node.value.is_none() || (!boundary && !node.context_ready) {
                let bundle = host.encode(id)?;
                if self.node == 0 {
                    self.root_bundle = Some(bundle.clone());
                }
                self.pending = Some(Pending::Encode(!boundary));
                return Ok(Progress::Request(Request {
                    option_count: 0,
                    kind: if boundary { 2 } else { 0 },
                    context: id,
                    key: node.info.key.clone(),
                    bundle: Some(bundle),
                    options: Arc::default(),
                }));
            }
            if boundary {
                let actor = node.info.actor;
                let value = node.value.unwrap();
                if self.path.len() >= 96 {
                    self.cutoffs += 1;
                } else {
                    self.boundaries += 1;
                }
                self.backup(actor, value);
                continue;
            }
            let width = if self.node == 0 {
                Halving::candidates(self.budget)
            } else {
                1 + (node.visits as f64).sqrt() as usize
            };
            if node.edges.len() < width && !node.agenda.is_empty() {
                let index = best(node.agenda.len(), |i| node.agenda[i].score);
                let branch = node.agenda.swap_remove(index);
                let front = host.decode(id, branch.prefix)?;
                if let Some(command) = front.command {
                    let key = serde_json::to_string(&command).map_err(|e| e.to_string())?;
                    if let Some(edge) = node.edges.iter_mut().find(|e| e.key == key) {
                        edge.paths.push(branch);
                    } else {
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
                        node.edges.push(Edge {
                            command,
                            key,
                            paths: vec![branch],
                            stats,
                            repeats: false,
                            cached: None,
                        });
                    }
                } else if front.next.len() == 1 {
                    let forced_score = branch.score;
                    node.branch(branch, front.next, front.options, vec![1.], false, rng)?;
                    // 唯一条件后继继承整条路径的竞赛优先级。
                    if noise {
                        let last = node.agenda.last_mut().unwrap();
                        last.score = forced_score;
                    }
                } else {
                    if front.next.is_empty() {
                        return Err("合法前缀没有后继".into());
                    }
                    let n = front.next.len();
                    self.pending = Some(Pending::Decode(branch, front.next, front.options.clone()));
                    return Ok(Progress::Request(Request {
                        option_count: n,
                        kind: 1,
                        context: id,
                        key: node.info.key.clone(),
                        bundle: None,
                        options: front.options,
                    }));
                }
                continue;
            }
            if node.edges.is_empty() {
                return Err("非终局没有完整合法命令".into());
            }
            let choice = if self.node == 0 {
                if node.agenda.is_empty() && node.edges.len() == 1 {
                    return Ok(self.finish(0, vec![], past, reuse));
                }
                let plan = self
                    .plan
                    .get_or_insert_with(|| Halving::new(node.edges.len(), self.budget));
                match plan.next(|i| node.edges[i].rank(node.value.unwrap(), self.temperature)) {
                    Some(i) => i,
                    None => {
                        let i = plan.winner();
                        let supervision = node.targets();
                        return Ok(self.finish(i, supervision, past, reuse));
                    }
                }
            } else {
                node.select()
            };
            self.descend(host, rng, history, choice)?;
        }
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
        self.seen.insert(host.repetition(id)?);
        self.path.push((parent, choice));
        let edge = &self.nodes[parent].edges[choice];
        let (next, origin) = match edge.cached {
            Some(Child::Terminal { actor, value }) => {
                self.backup(actor, value);
                return Ok(());
            }
            Some(Child::Node(n)) => (self.nodes[n].info.clone(), TransitionOrigin::Retained),
            None => host.transition(id, &edge.command, rng.simulation_seed())?,
        };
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
                self.nodes[parent].edges[choice].cached = Some(Child::Terminal { actor, value });
            }
            self.backup(actor, value);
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
            self.backup(next.actor, 0.);
            return Ok(());
        }
        if let Some(Child::Node(n)) = self.nodes[parent].edges[choice].cached {
            self.node = n;
            return Ok(());
        }
        let child = if let Some(&n) = self.graph.get(&next.key) {
            if fresh && next.id != self.nodes[n].info.id {
                host.discard_sample(next.id);
            }
            n
        } else {
            let n = self.nodes.len();
            self.graph.insert(next.key.clone(), n);
            self.nodes.push(Node::new(next, self.temperature > 0., rng));
            n
        };
        if origin != TransitionOrigin::Stochastic {
            let child_id = self.nodes[child].info.id;
            let child_key = self.nodes[child].key.clone();
            let edge = &mut self.nodes[parent].edges[choice];
            // 转置边只引用已入图的规范节点，抽样副本在上面就已释放。
            host.retain_child(id, &edge.key, child_id);
            edge.stats.child = Some(child_key);
            edge.cached = Some(Child::Node(child));
        }
        self.node = child;
        Ok(())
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
        let audit = if self.audit {
            serde_json::json!({"visits":self.completed,"max_depth":self.max_depth,"boundaries":self.boundaries,"cutoffs":self.cutoffs,"cycles":self.cycles,"inherited":self.inherited,
                "edges":root.edges.iter().map(|e|serde_json::json!({"command":e.command,"prior":e.prior(),"visits":e.stats.visits,"total":e.stats.total,"repeat":e.repeats})).collect::<Vec<_>>()})
        } else {
            serde_json::Value::Null
        };
        Progress::Done(Box::new(SearchResult {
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
