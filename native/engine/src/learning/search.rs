//! 完整命令级随机图搜索；在神经请求处挂起，单局模拟按原顺序串行推进。
mod comparison;
mod repetition;
use super::{
    ffi::{Bundle, Front, Host, Info, Options, StateKey},
    random::Random,
    timing::{self, Phase},
};
use crate::model::Command;
use comparison::{Comparison, Evidence};
use indexmap::IndexMap;
pub(crate) use repetition::Repetitions;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

pub enum Boundary {
    Terminal(f64),
    Position(Info, Arc<Bundle>),
}

const TRAJECTORY_UNIFORM: f64 = 0.25;

pub trait Environment {
    fn info(&self, id: u64) -> Result<Info, String>;
    fn encode(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String>;
    fn leaf_bundle(&mut self, id: u64, _board_only: bool) -> Result<Arc<Bundle>, String> {
        Ok(self.encode(id)?.1)
    }
    fn decode(&mut self, id: u64, prefix: usize) -> Result<Front, String>;
    fn sample(&mut self, id: u64, command: &Command, seed: u32) -> Result<Info, String>;
    fn sample_edge(
        &mut self,
        id: u64,
        command: &Command,
        seed: u32,
    ) -> Result<(Info, bool), String> {
        Ok((self.sample(id, command, seed)?, false))
    }
    fn discard_sample(&mut self, id: u64);
    fn proven_root_win(&self, _command: &Command, _actor: usize) -> Result<bool, String> {
        Ok(false)
    }
    fn response_boundary(
        &mut self,
        _command: &Command,
        _actor: usize,
        _seed: u32,
        _board_only: bool,
    ) -> Result<Option<Boundary>, String> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Graph {
        actions: usize,
        diamond: bool,
        cycle: bool,
        chain: bool,
        conditional: bool,
        deterministic: bool,
        encoded: HashMap<u64, usize>,
        maximum_position: u64,
        discarded: usize,
    }
    impl Graph {
        fn new(actions: usize) -> Self {
            Self {
                actions,
                diamond: false,
                cycle: false,
                chain: false,
                conditional: false,
                deterministic: false,
                encoded: HashMap::new(),
                maximum_position: 0,
                discarded: 0,
            }
        }
        fn front(next: Vec<usize>) -> Front {
            Front {
                command: None,
                options: Arc::default(),
                next,
                stage: 0,
                focus: "source",
            }
        }
    }
    impl Environment for Graph {
        fn sample_edge(&mut self, id: u64, c: &Command, seed: u32) -> Result<(Info, bool), String> {
            Ok((self.sample(id, c, seed)?, self.deterministic))
        }
        fn info(&self, id: u64) -> Result<Info, String> {
            Ok(Info {
                id,
                actor: 1,
                ply: 1.0,
                winner: None,
                key: StateKey::new(id.to_le_bytes().to_vec()),
                metrics: [0.0; 4],
            })
        }
        fn encode(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String> {
            *self.encoded.entry(id).or_default() += 1;
            Ok((
                self.info(id)?,
                Arc::new(Bundle {
                    states: vec![0.0; 3 * 128].into(),
                    records: Arc::default(),
                    owners: Arc::default(),
                    state_ids: Arc::default(),
                    record_ids: Arc::default(),
                    relations: vec![0.0; 3 * 3 * 8].into(),
                    relation_shape: [3, 8],
                }),
            ))
        }
        fn decode(&mut self, _: u64, prefix: usize) -> Result<Front, String> {
            if prefix == 0 {
                return Ok(Self::front((1..=self.actions).collect()));
            }
            if self.conditional && prefix <= 2 {
                let start = 3 + (prefix - 1) * 3;
                return Ok(Self::front((start..start + 3).collect()));
            }
            let mut command = Command::new("end");
            command.x = Some((prefix - if self.conditional { 3 } else { 1 }) as f64);
            Ok(Front {
                command: Some(command),
                next: vec![],
                options: Arc::default(),
                stage: 2,
                focus: "target",
            })
        }
        fn sample(&mut self, id: u64, command: &Command, _: u32) -> Result<Info, String> {
            let choice = command.x.unwrap() as u64;
            let next = if self.cycle {
                0
            } else if self.chain {
                id + 1
            } else if id == 0 && self.actions <= 2 && !self.conditional {
                choice + 1
            } else if self.diamond && (id == 1 || id == 2) {
                3
            } else {
                let mut result = self.info(id)?;
                result.actor = 2;
                result.winner = Some(json!(if self.conditional
                    || if self.actions > 2 {
                        choice == 63
                    } else if self.diamond {
                        choice == 0
                    } else {
                        id == 1
                    } {
                    1
                } else {
                    2
                }));
                return Ok(result);
            };
            self.maximum_position = self.maximum_position.max(next);
            self.info(next)
        }
        fn discard_sample(&mut self, _: u64) {
            self.discarded += 1;
        }
    }
    fn run(graph: &mut Graph, simulations: usize, depth: usize) -> SearchResult {
        let mut rng = super::super::random::testing();
        let mut search = Search::new(simulations, depth, false);
        let mut answer = None;
        loop {
            match search.advance(graph, &mut rng, answer).unwrap() {
                Progress::Done(result) => return *result,
                Progress::Request(request) => {
                    answer = Some(Reply {
                        values: if request.kind == 0 {
                            vec![0.25, 0.0, 0.0, 0.0, 0.0]
                        } else {
                            vec![0.0; request.option_count]
                        },
                        version: 17,
                    });
                }
            }
        }
    }

    #[test]
    fn ordinary_comparison_teaches_low_prior_reply_and_preserves_unseen_mass() {
        struct Ordinary(
            Graph,
            HashMap<u64, Vec<u32>>,
            Vec<(bool, u32)>,
            bool,
            Option<f64>,
        );
        impl Environment for Ordinary {
            fn info(&self, id: u64) -> Result<Info, String> {
                let mut v = self.0.info(id)?;
                v.actor = if id == 0 { 1 } else { 2 };
                Ok(v)
            }
            fn encode(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String> {
                Ok((self.info(id)?, self.0.encode(id)?.1))
            }
            fn decode(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
                let mut front = self.0.decode(id, prefix)?;
                if self.3
                    && let Some(cmd) = &mut front.command
                    && cmd.x > Some(1.)
                {
                    cmd.x = Some(1.);
                }
                Ok(front)
            }
            fn sample(&mut self, id: u64, command: &Command, seed: u32) -> Result<Info, String> {
                let next = if id == 0 {
                    let a = command.x.unwrap() as u64;
                    self.1.entry(a).or_default().push(seed);
                    a + 1
                } else {
                    id
                };
                self.info(next)
            }
            fn discard_sample(&mut self, _: u64) {}
            fn response_boundary(
                &mut self,
                command: &Command,
                _: usize,
                seed: u32,
                _: bool,
            ) -> Result<Option<Boundary>, String> {
                let incumbent = command.x == Some(0.);
                self.2.push((incumbent, seed));
                Ok(self
                    .4
                    .map(|v| Boundary::Terminal(if incumbent { v } else { -v })))
            }
        }
        let mut env = Ordinary(Graph::new(5), HashMap::new(), Vec::new(), false, Some(1.));
        let execute = |env: &mut Ordinary, verify_reply: bool, confirm: bool| {
            let first_logit = if env.3 { 1. } else { 1.4 };
            let mut rng = super::super::random::testing();
            let mut search = Search::new(64, 16, false)
                .compare_root(true)
                .check_reply(verify_reply)
                .confirm_reversals(confirm);
            let mut reply = None;
            loop {
                match search.advance(env, &mut rng, reply).unwrap() {
                    Progress::Done(r) => break r,
                    Progress::Request(q) => {
                        let values = if q.kind == 0 {
                            vec![if q.context == 1 { 0.6 } else { -0.5 }]
                        } else {
                            vec![first_logit, 0., 0., 0., 0.]
                        };
                        reply = Some(Reply { values, version: 1 });
                    }
                }
            }
        };
        let r = execute(&mut env, false, false);
        let e = r.evidence.unwrap();
        assert!(e.taught && !e.proven && e.advantage > 1. && e.after > e.before);
        assert_eq!(e.paired, 16);
        assert_eq!(
            (e.tree_visits, e.tree_max_depth, e.tree_later_ply),
            (64, 2, 0)
        );
        assert_eq!(r.edges[0].command.x, Some(0.));
        assert_eq!(r.policy[e.challenger], 1.);
        let chosen = r.edges[e.challenger].command.x.unwrap() as u64;
        assert_eq!(env.1[&chosen], env.1[&0]);
        let target = &r.supervision[0].target;
        let prior = 1. / (1.4_f64.exp() + 4.);
        assert!(f64::from(target[chosen as usize]) > prior);
        for (i, &x) in target.iter().enumerate().skip(1) {
            if i != chosen as usize {
                assert!((f64::from(x) - prior).abs() < 1e-6);
            }
        }
        assert!((target.iter().sum::<f32>() - 1.).abs() < 1e-6);
        let checked = execute(&mut env, true, false);
        let e = checked.evidence.unwrap();
        assert_eq!(e.reply_pairs, 2);
        assert!(e.tree_advantage > 1. && e.reply_advantage == -2.);
        assert!(e.reply_veto && !e.taught && checked.supervision.is_empty());
        for pair in env.2.as_chunks::<2>().0 {
            assert!(pair[0].0 && !pair[1].0 && pair[0].1 == pair[1].1);
        }
        for (response, teach) in [(None, false), (Some(0.), false), (Some(-1.), true)] {
            env.4 = response;
            let strict = execute(&mut env, false, true);
            let e = strict.evidence.unwrap();
            assert!(e.tree_reversal && e.reply_attempted);
            assert_eq!(e.taught, teach);
            assert_eq!(!strict.supervision.is_empty(), teach);
        }
        let mut aliases = Ordinary(Graph::new(5), HashMap::new(), Vec::new(), true, None);
        let grouped = execute(&mut aliases, false, true);
        assert_eq!(grouped.edges.len(), 2);
        let e = grouped.evidence.as_ref().unwrap();
        assert_eq!(e.incumbent, 1);
        assert!(e.before < 0.5 && e.taught && e.preferred == e.incumbent);
        assert_eq!(aliases.1[&0], aliases.1[&1]);
        assert_eq!(aliases.1[&0].len(), 32);
        assert!(aliases.2.is_empty());
        let target = &grouped.supervision[0].target;
        assert!(target[1..].iter().all(|&p| (p - target[1]).abs() < 1e-6));
    }

    #[test]
    fn sampled_trajectory_records_its_own_path_probability_without_search_labels() {
        let mut graph = Graph::new(3);
        let mut rng = super::super::random::testing();
        let mut seen = HashSet::new();
        let logits = [2., 0., -2.];
        let prior = probabilities(&logits).unwrap();
        for _ in 0..128 {
            let mut search = Search::new(8, 16, true).sample_policy(true);
            let mut reply = None;
            loop {
                match search.advance(&mut graph, &mut rng, reply.take()).unwrap() {
                    Progress::Request(req) => {
                        reply = Some(Reply {
                            values: if req.kind == 0 {
                                vec![0.125, 0., 0., 0., 0.]
                            } else {
                                logits.to_vec()
                            },
                            version: 7,
                        })
                    }
                    Progress::Done(r) => {
                        let note = r.trajectory.unwrap();
                        let choice = r.edges[0].command.x.unwrap() as usize;
                        seen.insert(choice);
                        assert_eq!(note["choices"], json!([choice]));
                        assert_eq!(note["value"], 0.125);
                        assert_eq!(note["version"], 7);
                        assert!(
                            (note["log_probability"].as_f64().unwrap().exp()
                                - (0.75 * prior[choice] + 0.25 / 3.))
                                .abs()
                                < 1e-6
                        );
                        assert!(r.supervision.is_empty() && r.evidence.is_none());
                        break;
                    }
                }
            }
        }
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn same_player_backup_and_transposition_encode_once() {
        let mut graph = Graph::new(2);
        let result = run(&mut graph, 80, 8);
        let winning = result
            .edges
            .iter()
            .position(|e| e.command.x == Some(0.0))
            .unwrap();
        assert!(result.policy[winning] > 0.8);
        assert_eq!(result.version, 17);
        let mut graph = Graph::new(2);
        graph.diamond = true;
        let result = run(&mut graph, 120, 8);
        assert_eq!(graph.encoded[&3], 1);
        assert_eq!(result.graph_nodes, 4);
        assert!(result.transpositions > 0);
    }

    #[test]
    fn paired_policy_rollouts_score_complete_replies_and_skip_forced_encodes() {
        struct Turns(Graph, [Vec<u32>; 2]);
        impl Environment for Turns {
            fn info(&self, id: u64) -> Result<Info, String> {
                let mut info = self.0.info(id)?;
                info.ply += ((id % 100) / 2) as f64;
                info.actor = if info.ply == 2. { 2 } else { 1 };
                Ok(info)
            }
            fn encode(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String> {
                Ok((self.info(id)?, self.0.encode(id)?.1))
            }
            fn decode(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
                if id != 0 && prefix == 0 {
                    return Ok(Graph::front(vec![1]));
                }
                self.0.decode(id, prefix)
            }
            fn sample(&mut self, id: u64, cmd: &Command, seed: u32) -> Result<Info, String> {
                let next = if id == 0 {
                    (cmd.x.unwrap() as u64 + 1) * 100 + 1
                } else {
                    id + 1
                };
                self.1[(next / 100 - 1) as usize].push(seed);
                self.info(next)
            }
            fn discard_sample(&mut self, _: u64) {}
        }
        for (depth, screen) in [(3, 0.), (4, 0.), (4, 0.05)] {
            let mut env = Turns(Graph::new(2), Default::default());
            let mut rng = super::super::random::testing();
            let mut search = Search::new(8, depth, false)
                .compare_root(true)
                .turn_pairs(2)
                .screen(screen, 4);
            let mut reply = None;
            let mut leaf_reads = 0;
            let result = loop {
                match search.advance(&mut env, &mut rng, reply).unwrap() {
                    Progress::Done(r) => break r,
                    Progress::Request(q) => {
                        let values = match q.kind {
                            0 => {
                                assert_eq!(q.context, 0);
                                vec![0.; 5]
                            }
                            1 => vec![1., 0.],
                            2 if q.context % 100 == 1 => {
                                assert!(screen > 0.);
                                vec![if q.context > 200 { 0.25 } else { -0.25 }]
                            }
                            2 => {
                                assert_eq!(q.context % 100, 4);
                                leaf_reads += 1;
                                vec![if q.context > 200 { 0.5 } else { -0.5 }]
                            }
                            _ => unreachable!(),
                        };
                        reply = Some(Reply { values, version: 1 });
                    }
                }
            };
            let e = result.evidence.unwrap();
            assert_eq!(e.screen_candidates, if screen > 0. { 2 } else { 0 });
            assert_eq!(e.tree_depth_sum, 4 * depth);
            assert_eq!(e.tree_later_ply, 4);
            assert_eq!(env.1[0], env.1[1]);
            assert_eq!(e.taught, depth == 4);
            assert_eq!(result.supervision.is_empty(), depth == 3);
            if depth == 4 {
                assert_eq!((e.tree_after_reply, e.reply_pairs, leaf_reads), (4, 2, 2));
                assert_eq!(e.preferred, e.challenger);
            } else {
                assert_eq!((e.tree_after_reply, e.reply_pairs, leaf_reads), (0, 0, 0));
            }
        }
    }

    #[test]
    fn progressive_widening_reaches_more_than_32_actions() {
        let mut graph = Graph::new(64);
        let result = run(&mut graph, 1100, 8);
        assert_eq!(result.edges.len(), 64);
        assert_eq!(graph.encoded, HashMap::from([(0, 1)]));
        assert_eq!(graph.discarded, 1100);
        let mut cached = Graph::new(64);
        cached.deterministic = true;
        let same = run(&mut cached, 1100, 8);
        assert_eq!(cached.discarded, 64);
        assert_eq!(same.policy, result.policy);
        assert!(
            same.edges
                .iter()
                .zip(&result.edges)
                .all(|(a, b)| a.visits == b.visits && a.total == b.total)
        );
        assert!((result.edges.iter().map(|e| e.prior).sum::<f64>() - 1.0).abs() < 1e-7);
        assert_eq!(result.supervision.len(), 1);
        assert_eq!(result.supervision[0].target.len(), 64);
        assert!((result.supervision[0].weight - 1.0).abs() < 1e-7);
    }

    #[test]
    fn conditional_prefixes_do_not_consume_command_depth() {
        let mut graph = Graph::new(2);
        graph.conditional = true;
        let result = run(&mut graph, 40, 1);
        assert_eq!(result.edges.len(), 6);
        assert_eq!(result.graph_nodes, 1);
        assert!(
            result
                .edges
                .iter()
                .all(|e| (e.prior - 1.0 / 6.0).abs() < 1e-7)
        );
        assert!((result.supervision.iter().map(|s| s.weight).sum::<f64>() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn lazy_leaf_requests_preserve_fixed_scores_visits_and_rng() {
        for depth in [1, 4] {
            let run = |lazy| {
                let mut graph = Graph::new(2);
                let mut rng = super::super::random::testing();
                let mut search = Search::new(48, depth, false).leaf_values(lazy);
                let mut reply = None;
                let mut requests = [0; 3];
                loop {
                    match search.advance(&mut graph, &mut rng, reply).unwrap() {
                        Progress::Done(r) => {
                            let edges: Vec<_> = r
                                .edges
                                .into_iter()
                                .map(|e| (e.command.x, e.prior, e.visits, e.total))
                                .collect();
                            break ((edges, r.policy, rng.snapshot()), requests);
                        }
                        Progress::Request(q) => {
                            requests[q.kind as usize] += 1;
                            let values = if q.kind == 1 {
                                vec![0.25, -0.25]
                            } else {
                                vec![q.context as f32 / 8.]
                            };
                            reply = Some(Reply { values, version: 9 });
                        }
                    }
                }
            };
            let (old, full) = run(false);
            let (new, deferred) = run(true);
            assert_eq!(old, new);
            assert!(deferred[2] > 0);
            if depth == 1 {
                assert!(deferred[0] < full[0]);
            }
        }
    }

    #[test]
    fn unique_command_cycle_and_depth_boundaries() {
        let mut graph = Graph::new(1);
        let mut rng = super::super::random::testing();
        let initial = rng.snapshot();
        let mut search = Search::new(64, 16, true);
        let Progress::Done(result) = search.advance(&mut graph, &mut rng, None).unwrap() else {
            panic!("唯一命令不应请求神经网络");
        };
        assert_eq!(initial, rng.snapshot());
        assert_eq!(result.graph_nodes, 0);
        let mut graph = Graph::new(2);
        graph.cycle = true;
        let result = run(&mut graph, 20, 8);
        assert_eq!(result.transpositions, 20);
        assert_eq!(graph.discarded, 0);
        assert_eq!(result.graph_nodes, 1);
        assert_eq!(result.edges.iter().map(|e| e.visits).sum::<u64>(), 20);
        assert!((result.edges.iter().map(|e| e.total).sum::<f64>() - 5.0).abs() < 1e-8);
        let mut graph = Graph::new(2);
        graph.chain = true;
        let result = run(&mut graph, 40, 2);
        assert_eq!(graph.maximum_position, 2);
        assert_eq!(result.graph_nodes, 3);
    }
}
impl Environment for Host {
    fn sample_edge(
        &mut self,
        id: u64,
        command: &Command,
        seed: u32,
    ) -> Result<(Info, bool), String> {
        self.search_transition(id, command, seed)
    }
    fn response_boundary(
        &mut self,
        command: &Command,
        actor: usize,
        seed: u32,
        board_only: bool,
    ) -> Result<Option<Boundary>, String> {
        self.reply_boundary(command, actor, seed, board_only)
    }
    fn proven_root_win(&self, command: &Command, actor: usize) -> Result<bool, String> {
        self.certain_root_win(command, actor)
    }
    fn info(&self, id: u64) -> Result<Info, String> {
        self.info_typed(id)
    }
    fn encode(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String> {
        self.encode_typed(id, id == 0)
    }
    fn leaf_bundle(&mut self, id: u64, board_only: bool) -> Result<Arc<Bundle>, String> {
        if board_only {
            self.board_bundle(id)
        } else {
            Ok(self.encode(id)?.1)
        }
    }
    fn decode(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
        self.decode_typed(id, prefix)
    }
    fn sample(&mut self, id: u64, command: &Command, seed: u32) -> Result<Info, String> {
        self.sample(id, command, seed)
    }
    fn discard_sample(&mut self, id: u64) {
        self.discard_sample(id);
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

pub struct EdgeResult {
    pub command: Command,
    pub prior: f64,
    pub visits: u64,
    pub total: f64,
}
#[derive(Clone)]
pub struct Supervision {
    pub options: Arc<Options>,
    pub target: Arc<[f32]>,
    pub weight: f64,
}
pub struct SearchResult {
    pub trajectory: Option<serde_json::Value>,
    pub info: Info,
    pub bundle: Option<Arc<Bundle>>,
    pub edges: Vec<EdgeResult>,
    pub policy: Vec<f32>,
    pub supervision: Vec<Supervision>,
    pub version: i64,
    pub graph_nodes: usize,
    pub transpositions: usize,
    pub evidence: Option<Evidence>,
}

struct Prefix {
    next: Vec<usize>,
    options: Option<Arc<Options>>,
    prior: Vec<f64>,
    proposal: Option<Vec<f64>>,
    remaining: Vec<f64>,
}
struct Edge {
    child: Option<Child>,
    command: Command,
    prior: f64,
    visits: u64,
    total: f64,
    paths: Vec<(f64, Vec<(usize, usize)>)>,
}
enum Child {
    Node(usize),
    Terminal(Info),
}
struct Node {
    info: Info,
    value: f64,
    version: i64,
    prefixes: IndexMap<usize, Prefix>,
    edges: Vec<Edge>,
    by_command: HashMap<String, usize>,
    visits: u64,
    available: f64,
    context_ready: bool,
}
impl Node {
    fn new(info: Info) -> Self {
        Self {
            info,
            value: 0.0,
            version: -1,
            prefixes: IndexMap::new(),
            edges: vec![],
            by_command: HashMap::new(),
            visits: 0,
            available: 1.0,
            context_ready: false,
        }
    }
    fn request(
        &self,
        kind: u32,
        bundle: Option<Arc<Bundle>>,
        options: Arc<Options>,
        option_count: usize,
    ) -> Request {
        Request {
            option_count,
            kind,
            context: self.info.id,
            key: self.info.key.clone(),
            bundle,
            options,
        }
    }
    fn select(&self) -> Result<usize, String> {
        let mut best = None;
        let scale = (1.0 + self.visits as f64).sqrt();
        for (index, edge) in self.edges.iter().enumerate() {
            let score = edge.total / edge.visits.max(1) as f64
                + 1.5 * edge.prior * scale / (1.0 + edge.visits as f64);
            // 与 Python max 一致，平手保留第一个已插入的边。
            if best.is_none_or(|(_, previous)| score > previous) {
                best = Some((index, score));
            }
        }
        best.map(|(index, _)| index)
            .ok_or_else(|| "非终局没有合法完整命令".into())
    }
}

struct Expansion {
    node: usize,
    prefix: usize,
    trace: Vec<(usize, usize)>,
    logp: f64,
}
enum Pending {
    Screen {
        sign: f64,
    },
    Boundary {
        index: usize,
        sign: f64,
    },
    Encode {
        node: usize,
        backup: bool,
    },
    Decode {
        node: usize,
        prefix: usize,
        next: Vec<usize>,
        options: Option<Arc<Options>>,
    },
}

pub struct Search {
    simulations: usize,
    depth: usize,
    noise: bool,
    started: bool,
    nodes: Vec<Node>,
    root_bundle: Option<Arc<Bundle>>,
    graph: HashMap<Arc<StateKey>, usize>,
    completed: usize,
    current: Option<usize>,
    level: usize,
    path: Vec<(usize, usize)>,
    seen: HashSet<usize>,
    expansion: Option<Expansion>,
    pending: Option<Pending>,
    transpositions: usize,
    finished: bool,
    comparison: Option<Comparison>,
    check_reply: bool,
    confirm_reversals: bool,
    lazy_value: bool,
    turn_search: bool,
    sample_policy: bool,
    turn_screen: f64,
    turn_candidates: usize,
    prefix_pair_fraction: f64,
}

// NumPy 对连续浮点数组使用八路分组的成对求和；保留原精度与分组顺序。
macro_rules! numpy_sum {
    ($name:ident, $ty:ty) => {
        pub fn $name(values: &[$ty]) -> $ty {
            let n = values.len();
            if n < 8 {
                return values.iter().copied().fold(-0.0, |a, b| a + b);
            }
            if n <= 128 {
                let mut parts: [$ty; 8] = values[..8].try_into().unwrap();
                let end = n - n % 8;
                for block in (8..end).step_by(8) {
                    for i in 0..8 {
                        parts[i] += values[block + i];
                    }
                }
                let mut total = ((parts[0] + parts[1]) + (parts[2] + parts[3]))
                    + ((parts[4] + parts[5]) + (parts[6] + parts[7]));
                for value in &values[end..] {
                    total += *value;
                }
                return total;
            }
            let middle = (n / 2) - (n / 2) % 8;
            $name(&values[..middle]) + $name(&values[middle..])
        }
    };
}
numpy_sum!(sum_f32, f32);
numpy_sum!(sum_f64, f64);

fn probabilities(logits: &[f32]) -> Result<Vec<f64>, String> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("条件策略的神经输出无效".into());
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // NumPy 的 SIMD exp 与系统 expf 可差一个最低位，足以改变 PUCT 近平手顺序。
    let values: Vec<f32> = logits
        .iter()
        .map(|v| super::random::exp_shifted(v - maximum))
        .collect();
    let total = sum_f32(&values);
    Ok(values.into_iter().map(|v| (v / total) as f64).collect())
}

impl Search {
    pub fn new(simulations: usize, depth: usize, noise: bool) -> Self {
        Self {
            simulations,
            depth,
            noise,
            started: false,
            nodes: vec![],
            root_bundle: None,
            graph: HashMap::new(),
            completed: 0,
            current: None,
            level: 0,
            path: vec![],
            seen: HashSet::new(),
            expansion: None,
            pending: None,
            transpositions: 0,
            finished: false,
            comparison: None,
            check_reply: false,
            confirm_reversals: false,
            lazy_value: false,
            turn_search: false,
            sample_policy: false,
            turn_screen: 0.,
            turn_candidates: 4,
            prefix_pair_fraction: 0.,
        }
    }

    pub fn compare_root(mut self, enabled: bool) -> Self {
        self.comparison = (enabled && self.simulations >= 8).then(Comparison::default);
        self
    }

    pub fn check_reply(mut self, enabled: bool) -> Self {
        self.check_reply = enabled;
        self
    }

    pub fn leaf_values(mut self, enabled: bool) -> Self {
        self.lazy_value = enabled;
        self
    }

    pub fn sample_policy(mut self, enabled: bool) -> Self {
        self.sample_policy = enabled;
        if enabled {
            self.simulations = 0;
            self.noise = false;
            self.comparison = None;
        }
        self
    }

    pub fn turn_pairs(mut self, pairs: usize) -> Self {
        if pairs >= 2
            && let Some(c) = &mut self.comparison
        {
            self.turn_search = true;
            c.turn_pairs = pairs;
            self.simulations = 2 * pairs;
        }
        self
    }

    pub fn screen(mut self, threshold: f64, candidates: usize) -> Self {
        if self.turn_search {
            self.turn_screen = threshold;
            self.turn_candidates = candidates;
        }
        self
    }

    pub fn prefix_pairs(mut self, fraction: f64) -> Self {
        self.prefix_pair_fraction = fraction;
        self
    }

    pub fn confirm_reversals(mut self, enabled: bool) -> Self {
        self.confirm_reversals = enabled;
        self
    }

    pub fn propose(&mut self, path: Vec<(usize, usize)>) {
        if let Some(c) = &mut self.comparison {
            c.guide = Some(path);
        }
    }

    fn backup(&mut self, mut actor: usize, mut value: f64, leaf_ply: f64, terminal: bool) {
        for &(node, edge) in self.path.iter().rev() {
            let parent = &mut self.nodes[node];
            if parent.info.actor != actor {
                value = -value;
            }
            actor = parent.info.actor;
            parent.edges[edge].visits += 1;
            parent.edges[edge].total += value;
            parent.visits += 1;
        }
        if let (Some(c), Some(&(_, edge))) = (&mut self.comparison, self.path.first()) {
            // 用单方回合号衡量是否看到对手的回合；同一回合里的反应也会切换操作者。
            c.observe(
                edge,
                value,
                self.path.len(),
                leaf_ply - self.nodes[0].info.ply,
                terminal,
            );
        }
        self.completed += 1;
        self.current = None;
    }

    fn add_prefix(
        &mut self,
        node: usize,
        prefix: usize,
        next: Vec<usize>,
        options: Option<Arc<Options>>,
        logits: Option<&[f32]>,
        rng: &mut Random,
    ) -> Result<(), String> {
        let mut prior = if let Some(logits) = logits {
            if logits.len() != next.len() {
                return Err("条件策略输出数量不符".into());
            }
            probabilities(logits)?
        } else {
            vec![1.0]
        };
        if self.sample_policy {
            let n = prior.len() as f64;
            for p in &mut prior {
                *p = (1. - TRAJECTORY_UNIFORM) * *p + TRAJECTORY_UNIFORM / n;
            }
        }
        let comparison = self.comparison.is_some() && node == 0;
        if self.noise && !comparison && node == 0 && prefix == 0 && prior.len() > 1 {
            for (probability, noise) in prior.iter_mut().zip(rng.dirichlet(next.len())) {
                *probability = 0.75 * *probability + 0.25 * noise;
            }
        }
        let length = prior.len();
        let proposal = comparison.then(|| {
            prior
                .iter()
                .map(|p| 0.75 * p + 0.25 / length as f64)
                .collect()
        });
        self.nodes[node].prefixes.insert(
            prefix,
            Prefix {
                next,
                options,
                prior,
                proposal,
                remaining: vec![1.0; length],
            },
        );
        Ok(())
    }

    fn finish(&mut self) -> Result<SearchResult, String> {
        self.finished = true;
        let root = &self.nodes[0];
        let total: u64 = root.edges.iter().map(|edge| edge.visits).sum();
        let evidence = self
            .comparison
            .as_ref()
            .map(|c| c.evidence(root, self.confirm_reversals));
        let policy = if let Some(note) = &evidence {
            let mut p = vec![0.; root.edges.len()];
            if self.noise && !note.taught && note.challenger != note.incumbent {
                p[note.incumbent] = 0.5;
                p[note.challenger] = 0.5;
            } else {
                p[note.preferred] = 1.;
            }
            p
        } else if self.simulations == 0 {
            vec![1.0]
        } else {
            if total == 0 {
                return Err("搜索没有产生访问量".into());
            }
            root.edges
                .iter()
                .map(|edge| (edge.visits as f64 / total as f64) as f32)
                .collect()
        };
        let trajectory = self.sample_policy.then(|| {
            let path = &root.edges[0].paths[0].1;
            let log_probability: f64 = path
                .iter()
                .map(|(prefix, i)| root.prefixes[prefix].prior[*i].ln())
                .sum();
            serde_json::json!({
                "choices": path.iter().map(|(_,i)| i).collect::<Vec<_>>(),
                "log_probability": log_probability,
                "value": root.value,
                "mix": TRAJECTORY_UNIFORM,
                "actor": root.info.actor,
                "version": root.version,
            })
        });
        let supervision = if self.sample_policy {
            vec![]
        } else if let Some(note) = evidence.as_ref().filter(|n| !n.proven) {
            comparison::targets(root, note)
        } else {
            let mut targets: IndexMap<usize, Vec<f64>> = IndexMap::new();
            for (edge, &mass) in root.edges.iter().zip(&policy) {
                for (probability, path) in &edge.paths {
                    for &(prefix, choice) in path {
                        let branch = &root.prefixes[&prefix];
                        if branch.prior.len() == 1 {
                            continue;
                        }
                        let target = targets
                            .entry(prefix)
                            .or_insert_with(|| vec![0.0; branch.prior.len()]);
                        target[choice] += mass as f64 * probability / edge.prior;
                    }
                }
            }
            targets
                .into_iter()
                .filter_map(|(prefix, target)| {
                    let total = sum_f64(&target);
                    (total > 0.0).then(|| Supervision {
                        options: root.prefixes[&prefix].options.as_ref().unwrap().clone(),
                        target: target
                            .into_iter()
                            .map(|v| (v / total) as f32)
                            .collect::<Vec<_>>()
                            .into(),
                        weight: total,
                    })
                })
                .collect()
        };
        Ok(SearchResult {
            trajectory,
            info: root.info.clone(),
            bundle: self.root_bundle.take(),
            edges: root
                .edges
                .iter()
                .map(|e| EdgeResult {
                    command: e.command.clone(),
                    prior: e.prior,
                    visits: e.visits,
                    total: e.total,
                })
                .collect(),
            policy,
            supervision,
            version: root.version,
            graph_nodes: self.nodes.len(),
            transpositions: self.transpositions,
            evidence,
        })
    }

    pub fn advance<E: Environment>(
        &mut self,
        environment: &mut E,
        rng: &mut Random,
        answer: Option<Reply>,
    ) -> Result<Progress, String> {
        let _scope = timing::scope(Phase::Search);
        if self.finished {
            return Err("搜索已经完成".into());
        }
        if let Some(pending) = self.pending.take() {
            let answer = answer.ok_or("缺少神经响应")?;
            match pending {
                Pending::Screen { sign } => {
                    let value = *answer.values.first().ok_or("缺少候选首步估值")? as f64;
                    self.comparison.as_mut().unwrap().screen.push(sign * value);
                }
                Pending::Boundary { index, sign } => {
                    let value = *answer.values.first().ok_or("空回应边界估值")? as f64;
                    self.comparison
                        .as_mut()
                        .unwrap()
                        .record_reply(index, value * sign);
                }
                Pending::Encode { node, backup } => {
                    let value = *answer.values.first().ok_or("空价值响应")? as f64;
                    // 延迟展开只补策略上下文，保留首次回传时同一叶子的实际读数。
                    if self.nodes[node].version < 0 {
                        self.nodes[node].value = value;
                        self.nodes[node].version = answer.version;
                    }
                    if backup {
                        let child = &self.nodes[node];
                        self.backup(child.info.actor, child.value, child.info.ply, false);
                    }
                }
                Pending::Decode {
                    node,
                    prefix,
                    next,
                    options,
                } => {
                    self.add_prefix(node, prefix, next, options, Some(&answer.values), rng)?;
                }
            }
        } else if answer.is_some() {
            return Err("没有等待中的神经请求".into());
        }

        if !self.started {
            self.started = true;
            let mut prefix = 0;
            loop {
                let front = environment.decode(0, prefix)?;
                if let Some(command) = front.command {
                    self.finished = true;
                    return Ok(Progress::Done(Box::new(SearchResult {
                        trajectory: None,
                        info: environment.info(0)?,
                        bundle: None,
                        edges: vec![EdgeResult {
                            command,
                            prior: 1.0,
                            visits: 0,
                            total: 0.0,
                        }],
                        policy: vec![1.0],
                        supervision: vec![],
                        version: -1,
                        graph_nodes: 0,
                        transpositions: 0,
                        evidence: None,
                    })));
                }
                if front.next.len() != 1 {
                    break;
                }
                prefix = front.next[0];
            }
            let (info, bundle) = environment.encode(0)?;
            self.graph.insert(info.key.clone(), 0);
            self.nodes.push(Node::new(info));
            self.nodes[0].context_ready = true;
            self.root_bundle = Some(bundle.clone());
            self.pending = Some(Pending::Encode {
                node: 0,
                backup: false,
            });
            return Ok(Progress::Request(self.nodes[0].request(
                0,
                Some(bundle),
                Arc::default(),
                0,
            )));
        }

        loop {
            if self.completed == 2
                && self.comparison.as_ref().is_some_and(|c| {
                    (self.turn_screen > 0. || c.prefix_pair.is_some())
                        && c.first_pair_inconclusive()
                })
            {
                return Ok(Progress::Done(Box::new(self.finish()?)));
            }
            if (self.simulations > 0 && self.completed == self.simulations)
                || self.comparison.as_ref().is_some_and(|c| c.proven.is_some())
            {
                if let Some(c) = &mut self.comparison
                    && c.proven.is_none()
                    && !self.turn_search
                    && (self.check_reply
                        || (self.confirm_reversals && c.needs_confirmation(&self.nodes[0])))
                    && let Some((i, edge, seed)) = c.next_reply(rng)
                {
                    let actor = self.nodes[0].info.actor;
                    match environment.response_boundary(
                        &self.nodes[0].edges[edge].command,
                        actor,
                        seed,
                        self.lazy_value,
                    )? {
                        None => (),
                        Some(Boundary::Terminal(v)) => c.record_reply(i, v),
                        Some(Boundary::Position(info, bundle)) => {
                            self.pending = Some(Pending::Boundary {
                                index: i,
                                sign: if info.actor == actor { 1. } else { -1. },
                            });
                            return Ok(Progress::Request(Request {
                                option_count: 0,
                                kind: if self.lazy_value { 2 } else { 0 },
                                context: info.id,
                                key: info.key,
                                bundle: Some(bundle),
                                options: Arc::default(),
                            }));
                        }
                    }
                    continue;
                }
                return Ok(Progress::Done(Box::new(self.finish()?)));
            }
            if self.current.is_none() {
                self.current = Some(0);
                self.level = 0;
                self.path.clear();
                self.seen.clear();
                self.seen.insert(0);
            }
            let node = self.current.unwrap();
            let after_reply = self.nodes[node].info.ply >= self.nodes[0].info.ply + 2.;
            if self.simulations > 0 && (self.level >= self.depth || self.turn_search && after_reply)
            {
                if self.turn_search && after_reply && self.nodes[node].version < 0 {
                    let bundle =
                        environment.leaf_bundle(self.nodes[node].info.id, self.lazy_value)?;
                    self.pending = Some(Pending::Encode { node, backup: true });
                    return Ok(Progress::Request(self.nodes[node].request(
                        2,
                        Some(bundle),
                        Arc::default(),
                        0,
                    )));
                }
                self.backup(
                    self.nodes[node].info.actor,
                    self.nodes[node].value,
                    self.nodes[node].info.ply,
                    false,
                );
                continue;
            }
            if self.expansion.is_none() {
                let limit = if self.turn_screen > 0. && node == 0 {
                    self.turn_candidates
                } else if self.turn_search {
                    if node == 0 { 2 } else { 1 }
                } else if node == 0 && self.comparison.is_some() {
                    (self.simulations.isqrt() / 2).clamp(4, 16)
                } else {
                    (2.0 * (self.nodes[node].visits as f64 + 1.0).sqrt()).ceil() as usize
                };
                let proposals_left = node != 0
                    || self
                        .comparison
                        .as_ref()
                        .is_none_or(|c| c.proposed_paths < 4 * limit);
                if proposals_left
                    && self.nodes[node].available > 0.0
                    && self.nodes[node].edges.len() < limit.max(1)
                {
                    self.expansion = Some(Expansion {
                        node,
                        prefix: 0,
                        trace: vec![],
                        logp: 0.0,
                    });
                }
            }
            let mut chosen = None;
            while let Some(mut expansion) = self.expansion.take() {
                let node = expansion.node;
                let prefix = expansion.prefix;
                if !self.nodes[node].prefixes.contains_key(&prefix) {
                    let front = environment.decode(self.nodes[node].info.id, prefix)?;
                    if let Some(command) = front.command {
                        let parent = &mut self.nodes[node];
                        let mut available = 0.0;
                        for &(p, choice) in expansion.trace.iter().rev() {
                            let branch = parent.prefixes.get_mut(&p).unwrap();
                            branch.remaining[choice] = available;
                            available = branch
                                .proposal
                                .as_ref()
                                .unwrap_or(&branch.prior)
                                .iter()
                                .zip(&branch.remaining)
                                .map(|(p, r)| p * r)
                                .sum();
                        }
                        parent.available = available;
                        let prior = if node == 0 && self.comparison.is_some() {
                            expansion.logp.exp().max(f64::MIN_POSITIVE)
                        } else {
                            expansion.logp.exp()
                        };
                        let key = serde_json::to_string(&command).map_err(|e| e.to_string())?;
                        let index = if let Some(&index) = parent.by_command.get(&key) {
                            parent.edges[index].prior += prior;
                            parent.edges[index].paths.push((prior, expansion.trace));
                            index
                        } else {
                            let index = parent.edges.len();
                            parent.by_command.insert(key, index);
                            parent.edges.push(Edge {
                                child: None,
                                command,
                                prior,
                                visits: 0,
                                total: 0.0,
                                paths: vec![(prior, expansion.trace)],
                            });
                            index
                        };
                        chosen = Some(index);
                        break;
                    }
                    if front.next.is_empty() {
                        return Err("合法解码前缀没有后继".into());
                    }
                    if front.next.len() > 1 {
                        if !self.nodes[node].context_ready {
                            let bundle = environment.encode(self.nodes[node].info.id)?.1;
                            self.nodes[node].context_ready = true;
                            self.pending = Some(Pending::Encode {
                                node,
                                backup: false,
                            });
                            self.expansion = Some(expansion);
                            return Ok(Progress::Request(self.nodes[node].request(
                                0,
                                Some(bundle),
                                Arc::default(),
                                0,
                            )));
                        }
                        // 只有根节点的多选特征会写入监督样本。
                        let options = (node == 0).then(|| front.options.clone());
                        let request =
                            self.nodes[node].request(1, None, front.options, front.next.len());
                        self.pending = Some(Pending::Decode {
                            node,
                            prefix,
                            next: front.next,
                            options,
                        });
                        self.expansion = Some(expansion);
                        return Ok(Progress::Request(request));
                    }
                    self.add_prefix(node, prefix, front.next, None, None, rng)?;
                }
                let branch = &self.nodes[node].prefixes[&prefix];
                let mut weights: Vec<_> = branch
                    .proposal
                    .as_ref()
                    .unwrap_or(&branch.prior)
                    .iter()
                    .zip(&branch.remaining)
                    .map(|(p, r)| p * r)
                    .collect();
                let total = sum_f64(&weights);
                if total <= 0.0 {
                    break;
                }
                for value in &mut weights {
                    *value /= total;
                }
                let guide = self
                    .comparison
                    .as_ref()
                    .and_then(|c| c.guide.as_ref())
                    .filter(|p| {
                        node == 0
                            && self.nodes[0].edges.len() == 1
                            && self.nodes[0].edges[0].paths[0].1 != **p
                    })
                    .and_then(|p| p.get(expansion.trace.len()))
                    .filter(|(at, i)| *at == prefix && weights[*i] > 0.);
                let choice = if let Some(&(_, i)) = guide {
                    i
                } else if (node == 0 && self.comparison.is_some() && self.nodes[0].edges.is_empty())
                    || (node != 0 && self.turn_search)
                    || (node == 0
                        && self
                            .comparison
                            .as_ref()
                            .is_some_and(|c| c.prefix_pair.is_some()))
                {
                    (0..branch.prior.len())
                        .filter(|&i| weights[i] > 0.)
                        .reduce(|a, b| {
                            if branch.prior[b] > branch.prior[a] {
                                b
                            } else {
                                a
                            }
                        })
                        .unwrap()
                } else {
                    rng.choice(&weights)?
                };
                expansion.logp += branch.prior[choice].max(1e-300).ln();
                expansion.trace.push((prefix, choice));
                expansion.prefix = branch.next[choice];
                self.expansion = Some(expansion);
            }
            // 根的候选发现不消费模拟。别名不会挤占某个命令的筛选次数或错开决赛种子。
            if node == 0
                && chosen.is_some()
                && let Some(c) = &mut self.comparison
            {
                c.proposed_paths += 1;
                if self.turn_search
                    && c.proposed_paths == 1
                    && self.prefix_pair_fraction > 0.
                    && rng.random() < self.prefix_pair_fraction
                    && c.propose_sibling(&self.nodes[0], rng)?
                {
                    self.turn_screen = 0.;
                }
                continue;
            }
            if node == 0 && self.turn_screen > 0. {
                let c = self.comparison.as_mut().unwrap();
                let k = c.screen.len();
                let root = &self.nodes[0];
                c.incumbent(root);
                if k < root.edges.len() {
                    // 同一首步情景仅作提名，最终教回只用另外抽取的完整双方回应。
                    let seed = *c.screen_seed.get_or_insert_with(|| rng.simulation_seed());
                    let actor = root.info.actor;
                    let cmd = &root.edges[k].command;
                    let result = environment.sample(0, cmd, seed)?;
                    if let Some(winner) = &result.winner {
                        environment.discard_sample(result.id);
                        let win = winner.as_u64() == Some(actor as u64);
                        c.saw_root_terminal = true;
                        if win && environment.proven_root_win(cmd, actor)? {
                            c.proven = Some(k);
                        }
                        c.screen.push(if win {
                            1.
                        } else if winner == "draw" {
                            0.
                        } else {
                            -1.
                        });
                    } else {
                        let bundle = environment.leaf_bundle(result.id, self.lazy_value)?;
                        environment.discard_sample(result.id);
                        self.pending = Some(Pending::Screen {
                            sign: if actor == result.actor { 1. } else { -1. },
                        });
                        return Ok(Progress::Request(Request {
                            option_count: 0,
                            kind: 2,
                            context: result.id,
                            key: result.key,
                            bundle: Some(bundle),
                            options: Arc::default(),
                        }));
                    }
                    continue;
                }
            }
            let edge = if let Some(edge) = chosen {
                edge
            } else if node == 0
                && let Some(c) = &mut self.comparison
            {
                c.select(&self.nodes[0], self.simulations)
            } else {
                self.nodes[node].select()?
            };
            if self.turn_screen > 0.
                && node == 0
                && self.completed == 0
                && self.comparison.as_ref().unwrap().quiet(self.turn_screen)
                && rng.random() >= 0.125
            {
                return Ok(Progress::Done(Box::new(self.finish()?)));
            }
            if self.simulations == 0 {
                return Ok(Progress::Done(Box::new(self.finish()?)));
            }
            let seed = if self.turn_search {
                // 两臂在各自回合的第 n 条命令共享规则抽样；己方步数不同不会错开对手的随机流。
                let ply = self.nodes[node].info.ply;
                let side = usize::from(ply > self.nodes[0].info.ply);
                let ordinal = self
                    .path
                    .iter()
                    .rev()
                    .take_while(|(i, _)| self.nodes[*i].info.ply == ply)
                    .count();
                let slot = (self.completed / 2 * 2 + side) * self.depth + ordinal;
                self.comparison.as_mut().unwrap().seed(slot, rng)
            } else if node == 0
                && let Some(c) = &mut self.comparison
            {
                c.seed(self.nodes[node].edges[edge].visits as usize, rng)
            } else {
                rng.simulation_seed()
            };
            self.path.push((node, edge));
            // 即使命中缓存也先消耗本次模拟种子，保证旧搜索和恢复后的随机流逐步对应。
            let result = match &self.nodes[node].edges[edge].child {
                Some(Child::Node(child)) => {
                    self.follow(*child);
                    continue;
                }
                Some(Child::Terminal(info)) => info.clone(),
                None => {
                    let (result, deterministic) = environment.sample_edge(
                        self.nodes[node].info.id,
                        &self.nodes[node].edges[edge].command,
                        seed,
                    )?;
                    if result.winner.is_some() {
                        environment.discard_sample(result.id);
                        if deterministic {
                            self.nodes[node].edges[edge].child =
                                Some(Child::Terminal(result.clone()));
                        }
                    } else if deterministic {
                        let child = self
                            .graph
                            .get(&result.key)
                            .copied()
                            .unwrap_or(self.nodes.len());
                        self.nodes[node].edges[edge].child = Some(Child::Node(child));
                    }
                    result
                }
            };
            if let Some(winner) = &result.winner {
                if node == 0
                    && let Some(c) = &mut self.comparison
                {
                    c.saw_root_terminal = true;
                }
                if node == 0
                    && let Some(c) = &mut self.comparison
                    && winner.as_u64() == Some(self.nodes[0].info.actor as u64)
                    && !c.checked.contains(&edge)
                {
                    c.checked.push(edge);
                    if environment.proven_root_win(
                        &self.nodes[0].edges[edge].command,
                        self.nodes[0].info.actor,
                    )? {
                        c.proven = Some(edge);
                    }
                }
                let value = if winner == "draw" {
                    0.0
                } else if winner.as_u64() == Some(result.actor as u64) {
                    1.0
                } else {
                    -1.0
                };
                self.backup(result.actor, value, result.ply, true);
                continue;
            }
            if let Some(&child) = self.graph.get(&result.key) {
                // 转置沿用图里已有的局面；本次样本从未进入图。
                if result.id != self.nodes[child].info.id {
                    environment.discard_sample(result.id);
                }
                self.follow(child);
            } else if self.turn_search {
                let child = self.nodes.len();
                self.seen.insert(child);
                self.graph.insert(result.key.clone(), child);
                self.nodes.push(Node::new(result));
                self.current = Some(child);
                self.level += 1;
            } else {
                let (info, bundle) = if self.lazy_value {
                    let bundle = environment.leaf_bundle(result.id, true)?;
                    (result, bundle)
                } else {
                    environment.encode(result.id)?
                };
                let child = self.nodes.len();
                self.graph.insert(info.key.clone(), child);
                self.nodes.push(Node::new(info));
                self.nodes[child].context_ready = !self.lazy_value;
                self.pending = Some(Pending::Encode {
                    node: child,
                    backup: true,
                });
                return Ok(Progress::Request(self.nodes[child].request(
                    if self.lazy_value { 2 } else { 0 },
                    Some(bundle),
                    Arc::default(),
                    0,
                )));
            }
        }
    }

    fn follow(&mut self, child: usize) {
        self.transpositions += 1;
        let next = &self.nodes[child];
        if !self.seen.insert(child) {
            self.backup(next.info.actor, next.value, next.info.ply, false);
        } else {
            self.current = Some(child);
            self.level += 1;
        }
    }
}
