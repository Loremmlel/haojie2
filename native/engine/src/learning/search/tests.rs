use super::*;
use crate::learning::random::testing;

struct Line {
    width: usize,
    ply_every: u64,
    cycle: bool,
    start: u64,
}
impl Environment for Line {
    fn info(&self, id: u64) -> Result<Info, String> {
        let absolute = self.start + id;
        let ply = 1 + absolute / self.ply_every;
        Ok(Info {
            id,
            ply: ply as f64,
            actor: if ply % 2 == 1 { 1 } else { 2 },
            winner: None,
            metrics: [0.; 4],
            key: StateKey::new(absolute.to_le_bytes().to_vec()),
        })
    }
    fn encode(&mut self, _: u64) -> Result<Arc<Bundle>, String> {
        Ok(Arc::new(Bundle {
            states: Arc::default(),
            records: Arc::default(),
            owners: Arc::default(),
            relations: Arc::default(),
            state_ids: Arc::default(),
            record_ids: Arc::default(),
            relation_shape: [0, 8],
        }))
    }
    fn decode(&mut self, _: u64, p: usize) -> Result<Front, String> {
        let mut c = Command::new("end");
        c.x = Some(p as f64);
        Ok(Front {
            command: (p > 0).then_some(c),
            next: if p == 0 {
                (1..=self.width).collect()
            } else {
                vec![]
            },
            options: Arc::default(),
            stage: 0,
            focus: "source",
        })
    }
    fn transition(
        &mut self,
        id: u64,
        _: &Command,
        _: u32,
    ) -> Result<(Info, TransitionOrigin), String> {
        Ok((self.info(id + 1)?, TransitionOrigin::Deterministic))
    }
    fn retain_child(&mut self, _: u64, _: &str, _: u64) {}
    fn discard_sample(&mut self, _: u64) {}
    fn repetition(&self, id: u64) -> Result<u128, String> {
        Ok(if self.cycle {
            0
        } else {
            u128::from(id + self.start)
        })
    }
}
fn run(
    env: &mut impl Environment,
    n: usize,
    past: &Tree,
    history: &Repetitions,
) -> (SearchResult, Vec<u64>) {
    let mut search = Search::new(n, 2, 1., true);
    let mut rng = testing();
    let mut reply = None;
    let mut encoded = vec![];
    loop {
        match search
            .advance(env, &mut rng, reply.take(), past, history)
            .unwrap()
        {
            Progress::Done(r) => return (*r, encoded),
            Progress::Request(r) => {
                let values = if r.kind != 1 {
                    encoded.push(r.context);
                    vec![0.75, 0., 0., 0., 0.]
                } else {
                    vec![0.; r.option_count]
                };
                reply = Some(Reply {
                    values,
                    version: 17,
                });
            }
        }
    }
}

#[test]
fn only_graph_nodes_outlive_terminal_cycle_and_transposition_samples() {
    // 3、4 两条确定边和随机边 5 汇合到同一局面；6 只由随机边可达。
    struct Samples {
        line: Line,
        live: HashMap<u64, u64>,
        retained: HashMap<(u64, String), u64>,
        next: u64,
        shared_is_cycle: bool,
    }
    impl Environment for Samples {
        fn info(&self, id: u64) -> Result<Info, String> {
            let label = self.live[&id];
            let mut info = self.line.info(label)?;
            info.id = id;
            info.winner = (label == 4).then_some(serde_json::json!(1));
            Ok(info)
        }
        fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
            self.line.encode(self.live[&id])
        }
        fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
            self.line.decode(self.live[&id], p)
        }
        fn repetition(&self, id: u64) -> Result<u128, String> {
            let label = self.live[&id];
            Ok(if label == 3 || label == 1 && self.shared_is_cycle {
                0
            } else {
                label.into()
            })
        }
        fn transition(
            &mut self,
            id: u64,
            c: &Command,
            _: u32,
        ) -> Result<(Info, TransitionOrigin), String> {
            if let Some(child) = self.retained.get(&(id, serde_json::to_string(c).unwrap())) {
                return Ok((self.info(*child)?, TransitionOrigin::Retained));
            }
            let (label, origin) = match (self.live[&id], c.x.unwrap() as u64) {
                (0, 2) => (3, TransitionOrigin::Deterministic),
                (0, 3 | 4) => (1, TransitionOrigin::Deterministic),
                (0, 5) => (1, TransitionOrigin::Stochastic),
                (0, 6) => (2, TransitionOrigin::Stochastic),
                (0, 7) => (4, TransitionOrigin::Stochastic),
                _ => (4, TransitionOrigin::Deterministic),
            };
            let child = self.next;
            self.next += 1;
            self.live.insert(child, label);
            Ok((self.info(child)?, origin))
        }
        fn retain_child(&mut self, parent: u64, command: &str, child: u64) {
            assert!(self.live.contains_key(&child));
            self.retained.insert((parent, command.to_owned()), child);
        }
        fn discard_sample(&mut self, id: u64) {
            assert_ne!(id, 0);
            assert!(!self.retained.values().any(|v| *v == id));
            assert!(self.live.remove(&id).is_some());
        }
    }
    let mut env = Samples {
        line: Line {
            width: 7,
            ply_every: 100,
            cycle: false,
            start: 0,
        },
        live: HashMap::from([(0, 0)]),
        retained: HashMap::new(),
        next: 1,
        shared_is_cycle: false,
    };
    let (r, _) = run(&mut env, 64, &Tree::default(), &Repetitions::default());
    assert_eq!(r.audit["visits"], 64);
    assert!(r.audit["cycles"].as_u64().unwrap() > 0);
    let mut labels: Vec<_> = env.live.values().copied().collect();
    labels.sort_unstable();
    assert_eq!(labels, [0, 1, 2]);
    let shared = *env.live.iter().find(|&(_, &label)| label == 1).unwrap().0;
    assert_eq!(env.retained.len(), 2);
    for choice in [3, 4] {
        let mut c = Command::new("end");
        c.x = Some(f64::from(choice));
        assert_eq!(
            env.retained[&(0, serde_json::to_string(&c).unwrap())],
            shared
        );
    }
    // 已保留的规范节点在另一条路径上命中环时，仍由原有确定边持有。
    env.shared_is_cycle = true;
    run(&mut env, 64, &Tree::default(), &Repetitions::default());
    assert_eq!(env.live[&shared], 1);
}
#[test]
fn completed_q_preserves_unseen_mass_and_skips_unchanged_ancestors() {
    let env = Line {
        width: 8,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut n = Node::new(env.info(0).unwrap(), false, &mut testing());
    n.value = Some(0.);
    n.prefixes.insert(
        0,
        Prefix {
            options: Arc::default(),
            prior: vec![0.2, 0.8],
            reach: 1.,
        },
    );
    n.prefixes.insert(
        1,
        Prefix {
            options: Arc::default(),
            prior: vec![0.2, 0.3, 0.5],
            reach: 0.2,
        },
    );
    for (i, q) in [
        (0, 0.1_f64),
        (1, ((1. - 0.2 / 0.3 * (0.4_f64.exp() - 1.)).ln()) / 4.),
    ] {
        n.edges.push(Edge {
            command: Command::new("end"),
            key: i.to_string(),
            cached: None,
            repeats: false,
            paths: vec![Branch {
                prefix: 3 + i,
                path: vec![(0, 0), (1, i)],
                prior: 0.2 * n.prefixes[&1].prior[i],
                score: 0.,
            }],
            stats: Stats {
                visits: 1,
                total: q,
                child: None,
            },
        });
    }
    let rows = n.targets();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].weight, 1.);
    let p = &rows[0].target;
    assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-6 && p[0] > 0.2 && p[1] < 0.3 && p[2] > 0.49);
}
#[test]
fn only_an_exhausted_single_command_root_skips_simulations() {
    let mut env = Line {
        width: 1,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    for budget in [16, 64] {
        let (r, encoded) = run(&mut env, budget, &Tree::default(), &Repetitions::default());
        assert_eq!(r.audit["visits"], 0);
        assert_eq!(r.audit["edges"][0]["visits"], 0);
        assert_eq!(encoded, [0]);
        assert_eq!(r.command.x, Some(1.));
        assert!(r.bundle.is_some() && r.supervision.is_empty());
    }
    env.width = 2;
    let (r, _) = run(&mut env, 1, &Tree::default(), &Repetitions::default());
    assert_eq!(r.audit["visits"], 1);
}

#[test]
fn halving_spends_exact_budget_and_prior_rounds_count() {
    for budget in 1..100 {
        let n = Halving::candidates(budget);
        let mut schedule = Halving::new(n, budget);
        let mut visits = vec![0; n];
        while let Some(i) = schedule.next(|i| i as f64) {
            visits[i] += 1
        }
        assert_eq!(visits.iter().sum::<usize>(), budget);
        assert!(visits.iter().all(|&v| v > 0));
        assert_eq!(schedule.winner(), n - 1);
        assert!(visits.windows(2).all(|p| p[0] <= p[1] || p[0] == p[1] + 1));
    }
}
#[test]
fn boundary_fuse_and_cycle_values_are_real() {
    let mut env = Line {
        width: 2,
        ply_every: 200,
        cycle: false,
        start: 0,
    };
    let (r, positions) = run(&mut env, 2, &Tree::default(), &Repetitions::default());
    assert!(positions.contains(&96));
    assert_eq!(r.audit["cutoffs"], 2);
    assert_eq!(r.audit["edges"][0]["total"], 0.75);
    env.cycle = true;
    let (r, _) = run(&mut env, 2, &Tree::default(), &Repetitions::default());
    assert_eq!(r.audit["cycles"], 2);
    assert_eq!(r.audit["edges"][0]["total"], 0.);
}
#[test]
fn reroot_retains_q_only_for_matching_deterministic_child_and_version() {
    let mut env = Line {
        width: 4,
        ply_every: 2,
        cycle: false,
        start: 0,
    };
    let mut history = Repetitions::default();
    history.push(1);
    let (r, _) = run(&mut env, 8, &Tree::default(), &history);
    assert_eq!(r.audit["visits"], 8);
    assert_eq!(r.audit["boundaries"], 8);
    assert!(
        r.audit["edges"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["repeat"] == true)
    );
    let command = serde_json::to_string(&r.command).unwrap();
    let mut past = r.tree;
    env.start = 1;
    past.descend(&command, format!("{:032x}", env.info(0).unwrap().key.short));
    let (r, _) = run(&mut env, 8, &past, &history);
    assert!(r.audit["inherited"].as_u64().unwrap() > 0);
    past.version = 9;
    let (fresh, _) = run(&mut env, 8, &past, &history);
    assert_eq!(fresh.audit["inherited"], 0);
    past.descend(&command, "新揭示".into());
    assert!(past.nodes.is_empty());
    assert_eq!(fresh.audit, run(&mut env, 8, &past, &history).0.audit);
}

#[test]
fn advantageous_root_penalizes_repeated_successor_and_fpu_uses_visited_prior() {
    let env = Line {
        width: 2,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut n = Node::new(env.info(0).unwrap(), false, &mut testing());
    n.value = Some(0.8);
    n.visits = 1;
    for (i, p) in [0.8_f64, 0.2].into_iter().enumerate() {
        n.edges.push(Edge {
            command: Command::new("end"),
            key: i.to_string(),
            paths: vec![Branch {
                prefix: i,
                path: vec![],
                prior: p,
                score: p.ln(),
            }],
            cached: None,
            repeats: i == 0,
            stats: Stats {
                visits: u64::from(i == 0),
                total: 0.1,
                child: None,
            },
        });
    }
    assert!(n.edges[0].rank(0.8, 0.) < n.edges[1].rank(0.8, 0.));
    assert!(n.edges[0].rank(-0.8, 0.) > n.edges[1].rank(-0.8, 0.));
    assert_eq!(n.select(), 1);
    n.value = Some(-0.8);
    assert_eq!(n.select(), 0);
}
