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
            reaction: false,
            ply: ply as f64,
            actor: if ply % 2 == 1 { 1 } else { 2 },
            winner: None,
            metrics: [0.; 4],
            key: StateKey::synthetic(absolute),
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
            relation_shape: [0, crate::learning::encoding::RELATION_WIDTH],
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
            options: Arc::new(Options {
                features: vec![0.; self.width * crate::learning::encoding::ACTION_FEATURES].into(),
                ids: vec![0; self.width * 22].into(),
                paths: Arc::default(),
            }),
            stage: 0,
            focus: "source",
        })
    }
    fn transition(
        &mut self,
        id: u64,
        _: &Command,
        _: &str,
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
    drive(&mut Search::new(n, 2, 1., true), env, past, history)
}

fn drive(
    search: &mut Search,
    env: &mut impl Environment,
    past: &Tree,
    history: &Repetitions,
) -> (SearchResult, Vec<u64>) {
    let mut rng = testing();
    let mut reply = None;
    let mut batch_replies: Option<Vec<Reply>> = None;
    let mut encoded = vec![];
    let make_reply = || {
        use crate::learning::policy::*;
        Reply {
            values: [0.75, 0., 0., 0.],
            cost: 1.,
            context: Context::new(
                Head::new(1, &vec![0.; WEIGHTS]).unwrap(),
                &[0.; ENTITY_WIDTH],
                &[],
            )
            .unwrap(),
        }
    };
    loop {
        let progress = if let Some(replies) = batch_replies.take() {
            search
                .advance_batch(env, &mut rng, replies, past, history)
                .unwrap()
        } else {
            search
                .advance(env, &mut rng, reply.take(), past, history)
                .unwrap()
        };
        match progress {
            Progress::Done(r) => return (*r, encoded),
            Progress::Blocked { reason, .. } => panic!("{reason}"),
            Progress::Request(r) => {
                encoded.push(r.context);
                reply = Some(make_reply());
            }
            Progress::Batch(reqs) => {
                let mut out = Vec::with_capacity(reqs.len());
                for r in reqs {
                    encoded.push(r.context);
                    out.push(make_reply());
                }
                batch_replies = Some(out);
            }
        }
    }
}

#[test]
fn leaf_temperature_preserves_the_center_and_calibrates_each_boundary_once() {
    for t in [1., 1.5, 2.] {
        let mut previous = -1.;
        for i in -100..=100 {
            let v = i as f64 / 100.;
            let value = leaf_value(v, t);
            assert!(value.is_finite() && value >= previous && value.abs() <= 1.);
            assert_eq!(value, -leaf_value(-v, t));
            if v.abs() <= 0.2 || v.abs() == 1. || t == 1. {
                assert_eq!(v, value);
            } else {
                assert!(value.abs() < v.abs());
            }
            previous = value;
        }
    }
    let mut env = Line {
        width: 2,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let (result, _) = drive(
        &mut Search::new(8, 2, 0., true).with_value_temperature(1.5),
        &mut env,
        &Tree::default(),
        &Repetitions::default(),
    );
    assert_eq!(result.audit["root_value"], 0.75);
    assert_eq!(result.audit["boundaries"], 8);
    assert!((result.root_return_sum - 8. * leaf_value(0.75, 1.5)).abs() < 1e-12);
}

#[test]
fn temperature_controls_prefix_races_at_the_root_and_internal_nodes() {
    let mut env = Line {
        width: 4,
        ply_every: 2,
        cycle: false,
        start: 0,
    };
    for temperature in [0., 1.] {
        let mut search = Search::new(16, 2, temperature, true);
        drive(
            &mut search,
            &mut env,
            &Tree::default(),
            &Repetitions::default(),
        );
        assert!(search.nodes[1].edges.len() > 1);
        for node in &search.nodes {
            let perturbed = node
                .agenda
                .iter()
                .chain(node.edges.iter().flat_map(|e| &e.paths))
                .any(|path| path.score != path.log_prior);
            assert_eq!(perturbed, temperature > 0.);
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
            key: &str,
            _: u32,
        ) -> Result<(Info, TransitionOrigin), String> {
            if let Some(child) = self.retained.get(&(id, key.to_owned())) {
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
        live: [(0, 0)].into_iter().collect(),
        retained: HashMap::default(),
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
        },
    );
    n.prefixes.insert(
        1,
        Prefix {
            options: Arc::default(),
            prior: vec![0.2, 0.3, 0.5],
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
                log_prior: (0.2 * n.prefixes[&1].prior[i]).ln(),
                score: 0.,
            }],
            stats: Stats {
                visits: 1,
                total: q,
                child: None,
            },
            horizon_q: None,
        });
    }
    let rows = n.targets(0., &Default::default());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].weight, 1.);
    let p = &rows[0].target;
    assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-6 && p[0] > 0.2 && p[1] < 0.3 && p[2] > 0.49);
    n.edges[1].stats.total = 0.;
    let rows = n.targets(0., &Default::default());
    assert_eq!(rows.len(), 2);
    assert!(rows[1].weight < rows[0].weight);
    assert!((rows[1].weight / rows[0].weight - (rows[0].target[0] as f64).sqrt()).abs() < 1e-6);
}
#[test]
fn mixed_value_weights_aliases_and_preserves_unvisited_conditional_mass() {
    let env = Line {
        width: 5,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut node = Node::new(env.info(0).unwrap(), false, &mut testing());
    node.value = Some(0.1);
    assert_eq!(node.mixed_value(), 0.1);
    let prior = [0.1_f64, 0.2, 0.2, 0.1, 0.4];
    node.prefixes.insert(
        0,
        Prefix {
            options: Arc::default(),
            prior: prior.to_vec(),
        },
    );
    // 前两个别名归入同一命令，第四项已展开但未访问，第五项还在合法域中。
    for (options, visits, total) in [(vec![0, 1], 2, 1.), (vec![2], 1, -1.), (vec![3], 0, 0.)] {
        let paths = options
            .into_iter()
            .map(|i| Branch {
                prefix: i + 1,
                path: vec![(0, i)],
                log_prior: prior[i].ln(),
                score: prior[i].ln(),
            })
            .collect();
        node.edges.push(Edge {
            command: Command::new("end"),
            key: String::new(),
            paths,
            stats: Stats {
                visits,
                total,
                child: None,
            },
            horizon_q: None,
            repeats: true,
            cached: None,
        });
        node.visits += visits;
    }
    let mixed = node.mixed_value();
    assert!((mixed + 0.05).abs() < 1e-12);
    let unvisited = &node.edges[2];
    let rank = unvisited.rank(mixed, 0., node.value.unwrap() > 0.);
    assert!((rank - (ROOT_PRIOR_SCALE * prior[3].ln() + 4. * mixed - 100.)).abs() < 1e-12);
    let w = [0.5, 0.5, -1., mixed, mixed].map(|q| (4. * q).exp());
    let normalizer: f64 = prior.iter().zip(w).map(|(p, w)| p * w).sum();
    let target = &node.targets(mixed, &Default::default())[0].target;
    for (i, p) in target.iter().enumerate() {
        assert!((f64::from(*p) - prior[i] * w[i] / normalizer).abs() < 1e-6);
    }
    for edge in &mut node.edges[..2] {
        for branch in &mut edge.paths {
            branch.log_prior = -1000.;
        }
    }
    assert_eq!(node.mixed_value(), 0.1);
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
fn ordinary_log_races_match_linear_arrivals_and_pcg_consumption() {
    let env = Line {
        width: 3,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut rng = testing();
    let mut node = Node::new(env.info(0).unwrap(), false, &mut rng);
    let mut parent = node.agenda.pop().unwrap();
    parent.log_prior = 0.125_f64.ln();
    parent.score = -2_f64.ln();
    let prior = [0.25_f64, 0.5, 0.25];
    let mut reference = rng.clone();
    let first = reference.choice(&prior).unwrap();
    node.branch(
        parent,
        vec![1, 2, 3],
        Arc::default(),
        prior.map(f64::ln).to_vec(),
        true,
        &mut rng,
    )
    .unwrap();
    for (i, branch) in node.agenda.iter().enumerate() {
        let time = if i == first {
            2.
        } else {
            2. + exponential(&mut reference) / (0.125 * prior[i])
        };
        assert!((branch.score + time.ln()).abs() < 1e-12);
    }
    let forced = node.agenda.pop().unwrap();
    let score = forced.score;
    node.branch(forced, vec![4], Arc::default(), vec![0.], true, &mut rng)
        .unwrap();
    assert_eq!(node.agenda.last().unwrap().score, score);
    assert_eq!(rng.snapshot(), reference.snapshot());
}

#[test]
fn deployment_exploration_removes_policy_time_and_prior_without_replacement() {
    // 同模式的策略钟在 10 到达，其余三个去条件后的时钟为 0.098、0.05、0.3。
    // 直接比较 t 或 p*t 会排错。另一模式即使更早到达也不得混入。
    let site = |prefix, mode, prior: f64, time: f64| Branch {
        prefix,
        path: vec![(mode, 0)],
        log_prior: prior.ln(),
        score: -time.ln(),
    };
    let mut agenda = vec![
        site(11, 1, 0.4, 10.),
        site(12, 1, 0.49, 10.2),
        site(13, 1, 0.1, 10.5),
        site(14, 1, 0.01, 40.),
        site(15, 2, 1., 1.),
    ];
    assert_eq!(deployment_sites(&agenda, 1), [Some(13), Some(11), Some(12)]);
    assert_eq!(deployment_sites(&agenda, 2), [None, Some(15), None]);
    assert_eq!(deployment_sites(&agenda, 3), [None; 3]);
    for b in &mut agenda {
        b.log_prior -= 10_000.;
        b.score -= 10_000.;
    }
    agenda.reverse();
    assert_eq!(deployment_sites(&agenda, 1), [Some(13), Some(11), Some(12)]);
}

#[test]
fn deep_prefix_races_and_conditional_targets_survive_linear_underflow() {
    assert_eq!(
        log_softmax(&[f32::MAX, f32::MAX]).unwrap(),
        vec![-std::f64::consts::LN_2; 2]
    );
    assert_eq!(log_softmax(&[0., -10_000.]).unwrap()[1], -10_000.);
    let rare = log_softmax(&[0., (1e-30_f64).ln() as f32]).unwrap();
    let env = Line {
        width: 2,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    for noise in [false, true] {
        let mut rng = testing();
        let mut node = Node::new(env.info(0).unwrap(), noise, &mut rng);
        node.value = Some(0.);
        let mut branch = node.agenda.pop().unwrap();
        for level in 1..=15 {
            node.branch(
                branch,
                vec![100 + level, level],
                Arc::default(),
                rare.clone(),
                noise,
                &mut rng,
            )
            .unwrap();
            branch = node.agenda.pop().unwrap();
            assert!(branch.score.is_finite());
            node.agenda.clear();
        }
        assert_eq!(branch.log_prior.exp(), 0.);
        assert!((branch.log_prior - 15. * rare[1]).abs() < 1e-10);
        let last = branch.prefix;
        node.branch(
            branch,
            vec![80, 81],
            Arc::default(),
            vec![0.25_f64.ln(), 0.75_f64.ln()],
            noise,
            &mut rng,
        )
        .unwrap();
        assert!(node.agenda.iter().all(|b| b.score.is_finite()));
        let path = node.agenda.remove(0);
        node.edges.push(Edge {
            command: Command::new("end"),
            key: String::new(),
            paths: vec![path],
            stats: Stats {
                visits: 1,
                total: 0.5,
                child: None,
            },
            horizon_q: None,
            repeats: false,
            cached: None,
        });
        let labels = node.targets(0., &Default::default());
        let label = labels
            .iter()
            .find(|s| Arc::ptr_eq(&s.options, &node.prefixes[&last].options))
            .unwrap();
        let mass = 0.25 * 2_f64.exp();
        assert!((f64::from(label.target[0]) - mass / (mass + 0.75)).abs() < 1e-6);
        assert!((label.target.iter().sum::<f32>() - 1.).abs() < 1e-6);
    }
}

#[test]
fn aliases_rank_by_joint_log_mass_at_zero_temperature_and_never_sort_nan_first() {
    let edge = |scores: &[(f64, f64)]| Edge {
        command: Command::new("end"),
        key: String::new(),
        stats: Stats::default(),
        horizon_q: None,
        cached: None,
        repeats: false,
        paths: scores
            .iter()
            .map(|&(log_prior, score)| Branch {
                prefix: 0,
                path: vec![],
                log_prior,
                score,
            })
            .collect(),
    };
    let alias = edge(&[(-1000., -1001.), (-1000., -1005.)]);
    assert_eq!(alias.prior(), 0.);
    assert!((alias.log_prior() - (-1000. + std::f64::consts::LN_2)).abs() < 1e-12);
    assert_eq!(
        alias.rank(0., 1., false),
        -1001. + (ROOT_PRIOR_SCALE - 1.) * alias.log_prior()
    );
    let ordinary = edge(&[(0.25_f64.ln(), -1.), (0.125_f64.ln(), -2.)]);
    assert!((ordinary.prior() - 0.375).abs() < 1e-12);
    let expected = (ROOT_PRIOR_SCALE - 0.25) * 0.375_f64.ln() - 0.25;
    assert!((ordinary.rank(0., 0.25, false) - expected).abs() < 1e-12);
    let edges = [
        edge(&[(f64::NEG_INFINITY, f64::NEG_INFINITY)]),
        edge(&[(-999.8, -998.)]),
        alias,
    ];
    for (temperature, winner) in [(0., 2), (-1., 2), (1., 1)] {
        let mut plan = Halving::new(edges.len(), 8);
        while plan
            .next(None, |i| edges[i].rank(0., temperature, false))
            .is_some()
        {}
        assert_eq!(plan.winner(), winner);
        assert!(
            edges
                .iter()
                .all(|e| !e.rank(0., temperature, false).is_nan())
        );
    }
    let unusable_noise = edge(&[(-3., f64::NEG_INFINITY)]);
    assert_eq!(unusable_noise.rank(0., 0., false), -3. * ROOT_PRIOR_SCALE);
    assert_eq!(unusable_noise.rank(0., 1., false), f64::NEG_INFINITY);
    assert_eq!(
        edge(&[(-3., f64::NAN)]).rank(0., 1., false),
        f64::NEG_INFINITY
    );
    assert_eq!(
        edge(&[(-3., -3.)]).rank(0., f64::MAX, false),
        -3. * ROOT_PRIOR_SCALE
    );
}

#[test]
fn paired_random_roots_refresh_repetition_and_only_encode_boundaries() {
    struct Forced {
        line: Line,
        seeds: Vec<u32>,
    }
    impl Environment for Forced {
        fn info(&self, id: u64) -> Result<Info, String> {
            self.line.info(id)
        }
        fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
            self.line.encode(id)
        }
        fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
            self.line.width = if id == 0 { 2 } else { 1 };
            self.line.decode(id, p)
        }
        fn transition(
            &mut self,
            id: u64,
            _: &Command,
            _: &str,
            seed: u32,
        ) -> Result<(Info, TransitionOrigin), String> {
            if id == 0 {
                self.seeds.push(seed);
                Ok((
                    self.info(if self.seeds.len() <= 2 { 1 } else { 2 })?,
                    TransitionOrigin::Stochastic,
                ))
            } else {
                Ok((self.info(id + 1)?, TransitionOrigin::Deterministic))
            }
        }
        fn retain_child(&mut self, _: u64, _: &str, _: u64) {}
        fn discard_sample(&mut self, _: u64) {}
        fn repetition(&self, id: u64) -> Result<u128, String> {
            self.line.repetition(id)
        }
    }
    let mut history = Repetitions::default();
    history.push(1);
    let mut env = Forced {
        line: Line {
            width: 2,
            ply_every: 3,
            cycle: false,
            start: 0,
        },
        seeds: vec![],
    };
    let (result, encoded) = run(&mut env, 4, &Tree::default(), &history);
    assert_eq!(encoded, [0, 6]);
    assert_eq!(result.audit["boundaries"], 4);
    assert_eq!(result.audit["root_return_sum"], 3.);
    assert_eq!(env.seeds[0], env.seeds[1]);
    assert_eq!(env.seeds[2], env.seeds[3]);
    assert_ne!(env.seeds[0], env.seeds[2]);
    assert!(
        result.audit["edges"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["repeat"] == false)
    );
    let mut scenarios = RootScenarios::default();
    assert_eq!(scenarios.paired(0, &Command::new("summon"), 1), 1);
    assert_eq!(scenarios.paired(1, &Command::new("attack"), 2), 2);
}

#[test]
fn halving_spends_exact_budget_and_prior_rounds_count() {
    for budget in 1..100 {
        let n = Halving::candidates(budget);
        let mut schedule = Halving::new(n, budget);
        let mut visits = vec![0; n];
        while let Some(i) = schedule.next(None, |i| i as f64) {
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
    assert_eq!(r.audit["depth_sum"], 192);
    assert_eq!(r.audit["root_return_sum"], 1.5);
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
    past.descend(
        &command,
        format!("{:032x}", env.info(0).unwrap().key.short),
        true,
    );
    let (r, _) = run(&mut env, 8, &past, &history);
    assert!(r.audit["inherited"].as_u64().unwrap() > 0);
    assert!(r.audit["inherited_edges"].as_u64().unwrap() > 0);
    let (opponent, _) = drive(
        &mut Search::new(8, 2, 1., true).with_learning(false),
        &mut env,
        &past,
        &history,
    );
    assert_eq!(r.audit, opponent.audit);
    assert_eq!(r.tree.budget, opponent.tree.budget);
    assert_eq!(
        serde_json::json!(r.command),
        serde_json::json!(opponent.command)
    );
    assert!(opponent.bundle.is_none());
    assert!(opponent.supervision.is_empty());
    assert!(opponent.comparison.is_none());
    let (silent, _) = drive(&mut Search::new(8, 2, 1., false), &mut env, &past, &history);
    assert_eq!(silent.simulations, 8);
    assert_eq!(silent.root_return_sum, 8. * 0.75);
    assert_eq!(r.audit["root_return_sum"], silent.root_return_sum);
    assert_eq!(
        serde_json::to_value(&r.command).unwrap(),
        serde_json::to_value(&silent.command).unwrap()
    );
    for mut other in [
        Search::new(4, 2, 1., true),
        Search::new(8, 2, 1., true).with_step_limit(2),
        Search::new(8, 2, 1., true).with_policy(false),
        Search::new(8, 2, 1., true).with_value_temperature(1.5),
    ] {
        let (result, _) = drive(&mut other, &mut env, &past, &history);
        assert_eq!(result.audit["inherited"], 0);
        if !other.policy {
            assert!(result.supervision.is_empty());
        }
    }
    past.version = 9;
    let (fresh, _) = run(&mut env, 8, &past, &history);
    assert_eq!(fresh.audit["inherited"], 0);
    past.descend(&command, "新揭示".into(), true);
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
                log_prior: p.ln(),
                score: p.ln(),
            }],
            cached: None,
            repeats: i == 0,
            stats: Stats {
                visits: u64::from(i == 0),
                total: 0.1,
                child: None,
            },
            horizon_q: None,
        });
    }
    assert!(n.edges[0].rank(0.8, 0., true) < n.edges[1].rank(0.8, 0., true));
    assert!(n.edges[0].rank(-0.8, 0., false) > n.edges[1].rank(-0.8, 0., false));
    assert_eq!(n.select(), 1);
    n.value = Some(-0.8);
    assert_eq!(n.select(), 0);
    n.edges[1].paths[0].log_prior = -1000.;
    n.edges[1].stats.total = 1.;
    assert!(n.root_rank(1, 0., 0., false) < n.root_rank(0, 0., 0., false));
    n.edges[1].cached = Some(Child::Terminal {
        actor: 2,
        value: -1.,
    });
    assert!(n.root_rank(1, 0., 0., false) > n.root_rank(0, 0., 0., false));
    n.edges[1].cached = Some(Child::Terminal {
        actor: 2,
        value: 1.,
    });
    assert!(n.root_rank(1, 0., 0., false) < n.root_rank(0, 0., 0., false));
}

#[test]
fn stop_compares_raw_group_priors_without_relabeling_moves() {
    let env = Line {
        width: 3,
        ply_every: 2,
        cycle: false,
        start: 0,
    };
    let mut n = Node::new(env.info(0).unwrap(), false, &mut testing());
    n.value = Some(0.);
    n.prefixes.insert(
        0,
        Prefix {
            options: Arc::default(),
            prior: vec![0.92, 0.03, 0.05],
        },
    );
    for (i, p) in [0.92_f64, 0.03].into_iter().enumerate() {
        let mut c = Command::new(if i == 0 { "end" } else { "attack" });
        if i == 1 {
            c.unit_id = Some("paid".into())
        }
        n.edges.push(Edge {
            command: c,
            key: i.to_string(),
            repeats: false,
            cached: None,
            paths: vec![Branch {
                prefix: i + 1,
                path: vec![(0, i)],
                log_prior: p.ln(),
                score: p.ln(),
            }],
            stats: Stats {
                visits: 4,
                total: 0.,
                child: None,
            },
            horizon_q: None,
        });
    }
    n.agenda = vec![Branch {
        prefix: 3,
        path: vec![(0, 2)],
        log_prior: 0.05_f64.ln(),
        score: 0.05_f64.ln(),
    }];
    // 已付费不产生额外偏好。平值时原始 92% 停手先验保持不变。
    n.stop = Some(n.stop_decision(0, 1, 0.));
    let d = n.stop.as_ref().unwrap();
    assert_eq!(d.winner, 0);
    let prior_odds = ROOT_PRIOR_SCALE * (0.92_f64 / 0.08).ln();
    assert!((d.log_odds - prior_odds).abs() < 1e-12);
    assert!(n.targets(0., &Default::default()).is_empty());
    assert!(n.review_conflict([0, 1], Some(0)).is_none());
    n.edges[1].stats.total = 0.4;
    assert!(n.review_conflict([0, 1], Some(0)).is_some());
    assert!(n.review_conflict([1, 0], Some(0)).is_some());
    // 分组后继续胜出，单看攻击一条边的先验仍更偏好停手。
    n.edges[1].stats.total = 2.;
    assert!(n.review_conflict([0, 1], Some(0)).is_none());
    assert!(n.review_conflict([0, 1], None).is_some());

    // 合并未展开的 5% 后，0.65 的 Q 优势足以使继续组晋级。
    // 标签仍逐完整命令按真实先验和 Q 计算，不能把组内胜者的 Q 送给未展开命令。
    n.edges[1].stats.total = 2.6;
    n.stop = Some(n.stop_decision(0, 1, 0.));
    let d = n.stop.as_ref().unwrap();
    assert_eq!(d.winner, 1);
    assert!((d.log_odds - (prior_odds - 2.6)).abs() < 1e-12);
    let rows = n.targets(0., &Default::default());
    let t = &rows[0].target;
    let attack = 0.03 * 2.6_f64.exp();
    let sum = 0.92 + attack + 0.05;
    for (actual, expected) in t.iter().zip([0.92, attack, 0.05]) {
        assert!((*actual as f64 - expected / sum).abs() < 1e-6);
    }
    n.edges[1].stats.total = -2.;
    assert_eq!(n.stop_decision(0, 1, 0.).winner, 0);
    n.edges[1].cached = Some(Child::Terminal {
        actor: 1,
        value: 1.,
    });
    assert_eq!(n.stop_decision(0, 1, 1.).winner, 1);

    // 即使停手线性先验已经舍入为 1，继续组的对数质量仍来自实际分支。
    n.edges[1].cached = None;
    n.edges[0].paths[0].log_prior = 0.;
    n.edges[1].paths[0].log_prior = 3e-21_f64.ln();
    n.agenda[0].log_prior = 5e-21_f64.ln();
    n.edges[1].stats.total = 0.;
    assert!((n.stop_decision(0, 1, 0.).log_odds + ROOT_PRIOR_SCALE * 8e-21_f64.ln()).abs() < 1e-12);
}

#[test]
fn paired_charge_uses_the_same_prior_and_q_as_plain_deployment() {
    let env = Line {
        width: 2,
        ply_every: 2,
        cycle: false,
        start: 0,
    };
    let mut n = Node::new(env.info(0).unwrap(), false, &mut testing());
    n.value = Some(0.);
    n.prefixes.insert(
        0,
        Prefix {
            options: Arc::default(),
            prior: vec![0.48, 0.52],
        },
    );
    for (i, p) in [0.48_f64, 0.52].into_iter().enumerate() {
        let mut c = Command::new("deploy");
        c.card_id = Some("c".into());
        c.x = Some(3.);
        c.y = Some(7.);
        c.charge = Some(i == 1);
        n.edges.push(Edge {
            command: c,
            key: i.to_string(),
            repeats: false,
            cached: None,
            paths: vec![Branch {
                prefix: i + 1,
                path: vec![(0, i)],
                log_prior: p.ln(),
                score: p.ln(),
            }],
            stats: Stats {
                visits: 1,
                total: 0.,
                child: None,
            },
            horizon_q: None,
        });
    }
    for tried in [0, 2] {
        n.tried_attack = tried;
        n.edges[1].stats.total = 0.;
        assert!(n.root_rank(1, 0., 0., false) > n.root_rank(0, 0., 0., false));
        assert!(n.targets(0., &Default::default()).is_empty());
        n.edges[1].stats.total = -0.05;
        assert!(n.root_rank(1, 0., 0., false) < n.root_rank(0, 0., 0., false));
        let charge = 0.52 * (-0.2_f64).exp();
        let t = n.targets(0., &Default::default())[0].target[1];
        assert!((t as f64 - charge / (0.48 + charge)).abs() < 1e-6);
    }
    // 与动作类别无关，两名决赛者相互调换后复核条件不变。
    n.edges[1].stats.total = -0.01;
    let mut r = n.review_conflict([0, 1], None).unwrap();
    assert!(n.review_conflict([1, 0], None).is_some());
    n.edges[1].repeats = true;
    n.value = Some(0.5);
    assert!(n.review_conflict([0, 1], None).is_none());
    n.edges[1].cached = Some(Child::Terminal {
        actor: 1,
        value: 1.,
    });
    n.edges[1].repeats = false;
    assert!(n.review_conflict([0, 1], None).is_none());
    let mut rng = testing();
    let mut distinct = std::collections::HashSet::new();
    for pair in 0..4 {
        assert_eq!(r.next(pair * 2), Some(0));
        let x = r.seed(&mut rng);
        r.observe(TransitionOrigin::Deterministic);
        assert_eq!(x, r.seed(&mut rng));
        r.observe(TransitionOrigin::Stochastic);
        let y = r.seed(&mut rng);
        assert!(distinct.insert(x) && distinct.insert(y));
        assert_eq!(r.next(pair * 2 + 1), Some(1));
        assert_eq!(x, r.seed(&mut rng));
        r.observe(TransitionOrigin::Stochastic);
        assert_eq!(y, r.seed(&mut rng));
    }
    assert_eq!(r.next(8), None);
}

#[test]
fn spell_points_keep_their_full_prior_gap_at_zero_temperature() {
    let env = Line {
        width: 3,
        ply_every: 2,
        cycle: false,
        start: 0,
    };
    let mut n = Node::new(env.info(0).unwrap(), false, &mut testing());
    for (i, p) in [0.6_f64, 0.3, 0.1].into_iter().enumerate() {
        let mut c = Command::new("cast");
        c.card_id = Some(if i == 2 { "other" } else { "bomb" }.into());
        c.x = Some(i as f64 + 1.);
        c.y = Some(1.);
        n.edges.push(Edge {
            command: c,
            key: i.to_string(),
            repeats: false,
            cached: None,
            paths: vec![Branch {
                prefix: i + 1,
                path: vec![(0, i)],
                log_prior: p.ln(),
                score: p.ln(),
            }],
            stats: Stats {
                visits: 1,
                total: if i == 1 { 0.06 } else { 0. },
                child: None,
            },
            horizon_q: None,
        });
    }
    for temp in [0., 1.] {
        assert!(
            (n.root_rank(1, 0., temp, false) - (ROOT_PRIOR_SCALE * 0.3_f64.ln() + 0.24)).abs()
                < 1e-12
        );
        assert!(n.root_rank(1, 0., temp, false) < n.root_rank(0, 0., temp, false));
    }
    n.edges[1].stats.total = 0.2;
    assert!(n.root_rank(1, 0., 0., false) > n.root_rank(0, 0., 0., false));
}

#[test]
fn stop_reserves_search_budget_without_overriding_the_final_rank() {
    let mut plan = Halving::new(8, 16);
    let mut visits = [0; 8];
    for _ in 0..16 {
        visits[plan.next(Some(0), |i| i as f64).unwrap()] += 1;
    }
    assert!(visits[0] > 1);
    assert!(visits.iter().all(|n| *n > 0));
    assert_eq!(plan.finalists(), Some([0, 7]));
    assert!(plan.next(Some(0), |i| i as f64).is_none());
    assert_eq!(plan.winner(), 7);
}

#[test]
fn losing_stop_cannot_reserve_review_or_distort_the_completion() {
    let env = Line {
        width: 3,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut node = Node::new(env.info(0).unwrap(), false, &mut testing());
    node.value = Some(0.25);
    let prior = vec![0.99_f64, 0.007, 0.003];
    node.prefixes.insert(
        0,
        Prefix {
            options: Arc::default(),
            prior: prior.clone(),
        },
    );
    for (i, p) in prior.into_iter().enumerate() {
        node.edges.push(Edge {
            command: Command::new(if i == 0 { "end" } else { "move" }),
            key: i.to_string(),
            paths: vec![Branch {
                prefix: i + 1,
                path: vec![(0, i)],
                log_prior: p.ln(),
                score: p.ln(),
            }],
            stats: Stats {
                visits: 1,
                total: if i == 0 { -1. } else { 0.25 },
                child: None,
            },
            horizon_q: None,
            repeats: false,
            cached: (i == 0).then_some(Child::Terminal {
                actor: 2,
                value: 1.,
            }),
        });
    }
    node.visits = 3;
    assert!(node.lost(0));
    assert_eq!(node.stop_decision(0, 1, 0.).winner, 1);
    assert_eq!(node.stop_decision(1, 0, 1.).winner, 1);
    assert!(node.review_conflict([0, 1], Some(0)).is_none());
    assert_eq!(node.mixed_value(), 0.25);
    let labels = node.targets(node.mixed_value(), &Default::default());
    assert_eq!(&*labels[0].target, &[0., 0.7, 0.3]);
    assert!((labels[0].tv - 0.99).abs() < 1e-6 && labels[0].kl > 4.);
    let mut plan = Halving::new(3, 8);
    while plan
        .next((!node.lost(0)).then_some(0), |i| {
            node.root_rank(i, 0., 1., true)
        })
        .is_some()
    {}
    assert_eq!(plan.winner(), 1);
    assert_eq!(node.solved(), None);
    node.agenda.clear();
    for edge in &mut node.edges {
        edge.cached = Some(Child::Terminal {
            actor: 1,
            value: -1.,
        });
    }
    assert!(node.targets(0., &Default::default()).is_empty());
    assert_eq!(node.solved(), Some(-1.));
    assert!(!node.needs_expansion(2, true));
    node.agenda.push(node.edges[0].paths[0].clone());
    assert!(node.needs_expansion(2, true));
    assert!(!node.needs_expansion(2, false));
    node.edges[1].cached = None;
    assert!(!node.needs_expansion(2, true));
    assert_eq!(node.solved(), None);
}

#[test]
fn dead_prefix_cannot_resurrect_from_roundoff_or_erase_a_rare_survivor() {
    let env = Line {
        width: 2,
        ply_every: 1,
        cycle: false,
        start: 0,
    };
    let mut node = Node::new(env.info(0).unwrap(), false, &mut testing());
    node.agenda.clear();
    let tiny = 1e-15;
    for (id, prior) in [
        (0, vec![0.7, 0.3]),
        (1, vec![0.3, 0.7]),
        (2, vec![0.1, 0.9]),
        (3, vec![1. - tiny, tiny]),
    ] {
        node.prefixes.insert(
            id,
            Prefix {
                prior,
                options: Arc::default(),
            },
        );
    }
    for path in [
        vec![(0, 0), (1, 0), (2, 0)],
        vec![(0, 0), (1, 0), (2, 1)],
        vec![(0, 0), (1, 1)],
        vec![(0, 1), (3, 0)],
        vec![(0, 1), (3, 1)],
    ] {
        let lost = path.last() != Some(&(3, 1));
        node.edges.push(Edge {
            command: Command::new("move"),
            key: String::new(),
            stats: Stats::default(),
            horizon_q: None,
            repeats: false,
            paths: vec![Branch {
                prefix: 42,
                path,
                log_prior: 0.,
                score: 0.,
            }],
            cached: lost.then_some(Child::Terminal {
                actor: 1,
                value: -1.,
            }),
        });
    }
    let labels = node.targets(0., &Default::default());
    assert_eq!(labels.len(), 2);
    for label in labels {
        assert_eq!(&*label.target, &[0., 1.]);
        assert!(label.kl.is_finite() && label.tv.is_finite());
    }
}

#[test]
fn afterstate_depth_one_stops_at_next_ply_and_audits_transpositions() {
    struct CanonEnv {
        line: Line,
        live: HashMap<u64, u64>,
        next: u64,
    }
    impl Environment for CanonEnv {
        fn info(&self, id: u64) -> Result<Info, String> {
            let label = self.live[&id];
            let mut info = self.line.info(label)?;
            info.id = id;
            Ok(info)
        }
        fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
            self.line.encode(self.live[&id])
        }
        fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
            self.line.decode(self.live[&id], p)
        }
        fn transition(
            &mut self,
            id: u64,
            c: &Command,
            _: &str,
            _: u32,
        ) -> Result<(Info, TransitionOrigin), String> {
            let child = self.next;
            self.next += 1;
            // 两条不同的首步命令走完到达不同 StateKey，但均处于下一 ply 边界且规范棋盘哈希相同。
            let choice = c.x.unwrap_or(1.) as u64;
            let label = if self.live[&id] == 0 {
                10 + choice
            } else {
                self.live[&id] + 1
            };
            self.live.insert(child, label);
            Ok((self.info(child)?, TransitionOrigin::Deterministic))
        }
        fn retain_child(&mut self, _: u64, _: &str, _: u64) {}
        fn discard_sample(&mut self, id: u64) {
            self.live.remove(&id);
        }
        fn repetition(&self, id: u64) -> Result<u128, String> {
            Ok(u128::from(self.live[&id]))
        }
        fn canonical_board_digests(&self, id: u64) -> Result<(u64, u64), String> {
            let label = self.live[&id];
            if label >= 10 {
                Ok((777, 888))
            } else {
                Ok((label, label))
            }
        }
    }
    let mut env = CanonEnv {
        line: Line {
            width: 2,
            ply_every: 10,
            cycle: false,
            start: 0,
        },
        live: [(0, 0)].into_iter().collect(),
        next: 1,
    };
    let (res, encoded) = drive(
        &mut Search::new(4, 1, 0., true),
        &mut env,
        &Tree::default(),
        &Repetitions::default(),
    );
    // depth=1 在进入 ply=2 时即刻截断，仅编码根和两条边界节点。
    assert_eq!(res.audit["boundaries"], 4);
    assert_eq!(res.audit["max_depth"], 1);
    assert_eq!(encoded.len(), 3);
    let tp = &res.audit["transpositions"];
    assert_eq!(tp["graph_misses"], 2);
    assert_eq!(tp["serial_free_extra_hits"], 1);
    assert_eq!(tp["canon_board_extra_hits"], 1);
    assert_eq!(tp["canon_boundary_extra_hits"], 1);
    assert!(tp["edge_cache_hits"].as_u64().unwrap() >= 2);
}

#[test]
fn horizon_runner_batches_top_k_with_crn_seeds_and_blends_q() {
    struct HorizonEnv {
        line: Line,
        live: HashMap<u64, (u64, f64)>,
        retained: HashMap<(u64, String), u64>,
        next: u64,
        stochastic_seeds: HashMap<u64, Vec<u32>>,
    }
    impl Environment for HorizonEnv {
        fn info(&self, id: u64) -> Result<Info, String> {
            let (label, ply) = self.live[&id];
            Ok(Info {
                id,
                reaction: false,
                ply,
                actor: if (ply as u64) % 2 == 1 { 1 } else { 2 },
                winner: None,
                metrics: [0.; 4],
                key: StateKey::synthetic(label),
            })
        }
        fn encode(&mut self, id: u64) -> Result<Arc<Bundle>, String> {
            self.line.encode(self.live[&id].0)
        }
        fn decode(&mut self, id: u64, p: usize) -> Result<Front, String> {
            self.line.decode(self.live[&id].0, p)
        }
        fn transition(
            &mut self,
            id: u64,
            c: &Command,
            key: &str,
            seed: u32,
        ) -> Result<(Info, TransitionOrigin), String> {
            if let Some(&child) = self.retained.get(&(id, key.to_owned())) {
                // 模拟 Host 中保留了旧树子节点，绝不能被 HorizonRunner 误删。
                return Ok((self.info(child)?, TransitionOrigin::Retained));
            }
            let (label, ply) = self.live[&id];
            let child = self.next;
            self.next += 1;
            let choice = c.x.unwrap_or(1.) as u64;
            let next_label = label * 10 + choice;
            let next_ply = ply + 1.;
            self.live.insert(child, (next_label, next_ply));
            let origin = if ply >= 2. {
                self.stochastic_seeds.entry(id).or_default().push(seed);
                TransitionOrigin::Stochastic
            } else {
                TransitionOrigin::Deterministic
            };
            Ok((self.info(child)?, origin))
        }
        fn retain_child(&mut self, parent: u64, key: &str, child: u64) {
            self.retained.insert((parent, key.to_owned()), child);
        }
        fn discard_sample(&mut self, id: u64) {
            assert!(
                !self.retained.values().any(|&v| v == id),
                "不得释放 Host 已保留的节点 {id}"
            );
            if id != 0 {
                self.live.remove(&id);
            }
        }
        fn repetition(&self, id: u64) -> Result<u128, String> {
            Ok(u128::from(self.live[&id].0))
        }
    }
    let mut env = HorizonEnv {
        line: Line {
            width: 2,
            ply_every: 1,
            cycle: false,
            start: 0,
        },
        live: [(0, (0, 1.)), (999, (99, 2.))].into_iter().collect(),
        retained: [((0, r#"{"kind":"end","x":1.0}"#.to_owned()), 999)]
            .into_iter()
            .collect(),
        next: 1,
        stochastic_seeds: HashMap::default(),
    };
    let mut rng = testing();
    let mut search = Search::new(4, 1, 0., true).with_horizon(3, 2, 2);
    let mut reply = None;
    let mut batch_replies: Option<Vec<Reply>> = None;
    let mut max_batch = 0usize;
    let make_reply = |v: f32| {
        use crate::learning::policy::*;
        Reply {
            values: [v, 0., 0., 0.],
            cost: 1.,
            context: Context::new(
                Head::new(1, &vec![0.; WEIGHTS]).unwrap(),
                &[0.; ENTITY_WIDTH],
                &[],
            )
            .unwrap(),
        }
    };
    let result = loop {
        let progress = if let Some(replies) = batch_replies.take() {
            search
                .advance_batch(&mut env, &mut rng, replies, &Tree::default(), &Repetitions::default())
                .unwrap()
        } else {
            search
                .advance(&mut env, &mut rng, reply.take(), &Tree::default(), &Repetitions::default())
                .unwrap()
        };
        match progress {
            Progress::Done(r) => break *r,
            Progress::Blocked { reason, .. } => panic!("{reason}"),
            Progress::Request(_) => reply = Some(make_reply(0.2)),
            Progress::Batch(reqs) => {
                max_batch = max_batch.max(reqs.len());
                // 所有 2*2=4 条长视野推演并批发出；给两条候选不同叶值验证融合。
                let out = reqs
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| make_reply(if r.boundary { if idx < 2 { -0.4 } else { 0.8 } } else { 0.1 }))
                    .collect();
                batch_replies = Some(out);
            }
        }
    };
    assert_eq!(max_batch, 4);
    assert!(result.audit["horizon"].is_object());
    assert_eq!(result.audit["horizon"]["depth"], 3);
    assert_eq!(
        result.audit["horizon"]["candidates"].as_array().unwrap().len(),
        2
    );
    let q_after = result.audit["horizon"]["q_after"].as_array().unwrap();
    assert_eq!(q_after.len(), 2);
    assert_ne!(q_after[0], q_after[1]);
    assert_eq!(result.audit["horizon"]["scenarios"], 2);
    assert!(result.audit["horizon"]["encodes"].as_u64().unwrap() >= 4);
    let edges = result.audit["edges"].as_array().unwrap();
    assert!(edges.iter().all(|e| e["horizon_q"].is_f64()));
    // 验证同一场景对不同候选复用完全一致的随机带种子（CRN）。
    let mut seed_lists: Vec<Vec<u32>> = env.stochastic_seeds.into_values().collect();
    assert!(seed_lists.len() >= 2);
    seed_lists.sort();
    assert!(seed_lists.windows(2).any(|w| w[0] == w[1]));
}
