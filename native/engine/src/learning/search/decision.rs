//! 两名决赛者的比较与按需复核。分组只用于选招，不改写条件策略标签。
use super::{Node, ROOT_PRIOR_SCALE, ROOT_Q_SCALE, Random, TransitionOrigin, log_add_exp};

const REVIEW_PAIRS: usize = 4;

pub(super) struct Review {
    extra: usize,
    pair: [usize; 2],
    initial_q: [f64; 2],
    tape: Vec<u32>,
    cursor: usize,
}

impl Review {
    pub fn resolved(&self, node: &Node) -> bool {
        self.pair
            .iter()
            .any(|&i| node.edges[i].outcome(node.info.actor).is_some())
    }
    pub fn next(&mut self, extra: usize) -> Option<usize> {
        if extra >= REVIEW_PAIRS * 2 {
            return None;
        }
        if extra.is_multiple_of(2) {
            self.tape.clear();
        }
        self.cursor = 0;
        self.extra = extra + 1;
        Some(self.pair[extra % 2])
    }

    // 每对共用一条新的模拟随机带，按实际发生的随机转移对齐，确定性步骤不占位。
    pub fn seed(&mut self, rng: &mut Random) -> u32 {
        if self.cursor == self.tape.len() {
            self.tape.push(rng.simulation_seed());
        }
        self.tape[self.cursor]
    }

    pub fn observe(&mut self, origin: TransitionOrigin) {
        self.cursor += usize::from(origin == TransitionOrigin::Stochastic);
    }

    pub fn audit(&self, node: &Node) -> serde_json::Value {
        serde_json::json!({
            "pair":self.pair, "extra":self.extra, "initial_q":self.initial_q,
            "final_q":self.pair.map(|i| node.edges[i].stats.q(0.)),
        })
    }
}

pub(super) struct StopDecision {
    pub stop: usize,
    pub play: usize,
    pub log_odds: f64,
    pub winner: usize,
}

impl Node {
    pub(super) fn review_conflict(&self, pair: [usize; 2], stop: Option<usize>) -> Option<Review> {
        let winning = self.value.unwrap() > 0.;
        if pair.iter().any(|&i| {
            let e = &self.edges[i];
            e.stats.visits == 0
                || matches!(e.cached, Some(super::Child::Terminal { .. }))
                || e.repeat_penalty(winning) != 0.
        }) {
            return None;
        }
        let [a, b] = pair;
        let q = pair.map(|i| self.edges[i].stats.q(0.));
        // 复核条件不含 Gumbel 噪声，分组时沿用决赛的整组先验。
        let diff = match stop {
            Some(i) if i == a => self.stop_decision(a, b, 0.).log_odds,
            Some(_) => -self.stop_decision(b, a, 0.).log_odds,
            None => self.root_rank(a, 0., 0., winning) - self.root_rank(b, 0., 0., winning),
        };
        ((q[0] - q[1]) * diff < 0.).then_some(Review {
            extra: 0,
            pair,
            initial_q: q,
            tape: Vec::new(),
            cursor: 0,
        })
    }

    pub(super) fn stop_decision(&self, stop: usize, play: usize, temperature: f64) -> StopDecision {
        let (end, action) = (&self.edges[stop], &self.edges[play]);
        // 继续组包含未展开的合法前缀。沿用原指数竞赛的首个时钟，不再抽第二次噪声。
        let mut log_mass = f64::NEG_INFINITY;
        let mut first = f64::NEG_INFINITY;
        for b in self
            .edges
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != stop && !self.lost(*i))
            .flat_map(|(_, e)| &e.paths)
            .chain(&self.agenda)
        {
            log_mass = log_add_exp(log_mass, b.log_prior);
            first = first.max(b.score);
        }
        if log_mass == f64::NEG_INFINITY {
            log_mass = action.log_prior();
            first = action.paths[0].score;
        }
        let prior = end.log_prior() - log_mass;
        let noise = if temperature > 0. {
            temperature * ((end.paths[0].score - first) - prior)
        } else {
            0.
        };
        // 两组沿用通用根评分，继续组使用晋级动作的实测 Q（含 S2 长视野融合）。
        let log_odds = ROOT_PRIOR_SCALE * prior
            + ROOT_Q_SCALE * (end.effective_q(0.) - action.effective_q(0.));
        let winning = self.value.unwrap() > 0.;
        let winner = if self.lost(stop) {
            play
        } else if self.lost(play) {
            stop
        } else if self.root_rank(play, 0., 0., winning) == f64::INFINITY {
            play
        } else if self.root_rank(stop, 0., 0., winning) == f64::INFINITY
            || log_odds + noise + action.repeat_penalty(winning) - end.repeat_penalty(winning) > 0.
        {
            stop
        } else {
            play
        };
        StopDecision {
            stop,
            play,
            log_odds,
            winner,
        }
    }
}
