//! 停手与继续组的最后一轮比较。分组只用于选招，不改写条件策略标签。
use super::{Node, ROOT_Q_SCALE, log_add_exp};

pub(super) struct StopDecision {
    pub stop: usize,
    pub play: usize,
    pub log_odds: f64,
    pub winner: usize,
}

impl Node {
    pub(super) fn stop_decision(&self, stop: usize, play: usize, temperature: f64) -> StopDecision {
        let (end, action) = (&self.edges[stop], &self.edges[play]);
        // 继续组包含未展开的合法前缀。沿用原指数竞赛的首个时钟，不再抽第二次噪声。
        let mut log_mass = f64::NEG_INFINITY;
        let mut first = f64::NEG_INFINITY;
        for b in self
            .edges
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != stop)
            .flat_map(|(_, e)| &e.paths)
            .chain(&self.agenda)
        {
            log_mass = log_add_exp(log_mass, b.log_prior);
            first = first.max(b.score);
        }
        let prior = end.log_prior() - log_mass;
        let noise = if temperature > 0. {
            temperature * ((end.paths[0].score - first) - prior)
        } else {
            0.
        };
        // 两组沿用通用根评分，继续组使用晋级动作的实测 Q。
        let log_odds = prior + ROOT_Q_SCALE * (end.stats.q(0.) - action.stats.q(0.));
        let winning = self.value.unwrap() > 0.;
        let winner = if self.root_rank(play, 0., 0., winning) == f64::INFINITY {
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
