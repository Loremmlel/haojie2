//! 根上的有代价部署和停止决策。原始先验和模拟统计只读，修正同时进入选招与前缀监督。
use super::{Node, ROOT_Q_SCALE, log_add_exp, same_square};

pub(super) struct StopDecision {
    pub stop: usize,
    pub play: usize,
    pub log_odds: f64,
    pub winner: usize,
}

impl Node {
    // 零温时同一张坐标法术的落点在相同资源成本下比较。只在已展开组内压缩差距，
    // 保留组总质量，单个落点最多放大两倍。提议身份、原始先验与训练标签均不参与这一步。
    pub(super) fn point_adjustment(&self, i: usize) -> f64 {
        let e = &self.edges[i];
        let c = &e.command;
        if c.kind != "cast"
            || c.card_id.is_none()
            || (c.x.is_none() && c.row.is_none() && c.column.is_none())
        {
            return 0.;
        }
        let group = || {
            self.edges
                .iter()
                .filter(|v| v.command.kind == "cast" && v.command.card_id == c.card_id)
        };
        let peak = group()
            .map(|v| v.log_prior())
            .fold(f64::NEG_INFINITY, f64::max);
        let boost = |logp: f64| (peak - logp - 0.04).clamp(0., std::f64::consts::LN_2);
        let (mut raw, mut adjusted) = (0., 0.);
        for v in group() {
            let logp = v.log_prior();
            raw += (logp - peak).exp();
            adjusted += (logp - peak + boost(logp)).exp();
        }
        boost(e.log_prior()) + (raw / adjusted).ln()
    }

    // 冲锋只与同牌同格普通部署比较。试过即时攻击时，所需优势从 0.08 降至 0.02。
    pub(super) fn charge_adjustment(&self, i: usize) -> f64 {
        let edge = &self.edges[i];
        if edge.command.charge != Some(true) || edge.command.kind != "deploy" {
            return 0.;
        }
        let Some(plain) = self.edges.iter().find(|other| {
            other.command.charge == Some(false) && same_square(&edge.command, &other.command)
        }) else {
            return 0.;
        };
        let margin = if self.tried_attack & (1 << i) != 0 {
            0.02
        } else {
            0.08
        };
        (plain.log_prior() - edge.log_prior()).min(0.) - ROOT_Q_SCALE * margin
    }

    pub(super) fn stop_decision(
        &self,
        stop: usize,
        play: usize,
        rush: Option<&str>,
        temperature: f64,
    ) -> StopDecision {
        let (end, action) = (&self.edges[stop], &self.edges[play]);
        // 未展开的合法前缀也属于继续组。保留原指数竞赛的首个时钟，不再抽第二次噪声。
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
        let paid = rush.is_some() && action.command.unit_id.as_deref() == rush;
        let cap = if paid && action.command.kind == "attack" {
            -0.32
        } else if paid {
            -0.04
        } else {
            0.04
        };
        let evidence = end.stats.visits.min(action.stats.visits) as f64;
        let diff = end.stats.q(0.) - action.stats.q(0.);
        // 少量访问时收缩差值。停止的先验优势最多折合 0.01 的 Q，明确的劣势仍可止损。
        let log_odds = prior.min(cap) + ROOT_Q_SCALE * diff * evidence / (1. + evidence);
        let winning = self.value.unwrap() > 0.;
        let winner = if self.root_rank(play, 0., 0., winning) == f64::INFINITY {
            play
        } else if self.root_rank(stop, 0., 0., winning) == f64::INFINITY
            || log_odds
                + noise
                + if winning {
                    100. * (u8::from(action.repeats) as f64 - u8::from(end.repeats) as f64)
                } else {
                    0.
                }
                > 0.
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

    pub(super) fn adjust_stop(&self, masses: &mut super::IndexMap<usize, Vec<f64>>) {
        let Some(d) = &self.stop else { return };
        // 结束命令只有一条路径。逐层汇总其余分支，避免极高停手先验下 1 - p 舍入为零。
        let path = &self.edges[d.stop].paths[0].path;
        let mut rest = 0.;
        for &(p, i) in path.iter().rev() {
            if let Some(row) = masses.get_mut(&p) {
                row[i] = self.prefixes[&p].prior[i] * rest;
                rest = row.iter().sum();
            }
        }
        // 由根向下换算局部质量，保留与停手共享来源的其他动作及其改善比例。
        let mut stop = rest * d.log_odds.exp();
        for &(p, i) in path {
            if let Some(row) = masses.get_mut(&p) {
                row[i] += stop;
                stop /= self.prefixes[&p].prior[i].max(f64::MIN_POSITIVE);
            }
        }
    }
}
