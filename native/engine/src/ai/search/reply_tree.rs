//! 与 TS 的 reply-tree.ts 对应。按整回合策略展开对手回应、己方反击两层。
use super::{Command, HashSet, Node};

fn goal(c: &Command) -> (&str, &str) {
    (
        &c.kind,
        c.target_id
            .as_deref()
            .or(c.unit_id.as_deref())
            .or(c.card_id.as_deref())
            .unwrap_or(""),
    )
}

/// 避免重复比较仅调换集火次序的计划，分数相近时先看不同目标。
pub(super) fn different_plans(choices: &[Node], count: usize) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut indices = Vec::new();
    for (i, node) in choices.iter().enumerate() {
        if indices.len() == count || choices[0].score - node.score > 100. {
            break;
        }
        if seen.contains(&goal(&node.path[0].command)) {
            continue;
        }
        indices.push(i);
        seen.extend(node.path.iter().map(|p| goal(&p.command)));
    }
    for i in 0..choices.len() {
        if indices.len() == count {
            break;
        }
        if !indices.contains(&i) {
            indices.push(i);
        }
    }
    indices
}

#[derive(Default, Clone, Copy)]
struct Arm {
    visits: usize,
    sum: f64,
}

fn select(arms: &[Arm; 2], sign: f64) -> usize {
    if arms[0].visits == 0 {
        return 0;
    }
    if arms[1].visits == 0 {
        return 1;
    }
    let log = ((arms[0].visits + arms[1].visits) as f64).ln();
    let ucb = |a: Arm| sign * (a.sum / a.visits as f64) + 180. * (log / a.visits as f64).sqrt();
    usize::from(ucb(arms[1]) > ucb(arms[0]))
}

#[derive(Default)]
pub(super) struct ReplyTree {
    replies: [Arm; 2],
    counters: [[Arm; 2]; 2],
}

impl ReplyTree {
    pub fn select(&self) -> (usize, usize) {
        let reply = select(&self.replies, -1.);
        (reply, select(&self.counters[reply], 1.))
    }

    pub fn update(&mut self, score: f64) {
        let (reply, counter) = self.select();
        for a in [&mut self.replies[reply], &mut self.counters[reply][counter]] {
            a.visits += 1;
            a.sum += score;
        }
    }
}

// 单个随机样本的胜负和已验证的必胜分开处理。
pub(super) fn rollout_value(score: f64) -> f64 {
    if score.abs() >= 90000. {
        score.signum() * 3200.
    } else {
        score / (1. + score.abs() / 1800.)
    }
}
