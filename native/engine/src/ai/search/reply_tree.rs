//! 与 TS 的 reply-tree.ts 对应。在共同的随机场景上交替增加样本和推演深度。
use super::{Command, HashSet, Node, Rc, SearchState, terminal};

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

// 每层将每个已有场景向前推进一整轮，再引入一对新场景。
pub(super) fn schedule(layers: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..layers).flat_map(|layer| (0..2 * (layer + 1)).map(move |i| (i, layer - i / 2)))
}

pub(super) struct Trajectory {
    pub state: Rc<SearchState>,
    pub score: f64,
    value: f64,
}

impl Trajectory {
    pub fn advance(state: Rc<SearchState>, value: f64, old: Option<&Self>, depth: usize) -> Self {
        // 从同一方再次取得行动权的位置比较。只加入更远一轮带来的增量，终局直接取胜负。
        let score = match old {
            Some(prev) if !terminal(&state) => {
                prev.score + 0.65f64.powi(depth as i32) * (value - prev.value)
            }
            _ => value,
        };
        Self {
            state,
            score,
            value,
        }
    }
}

// 同一场景下相减可抵消共同抽牌造成的波动。相对当前首选的收益扣除一个标准误。
pub(super) fn paired_value(lines: &[Trajectory], reference: &[Trajectory]) -> f64 {
    let n = lines.len() as f64;
    let mean = |xs: &[Trajectory]| xs.iter().map(|x| x.score).sum::<f64>() / n;
    let value = mean(lines);
    if n == 1. {
        return value;
    }
    let gain = value - mean(reference);
    let sum = lines
        .iter()
        .zip(reference)
        .map(|(a, b)| (a.score - b.score - gain).powi(2))
        .sum::<f64>();
    value - (sum / (n * (n - 1.))).sqrt()
}

// 单个随机样本的胜负和已验证的必胜分开处理。
pub(super) fn rollout_value(score: f64) -> f64 {
    if score.abs() >= 90000. {
        score.signum() * 3200.
    } else {
        score / (1. + score.abs() / 1800.)
    }
}
