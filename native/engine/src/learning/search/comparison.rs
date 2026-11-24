//! 对照深搜：先等量比较根命令，再用新增回报修正两个决赛命令的相对概率。
use super::{Node, Supervision, sum_f64};
use crate::learning::random::Random;
use indexmap::IndexMap;
use serde::Serialize;

#[derive(Default)]
pub(super) struct Comparison {
    pub(super) proposed_paths: usize,
    pub(super) guide: Option<Vec<(usize, usize)>>,
    returns: Vec<Vec<f64>>,
    root_seeds: Vec<u32>,
    incumbent: Option<usize>,
    finalists: Option<(usize, [usize; 2])>,
    pub(super) checked: Vec<usize>,
    pub(super) proven: Option<usize>,
    pub(super) saw_root_terminal: bool,
    response: Option<ReplyCheck>,
    depth_sum: usize,
    max_depth: usize,
    later_ply: usize,
}

struct ReplyCheck {
    seeds: [u32; 2],
    values: [Option<f64>; 4],
    next: usize,
}

#[derive(Clone, Serialize)]
pub struct Evidence {
    pub reference: &'static str,
    pub root_value: f64,
    pub incumbent: usize,
    pub challenger: usize,
    pub preferred: usize,
    pub paired: usize,
    pub advantage: f64,
    pub before: f64,
    pub after: f64,
    pub taught: bool,
    pub proven: bool,
    pub saw_root_terminal: bool,
    pub reply_attempted: bool,
    pub reply_pairs: usize,
    pub reply_veto: bool,
    pub reply_advantage: f64,
    pub tree_advantage: f64,
    pub tree_reversal: bool,
    pub reply_confirms: bool,
    pub tree_visits: usize,
    pub tree_depth_sum: usize,
    pub tree_max_depth: usize,
    pub tree_later_ply: usize,
}

impl Comparison {
    pub(super) fn next_reply(&mut self, rng: &mut Random) -> Option<(usize, usize, u32)> {
        let (b, _) = self.finalists?;
        let check = self.response.get_or_insert_with(|| ReplyCheck {
            seeds: [rng.simulation_seed(), rng.simulation_seed()],
            values: [None; 4],
            next: 0,
        });
        let i = check.next;
        if i == 4 {
            return None;
        }
        check.next += 1;
        Some((
            i,
            if i.is_multiple_of(2) {
                self.incumbent.unwrap()
            } else {
                b
            },
            check.seeds[i / 2],
        ))
    }

    pub(super) fn record_reply(&mut self, i: usize, value: f64) {
        self.response.as_mut().unwrap().values[i] = Some(value);
    }
    pub(super) fn observe(&mut self, action: usize, value: f64, depth: usize, later_ply: bool) {
        self.depth_sum += depth;
        self.max_depth = self.max_depth.max(depth);
        self.later_ply += usize::from(later_ply);
        if self.returns.len() <= action {
            self.returns.resize_with(action + 1, Vec::new);
        }
        self.returns[action].push(value);
    }

    pub(super) fn seed(&mut self, visits: usize, rng: &mut Random) -> u32 {
        // 第 n 次访问共用一个独立模拟种子，只配对根跃迁，不读取正式游戏 RNG。
        if visits == self.root_seeds.len() {
            self.root_seeds.push(rng.simulation_seed());
        }
        self.root_seeds[visits]
    }

    pub(super) fn select(&mut self, root: &Node, budget: usize) -> usize {
        let edges = &root.edges;
        // 分层逐项贪心只提供候选。完整命令的联合概率（含已知别名）决定真正的网络基准。
        let a = *self.incumbent.get_or_insert_with(|| {
            (0..edges.len())
                .reduce(|x, y| {
                    if edges[y].prior > edges[x].prior {
                        y
                    } else {
                        x
                    }
                })
                .unwrap()
        });
        if edges.len() < 2 {
            return 0;
        }
        if self.finalists.is_none() {
            let quota = (budget / (2 * edges.len())).max(1) as u64;
            let least = (0..edges.len()).min_by_key(|&i| edges[i].visits).unwrap();
            if edges[least].visits < quota {
                return least;
            }
            let mean = |i: usize| edges[i].total / edges[i].visits as f64;
            let best = (0..edges.len())
                .filter(|&i| i != a)
                .reduce(|a, b| if mean(b) > mean(a) { b } else { a })
                .unwrap();
            self.finalists = Some((best, [self.returns[a].len(), self.returns[best].len()]));
        }
        let (b, start) = self.finalists.unwrap();
        if self.returns[a].len() - start[0] <= self.returns[b].len() - start[1] {
            a
        } else {
            b
        }
    }

    pub(super) fn needs_confirmation(&self, root: &Node) -> bool {
        !self.saw_root_terminal
            && (self.response.is_some() || self.evidence(root, false).tree_reversal)
    }

    pub(super) fn evidence(&self, root: &Node, confirm_reversals: bool) -> Evidence {
        let a = self.incumbent.unwrap_or(0);
        let mut note = Evidence {
            reference: "candidate_joint_prior",
            root_value: root.value,
            incumbent: a,
            challenger: a,
            preferred: a,
            paired: 0,
            advantage: 0.,
            before: 0.,
            after: 0.,
            taught: false,
            proven: false,
            saw_root_terminal: self.saw_root_terminal,
            reply_attempted: self.response.is_some(),
            reply_pairs: 0,
            reply_veto: false,
            reply_advantage: 0.,
            tree_advantage: 0.,
            tree_reversal: false,
            reply_confirms: false,
            tree_visits: self.returns.iter().map(Vec::len).sum(),
            tree_depth_sum: self.depth_sum,
            tree_max_depth: self.max_depth,
            tree_later_ply: self.later_ply,
        };
        if let Some(win) = self.proven {
            note.challenger = win;
            note.preferred = win;
            note.proven = true;
            note.taught = true;
            return note;
        }
        let Some((b, start)) = self.finalists else {
            return note;
        };
        note.challenger = b;
        let a_values = &self.returns[a][start[0]..];
        let b_values = &self.returns[b][start[1]..];
        let n = a_values.len().min(b_values.len());
        note.paired = n;
        let pa = root.edges[a].prior;
        let pb = root.edges[b].prior;
        note.before = pb / (pa + pb);
        note.after = note.before;
        if n < 2 {
            return note;
        }
        let differences: Vec<_> = (0..n).map(|i| b_values[i] - a_values[i]).collect();
        let mid = n / 2;
        let first = sum_f64(&differences[..mid]) / mid as f64;
        let second = sum_f64(&differences[mid..]) / (n - mid) as f64;
        note.advantage = sum_f64(&differences) / n as f64;
        note.tree_advantage = note.advantage;
        // 两个半段同向是低成本筛选，不把相关树访问当作独立置信样本。
        note.taught = first * second > 0. && note.advantage.abs() >= 0.05;
        note.tree_reversal = note.taught && note.advantage > 0.;
        if let Some(check) = &self.response {
            let deltas: Vec<_> = check
                .values
                .as_chunks::<2>()
                .0
                .iter()
                .filter_map(|p| Some(p[1]? - p[0]?))
                .collect();
            note.reply_pairs = deltas.len();
            if !deltas.is_empty() {
                note.reply_advantage = sum_f64(&deltas) / deltas.len() as f64;
            }
            if deltas.len() == 2 && deltas[0] * deltas[1] > 0. && note.reply_advantage.abs() >= 0.05
            {
                note.reply_confirms = note.reply_advantage > 0.;
                if note.taught && note.advantage * note.reply_advantage < 0. {
                    note.taught = false;
                    note.reply_veto = true;
                } else {
                    note.advantage = if note.taught {
                        (note.advantage + note.reply_advantage) * 0.5
                    } else {
                        note.reply_advantage
                    };
                    note.taught = true;
                }
            }
        }
        // 新训练线的普通改招同时要求树和两个完整回应支持 B，未确认的走法仍可探索。
        if confirm_reversals
            && !self.saw_root_terminal
            && note.advantage > 0.
            && !(note.tree_reversal && note.reply_confirms)
        {
            note.taught = false;
        }
        if note.taught {
            // 在被比较的两招内，按优势向较好的一方挪一小步。极低先验也能得到可学习的目标。
            let step = (0.5 * note.advantage.abs()).min(0.25);
            note.after = (1. - step) * note.before + step * f64::from(note.advantage > 0.);
            if note.advantage > 0. {
                note.preferred = b;
            }
        }
        note
    }
}

/// 只在 A/B 之间转移冻结策略的联合概率质量，再按前缀边际化；其余合法选项保留原质量。
pub(super) fn targets(root: &Node, note: &Evidence) -> Vec<Supervision> {
    if !note.taught {
        return vec![];
    }
    let a = &root.edges[note.incumbent];
    let b = &root.edges[note.challenger];
    let shift = (a.prior + b.prior) * (note.after - note.before);
    let mut rows: IndexMap<usize, Vec<f64>> = IndexMap::new();
    for (edge, delta) in [(a, -shift), (b, shift)] {
        for (path_prior, path) in &edge.paths {
            let change = delta * (path_prior / edge.prior);
            let mut reach = 1.;
            for &(prefix, choice) in path {
                let branch = &root.prefixes[&prefix];
                if branch.next.len() > 1 {
                    let row = rows
                        .entry(prefix)
                        .or_insert_with(|| branch.prior.iter().map(|p| reach * p).collect());
                    row[choice] += change;
                }
                reach *= branch.prior[choice];
            }
        }
    }
    rows.into_iter()
        .filter_map(|(prefix, row)| {
            let total: f64 = row.iter().map(|v| v.max(0.)).sum();
            (total > 0.).then(|| Supervision {
                options: root.prefixes[&prefix].options.as_ref().unwrap().clone(),
                target: row
                    .iter()
                    .map(|v| (v.max(0.) / total) as f32)
                    .collect::<Vec<_>>()
                    .into(),
                weight: total,
            })
        })
        .collect()
}
