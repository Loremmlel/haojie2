//! 对照深搜：先等量比较根命令，再用新增回报修正两个决赛命令的相对概率。
use super::{Node, Supervision, sum_f64};
use crate::learning::random::Random;
use indexmap::IndexMap;
use serde::Serialize;

#[derive(Default)]
pub(super) struct Comparison {
    pub(super) proposed_paths: usize,
    pub(super) guide: Option<Vec<(usize, usize)>>,
    pub(super) prefix_pair: Option<PrefixPair>,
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
    after_reply: usize,
    terminals: usize,
    unfinished: Vec<(usize, usize)>,
    pub(super) turn_pairs: usize,
    pub(super) screen: Vec<f64>,
    pub(super) screen_seed: Option<u32>,
}

struct ReplyCheck {
    seeds: [u32; 2],
    values: [Option<f64>; 4],
    next: usize,
}

#[derive(Clone, Copy, Serialize)]
pub struct PrefixPair {
    prefix: usize,
    pub depth: usize,
    pub options: usize,
    choices: [usize; 2],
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
    pub tree_after_reply: usize,
    pub tree_terminals: usize,
    pub turn_search: bool,
    pub screen_candidates: usize,
    pub prefix_pair: Option<PrefixPair>,
}

impl Comparison {
    pub(super) fn propose_sibling(
        &mut self,
        root: &Node,
        rng: &mut Random,
    ) -> Result<bool, String> {
        let path = &root.edges[0].paths[0].1;
        let choices: Vec<_> = path
            .iter()
            .enumerate()
            .filter(|(_, (p, _))| root.prefixes[p].next.len() > 1)
            .collect();
        if choices.is_empty() {
            return Ok(false);
        }
        let pick = if choices.len() == 1 {
            0
        } else {
            rng.choice(&vec![1.; choices.len()])?
        };
        let (depth, &(prefix, original)) = choices[pick];
        let branch = &root.prefixes[&prefix];
        let mut proposal = branch
            .proposal
            .clone()
            .unwrap_or_else(|| branch.prior.clone());
        proposal[original] = 0.;
        let sibling = rng.choice(&proposal)?;
        let mut guide = path[..depth].to_vec();
        guide.push((prefix, sibling));
        self.guide = Some(guide);
        self.prefix_pair = Some(PrefixPair {
            prefix,
            depth,
            options: proposal.len(),
            choices: [original, sibling],
        });
        Ok(true)
    }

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
    pub(super) fn observe(
        &mut self,
        action: usize,
        value: f64,
        depth: usize,
        plies: f64,
        terminal: bool,
    ) {
        self.depth_sum += depth;
        self.max_depth = self.max_depth.max(depth);
        self.later_ply += usize::from(plies >= 1.);
        self.after_reply += usize::from(plies >= 2.);
        self.terminals += usize::from(terminal);
        if self.returns.len() <= action {
            self.returns.resize_with(action + 1, Vec::new);
        }
        if self.turn_pairs > 0 && plies < 2. && !terminal {
            self.unfinished.push((action, self.returns[action].len()));
        }
        self.returns[action].push(value);
    }

    pub(super) fn seed(&mut self, visits: usize, rng: &mut Random) -> u32 {
        // 第 n 次访问共用一个独立模拟种子，只配对根跃迁，不读取正式游戏 RNG。
        while visits >= self.root_seeds.len() {
            self.root_seeds.push(rng.simulation_seed());
        }
        self.root_seeds[visits]
    }

    pub(super) fn incumbent(&mut self, root: &Node) -> usize {
        let edges = &root.edges;
        // 分层逐项贪心只提供候选。完整命令的联合概率（含已知别名）决定真正的网络基准。
        *self.incumbent.get_or_insert_with(|| {
            (0..edges.len())
                .reduce(|x, y| {
                    if edges[y].prior > edges[x].prior {
                        y
                    } else {
                        x
                    }
                })
                .unwrap()
        })
    }

    pub(super) fn select(&mut self, root: &Node, budget: usize) -> usize {
        let edges = &root.edges;
        let a = self.incumbent(root);
        if edges.len() < 2 {
            return 0;
        }
        if self.turn_pairs > 0 {
            // 两个不同的完整命令各占一臂。A 始终按合并别名后的联合先验确定。
            let b = if self.screen.is_empty() {
                1 - a
            } else {
                (0..edges.len())
                    .filter(|&i| i != a)
                    .reduce(|x, y| {
                        if self.screen[y] > self.screen[x] {
                            y
                        } else {
                            x
                        }
                    })
                    .unwrap()
            };
            self.finalists = Some((b, [0, 0]));
            return if edges[a].visits <= edges[b].visits {
                a
            } else {
                b
            };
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

    pub(super) fn quiet(&self, threshold: f64) -> bool {
        self.finalists.is_none_or(|(b, _)| {
            (self.screen[b] - self.screen[self.incumbent.unwrap()]).abs() < threshold
        })
    }

    pub(super) fn first_pair_inconclusive(&self) -> bool {
        self.turn_pairs == 2
            && self.finalists.is_some_and(|(b, _)| {
                !self.unfinished.is_empty()
                    || self.returns[self.incumbent.unwrap()][0] == self.returns[b][0]
            })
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
            tree_after_reply: self.after_reply,
            tree_terminals: self.terminals,
            turn_search: self.turn_pairs > 0,
            screen_candidates: self.screen.len(),
            prefix_pair: None,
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
        if let Some(mut split) = self.prefix_pair {
            let at = |edge: &super::Edge| {
                let [(_, path)] = edge.paths.as_slice() else {
                    return None;
                };
                path.get(split.depth)
                    .filter(|(p, _)| *p == split.prefix)
                    .map(|(_, i)| *i)
            };
            if let (Some(i), Some(j)) = (at(&root.edges[a]), at(&root.edges[b]))
                && i != j
            {
                split.choices = [i, j];
                note.prefix_pair = Some(split);
            }
        }
        let a_values = &self.returns.get(a).map_or(&[][..], Vec::as_slice)[start[0]..];
        let b_values = &self.returns.get(b).map_or(&[][..], Vec::as_slice)[start[1]..];
        let n = a_values.len().min(b_values.len());
        note.paired = n;
        let pa = root.edges[a].prior;
        let pb = root.edges[b].prior;
        note.before = pb / (pa + pb);
        note.after = note.before;
        if self.turn_pairs > 0 {
            let deltas: Vec<_> = (0..n)
                .filter(|i| {
                    !self.unfinished.contains(&(a, *i)) && !self.unfinished.contains(&(b, *i))
                })
                .map(|i| b_values[i] - a_values[i])
                .collect();
            note.reply_attempted = n > 0;
            note.reply_pairs = deltas.len();
            note.paired = deltas.len();
            if deltas.len() < 2 {
                return note;
            }
            note.advantage = sum_f64(&deltas) / deltas.len() as f64;
            note.reply_advantage = note.advantage;
            // 只教两个独立未来都支持的方向。中止的一臂没有可比较的回报。
            note.taught =
                note.advantage.abs() >= 0.05 && deltas.iter().all(|d| d * note.advantage > 0.);
            if note.taught {
                let better = note.advantage > 0.;
                note.preferred = if better { b } else { a };
                let step = (0.25 + note.advantage.abs()).min(0.75);
                note.after = (1. - step) * note.before + step * f64::from(better);
            }
            return note;
        }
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
    if let Some(split) = note.prefix_pair {
        // 只对实测分岔训练相对概率。共同祖先无需重教，前面各层的微小到达概率也不缩小这项信用。
        let [i, j] = split.choices;
        let branch = &root.prefixes[&split.prefix];
        let before = branch.prior[j] / (branch.prior[i] + branch.prior[j]).max(1e-300);
        let step = (0.25 + note.advantage.abs()).min(0.75);
        let after = (1. - step) * before + step * f64::from(note.advantage > 0.);
        let data = branch.options.as_ref().unwrap();
        let width = data.len() / branch.next.len();
        let options = [
            &data[i * width..(i + 1) * width],
            &data[j * width..(j + 1) * width],
        ]
        .concat();
        return vec![Supervision {
            options: options.into(),
            target: vec![(1. - after) as f32, after as f32].into(),
            weight: 1.,
        }];
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{
        ffi::Info,
        search::{Edge, Prefix},
    };

    #[test]
    fn sibling_test_can_choose_each_level_and_credits_only_the_tested_options() {
        let mut root = Node::new(Info {
            id: 0,
            actor: 1,
            ply: 1.,
            winner: None,
            key: crate::learning::ffi::StateKey::new(vec![0]),
            metrics: [0.; 4],
        });
        for (id, prior) in [(0, vec![0.01, 0.99]), (1, vec![0.2, 0.3, 0.5])] {
            let options = prior
                .iter()
                .enumerate()
                .flat_map(|(i, _)| vec![i as f32; crate::learning::encoding::OPTION_WIDTH])
                .collect::<Vec<_>>();
            let n = prior.len();
            root.prefixes.insert(
                id,
                Prefix {
                    next: (0..n).collect(),
                    options: Some(options.into()),
                    prior,
                    proposal: None,
                    remaining: vec![1.; n],
                },
            );
        }
        let edge = |p, path| Edge {
            child: None,
            command: crate::model::Command::new("end"),
            prior: p,
            visits: 0,
            total: 0.,
            paths: vec![(p, path)],
        };
        root.edges.push(edge(0.002, vec![(0, 0), (1, 0)]));
        let mut rng = crate::learning::random::testing();
        let mut levels = std::collections::HashSet::new();
        let mut c = Comparison {
            turn_pairs: 2,
            ..Default::default()
        };
        for _ in 0..64 {
            assert!(c.propose_sibling(&root, &mut rng).unwrap());
            levels.insert(c.prefix_pair.unwrap().depth);
            if levels.len() == 2 && c.prefix_pair.unwrap().depth == 1 {
                break;
            }
        }
        assert_eq!(levels.len(), 2);
        let b = c.guide.clone().unwrap();
        assert_eq!(b[0], (0, 0));
        assert_ne!(b[1], (1, 0));
        root.edges.push(edge(0.001, b.clone()));
        c.select(&root, 4);
        for _ in 0..2 {
            c.observe(0, -0.3, 3, 2., false);
            c.observe(1, 0.3, 3, 2., false);
        }
        let note = c.evidence(&root, false);
        let rows = targets(&root, &note);
        assert!(note.taught && note.preferred == 1);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].weight, 1.);
        assert_eq!(rows[0].target.len(), 2);
        assert!(rows[0].target[1] > 0.75);
        let size = crate::learning::encoding::OPTION_WIDTH;
        assert_eq!(rows[0].options.len(), 2 * size);
        assert_eq!(rows[0].options[0], 0.);
        assert_eq!(rows[0].options[size], b[1].1 as f32);
    }
}
