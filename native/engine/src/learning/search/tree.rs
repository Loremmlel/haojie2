//! 根候选的逐轮预算与可随正式确定性后继下移的边统计。
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Stats {
    pub visits: u64,
    pub total: f64,
    pub child: Option<String>,
}
impl Stats {
    pub fn q(&self, fallback: f64) -> f64 {
        if self.visits == 0 {
            fallback
        } else {
            self.total / self.visits as f64
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct Tree {
    pub budget: (usize, usize, usize, bool, u64),
    pub root: String,
    pub version: i64,
    pub(super) nodes: BTreeMap<String, BTreeMap<String, Stats>>,
}
impl Tree {
    pub fn descend(&mut self, command: &str, actual: String, same_ply: bool) {
        let child = self
            .nodes
            .get(&self.root)
            .and_then(|edges| edges.get(command))
            .and_then(|s| s.child.as_ref());
        // 跨回合后两 ply 的估值边界前移，旧访问数与 Q 不再属于当前视野。
        if !same_ply || child != Some(&actual) {
            self.nodes.clear();
        } else {
            let mut keep = HashSet::new();
            let mut todo = vec![actual.clone()];
            while let Some(key) = todo.pop() {
                if keep.insert(key.clone())
                    && let Some(edges) = self.nodes.get(&key)
                {
                    todo.extend(edges.values().filter_map(|s| s.child.clone()));
                }
            }
            self.nodes.retain(|k, _| keep.contains(k));
        }
        self.root = actual;
    }
}

pub(super) struct Halving {
    active: Vec<usize>,
    remaining: usize,
    quota: usize,
    used: usize,
}
impl Halving {
    pub const MAX_CANDIDATES: usize = 16;
    pub fn candidates(budget: usize) -> usize {
        [Self::MAX_CANDIDATES, 8, 4, 2, 1]
            .into_iter()
            .find(|&k| 2 * k - 2 <= budget)
            .unwrap()
    }
    pub fn new(n: usize, budget: usize) -> Self {
        let mut plan = Self {
            active: (0..n).collect(),
            remaining: budget,
            quota: 0,
            used: 0,
        };
        plan.allocate();
        plan
    }
    fn allocate(&mut self) {
        let n = self.active.len();
        let rounds = n.next_power_of_two().trailing_zeros().max(1) as usize;
        // 先给后续每一轮保留覆盖幸存者所需的最小访问数。
        let mut later = 0;
        let mut k = n;
        while k > 2 {
            k = k.div_ceil(2);
            later += k;
        }
        self.quota = (self.remaining / rounds)
            .max(n)
            .min(self.remaining.saturating_sub(later).max(1))
            .min(self.remaining);
        self.used = 0;
    }
    // 只有同轮内的下一席已经确定。跨轮前必须等回传后重新排序。
    pub(super) fn next_in_round(&self) -> Option<usize> {
        (self.used < self.quota && self.active.len() > 1)
            .then(|| self.active[self.used % self.active.len()])
    }
    pub fn next(&mut self, reserved: Option<usize>, rank: impl Fn(usize) -> f64) -> Option<usize> {
        if self.used == self.quota {
            // 中间轮为停手组保留一个访问名额，其余名额按原分数分配。
            let seat = reserved.filter(|_| self.remaining > 0);
            self.active.sort_by(|&a, &b| {
                (Some(b) == seat)
                    .cmp(&(Some(a) == seat))
                    .then_with(|| rank(b).total_cmp(&rank(a)))
            });
            self.active.truncate(self.active.len().div_ceil(2));
            self.allocate();
        }
        if self.remaining == 0 {
            return None;
        }
        let edge = self.active[self.used % self.active.len()];
        self.used += 1;
        self.remaining -= 1;
        Some(edge)
    }
    pub fn winner(&self) -> usize {
        self.active[0]
    }
    pub fn finalists(&self) -> Option<[usize; 2]> {
        (self.remaining == 0 && self.active.len() == 2).then(|| [self.active[0], self.active[1]])
    }
}
