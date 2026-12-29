//! 优先在同版本内拼批。已绑定的冻结小批可按行并行执行，未绑定的新根只在出队时取得发布号。
use super::{Queues, RequestEnvelope, Take, packing};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const BATCH_WAIT: Duration = Duration::from_millis(2);
const SINGLE_WAIT: Duration = Duration::from_millis(8);
const FAIR_WAIT: Duration = Duration::from_millis(200);
const SMALL_BOARD: usize = 48;
const MIN_SMALL: usize = 8;
const MIN_LARGE: usize = 5;
// 与训练端 SMALL_FROZEN_BATCH 一致。大小批共用冻结图槽，仅小批出队设置复用提示。
const SMALL_FROZEN_BATCH: usize = 3;

#[derive(Clone, Default, serde::Serialize)]
struct BatchGroup {
    wait_ns: u64,
    sizes: BTreeMap<usize, u64>,
}

/// 出队原因互斥。兼容旧版总直方图的 32+ 末桶，各来源另存实际批量。
#[derive(Clone, Default, serde::Serialize)]
pub(super) struct Report {
    calls: u64,
    empty: u64,
    wake: u64,
    prefetch: u64,
    drain: u64,
    full: u64,
    age_deadline: u64,
    caller_deadline: u64,
    pub lock_ns: u64,
    pub wait_ns: u64,
    available: u64,
    taken: u64,
    remaining: u64,
    oldest_age_ns: u64,
    oldest_age_max_ns: u64,
    sizes: [u64; 32],
    groups: BTreeMap<&'static str, BatchGroup>,
    mixed_batches: u64,
    mixed_requests: u64,
    mixed_groups: u64,
}

impl Report {
    // 在归还离群请求和首次根绑定之后计费。返回请求等待总和，不能用最老请求代替整批。
    pub fn record(
        &mut self,
        plan: &Plan,
        held: &[RequestEnvelope],
        now: Instant,
        available: usize,
        wake: bool,
    ) -> u64 {
        let count = held.len();
        let mut wait = 0;
        let mut oldest = 0;
        for request in held {
            let age = now.duration_since(request.at).as_nanos() as u64;
            wait += age;
            oldest = oldest.max(age);
        }
        self.calls += 1;
        self.available += available as u64;
        self.taken += count as u64;
        self.remaining += (available - count) as u64;
        self.oldest_age_ns += oldest;
        self.oldest_age_max_ns = self.oldest_age_max_ns.max(oldest);
        if let Some(first) = held.first() {
            self.sizes[count.min(32) - 1] += 1;
            let name = if first.model == plan.published {
                "published"
            } else if count <= SMALL_FROZEN_BATCH {
                "frozen_small"
            } else {
                "frozen_large"
            };
            let group = self.groups.entry(name).or_default();
            group.wait_ns += wait;
            *group.sizes.entry(count).or_default() += 1;
            let switches = held
                .windows(2)
                .filter(|pair| pair[0].model != pair[1].model)
                .count();
            if switches > 0 {
                self.mixed_batches += 1;
                self.mixed_requests += count as u64;
                self.mixed_groups += switches as u64 + 1;
            }
        } else {
            self.empty += 1;
        }
        if plan.mode == Take::Drain {
            self.drain += 1;
        } else if wake && count == 0 {
            self.wake += 1;
        } else if plan.mode == Take::Prefetch && count > 0 {
            self.prefetch += 1;
        } else if count >= plan.threshold {
            self.full += 1;
        } else if count > 0 {
            self.age_deadline += 1;
        } else {
            self.caller_deadline += 1;
        }
        wait
    }
}

pub(super) struct Plan {
    published: i64,
    pub(super) threshold: usize,
    mode: Take,
    training: bool,
    pub(super) graph_batches: bool,
}

impl Plan {
    pub(super) fn new(
        published: i64,
        maximum: usize,
        live: usize,
        mode: Take,
        training: bool,
    ) -> Self {
        let threshold = maximum.min(live.div_ceil(2));
        Self {
            published,
            threshold: if training {
                threshold.min(32)
            } else {
                threshold
            },
            mode,
            training: training && mode != Take::Drain,
            graph_batches: false,
        }
    }
}

impl Queues {
    // 新根与已绑定的当前版是唯一可合并的两个队列，无需每次轮询重建版本表。
    fn published_group(&self, version: i64) -> Option<(usize, Instant)> {
        [-1, version]
            .into_iter()
            .filter_map(|key| self.requests.get(&key))
            .map(|q| (q.len(), q[0].at))
            .reduce(|(a, t), (b, u)| (a + b, t.min(u)))
    }

    pub(super) fn select(
        &self,
        plan: &Plan,
        now: Instant,
        deadline: Instant,
    ) -> (Option<(i64, usize)>, Instant) {
        let current = self.published_group(plan.published);
        let size = current.map_or(0, |(n, _)| n);
        let mut wake = deadline;
        let mut release_current = false;
        let mut best = None;
        let mut consider = |version, count, at: Instant, wait, early: bool| {
            let age = now.saturating_duration_since(at);
            // 冻结槽可提前再发一次。超龄队列、发布大批和已就绪的更大批次仍优先。
            let reuse = plan.training
                && version != plan.published
                && count <= SMALL_FROZEN_BATCH
                && self.frozen_reuse == Some(version);
            if plan.mode != Take::Drain && !early && !reuse && count < plan.threshold && age < wait
            {
                wake = wake.min(at + wait);
                return;
            }
            // 排队过久时按绝对年龄先行，不能让连续发布批饿死历史席。
            let overdue = if plan.training && age >= FAIR_WAIT / 2 {
                age
            } else {
                Duration::ZERO
            };
            let prefer = plan.training && version == plan.published && count >= 8;
            let rank = (
                age.as_millis() / FAIR_WAIT.as_millis(),
                overdue,
                prefer,
                count,
                reuse,
                age,
            );
            if best.is_none_or(|(old, _)| rank >= old) {
                best = Some((rank, (version, count)));
            }
        };
        for (&version, q) in &self.requests {
            if version == -1 || version == plan.published {
                continue;
            }
            // 只在还有可重叠工作时延长冻结单行的等待。空闲时及时回包。
            let wait =
                if plan.training && q.len() == 1 && (plan.mode == Take::Prefetch || size >= 4) {
                    SINGLE_WAIT
                } else {
                    BATCH_WAIT
                };
            let at = q[0].at;
            release_current |= q.len() >= plan.threshold || now >= at + SINGLE_WAIT;
            consider(version, q.len(), at, wait, false);
        }
        if let Some((count, at)) = current {
            let early = plan.training && count >= 8 && release_current;
            consider(plan.published, count, at, BATCH_WAIT, early);
        }
        (best.map(|(_, group)| group), wake)
    }

    pub(super) fn take_group(
        &mut self,
        plan: &Plan,
        version: i64,
        count: usize,
        held: &mut Vec<RequestEnvelope>,
    ) {
        for _ in 0..count {
            let key = if version == plan.published
                && let Some(first) = self.requests.get(&-1)
                && self
                    .requests
                    .get(&version)
                    .is_none_or(|q| first[0].at < q[0].at)
            {
                -1
            } else {
                version
            };
            let q = self.requests.get_mut(&key).unwrap();
            held.push(q.pop_front().unwrap());
            if q.is_empty() {
                self.requests.swap_remove(&key);
            }
        }
        // 两侧都有足够工作才分批，始终保留队首所属的一侧。另一侧按原队列、
        // 原时间和原顺序归还；期间发布换版时，未绑定根仍能跟随新版本。
        if plan.training && version == plan.published && count >= MIN_SMALL + MIN_LARGE {
            let small = |r: &RequestEnvelope| r.request.bundle.relation_shape[0] <= SMALL_BOARD;
            let n = held.iter().filter(|r| small(r)).count();
            if n >= MIN_SMALL && count - n >= MIN_LARGE {
                let first = small(&held[0]);
                // 只填发布版大局图本就要执行的空行。记录跨度不增加，不能整组放下则仍按原顺序退队。
                let fits =
                    plan.graph_batches && !first && packing::graph_rows(count - n) >= count && {
                        let records = held
                            .iter()
                            .filter(|r| !small(r))
                            .map(|r| r.request.bundle.owners.len())
                            .max()
                            .unwrap()
                            .next_multiple_of(8);
                        records <= 512
                            && held.iter().all(|r| {
                                r.request.bundle.relation_shape[0] <= 128
                                    && r.request.bundle.owners.len() <= records
                            })
                    };
                if !fits {
                    let rest: Vec<_> = held.extract_if(.., |r| small(r) != first).collect();
                    for row in rest.into_iter().rev() {
                        self.requests.entry(row.model).or_default().push_front(row);
                    }
                }
            }
        }
        if !plan.training {
            self.frozen_reuse = None;
        } else if version != plan.published && count <= SMALL_FROZEN_BATCH {
            self.frozen_reuse = (self.frozen_reuse != Some(version)).then_some(version);
        }
        for request in held {
            request.model = version;
        }
    }

    // 冻结队首已经按原有期限出队。只用已就绪的其他冻结小组填充 4/8 行图，
    // 不额外等待、不拆同版本队列，不给新根提前绑权重。权重与动作头按行交接。
    pub(super) fn combine_frozen(
        &mut self,
        plan: &Plan,
        maximum: usize,
        held: &mut Vec<RequestEnvelope>,
    ) {
        let first = held[0].model;
        if !plan.training || first == plan.published || held.len() > 2 || maximum < 4 {
            return;
        }
        let mut ready = Vec::new();
        let mut total = held.len();
        for (&version, q) in &self.requests {
            if version >= 0 && version != plan.published && version != first && q.len() <= 2 {
                ready.push((q[0].at, version, q.len()));
                total += q.len();
            }
        }
        if total < 4 {
            return;
        }
        let limit = if total >= 7 && maximum >= 8 { 8 } else { 4 };
        ready.sort_unstable();
        for (_, version, count) in ready {
            if held.len() + count > limit {
                continue;
            }
            held.extend(self.requests.swap_remove(&version).unwrap());
            if held.len() == limit {
                break;
            }
        }
        self.frozen_reuse = None;
    }
}
