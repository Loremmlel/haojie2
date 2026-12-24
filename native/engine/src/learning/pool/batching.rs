//! 只在同一实际版本内拼批。未绑定的新根直到真正出队才取得发布号。
use super::{Queues, RequestEnvelope, Take};
use std::time::{Duration, Instant};

const BATCH_WAIT: Duration = Duration::from_millis(2);
const BATCH_WAIT_HIGH: Duration = Duration::from_millis(6);
const PREFETCH_WAIT_HIGH: Duration = Duration::from_millis(12);
const SINGLE_WAIT: Duration = Duration::from_millis(8);
const SINGLE_WAIT_HIGH: Duration = Duration::from_millis(24);
const FAIR_WAIT: Duration = Duration::from_millis(200);
const SMALL_BOARD: usize = 48;
const MIN_SMALL: usize = 8;
const MIN_LARGE: usize = 5;
const MIN_SMALL_HIGH: usize = 16;
const MIN_LARGE_HIGH: usize = 12;
// 与训练端 SMALL_FROZEN_BATCH 一致。更大的冻结批借主图，不覆盖小批槽。
const SMALL_FROZEN_BATCH: usize = 3;

pub(super) struct Plan {
    published: i64,
    pub(super) threshold: usize,
    mode: Take,
    training: bool,
    high_batch: bool,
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
        // 推理批量不超过 64 时沿用 32 上限；大批量高并发场景按配置放开，避免过早放出小批。
        let high_batch = training && mode != Take::Drain && maximum > 64;
        let cap = if maximum <= 64 { 32 } else { maximum };
        Self {
            published,
            threshold: if training {
                threshold.min(cap)
            } else {
                threshold
            },
            mode,
            training: training && mode != Take::Drain,
            high_batch,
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
        // 高并发大批量模式下，预取期 GPU 已在忙，允许攒到足够规模或等满更宽窗口再发。
        let ready_threshold = if plan.high_batch {
            plan.threshold.min(48)
        } else {
            plan.threshold
        };
        let current_wait = if plan.high_batch {
            if plan.mode == Take::Prefetch {
                PREFETCH_WAIT_HIGH
            } else {
                BATCH_WAIT_HIGH
            }
        } else {
            BATCH_WAIT
        };
        let single_wait = if plan.high_batch {
            SINGLE_WAIT_HIGH
        } else {
            SINGLE_WAIT
        };
        let early_min = if plan.high_batch { 32 } else { 8 };
        let mut consider = |version, count, at: Instant, wait, early: bool| {
            let age = now.saturating_duration_since(at);
            // 冻结槽可提前再发一次。超龄队列、发布大批和已就绪的更大批次仍优先。
            let reuse = plan.training
                && version != plan.published
                && count <= SMALL_FROZEN_BATCH
                && self.frozen_reuse == Some(version);
            let min_ready = if version == plan.published {
                ready_threshold
            } else {
                plan.threshold
            };
            if plan.mode != Take::Drain && !early && !reuse && count < min_ready && age < wait {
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
                    single_wait
                } else if plan.high_batch {
                    BATCH_WAIT_HIGH
                } else {
                    BATCH_WAIT
                };
            let at = q[0].at;
            release_current |= q.len() >= plan.threshold || now >= at + single_wait;
            consider(version, q.len(), at, wait, false);
        }
        if let Some((count, at)) = current {
            let early = plan.training && count >= early_min && release_current;
            consider(plan.published, count, at, current_wait, early);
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
        let (min_small, min_large) = if plan.high_batch {
            (MIN_SMALL_HIGH, MIN_LARGE_HIGH)
        } else {
            (MIN_SMALL, MIN_LARGE)
        };
        if plan.training && version == plan.published && count >= min_small + min_large {
            let small = |r: &RequestEnvelope| r.request.bundle.relation_shape[0] <= SMALL_BOARD;
            let n = held.iter().filter(|r| small(r)).count();
            if n >= min_small && count - n >= min_large {
                let first = small(&held[0]);
                let rest: Vec<_> = held.extract_if(.., |r| small(r) != first).collect();
                for row in rest.into_iter().rev() {
                    self.requests.entry(row.model).or_default().push_front(row);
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
}
