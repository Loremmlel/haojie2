//! 只在同一实际版本内拼批。未绑定的新根直到真正出队才取得发布号。
use super::{Queues, RequestEnvelope, Take, packing};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const BATCH_WAIT: Duration = Duration::from_millis(2);
const BATCH_WAIT_HIGH: Duration = Duration::from_millis(16);
const PREFETCH_WAIT_HIGH: Duration = Duration::from_millis(24);
const FROZEN_WAIT_HIGH: Duration = Duration::from_millis(40);
const SINGLE_WAIT: Duration = Duration::from_millis(8);
const SINGLE_WAIT_HIGH: Duration = Duration::from_millis(60);
const READY_FROZEN_HIGH: usize = 12;
const FAIR_WAIT: Duration = Duration::from_millis(200);
const SMALL_BOARD: usize = 48;
const MIN_SMALL: usize = 8;
const MIN_LARGE: usize = 5;
const MIN_SMALL_HIGH: usize = 24;
const MIN_LARGE_HIGH: usize = 16;
// 高并发大批量模式下仅在批规模足够大（>= 40）且存在明显轻重分层时才拆批：
// 避开中后期 N≈80 分布腹部，优先剥离重记录残局（M>192）或极轻开局（N<=48, M<=128）。
const SHAPE_TIERS_HIGH: [(usize, usize); 2] = [(packing::GRAPH_MAX_N, 192), (48, 128)];
// 与训练端 SMALL_FROZEN_BATCH 一致。更大的冻结批借主图，不覆盖小批槽。
const SMALL_FROZEN_BATCH: usize = 3;

// 按 TPU 常见的实体和记录容量分组。超长实体和超长记录分开，避免两种离群行相乘。
fn tpu_group(row: &RequestEnvelope) -> (usize, usize) {
    let input = &row.request.bundle;
    match (input.relation_shape[0], input.owners.len()) {
        (0..=32, 0..=48) => (32, 48),
        (0..=64, 0..=128) => (64, 128),
        (65..=96, 0..=128) => (96, 128),
        (n, m) => (
            match n {
                0..=128 => 128,
                129..=144 => 144,
                _ => n.next_power_of_two(),
            },
            m.max(256).next_power_of_two(),
        ),
    }
}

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
    high_batch: bool,
    pub(super) tpu: bool,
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
            tpu: false,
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
            // 冻结小槽复用在低并发主线（<=64）保留；高并发下有多历史版本且已有独立冻结分桶槽，
            // 禁用 0ms 连续复发，避免 published 刚清空瞬间连刷 1~3 条冻结碎片批。
            let reuse = plan.training
                && !plan.high_batch
                && version != plan.published
                && count <= SMALL_FROZEN_BATCH
                && self.frozen_reuse == Some(version);
            let min_ready = if plan.high_batch {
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
            // 高并发多版本下不因 published 瞬时清空（size < 8）就把冻结小批等待窗口骤降到短窗口，
            // 防止 1~3 条冻结小批趁空窗连发；仅在已攒够 12 条成批时按常规批量窗口放行。
            let wait = if plan.high_batch {
                if q.len() <= SMALL_FROZEN_BATCH {
                    single_wait
                } else if q.len() < READY_FROZEN_HIGH {
                    FROZEN_WAIT_HIGH
                } else {
                    BATCH_WAIT_HIGH
                }
            } else if plan.training && q.len() == 1 && (plan.mode == Take::Prefetch || size >= 4) {
                single_wait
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
        // 保存前排空队列时也要沿用 TPU 分组，避免这一批才首次编译混合长宽的程序。
        let group_tpu = plan.tpu && (plan.training || plan.mode == Take::Drain);
        let mut deferred = Vec::new();
        let mut target = None;
        while held.len() < count {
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
            let Some(q) = self.requests.get_mut(&key) else {
                break;
            };
            let row = q.pop_front().unwrap();
            if q.is_empty() {
                self.requests.swap_remove(&key);
            }
            if group_tpu {
                // 保留全队最老的一行，越过异形请求向后补齐本批。退回的新根仍未绑定版本。
                let mut shape = tpu_group(&row);
                // 冻结版本只剩一小批时，拆开仍会各自补到 8 行。只在常规尺寸内合并。
                if version != plan.published && count <= 8 && shape.0 <= 128 && shape.1 <= 256 {
                    shape = (128, 256);
                }
                if *target.get_or_insert(shape) != shape {
                    deferred.push(row);
                    continue;
                }
            }
            held.push(row);
        }
        // 同一版本的队首桶未满时，把能装入原图的较短行放到已有的填充位置。
        // 仍先送最早的一行，不跨版本，也不拓宽实体或记录跨度。
        if group_tpu && !deferred.is_empty() && !held.is_empty() && held.len() < count {
            let padded = [8, 24, 48, 64, 96]
                .into_iter()
                .find(|&n| n >= held.len())
                .unwrap_or(count)
                .min(count);
            if padded > held.len() {
                let (n, m) = held.iter().fold((0, 0), |(n, m), item| {
                    let input = &item.request.bundle;
                    (n.max(input.relation_shape[0]), m.max(input.owners.len()))
                });
                let fits = |item: &mut RequestEnvelope| {
                    let input = &item.request.bundle;
                    input.relation_shape[0] <= n && input.owners.len() <= m
                };
                held.extend(deferred.extract_if(.., fits).take(padded - held.len()));
            }
        }
        for row in deferred.into_iter().rev() {
            self.requests.entry(row.model).or_default().push_front(row);
        }
        // GPU 按图上限拆分。
        // 始终保留队首所属一侧，确保离群请求到达队首时立即出队，不会饿死。
        if plan.training && !plan.tpu && held.len() >= 2 {
            let regular = |r: &RequestEnvelope| {
                let bundle = &r.request.bundle;
                packing::graphable(bundle.relation_shape[0], bundle.owners.len())
            };
            let n_in = held.iter().filter(|r| regular(r)).count();
            if n_in > 0 && n_in < held.len() {
                let first = regular(&held[0]);
                let rest: Vec<_> = held.extract_if(.., |r| regular(r) != first).collect();
                for row in rest.into_iter().rev() {
                    self.requests.entry(row.model).or_default().push_front(row);
                }
            }
        }
        // 两侧都有足够工作才分批，始终保留队首所属的一侧。另一侧按原队列、
        // 原时间和原顺序归还；期间发布换版时，未绑定根仍能跟随新版本。
        let kept = held.len();
        if !plan.tpu
            && plan.high_batch
            && version == plan.published
            && kept >= MIN_SMALL_HIGH + MIN_LARGE_HIGH
        {
            for &(max_n, max_m) in &SHAPE_TIERS_HIGH {
                let light = |r: &RequestEnvelope| {
                    r.request.bundle.relation_shape[0] <= max_n
                        && r.request.bundle.owners.len() <= max_m
                };
                let n_light = held.iter().filter(|r| light(r)).count();
                if n_light >= MIN_SMALL_HIGH && kept - n_light >= MIN_LARGE_HIGH {
                    let first = light(&held[0]);
                    let rest: Vec<_> = held.extract_if(.., |r| light(r) != first).collect();
                    for row in rest.into_iter().rev() {
                        self.requests.entry(row.model).or_default().push_front(row);
                    }
                    break;
                }
            }
        } else if plan.training
            && !plan.tpu
            && !plan.high_batch
            && version == plan.published
            && kept >= MIN_SMALL + MIN_LARGE
        {
            let small = |r: &RequestEnvelope| r.request.bundle.relation_shape[0] <= SMALL_BOARD;
            let n = held.iter().filter(|r| small(r)).count();
            if n >= MIN_SMALL && kept - n >= MIN_LARGE {
                let first = small(&held[0]);
                let rest: Vec<_> = held.extract_if(.., |r| small(r) != first).collect();
                for row in rest.into_iter().rev() {
                    self.requests.entry(row.model).or_default().push_front(row);
                }
            }
        }
        if !plan.training {
            self.frozen_reuse = None;
        } else if version != plan.published && held.len() <= SMALL_FROZEN_BATCH {
            self.frozen_reuse = (self.frozen_reuse != Some(version)).then_some(version);
        }
        for request in held {
            request.model = version;
        }
    }
}
