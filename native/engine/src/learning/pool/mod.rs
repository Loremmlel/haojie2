//! 单进程内固定归属线程池；工作线程之间只移动请求、结果与控制值。
mod ffi;
mod lane;
mod packing;

use crate::learning::{
    ffi::{Bundle, Options},
    search::{Reply, Request},
    timing::{self, Phase},
};
use lane::{Advanced, Lane};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone)]
enum Values {
    Floats(Arc<[f32]>),
    Integers(Arc<[i32]>),
}

#[derive(Clone)]
pub struct Array {
    values: Values,
    shape: Vec<usize>,
}
impl Array {
    fn floats(v: &Arc<[f32]>, shape: Vec<usize>) -> Self {
        Self {
            values: Values::Floats(v.clone()),
            shape,
        }
    }
    fn ints(v: &Arc<[i32]>, shape: Vec<usize>) -> Self {
        Self {
            values: Values::Integers(v.clone()),
            shape,
        }
    }
    fn bundle(b: &Bundle) -> Vec<Self> {
        let n = b.states.len() / 128;
        let m = b.owners.len();
        vec![
            Self::floats(&b.states, vec![n, 128]),
            Self::floats(&b.records, vec![m, 128]),
            Self::ints(&b.owners, vec![m]),
            Self::floats(
                &b.relations,
                vec![n, b.relation_shape[0], b.relation_shape[1]],
            ),
            Self::ints(&b.state_ids, vec![n, 3]),
            Self::ints(&b.record_ids, vec![m, 3]),
        ]
    }
    fn options(o: &Options, n: usize) -> Vec<Self> {
        use crate::learning::encoding::{ACTION_FEATURES, ACTION_IDS};
        vec![
            Self::floats(&o.features, vec![n, ACTION_FEATURES]),
            Self::ints(&o.ids, vec![n, ACTION_IDS]),
            Self::ints(&o.paths, vec![o.paths.len() / 4, 4]),
        ]
    }
}

struct Config {
    record_window: usize,
    workers: usize,
    games_per_worker: usize,
    simulations: usize,
    fast_simulations: usize,
    depth: usize,
    full_fraction: f64,
    temperature: f64,
    teacher_label_interval: u64,
    max_commands: u64,
    audit: bool,
    comparison: bool,
    reply_interval: u64,
    confirm_reversals: bool,
    turn_pairs: usize,
    turn_screen: f64,
    turn_candidates: usize,
    trajectory_fraction: f64,
    prefix_pair_fraction: f64,
    lazy_value: bool,
    profile: bool,
}
impl Config {
    fn read(v: &Value) -> Result<Self, String> {
        let result = Self {
            record_window: v["record_window"].as_u64().unwrap_or(1).clamp(1, 2) as usize,
            workers: v["workers"].as_u64().unwrap_or(4) as usize,
            games_per_worker: v["games_per_worker"].as_u64().unwrap_or(16) as usize,
            simulations: v["simulations"].as_u64().unwrap_or(64) as usize,
            fast_simulations: v["fast_simulations"].as_u64().unwrap_or(16) as usize,
            depth: v["depth"].as_u64().unwrap_or(16) as usize,
            full_fraction: v["full_fraction"].as_f64().unwrap_or(0.25),
            temperature: v["temperature"].as_f64().unwrap_or(1.),
            teacher_label_interval: v["teacher_label_interval"].as_u64().unwrap_or(16),
            max_commands: v["max_commands"].as_u64().unwrap_or(20000),
            audit: v["audit"].as_bool().unwrap_or(false),
            comparison: v["recipe"] == "comparison",
            reply_interval: v["reply_interval"].as_u64().unwrap_or(256),
            confirm_reversals: v["confirm_reversals"] == 1,
            turn_pairs: v["turn_pairs"].as_u64().unwrap_or(0) as usize,
            turn_screen: v["turn_screen"].as_f64().unwrap_or(0.),
            turn_candidates: v["turn_candidates"].as_u64().unwrap_or(4) as usize,
            trajectory_fraction: v["trajectory_fraction"].as_f64().unwrap_or(0.),
            prefix_pair_fraction: v["prefix_pair_fraction"].as_f64().unwrap_or(0.),
            lazy_value: v["lazy_value"] == true,
            profile: std::env::var("HAOJIE_PROFILE").is_ok_and(|v| v == "1"),
        };
        if !(0. ..=1.).contains(&result.trajectory_fraction)
            || !(0. ..=1.).contains(&result.prefix_pair_fraction)
            || !(2..=64).contains(&result.turn_candidates)
            || result.workers == 0
            || result.games_per_worker == 0
            || result.depth == 0
            || result.max_commands == 0
            || !(0. ..=1.).contains(&result.full_fraction)
            || result.temperature < 0.
        {
            return Err("原生池配置无效".into());
        }
        Ok(result)
    }
}

struct Record {
    metadata: Value,
    arrays: Vec<Array>,
}
struct RequestEnvelope {
    id: u64,
    lane: usize,
    game_id: u64,
    step: u64,
    model: i64,
    request: Request,
    at: Instant,
    replied: bool,
    retained: Vec<[u64; 2]>,
}
type BatchKey = (i64, u32);

fn bound_key((model, kind): BatchKey, published: i64) -> BatchKey {
    (if model == -1 { published } else { model }, kind)
}

const BATCH_WAIT: Duration = Duration::from_micros(500);
/// 满批、到期或排空的组同时出队；未绑定的新根在取批时归入当前发布版本。
fn ready_groups(
    requests: impl Iterator<Item = (BatchKey, usize, Instant)>,
    batch: usize,
    now: Instant,
    flush: bool,
) -> (indexmap::IndexMap<BatchKey, usize>, bool) {
    let mut groups = indexmap::IndexMap::new();
    for (key, size, at) in requests {
        let (count, oldest) = groups.entry(key).or_insert((0, at));
        *count += size;
        *oldest = (*oldest).min(at);
    }
    let full = groups.values().any(|&(count, _)| count >= batch);
    (
        groups
            .into_iter()
            .filter_map(|(key, (count, at))| {
                (flush || count >= batch || now.duration_since(at) >= BATCH_WAIT)
                    .then_some((key, count))
            })
            .collect(),
        full,
    )
}
impl RequestEnvelope {
    fn arrays(&self) -> Vec<Array> {
        if let Some(bundle) = &self.request.bundle {
            Array::bundle(bundle)
        } else {
            Array::options(&self.request.options, self.request.option_count)
        }
    }
}

#[derive(Default)]
struct Queues {
    requests: indexmap::IndexMap<BatchKey, VecDeque<RequestEnvelope>>,
    wake_requests: bool,
    batching: Batching,
}
#[derive(Default)]
struct RecordQueue {
    records: VecDeque<Record>,
    wake_records: bool,
}

/// 只在诊断开启时累加；出队原因互斥，直方图末桶为 32 个及以上。
#[derive(Clone, Default, serde::Serialize)]
struct Batching {
    calls: u64,
    empty: u64,
    wake: u64,
    full: u64,
    age_deadline: u64,
    caller_deadline: u64,
    lock_ns: u64,
    wait_ns: u64,
    available: u64,
    taken: u64,
    remaining: u64,
    oldest_age_ns: u64,
    oldest_age_max_ns: u64,
    mixed_operations: u64,
    sizes: [u64; 32],
}
struct Shared {
    queues: Mutex<Queues>,
    changed: Condvar,
    records: Mutex<RecordQueue>,
    record_ready: Condvar,
    error: std::sync::OnceLock<String>,
    sequence: AtomicU64,
    requests_taken: AtomicU64,
    queue_nanoseconds: AtomicU64,
    tids: Vec<AtomicU64>,
}
impl Shared {
    fn fail(&self, error: String) {
        // 线程退出、回复失败和释放失败都可能接踵而至，诊断始终保留首错。
        let _ = self.error.set(error);
        self.queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_requests = true;
        self.records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_records = true;
        self.changed.notify_all();
        self.record_ready.notify_all();
    }
    fn failed(&self) -> bool {
        self.error.get().is_some()
    }
}

type Answer = mpsc::Sender<Result<Value, String>>;
enum Control {
    Assign(usize, Value, Answer),
    Replies(Vec<(usize, u64, Reply)>),
    Ack(usize),
    Pause,
    Resume,
    Inspect(bool, Answer),
    Stop,
}
struct Slot {
    lane: Lane,
    waiting: Option<u64>,
    record_pending: usize,
}

fn thread_id() -> u64 {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        unsafe { GetCurrentThreadId() as u64 }
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn gettid() -> i32;
        }
        unsafe { gettid() as u64 }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

fn worker(
    index: usize,
    receiver: mpsc::Receiver<Control>,
    shared: Arc<Shared>,
    config: Arc<Config>,
) {
    timing::initialize(config.profile);
    shared.tids[index].store(thread_id(), Ordering::Release);
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let mut slots: Vec<Option<Slot>> = (0..config.games_per_worker).map(|_| None).collect();
        let mut ready = VecDeque::new();
        let mut paused = false;
        loop {
            let mut controls: Vec<Control> = receiver.try_iter().collect();
            if controls.is_empty() && (paused || ready.is_empty()) {
                let _waiting = timing::scope(if paused {
                    Phase::WorkerPaused
                } else {
                    Phase::WorkerWait
                });
                match receiver.recv() {
                    Ok(value) => controls.push(value),
                    Err(_) => break,
                }
            }
            for control in controls {
                let _control = timing::scope(Phase::WorkerControl);
                match control {
                    Control::Stop => return Ok(()),
                    Control::Pause => paused = true,
                    Control::Resume => paused = false,
                    Control::Assign(local, value, answer) => {
                        let assigned = if slots[local].is_some() {
                            Err("lane 尚未交还".into())
                        } else {
                            Lane::new(&value, config.clone()).map(|lane| {
                                slots[local] = Some(Slot {
                                    lane,
                                    waiting: None,
                                    record_pending: 0,
                                });
                                ready.push_back(local);
                                json!({"ok":true})
                            })
                        };
                        let _ = answer.send(assigned);
                    }
                    Control::Replies(replies) => {
                        for (local, id, value) in replies {
                            let slot = slots[local].as_mut().ok_or("回应对应的lane已结束")?;
                            if slot.waiting != Some(id) {
                                return Err("神经请求回应编号不匹配".into());
                            }
                            slot.lane.reply(value);
                            slot.waiting = None;
                            ready.push_back(local);
                        }
                    }
                    Control::Ack(local) => {
                        let slot = slots[local].as_mut().ok_or("确认的lane不存在")?;
                        if slot.record_pending == 0 {
                            return Err("lane没有待确认的正式记录".into());
                        }
                        let was_full = slot.record_pending == config.record_window;
                        slot.record_pending -= 1;
                        if slot.lane.done && slot.record_pending == 0 {
                            slots[local] = None;
                        } else if !slot.lane.done && was_full {
                            ready.push_back(local);
                        }
                    }
                    Control::Inspect(snapshot, answer) => {
                        let waiting = slots
                            .iter()
                            .flatten()
                            .filter(|s| s.waiting.is_some())
                            .count();
                        let records: usize = slots.iter().flatten().map(|s| s.record_pending).sum();
                        let value = if snapshot {
                            if !paused || waiting != 0 || records != 0 {
                                Err("池尚未达到保存边界".into())
                            } else {
                                Ok(Value::Array(
                                    slots
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(local, slot)| {
                                            slot.as_ref().map(|slot| {
                                                let mut value = slot.lane.snapshot();
                                                value["lane"] =
                                                    json!(index * config.games_per_worker + local);
                                                value
                                            })
                                        })
                                        .collect(),
                                ))
                            }
                        } else {
                            Ok(json!({"ready":paused && waiting==0 && records==0,
                                "active":slots.iter().flatten().count(),"pending_requests":waiting,
                                "pending_records":records,
                                "profile":{"index":index,
                                    "thread_id":shared.tids[index].load(Ordering::Acquire),
                                    "phases":timing::snapshot()}}))
                        };
                        let _ = answer.send(value);
                    }
                }
            }
            if shared.failed() {
                paused = true;
            }
            if paused {
                continue;
            }
            let Some(local) = ready.pop_front() else {
                continue;
            };
            let _active = timing::scope(Phase::WorkerActive);
            let slot = slots[local].as_mut().ok_or("就绪lane不存在")?;
            let lane = index * config.games_per_worker + local;
            match slot.lane.advance()? {
                Advanced::Request(request) => {
                    let id = shared.sequence.fetch_add(1, Ordering::Relaxed);
                    slot.waiting = Some(id);
                    let message = RequestEnvelope {
                        id,
                        lane,
                        game_id: slot.lane.game["id"].as_u64().unwrap_or(0),
                        step: slot.lane.steps,
                        model: slot.lane.model(),
                        retained: if request.context == 0 && request.kind == 0 {
                            slot.lane.host.retained_keys()
                        } else {
                            Vec::new()
                        },
                        request,
                        at: Instant::now(),
                        replied: false,
                    };
                    shared
                        .queues
                        .lock()
                        .unwrap()
                        .requests
                        .entry((message.model, message.request.kind))
                        .or_default()
                        .push_back(message);
                    shared.changed.notify_one();
                }
                Advanced::Record(mut record) => {
                    record.metadata["lane"] = json!(lane);
                    slot.record_pending += 1;
                    if !slot.lane.done && slot.record_pending < config.record_window {
                        ready.push_back(local);
                    }
                    shared.records.lock().unwrap().records.push_back(record);
                    shared.record_ready.notify_one();
                }
            }
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => (),
        Ok(Err(message)) => shared.fail(format!("原生工作线程 {index}: {message}")),
        Err(_) => shared.fail(format!("原生工作线程 {index} panic")),
    }
}

#[derive(Default)]
struct RecordBatch {
    metadata: Vec<u8>,
    arrays: Vec<Array>,
    count: usize,
}

pub struct Pool {
    config: Arc<Config>,
    shared: Arc<Shared>,
    senders: Vec<mpsc::Sender<Control>>,
    threads: Vec<JoinHandle<()>>,
    requests: [Mutex<Vec<RequestEnvelope>>; 2],
    request_slot: std::sync::atomic::AtomicUsize,
    records: Mutex<RecordBatch>,
    response: Mutex<Vec<u8>>,
}
impl Pool {
    fn new(value: Value) -> Result<Self, String> {
        let config = Arc::new(Config::read(&value)?);

        let shared = Arc::new(Shared {
            queues: Mutex::new(Queues::default()),
            changed: Condvar::new(),
            records: Mutex::default(),
            record_ready: Condvar::new(),
            error: std::sync::OnceLock::new(),
            sequence: AtomicU64::new(1),
            requests_taken: AtomicU64::new(0),
            queue_nanoseconds: AtomicU64::new(0),
            tids: (0..config.workers).map(|_| AtomicU64::new(0)).collect(),
        });
        let mut threads = vec![];
        let mut senders = vec![];
        for index in 0..config.workers {
            let (sender, receiver) = mpsc::channel();
            senders.push(sender);
            let state = shared.clone();
            let settings = config.clone();
            threads.push(
                thread::Builder::new()
                    .name(format!("haojie-native-{index}"))
                    .spawn(move || worker(index, receiver, state, settings))
                    .map_err(|e| e.to_string())?,
            );
        }
        Ok(Self {
            config,
            shared,
            senders,
            threads,
            requests: Default::default(),
            request_slot: Default::default(),
            records: Mutex::new(RecordBatch::default()),
            response: Mutex::new(vec![]),
        })
    }

    fn request_batch(&self) -> &Mutex<Vec<RequestEnvelope>> {
        &self.requests[self.request_slot.load(Ordering::Relaxed)]
    }

    fn destination(&self, lane: usize) -> Result<(usize, usize), String> {
        let worker = lane / self.config.games_per_worker;
        if worker >= self.config.workers {
            return Err("lane超出池容量".into());
        }
        Ok((worker, lane % self.config.games_per_worker))
    }

    fn inspect(&self, snapshot: bool) -> Result<Vec<Value>, String> {
        let mut receivers = vec![];
        for sender in &self.senders {
            let (response, receiver) = mpsc::channel();
            sender
                .send(Control::Inspect(snapshot, response))
                .map_err(|_| "原生线程已经退出")?;
            receivers.push(receiver);
        }
        receivers
            .into_iter()
            .map(|r| {
                r.recv_timeout(Duration::from_secs(30))
                    .map_err(|_| "原生线程响应超时".to_owned())?
            })
            .collect()
    }

    fn control(&self, value: Value) -> Result<Value, String> {
        match value["op"].as_str().ok_or("缺少池操作")? {
            "assign" => {
                let (worker, local) =
                    self.destination(value["lane"].as_u64().ok_or("缺少lane")? as usize)?;
                let (answer, receiver) = mpsc::channel();
                self.senders[worker]
                    .send(Control::Assign(local, value, answer))
                    .map_err(|_| "原生线程已经退出")?;
                receiver
                    .recv_timeout(Duration::from_secs(30))
                    .map_err(|_| "分配对局超时".to_owned())?
            }
            "pause" | "resume" => {
                let pause = value["op"] == "pause";
                for sender in &self.senders {
                    sender
                        .send(if pause {
                            Control::Pause
                        } else {
                            Control::Resume
                        })
                        .map_err(|_| "原生线程已经退出")?;
                }
                self.wake();
                Ok(json!({"ok":true}))
            }
            "snapshot" => {
                let groups = self.inspect(true)?;
                Ok(
                    json!({"lanes":groups.into_iter().flat_map(|v| v.as_array().unwrap().clone()).collect::<Vec<_>>()}),
                )
            }
            "status" | "barrier" => {
                let (error, batching) = {
                    let queues = self.shared.queues.lock().unwrap_or_else(|e| e.into_inner());
                    (
                        self.shared.error.get().cloned(),
                        self.config.profile.then(|| queues.batching.clone()),
                    )
                };
                if let Some(error) = error {
                    return Ok(json!({"error":error,
                    "threads":self.shared.tids.iter().map(|id|id.load(Ordering::Acquire)).collect::<Vec<_>>()}));
                }
                let groups = self.inspect(false)?;
                Ok(
                    json!({"error":error,"ready":groups.iter().all(|g|g["ready"]==true),
                    "turn_pairs":self.config.turn_pairs,"turn_screen":self.config.turn_screen,"turn_candidates":self.config.turn_candidates,"trajectory_fraction":self.config.trajectory_fraction,"prefix_pair_fraction":self.config.prefix_pair_fraction,
                    "active":groups.iter().map(|g|g["active"].as_u64().unwrap()).sum::<u64>(),
                    "pending_requests":groups.iter().map(|g|g["pending_requests"].as_u64().unwrap()).sum::<u64>(),
                    "pending_records":groups.iter().map(|g|g["pending_records"].as_u64().unwrap()).sum::<u64>(),
                    "requests_taken":self.shared.requests_taken.load(Ordering::Relaxed),
                    "queue_seconds":self.shared.queue_nanoseconds.load(Ordering::Relaxed) as f64 / 1e9,
                    "profile":{"enabled":self.config.profile,"batching":batching,
                        "workers":if self.config.profile {
                            groups.iter().map(|g|g["profile"].clone()).collect::<Vec<_>>()
                        } else { vec![] }},
                    "threads":self.shared.tids.iter().map(|id|id.load(Ordering::Acquire)).collect::<Vec<_>>()}),
                )
            }
            _ => Err("未知池操作".into()),
        }
    }

    fn wake(&self) {
        let mut queues = self.shared.queues.lock().unwrap_or_else(|e| e.into_inner());
        queues.wake_requests = true;
        drop(queues);
        self.shared
            .records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_records = true;
        self.shared.changed.notify_all();
        self.shared.record_ready.notify_all();
    }

    fn take_requests(
        &self,
        maximum: usize,
        wait_ms: u64,
        published: Option<i64>,
        prefetch: bool,
    ) -> Result<usize, String> {
        let locking = self.config.profile.then(Instant::now);
        let mut held = self.request_batch().lock().unwrap();
        if !held.is_empty() {
            return Err("前一请求批次尚未释放".into());
        }
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        let mut queues = self.shared.queues.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(locking) = locking {
            queues.batching.lock_ns += locking.elapsed().as_nanos() as u64;
        }
        loop {
            if let Some(error) = self.shared.error.get() {
                return Err(error.clone());
            }
            let now = Instant::now();
            let batch_deadline = queues
                .requests
                .values()
                .map(|q| q[0].at + BATCH_WAIT)
                .min()
                .unwrap_or(deadline)
                .min(deadline);
            let flush = queues.wake_requests || now >= deadline;
            let available = queues.requests.values().map(VecDeque::len).sum::<usize>();
            let (quotas, full) = if let Some(version) = published {
                ready_groups(
                    queues
                        .requests
                        .iter()
                        .map(|(&key, q)| (bound_key(key, version), q.len(), q[0].at)),
                    maximum,
                    now,
                    flush,
                )
            } else {
                (indexmap::IndexMap::new(), available >= maximum)
            };
            // 首波仍然按期限服务小组。在它计算期间，第二个槽只提前接半批以上的组。
            if prefetch && !quotas.values().any(|&count| count >= maximum.div_ceil(2)) {
                return Ok(0);
            }
            if flush || full || now >= batch_deadline || !quotas.is_empty() {
                if let Some(version) = published {
                    queues.requests.retain(|&key, group| {
                        if quotas.contains_key(&bound_key(key, version)) {
                            held.extend(group.drain(..));
                        }
                        !group.is_empty()
                    });
                } else {
                    // 逐步调用者按到达次序最多取 maximum 个，不绑定发布版本。
                    while held.len() < maximum {
                        let Some((&key, _)) = queues.requests.iter().min_by_key(|(_, q)| q[0].at)
                        else {
                            break;
                        };
                        let group = queues.requests.get_mut(&key).unwrap();
                        held.push(group.pop_front().unwrap());
                        if group.is_empty() {
                            queues.requests.swap_remove(&key);
                        }
                    }
                }
                let count = held.len();
                if self.config.profile {
                    let age = held
                        .iter()
                        .map(|r| now.duration_since(r.at).as_nanos() as u64)
                        .max()
                        .unwrap_or(0);
                    let wake = queues.wake_requests;
                    let encode = held.iter().filter(|r| r.request.kind == 0).count();
                    let row = &mut queues.batching;
                    row.calls += 1;
                    row.available += available as u64;
                    row.taken += count as u64;
                    row.remaining += (available - count) as u64;
                    row.oldest_age_ns += age;
                    row.oldest_age_max_ns = row.oldest_age_max_ns.max(age);
                    row.mixed_operations += u64::from(encode > 0 && encode < count);
                    if count == 0 {
                        row.empty += 1;
                    } else {
                        row.sizes[count.min(32) - 1] += 1;
                    }
                    if wake {
                        row.wake += 1;
                    } else if full {
                        row.full += 1;
                    } else if now >= deadline {
                        row.caller_deadline += 1;
                    } else {
                        row.age_deadline += 1;
                    }
                }
                queues.wake_requests = false;
                self.shared
                    .requests_taken
                    .fetch_add(count as u64, Ordering::Relaxed);
                self.shared.queue_nanoseconds.fetch_add(
                    held.iter()
                        .map(|r| now.duration_since(r.at).as_nanos() as u64)
                        .sum(),
                    Ordering::Relaxed,
                );
                return Ok(count);
            }
            let waiting = self.config.profile.then(Instant::now);
            queues = self
                .shared
                .changed
                .wait_timeout(queues, batch_deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            if let Some(waiting) = waiting {
                queues.batching.wait_ns += waiting.elapsed().as_nanos() as u64;
            }
        }
    }

    fn take_records(&self, maximum: usize, wait_ms: u64) -> Result<usize, String> {
        let mut held = self.records.lock().unwrap();
        if held.count != 0 {
            return Err("前一正式记录批次尚未释放".into());
        }
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        let mut queues = self
            .shared
            .records
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while queues.records.is_empty() && !queues.wake_records && Instant::now() < deadline {
            if let Some(error) = self.shared.error.get() {
                return Err(error.clone());
            }
            queues = self
                .shared
                .record_ready
                .wait_timeout(queues, deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if let Some(error) = self.shared.error.get() {
            return Err(error.clone());
        }
        queues.wake_records = false;
        let count = maximum.min(queues.records.len());
        let records: Vec<_> = queues.records.drain(..count).collect();
        drop(queues);
        let mut metadata = vec![];
        for mut record in records {
            let offset = held.arrays.len();
            if let Some(sample) = record.metadata.get_mut("sample").filter(|s| !s.is_null()) {
                for index in sample["bundle"].as_array_mut().unwrap() {
                    *index = json!(index.as_u64().unwrap() as usize + offset);
                }
                for decision in sample["decisions"].as_array_mut().unwrap() {
                    for index in decision["options"].as_array_mut().unwrap() {
                        *index = json!(index.as_u64().unwrap() as usize + offset);
                    }
                    decision["target"] =
                        json!(decision["target"].as_u64().unwrap() as usize + offset);
                }
            }
            held.arrays.extend(record.arrays);
            metadata.push(record.metadata);
        }
        held.metadata = serde_json::to_vec(&metadata).map_err(|e| e.to_string())?;
        held.count = count;
        Ok(count)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for sender in &self.senders {
            let _ = sender.send(Control::Stop);
        }
        self.wake();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod wave_tests {
    use super::*;

    #[test]
    fn batches_match_version_and_operation_with_bounded_wait() {
        let now = Instant::now();
        let old = now - Duration::from_millis(3);
        let (encode, decode, history) = ((7, 0), (7, 1), (3, 0));
        let rows = [
            (history, 1, old),
            (encode, 1, now),
            (decode, 1, now),
            (encode, 1, now),
            (encode, 1, now),
        ];
        let (plan, full) = ready_groups(rows.into_iter(), 3, now, false);
        assert!(full);
        assert_eq!(
            plan.into_iter().collect::<Vec<_>>(),
            [(history, 1), (encode, 3)]
        );
        assert!(
            ready_groups([(decode, 1, now)].into_iter(), 3, now, false)
                .0
                .is_empty()
        );
        assert_eq!(
            ready_groups([(decode, 1, now)].into_iter(), 3, now, true).0[&decode],
            1
        );
        // 过期的冷门版本与满批版本在同一波得到服务。
        let expired = [
            (history, 1, old),
            (decode, 1, old),
            (encode, 1, old),
            (encode, 1, old),
        ];
        let (plan, _) = ready_groups(expired.into_iter(), 3, now, false);
        assert_eq!(
            plan.into_iter().collect::<Vec<_>>(),
            [(history, 1), (decode, 1), (encode, 2)]
        );
        let (plan, _) = ready_groups(rows.into_iter(), 1, now, true);
        assert_eq!(
            plan.into_iter().collect::<Vec<_>>(),
            [(history, 1), (encode, 3), (decode, 1)]
        );
    }
}
