//! 单进程内固定归属线程池；工作线程之间只移动请求、结果与控制值。
mod batching;
mod ffi;
mod lane;
mod packing;
mod records;

use crate::learning::{
    ffi::Bundle,
    interrupt,
    search::{DEFAULT_STEP_LIMIT, Reply, Request},
    timing::{self, Phase},
};
use lane::{Advanced, Lane};
use packing::RequestSlot;
use records::{Record, RecordBatch};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

struct Temperature(AtomicU64);
impl Temperature {
    fn load(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}
#[derive(Clone, Copy)]
struct Schedule {
    policy: f64,
    deep: f64,
    critical: f64,
}

impl Schedule {
    fn read(v: &Value) -> Result<Self, String> {
        let ratio = |key: &str| {
            v[key]
                .as_f64()
                .filter(|r| (0.0..=1.).contains(r))
                .ok_or_else(|| format!("搜索比例无效 {key}"))
        };
        Ok(Self {
            policy: ratio("slow_search_fraction")?,
            deep: ratio("deep_fraction")?,
            critical: v["critical_multiplier"]
                .as_f64()
                .filter(|r| (1.0..=16.).contains(r))
                .ok_or("关键局面深搜倍率无效")?,
        })
    }
}

struct Config {
    training_batches: bool,
    frozen_groups: bool,
    record_window: usize,
    workers: usize,
    games_per_worker: usize,
    simulations: AtomicUsize,
    depth: usize,
    step_limit: AtomicUsize,
    schedule: Mutex<Schedule>,
    local_step_limit: usize,
    fast_simulations: usize,
    fast_step_limit: usize,
    temperature: Temperature,
    value_temperature: f64,
    max_commands: u64,
    audit: bool,
    profile_every: usize,
}
impl Config {
    fn read(v: &Value) -> Result<Self, String> {
        let result = Self {
            training_batches: v["training_batches"] == true,
            frozen_groups: v["frozen_groups"] == true,
            record_window: v["record_window"].as_u64().unwrap_or(1).clamp(1, 2) as usize,
            workers: v["workers"].as_u64().unwrap_or(4) as usize,
            games_per_worker: v["games_per_worker"].as_u64().unwrap_or(16) as usize,
            simulations: AtomicUsize::new(v["simulations"].as_u64().unwrap_or(64) as usize),
            depth: v["depth"].as_u64().unwrap_or(2) as usize,
            schedule: Mutex::new(Schedule::read(&json!({
                "slow_search_fraction": v.get("slow_search_fraction").unwrap_or(&json!(0.25)),
                "deep_fraction": v.get("deep_fraction").unwrap_or(&json!(0.015625)),
                "critical_multiplier": v.get("critical_multiplier").unwrap_or(&json!(3.)),
            }))?),
            local_step_limit: v["local_step_limit"].as_u64().unwrap_or(4) as usize,
            fast_simulations: v["fast_simulations"].as_u64().unwrap_or(4) as usize,
            fast_step_limit: v["fast_step_limit"].as_u64().unwrap_or(1) as usize,
            step_limit: AtomicUsize::new(
                v["step_limit"]
                    .as_u64()
                    .unwrap_or(DEFAULT_STEP_LIMIT as u64) as usize,
            ),
            temperature: Temperature(AtomicU64::new(
                v["temperature"].as_f64().unwrap_or(1.).to_bits(),
            )),
            value_temperature: v["value_temperature"].as_f64().unwrap_or(1.5),
            max_commands: v["max_commands"].as_u64().unwrap_or(20000),
            audit: v["audit"].as_bool().unwrap_or(false),
            profile_every: match std::env::var("HAOJIE_PROFILE").as_deref() {
                Ok("1") => 1,
                Ok("sample") => 17,
                _ => 0,
            },
        };
        if result.workers == 0
            || result.games_per_worker == 0
            || result.depth == 0
            || !(1..DEFAULT_STEP_LIMIT).contains(&result.local_step_limit)
            || result.fast_simulations == 0
            || !(1..=result.local_step_limit).contains(&result.fast_step_limit)
            || result.step_limit.load(Ordering::Relaxed) == 0
            || result.max_commands == 0
            || result.temperature.load() < 0.
            || !(1.0..=2.0).contains(&result.value_temperature)
        {
            return Err("原生池配置无效".into());
        }
        Ok(result)
    }
}

struct RequestEnvelope {
    id: u64,
    lane: usize,
    game_id: u64,
    step: u64,
    model: i64,
    request: Request,
    relations: packing::PackedRelations,
    at: Instant,
}
#[derive(Clone, Copy, PartialEq)]
enum Take {
    Wait,
    Prefetch,
    Drain,
}

#[derive(Default)]
struct Queues {
    requests: indexmap::IndexMap<i64, VecDeque<RequestEnvelope>>,
    // 只提示单版本图槽的复用机会，不参与根版本绑定。
    frozen_reuse: Option<i64>,
    // 混合 CUDA 图的八个固定权重槽。只记录上次提交的行号，不决定取哪些请求。
    frozen_rows: [Option<i64>; 8],
    wake_requests: bool,
    batching: batching::Report,
}

#[derive(Default)]
struct RecordQueue {
    records: VecDeque<Record>,
    wake_records: bool,
}

struct Shared {
    queues: Mutex<Queues>,
    changed: Condvar,
    records: Mutex<RecordQueue>,
    record_ready: Condvar,
    error: std::sync::OnceLock<String>,
    sequence: AtomicU64,
    requests_taken: AtomicU64,
    paired_requests: AtomicU64,
    queue_nanoseconds: AtomicU64,
    active_lanes: AtomicUsize,
    tids: Vec<AtomicU64>,
    workers: Vec<Arc<interrupt::Worker>>,
}
impl Shared {
    fn wake_requests(&self) {
        self.queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_requests = true;
        self.changed.notify_all();
    }

    fn cancel(&self) {
        for worker in &self.workers {
            worker.cancel();
        }
    }

    fn fail(&self, error: String) {
        // 线程退出、回复失败和释放失败都可能接踵而至，诊断始终保留首错。
        let _ = self.error.set(error);
        self.cancel();
        self.wake_requests();
        self.records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_records = true;
        self.record_ready.notify_all();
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
    #[cfg(test)]
    Busy(mpsc::Sender<()>),
    Stop,
}
struct Slot {
    lane: Lane,
    waiting: [Option<u64>; 2],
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
    timing::initialize(config.profile_every);
    let progress = &shared.workers[index];
    progress.bind();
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
                    #[cfg(test)]
                    Control::Busy(ready) => {
                        let (catalog, state) = crate::runtime::play_state(123);
                        let mut decoder = crate::learning::decoder::Decoder::new(&state, &catalog)?;
                        progress.begin(0, 123, 35);
                        interrupt::path("caster", 15);
                        ready.send(()).unwrap();
                        let deadline = Instant::now() + Duration::from_secs(2);
                        while Instant::now() < deadline {
                            decoder.front(&state, &catalog, 0)?;
                            thread::yield_now();
                        }
                    }
                    Control::Pause => paused = true,
                    Control::Resume => paused = false,
                    Control::Assign(local, value, answer) => {
                        let assigned = if slots[local].is_some() {
                            Err("lane 尚未交还".into())
                        } else {
                            Lane::new(&value, config.clone()).map(|lane| {
                                slots[local] = Some(Slot {
                                    lane,
                                    waiting: [None, None],
                                    record_pending: 0,
                                });
                                shared.active_lanes.fetch_add(1, Ordering::Relaxed);
                                ready.push_back(local);
                                json!({"ok":true})
                            })
                        };
                        let _ = answer.send(assigned);
                    }
                    Control::Replies(replies) => {
                        for (local, id, value) in replies {
                            let slot = slots[local].as_mut().ok_or("回应对应的lane已结束")?;
                            let index = slot
                                .waiting
                                .iter()
                                .position(|&v| v == Some(id))
                                .ok_or("神经请求回应编号不匹配")?;
                            slot.lane.reply(index, value);
                            slot.waiting[index] = None;
                            if slot.waiting == [None, None] {
                                ready.push_back(local);
                            }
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
                            shared.active_lanes.fetch_sub(1, Ordering::Relaxed);
                        } else if !slot.lane.done && was_full {
                            ready.push_back(local);
                        }
                    }
                    Control::Inspect(snapshot, answer) => {
                        let waiting = slots
                            .iter()
                            .flatten()
                            .flat_map(|s| s.waiting.iter().flatten())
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
            if interrupt::check().is_err() {
                return Ok(());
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
            progress.begin(
                lane,
                slot.lane.game["id"].as_u64().unwrap_or(0),
                slot.lane.steps,
            );
            // 冻结评测的单局规则错误只使该镜像对无效。训练、线程崩溃、
            // 设备和通信异常仍由原来的故障路径处理。
            let advanced = match slot.lane.advance() {
                Err(error) if slot.lane.game["evaluation"] == true => {
                    slot.lane.done = true;
                    Advanced::Record(Record {
                        metadata: json!({"done":true,"error":error,"steps":slot.lane.steps}),
                        arrays: Vec::new(),
                    })
                }
                result => result.map_err(|error| {
                    format!(
                        "训练槽 {lane}，局 {}，已执行 {} 步: {error}",
                        slot.lane.game["id"], slot.lane.steps
                    )
                })?,
            };
            match advanced {
                Advanced::Request(request, second) => {
                    let model = slot.lane.model();
                    let game_id = slot.lane.game["id"].as_u64().unwrap_or(0);
                    // 稀疏关系打包在队列锁之外，同一根的两行一次交付。
                    let mut envelope = |index, request: Request| {
                        let id = shared.sequence.fetch_add(1, Ordering::Relaxed);
                        slot.waiting[index] = Some(id);
                        RequestEnvelope {
                            id,
                            lane,
                            game_id,
                            model,
                            step: slot.lane.steps,
                            relations: packing::relations(&request.bundle),
                            request,
                            at: Instant::now(),
                        }
                    };
                    let first = envelope(0, request);
                    let other = second.map(|r| envelope(1, r));
                    let mut queues = shared.queues.lock().unwrap();
                    let queue = queues.requests.entry(model).or_default();
                    queue.push_back(first);
                    if let Some(row) = other {
                        queue.push_back(row);
                        shared.paired_requests.fetch_add(1, Ordering::Relaxed);
                    }
                    drop(queues);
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
                    // 评测由同一个循环取请求和确认命令。手工方单独走子时也须唤醒它；
                    // 训练有独立记录线程，不能打断其 GPU 合批窗口。
                    if slot.lane.game["evaluation"] == true {
                        shared.wake_requests();
                    }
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

pub struct Pool {
    config: Arc<Config>,
    shared: Arc<Shared>,
    senders: Vec<mpsc::Sender<Control>>,
    threads: Vec<JoinHandle<()>>,
    requests: [Mutex<RequestSlot>; 2],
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
            paired_requests: AtomicU64::new(0),
            queue_nanoseconds: AtomicU64::new(0),
            active_lanes: AtomicUsize::new(0),
            tids: (0..config.workers).map(|_| AtomicU64::new(0)).collect(),
            workers: (0..config.workers).map(|_| Arc::default()).collect(),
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
            records: Mutex::new(RecordBatch::default()),
            response: Mutex::new(vec![]),
        })
    }

    fn request_batch(&self, slot: usize) -> Result<&Mutex<RequestSlot>, String> {
        self.requests
            .get(slot)
            .ok_or_else(|| "神经批次槽号越界".into())
    }

    fn destination(&self, lane: usize) -> Result<(usize, usize), String> {
        let worker = lane / self.config.games_per_worker;
        if worker >= self.config.workers {
            return Err("lane超出池容量".into());
        }
        Ok((worker, lane % self.config.games_per_worker))
    }

    fn receive(
        &self,
        index: usize,
        receiver: mpsc::Receiver<Result<Value, String>>,
        timeout: Duration,
        label: &str,
    ) -> Result<Value, String> {
        receiver.recv_timeout(timeout).map_err(|reason| {
            let worker = &self.shared.workers[index];
            let message = match reason {
                mpsc::RecvTimeoutError::Timeout => label,
                mpsc::RecvTimeoutError::Disconnected => "原生线程已经退出",
            };
            self.shared
                .fail(format!("{message} worker={index} {}", worker.describe()));
            self.shared.error.get().unwrap().clone()
        })?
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
            .enumerate()
            .map(|(i, r)| self.receive(i, r, Duration::from_secs(30), "原生线程响应超时"))
            .collect()
    }

    fn control(&self, value: Value) -> Result<Value, String> {
        match value["op"].as_str().ok_or("缺少池操作")? {
            "cancel" => {
                self.shared.cancel();
                self.wake();
                Ok(json!(true))
            }
            "assign" => {
                let (worker, local) =
                    self.destination(value["lane"].as_u64().ok_or("缺少lane")? as usize)?;
                let (answer, receiver) = mpsc::channel();
                self.senders[worker]
                    .send(Control::Assign(local, value, answer))
                    .map_err(|_| "原生线程已经退出")?;
                self.receive(worker, receiver, Duration::from_secs(30), "分配对局超时")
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
                let mut lanes = vec![];
                for group in self.inspect(true)? {
                    let Value::Array(rows) = group else {
                        return Err("工作线程返回的对局快照格式错误".into());
                    };
                    lanes.extend(rows);
                }
                let mut snapshot = json!({});
                snapshot["lanes"] = Value::Array(lanes);
                Ok(snapshot)
            }
            "schedule" => {
                let schedule = Schedule::read(&value["value"])?;
                *self.config.schedule.lock().unwrap() = schedule;
                Ok(json!(true))
            }
            "temperature" => {
                let v = value["value"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v >= 0.)
                    .ok_or("无效搜索温度")?;
                self.config
                    .temperature
                    .0
                    .store(v.to_bits(), Ordering::Relaxed);
                Ok(json!(true))
            }
            "simulations" => {
                let value = value["value"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or("无效模拟预算")?;
                self.config.simulations.store(value, Ordering::Relaxed);
                Ok(json!(true))
            }
            "step_limit" => {
                let value = value["value"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or("无效模拟步数上限")?;
                self.config.step_limit.store(value, Ordering::Relaxed);
                Ok(json!(true))
            }
            "status" | "barrier" => {
                let (error, batching) = {
                    let queues = self.shared.queues.lock().unwrap_or_else(|e| e.into_inner());
                    (
                        self.shared.error.get().cloned(),
                        (self.config.profile_every > 0).then(|| queues.batching.clone()),
                    )
                };
                if let Some(error) = error {
                    return Ok(json!({"error":error,
                    "threads":self.shared.tids.iter().map(|id|id.load(Ordering::Acquire)).collect::<Vec<_>>()}));
                }
                let groups = self.inspect(false)?;
                Ok(
                    json!({"error":error,"search_version":"v9.7","search_probe":cfg!(feature = "search-probe"),"ready":groups.iter().all(|g|g["ready"]==true),
                    "active":groups.iter().map(|g|g["active"].as_u64().unwrap()).sum::<u64>(),
                    "pending_requests":groups.iter().map(|g|g["pending_requests"].as_u64().unwrap()).sum::<u64>(),
                    "pending_records":groups.iter().map(|g|g["pending_records"].as_u64().unwrap()).sum::<u64>(),
                    "requests_taken":self.shared.requests_taken.load(Ordering::Relaxed),
                    "training_batches":self.config.training_batches,"unit_retention":"side-id",
                    "compact_values":true,"graph_indices":true,
                    "paired_requests":self.shared.paired_requests.load(Ordering::Relaxed),
                    "queue_seconds":self.shared.queue_nanoseconds.load(Ordering::Relaxed) as f64 / 1e9,
                    "profile":{"enabled":self.config.profile_every > 0,"batching":batching,
                        "every":self.config.profile_every,
                        "workers":if self.config.profile_every > 0 {
                            groups.iter().map(|g|g["profile"].clone()).collect::<Vec<_>>()
                        } else { vec![] }},
                    "threads":self.shared.tids.iter().map(|id|id.load(Ordering::Acquire)).collect::<Vec<_>>()}),
                )
            }
            _ => Err("未知池操作".into()),
        }
    }

    fn wake(&self) {
        self.shared.wake_requests();
        self.wake_records();
    }
    fn wake_records(&self) {
        self.shared
            .records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wake_records = true;
        self.shared.record_ready.notify_all();
    }

    fn take_requests(
        &self,
        slot: usize,
        maximum: usize,
        wait_ms: u64,
        published: Option<i64>,
        mode: Take,
    ) -> Result<usize, String> {
        let locking = (self.config.profile_every > 0).then(Instant::now);
        let mut slot = self.request_batch(slot)?.lock().unwrap();
        if maximum == 0 {
            return Err("神经批量必须为正".into());
        }
        let held = slot.vacant()?;
        let wait = if mode == Take::Wait { wait_ms } else { 0 };
        let published = published.unwrap_or(0);
        let deadline = Instant::now() + Duration::from_millis(wait);
        let mut queues = self.shared.queues.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(locking) = locking {
            queues.batching.lock_ns += locking.elapsed().as_nanos() as u64;
        }
        loop {
            if let Some(error) = self.shared.error.get() {
                return Err(error.clone());
            }
            let now = Instant::now();
            let flush = mode == Take::Drain;
            let available = queues.requests.values().map(VecDeque::len).sum::<usize>();
            let live = self.shared.active_lanes.load(Ordering::Relaxed);
            let live = if live == 0 {
                self.config.workers * self.config.games_per_worker
            } else {
                live
            };
            let mut plan =
                batching::Plan::new(published, maximum, live, mode, self.config.training_batches);
            plan.graph_batches = self.config.frozen_groups;
            let (selected, batch_deadline) = queues.select(&plan, now, deadline);
            if flush || selected.is_some() || queues.wake_requests || now >= deadline {
                if let Some((version, n)) = selected {
                    queues.take_group(&plan, version, maximum.min(n), held);
                    if self.config.frozen_groups {
                        queues.combine_frozen(&plan, maximum, held);
                    }
                }
                let count = held.len();
                let wait_ns = if self.config.profile_every > 0 {
                    let wake = queues.wake_requests;
                    queues.batching.record(&plan, held, now, available, wake)
                } else {
                    held.iter()
                        .map(|r| now.duration_since(r.at).as_nanos() as u64)
                        .sum()
                };
                queues.wake_requests = false;
                if self.config.frozen_groups {
                    slot.reuse_frozen_rows(&mut queues.frozen_rows);
                }
                drop(queues);
                slot.seal()?;
                self.shared
                    .requests_taken
                    .fetch_add(count as u64, Ordering::Relaxed);
                self.shared
                    .queue_nanoseconds
                    .fetch_add(wait_ns, Ordering::Relaxed);
                return Ok(count);
            }
            let waiting = (self.config.profile_every > 0).then(Instant::now);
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
        *held = RecordBatch::assemble(records)?;
        Ok(count)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.cancel();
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
    fn timeout_and_close_interrupt_busy_workers_without_waiting_for_stop() {
        for timeout in [true, false] {
            let pool = Pool::new(json!({"workers":1})).unwrap();
            let (tx, rx) = mpsc::channel();
            pool.senders[0].send(Control::Busy(tx)).unwrap();
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let start = Instant::now();
            if timeout {
                let (tx, rx) = mpsc::channel();
                pool.senders[0].send(Control::Inspect(false, tx)).unwrap();
                let err = pool
                    .receive(0, rx, Duration::from_millis(10), "原生线程响应超时")
                    .unwrap_err();
                assert!(err.contains("worker=0 lane=0 game=123 step=35"), "{err}");
                assert!(err.contains("attack-path unit=caster depth=15"), "{err}");
                pool.shared.fail("后续错误".into());
                assert_eq!(pool.shared.error.get(), Some(&err));
            }
            drop(pool);
            assert!(start.elapsed() < Duration::from_secs(1));
        }
    }

    fn queued(id: u64, model: i64, at: Instant) -> RequestEnvelope {
        let mut host = crate::learning::ffi::Host::new(17).unwrap();
        let bundle = host.encode_typed(0).unwrap().1;
        RequestEnvelope {
            id,
            lane: 0,
            game_id: 0,
            step: 0,
            model,
            relations: packing::relations(&bundle),
            request: Request {
                context: 0,
                boundary: false,
                bundle,
            },
            at,
        }
    }

    #[test]
    fn request_slot_binds_layout_until_the_whole_reply_is_released() {
        let mut slot = RequestSlot::default();
        slot.seal().unwrap();
        assert!(slot.view().is_err());
        slot.release().unwrap();
        for version in [17, 3] {
            let rows = slot.vacant().unwrap();
            for id in 0..2 {
                rows.push(queued(id, version, Instant::now()));
            }
            slot.seal().unwrap();
            let (layout, rows) = slot.view().unwrap();
            assert_eq!((layout.version, layout.roots, rows.len()), (version, 2, 2));
            let address = std::ptr::from_ref(layout);
            assert!(slot.vacant().is_err());
            assert!(slot.release().is_err());
            assert!(slot.reply::<()>(|_, _| Err("无效矩阵".into())).is_err());
            assert!(slot.release().is_err());
            slot.reply(|layout, rows| {
                assert_eq!(address, std::ptr::from_ref(layout));
                assert_eq!((rows[0].id, rows[1].id), (0, 1));
                Ok(())
            })
            .unwrap();
            assert!(slot.seal().is_err());
            assert!(slot.reply::<()>(|_, _| unreachable!()).is_err());
            assert_eq!(slot.view().unwrap().0.version, version);
            assert!(slot.vacant().is_err());
            slot.release().unwrap();
            assert!(slot.view().is_err());
        }
    }

    #[test]
    fn queue_profile_sums_each_request_and_keeps_exact_group_sizes() {
        let now = Instant::now();
        let plan = batching::Plan::new(9, 64, 128, Take::Wait, true);
        let mut report = batching::Report::default();
        for (version, size) in [(9, 40), (7, 3), (7, 4), (7, 0)] {
            let batch: Vec<_> = (1..=size)
                .map(|id| queued(id, version, now - Duration::from_micros(id)))
                .collect();
            let wait = report.record(&plan, &batch, now, batch.len(), false);
            assert_eq!(wait, size * (size + 1) * 500);
        }
        let data = serde_json::to_value(report).unwrap();
        assert_eq!(data["empty"], 1);
        assert_eq!(data["sizes"][31], 1);
        assert_eq!(data["groups"]["published"]["sizes"], json!({"40":1}));
        assert_eq!(
            data["groups"]["frozen_small"],
            json!({"sizes":{"3":1},"wait_ns":6000})
        );
        assert_eq!(
            data["groups"]["frozen_large"],
            json!({"sizes":{"4":1},"wait_ns":10000})
        );
    }

    #[test]
    fn groups_bind_one_version_and_bound_wait_and_drain() {
        let pool = Pool::new(json!({"workers":1})).unwrap();
        let now = Instant::now();
        for (id, model) in [(1, -1), (2, 9), (3, -1), (4, 9), (5, 7)] {
            pool.shared
                .queues
                .lock()
                .unwrap()
                .requests
                .entry(model)
                .or_default()
                .push_back(queued(id, model, now - Duration::from_millis(6 - id)));
        }
        assert_eq!(
            pool.take_requests(0, 3, 0, Some(9), Take::Prefetch)
                .unwrap(),
            3
        );
        assert_eq!(
            pool.requests[0]
                .lock()
                .unwrap()
                .view()
                .unwrap()
                .1
                .iter()
                .map(|r| (r.id, r.model))
                .collect::<Vec<_>>(),
            [(1, 9), (2, 9), (3, 9)]
        );
        assert_eq!(
            pool.take_requests(1, 4, 0, Some(9), Take::Drain).unwrap(),
            1
        );
        let mut q = Queues::default();
        q.requests
            .entry(1)
            .or_default()
            .push_back(queued(1, 1, now));
        let choose = |q: &Queues, n, mode| {
            q.select(&batching::Plan::new(1, n, 8, mode, false), now, now)
                .0
        };
        assert!(choose(&q, 2, Take::Wait).is_none());
        assert!(choose(&q, 2, Take::Drain).is_some());
        q.requests
            .entry(2)
            .or_default()
            .extend([queued(2, 2, now), queued(3, 2, now)]);
        assert_eq!(choose(&q, 1, Take::Wait), Some((2, 2)));
        q.requests.get_mut(&1).unwrap()[0].at = now - Duration::from_millis(200);
        assert_eq!(choose(&q, 1, Take::Wait), Some((1, 1)));
    }

    #[test]
    fn frozen_wait_yields_to_ready_published_without_starvation() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(1);
        let overlap = batching::Plan::new(9, 64, 128, Take::Prefetch, true);
        let idle = batching::Plan::new(9, 64, 128, Take::Wait, true);
        assert_eq!(overlap.threshold, 32);
        let mut q = Queues::default();
        let first = now - Duration::from_millis(3);
        q.requests
            .entry(1)
            .or_default()
            .push_back(queued(0, 1, first));
        assert_eq!(
            q.select(&overlap, now, deadline),
            (None, first + Duration::from_millis(8))
        );
        assert_eq!(q.select(&idle, now, deadline).0, Some((1, 1)));
        q.requests.get_mut(&1).unwrap()[0].at = now - Duration::from_millis(9);
        for i in 1..=8 {
            let key = if i % 2 == 0 { -1 } else { 9 };
            q.requests
                .entry(key)
                .or_default()
                .push_back(queued(i, key, now));
        }
        assert_eq!(q.select(&overlap, now, deadline).0, Some((9, 8)));
        q.requests.get_mut(&1).unwrap()[0].at = now - Duration::from_millis(101);
        assert_eq!(q.select(&overlap, now, deadline).0, Some((1, 1)));
    }

    #[test]
    fn frozen_reuse_is_limited_to_one_extra_batch_and_respects_age() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(1);
        let training = batching::Plan::new(9, 64, 64, Take::Prefetch, true);
        let eval = batching::Plan::new(9, 64, 64, Take::Wait, false);
        let drain = batching::Plan::new(9, 64, 64, Take::Drain, true);
        let mut q = Queues::default();
        let mut held = Vec::new();
        let old = now - Duration::from_millis(10);
        let push = |q: &mut Queues, id, version, at| {
            q.requests
                .entry(version)
                .or_default()
                .push_back(queued(id, version, at));
        };
        push(&mut q, 0, 1, old);
        q.take_group(&training, 1, 1, &mut held);
        held.clear();
        // 当前版使用主槽，穿插一次当前版推理仍可复用上次冻结小批的权重。
        push(&mut q, 5, -1, old);
        q.take_group(&training, 9, 1, &mut held);
        assert_eq!(held[0].model, 9);
        held.clear();
        push(&mut q, 1, 1, now);
        push(&mut q, 2, 2, old);
        assert_eq!(q.select(&training, now, deadline).0, Some((1, 1)));
        assert_eq!(q.select(&eval, now, deadline).0, Some((2, 1)));
        assert_eq!(q.select(&drain, now, deadline).0, Some((2, 1)));
        push(&mut q, 3, 2, old);
        assert_eq!(q.select(&training, now, deadline).0, Some((2, 2)));
        q.requests.get_mut(&2).unwrap().pop_back();
        q.requests.get_mut(&2).unwrap()[0].at = now - Duration::from_millis(101);
        assert_eq!(q.select(&training, now, deadline).0, Some((2, 1)));
        q.requests.get_mut(&2).unwrap()[0].at = old;
        q.take_group(&training, 1, 1, &mut held);
        assert_eq!(held[0].model, 1);
        push(&mut q, 4, 1, now);
        assert_eq!(q.select(&training, now, deadline).0, Some((2, 1)));
        held.clear();
        q.take_group(&training, 2, 1, &mut held);
        assert_eq!(q.frozen_reuse, Some(2));
        held.clear();
        q.take_group(&drain, 1, 1, &mut held);
        assert_eq!(q.frozen_reuse, None);
    }

    #[test]
    fn mixed_frozen_rows_reuse_weights_but_deliver_in_original_order() {
        let now = Instant::now();
        let mut previous = [None; 8];
        // 由两个在途波次交错使用同一组 CUDA 行槽，回包顺序可与提交顺序相反。
        let mut slots = [RequestSlot::default(), RequestSlot::default()];
        let first = [5, 7, 7, 6, 9, 2, 4, 8];
        let second = [6, 5, 7, 7];
        for (slot, versions) in slots.iter_mut().zip([first.as_slice(), second.as_slice()]) {
            let rows = slot.vacant().unwrap();
            for (i, &version) in versions.iter().enumerate() {
                rows.push(queued(i as u64, version, now));
            }
            slot.reuse_frozen_rows(&mut previous);
            slot.seal().unwrap();
            let (desc, rows) = slot.view().unwrap();
            assert_eq!(desc.version, packing::MIXED_FROZEN);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row.model, first[i]);
                assert_eq!(row.model, versions[row.id as usize]);
            }
        }
        assert_eq!(previous, first.map(Some));
        for slot in slots.iter_mut().rev() {
            let order = slot.reply_order.unwrap();
            slot.reply(|_, rows| {
                for (i, &index) in order[..rows.len()].iter().enumerate() {
                    assert_eq!(rows[index].id, i as u64);
                }
                Ok(())
            })
            .unwrap();
            slot.release().unwrap();
            let rows = slot.vacant().unwrap();
            rows.extend([queued(0, 6, now), queued(1, 6, now)]);
            slot.reuse_frozen_rows(&mut previous);
            assert!(slot.reply_order.is_none());
            assert_eq!(previous, first.map(Some));
        }
    }

    #[test]
    fn frozen_groups_keep_fifo_versions_and_leave_new_roots_unbound() {
        use crate::learning::policy::{ENTITY_WIDTH, Head, WEIGHTS, WIDTH};

        let pool =
            Pool::new(json!({"workers":1,"training_batches":true,"frozen_groups":true})).unwrap();
        let now = Instant::now();
        {
            let mut queues = pool.shared.queues.lock().unwrap();
            for (i, v) in [5, -1, 7, 6, 7, 8, 9, 2, 2, 2].into_iter().enumerate() {
                let mut row = queued(i as u64, v, now - Duration::from_millis(180 - i as u64));
                row.request.context = u64::from(i == 0);
                queues.requests.entry(v).or_default().push_back(row);
            }
        }
        assert_eq!(
            pool.take_requests(0, 4, 0, Some(9), Take::Prefetch)
                .unwrap(),
            4
        );
        let mut versions = [0; 4];
        assert_eq!(
            unsafe { packing::hc_pool_frozen_versions(&pool, 0, versions.as_mut_ptr(), 4) },
            1
        );
        assert_eq!(versions, [5, 7, 7, 6]);
        let slot = pool.requests[0].lock().unwrap();
        let (desc, rows) = slot.view().unwrap();
        assert_eq!((desc.version, desc.roots), (packing::MIXED_FROZEN, 3));
        assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 2, 4, 3]);
        let q = pool.shared.queues.lock().unwrap();
        assert_eq!(q.requests[&-1][0].model, -1);
        assert_eq!(q.requests[&9][0].model, 9);
        assert_eq!(q.requests[&2].len(), 3);
        assert_eq!(q.requests[&8].len(), 1);
        drop(q);
        let head = Head::new(5, &vec![0.; WEIGHTS]).unwrap();
        let values = vec![0.; rows.len() * (4 + desc.n * ENTITY_WIDTH + desc.m * WIDTH)];
        drop(slot);
        // 即使第一行正确，错配后续版本也不能提交任何一行。
        let heads = [std::ptr::from_ref(&head); 4];
        assert_eq!(
            unsafe {
                ffi::hc_pool_reply_versions(
                    &pool,
                    0,
                    heads.as_ptr(),
                    4,
                    values.as_ptr(),
                    values.len(),
                    false,
                )
            },
            0
        );
        assert!(pool.requests[0].lock().unwrap().release().is_err());
    }

    #[test]
    fn published_graph_keeps_short_rows_only_inside_the_same_bucket() {
        let now = Instant::now();
        for (graphs, large, n, m, kept) in [
            (true, 36, 72, 80, 48),
            (false, 36, 72, 80, 36),
            (true, 36, 72, 81, 36),
            (true, 32, 72, 80, 32),
            (true, 36, 129, 80, 36),
        ] {
            let mut plan = batching::Plan::new(9, 48, 112, Take::Prefetch, true);
            plan.graph_batches = graphs;
            let mut q = Queues::default();
            for i in 0..48 {
                let key = if i < large { 9 } else { -1 };
                let mut item = queued(i, key, now + Duration::from_micros(i));
                let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
                bundle.relation_shape[0] = if i < large { n } else { 48 };
                bundle.owners = vec![0; if i < large { 77 } else { m }];
                q.requests.entry(key).or_default().push_back(item);
            }
            let mut held = vec![];
            q.take_group(&plan, 9, 48, &mut held);
            assert_eq!(held.len(), kept);
            assert!(
                held.iter()
                    .enumerate()
                    .all(|(i, r)| r.id == i as u64 && r.model == 9)
            );
            if kept == 48 {
                assert!(q.requests.is_empty());
            } else {
                assert_eq!(q.requests[&-1][0].id, large);
                assert!(q.requests[&-1].iter().all(|r| r.model == -1));
            }
        }
    }

    #[test]
    fn size_groups_keep_fifo_and_do_not_bind_deferred_new_roots() {
        let start = Instant::now();
        let plan = batching::Plan::new(8, 64, 64, Take::Wait, true);
        let mut q = Queues::default();
        for id in 0..16 {
            let key = if id % 4 < 2 { -1 } else { 8 };
            let mut item = queued(id, key, start + Duration::from_micros(id));
            Arc::get_mut(&mut item.request.bundle)
                .unwrap()
                .relation_shape[0] = 48 + (id % 2) as usize;
            q.requests.entry(key).or_default().push_back(item);
        }
        let mut held = vec![];
        q.take_group(&plan, 8, 16, &mut held);
        assert_eq!(
            held.iter().map(|r| r.id).collect::<Vec<_>>(),
            [0, 2, 4, 6, 8, 10, 12, 14]
        );
        assert!(held.iter().all(|r| r.model == 8));
        assert_eq!(q.requests[&-1][0].at, start + Duration::from_micros(1));
        let drain = batching::Plan::new(9, 64, 64, Take::Drain, true);
        held.clear();
        q.take_group(&drain, 9, 4, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [1, 5, 9, 13]);
        assert!(held.iter().all(|r| r.model == 9));
        assert_eq!(
            q.requests[&8].iter().map(|r| r.id).collect::<Vec<_>>(),
            [3, 7, 11, 15]
        );
    }

    #[test]
    fn wake_leaves_young_requests_for_explicit_drain() {
        let pool = Pool::new(json!({"workers":1})).unwrap();
        let future = queued(1, -1, Instant::now() + Duration::from_secs(5));
        pool.shared
            .queues
            .lock()
            .unwrap()
            .requests
            .entry(-1)
            .or_default()
            .push_back(future);
        pool.wake();
        assert_eq!(
            pool.take_requests(0, 64, 1000, Some(9), Take::Wait)
                .unwrap(),
            0
        );
        assert_eq!(
            pool.take_requests(1, 64, 0, Some(9), Take::Prefetch)
                .unwrap(),
            0
        );
        assert_eq!(
            pool.take_requests(1, 64, 0, Some(9), Take::Drain).unwrap(),
            1
        );
    }
}
