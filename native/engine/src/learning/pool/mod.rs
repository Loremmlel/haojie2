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
    tpu: bool,
    record_window: usize,
    wave_slots: usize,
    width: usize,
    layers: usize,
    expansion: usize,
    workers: usize,
    games_per_worker: usize,
    simulations: AtomicUsize,
    depth: usize,
    afterstate_turn: bool,
    horizon_depth: usize,
    horizon_candidates: usize,
    horizon_scenarios: usize,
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
            tpu: v["device"] == "tpu",
            record_window: v["record_window"].as_u64().unwrap_or(1).clamp(1, 8) as usize,
            wave_slots: v["wave_slots"].as_u64().unwrap_or(2).clamp(2, 8) as usize,
            width: v["width"].as_u64().unwrap_or(256) as usize,
            layers: v["layers"].as_u64().unwrap_or(6) as usize,
            expansion: v["expansion"].as_u64().unwrap_or(4) as usize,
            workers: v["workers"].as_u64().unwrap_or(4) as usize,
            games_per_worker: v["games_per_worker"].as_u64().unwrap_or(16) as usize,
            simulations: AtomicUsize::new(v["simulations"].as_u64().unwrap_or(64) as usize),
            depth: v["depth"].as_u64().unwrap_or(2) as usize,
            afterstate_turn: v["afterstate_turn"].as_u64().unwrap_or(0) != 0
                || v["afterstate_turn"].as_bool().unwrap_or(false),
            horizon_depth: v["horizon_depth"].as_u64().unwrap_or(0) as usize,
            horizon_candidates: v["horizon_candidates"].as_u64().unwrap_or(4).clamp(2, 16) as usize,
            horizon_scenarios: v["horizon_scenarios"].as_u64().unwrap_or(2).clamp(1, 8) as usize,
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
            || result.width == 0
            || result.layers == 0
            || result.expansion == 0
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
    relations: packing::Relations,
    at: Instant,
    replied: bool,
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
    // 只提示调度，不参与根版本绑定，也不把不同版本拼到同一波。
    frozen_reuse: Option<i64>,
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
enum Waiting {
    Pair([Option<u64>; 2]),
    Batch(Vec<Option<u64>>),
}
impl Waiting {
    fn empty() -> Self {
        Self::Pair([None, None])
    }
    fn position(&self, id: u64) -> Option<usize> {
        match self {
            Self::Pair(arr) => arr.iter().position(|&v| v == Some(id)),
            Self::Batch(vec) => vec.iter().position(|&v| v == Some(id)),
        }
    }
    fn clear(&mut self, index: usize) {
        match self {
            Self::Pair(arr) => arr[index] = None,
            Self::Batch(vec) => vec[index] = None,
        }
    }
    fn count(&self) -> usize {
        match self {
            Self::Pair(arr) => arr.iter().flatten().count(),
            Self::Batch(vec) => vec.iter().flatten().count(),
        }
    }
    fn is_empty(&self) -> bool {
        self.count() == 0
    }
}

struct Slot {
    lane: Lane,
    waiting: Waiting,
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
                                    waiting: Waiting::empty(),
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
                                .position(id)
                                .ok_or("神经请求回应编号不匹配")?;
                            slot.lane.reply(index, value);
                            slot.waiting.clear(index);
                            if slot.waiting.is_empty() {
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
                        let waiting: usize = slots.iter().flatten().map(|s| s.waiting.count()).sum();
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
                    let mut pair = [None, None];
                    // 稀疏关系打包在队列锁之外，同一根的两行一次交付。
                    let mut envelope = |index, request: Request| {
                        let id = shared.sequence.fetch_add(1, Ordering::Relaxed);
                        pair[index] = Some(id);
                        RequestEnvelope {
                            id,
                            lane,
                            game_id,
                            model,
                            step: slot.lane.steps,
                            relations: packing::relations(&request.bundle),
                            request,
                            at: Instant::now(),
                            replied: false,
                        }
                    };
                    let first = envelope(0, request);
                    let other = second.map(|r| envelope(1, r));
                    slot.waiting = Waiting::Pair(pair);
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
                Advanced::Batch(requests) => {
                    let model = slot.lane.model();
                    let game_id = slot.lane.game["id"].as_u64().unwrap_or(0);
                    let mut ids = Vec::with_capacity(requests.len());
                    let mut envelopes = Vec::with_capacity(requests.len());
                    for request in requests {
                        let id = shared.sequence.fetch_add(1, Ordering::Relaxed);
                        ids.push(Some(id));
                        envelopes.push(RequestEnvelope {
                            id,
                            lane,
                            game_id,
                            model,
                            step: slot.lane.steps,
                            relations: packing::relations(&request.bundle),
                            request,
                            at: Instant::now(),
                            replied: false,
                        });
                    }
                    slot.waiting = Waiting::Batch(ids);
                    let mut queues = shared.queues.lock().unwrap();
                    let queue = queues.requests.entry(model).or_default();
                    queue.extend(envelopes);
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
    requests: Box<[Mutex<Vec<RequestEnvelope>>]>,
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
        let wave_slots = config.wave_slots;
        Ok(Self {
            config,
            shared,
            senders,
            threads,
            requests: (0..wave_slots).map(|_| Mutex::new(Vec::new())).collect(),
            records: Mutex::new(RecordBatch::default()),
            response: Mutex::new(vec![]),
        })
    }

    fn request_batch(&self, slot: usize) -> Result<&Mutex<Vec<RequestEnvelope>>, String> {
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
                    json!({"error":error,"search_version":"v9.6","search_probe":cfg!(feature = "search-probe"),"ready":groups.iter().all(|g|g["ready"]==true),
                    "active":groups.iter().map(|g|g["active"].as_u64().unwrap()).sum::<u64>(),
                    "pending_requests":groups.iter().map(|g|g["pending_requests"].as_u64().unwrap()).sum::<u64>(),
                    "pending_records":groups.iter().map(|g|g["pending_records"].as_u64().unwrap()).sum::<u64>(),
                    "requests_taken":self.shared.requests_taken.load(Ordering::Relaxed),
                    "training_batches":self.config.training_batches,
                    "wave_slots":self.config.wave_slots,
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
        let mut held = self.request_batch(slot)?.lock().unwrap();
        if maximum == 0 {
            return Err("神经批量必须为正".into());
        }
        if !held.is_empty() {
            return Err("前一请求批次尚未释放".into());
        }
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
            plan.tpu = self.config.tpu;
            let (selected, batch_deadline) = queues.select(&plan, now, deadline);
            if flush || selected.is_some() || queues.wake_requests || now >= deadline {
                if let Some((version, n)) = selected {
                    queues.take_group(&plan, version, maximum.min(n), &mut held);
                }
                let count = held.len();
                let wait_ns = if self.config.profile_every > 0 {
                    let wake = queues.wake_requests;
                    queues.batching.record(&plan, &held, now, available, wake)
                } else {
                    held.iter()
                        .map(|r| now.duration_since(r.at).as_nanos() as u64)
                        .sum()
                };
                queues.wake_requests = false;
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
            replied: false,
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
    fn tpu_separates_long_rows_without_binding_waiting_roots() {
        let start = Instant::now();
        let mut plan = batching::Plan::new(8, 64, 64, Take::Wait, true);
        plan.tpu = true;
        let mut q = Queues::default();
        for (id, n, m) in [(0, 128, 256), (1, 129, 8), (2, 96, 257), (3, 116, 90)] {
            let mut item = queued(id, -1, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = n;
            bundle.owners = vec![0; m];
            q.requests.entry(-1).or_default().push_back(item);
        }
        let mut held = vec![];
        q.take_group(&plan, 8, 2, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 3]);
        assert!(held.iter().all(|r| r.model == 8));
        assert_eq!(q.requests[&-1][0].at, start + Duration::from_micros(1));
        held.clear();
        let mut next = batching::Plan::new(9, 64, 64, Take::Wait, true);
        next.tpu = true;
        q.take_group(&next, 9, 2, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [1]);
        assert_eq!(q.requests[&-1][0].id, 2);
        held.clear();
        q.take_group(&next, 9, 1, &mut held);
        assert_eq!(held[0].id, 2);
        assert!(held.iter().all(|r| r.model == 9));
        assert!(q.requests.is_empty());
    }

    #[test]
    fn tpu_fills_free_rows_without_expanding_the_oldest_bucket_or_rebinding_others() {
        let at = Instant::now();
        let mut plan = batching::Plan::new(9, 48, 96, Take::Wait, true);
        plan.tpu = true;
        let mut queue = Queues::default();
        for id in 0..14 {
            let version = match id {
                1 => 7,
                3 | 9 => 9,
                _ => -1,
            };
            let mut item = queued(id, version, at + Duration::from_micros(id));
            let input = Arc::get_mut(&mut item.request.bundle).unwrap();
            input.relation_shape[0] = if id == 0 || id == 3 {
                90
            } else if id == 2 {
                128
            } else {
                58
            };
            input.owners = vec![0; if id == 5 { 257 } else { 60 }];
            queue.requests.entry(version).or_default().push_back(item);
        }
        let mut held = vec![];
        queue.take_group(&plan, 9, 13, &mut held);
        assert_eq!(
            held.iter().map(|r| r.id).collect::<Vec<_>>(),
            [0, 3, 4, 6, 7, 8, 9, 10]
        );
        assert!(held.iter().all(|row| row.model == 9));
        assert_eq!(queue.requests[&7][0].id, 1);
        assert_eq!(
            queue.requests[&-1].iter().map(|r| r.id).collect::<Vec<_>>(),
            [2, 5, 11, 12, 13]
        );
        assert!(queue.requests[&-1].iter().all(|r| r.model == -1));
        held.clear();
        queue.take_group(&plan, 9, 2, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [2, 11]);
        assert_eq!(queue.requests[&-1][0].id, 5);
    }

    #[test]
    fn tpu_medium_batch_defers_either_overflow_without_binding() {
        let start = Instant::now();
        let mut plan = batching::Plan::new(8, 48, 48, Take::Wait, true);
        plan.tpu = true;
        let mut q = Queues::default();
        for (id, n, m) in [
            (0, 65, 1),
            (1, 97, 128),
            (2, 96, 129),
            (3, 64, 128),
            (4, 96, 128),
        ] {
            let mut item = queued(id, -1, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = n;
            bundle.owners = vec![0; m];
            q.requests.entry(-1).or_default().push_back(item);
        }
        let mut held = vec![];
        q.take_group(&plan, 8, 2, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 4]);
        assert!(held.iter().all(|r| r.model == 8));
        assert_eq!(
            q.requests[&-1].iter().map(|r| r.id).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert!(q.requests[&-1].iter().all(|r| r.model == -1));
    }

    #[test]
    fn tpu_frozen_tail_coalesces_only_regular_rows_of_one_version() {
        let start = Instant::now();
        let mut plan = batching::Plan::new(8, 48, 48, Take::Prefetch, true);
        plan.tpu = true;
        let mut q = Queues::default();
        for (id, version, n, m) in [
            (0, 3, 32, 48),
            (1, 3, 129, 4),
            (2, 3, 64, 128),
            (3, 3, 88, 80),
            (4, 3, 128, 256),
            (5, 3, 60, 257),
            (6, 4, 64, 128),
        ] {
            let mut item = queued(id, version, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = n;
            bundle.owners = vec![0; m];
            q.requests.entry(version).or_default().push_back(item);
        }
        let mut held = vec![];
        q.take_group(&plan, 3, 6, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 2, 3, 4]);
        assert!(held.iter().all(|r| r.model == 3));
        assert_eq!(
            q.requests[&3].iter().map(|r| r.id).collect::<Vec<_>>(),
            [1, 5]
        );
        assert_eq!(q.requests[&4][0].id, 6);
    }

    #[test]
    fn tpu_checkpoint_drain_keeps_shapes_and_defers_unbound_roots() {
        let start = Instant::now();
        let mut plan = batching::Plan::new(7, 48, 48, Take::Drain, true);
        plan.tpu = true;
        let mut q = Queues::default();
        for (id, version, n, m) in [
            (0, 7, 144, 96),
            (1, -1, 96, 300),
            (2, -1, 136, 12),
            (3, 7, 88, 260),
        ] {
            let mut item = queued(id, version, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = n;
            bundle.owners = vec![0; m];
            q.requests.entry(version).or_default().push_back(item);
        }
        let mut held = vec![];
        q.take_group(&plan, 7, 4, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(q.requests[&-1][0].model, -1);
        held.clear();
        q.take_group(&plan, 7, 2, &mut held);
        assert_eq!(held.iter().map(|r| r.id).collect::<Vec<_>>(), [1, 3]);
        assert!(q.requests.is_empty());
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

    #[test]
    fn high_batch_mode_waits_for_larger_batches_before_releasing_prefetch() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(1);
        let prefetch = batching::Plan::new(9, 128, 224, Take::Prefetch, true);
        let idle = batching::Plan::new(9, 128, 224, Take::Wait, true);
        let mut q = Queues::default();
        for i in 0..12 {
            q.requests
                .entry(-1)
                .or_default()
                .push_back(queued(i, -1, now - Duration::from_millis(3)));
        }
        // 3 ms 时仅 12 条，高并发模式继续等待凑大批量，不再按 2 ms 抢跑碎片批。
        assert!(q.select(&prefetch, now, deadline).0.is_none());
        assert!(q.select(&idle, now, deadline).0.is_none());
        // 空闲等满 16 ms 后可放行；预取等满 24 ms 或攒够 48 条立即放行。
        assert!(
            q.select(&idle, now + Duration::from_millis(10), deadline)
                .0
                .is_none()
        );
        assert_eq!(
            q.select(&idle, now + Duration::from_millis(14), deadline).0,
            Some((9, 12))
        );
        assert!(
            q.select(&prefetch, now + Duration::from_millis(14), deadline)
                .0
                .is_none()
        );
        assert_eq!(
            q.select(&prefetch, now + Duration::from_millis(22), deadline)
                .0,
            Some((9, 12))
        );
        for i in 12..48 {
            q.requests
                .entry(-1)
                .or_default()
                .push_back(queued(i, -1, now));
        }
        assert_eq!(q.select(&prefetch, now, deadline).0, Some((9, 48)));
    }

    #[test]
    fn high_batch_mode_splits_by_entities_and_records_and_coalesces_frozen() {
        let start = Instant::now();
        let plan = batching::Plan::new(9, 128, 224, Take::Wait, true);

        // 1) 中后期常规 N=60 / N=90（M<=192）混合 32 条，不应在分布腹部拦腰拆碎。
        let mut q_mid = Queues::default();
        for id in 0..32u64 {
            let key = if id % 2 == 0 { -1 } else { 9 };
            let mut item = queued(id, key, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = if id < 16 { 60 } else { 90 };
            bundle.owners = vec![0; 80];
            q_mid.requests.entry(key).or_default().push_back(item);
        }
        let mut held = vec![];
        q_mid.take_group(&plan, 9, 32, &mut held);
        assert_eq!(held.len(), 32);
        assert!(q_mid.requests.is_empty());

        // 2) 足够大（40 条）的发布批混有 24 条常规记录（M=40）与 16 条重记录残局（M=260）：
        // 应按 M<=192 拆成 24 + 16 两批并保序归还另一侧，且冻结大批不再被拆碎。
        let mut q = Queues::default();
        for id in 0..40u64 {
            let heavy = id >= 24;
            let key = if id % 2 == 0 { -1 } else { 9 };
            let mut item = queued(id, key, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = 72;
            bundle.owners = vec![0; if heavy { 260 } else { 40 }];
            q.requests.entry(key).or_default().push_back(item);
        }
        held.clear();
        q.take_group(&plan, 9, 40, &mut held);
        assert_eq!(held.len(), 24);
        assert!(held.iter().all(|r| r.request.bundle.owners.len() == 40));
        // 归还的 16 条重记录残局仍保持原未绑定(-1)与已绑定(9)归属，不会提前绑定新版本。
        let remaining: usize = q.requests.values().map(VecDeque::len).sum();
        assert_eq!(remaining, 16);
        assert!(q.requests.get(&-1).is_some_and(|v| !v.is_empty()));

        // 3) 即使只有 1 条超图上限（N>160 或 M>768）的离群盘面，也应与正常批隔离，不拖整批退回 Eager。
        let mut q_out = Queues::default();
        for id in 0..16u64 {
            let mut item = queued(id, -1, start + Duration::from_micros(id));
            let bundle = Arc::get_mut(&mut item.request.bundle).unwrap();
            bundle.relation_shape[0] = if id == 15 {
                packing::GRAPH_MAX_N + 8
            } else {
                80
            };
            bundle.owners = vec![0; 64];
            q_out.requests.entry(-1).or_default().push_back(item);
        }
        held.clear();
        q_out.take_group(&plan, 9, 16, &mut held);
        assert_eq!(held.len(), 15);
        assert!(
            held.iter()
                .all(|r| r.request.bundle.relation_shape[0] <= packing::GRAPH_MAX_N)
        );
        // 留下的 1 条离群盘面已在队首，下一轮立即出队，不会饿死。
        assert_eq!(q_out.requests[&-1].len(), 1);
        held.clear();
        q_out.take_group(&plan, 9, 1, &mut held);
        assert_eq!(held.len(), 1);
        assert_eq!(
            held[0].request.bundle.relation_shape[0],
            packing::GRAPH_MAX_N + 8
        );

        // 4) 高并发模式下，即使 published 刚清空（size < 8）且存在 frozen_reuse，
        // 1~3 条冻结小批也不在 0ms/6ms/16ms 抢跑，持续攒满 60 ms 才放行。
        let now = start + Duration::from_millis(100);
        let deadline = now + Duration::from_secs(1);
        let mut q2 = Queues {
            frozen_reuse: Some(5),
            ..Default::default()
        };
        for id in 0..3u64 {
            q2.requests
                .entry(9)
                .or_default()
                .push_back(queued(id, 9, now - Duration::from_millis(2)));
        }
        for id in 10..12u64 {
            q2.requests
                .entry(5)
                .or_default()
                .push_back(queued(id, 5, now - Duration::from_millis(20)));
        }
        assert!(q2.select(&plan, now, deadline).0.is_none());
        // 到 60 ms 时冻结小批放行，不会饿死；若此时 published 尚不足 8 条则不会抢占冻结批。
        let mut q2_only_frozen = Queues {
            frozen_reuse: Some(5),
            ..Default::default()
        };
        for id in 10..12u64 {
            q2_only_frozen
                .requests
                .entry(5)
                .or_default()
                .push_back(queued(id, 5, now - Duration::from_millis(20)));
        }
        assert!(q2_only_frozen.select(&plan, now, deadline).0.is_none());
        assert_eq!(
            q2_only_frozen
                .select(&plan, now + Duration::from_millis(41), deadline)
                .0,
            Some((5, 2))
        );

        // 5) 冻结批 4~11 条等待 40 ms，期间不提前把仅 18 条的 published 截断放走；
        // 冻结批攒够 12 条后按 16 ms 常规窗口及时放行。
        let mut q3 = Queues::default();
        for id in 0..18u64 {
            q3.requests
                .entry(9)
                .or_default()
                .push_back(queued(id, 9, now - Duration::from_millis(2)));
        }
        for id in 18..23u64 {
            q3.requests
                .entry(5)
                .or_default()
                .push_back(queued(id, 5, now - Duration::from_millis(30)));
        }
        assert!(q3.select(&plan, now, deadline).0.is_none());
        assert_eq!(
            q3.select(&plan, now + Duration::from_millis(11), deadline).0,
            Some((5, 5))
        );
        for id in 23..30u64 {
            q3.requests
                .entry(5)
                .or_default()
                .push_back(queued(id, 5, now - Duration::from_millis(1)));
        }
        // 已达 12 条且队首 30 ms >= 16 ms，立刻放行该冻结大批。
        assert_eq!(q3.select(&plan, now, deadline).0, Some((5, 12)));
    }
}
