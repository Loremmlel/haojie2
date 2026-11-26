//! 环境仅由所属线程使用；开发 JSON 入口与原生搜索共用类型化方法。
use super::{
    encoding,
    timing::{self, Phase},
};
use crate::{
    model::{Catalog, Command, State},
    runtime,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{
    cell::OnceCell,
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, OnceLock},
};

/// 搜索按 128 位键查表，相同键再比较公开字节。历史 SHA 只在导出记录或读取诊断时计算。
pub struct StateKey {
    pub(crate) short: u128,
    bytes: Box<[u8]>,
    sha: OnceLock<String>,
}
impl StateKey {
    pub fn new(bytes: Vec<u8>) -> Arc<Self> {
        let mut fast = rustc_hash::FxHasher::default();
        let mut sip = DefaultHasher::new();
        fast.write(&bytes);
        sip.write(&bytes);
        Arc::new(Self {
            short: u128::from(fast.finish()) << 64 | u128::from(sip.finish()),
            bytes: bytes.into(),
            sha: OnceLock::new(),
        })
    }
    pub fn legacy(&self) -> &str {
        self.sha
            .get_or_init(|| format!("{:x}", Sha256::digest(&self.bytes)))
    }
}
impl Hash for StateKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.short);
    }
}
impl PartialEq for StateKey {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || self.short == other.short && self.bytes == other.bytes
    }
}
impl Eq for StateKey {}

#[derive(Clone)]
pub struct Info {
    pub id: u64,
    pub actor: usize,
    pub ply: f64,
    pub winner: Option<Value>,
    pub key: Arc<StateKey>,
    pub metrics: [f64; 4],
}
impl Info {
    pub fn value(&self) -> Value {
        json!({"id":self.id,"actor":self.actor,"ply":self.ply,"winner":self.winner,
               "key":self.key.legacy(),"metrics":self.metrics})
    }
}

pub use encoding::{Bundle, Options};
pub struct Front {
    pub command: Option<Command>,
    pub next: Vec<usize>,
    pub options: Arc<Options>,
    pub stage: usize,
    pub focus: &'static str,
}

struct Position {
    state: State,
    public: runtime::PublicPosition,
    info: OnceCell<Info>,
    repetition: OnceCell<u128>,
    encoding: Option<encoding::Compact>,
    bundle: Option<Arc<Bundle>>,
    decoder: Option<super::decoder::Decoder>,
    children: Vec<(Option<String>, u64)>,
}
impl Position {
    fn new(state: State) -> Result<Self, String> {
        let public = timing::measure(Phase::PublicView, || {
            runtime::public_view(&state, runtime::viewer(&state))
        })?;
        Ok(Self {
            state,
            public,
            info: OnceCell::new(),
            repetition: OnceCell::new(),
            encoding: None,
            bundle: None,
            decoder: None,
            children: vec![],
        })
    }

    fn encoding(&mut self, catalog: &Catalog) -> Result<&encoding::Compact, String> {
        if self.encoding.is_none() {
            let (encoding, bundle) = encoding::Compact::new(&self.public, catalog)?;
            self.encoding = Some(encoding);
            self.bundle = Some(Arc::new(bundle));
        }
        Ok(self.encoding.as_ref().unwrap())
    }
}

pub struct Host {
    catalog: Catalog,
    positions: BTreeMap<u64, Position>,
    next: u64,
    tensor: Vec<f32>,
    response: Vec<u8>,
    teacher: Value,
}
enum TransitionError {
    Rejected(String),
    Rule(String),
}
impl TransitionError {
    fn text(self) -> String {
        match self {
            Self::Rejected(message) => format!("合法命令被拒绝: {message}"),
            Self::Rule(message) => message,
        }
    }
}

impl Host {
    pub fn new(seed: u32) -> Result<Self, String> {
        let catalog = crate::catalog::embedded()?;
        let state = runtime::create(seed, false, &catalog)?;
        Ok(Self {
            catalog,
            positions: BTreeMap::from([(0, Position::new(state)?)]),
            next: 1,
            tensor: vec![],
            response: vec![],
            teacher: Value::Null,
        })
    }

    pub fn retained_keys(&self) -> Vec<[u64; 2]> {
        self.positions
            .values()
            .filter_map(|p| {
                let key = p.info.get()?.key.short;
                Some([key as u64, (key >> 64) as u64])
            })
            .collect()
    }

    pub fn info_typed(&self, id: u64) -> Result<Info, String> {
        let _scope = timing::scope(Phase::InfoMetrics);
        let position = self.positions.get(&id).ok_or("unknown position")?;
        Ok(position
            .info
            .get_or_init(|| {
                let s = position.public.position();
                let winner = s.extra.get("winner").filter(|v| !v.is_null()).cloned();
                let mut hp = [0., 0.];
                let mut count = [0., 0.];
                for u in &s.units {
                    if u.owner == 1 || u.owner == 2 {
                        hp[u.owner - 1] += u.hp;
                        count[u.owner - 1] += 1.;
                    }
                }
                let h = s.extra.get("heads").unwrap_or(&Value::Null);
                Info {
                    id,
                    actor: runtime::viewer(s),
                    ply: s.ply,
                    winner,
                    key: timing::measure(Phase::StateKey, || {
                        StateKey::new(crate::canonical::bytes(s))
                    }),
                    metrics: [
                        (s.bases["1"].as_f64().unwrap_or(0.) - s.bases["2"].as_f64().unwrap_or(0.))
                            / 300.,
                        (count[0] - count[1]) / 32.,
                        (hp[0] - hp[1]) / 512.,
                        (h["1"].as_f64().unwrap_or(0.) - h["2"].as_f64().unwrap_or(0.)) / 20.,
                    ],
                }
            })
            .clone())
    }

    pub fn encode_typed(
        &mut self,
        id: u64,
        _keep_bundle: bool,
    ) -> Result<(Info, Arc<Bundle>), String> {
        let _scope = timing::scope(Phase::HostEncode);
        let p = self.positions.get_mut(&id).ok_or("unknown position")?;
        p.encoding(&self.catalog)?;
        let bundle = Arc::clone(p.bundle.as_ref().unwrap());
        Ok((self.info_typed(id)?, bundle))
    }

    pub fn decode_typed(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
        let _scope = timing::scope(Phase::HostDecode);
        let p = self.positions.get_mut(&id).ok_or("unknown position")?;
        let view = &p.public;
        let front = timing::measure(Phase::Decoder, || {
            if p.decoder.is_none() {
                p.decoder = Some(super::decoder::Decoder::new(
                    view.position(),
                    &self.catalog,
                )?);
            }
            p.decoder
                .as_mut()
                .unwrap()
                .front(view.position(), &self.catalog, prefix)
        })?;
        if let Some(command) = front.command {
            return Ok(Front {
                command: Some(command),
                next: vec![],
                options: Arc::default(),
                stage: front.stage,
                focus: front.focus,
            });
        }
        let options = p.encoding(&self.catalog)?.options(
            &self.catalog,
            &front.commands,
            front.stage,
            front.focus,
        )?;
        Ok(Front {
            command: None,
            next: front.children,
            options: options.into(),
            stage: front.stage,
            focus: front.focus,
        })
    }

    pub fn trace_typed(
        &mut self,
        id: u64,
        command: &Command,
    ) -> Result<Vec<(usize, usize)>, String> {
        let _scope = timing::scope(Phase::HostDecode);
        let p = self.positions.get_mut(&id).ok_or("unknown position")?;
        let view = &p.public;
        timing::measure(Phase::Decoder, || {
            if p.decoder.is_none() {
                p.decoder = Some(super::decoder::Decoder::new(
                    view.position(),
                    &self.catalog,
                )?);
            }
            p.decoder
                .as_mut()
                .unwrap()
                .trace(view.position(), &self.catalog, command)
        })
    }

    pub fn snapshot(&self) -> Value {
        json!({"format":"haojie-classic-environment-v1","ruleset":crate::model::RULESET,
               "state":self.positions[&0].state})
    }

    pub fn repetition_key(&self, id: u64) -> Result<u128, String> {
        let p = self.positions.get(&id).ok_or("重复检测的局面不存在")?;
        Ok(*p.repetition.get_or_init(|| {
            let mut public = p.public.position().fork();
            let ply = public.ply;
            public.serial = 0;
            public.ply = 0.;
            let turns = [0., public.turn(1), public.turn(2)];
            public.turns.clear();
            // 时钟本身不算进展。倒计时会改变当前行动能力，保留其相对剩余量。
            let mut clocks = Vec::new();
            for u in &public.units {
                let now = ply + u.offset;
                clocks.extend([
                    (turns[u.owner] + u.offset / 2. - u.born).min(2.),
                    f64::from(u.deployed_at == ply),
                    f64::from(u.free_used == ply),
                    f64::from(u.free_used == now),
                ]);
                for (key, clock) in [
                    ("expiresAt", ply),
                    ("hookReadyAt", now),
                    ("hookExpiresAt", now),
                    ("rerollUsedPly", ply),
                ] {
                    if let Some(t) = u.extra.get(key).and_then(Value::as_f64) {
                        clocks.push((t - clock + 1.).max(0.));
                    }
                }
                for effect in &u.effects {
                    let clock = if effect.global == Some(true) {
                        ply
                    } else {
                        now
                    };
                    clocks.extend([
                        (effect.from - clock).max(0.),
                        (effect.until - clock + 1.).max(0.),
                    ]);
                }
            }
            for effects in public.base_effects.values() {
                for e in effects {
                    clocks.extend([(e.from - ply).max(0.), (e.until - ply + 1.).max(0.)]);
                }
            }
            for (owner, turn) in turns.iter().enumerate().skip(1) {
                let side = owner.to_string();
                for (field, clock_key, now) in [
                    ("hands", "expiresAt", *turn),
                    ("hands", "summonedPly", ply),
                    ("auras", "usedPly", ply),
                ] {
                    if let Some(rows) = public.extra.get(field).and_then(|v| v[&side].as_array()) {
                        clocks.extend(
                            rows.iter()
                                .filter_map(|r| r[clock_key].as_f64())
                                .map(|t| (t - now + 1.).max(0.)),
                        );
                    }
                }
            }
            for key in ["hazards", "iceMarks"] {
                if let Some(rows) = public.extra.get(key).and_then(Value::as_array) {
                    clocks.extend(
                        rows.iter()
                            .filter_map(|r| r["due"].as_f64())
                            .map(|v| (v - ply).max(0.)),
                    );
                }
            }
            let mut bytes = crate::canonical::bytes(&public);
            for v in clocks {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            StateKey::new(bytes).short
        }))
    }

    pub fn restore(&mut self, snapshot: &Value) -> Result<Info, String> {
        if snapshot["format"] != "haojie-classic-environment-v1"
            || snapshot["ruleset"] != crate::model::RULESET
        {
            return Err("snapshot version mismatch".into());
        }
        let state: State =
            serde_json::from_value(snapshot["state"].clone()).map_err(|e| e.to_string())?;
        if state.extra.contains_key("mode") {
            return Err("only classic is supported".into());
        }
        self.positions.clear();
        self.positions.insert(0, Position::new(state)?);
        self.next = 1;
        self.info_typed(0)
    }

    pub fn teacher_next(&mut self, difficulty: &str) -> Result<Command, String> {
        let _scope = timing::scope(Phase::Teacher);
        let observation = timing::measure(Phase::PublicView, || {
            crate::ai::keys::Keys::new(&Value::Null).observation(&self.positions[&0].state)
        });
        let difficulty = crate::ai::settings::Difficulty::parse(difficulty)?;
        let result = crate::ai::search::teacher_next(
            &observation,
            difficulty,
            &mut self.teacher,
            &self.catalog,
        )?;
        serde_json::from_value(result["command"].clone()).map_err(|e| e.to_string())
    }
    pub fn teacher_snapshot(&self) -> Value {
        self.teacher.clone()
    }
    pub fn teacher_restore(&mut self, value: &Value) {
        self.teacher = value.clone();
    }

    fn transition(
        &mut self,
        id: u64,
        command: &Command,
        seed: Option<u32>,
    ) -> Result<Info, TransitionError> {
        let _scope = timing::scope(Phase::Transition);
        let position = self
            .positions
            .get(&id)
            .ok_or_else(|| TransitionError::Rule("unknown position".into()))?;
        if seed.is_none() && id != 0 {
            return Err(TransitionError::Rule("only root can commit".into()));
        }
        let source = if let Some(seed) = seed {
            let mut public = position.public.position().fork();
            public.extra.insert("rng".into(), json!(seed));
            public.extra.insert("seed".into(), json!(seed));
            public
        } else {
            timing::measure(Phase::StateFork, || position.state.fork())
        };
        let result = timing::measure(Phase::RuleApply, || {
            crate::resolution::without_presentation(|| {
                crate::command::apply_runtime(&source, command, &self.catalog)
            })
        });
        let mut next = match result {
            Ok(next) => next,
            Err(crate::model::Failure::Invalid(message)) => {
                return Err(TransitionError::Rejected(message.into()));
            }
            Err(crate::model::Failure::InvalidOwned(message)) => {
                return Err(TransitionError::Rejected(message));
            }
            Err(error) => return Err(TransitionError::Rule(format!("rule failure: {error:?}"))),
        };
        next.events.clear();
        next.extra.insert("log".into(), json!([]));
        let next_id = if seed.is_some() {
            let value = self.next;
            self.next += 1;
            value
        } else {
            0
        };
        self.positions
            .insert(next_id, Position::new(next).map_err(TransitionError::Rule)?);
        let info = self.info_typed(next_id).map_err(TransitionError::Rule)?;
        if next_id == 0 {
            let matched = self.positions.iter().find_map(|(&id, p)| {
                (id != 0 && p.info.get().is_some_and(|i| i.key == info.key)).then_some(id)
            });
            if let Some(mut cached) = matched.and_then(|id| self.positions.remove(&id)) {
                let root = self.positions.get_mut(&0).unwrap();
                // 权威状态及正式随机数来自真实提交，只接回同一公开局面的查询与后继。
                std::mem::swap(&mut root.encoding, &mut cached.encoding);
                std::mem::swap(&mut root.bundle, &mut cached.bundle);
                std::mem::swap(&mut root.public, &mut cached.public);
                std::mem::swap(&mut root.decoder, &mut cached.decoder);
                root.children = cached.children;
            }
            let mut keep = std::collections::HashSet::new();
            let mut work = vec![0];
            while let Some(id) = work.pop() {
                if keep.insert(id)
                    && let Some(p) = self.positions.get(&id)
                {
                    work.extend(p.children.iter().map(|(_, id)| *id));
                }
            }
            self.positions.retain(|id, _| keep.contains(id));
            if self.positions.len() == 1 {
                self.positions.get_mut(&0).unwrap().children.clear();
                self.next = 1;
            }
        }
        Ok(info)
    }

    pub fn search_transition(
        &mut self,
        id: u64,
        command: &Command,
        seed: u32,
    ) -> Result<(Info, bool), String> {
        let key = serde_json::to_string(command).map_err(|e| e.to_string())?;
        let children = &self.positions.get(&id).ok_or("unknown position")?.children;
        if let Some(info) = children.iter().find_map(|(k, child)| {
            (k.as_deref() == Some(&key))
                .then(|| self.positions.get(child)?.info.get())
                .flatten()
        }) {
            return Ok((info.clone(), true));
        }
        let (result, random) = crate::chance::track_draws(|| self.sample(id, command, seed));
        let next = result?;
        if next.winner.is_none() {
            self.positions
                .get_mut(&id)
                .unwrap()
                .children
                .push(((!random).then_some(key), next.id));
        }
        Ok((next, !random))
    }
    pub fn sample(&mut self, id: u64, command: &Command, seed: u32) -> Result<Info, String> {
        self.transition(id, command, Some(seed))
            .map_err(TransitionError::text)
    }
    pub fn apply(&mut self, command: &Command) -> Result<Info, String> {
        self.transition(0, command, None)
            .map_err(TransitionError::text)
    }

    fn handle(&mut self, request: Value) -> Result<Value, String> {
        let id = request["id"].as_u64().unwrap_or(0);
        match request["op"].as_str().unwrap_or("") {
            "replay" => {
                let commands = request["commands"].as_array().ok_or("缺少正式命令序列")?;
                let mut state = self.positions[&0].state.fork();
                for (i, value) in commands.iter().enumerate() {
                    let command = serde_json::from_value(value.clone())
                        .map_err(|e| format!("命令 {i}: {e}"))?;
                    state = crate::resolution::without_presentation(|| {
                        crate::command::apply_runtime(&state, &command, &self.catalog)
                    })
                    .map_err(|e| format!("复算命令 {i} 被拒绝: {e:?}"))?;
                    state.events.clear();
                    state.extra.insert("log".into(), json!([]));
                }
                let next = Position::new(state)?;
                self.positions.clear();
                self.positions.insert(0, next);
                self.next = 1;
                Ok(self.info_typed(0)?.value())
            }
            "encode" => {
                let (info, bundle) = self.encode_typed(id, true)?;
                self.tensor.clear();
                self.tensor.extend_from_slice(&bundle.states);
                self.tensor.extend_from_slice(&bundle.records);
                self.tensor
                    .extend(bundle.owners.iter().map(|&v| f32::from_bits(v as u32)));
                self.tensor.extend_from_slice(&bundle.relations);
                for ids in [&bundle.state_ids, &bundle.record_ids] {
                    self.tensor
                        .extend(ids.iter().map(|&v| f32::from_bits(v as u32)));
                }
                let mut info = info.value();
                info["entities"] = json!(bundle.states.len() / encoding::STATE_WIDTH);
                info["records"] = json!(bundle.owners.len());
                info["floats"] = json!(self.tensor.len());
                Ok(info)
            }
            "decode" => {
                let front =
                    self.decode_typed(id, request["prefix"].as_u64().unwrap_or(0) as usize)?;
                if let Some(command) = front.command {
                    Ok(json!({"leaf":true,"command":command}))
                } else {
                    self.tensor = front.options.features.to_vec();
                    for ids in [&front.options.ids, &front.options.paths] {
                        self.tensor
                            .extend(ids.iter().map(|&v| f32::from_bits(v as u32)));
                    }
                    Ok(
                        json!({"leaf":false,"next":front.next,"count":front.next.len(),"floats":self.tensor.len(),"stage":front.stage,"focus":front.focus}),
                    )
                }
            }
            "trace" => {
                let command = serde_json::from_value(request["command"].clone())
                    .map_err(|e| e.to_string())?;
                Ok(json!(self.trace_typed(id, &command)?))
            }
            "teacher-next" => {
                let observation = request.get("observation").cloned().unwrap_or_else(|| {
                    crate::ai::keys::Keys::new(&Value::Null).observation(&self.positions[&0].state)
                });
                let difficulty = crate::ai::settings::Difficulty::parse(
                    request["difficulty"].as_str().unwrap_or("easy"),
                )?;
                crate::ai::search::teacher_next(
                    &observation,
                    difficulty,
                    &mut self.teacher,
                    &self.catalog,
                )
            }
            "teacher-snapshot" => Ok(self.teacher_snapshot()),
            "teacher-restore" => {
                self.teacher_restore(&request["teacher"]);
                Ok(json!(true))
            }
            "info" => Ok(self.info_typed(id)?.value()),
            "observe" => {
                let s = &self.positions.get(&id).ok_or("unknown position")?.state;
                runtime::observe(s, runtime::viewer(s))
            }
            "snapshot" => Ok(self.snapshot()),
            "restore" => Ok(self.restore(&request["snapshot"])?.value()),
            "apply" | "sample-command" => {
                let command: Command = serde_json::from_value(request["command"].clone())
                    .map_err(|e| e.to_string())?;
                let seed = if request["op"] == "sample-command" {
                    Some(request["seed"].as_u64().ok_or("simulation seed required")? as u32)
                } else {
                    None
                };
                match self.transition(id, &command, seed) {
                    Ok(info) => {
                        let mut value = info.value();
                        value["command"] = json!(command);
                        Ok(value)
                    }
                    Err(TransitionError::Rejected(message)) => {
                        Ok(json!({"rejected":true,"message":message}))
                    }
                    Err(TransitionError::Rule(message)) => Err(message),
                }
            }
            _ => Err("unknown classic operation".into()),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hc_new(seed: u32) -> *mut Host {
    match catch_unwind(|| Host::new(seed).map(Box::new)) {
        Ok(Ok(host)) => Box::into_raw(host),
        _ => std::ptr::null_mut(),
    }
}
/// # Safety
/// host 必须来自 hc_new，且本调用期间独占；输入字节必须有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_call(host: *mut Host, data: *const u8, length: usize) -> *const u8 {
    let host = unsafe { &mut *host };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let request = serde_json::from_slice(unsafe { std::slice::from_raw_parts(data, length) })
            .map_err(|e| e.to_string())?;
        host.handle(request)
    }));
    let response = match result {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => json!({"error":error}),
        Err(_) => json!({"error":"native panic"}),
    };
    host.response = serde_json::to_vec(&response).unwrap();
    host.response.as_ptr()
}
/// # Safety
/// host 为仍存活的独占句柄。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_length(host: *const Host) -> usize {
    unsafe { (*host).response.len() }
}
/// # Safety
/// out 至少可写 capacity 个 f32，调用期间不能访问同一句柄。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_tensor(host: *const Host, out: *mut f32, capacity: usize) -> usize {
    let tensor = unsafe { &(*host).tensor };
    if capacity >= tensor.len() {
        unsafe { std::ptr::copy_nonoverlapping(tensor.as_ptr(), out, tensor.len()) };
    }
    tensor.len()
}
/// # Safety
/// 句柄只能在所属进程释放一次，不能在其他调用期间释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_close(host: *mut Host) {
    if !host.is_null() {
        drop(unsafe { Box::from_raw(host) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_paths_and_grave_indices_are_independent() {
        let host = Host::new(739).unwrap();
        let mut s = host.positions[&0].state.fork();
        s.deaths = (0..300)
            .map(|i| {
                std::rc::Rc::new(json!({"id":format!("grave-{i}"),"kind":1,"owner":1,"ply":1}))
            })
            .collect::<Vec<_>>()
            .into();
        let public = runtime::public_view(&s, runtime::viewer(&s)).unwrap();
        let (encoded, bundle) = encoding::Compact::new(&public, &host.catalog).unwrap();
        let mut attack = Command::new("attack");
        attack.path = Some(vec![
            crate::model::Point { x: 2., y: 3. },
            crate::model::Point { x: 2., y: 4. },
        ]);
        let mut revive = Command::new("skill");
        revive.death_id = Some("grave-299".into());
        let o = encoded
            .options(&host.catalog, &[attack, revive], 2, "target")
            .unwrap();
        assert_eq!(o.features.len(), 2 * encoding::ACTION_FEATURES);
        assert_eq!(o.ids.len(), 2 * encoding::ACTION_IDS);
        assert_eq!(&*o.paths, &[0, 2, 3, 0, 0, 2, 4, 1]);
        assert_eq!(o.features[10], 2. / 256.);
        let index = o.ids[encoding::ACTION_IDS + 10];
        assert_eq!(index, -300);
        assert_eq!(bundle.record_ids[(-index - 1) as usize * 3], 4);
    }

    #[test]
    fn repetition_crosses_quiet_plies_but_preserves_live_hand_timers() {
        let mut host = Host::new(739).unwrap();
        let state = host.positions[&0].state.fork();
        let mut later = state.fork();
        later.ply += 2.;
        later.serial += 2;
        for t in later.turns.values_mut() {
            *t += 1.;
        }
        host.positions
            .insert(1, Position::new(later.fork()).unwrap());
        assert_eq!(
            host.repetition_key(0).unwrap(),
            host.repetition_key(1).unwrap()
        );
        let mut early = state.fork();
        let hands = json!({"1":[{"id":"c1","kind":1,"expiresAt":5}],"2":[]});
        early.extra.insert("hands".into(), hands.clone());
        later.extra.insert("hands".into(), hands);
        host.positions.insert(0, Position::new(early).unwrap());
        host.positions.insert(1, Position::new(later).unwrap());
        assert_ne!(
            host.repetition_key(0).unwrap(),
            host.repetition_key(1).unwrap()
        );
    }

    #[test]
    fn actual_move_reuses_only_matching_public_subtree_and_keeps_authoritative_rng() {
        let mut host = Host::new(739).unwrap();
        let summon = Command::new("summon");
        let (_, deterministic) = host.search_transition(0, &summon, 91).unwrap();
        assert!(!deterministic);
        let mut state = host.positions[&0].state.fork();
        state.phase = "play".into();
        state.summon_slots = 0.;
        host.positions.insert(0, Position::new(state).unwrap());
        let end = Command::new("end");
        let (sample, deterministic) = host.search_transition(0, &end, 91).unwrap();
        assert!(deterministic);
        let cached = host.encode_typed(sample.id, true).unwrap().1;
        let original = host.snapshot();
        let result = host.apply(&end).unwrap();
        assert!(result.key == sample.key);
        assert!(Arc::ptr_eq(&cached, &host.encode_typed(0, true).unwrap().1));
        assert_eq!(host.snapshot()["state"]["rng"], original["state"]["rng"]);
        host.restore(&original).unwrap();
        assert!(host.positions[&0].encoding.is_none());
    }
}
