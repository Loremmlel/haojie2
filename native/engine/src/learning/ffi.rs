//! 环境仅由所属线程使用；开发 JSON 入口与原生搜索共用类型化方法。
use super::{
    encoding,
    repetition::{RepetitionProjection, repetition_key},
    timing::{self, Phase},
};
use crate::{
    model::{Catalog, Command, State},
    runtime,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{Value, json};
use std::hash::{Hash, Hasher};
use std::{
    cell::{OnceCell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind},
    rc::{Rc, Weak},
    sync::Arc,
};

/// 搜索键直接接收公开结构的规范字段流，只有摘要相同才展开完整字节比较。
/// 公共视图由同一工作线程的 Position 共享，不保留权威局面或跨线程传递。
#[derive(Default)]
struct Digest {
    fields: rustc_hash::FxHasher,
    chain: u64,
}
impl crate::canonical::Sink for Digest {
    fn put(&mut self, data: &[u8]) {
        self.fields.write(data);
        self.chain = (self.chain ^ self.fields.finish())
            .rotate_left(23)
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(data.len() as u64);
    }
}

/// 按原始 Sink::put 分片边界缓存未变动的阵亡表，避免每个搜索节点重走数百条 JSON BTreeMap。
#[derive(Default)]
struct ChunkedDeaths {
    source: Weak<Vec<Rc<Value>>>,
    bytes: Vec<u8>,
    lens: Vec<u32>,
}
struct ChunkRecorder<'a> {
    bytes: &'a mut Vec<u8>,
    lens: &'a mut Vec<u32>,
}
impl crate::canonical::Sink for ChunkRecorder<'_> {
    fn put(&mut self, data: &[u8]) {
        self.bytes.extend_from_slice(data);
        self.lens.push(data.len() as u32);
    }
}
impl ChunkedDeaths {
    fn get(&mut self, deaths: &Rc<Vec<Rc<Value>>>) -> &Self {
        if self
            .source
            .upgrade()
            .is_none_or(|prev| !Rc::ptr_eq(&prev, deaths))
        {
            use crate::canonical::Canonical;
            self.bytes.clear();
            self.lens.clear();
            let mut rec = ChunkRecorder {
                bytes: &mut self.bytes,
                lens: &mut self.lens,
            };
            deaths.write(&mut rec);
            self.source = Rc::downgrade(deaths);
        }
        self
    }
}
impl crate::canonical::Canonical for ChunkedDeaths {
    fn write(&self, out: &mut dyn crate::canonical::Sink) {
        let mut offset = 0usize;
        for &len in &self.lens {
            let end = offset + len as usize;
            out.put(&self.bytes[offset..end]);
            offset = end;
        }
    }
}

pub struct StateKey {
    pub(crate) short: u128,
    view: Rc<runtime::PublicPosition>,
}
impl StateKey {
    #[cfg(test)]
    fn public(view: &Rc<runtime::PublicPosition>) -> Rc<Self> {
        Self::public_with_cache(view, &mut ChunkedDeaths::default())
    }
    fn public_with_cache(
        view: &Rc<runtime::PublicPosition>,
        cache: &mut ChunkedDeaths,
    ) -> Rc<Self> {
        let mut digest = Digest::default();
        let pos = view.position();
        pos.write_with_deaths(&mut digest, cache.get(&pos.deaths));
        Rc::new(Self {
            short: u128::from(digest.fields.finish()) << 64 | u128::from(digest.chain),
            view: view.clone(),
        })
    }
    #[cfg(test)]
    pub fn synthetic(index: u64) -> Rc<Self> {
        let (_, state) = runtime::play_state(17);
        Rc::new(Self {
            short: index.into(),
            view: Rc::new(runtime::public_view(&state, 1).unwrap()),
        })
    }
}

impl Hash for StateKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.short);
    }
}
impl PartialEq for StateKey {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            || self.short == other.short
                && (Rc::ptr_eq(&self.view, &other.view)
                    || crate::canonical::bytes(self.view.position())
                        == crate::canonical::bytes(other.view.position()))
    }
}
impl Eq for StateKey {}

#[derive(Clone)]
pub struct Info {
    pub id: u64,
    pub actor: usize,
    pub ply: f64,
    pub winner: Option<Value>,
    pub key: Rc<StateKey>,
    pub metrics: [f64; 4],
    pub reaction: bool,
}

impl Info {
    pub fn value(&self) -> Value {
        json!({"id":self.id,"actor":self.actor,"ply":self.ply,"winner":self.winner,
               "metrics":self.metrics})
    }
}

/// 两类新样本由搜索接管，命中已保留的确定子节点时只借用其位置。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransitionOrigin {
    Stochastic,
    Deterministic,
    Retained,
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
    public: Rc<runtime::PublicPosition>,
    info: OnceCell<Info>,
    repetition: OnceCell<u128>,
    encoding: Option<encoding::Compact>,
    bundle: Option<Arc<Bundle>>,
    decoder: super::decoder::Decoder,
    children: FxHashMap<String, u64>,
}
impl Position {
    fn root(state: &State) -> Result<Self, String> {
        let public = timing::measure(Phase::PublicView, || {
            runtime::public_view(state, runtime::viewer(state))
        })?;
        Ok(Self::new(public))
    }

    fn new(public: runtime::PublicPosition) -> Self {
        Self {
            public: Rc::new(public),
            info: OnceCell::new(),
            repetition: OnceCell::new(),
            encoding: None,
            bundle: None,
            decoder: Default::default(),
            children: FxHashMap::default(),
        }
    }

    fn encoding(
        &mut self,
        catalog: &Catalog,
        kinds: &encoding::KindIds,
    ) -> Result<&encoding::Compact, String> {
        if self.encoding.is_none() {
            // 预检、解码和几何编码只复用当前不可变公开视图的查询，随视图一起换根。
            let (encoding, bundle) = encoding::Compact::with_kinds(
                &self.public,
                catalog,
                kinds,
                &mut self.decoder.queries,
            )?;
            self.encoding = Some(encoding);
            self.bundle = Some(Arc::new(bundle));
        }
        Ok(self.encoding.as_ref().unwrap())
    }
}

pub struct Host {
    // 一局只有一个权威状态。所有搜索节点（含 0 号根）只持有公开局面与查询缓存。
    authority: State,
    pub(super) catalog: Catalog,
    kinds: encoding::KindIds,
    positions: FxHashMap<u64, Position>,
    repetition: RefCell<RepetitionProjection>,
    public_deaths: RefCell<ChunkedDeaths>,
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
    fn from_failure(error: crate::model::Failure) -> Self {
        match error {
            crate::model::Failure::Invalid(message) => Self::Rejected(message.into()),
            crate::model::Failure::InvalidOwned(message) => Self::Rejected(message),
            error => Self::Rule(format!("rule failure: {error:?}")),
        }
    }

    fn text(self, host: &Host, id: u64, command: &Command, stage: &str) -> String {
        match self {
            Self::Rejected(message) => {
                // 仅记录公开来源和被拒命令，便于区分搜索试走与正式提交。
                let s = host.positions[&id].public.position();
                let kind = command
                    .unit_id
                    .as_deref()
                    .and_then(|id| s.unit(id))
                    .map(|u| &u.kind);
                format!(
                    "合法命令被拒绝: {message}（{stage}，ply={}，来源={}，命令={}）",
                    s.ply,
                    json!(kind),
                    json!(command)
                )
            }
            Self::Rule(message) => message,
        }
    }
}

impl Host {
    pub fn new(seed: u32) -> Result<Self, String> {
        let catalog = crate::catalog::embedded()?;
        let state = runtime::create(seed, false, &catalog)?;
        let mut positions = FxHashMap::default();
        positions.insert(0, Position::root(&state)?);
        Ok(Self {
            authority: state,
            kinds: encoding::kind_ids(&catalog),
            catalog,
            positions,
            repetition: RefCell::default(),
            public_deaths: RefCell::default(),
            next: 1,
            tensor: vec![],
            response: vec![],
            teacher: Value::Null,
        })
    }

    pub fn info_typed(&self, id: u64) -> Result<Info, String> {
        let _scope = timing::scope(Phase::InfoMetrics);
        let position = self.positions.get(&id).ok_or("unknown position")?;
        Ok(position
            .info
            .get_or_init(|| {
                let s = position.public.position();
                let winner = s.winner.filter(|v| v.terminal()).map(|v| json!(v));
                let mut hp = [0., 0.];
                let mut count = [0., 0.];
                for u in &s.units {
                    let side = u.side();
                    if matches!(side, 1 | 2) && u.live() {
                        hp[side - 1] += u.hp;
                        count[side - 1] += 1.;
                    }
                }
                let h = &s.heads;
                Info {
                    id,
                    reaction: !s.pending.is_empty(),
                    actor: runtime::viewer(s),
                    ply: s.ply,
                    winner,
                    key: timing::measure(Phase::StateKey, || {
                        StateKey::public_with_cache(
                            &position.public,
                            &mut self.public_deaths.borrow_mut(),
                        )
                    }),
                    metrics: [
                        (s.bases[1] - s.bases[2]) / 40.,
                        (count[0] - count[1]) / 4.,
                        (hp[0] - hp[1]) / 80.,
                        (h[1] - h[2]) / 4.,
                    ],
                }
            })
            .clone())
    }

    pub fn encode_typed(&mut self, id: u64) -> Result<(Info, Arc<Bundle>), String> {
        let _scope = timing::scope(Phase::HostEncode);
        let p = self.positions.get_mut(&id).ok_or("unknown position")?;
        if p.bundle.is_none() {
            p.encoding = None;
            p.encoding(&self.catalog, &self.kinds)?;
        }
        let bundle = Arc::clone(p.bundle.as_ref().unwrap());
        Ok((self.info_typed(id)?, bundle))
    }

    pub fn decode_typed(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
        self.decode_front(id, prefix, false)
    }
    pub fn decode_search(&mut self, id: u64, prefix: usize) -> Result<Front, String> {
        self.decode_front(id, prefix, true)
    }
    pub(super) fn tactics(&mut self) -> Result<super::decoder::Tactics, String> {
        let _scope = timing::scope(Phase::Decoder);
        let p = self.positions.get_mut(&0).unwrap();
        let s = p.public.position();
        p.decoder.tactics(s, &self.catalog)
    }
    pub(super) fn known_choice(&mut self, id: u64) -> Result<bool, String> {
        let _scope = timing::scope(Phase::ChoiceWitness);
        let p = self.positions.get_mut(&id).ok_or("缺少边界局面")?;
        p.decoder.known_choice(p.public.position(), &self.catalog)
    }
    pub(super) fn immediate_win(
        &mut self,
        id: u64,
        want_labels: bool,
    ) -> Result<Option<Vec<(usize, usize)>>, String> {
        let _scope = timing::scope(Phase::ImmediateWin);
        let p = self.positions.get_mut(&id).ok_or("缺少内部局面")?;
        let s = p.public.position();
        let Some(command) = super::decoder::immediate_win(s, &self.catalog, &mut p.decoder.queries)
        else {
            return Ok(None);
        };
        if !want_labels {
            return Ok(Some(vec![]));
        }
        p.decoder.trace(s, &self.catalog, &command).map(Some)
    }
    pub(super) fn rush_attack(&mut self, id: u64, c: &Command) -> Result<Vec<usize>, String> {
        let _scope = timing::scope(Phase::Decoder);
        let p = self.positions.get_mut(&id).ok_or("缺少冲锋后继")?;
        let s = p.public.position();
        p.decoder.rush_attack(s, &self.catalog, c)
    }

    pub(super) fn deployment_pair(
        &mut self,
        source: usize,
        c: &Command,
    ) -> Result<Option<Vec<usize>>, String> {
        let _scope = timing::scope(Phase::Decoder);
        let p = self.positions.get_mut(&0).unwrap();
        let s = p.public.position();
        if !crate::preparation::card(s, c).is_some_and(|v| v.kind.is("1")) {
            return Ok(None);
        }
        p.decoder.deployment_pair(s, &self.catalog, source, c)
    }
    pub(super) fn release_scratch(&mut self, id: u64, complete: bool) {
        if id == 0 {
            return;
        }
        let p = self.positions.get_mut(&id).unwrap();
        // FFI 请求拥有独立 Arc。内节点仅保留后续前缀解码仍需的映射，换根时按需重建。
        p.bundle = None;
        if complete {
            p.encoding = None;
        }
        p.decoder.release_queries();
    }
    fn decode_front(&mut self, id: u64, prefix: usize, search: bool) -> Result<Front, String> {
        let _scope = timing::scope(Phase::HostDecode);
        let p = self.positions.get_mut(&id).ok_or("unknown position")?;
        let mut expanded = timing::measure(Phase::Decoder, || {
            p.decoder.expand(p.public.position(), &self.catalog, prefix)
        })?;
        if expanded.command.is_some() || (search && expanded.children.len() == 1) {
            return Ok(Front {
                command: expanded.command.cloned(),
                next: expanded.children.to_vec(),
                options: Arc::default(),
                stage: expanded.stage,
                focus: expanded.focus,
            });
        }
        if p.encoding.is_none() {
            // 首次编码要独占查询缓存，完成后再借用已展开的节点。
            p.encoding(&self.catalog, &self.kinds)?;
            expanded = p
                .decoder
                .expand(p.public.position(), &self.catalog, prefix)?;
        }
        let options =
            p.encoding
                .as_ref()
                .unwrap()
                .options_expanded(&self.catalog, &p.public, &expanded)?;
        Ok(Front {
            command: None,
            next: expanded.children.to_vec(),
            options: options.into(),
            stage: expanded.stage,
            focus: expanded.focus,
        })
    }

    pub fn snapshot(&self) -> Value {
        json!({"format":"haojie-classic-environment-v1","ruleset":crate::model::RULESET,
               "state":self.authority})
    }

    pub fn public_observation(&self, id: u64) -> Result<Value, String> {
        let view = &self.positions.get(&id).ok_or("缺少公开局面")?.public;
        Ok(view.observation())
    }

    pub(super) fn public_state(&self) -> &State {
        self.positions[&0].public.position()
    }

    pub fn start_from_public(&mut self, observation: &Value) -> Result<(), String> {
        let mut state = crate::options::position(observation)?;
        if state.mode.is_some()
            || state.winner.is_some_and(crate::model::Winner::terminal)
            || state.version != 2
        {
            return Err("残局必须是未结束的普通局".into());
        }
        // options::position 已经完成逐层白名单投影，重绑当前裁判的独立随机流。
        state.seed = self.authority.seed;
        state.rng = self.authority.rng;
        self.reset(state)
    }

    fn reset(&mut self, state: State) -> Result<(), String> {
        // 先验证新根，失败时旧局及其搜索位置仍可用。
        if state.version != 2
            || ![1, 2].contains(&state.active)
            || state.serial == 0
            || state.ply < 0.
            || state.ply.fract() != 0.
            || state.seed.unwrap_or_default() == 0
            || state.rng.unwrap_or_default() == 0
        {
            return Err("普通局版本、回合或裁判随机状态无效".into());
        }
        let root = Position::root(&state)?;
        self.authority = state;
        self.positions.clear();
        self.positions.insert(0, root);
        self.teacher = Value::Null;
        self.tensor.clear();
        self.next = 1;
        Ok(())
    }

    pub fn repetition_key(&self, id: u64) -> Result<u128, String> {
        let p = self.positions.get(&id).ok_or("重复检测的局面不存在")?;
        Ok(*p
            .repetition
            .get_or_init(|| repetition_key(&p.public, &mut self.repetition.borrow_mut())))
    }

    pub fn restore(&mut self, snapshot: &Value) -> Result<Info, String> {
        if snapshot["format"] != "haojie-classic-environment-v1"
            || snapshot["ruleset"] != crate::model::RULESET
        {
            return Err("snapshot version mismatch".into());
        }
        let state: State =
            serde_json::from_value(snapshot["state"].clone()).map_err(|e| e.to_string())?;
        if state.mode.is_some() {
            return Err("only classic is supported".into());
        }
        self.reset(state)?;
        self.info_typed(0)
    }

    pub fn teacher_next(&mut self, difficulty: &str) -> Result<Command, String> {
        let _scope = timing::scope(Phase::Teacher);
        let observation = timing::measure(Phase::PublicView, || self.public_observation(0))?;
        let difficulty = crate::ai::settings::Difficulty::parse(difficulty)?;
        let result = crate::ai::search::teacher_next(
            &observation,
            difficulty,
            &mut self.teacher,
            &self.catalog,
            false,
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
        let expected = if seed.is_none() && !position.children.is_empty() {
            let key =
                serde_json::to_string(command).map_err(|e| TransitionError::Rule(e.to_string()))?;
            position.children.get(&key).copied()
        } else {
            None
        };
        let next_id = if let Some(seed) = seed {
            let branch = timing::measure(Phase::StateFork, || position.public.simulation(seed));
            let public = timing::measure(Phase::RuleApply, || {
                crate::resolution::without_presentation(|| branch.apply(command, &self.catalog))
            })
            .map_err(TransitionError::from_failure)?;
            let id = self.next;
            self.next += 1;
            self.positions.insert(id, Position::new(public));
            id
        } else {
            // apply_runtime 保持输入不可变，正式提交无需先复制一整份状态。
            let mut next = timing::measure(Phase::RuleApply, || {
                crate::resolution::without_presentation(|| {
                    crate::command::apply_runtime(&self.authority, command, &self.catalog)
                })
            })
            .map_err(TransitionError::from_failure)?;
            next.events.clear();
            next.log = Default::default();
            let root = Position::root(&next).map_err(TransitionError::Rule)?;
            self.authority = next;
            self.positions.insert(0, root);
            0
        };
        let mut info = self.info_typed(next_id).map_err(TransitionError::Rule)?;
        if next_id == 0 {
            let matched = expected.filter(|id| {
                self.positions
                    .get(id)
                    .and_then(|p| p.info.get())
                    .is_some_and(|i| i.key == info.key)
            });
            if let Some(mut cached) = matched.and_then(|id| self.positions.remove(&id)) {
                // 只移动已经核对过的公开节点。键、解码器和统计缓存始终指向同一份不可变视图。
                let cached_info = cached.info.get_mut().expect("匹配过的节点已有公开键");
                cached_info.id = 0;
                info = cached_info.clone();
                self.positions.insert(0, cached);
            }
            let mut keep = FxHashSet::default();
            let mut work = vec![0];
            while let Some(id) = work.pop() {
                if keep.insert(id)
                    && let Some(p) = self.positions.get_mut(&id)
                {
                    // 新根接管 0 号位置，指向旧根或已下移槽号的回边下次重新结算。
                    p.children
                        .retain(|_, child| *child != 0 && Some(*child) != matched);
                    work.extend(p.children.values().copied());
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
        key: &str,
        seed: u32,
    ) -> Result<(Info, TransitionOrigin), String> {
        let children = &self.positions.get(&id).ok_or("unknown position")?.children;
        if let Some(child) = children.get(key) {
            return Ok((self.info_typed(*child)?, TransitionOrigin::Retained));
        }
        let (result, random) = crate::chance::track_draws(|| self.sample(id, command, seed));
        Ok((
            result?,
            if random {
                TransitionOrigin::Stochastic
            } else {
                TransitionOrigin::Deterministic
            },
        ))
    }
    pub(super) fn retain_child(&mut self, parent: u64, command: &str, child: u64) {
        debug_assert!(self.positions.contains_key(&child));
        self.positions
            .get_mut(&parent)
            .unwrap()
            .children
            .insert(command.to_owned(), child);
    }
    pub(super) fn discard_sample(&mut self, id: u64) {
        debug_assert_ne!(id, 0);
        self.positions.remove(&id);
    }
    pub fn sample(&mut self, id: u64, command: &Command, seed: u32) -> Result<Info, String> {
        self.transition(id, command, Some(seed))
            .map_err(|error| error.text(self, id, command, "模拟"))
    }
    pub fn apply(&mut self, command: &Command) -> Result<Info, String> {
        self.transition(0, command, None)
            .map_err(|error| error.text(self, 0, command, "提交"))
    }

    fn handle(&mut self, request: Value) -> Result<Value, String> {
        let id = request["id"].as_u64().unwrap_or(0);
        match request["op"].as_str().unwrap_or("") {
            "kind-table" => Ok(json!({
                "features": encoding::ACTION_FEATURES,
                "kinds": &*self.kinds,
                "attributes": encoding::attributes(self.positions[&0].public.position(), &self.catalog, &self.kinds)
            })),
            "encode" => {
                let (info, bundle) = self.encode_typed(id)?;
                self.tensor.clear();
                self.tensor.extend_from_slice(&bundle.states);
                self.tensor.extend_from_slice(&bundle.records);
                self.tensor
                    .extend(bundle.owners.iter().map(|&v| f32::from_bits(v as u32)));
                self.tensor.extend_from_slice(bundle.relations.dense());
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
            "info" => Ok(self.info_typed(id)?.value()),
            "observe" => self.public_observation(id),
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

// 空数组无需调用方传入哨兵地址。非空切片还须可对齐且字节长度可寻址。
pub(super) fn span<T>(data: *const T, len: usize) -> Result<(), String> {
    if len != 0
        && (data.is_null()
            || !data.is_aligned()
            || len
                .checked_mul(std::mem::size_of::<T>())
                .is_none_or(|bytes| bytes > isize::MAX as usize))
    {
        return Err("原生数组地址、对齐或长度无效".into());
    }
    Ok(())
}
/// # Safety
/// 非空输入区必须在借用期间可读且已初始化。
pub(super) unsafe fn input<'a, T>(data: *const T, len: usize) -> Result<&'a [T], String> {
    span(data, len)?;
    Ok(if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    })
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
    if span(host, 1).is_err() {
        return std::ptr::null();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let host = unsafe { &mut *host };
        let result = catch_unwind(AssertUnwindSafe(|| {
            let request = serde_json::from_slice(unsafe { input(data, length)? })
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
    }))
    .unwrap_or(std::ptr::null())
}
/// # Safety
/// host 为仍存活的独占句柄。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_length(host: *const Host) -> usize {
    if span(host, 1).is_err() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*host).response.len() })).unwrap_or(0)
}
/// # Safety
/// out 至少可写 capacity 个 f32，调用期间不能访问同一句柄。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_tensor(host: *const Host, out: *mut f32, capacity: usize) -> usize {
    if span(host, 1).is_err() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let tensor = unsafe { &(*host).tensor };
        if !tensor.is_empty() && capacity >= tensor.len() {
            if span(out, tensor.len()).is_err() {
                return 0;
            }
            unsafe { std::ptr::copy_nonoverlapping(tensor.as_ptr(), out, tensor.len()) };
        }
        tensor.len()
    }))
    .unwrap_or(0)
}
/// # Safety
/// 句柄只能在所属进程释放一次，不能在其他调用期间释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_close(host: *mut Host) {
    if span(host, 1).is_ok() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(host) })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_transition_forks_once_and_only_commit_advances_the_referee() {
        use crate::model::count_forks;
        let mut host = Host::new(731).unwrap();
        let before = host.snapshot();
        let draw = Command::new("summon");
        let (sample, forks) = count_forks(|| host.sample(0, &draw, 711).unwrap());
        assert_eq!(forks, [0, 1]);
        assert_eq!(before, host.snapshot());
        let public = host.positions[&sample.id].public.position();
        assert!(public.seed.missing() && public.rng.missing());
        assert!(public.events.is_empty() && public.log.is_empty());
        let mut independent = Host::new(711).unwrap();
        independent.apply(&draw).unwrap();
        assert_eq!(
            host.public_observation(sample.id).unwrap(),
            independent.public_observation(0).unwrap()
        );
        let (_, forks) = count_forks(|| host.apply(&draw).unwrap());
        assert_eq!(forks, [0, 1]);
        assert_ne!(host.snapshot()["state"]["rng"], before["state"]["rng"]);
    }

    #[test]
    fn extreme_teacher_uses_public_view_and_real_commands() {
        let mut host = Host::new(731).unwrap();
        let mut twin = Host::new(719).unwrap();
        let opening = host.public_observation(0).unwrap();
        twin.start_from_public(&opening).unwrap();
        let before = host.snapshot();
        let command = host.teacher_next("extreme").unwrap();
        assert_eq!(json!(command), json!(twin.teacher_next("extreme").unwrap()));
        assert_eq!(before, host.snapshot());
        host.apply(&command).unwrap();
        for _ in 0..12 {
            let command = host.teacher_next("extreme").unwrap();
            if host.apply(&command).unwrap().ply > 1. {
                return;
            }
        }
        panic!("极难没有完成首回合");
    }

    #[test]
    fn public_endgame_has_independent_referee_and_no_private_fields() {
        let source = Host::new(7).unwrap();
        let mut opening = source.public_observation(0).unwrap();
        let mut fork = Host::new(888).unwrap();
        for key in ["seed", "rng", "events", "log"] {
            assert!(opening.get(key).is_none());
        }
        fork.start_from_public(&opening).unwrap();
        assert_eq!(fork.public_observation(0).unwrap(), opening);
        assert_eq!(fork.snapshot()["state"]["rng"], 888);
        opening["rng"] = json!(1);
        assert!(fork.start_from_public(&opening).is_err());
        assert_eq!(fork.snapshot()["state"]["rng"], 888);
    }

    #[test]
    fn invalid_referee_does_not_replace_a_live_game() {
        let mut host = Host::new(0).unwrap();
        let before = host.snapshot();
        let plan = json!({"plans":{"1":[{"before":"old"}]}});
        host.teacher_restore(&plan);
        for (field, value) in [
            ("rng", json!(0)),
            ("seed", Value::Null),
            ("active", json!(0)),
            ("version", json!(3)),
            ("ply", json!(1.5)),
            ("serial", json!(0)),
        ] {
            let mut invalid = before.clone();
            invalid["state"][field] = value;
            assert!(host.restore(&invalid).is_err(), "{field}");
            assert_eq!(host.snapshot(), before);
            assert_eq!(host.teacher_snapshot(), plan);
        }
        host.restore(&before).unwrap();
        assert!(host.teacher_snapshot().is_null());
    }

    #[test]
    fn restored_extensions_stay_with_the_referee_not_nodes_or_openings() {
        let mut host = Host::new(137).unwrap();
        let mut snapshot = host.snapshot();
        snapshot["state"]["deaths"] =
            json!([{"id":"d","kind":1,"owner":1,"ply":0,"revived":false}]);
        snapshot["state"]["hands"]["1"] = json!([{"kind":1,"id":"card"}]);
        let clean = host.restore(&snapshot).unwrap();
        let before = host.public_observation(0).unwrap();
        let repeat = host.repetition_key(0).unwrap();
        for key in ["deaths", "hands"] {
            let mut dirty = snapshot.clone();
            let list = if key == "hands" {
                &mut dirty["state"]["hands"]["1"]
            } else {
                &mut dirty["state"]["deaths"]
            };
            list[0]["engineNote"] = json!({"seed":995,"private":"x"});
            let restored = host.restore(&dirty).unwrap();
            assert!(clean.key == restored.key);
            assert_eq!(host.repetition_key(0).unwrap(), repeat);
            assert_eq!(host.public_observation(0).unwrap(), before);
            assert_eq!(host.snapshot(), dirty);
            let sample = host.sample(0, &Command::new("summon"), 711).unwrap();
            let public = host.positions[&sample.id].public.position();
            assert!(public.seed.is_none() && public.rng.is_none());
            assert!(
                !host
                    .public_observation(sample.id)
                    .unwrap()
                    .to_string()
                    .contains("engineNote")
            );
            assert_eq!(host.snapshot(), dirty);
            let mut invalid = dirty.clone();
            invalid["state"]["deaths"][0] = Value::Null;
            assert!(host.restore(&invalid).is_err());
            assert!(host.positions.contains_key(&sample.id));
            assert_eq!(host.snapshot(), dirty);
            host.start_from_public(&before).unwrap();
            assert_eq!(host.positions.len(), 1);
            assert_eq!(host.next, 1);
            assert_eq!(host.public_observation(0).unwrap(), before);
            assert_eq!(host.snapshot()["state"]["rng"], snapshot["state"]["rng"]);
            assert!(!host.snapshot().to_string().contains("engineNote"));
        }
    }

    #[test]
    fn v9_reaction_leaf_metrics_and_tactical_features() {
        use crate::{
            model::Reaction,
            runtime::{place_unit, play_state},
        };
        for kind in ["death-shot", "reflect", "hut-spawn"] {
            let (catalog, mut state) = play_state(33);
            let u = place_unit(
                &mut state,
                if kind == "hut-spawn" { "u22" } else { "2" },
                1,
                4.,
                5.,
                "unit",
                &catalog,
            );
            let reaction = Reaction::new(kind, u, 20.);
            place_unit(&mut state, "1", 2, 4., 6., "enemy", &catalog);
            place_unit(&mut state, "grave", 1, 3., 6., "neutral", &catalog);
            state.pending.push(reaction);
            let mut host = Host::new(33).unwrap();
            host.reset(state).unwrap();
            assert_eq!(host.info_typed(0).unwrap().metrics[1], 0.);
            let group = host.decode_typed(0, 0).unwrap().next[0];
            let front = host.decode_typed(0, group).unwrap();
            let flags: Vec<_> = front
                .options
                .features
                .as_chunks::<{ encoding::ACTION_FEATURES }>()
                .0
                .iter()
                .map(|r| r[11])
                .collect();
            assert_eq!(flags, [0., 1.], "{kind}");
        }
    }

    #[test]
    fn v9_linear_features_and_revival_window() {
        use crate::runtime::{place_unit, play_state};
        let (catalog, mut s) = play_state(12);
        s.ply = 150.;
        s.bases[1] = 290.;
        s.bases[2] = 295.;
        for (i, id) in ["a", "b", "c"].into_iter().enumerate() {
            let u = place_unit(&mut s, "1", 1, 2. + i as f64, 5., id, &catalog);
            u.max_hp = 102.;
            u.hp = 100. + i as f64;
        }
        for (i, ply) in [146, 145, 149, 150].into_iter().enumerate() {
            std::rc::Rc::make_mut(&mut s.deaths).push(std::rc::Rc::new(
                json!({"kind":1,"ply":ply,"owner":1,"revived":i==2}),
            ));
        }
        let view = runtime::public_view(&s, 1).unwrap();
        let (_, b) = encoding::Compact::new(&view, &catalog).unwrap();
        let (rows, tail) = b.states.as_chunks::<{ encoding::STATE_WIDTH }>();
        assert!(tail.is_empty());
        assert_ne!(rows[1][116], rows[2][116]);
        assert!(rows[3][118] < rows[4][118] && rows[4][118] < rows[5][118]);
        assert_eq!(rows[5][117], 1.);
        assert_eq!(
            b.record_ids
                .as_chunks::<3>()
                .0
                .iter()
                .map(|r| r[0])
                .collect::<Vec<_>>(),
            [4]
        );
    }

    #[test]
    fn host_ffi_handles_empty_input_and_output_size_queries() {
        unsafe {
            assert!(hc_call(std::ptr::null_mut(), std::ptr::null(), 0).is_null());
            assert_eq!(hc_length(std::ptr::null()), 0);
            hc_close(std::ptr::null_mut());
            let mut h = Host::new(713).unwrap();
            let result = hc_call(&mut h, std::ptr::null(), 0);
            let payload: Value =
                serde_json::from_slice(input(result, hc_length(&h)).unwrap()).unwrap();
            assert!(payload["error"].is_string());
            assert_eq!(hc_tensor(&h, std::ptr::null_mut(), 0), 0);
            h.tensor = vec![1., 2.];
            assert_eq!(hc_tensor(&h, std::ptr::null_mut(), 0), 2);
            assert_eq!(hc_tensor(&h, std::ptr::null_mut(), 2), 0);
        }
    }

    #[test]
    fn sparse_paths_and_grave_indices_are_independent() {
        let host = Host::new(739).unwrap();
        let mut s = host.authority.fork();
        // 第 1 回合阵亡的记录从第 2 回合起才在可复活窗口内。
        s.ply = 2.;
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
            .options(
                &host.catalog,
                &public,
                &crate::learning::decoder::Choices {
                    commands: vec![attack, revive],
                    leaves: vec![true, true],
                    command: None,
                    children: vec![],
                    stage: 2,
                    focus: "target",
                },
            )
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
    fn fast_key_requires_exact_public_equality_even_on_collision() {
        let host = Host::new(1024).unwrap();
        let a = host.info_typed(0).unwrap().key;
        let mut s = host.authority.fork();
        s.rng = Some(713).into();
        s.seed = Some(713).into();
        let same = Rc::new(runtime::public_view(&s, runtime::viewer(&s)).unwrap());
        assert!(a == StateKey::public(&same));
        s.bases[1] -= 1.;
        let changed = Rc::new(runtime::public_view(&s, runtime::viewer(&s)).unwrap());
        let mut b = StateKey::public(&changed);
        assert_ne!(a.short, b.short);
        Rc::get_mut(&mut b).unwrap().short = a.short;
        assert!(a != b);
    }

    #[test]
    fn repetition_key_normalizes_quiet_plies_and_refreshed_timers() {
        let mut host = Host::new(739).unwrap();
        let state = host.authority.fork();
        let mut wire = serde_json::to_value(host.positions[&0].public.position()).unwrap();
        wire["serial"] = 0.into();
        wire["ply"] = 0.into();
        wire["turns"] = json!({});
        assert_eq!(
            host.repetition_key(0).unwrap(),
            crate::learning::repetition::repetition_digest(&crate::canonical::bytes(&wire))
        );
        let mut later = state.fork();
        later.ply += 2.;
        later.serial += 2;
        for t in later.turns.values_mut() {
            *t += 1.;
        }
        host.positions.insert(1, Position::root(&later).unwrap());
        assert_eq!(
            host.repetition_key(0).unwrap(),
            host.repetition_key(1).unwrap()
        );
        let mut early_hand = state.fork();
        let hands = json!({"1":[{"id":"c1","kind":1,"expiresAt":5}],"2":[]});
        early_hand.hands = serde_json::from_value(hands.clone()).unwrap();
        later.hands = serde_json::from_value(hands).unwrap();
        host.reset(early_hand).unwrap();
        host.positions.insert(1, Position::root(&later).unwrap());
        assert_ne!(
            host.repetition_key(0).unwrap(),
            host.repetition_key(1).unwrap()
        );

        let fixture = |ply: f64, turn: f64| {
            let mut s = state.fork();
            s.ply = ply;
            s.turns[1] = turn;
            s.turns[2] = turn;
            let mut u = crate::resolution::template(
                &s,
                "4",
                1,
                crate::model::Point { x: 3., y: 5. },
                "unit",
                &host.catalog,
            );
            u.offset = 2.;
            u.born = turn - 1.;
            u.deployed_at = ply - 2.;
            u.free_used = ply;
            u.reserve.charge = 1.;
            u.reserve.last_charge = ply + u.offset;
            u.ability_charges = Some(indexmap::IndexMap::from([("4".into(), u.reserve)]));
            u.ability_usage = Some(indexmap::IndexMap::from([(
                "4".into(),
                crate::model::AbilityUsage {
                    once: false,
                    free: ply,
                },
            )]));
            for (field, time) in [
                ("expiresAt", ply + 5.),
                ("hookReadyAt", ply + 3.),
                ("hookExpiresAt", ply + 7.),
                ("rerollUsedPly", ply),
            ] {
                u.extra.insert(field.into(), json!(time));
            }
            u.received_damage =
                Some(serde_json::from_value(json!([{"ply":ply-1.,"amount":3}])).unwrap());
            let effect = crate::model::Effect {
                kind: "freeze".into(),
                from: ply + 2.,
                until: ply + 4.,
                owner: 1,
                amount: None,
                source_id: None,
                global: None,
            };
            u.effects.push(effect.clone());
            s.base_effects[1].push(effect);
            s.pending
                .push(crate::model::Reaction::new("reflect", &u, 3.));
            s.units = vec![u].into();
            s.hazards = serde_json::from_value(
                json!([{"id":"h","owner":1,"axis":"row","line":2,"due":ply+2.}]),
            )
            .unwrap();
            s.ice_marks = serde_json::from_value(
                json!([{"id":"i","owner":1,"sourceId":"unit","x":1,"y":2,"due":ply+3.}]),
            )
            .unwrap();
            s.auras = Some(
                serde_json::from_value(json!({"1":[{"kind":"laoqian","usedPly":ply}],"2":[]}))
                    .unwrap(),
            )
            .into();
            s.hands=serde_json::from_value(json!({"1":[{"id":"c","kind":1,"drawnAt":turn,"summonedPly":ply,"expiresAt":turn+2.}],"2":[]})).unwrap();
            s.deaths = std::rc::Rc::new(vec![std::rc::Rc::new(
                json!({"id":"d","kind":1,"owner":1,"ply":ply-3.}),
            )]);
            s
        };
        let early = fixture(12., 6.);
        let late = fixture(16., 8.);
        let mut longer = late.fork();
        longer.units[0].effects[0].until += 1.;
        let mut earlier_charge = late.fork();
        earlier_charge.units[0].reserve.last_charge -= 1.;
        for (id, s) in [(0, early), (1, late), (2, longer), (3, earlier_charge)] {
            host.positions.insert(id, Position::root(&s).unwrap());
        }
        let before = crate::canonical::bytes(host.positions[&0].public.position());
        let repeated = host.repetition_key(1).unwrap();
        assert_eq!(host.repetition_key(0).unwrap(), repeated);
        assert_ne!(host.repetition_key(2).unwrap(), repeated);
        assert_ne!(host.repetition_key(3).unwrap(), repeated);
        assert_eq!(
            before,
            crate::canonical::bytes(host.positions[&0].public.position())
        );
        assert!(host.info_typed(0).unwrap().key != host.info_typed(1).unwrap().key);
    }

    #[test]
    fn rejection_reports_public_command_without_referee_state() {
        let mut host = Host::new(739).unwrap();
        let (catalog, mut state) = runtime::play_state(739);
        runtime::place_unit(&mut state, "3p", 1, 4., 6., "source", &catalog);
        host.reset(state).unwrap();
        let before = host.snapshot();
        let mut attack = Command::new("attack");
        attack.unit_id = Some("source".into());
        attack.target_id = Some("base-2".into());
        for (stage, result) in [
            ("模拟", host.sample(0, &attack, 991)),
            ("提交", host.apply(&attack)),
        ] {
            let error = result.err().unwrap();
            assert!(error.contains(stage) && error.contains("3p"));
            assert!(error.contains(&json!(attack).to_string()));
            assert!(!error.contains("rng") && !error.contains("seed"));
        }
        assert_eq!(host.snapshot(), before);
    }

    #[test]
    fn random_reveal_drops_the_sample_even_when_the_public_result_matches() {
        let mut host = Host::new(739).unwrap();
        let summon = Command::new("summon");
        let seed = host.authority.rng.unwrap();
        let (random, origin) = host
            .search_transition(0, &summon, &serde_json::to_string(&summon).unwrap(), seed)
            .unwrap();
        assert_eq!(origin, TransitionOrigin::Stochastic);
        assert!(host.positions[&0].children.is_empty());
        let sampled_bundle = host.encode_typed(random.id).unwrap().1;
        let actual = host.apply(&summon).unwrap();
        assert!(actual.key == random.key);
        assert_eq!(host.positions.len(), 1);
        assert!(!Arc::ptr_eq(
            &sampled_bundle,
            &host.encode_typed(0).unwrap().1
        ));
    }

    #[test]
    fn actual_move_reuses_only_matching_public_subtree_and_keeps_authoritative_rng() {
        let mut host = Host::new(739).unwrap();
        let mut state = host.authority.fork();
        state.phase = "play".into();
        state.summon_slots = 0.;
        host.reset(state).unwrap();
        let end = Command::new("end");
        let key = serde_json::to_string(&end).unwrap();
        let (sample, origin) = host.search_transition(0, &end, &key, 91).unwrap();
        assert_eq!(origin, TransitionOrigin::Deterministic);
        assert!(host.positions[&0].children.is_empty());
        host.retain_child(0, &key, sample.id);
        let (again, origin) = host.search_transition(0, &end, &key, 19).unwrap();
        assert_eq!((again.id, origin), (sample.id, TransitionOrigin::Retained));
        let cached = host.encode_typed(sample.id).unwrap().1;
        let summon = Command::new("summon");
        let (random_grandchild, origin) = host
            .search_transition(
                sample.id,
                &summon,
                &serde_json::to_string(&summon).unwrap(),
                91,
            )
            .unwrap();
        assert_eq!(origin, TransitionOrigin::Stochastic);
        assert!(host.positions[&sample.id].children.is_empty());
        let original = host.snapshot();
        let result = host.apply(&end).unwrap();
        assert!(result.key == sample.key);
        assert_eq!(result.id, 0);
        assert_eq!(host.info_typed(0).unwrap().id, 0);
        assert!(Rc::ptr_eq(&result.key, &sample.key));
        assert!(Rc::ptr_eq(&host.positions[&0].public, &result.key.view));
        assert!(!host.positions.contains_key(&random_grandchild.id));
        assert_eq!(host.positions.len(), 1);
        assert!(Arc::ptr_eq(&cached, &host.encode_typed(0).unwrap().1));
        assert_eq!(host.snapshot()["state"]["rng"], original["state"]["rng"]);
        host.restore(&original).unwrap();
        assert!(host.positions[&0].encoding.is_none());
    }

    #[test]
    fn chunked_deaths_cache_matches_uncached_state_key_bit_for_bit() {
        use crate::canonical::Canonical;
        let (_, mut state) = runtime::play_state(31);
        state.deaths = Rc::new(
            (0..32)
                .map(|i| {
                    Rc::new(json!({
                        "id": format!("d{i}"),
                        "owner": 1 + (i % 2),
                        "kind": "1",
                        "ply": i,
                        "revived": i % 3 == 0,
                    }))
                })
                .collect(),
        );
        let mut cache = ChunkedDeaths::default();
        for round in 0..3 {
            let view = Rc::new(runtime::public_view(&state, 1).unwrap());
            let mut raw_digest = Digest::default();
            view.position().write(&mut raw_digest);
            let raw_short =
                u128::from(raw_digest.fields.finish()) << 64 | u128::from(raw_digest.chain);
            let cached_key = StateKey::public_with_cache(&view, &mut cache);
            assert_eq!(
                cached_key.short, raw_short,
                "round {round} 摘要必须逐比特一致"
            );
            if round == 1 {
                Rc::make_mut(&mut state.deaths).push(Rc::new(json!({"id": "extra", "ply": 99})));
            }
        }
    }
}
