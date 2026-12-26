//! 每个页面或 Worker 独占一个实例。输入输出缓冲区只借用到下一次同步调用。
#[cfg(feature = "web-fixtures")]
mod fixtures;
mod queries;
use crate::{
    ai, catalog, command,
    inspection::Queries,
    model::{Catalog, Command, Failure, State},
    options, runtime,
};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    time::Duration,
};

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    fn clock() -> f64;
    fn draw(ptr: *const f64, len: usize) -> f64;
}
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub(crate) struct Instant(Duration);
impl Instant {
    pub fn now() -> Self {
        Self(Duration::from_secs_f64(unsafe { clock() } / 1000.))
    }
}
impl std::ops::Sub for Instant {
    type Output = Duration;
    fn sub(self, rhs: Self) -> Duration {
        self.0 - rhs.0
    }
}
impl std::ops::Add<Duration> for Instant {
    type Output = Self;
    fn add(self, rhs: Duration) -> Self {
        Self(self.0 + rhs)
    }
}
thread_local! {
    static PORT: RefCell<Port> = RefCell::new(Port::new());
    static BUFFER: RefCell<Vec<u8>> = const {RefCell::new(vec![])};
    static TAPE: Cell<bool> = const {Cell::new(false)};
}
pub(crate) fn sample(cuts: &[f64]) -> Option<Result<f64, Failure>> {
    TAPE.get().then(|| {
        // 同步借用，宿主把异常转换成 NaN，先让 Rust 丢弃草稿再由宿主重抛。
        let n = unsafe { draw(cuts.as_ptr(), cuts.len()) };
        if (0.0..1.0).contains(&n) {
            Ok(n)
        } else {
            Err(Failure::Invalid("随机源返回无效值。"))
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn input(len: usize) -> *mut u8 {
    BUFFER.with_borrow_mut(|b| {
        b.resize(len, 0);
        b.as_mut_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn output() -> *const u8 {
    BUFFER.with_borrow(|b| b.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn request() -> usize {
    let result = BUFFER
        .with_borrow(|b| serde_json::from_slice::<Value>(b).map_err(|e| e.to_string()))
        .and_then(|v| PORT.with_borrow_mut(|port| port.run(v)));
    BUFFER.with_borrow_mut(|b| {
        b.clear();
        serde_json::to_writer(&mut *b, &result).unwrap();
        b.len()
    })
}

struct Position {
    state: State,
    queries: Queries,
}
struct Port {
    empty: Position,
    catalog: Catalog,
    positions: Vec<Option<Position>>,
}
fn parse<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}
fn error(e: Failure) -> String {
    let v = e.value();
    v["message"]
        .as_str()
        .or(v["reason"].as_str())
        .unwrap_or("需要随机结果。")
        .to_owned()
}
fn index(v: &Value) -> usize {
    v.as_u64().unwrap_or_default() as usize
}
fn check(q: &mut Queries, s: &State, c: &Command, cat: &Catalog) -> Value {
    match q.inspect(s, c, cat) {
        Ok(()) => json!({"status":"available"}),
        Err(e) => e.value(),
    }
}
impl Port {
    fn new() -> Self {
        let catalog = catalog::embedded().unwrap();
        let empty = Position {
            state: runtime::create(1, false, &catalog).unwrap(),
            queries: Queries::default(),
        };
        Self {
            empty,
            catalog,
            positions: (0..128).map(|_| None).collect(),
        }
    }
    fn save(&mut self, to: usize, state: State, export: bool) -> Result<Value, String> {
        let out = if export { json!(state) } else { Value::Null };
        *self.positions.get_mut(to).ok_or("无效局面槽")? = Some(Position {
            state,
            queries: Queries::default(),
        });
        Ok(out)
    }
    fn run(&mut self, mut v: Value) -> Result<Value, String> {
        let op = v["op"].as_str().unwrap_or_default().to_owned();
        let cat = &self.catalog;
        let id = index(&v["id"]);
        let to = index(&v["to"]);
        let mut a = v["args"].take();
        #[cfg(feature = "web-fixtures")]
        if op == "fixture" {
            TAPE.set(a[3] == true);
            let result = fixtures::apply(&mut a, cat);
            TAPE.set(false);
            return result;
        }
        if op == "open" {
            return self.save(
                to,
                runtime::create(index(&a[0]) as u32, a[1] == "shrine", cat)?,
                true,
            );
        }
        if op == "load" {
            let state: State = parse(a)?;
            if ![1, 2].contains(&state.active)
                || state
                    .units
                    .iter()
                    .chain(state.landmarks())
                    .any(|u| ![1, 2].contains(&u.owner))
            {
                return Err("无效局面席位。".into());
            }
            return self.save(to, state, false);
        }
        if op == "draft" {
            let d: crate::model::ShrineDraft = parse(a[0].take())?;
            return Ok(json!(d.visible(index(&a[1])).ok_or("神龛揭示状态无效。")?));
        }
        if op == "project" {
            // 外部快照可能带有旧版扩展。先裁剪对方未揭示的输入，不能用隐藏字段的解析结果作为旁路。
            let viewer = index(&a[1]);
            let mut raw = a[0].take();
            if let Some(d) = raw.get_mut("shrineDraft") {
                if !d["revealed"].is_boolean() {
                    return Err("神龛揭示状态无效。".into());
                }
                if d["revealed"] == false
                    && let Some(choices) = d["choices"].as_object_mut()
                {
                    choices.retain(|k, _| k == &viewer.to_string());
                }
            }
            let state: State = parse(raw).map_err(|_| "公开字段类型无效。")?;
            return projection(&state, viewer, a[2] == true);
        }
        if op == "decide" {
            return ai::search::decide(
                &a[0],
                index(&a[1]),
                ai::settings::Difficulty::parse(options::text(&a[2]))?,
                a[3].as_u64().map(|n| n as usize),
                cat,
            );
        }
        let Position {
            state: s,
            queries: q,
        } = if v["id"].is_null() {
            &mut self.empty
        } else {
            self.positions
                .get_mut(id)
                .and_then(Option::as_mut)
                .ok_or("失效局面")?
        };
        match op.as_str() {
            "observe" => projection(s, index(&a[0]), a[1] == true),
            "inspect" => Ok(check(q, s, &parse(a[0].take())?, cat)),
            "inspectMany" => Ok(Value::Array(
                parse::<Vec<Command>>(a[0].take())?
                    .iter()
                    .map(|c| check(q, s, c, cat))
                    .collect(),
            )),
            "points" => {
                let c: Command = parse(a[0].take())?;
                let domain = match q.points(s, &c, cat) {
                    Ok(Some(d)) => d,
                    Ok(None) => return Ok(Value::Null),
                    Err(_) => return Ok(json!([])),
                };
                let mut rows = vec![];
                for (p, complete) in domain {
                    let result = if complete {
                        json!({"status":"available"})
                    } else {
                        check(
                            q,
                            s,
                            &Command {
                                x: Some(p.x),
                                y: Some(p.y),
                                ..c.clone()
                            },
                            cat,
                        )
                    };
                    if result["status"] != "invalid" {
                        rows.push(json!({"point":p,"inspection":result}));
                    }
                }
                Ok(Value::Array(rows))
            }
            "actor" | "rebase" => {
                let c: Command = parse(a[1].take())?;
                let err = options::actor_error(s, index(&a[0]), &c);
                if op == "actor" {
                    Ok(json!(err))
                } else {
                    Ok(json!(
                        err.is_none() && s.phase == "shrine-draft" && c.kind == "choose-shrine"
                    ))
                }
            }
            "apply" | "simulate" | "player" | "error" => {
                let mut c: Command = parse(a[0].take())?;
                if op != "simulate" && (s.seed.missing() || s.rng.missing()) {
                    return Err("权威结算需要完整随机状态；玩家视图不能代替GameState。".into());
                }
                if op == "simulate" && (!s.seed.missing() || !s.rng.missing() || a[1] != true) {
                    return Err("模拟局面禁止携带裁判随机状态。".into());
                }
                if op == "player" {
                    let actor = index(&a[1]);
                    if let Some(m) = options::actor_error(s, actor, &c) {
                        return Err(m.into());
                    }
                    if c.kind == "choose-shrine" {
                        c.player = Some(actor)
                    }
                }
                TAPE.set((op == "simulate" || op == "apply") && a[1] == true);
                let result = command::apply_runtime(s, &c, cat);
                TAPE.set(false);
                if op == "error" {
                    return Ok(json!(result.err().map(error)));
                }
                let mut next = result.map_err(error)?;
                if op == "simulate" {
                    // 搜索不携带战报。保留结算时产生的序号，避免宿主再改快照导致句柄失效。
                    next.log = Default::default();
                    next.events.clear();
                }
                let patch = changes(s, &next);
                self.save(to, next, false)?;
                Ok(patch)
            }
            _ => queries::read(&op, s, q, a, cat),
        }
    }
}

fn fields(v: &Value, names: &[&str]) -> Result<Value, String> {
    let mut out = json!({});
    for &k in names {
        if let Some(x) = v.get(k) {
            if !(x.is_boolean() || x.is_string() || x.is_number()) {
                return Err("公开字段类型无效。".into());
            }
            out[k] = x.clone();
        }
    }
    Ok(out)
}
fn event(v: &Value, hidden: bool) -> Result<Value, String> {
    if hidden {
        return Ok(json!({"id":fields(v,&["id"])?["id"],"type":"turn","text":"神龛选择中"}));
    }
    let mut out = fields(
        v,
        &[
            "id", "type", "unitId", "owner", "amount", "text", "ultimate", "action", "stage",
            "ability", "causeId", "parentId",
        ],
    )?;
    for k in ["from", "to"] {
        if let Some(p) = v.get(k) {
            out[k] = fields(p, &["x", "y"])?
        }
    }
    for k in ["actor", "subject"] {
        if let Some(u) = v.get(k) {
            out[k] = fields(u, &["id", "owner", "kind", "size", "x", "y"])?
        }
    }
    for k in ["area", "path"] {
        if let Some(list) = v.get(k) {
            out[k] = Value::Array(
                options::array(list)
                    .iter()
                    .map(|p| fields(p, &["x", "y"]))
                    .collect::<Result<_, _>>()?,
            )
        }
    }
    Ok(out)
}
fn projection(s: &State, viewer: usize, display: bool) -> Result<Value, String> {
    for d in s.deaths.iter() {
        fields(d, &["id", "kind", "group", "owner", "ply", "revived"])?;
    }
    let mut p = runtime::observe(s, viewer)?;
    if display {
        let hidden = s.shrine_draft.as_ref().filter(|d| !d.revealed);
        p["log"] = if let Some(d) = hidden {
            let mut log = vec!["第0回合 · 双方各抽3个神龛，锁定后同时揭示。".to_owned()];
            for seat in 1..=2 {
                if d.committed[seat] {
                    log.push(format!("{seat}方已锁定神龛。"))
                }
            }
            json!(log)
        } else {
            json!(s.log)
        };
        p["events"] = Value::Array(
            s.events
                .iter()
                .map(|v| event(v, hidden.is_some()))
                .collect::<Result<_, _>>()?,
        );
    }
    Ok(p)
}

// 仅输出发生改变的字段。单位列表中未改变的同索引项用空值表示，宿主从旧快照独立复制。
fn changes(before: &State, after: &State) -> Value {
    let old = json!(before);
    let mut set = json!(after);
    let remove: Vec<_> = old
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| set.get(k.as_str()).is_none())
        .collect();
    let fields = set.as_object_mut().unwrap();
    fields.retain(|k, v| old.get(k) != Some(v));
    for key in ["units", "landmarks", "deaths"] {
        if let Some(items) = fields.get_mut(key).and_then(Value::as_array_mut) {
            for (i, row) in items.iter_mut().enumerate() {
                if old[key][i] == *row {
                    *row = Value::Null;
                }
            }
        }
    }
    json!({"set":set,"remove":remove})
}
