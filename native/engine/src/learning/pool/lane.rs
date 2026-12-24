//! 逐局搜索和正式提交；随机数、手工计划与根版本归所属工作线程所有。
use super::{Array, Config, Record};
use crate::{
    learning::{
        ffi::{Bundle, Host, Info},
        random::Random,
        search::{
            DEFAULT_STEP_LIMIT, Progress, Repetitions, Reply, Request, Search, SearchResult,
            Supervision, Tree,
        },
        timing::{self, Phase},
    },
    model::Command,
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;

type LearningSample = (Info, Arc<Bundle>, Vec<Supervision>, i64);

// 策反保留棋子 ID。辅助监督跟踪原阵营的留存，身份仅交给回放，不进入网络或搜索。
fn retention_key(u: &crate::model::Unit) -> Option<String> {
    (u.side() != 0 && u.live()).then(|| format!("{}:{}", u.owner, u.id))
}

fn policy_arrays(arrays: &mut Vec<Array>, bundle: &Bundle, labels: &[Supervision]) -> Value {
    let start = arrays.len();
    arrays.extend(Array::bundle(bundle));
    let mut decisions = vec![];
    for label in labels {
        let i = arrays.len();
        let count = label.target.len();
        arrays.extend(Array::options(&label.options, count));
        arrays.push(Array::floats(&label.target, vec![count]));
        decisions.push(json!({"options":[i,i+1,i+2],"target":i+3,"weight":label.weight}));
    }
    json!({"bundle":(start..start+6).collect::<Vec<_>>(),"decisions":decisions})
}

pub enum Advanced {
    Request(Request, Option<Request>),
    Batch(Vec<Request>),
    Record(Record),
}

// 只用公开状态判断是否值得看完整回应，不把局面评分或裁判随机状态带入调度。
fn critical(s: &crate::model::State, catalog: &crate::model::Catalog) -> bool {
    if !s.pending.is_empty()
        || s.phase == "synthesis"
        || s.bases[1].min(s.bases[2]) <= 60.
        || !s.siphons.is_empty()
        || s.hazards.iter().any(|h| h.due <= s.ply + 2.)
        || s.ice_marks.iter().any(|m| {
            // 冰标按来源的个人时钟到期，冲锋号令可以使该时钟领先。
            m.due <= s.ply + s.unit(&m.source_id).map_or(0., |u| u.offset) + 2.
        })
    {
        return true;
    }
    s.units.iter().any(|u| {
        if u.side() == 0 || !u.live() {
            return false;
        }
        if u.effects
            .iter()
            .any(|e| matches!(e.kind.as_str(), "execute" | "convert"))
        {
            return true;
        }
        let d = catalog.by_kind(&u.kind);
        let base = crate::geometry::base_point(3 - u.owner);
        d.attack > 0.
            && crate::geometry::cell_iter(u, u.at())
                .any(|at| crate::geometry::distance(at, base) <= d.range + u.range_bonus)
    })
}

pub struct Lane {
    pub game: Value,
    pub steps: u64,
    pub info: Info,
    pub root_version: Option<i64>,
    pub done: bool,
    pub(super) host: Host,
    rng: Random,
    root_rng: Option<Random>,
    root_temperature: Option<f64>,
    root_simulations: Option<usize>,
    root_depth: Option<usize>,
    root_slow: Option<bool>,
    root_deep: Option<bool>,
    root_critical: Option<bool>,
    root_step_limit: Option<usize>,
    root_teacher: Option<Value>,
    tree: Tree,
    search: Option<Search>,
    answers: [Option<Reply>; 2],
    batch_answers: Vec<Option<Reply>>,
    prefetched: Option<(u64, bool)>,
    repetitions: Repetitions,
    config: Arc<Config>,
}

impl Lane {
    pub fn new(input: &Value, config: Arc<Config>) -> Result<Self, String> {
        let game = input["game"].clone();
        let mut host = Host::new(game["seed"].as_u64().ok_or("缺少对局seed")? as u32)?;
        if !matches!(game["opponent"].as_str(), Some("self" | "history"))
            && !(game["evaluation"] == true && game["opponent"] == "teacher")
        {
            return Err("训练仅支持当前或历史模型对弈".into());
        }
        let restored = &input["restored"];
        if !restored.is_null() {
            host.restore(&restored["environment"])?;
            if !restored["teacher"].is_null() {
                host.teacher_restore(&restored["teacher"]);
            }
        } else if let Some(opening) = input.get("opening").filter(|v| !v.is_null()) {
            if (game["endgame"] == true) == (game["course"] == true)
                || game["opponent"] != "self"
                || game["evaluation"] == true
            {
                return Err("仅自产残局或低血量课程自对弈可使用公开起点".into());
            }
            host.start_from_public(opening)?;
        } else if game["endgame"] == true || game["course"] == true {
            return Err("缺少残局公开起点".into());
        }
        let rng = Random::from_value(if restored.is_null() {
            &input["rng"]
        } else {
            &restored["rng"]
        })?;
        Ok(Self {
            game,
            steps: restored["steps"].as_u64().unwrap_or(0),
            info: host.info_typed(0)?,
            root_version: restored["root_version"].as_i64(),
            done: false,
            host,
            rng,
            root_rng: None,
            root_temperature: restored["root_temperature"].as_f64(),
            root_simulations: restored["root_simulations"].as_u64().map(|n| n as usize),
            root_depth: restored["root_depth"].as_u64().map(|n| n as usize),
            root_slow: restored["root_slow"].as_bool(),
            root_deep: restored["root_deep"].as_bool(),
            root_critical: None,
            root_step_limit: restored["root_step_limit"].as_u64().map(|n| n as usize),
            root_teacher: None,
            tree: serde_json::from_value(
                restored
                    .get("tree")
                    .cloned()
                    .unwrap_or_else(|| json!(Tree::default())),
            )
            .map_err(|e| e.to_string())?,
            search: None,
            answers: [None, None],
            batch_answers: Vec::new(),
            prefetched: None,
            repetitions: serde_json::from_value(
                restored
                    .get("repetitions")
                    .cloned()
                    .unwrap_or_else(|| json!(Repetitions::default())),
            )
            .map_err(|e| e.to_string())?,
            config,
        })
    }

    pub fn model(&self) -> i64 {
        if self.game["opponent"] == "history"
            && self.info.actor as u64 != self.game["learner"].as_u64().unwrap_or(1)
        {
            self.game["version"].as_i64().unwrap_or(-1)
        } else {
            self.game["actor_version"]
                .as_i64()
                .or(self.root_version)
                .unwrap_or(-1)
        }
    }

    pub fn reply(&mut self, index: usize, answer: Reply) {
        if !self.batch_answers.is_empty() {
            self.batch_answers[index] = Some(answer);
            return;
        }
        if index == 0 {
            self.root_version = Some(answer.context.head.version);
        }
        self.answers[index] = Some(answer);
    }

    // 只给从标准开局出发的学习席增加看完回应的机会。历史对手、残局和课程沿用旧预算。
    fn opening(&self) -> bool {
        self.info.ply <= 10.
            && self.game["endgame"] != true
            && self.game["course"] != true
            && (self.game["opponent"] == "self" || self.game["learner"] == self.info.actor as u64)
    }

    fn root_is_critical(&mut self) -> bool {
        *self
            .root_critical
            .get_or_insert_with(|| critical(self.host.public_state(), &self.host.catalog))
    }

    fn draw_budget(&mut self, cfg: super::Schedule, ticket: f64) -> (bool, bool) {
        if ticket >= cfg.policy {
            return (false, false);
        }
        // 在普通与关键之间取一半增量。同一张签，关键开局不叠乘，不突破慢搜份额。
        let deep = ticket < cfg.deep
            || (ticket < cfg.deep * cfg.critical
                && ((ticket < cfg.deep * (1. + cfg.critical) * 0.5 && self.opening())
                    || self.root_is_critical()));
        (true, deep)
    }

    pub fn advance(&mut self) -> Result<Advanced, String> {
        let evaluation = self.game["evaluation"].as_bool().unwrap_or(false);
        if self.search.is_none() {
            if evaluation
                && self.game["opponent"] == "teacher"
                && self.info.actor as u64 != self.game["learner"].as_u64().unwrap_or(1)
            {
                self.root_teacher = Some(self.host.teacher_snapshot());
                let command = self
                    .host
                    .teacher_next(self.game["difficulty"].as_str().unwrap_or("easy"))?;
                return Ok(Advanced::Record(self.commit(command, None, None)?));
            }
            let warmup_game = !evaluation && self.game["warmup"].as_bool().unwrap_or(false);
            if self.root_slow.is_none() {
                let (slow, deep) = if evaluation || warmup_game {
                    (evaluation, evaluation)
                } else {
                    let cfg = *self.config.schedule.lock().unwrap();
                    let ticket = self.rng.random();
                    self.draw_budget(cfg, ticket)
                };
                self.root_slow = Some(slow);
                self.root_deep = Some(deep);
            }
            let slow = self.root_slow.unwrap();
            // 三档共用一张签，热调只作用于随后新开的根。
            self.root_rng = Some(self.rng.clone());
            let step_limit = *self.root_step_limit.get_or_insert_with(|| {
                if evaluation {
                    DEFAULT_STEP_LIMIT
                } else if warmup_game {
                    1
                } else if !slow {
                    self.config.fast_step_limit
                } else if self.root_deep == Some(true) {
                    self.config.step_limit.load(Ordering::Relaxed)
                } else {
                    self.config
                        .local_step_limit
                        .min(self.config.step_limit.load(Ordering::Relaxed))
                }
            });
            let simulations = *self.root_simulations.get_or_insert_with(|| {
                let configured = self.config.simulations.load(Ordering::Relaxed);
                if warmup_game {
                    configured.min(4)
                } else if !slow {
                    self.config.fast_simulations.min(configured)
                } else {
                    configured
                }
            });
            let is_critical = self.root_is_critical();
            let target_depth = if self.config.afterstate_turn && !is_critical {
                1
            } else {
                self.config.depth
            };
            let depth = *self.root_depth.get_or_insert(target_depth);
            let mut search = Search::new(
                simulations,
                depth,
                *self.root_temperature.get_or_insert_with(|| {
                    if evaluation {
                        0.
                    } else {
                        self.config.temperature.load()
                    }
                }),
                self.config.audit,
            )
            .with_step_limit(step_limit)
            .with_value_temperature(if warmup_game {
                1.
            } else {
                self.config.value_temperature
            })
            .with_warmup(warmup_game)
            .with_policy(slow && !evaluation)
            .with_learning(
                !evaluation
                    && (self.game["opponent"] == "self"
                        || self.game["learner"] == self.info.actor as u64),
            );
            if self.config.horizon_depth > depth
                && step_limit == DEFAULT_STEP_LIMIT
                && !warmup_game
            {
                search = search.with_horizon(
                    self.config.horizon_depth,
                    self.config.horizon_candidates,
                    self.config.horizon_scenarios,
                );
            }
            self.search = Some(search);
            #[cfg(feature = "search-probe")]
            if self.config.audit
                && !evaluation
                && !self.config.training_batches
                && self.game["opponent"] == "self"
                && self.game["endgame"] == true
            {
                self.search.as_mut().unwrap().configure_probe(&self.game)?;
            }
        }
        let search = self.search.as_mut().unwrap();
        let mut progress = if !self.batch_answers.is_empty() {
            let replies: Vec<Reply> = std::mem::take(&mut self.batch_answers)
                .into_iter()
                .map(|r| r.ok_or_else(|| "长视野批回应缺失".to_string()))
                .collect::<Result<_, _>>()?;
            search.advance_batch(
                &mut self.host,
                &mut self.rng,
                replies,
                &self.tree,
                &self.repetitions,
            )?
        } else {
            search.advance(
                &mut self.host,
                &mut self.rng,
                self.answers[0].take(),
                &self.tree,
                &self.repetitions,
            )?
        };
        if let Some(expected) = self.prefetched.take() {
            // 同一局两行可以被分入不同批次，返回顺序与消费顺序无关。
            if !matches!(&progress, Progress::Request(r) if (r.context, r.boundary) == expected) {
                return Err("预取位置或边界与串行搜索不一致".into());
            }
            progress = search.advance(
                &mut self.host,
                &mut self.rng,
                self.answers[1].take(),
                &self.tree,
                &self.repetitions,
            )?;
        }
        match progress {
            Progress::Blocked { reason, .. } if evaluation || !self.config.training_batches => {
                Err(reason)
            }
            Progress::Blocked { context, reason } => {
                // 搜索没有提交命令。只交还该槽和出错节点的公开观察，不生成训练标签。
                let observation = self.host.public_observation(context)?;
                self.done = true;
                Ok(Advanced::Record(Record {
                    metadata: json!({
                        "done": true, "game": {"id": self.game["id"]}, "steps": self.steps,
                        "blocked": {"reason": reason, "root": context == 0, "observation": observation}
                    }),
                    arrays: vec![],
                }))
            }
            Progress::Request(request) => {
                let second = if self.config.training_batches && !evaluation && request.boundary {
                    search.prefetch(&mut self.host, &mut self.rng)?
                } else {
                    None
                };
                self.prefetched = second.as_ref().map(|r| (r.context, r.boundary));
                Ok(Advanced::Request(request, second))
            }
            Progress::Batch(requests) => {
                self.batch_answers = (0..requests.len()).map(|_| None).collect();
                Ok(Advanced::Batch(requests))
            }
            Progress::Done(result) => {
                let mut result = *result;
                let sample = result.bundle.take().map(|bundle| {
                    (
                        result.info.clone(),
                        bundle,
                        std::mem::take(&mut result.supervision),
                        result.version,
                    )
                });
                self.tree = std::mem::take(&mut result.tree);
                Ok(Advanced::Record(self.commit(
                    result.command.clone(),
                    sample,
                    Some(&result),
                )?))
            }
        }
    }

    fn commit(
        &mut self,
        command: Command,
        sample: Option<LearningSample>,
        result: Option<&SearchResult>,
    ) -> Result<Record, String> {
        let _scope = timing::scope(Phase::CommitRecord);
        // 三个固定实体之后依次是在场单位。反应快照与手牌没有跨时刻存活标签。
        let unit_ids = sample.as_ref().map(|_| {
            self.host
                .public_state()
                .units
                .iter()
                .map(retention_key)
                .collect::<Vec<_>>()
        });
        let key_decision = self.root_is_critical();
        self.repetitions.push(self.host.repetition_key(0)?);
        let info = self.host.apply(&command)?;
        let key = serde_json::to_string(&command).map_err(|e| e.to_string())?;
        self.tree.descend(
            &key,
            format!("{:032x}", info.key.short),
            self.info.ply == info.ply,
        );
        self.steps += 1;
        let limit = self.game["ply_limit"].as_u64().unwrap_or(0);
        let truncation = if info.winner.is_some() {
            None
        } else if self.steps >= self.config.max_commands {
            Some("command_limit")
        } else if limit != 0 && info.ply > limit as f64 {
            Some("ply_limit")
        } else {
            None
        };
        self.done = info.winner.is_some() || truncation.is_some();
        let mut arrays = vec![];
        let sample = sample.map(|(root, bundle, decisions, version)| {
            let result = result.expect("学习行必有根搜索结果");
            let mut row = policy_arrays(&mut arrays, &bundle, &decisions);
            row["actor"] = json!(root.actor);
            row["ply"] = json!(root.ply);
            row["version"] = json!(version);
            row["decision"] = json!(result.decision);
            row["slow"] = json!(self.root_slow);
            row["policy_weight"] = json!(result.policy_quality);
            if !result.proven && !decisions.is_empty() {
                let paired = decisions.iter().filter(|r| r.deployment).count();
                if paired > 0 {
                    row["deployment_comparisons"] = json!(paired);
                }
                let den = decisions.iter().map(|r| r.weight).sum::<f64>();
                row["policy_kl"] =
                    json!(decisions.iter().map(|r| r.weight * r.kl).sum::<f64>() / den);
                row["policy_tv"] =
                    json!(decisions.iter().map(|r| r.weight * r.tv).sum::<f64>() / den);
            }
            row["proven"] = json!(result.proven);
            row["wdl"] = json!(result.root_wdl);
            if self.root_deep == Some(true) && result.simulations > 0 {
                row["root_return_sum"] = json!(result.root_return_sum);
                row["simulations"] = json!(result.simulations);
            }
            row["unit_ids"] = json!(unit_ids);
            row
        });
        let mut metadata = json!({"game":self.game,"info":info.value(),"command":command,
            "steps":self.steps,"done":self.done,"truncation":truncation,"sample":sample});
        if !metadata["sample"].is_null()
            && let Some((bundle, labels)) = result.and_then(|r| r.comparison.as_ref())
        {
            metadata["comparison"] = policy_arrays(&mut arrays, bundle, labels);
        }
        if truncation.is_some() {
            metadata["environment"] = self.host.snapshot();
        }
        if !self.done
            && info.ply != self.info.ply
            && self.game["opponent"] == "self"
            && self.game["course"] != true
            && self.game["endgame"] != true
        {
            let course = self.game["collect_course"] == true
                && info.ply >= 8.
                && (info.ply - 8.) % 5. == 0.
                && self.host.public_state().units.len() >= 6;
            if course || self.game["collect_endgame"] == true {
                metadata["opening"] = self.host.public_observation(0)?;
                metadata["course_start"] = json!(course);
            }
        }
        if info.ply != self.info.ply && self.game["evaluation"] != true {
            let hp: std::collections::BTreeMap<_, _> = self
                .host
                .public_state()
                .units
                .iter()
                .filter_map(|u| Some((retention_key(u)?, (u.hp / u.max_hp.max(1.)).clamp(0., 1.))))
                .collect();
            metadata["info"]["unit_hp"] = json!(hp);
        }
        if let Some(r) = result {
            metadata["critical"] = json!(key_decision);
            if !key_decision && self.opening() {
                metadata["opening_boost"] = json!(true);
            }
            metadata["encodes"] = json!(r.encodes);
            metadata["cost"] = json!(r.cost);
            metadata["boundaries"] = json!(r.boundaries);
        }
        metadata["slow"] = json!(self.root_slow);
        metadata["deep"] = json!(self.root_deep);
        if self.config.audit {
            let mut audit = result.map(|r| r.audit.clone()).unwrap_or_else(|| json!({}));
            audit["rng_after"] = self.rng.snapshot();
            metadata["audit"] = audit;
        }
        self.info = info;
        self.search = None;
        self.root_rng = None;
        self.root_temperature = None;
        self.root_simulations = None;
        self.root_depth = None;
        self.root_slow = None;
        self.root_deep = None;
        self.root_critical = None;
        self.root_step_limit = None;
        self.root_teacher = None;
        self.root_version = None;
        Ok(Record { metadata, arrays })
    }

    pub fn snapshot(&self) -> Value {
        let teacher = if self.game["evaluation"] == true && self.game["opponent"] == "teacher" {
            self.root_teacher
                .clone()
                .unwrap_or_else(|| self.host.teacher_snapshot())
        } else {
            Value::Null
        };
        let snapshot = json!({"game":self.game,"environment":self.host.snapshot(),"steps":self.steps,
            "rng":self.root_rng.as_ref().unwrap_or(&self.rng).snapshot(),"root_version":self.root_version,"teacher":teacher,
            "tree":self.tree,"repetitions":self.repetitions,"root_temperature":self.root_temperature,
            "root_simulations":self.root_simulations,"root_depth":self.root_depth,
            "root_step_limit":self.root_step_limit,
            "root_slow":self.root_slow,"root_deep":self.root_deep});
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{ffi::TransitionOrigin, random::testing};

    #[test]
    fn retention_tracks_side_without_changing_game_identity() {
        let (catalog, mut s) = crate::runtime::play_state(73);
        crate::runtime::place_unit(&mut s, "5", 1, 5., 2., "u62", &catalog);
        let unit = s.unit_mut("u62").unwrap();
        let before = retention_key(unit).unwrap();
        unit.hp = 91.;
        assert_eq!(retention_key(unit).as_ref(), Some(&before));
        unit.owner = 2;
        assert_ne!(retention_key(unit).unwrap(), before);
        assert_eq!(unit.id.as_str(), "u62");
        unit.hp = 0.;
        assert_eq!(retention_key(unit), None);
    }

    #[test]
    fn early_training_redistributes_only_local_search() {
        let input = json!({"game":{"seed":713,"opponent":"self"}, "rng":testing().snapshot()});
        let mut lane = Lane::new(&input, Arc::new(Config::read(&json!({})).unwrap())).unwrap();
        let cfg = super::super::Schedule {
            policy: 0.25,
            deep: 0.1,
            critical: 3.,
        };
        lane.info.ply = 10.;
        assert_eq!(lane.draw_budget(cfg, 0.19), (true, true));
        assert_eq!(lane.draw_budget(cfg, 0.21), (true, false));
        assert_eq!(lane.draw_budget(cfg, 0.25), (false, false));
        assert_eq!(
            lane.draw_budget(
                super::super::Schedule {
                    critical: 1.,
                    ..cfg
                },
                0.19
            ),
            (true, false)
        );
        lane.info.ply = 11.;
        assert_eq!(lane.draw_budget(cfg, 0.19), (true, false));
        lane.info.ply = 1.;
        lane.game["opponent"] = json!("history");
        lane.game["learner"] = json!(3 - lane.info.actor);
        assert!(!lane.opening());
        lane.game["learner"] = json!(lane.info.actor);
        assert!(lane.opening());
        for k in ["course", "endgame"] {
            lane.game[k] = json!(true);
            assert!(!lane.opening());
            lane.game[k] = json!(false);
        }
    }

    #[test]
    fn critical_ice_marks_use_the_source_clock() {
        let (catalog, mut s) = crate::runtime::play_state(73);
        crate::runtime::place_unit(&mut s, "u24", 1, 3., 3., "tower", &catalog);
        for offset in [0., 2., 4.] {
            s.unit_mut("tower").unwrap().offset = offset;
            for remaining in [2., 3.] {
                s.ice_marks = serde_json::from_value(json!([{
                    "id":"ice", "owner":1, "sourceId":"tower", "x":4, "y":4,
                    "due":s.ply + offset + remaining
                }]))
                .unwrap();
                assert_eq!(critical(&s, &catalog), remaining <= 2.);
            }
        }
    }

    #[test]
    fn restored_root_keeps_depth_until_commit() {
        let mut input = json!({"game":{"seed":713,"opponent":"self"}, "rng":testing().snapshot()});
        let mut lane =
            Lane::new(&input, Arc::new(Config::read(&json!({"depth":2})).unwrap())).unwrap();
        assert!(matches!(lane.advance().unwrap(), Advanced::Request(..)));
        input["restored"] = lane.snapshot();
        let mut restored =
            Lane::new(&input, Arc::new(Config::read(&json!({"depth":3})).unwrap())).unwrap();
        assert!(matches!(restored.advance().unwrap(), Advanced::Request(..)));
        assert_eq!(restored.snapshot()["root_depth"], 2);
        let mut summon = Command::new("summon");
        summon.ultimate = Some(false);
        restored.commit(summon, None, None).unwrap();
        assert!(restored.snapshot()["root_depth"].is_null());
        assert!(matches!(restored.advance().unwrap(), Advanced::Request(..)));
        assert_eq!(restored.snapshot()["root_depth"], 3);
    }

    #[test]
    fn commit_keeps_same_ply_stats_and_cached_successors_across_plies() {
        let game = json!({"seed": 19, "opponent": "self"});
        let mut lane = Lane::new(
            &json!({"game": game, "rng": testing().snapshot()}),
            Arc::new(Config::read(&json!({})).unwrap()),
        )
        .unwrap();
        let mut env = lane.host.snapshot();
        env["state"]["summonSlots"] = json!(0);
        // 对手回合的合成窗口提供一条跨回合后仍可命中的确定性后继。
        env["state"]["hands"]["2"] =
            json!(["c1", "c2", "c3"].map(|id| json!({"id": id, "kind": "u28"})));
        lane.info = lane.host.restore(&env).unwrap();
        let ply = lane.info.ply;
        let mut parent = 0;
        let mut key = format!("{:032x}", lane.info.key.short);
        let budget = json!([16, 2, 96, true, 1.5_f64.to_bits()]);
        let mut tree = json!({"root": key, "version": 17, "nodes": {}, "budget":budget});
        let [begin, end, skip] = ["begin", "end", "skip-synthesis"].map(Command::new);
        let [
            (play_key, _, _),
            (next_key, _, next_encoding),
            (_, skip_id, _),
        ] = [&begin, &end, &skip].map(|command| {
            let cmd = serde_json::to_string(command).unwrap();
            let (child, origin) = lane
                .host
                .search_transition(parent, command, &cmd, 91)
                .unwrap();
            assert_eq!(origin, TransitionOrigin::Deterministic);
            let next = format!("{:032x}", child.key.short);
            tree["nodes"][&key][&cmd] = json!({"visits": 3, "total": 1.5, "child": next});
            lane.host.retain_child(parent, &cmd, child.id);
            key.clone_from(&next);
            parent = child.id;
            (next, child.id, lane.host.encode_typed(child.id).unwrap().1)
        });
        lane.tree = serde_json::from_value(tree).unwrap();

        lane.commit(begin, None, None).unwrap();
        assert_eq!(lane.info.ply, ply);
        let saved = serde_json::to_value(&lane.tree).unwrap();
        let end_key = serde_json::to_string(&end).unwrap();
        assert_eq!(saved["nodes"][&play_key][&end_key]["visits"], 3);

        lane.commit(end, None, None).unwrap();
        assert_eq!(lane.info.ply, ply + 1.);
        assert_eq!(
            serde_json::to_value(&lane.tree).unwrap(),
            json!({"root": next_key, "version": 17, "nodes": {}, "budget":budget})
        );
        assert!(Arc::ptr_eq(
            &next_encoding,
            &lane.host.encode_typed(0).unwrap().1
        ));
        let (child, origin) = lane
            .host
            .search_transition(0, &skip, &serde_json::to_string(&skip).unwrap(), 27)
            .unwrap();
        assert_eq!((child.id, origin), (skip_id, TransitionOrigin::Retained));
        assert_eq!(lane.host.snapshot()["state"]["rng"], env["state"]["rng"]);
    }
}
