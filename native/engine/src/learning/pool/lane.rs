//! 逐局搜索和正式提交；随机数、手工计划与根版本归所属工作线程所有。
use super::{Array, Config, Record};
use crate::{
    learning::{
        ffi::{Bundle, Host, Info},
        random::{Functions, Random},
        search::{Progress, Repetitions, Reply, Request, Search, SearchResult, Supervision},
        timing::{self, Phase},
    },
    model::Command,
};
use serde_json::{Value, json};
use std::sync::Arc;

type LearningSample = (Info, Arc<Bundle>, Vec<Supervision>, i64, usize);

pub enum Advanced {
    Request(Request),
    Record(Record),
}

pub struct Lane {
    pub game: Value,
    pub steps: u64,
    pub info: Info,
    pub root_version: Option<i64>,
    pub done: bool,
    host: Host,
    rng: Random,
    root_rng: Option<Random>,
    root_teacher: Option<Value>,
    advice: Option<Command>,
    search: Option<Search>,
    answer: Option<Reply>,
    deep: bool,
    repetitions: Repetitions,
    config: Arc<Config>,
}

impl Lane {
    pub fn new(input: &Value, config: Arc<Config>, functions: Functions) -> Result<Self, String> {
        let game = input["game"].clone();
        let mut host = Host::new(game["seed"].as_u64().ok_or("缺少对局seed")? as u32)?;
        let restored = &input["restored"];
        if !restored.is_null() {
            host.restore(&restored["environment"])?;
            if !restored["teacher"].is_null() {
                host.teacher_restore(&restored["teacher"]);
            }
        }
        let rng = Random::from_value(
            if restored.is_null() {
                &input["rng"]
            } else {
                &restored["rng"]
            },
            functions,
        )?;
        Ok(Self {
            game,
            steps: restored["steps"].as_u64().unwrap_or(0),
            info: host.info_typed(0)?,
            root_version: restored["root_version"].as_i64(),
            done: false,
            host,
            rng,
            root_rng: None,
            root_teacher: None,
            advice: None,
            search: None,
            answer: None,
            deep: false,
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

    pub fn reply(&mut self, answer: Reply) {
        self.root_version = Some(answer.version);
        self.answer = Some(answer);
    }

    fn teacher_turn(&self) -> bool {
        self.game["opponent"] == "demo"
            || (self.game["opponent"] == "teacher"
                && self.info.actor as u64 != self.game["learner"].as_u64().unwrap_or(1))
    }

    fn teacher_decisions(
        &mut self,
        command: &Command,
        weight: f64,
    ) -> Result<Vec<Supervision>, String> {
        let mut decisions = vec![];
        for (prefix, index) in self.host.trace_typed(0, command)? {
            let front = self.host.decode_typed(0, prefix)?;
            if front.next.len() > 1 {
                let mut target = vec![0.; front.next.len()];
                target[index] = 1.;
                decisions.push(Supervision {
                    options: front.options,
                    target: target.into(),
                    weight,
                });
            }
        }
        Ok(decisions)
    }

    pub fn advance(&mut self) -> Result<Advanced, String> {
        let evaluation = self.game["evaluation"].as_bool().unwrap_or(false);
        if self.search.is_none() {
            self.root_rng = Some(self.rng.clone());
            self.deep = if evaluation {
                true
            } else {
                self.rng.random() < self.config.full_fraction
            };
            if self.teacher_turn() {
                self.root_teacher = Some(self.host.teacher_snapshot());
                let difficulty = self.game["difficulty"]
                    .as_str()
                    .unwrap_or("easy")
                    .to_owned();
                let command = self.host.teacher_next(&difficulty)?;
                let sample = if self.game["opponent"] == "demo"
                    && !evaluation
                    && self.game["holdout"] != true
                {
                    let (info, bundle) = self.host.encode_typed(0, true)?;
                    Some((info, bundle, self.teacher_decisions(&command, 1.)?, -1, 0))
                } else {
                    None
                };
                return Ok(Advanced::Record(self.commit(command, sample, None)?));
            }
            let trajectory = !evaluation
                && !self.deep
                && self.config.trajectory_fraction > 0.
                && self.game["opponent"] == "self"
                && self.game["start_id"].is_null()
                && self.rng.random() < self.config.trajectory_fraction;
            self.search = Some(
                Search::new(
                    if self.deep {
                        self.config.simulations
                    } else {
                        self.config.fast_simulations
                    },
                    self.config.depth,
                    !evaluation && self.game["opponent"] != "evaluation",
                )
                .compare_root(self.config.comparison && self.deep)
                .sample_policy(trajectory)
                .leaf_values(self.config.lazy_value)
                .turn_pairs(if self.host.own_turn() {
                    self.config.turn_pairs
                } else {
                    0
                })
                .screen(self.config.turn_screen, self.config.turn_candidates)
                .prefix_pairs(self.config.prefix_pair_fraction)
                .confirm_reversals(
                    self.config.confirm_reversals
                        && self.deep
                        && !evaluation
                        && self.host.board_turn(),
                )
                .check_reply(
                    self.config.comparison
                        && self.deep
                        && self.config.reply_interval > 0
                        && self
                            .steps
                            .wrapping_add(self.game["id"].as_u64().unwrap_or(0))
                            .wrapping_add(1)
                            .is_multiple_of(self.config.reply_interval),
                ),
            );
        }
        match self.search.as_mut().unwrap().advance(
            &mut self.host,
            &mut self.rng,
            self.answer.take(),
        )? {
            Progress::Request(request) => {
                // 根编码只在有真实选择时请求。复用教师标注的位置，将其作为一个挑战者。
                if request.kind == 0
                    && request.context == 0
                    && self.deep
                    && self.config.comparison
                    && !evaluation
                    && self.config.turn_pairs == 0
                    && self.game["holdout"] != true
                    && self.config.teacher_label_interval > 0
                    && (self.game["opponent"] == "self"
                        || self.game["learner"] == self.info.actor as u64)
                    && (self.steps + self.game["id"].as_u64().unwrap_or(0))
                        .is_multiple_of(self.config.teacher_label_interval)
                {
                    let command = self.host.teacher_advice("medium")?;
                    self.search
                        .as_mut()
                        .unwrap()
                        .propose(self.host.trace_typed(0, &command)?);
                    self.advice = Some(command);
                }
                Ok(Advanced::Request(request))
            }
            Progress::Done(result) => {
                let mut index = if self.config.temperature == 0. {
                    let mut best = 0;
                    for i in 1..result.policy.len() {
                        if result.policy[i] > result.policy[best] {
                            best = i;
                        }
                    }
                    best
                } else {
                    let mut probability: Vec<f64> = result
                        .policy
                        .iter()
                        .map(|p| (*p as f64).powf(1. / self.config.temperature))
                        .collect();
                    let sum = crate::learning::search::sum_f64(&probability);
                    for p in &mut probability {
                        *p /= sum;
                    }
                    self.rng.choice(&probability)?
                };
                // 从开局就免回合截断的自对弈中取固定子集；每局最多随机分配一次 A/B。
                // 两条命令只有实际执行的一条取得真实结果；这个观测与搜索估值分开。
                if !evaluation
                    && self.game["opponent"] == "self"
                    && self.game["ply_limit"] == 0
                    && self.game["id"].as_u64().unwrap_or(0).is_multiple_of(4)
                    && self.game["comparison_trial"].is_null()
                    && let Some(n) = &result.evidence
                    && n.taught
                    && !n.saw_root_terminal
                    && self.host.board_turn()
                    && n.preferred != n.incumbent
                    && n.before < 0.5 - 1e-7
                {
                    let chose_b = self.rng.random() < 0.5;
                    index = if chose_b { n.challenger } else { n.incumbent };
                    self.game["comparison_trial"] = json!({"step":self.steps,"actor":result.info.actor,
                        "version":result.version,"advantage":n.advantage,"chose_b":chose_b,
                        "reference":n.reference,"before":n.before,
                        "a":result.edges[n.incumbent].command,"b":result.edges[n.challenger].command});
                }
                let command = result.edges[index].command.clone();
                let learning = self.game["opponent"] == "self"
                    || self.game["opponent"] == "demo"
                    || result.info.actor as u64 == self.game["learner"].as_u64().unwrap_or(1);
                // 落子已由搜索选定。按局号错开绝对步数，暂停恢复无需另存计数或消耗随机数。
                let mut sample = None;
                if learning
                    && !evaluation
                    && self.game["holdout"] != true
                    && let Some(bundle) = &result.bundle
                {
                    let mut decisions = if self.deep {
                        result.supervision.clone()
                    } else {
                        vec![]
                    };
                    let interval = self.config.teacher_label_interval;
                    let mut teacher_prefixes = 0;
                    if !result.evidence.as_ref().is_some_and(|e| e.taught)
                        && interval > 0
                        && self.config.turn_pairs == 0
                        && self
                            .steps
                            .wrapping_add(self.game["id"].as_u64().unwrap_or(0))
                            .is_multiple_of(interval)
                    {
                        let advice = match self.advice.take() {
                            Some(advice) => advice,
                            None => self.host.teacher_advice(if self.config.comparison {
                                "medium"
                            } else {
                                "easy"
                            })?,
                        };
                        let labels = self.teacher_decisions(
                            &advice,
                            if self.config.comparison { 0.25 } else { 0.5 },
                        )?;
                        teacher_prefixes = labels.len();
                        decisions.extend(labels);
                    }
                    if !decisions.is_empty() || result.evidence.is_some() {
                        sample = Some((
                            result.info.clone(),
                            bundle.clone(),
                            decisions,
                            result.version,
                            teacher_prefixes,
                        ));
                    }
                }
                Ok(Advanced::Record(self.commit(
                    command,
                    sample,
                    Some(&result),
                )?))
            }
        }
    }

    fn commit(
        &mut self,
        mut command: Command,
        mut sample: Option<LearningSample>,
        mut result: Option<&SearchResult>,
    ) -> Result<Record, String> {
        let _scope = timing::scope(Phase::CommitRecord);
        let mut escaped = false;
        if (self.config.turn_pairs > 0 || self.config.trajectory_fraction > 0.)
            && !self.teacher_turn()
            && result.is_some_and(|r| r.bundle.is_some() && r.trajectory.is_none())
            && let Some(other) =
                self.repetitions
                    .choose(&mut self.host, self.info.ply, &command, &mut self.rng)?
        {
            command = other;
            sample = None;
            result = None;
            escaped = true;
        }
        let board_turn = result.is_some_and(|r| r.evidence.is_some()) && self.host.board_turn();
        let info = self.host.apply(&command)?;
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
        let sample = sample.map(|(root, bundle, decisions, version, teacher_prefixes)| {
            arrays.extend(Array::bundle(&bundle));
            let mut metadata = vec![];
            for decision in decisions {
                let index = arrays.len();
                let count = decision.target.len();
                arrays.push(Array { values: decision.options, shape: vec![count, 704] });
                arrays.push(Array { values: decision.target, shape: vec![count] });
                metadata.push(json!({"options":index,"target":index+1,"weight":decision.weight}));
            }
            json!({"actor":root.actor,"ply":root.ply,"version":version,"bundle":[0,1,2,3],"decisions":metadata,"teacher_prefixes":teacher_prefixes})
        });
        let mut metadata = json!({"game":self.game,"info":info.value(),"command":command,
            "steps":self.steps,"done":self.done,"truncation":truncation,"sample":sample});
        if escaped {
            metadata["repetition_explored"] = json!(true);
        }
        if let Some(t) = result.and_then(|r| r.trajectory.as_ref())
            && self.game["holdout"] != true
        {
            metadata["trajectory"] = t.clone();
        }
        if let Some(r) = result
            && let Some(e) = &r.evidence
        {
            let mut note = json!(e);
            note["a"] = json!(r.edges[e.incumbent].command);
            note["b"] = json!(r.edges[e.challenger].command);
            note["actor"] = json!(r.info.actor);
            note["ply"] = json!(r.info.ply);
            note["version"] = json!(r.version);
            note["board_turn"] = json!(board_turn);
            metadata["comparison"] = note;
        }
        if truncation.is_some() {
            metadata["environment"] = self.host.snapshot();
        }
        if self.config.comparison
            && !self.done
            && self.game["evaluation"] != true
            && self.game["start_id"].is_null()
            && matches!(self.steps, 64 | 256 | 768 | 1536)
            && (self.game["holdout"] == true
                || self.game["opponent"] == "demo"
                || (self.game["opponent"] == "self"
                    && self.game["id"].as_u64().unwrap_or(0).is_multiple_of(8)))
        {
            metadata["start_environment"] = self.host.snapshot();
        }
        if self.config.comparison
            && !self.done
            && self.game["opponent"] == "self"
            && self.game["holdout"] != true
            && self.game["evaluation"] != true
            && (matches!(self.steps, 8 | 64) || self.steps.is_multiple_of(256))
            && metadata.get("start_environment").is_none()
        {
            // 每局只留最近一个候选训练局面，等自然终局后才能关联真实价值。
            metadata["value_environment"] = self.host.snapshot();
        }
        if self.config.audit {
            let mut audit = json!({"rng_after":self.rng.snapshot()});
            if let Some(result) = result {
                audit["edges"] = json!(result.edges.iter().map(|e| json!({"command":e.command,"prior":e.prior,"visits":e.visits,"total":e.total})).collect::<Vec<_>>());
                audit["policy"] = json!(result.policy);
                audit["graph_nodes"] = json!(result.graph_nodes);
                audit["transpositions"] = json!(result.transpositions);
            }
            metadata["audit"] = audit;
        }
        self.info = info;
        self.search = None;
        self.root_rng = None;
        self.root_teacher = None;
        self.advice = None;
        self.root_version = None;
        Ok(Record { metadata, arrays })
    }

    pub fn snapshot(&self) -> Value {
        let teacher = if self.game["opponent"] == "demo" || self.game["opponent"] == "teacher" {
            self.root_teacher
                .clone()
                .unwrap_or_else(|| self.host.teacher_snapshot())
        } else {
            Value::Null
        };
        let mut snapshot = json!({"game":self.game,"environment":self.host.snapshot(),"steps":self.steps,
            "rng":self.root_rng.as_ref().unwrap_or(&self.rng).snapshot(),"root_version":self.root_version,"teacher":teacher});
        if self.config.turn_pairs > 0 || self.config.trajectory_fraction > 0. {
            snapshot["repetitions"] = json!(self.repetitions);
        }
        snapshot
    }
}
