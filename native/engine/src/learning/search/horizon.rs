//! 阶段 S2（FH-EMCTS 风格）：对 S1a 选出的 Top-k 根候选使用 CRN 配对随机带，
//! 在后续回合以 0-搜索策略贪心批量前瞻至目标深度，零树分支拉长战略视野。
use super::{Environment, Progress, Reply, Request, leaf_value};
use crate::learning::{
    ffi::{Front, TransitionOrigin},
    random::Random,
};
use crate::model::Command;
use rustc_hash::FxHashSet as HashSet;

// 正常 3 ply 约 10-30 步原子动作；48 步熔断可在训练初期策略未收敛时避免无效踱步耗费算力。
const HORIZON_STEP_LIMIT: usize = 48;

#[derive(Clone, Copy, Default)]
pub(super) struct HorizonConfig {
    pub depth: usize,
    pub candidates: usize,
    pub scenarios: usize,
}

enum Pending {
    Policy(Front),
    Boundary,
}

struct Rollout {
    candidate: usize,
    scenario: usize,
    pos_id: u64,
    actor: usize,
    ply: f64,
    cursor: usize,
    steps: usize,
    done: bool,
    value: f64,
    pending: Option<Pending>,
}

pub(super) struct HorizonRunner {
    config: HorizonConfig,
    root_actor: usize,
    target_ply: f64,
    value_temperature: f64,
    candidates: Vec<usize>,
    q_before: Vec<f64>,
    tapes: Vec<Vec<u32>>,
    // 仅追踪本推演器新创建的临时样本 ID，绝不释放 Host 已保留（Retained）或搜索树持有的局面。
    owned: HashSet<u64>,
    rollouts: Vec<Rollout>,
    wave_indices: Vec<usize>,
    pub encodes: usize,
    pub cost: f64,
}

impl HorizonRunner {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start(
        config: HorizonConfig,
        root_actor: usize,
        root_ply: f64,
        value_temperature: f64,
        candidates: Vec<(usize, f64, Command, String)>,
        host: &mut impl Environment,
        rng: &mut Random,
    ) -> Result<Self, String> {
        let mut tapes: Vec<Vec<u32>> = (0..config.scenarios).map(|_| Vec::new()).collect();
        let mut owned = HashSet::default();
        let mut rollouts = Vec::with_capacity(candidates.len() * config.scenarios);
        let mut edge_indices = Vec::with_capacity(candidates.len());
        let mut q_before = Vec::with_capacity(candidates.len());
        for (c_idx, (edge_idx, base_q, command, key)) in candidates.into_iter().enumerate() {
            edge_indices.push(edge_idx);
            q_before.push(base_q);
            for (s_idx, tape) in tapes.iter_mut().enumerate() {
                let seed = Self::tape_seed(tape, 0, rng);
                let (next, origin) = host.transition(0, &command, &key, seed)?;
                let fresh = origin != TransitionOrigin::Retained && next.id != 0;
                let cursor = usize::from(origin == TransitionOrigin::Stochastic);
                let (done, value) = match &next.winner {
                    Some(winner) => {
                        let v = winner_value(winner, root_actor);
                        (true, v)
                    }
                    None => (false, 0.),
                };
                let pos_id = next.id;
                let actor = next.actor;
                let ply = next.ply;
                if done {
                    if fresh {
                        host.discard_sample(pos_id);
                    }
                } else if fresh {
                    owned.insert(pos_id);
                }
                rollouts.push(Rollout {
                    candidate: c_idx,
                    scenario: s_idx,
                    pos_id: if done { 0 } else { pos_id },
                    actor,
                    ply,
                    cursor,
                    steps: 1,
                    done,
                    value,
                    pending: None,
                });
            }
        }
        Ok(Self {
            config,
            root_actor,
            target_ply: root_ply + config.depth as f64,
            value_temperature,
            candidates: edge_indices,
            q_before,
            tapes,
            owned,
            rollouts,
            wave_indices: Vec::new(),
            encodes: 0,
            cost: 0.,
        })
    }

    fn tape_seed(tape: &mut Vec<u32>, cursor: usize, rng: &mut Random) -> u32 {
        if cursor == tape.len() {
            tape.push(rng.simulation_seed());
        }
        tape[cursor]
    }

    fn maybe_discard(&mut self, host: &mut impl Environment, old_id: u64, skip_index: usize) {
        if !self.owned.contains(&old_id) {
            return;
        }
        let still_used = self
            .rollouts
            .iter()
            .enumerate()
            .any(|(i, r)| i != skip_index && !r.done && r.pos_id == old_id);
        if !still_used {
            self.owned.remove(&old_id);
            host.discard_sample(old_id);
        }
    }

    fn release_all(&mut self, host: &mut impl Environment) {
        for r in &mut self.rollouts {
            r.pos_id = 0;
        }
        for id in self.owned.drain() {
            host.discard_sample(id);
        }
    }

    /// 消费本波批回复并推进全部未完成推演，返回下一批待评估请求或完成汇总。
    pub(super) fn step(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        replies: Vec<Reply>,
    ) -> Result<Option<Progress>, String> {
        if !self.wave_indices.is_empty() {
            if replies.len() != self.wave_indices.len() {
                return Err("长视野批回复数量与请求不符".into());
            }
            let indices = std::mem::take(&mut self.wave_indices);
            for (r_idx, reply) in indices.into_iter().zip(replies) {
                self.encodes += 1;
                self.cost += reply.cost;
                let pending = self.rollouts[r_idx]
                    .pending
                    .take()
                    .ok_or("长视野推演缺少待处理请求")?;
                match pending {
                    Pending::Boundary => {
                        let calibrated = leaf_value(reply.values[0] as f64, self.value_temperature);
                        let sign = if self.rollouts[r_idx].actor == self.root_actor {
                            1.
                        } else {
                            -1.
                        };
                        let old_id = self.rollouts[r_idx].pos_id;
                        self.rollouts[r_idx].value = sign * calibrated;
                        self.rollouts[r_idx].done = true;
                        self.rollouts[r_idx].pos_id = 0;
                        self.maybe_discard(host, old_id, r_idx);
                    }
                    Pending::Policy(first_front) => {
                        let pos_id = self.rollouts[r_idx].pos_id;
                        let cmd = greedy_command(host, pos_id, first_front, &reply.context)?;
                        self.apply_command(host, rng, r_idx, cmd)?;
                    }
                }
            }
        }

        let mut requests = Vec::new();
        for r_idx in 0..self.rollouts.len() {
            while !self.rollouts[r_idx].done {
                let pos_id = self.rollouts[r_idx].pos_id;
                let ply = self.rollouts[r_idx].ply;
                let steps = self.rollouts[r_idx].steps;
                if ply >= self.target_ply || steps >= HORIZON_STEP_LIMIT {
                    let bundle = host.encode(pos_id)?;
                    self.rollouts[r_idx].pending = Some(Pending::Boundary);
                    self.wave_indices.push(r_idx);
                    requests.push(Request {
                        context: pos_id,
                        bundle,
                        boundary: true,
                    });
                    break;
                }
                // 轻量即时胜招检查：若当前行动方有确定胜着，直接结算无需再调网络。
                if host.immediate_win(pos_id, false)?.is_some() {
                    let sign = if self.rollouts[r_idx].actor == self.root_actor {
                        1.
                    } else {
                        -1.
                    };
                    self.rollouts[r_idx].value = sign;
                    self.rollouts[r_idx].done = true;
                    self.rollouts[r_idx].pos_id = 0;
                    self.maybe_discard(host, pos_id, r_idx);
                    break;
                }
                // 单选确定前缀无需网络，直接沿合法唯一路径走到底。
                let mut prefix = 0;
                let decided = loop {
                    let front = host.decode(pos_id, prefix)?;
                    if let Some(cmd) = front.command {
                        break Ok(cmd);
                    }
                    if front.next.is_empty() {
                        // 异常空前缀按边界估值收尾，避免整局中断。
                        break Err(None);
                    }
                    if front.next.len() == 1 {
                        prefix = front.next[0];
                        continue;
                    }
                    break Err(Some(front));
                };
                match decided {
                    Ok(cmd) => {
                        self.apply_command(host, rng, r_idx, cmd)?;
                    }
                    Err(Some(front)) => {
                        let bundle = host.encode(pos_id)?;
                        self.rollouts[r_idx].pending = Some(Pending::Policy(front));
                        self.wave_indices.push(r_idx);
                        requests.push(Request {
                            context: pos_id,
                            bundle,
                            boundary: false,
                        });
                        break;
                    }
                    Err(None) => {
                        let bundle = host.encode(pos_id)?;
                        self.rollouts[r_idx].pending = Some(Pending::Boundary);
                        self.wave_indices.push(r_idx);
                        requests.push(Request {
                            context: pos_id,
                            bundle,
                            boundary: true,
                        });
                        break;
                    }
                }
            }
        }

        if requests.is_empty() {
            self.release_all(host);
            Ok(None)
        } else {
            Ok(Some(Progress::Batch(requests)))
        }
    }

    fn apply_command(
        &mut self,
        host: &mut impl Environment,
        rng: &mut Random,
        r_idx: usize,
        cmd: Command,
    ) -> Result<(), String> {
        let scen = self.rollouts[r_idx].scenario;
        let cursor = self.rollouts[r_idx].cursor;
        let old_id = self.rollouts[r_idx].pos_id;
        // 推演器自建临时节点绝不挂 retain_child，无需为查询空 children 表做 JSON 序列化。
        let owned_key;
        let key: &str = if self.owned.contains(&old_id) {
            ""
        } else {
            owned_key = serde_json::to_string(&cmd).map_err(|e| e.to_string())?;
            &owned_key
        };
        let seed = Self::tape_seed(&mut self.tapes[scen], cursor, rng);
        let (next, origin) = host.transition(old_id, &cmd, key, seed)?;
        let fresh = origin != TransitionOrigin::Retained && next.id != 0;
        if origin == TransitionOrigin::Stochastic {
            self.rollouts[r_idx].cursor += 1;
        }
        self.rollouts[r_idx].steps += 1;
        if let Some(winner) = &next.winner {
            let val = winner_value(winner, self.root_actor);
            let next_id = next.id;
            self.rollouts[r_idx].value = val;
            self.rollouts[r_idx].done = true;
            self.rollouts[r_idx].pos_id = 0;
            if fresh && next_id != old_id {
                host.discard_sample(next_id);
            }
            self.maybe_discard(host, old_id, r_idx);
        } else {
            if fresh {
                self.owned.insert(next.id);
            }
            self.rollouts[r_idx].pos_id = next.id;
            self.rollouts[r_idx].actor = next.actor;
            self.rollouts[r_idx].ply = next.ply;
            if next.id != old_id {
                self.maybe_discard(host, old_id, r_idx);
            }
        }
        Ok(())
    }

    pub(super) fn results(&self) -> Vec<(usize, f64)> {
        let m = self.config.scenarios.max(1) as f64;
        let mut sums = vec![0.0_f64; self.candidates.len()];
        for r in &self.rollouts {
            sums[r.candidate] += r.value;
        }
        self.candidates
            .iter()
            .zip(sums)
            .map(|(&edge_idx, s)| (edge_idx, s / m))
            .collect()
    }

    pub(super) fn audit(&self) -> serde_json::Value {
        let q_after: Vec<f64> = self.results().into_iter().map(|(_, q)| q).collect();
        serde_json::json!({
            "depth": self.config.depth,
            "candidates": self.candidates,
            "scenarios": self.config.scenarios,
            "encodes": self.encodes,
            "cost": self.cost,
            "q_before": self.q_before,
            "q_after": q_after,
        })
    }
}

fn winner_value(winner: &serde_json::Value, root_actor: usize) -> f64 {
    if winner == "draw" {
        0.
    } else if winner.as_u64() == Some(root_actor as u64) {
        1.
    } else {
        -1.
    }
}

fn greedy_command(
    host: &mut impl Environment,
    pos_id: u64,
    mut front: Front,
    ctx: &crate::learning::policy::Context,
) -> Result<Command, String> {
    loop {
        if let Some(cmd) = front.command {
            return Ok(cmd);
        }
        if front.next.is_empty() {
            return Err("长视野贪心解码遇到空前缀".into());
        }
        let chosen = if front.next.len() == 1 {
            front.next[0]
        } else {
            let logits = ctx.score(
                &front.options.features,
                &front.options.ids,
                &front.options.paths,
            )?;
            let best_i = (1..logits.len()).fold(0, |a, b| if logits[b] > logits[a] { b } else { a });
            front.next[best_i]
        };
        front = host.decode(pos_id, chosen)?;
    }
}
