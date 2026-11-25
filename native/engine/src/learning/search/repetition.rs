//! 同一公开局面再次出现时，优先探索此前没有从该局面走过的合法命令。
use crate::learning::{ffi::Host, random::Random};
use crate::model::Command;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Repetitions {
    ply: f64,
    steps: usize,
    recent: VecDeque<(String, String)>,
    #[serde(default)]
    remaining: usize,
}

impl Repetitions {
    pub fn choose(
        &mut self,
        host: &mut Host,
        ply: f64,
        command: &Command,
        rng: &mut Random,
    ) -> Result<Option<Command>, String> {
        if self.ply != ply {
            self.ply = ply;
            self.steps = 0;
            self.remaining = 0;
            self.recent.clear();
        }
        self.steps += 1;
        if self.steps < 8 {
            return Ok(None);
        }
        let key = host.repetition_key(0)?;
        let mut encoded = serde_json::to_string(command).map_err(|e| e.to_string())?;
        let mut alternate = None;
        if self.remaining == 0 && self.recent.iter().any(|(k, c)| k == &key && c == &encoded) {
            self.remaining = 16;
        }
        if self.remaining > 0 {
            self.remaining -= 1;
            let seed = rng.simulation_seed();
            let original = encoded.clone();
            let mut best = (usize::MAX, usize::MAX);
            let mut tried = Vec::new();
            for _ in 0..8 {
                let mut prefix = 0;
                let proposed = loop {
                    let front = host.decode_typed(0, prefix)?;
                    if let Some(c) = front.command {
                        break c;
                    }
                    if front.next.is_empty() {
                        return Err("重复局面的合法前缀没有后继".into());
                    }
                    let i = if front.next.len() == 1 {
                        0
                    } else {
                        rng.choice(&vec![1. / front.next.len() as f64; front.next.len()])?
                    };
                    prefix = front.next[i];
                };
                let candidate = serde_json::to_string(&proposed).map_err(|e| e.to_string())?;
                if tried.contains(&candidate) {
                    continue;
                }
                tried.push(candidate.clone());
                // 一步预览只用独立情景随机流；优先去近期到过次数较少的公开局面。
                let child = host.sample(0, &proposed, seed)?;
                let successor = host.repetition_key(child.id);
                host.discard_sample(child.id);
                let successor = successor?;
                let rank = (
                    self.recent.iter().filter(|(k, _)| k == &successor).count(),
                    self.recent
                        .iter()
                        .filter(|(k, c)| k == &key && c == &candidate)
                        .count(),
                );
                if rank < best {
                    best = rank;
                    alternate = (candidate != original).then_some(proposed);
                    encoded = candidate;
                    if rank == (0, 0) {
                        break;
                    }
                }
            }
        }
        if self.recent.len() == 32 {
            self.recent.pop_front();
        }
        self.recent.push_back((key, encoded));
        Ok(alternate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_generic_command_explores_a_different_legal_choice_after_restore() {
        let mut host = Host::new(713).unwrap();
        for kind in ["summon", "summon", "begin"] {
            let mut cmd = Command::new(kind);
            if kind == "summon" {
                cmd.ultimate = Some(false);
            }
            host.apply(&cmd).unwrap();
        }
        let original = host.snapshot();
        let command = Command::new("end");
        let mut tracker = Repetitions::default();
        let mut rng = crate::learning::random::testing();
        for _ in 0..8 {
            assert!(
                tracker
                    .choose(&mut host, 1., &command, &mut rng)
                    .unwrap()
                    .is_none()
            );
        }
        let mut restored: Repetitions = serde_json::from_value(serde_json::json!(tracker)).unwrap();
        let other = restored
            .choose(&mut host, 1., &command, &mut rng)
            .unwrap()
            .unwrap();
        assert_ne!(serde_json::json!(other), serde_json::json!(command));
        assert_eq!(host.snapshot(), original);
        host.apply(&other).unwrap();
    }
}
