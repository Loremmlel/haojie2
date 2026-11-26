//! 保留最近正式落子的公开局面，跨单方回合识别无进展回环。
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Default, Clone, Deserialize, Serialize)]
pub(crate) struct Repetitions(VecDeque<[u64; 2]>);

impl Repetitions {
    pub fn push(&mut self, key: u128) {
        self.0.push_back([key as u64, (key >> 64) as u64]);
        if self.0.len() > 128 {
            self.0.pop_front();
        }
    }
    pub fn contains(&self, key: u128) -> bool {
        self.0.contains(&[key as u64, (key >> 64) as u64])
    }
}
