//! 仅供独立审计库测试。根动作保留正式的同类配对，后续只在实际随机转移时推进场景带。
use super::{Random, Search, TransitionOrigin};

#[derive(Default)]
pub(super) struct Probe {
    pub review_limit: usize,
    common: bool,
    tapes: Vec<Vec<u32>>,
    visits: Vec<usize>,
    round: usize,
    cursor: usize,
    streams: Vec<Random>,
}

impl Search {
    pub(crate) fn configure_probe(&mut self, game: &serde_json::Value) -> Result<(), String> {
        if !game["inner_rng"].is_null() {
            self.inner_rng = Some(Random::from_value(&game["inner_rng"])?);
        }
        let common = game["paired_chance"] == true;
        let limit = game["review_pairs"].as_u64().unwrap_or(4);
        if limit > 4 {
            return Err("复核对数越界".into());
        }
        if limit == 4 && !common && game["paired_inner"].is_null() {
            return Ok(());
        }
        let mut probe = Probe {
            common,
            review_limit: 2 * limit as usize,
            ..Default::default()
        };
        if !game["paired_inner"].is_null() {
            let streams = game["paired_inner"]
                .as_array()
                .ok_or("内部竞赛带格式错误")?;
            if streams.len() != self.budget + 4 {
                return Err("内部竞赛带数量错误".into());
            }
            probe.streams = streams
                .iter()
                .map(Random::from_value)
                .collect::<Result<_, _>>()?;
        }
        self.probe = Some(probe);
        Ok(())
    }
}

impl Probe {
    pub fn begin(
        &mut self,
        choice: usize,
        review: Option<usize>,
        inner: &mut Option<Random>,
    ) -> Result<(), String> {
        if !self.common && self.streams.is_empty() {
            return Ok(());
        }
        if self.visits.len() <= choice {
            self.visits.resize(choice + 1, 0);
        }
        self.round = self.visits[choice];
        self.visits[choice] += 1;
        self.cursor = 0;
        if !self.streams.is_empty() {
            let index = review.map_or(self.round, |r| self.streams.len() - 4 + r / 2);
            *inner = Some(self.streams.get(index).ok_or("内部竞赛带耗尽")?.clone());
        }
        Ok(())
    }

    pub fn seed(&mut self, fresh: u32) -> u32 {
        if !self.common {
            return fresh;
        }
        if self.tapes.len() <= self.round {
            self.tapes.resize_with(self.round + 1, Vec::new);
        }
        let tape = &mut self.tapes[self.round];
        if self.cursor == tape.len() {
            tape.push(fresh);
        }
        tape[self.cursor]
    }

    pub fn observe(&mut self, origin: TransitionOrigin) {
        self.cursor += usize::from(origin == TransitionOrigin::Stochastic);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::random::testing;
    use serde_json::json;

    #[test]
    fn settings_are_opt_in_and_validated() {
        let mut search = Search::new(16, 2, 0., true);
        search.configure_probe(&json!({})).unwrap();
        assert!(search.probe.is_none() && search.inner_rng.is_none());
        for args in [json!({"paired_inner":[]}), json!({"review_pairs":5})] {
            assert!(search.configure_probe(&args).is_err());
        }
        search.configure_probe(&json!({"review_pairs":2})).unwrap();
        assert_eq!(search.probe.unwrap().review_limit, 4);
    }

    #[test]
    fn chance_tape_advances_only_on_stochastic_steps() {
        let mut p = Probe {
            common: true,
            ..Default::default()
        };
        let mut inner = None;
        p.begin(0, None, &mut inner).unwrap();
        assert_eq!(p.seed(7), 7);
        p.observe(TransitionOrigin::Deterministic);
        assert_eq!(p.seed(8), 7);
        p.observe(TransitionOrigin::Stochastic);
        assert_eq!(p.seed(9), 9);
        // 即使根候选编号超过正常宽度，第一遍仍共用随机带。
        p.begin(17, None, &mut inner).unwrap();
        assert_eq!(p.seed(10), 7);
        p.observe(TransitionOrigin::Stochastic);
        assert_eq!(p.seed(11), 9);
        p.begin(0, None, &mut inner).unwrap();
        assert_eq!(p.seed(12), 12);
    }

    #[test]
    fn inner_tapes_align_by_visit_and_review_pair() {
        let mut r = testing();
        let mut streams = Vec::new();
        for _ in 0..20 {
            streams.push(r.clone());
            r.next_u64();
        }
        let mut p = Probe {
            streams,
            ..Default::default()
        };
        let mut draw = |i, extra| {
            let mut inner = None;
            p.begin(i, extra, &mut inner).unwrap();
            inner.unwrap().next_u64()
        };
        let first = draw(0, None);
        assert_eq!(first, draw(1, None));
        assert_ne!(first, draw(0, None));
        let review = draw(0, Some(0));
        assert_eq!(review, draw(1, Some(1)));
        assert_ne!(review, draw(0, Some(2)));
    }
}
