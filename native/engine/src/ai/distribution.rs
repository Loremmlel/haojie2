use super::keys::{Keys, SearchState};
use crate::{
    chance,
    model::{Catalog, Command, Failure, State},
};
use std::{collections::VecDeque, rc::Rc};

#[derive(Clone)]
pub struct Outcome {
    pub state: Rc<SearchState>,
    pub weight: f64,
}
pub struct Distribution {
    pub outcomes: Vec<Outcome>,
    pub sampled: bool,
    pub attempts: usize,
}
pub fn distribution(
    s: &State,
    c: &Command,
    limit: usize,
    sampling: Option<(usize, &dyn Fn() -> u32)>,
    keys: &Keys,
    catalog: &Catalog,
) -> Result<Distribution, String> {
    let mut result = Distribution {
        outcomes: vec![],
        sampled: false,
        attempts: 0,
    };
    let run = |tape: &[f64], fallback| {
        chance::using(tape, fallback, || {
            crate::resolution::without_presentation(|| crate::command::apply_runtime(s, c, catalog))
        })
    };
    let mut queue = VecDeque::from([(vec![], 1.)]);
    while let Some((tape, weight)) = queue.pop_front() {
        result.attempts += 1;
        let (next, cuts) = run(&tape, None);
        match next {
            Ok(mut state) => {
                state.events.clear();
                state.extra.insert("log".into(), serde_json::json!([]));
                result.outcomes.push(Outcome {
                    state: SearchState::new(state),
                    weight,
                });
            }
            Err(Failure::Uncertain) if cuts.is_some() => {
                let cuts = cuts.unwrap();
                if (cuts.len() > 5 && !(c.kind == "summon" && limit >= 40 && tape.is_empty()))
                    || queue.len() + result.outcomes.len() + cuts.len() > limit
                    || tape.len() >= 6
                {
                    result.sampled = true;
                    break;
                }
                for pair in cuts.windows(2) {
                    let mut tape = tape.clone();
                    tape.push((pair[0] + pair[1]) / 2.);
                    queue.push_back((tape, weight * (pair[1] - pair[0])));
                }
            }
            Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => {
                result.outcomes.clear();
                return Ok(result);
            }
            Err(e) => return Err(format!("AI distribution {e:?}")),
        }
    }
    if result.sampled {
        result.outcomes.clear();
        let Some((samples, sample_seed)) = sampling else {
            return Ok(result);
        };
        let seed = sample_seed();
        for lane in 0..samples {
            result.attempts += 1;
            let (next, _) = run(&[], Some((seed, lane, samples)));
            match next {
                Ok(mut state) => {
                    state.events.clear();
                    state.extra.insert("log".into(), serde_json::json!([]));
                    result.outcomes.push(Outcome {
                        state: SearchState::new(state),
                        weight: 1. / samples as f64,
                    });
                }
                Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => {
                    result.outcomes.clear();
                    return Ok(result);
                }
                Err(e) => return Err(format!("AI sample {e:?}")),
            }
        }
    }
    let mut grouped = indexmap::IndexMap::<Rc<str>, Outcome>::new();
    for outcome in result.outcomes {
        let key = outcome.state.position(keys);
        if let Some(old) = grouped.get_mut(&key) {
            old.weight += outcome.weight;
        } else {
            grouped.insert(key, outcome);
        }
    }
    result.outcomes = grouped.into_values().collect();
    Ok(result)
}
