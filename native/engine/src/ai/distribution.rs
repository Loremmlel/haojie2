use super::keys::SearchState;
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
#[derive(Default)]
pub struct Distribution {
    pub outcomes: Vec<Outcome>,
    pub sampled: bool,
    pub attempts: usize,
}
/// 不收集后继时只验证合法性，不保留分支局面，也不以采样代替穷举。
pub(crate) fn exact(
    s: &State,
    c: &Command,
    limit: usize,
    catalog: &Catalog,
    mut output: Option<&mut Distribution>,
) -> Result<bool, String> {
    let reforge = output.is_none() && c.kind == "cast" && c.mode.as_deref() == Some("double");
    let mut queue = VecDeque::from([(vec![], 1.)]);
    let mut completed = 0;
    while let Some((tape, weight)) = queue.pop_front() {
        if let Some(result) = &mut output {
            result.attempts += 1;
        }
        let (next, cuts) = chance::using(&tape, None, || {
            crate::resolution::without_presentation(|| crate::command::apply_runtime(s, c, catalog))
        });
        match next {
            Ok(mut state) => {
                completed += 1;
                if let Some(result) = &mut output {
                    state.events.clear();
                    state.log = Default::default();
                    result.outcomes.push(Outcome {
                        state: SearchState::new(state),
                        weight,
                    });
                }
            }
            Err(Failure::Uncertain) if cuts.is_some() => {
                let cuts = cuts.unwrap();
                // 普通局重铸抵达抽牌池时，两次献祭和可选的自选资格已全部通过。
                if reforge && cuts.len() == catalog.pools["normal"].len() + 1 {
                    completed += 1;
                    continue;
                }
                if (cuts.len() > 5 && !(c.kind == "summon" && limit >= 40 && tape.is_empty()))
                    || queue.len() + completed + cuts.len() > limit
                    || tape.len() >= 6
                {
                    if let Some(result) = &mut output {
                        result.sampled = true;
                    }
                    return Ok(false);
                }
                for pair in cuts.windows(2) {
                    let mut tape = tape.clone();
                    tape.push((pair[0] + pair[1]) / 2.);
                    queue.push_back((tape, weight * (pair[1] - pair[0])));
                }
            }
            Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => return Ok(false),
            Err(e) => return Err(format!("AI distribution {e:?}")),
        }
    }
    Ok(true)
}

pub fn distribution(
    s: &State,
    c: &Command,
    limit: usize,
    sampling: Option<(usize, &dyn Fn() -> u32)>,
    catalog: &Catalog,
) -> Result<Distribution, String> {
    let mut result = Distribution::default();
    if !exact(s, c, limit, catalog, Some(&mut result))? {
        result.outcomes.clear();
        if !result.sampled {
            return Ok(result);
        }
        let Some((samples, sample_seed)) = sampling else {
            return Ok(result);
        };
        let seed = sample_seed();
        for lane in 0..samples {
            result.attempts += 1;
            let (next, _) = chance::using(&[], Some((seed, lane, samples)), || {
                crate::resolution::without_presentation(|| {
                    crate::command::apply_runtime(s, c, catalog)
                })
            });
            match next {
                Ok(mut state) => {
                    state.events.clear();
                    state.log = Default::default();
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
        let key = outcome.state.position();
        if let Some(old) = grouped.get_mut(&key) {
            old.weight += outcome.weight;
        } else {
            grouped.insert(key, outcome);
        }
    }
    result.outcomes = grouped.into_values().collect();
    Ok(result)
}
