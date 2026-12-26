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
type CheckOutcome = fn(&State, &Catalog) -> Result<bool, String>;

/// 解码只验证命令及可选的后继条件，不向搜索返回用于预检的代表局面。
pub(crate) fn exact_legal(
    s: &State,
    c: &Command,
    limit: usize,
    catalog: &Catalog,
    check: Option<CheckOutcome>,
) -> Result<bool, String> {
    exact(s, c, limit, catalog, None, check)
}

fn exact(
    s: &State,
    c: &Command,
    limit: usize,
    catalog: &Catalog,
    mut output: Option<&mut Distribution>,
    check: Option<CheckOutcome>,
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
                if let Some(check) = check
                    && !check(&state, catalog)?
                {
                    return Ok(false);
                }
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
                // 普通局双祭已结算完毕。牌面不影响出口，预检需要局面时只取首张作代表。
                if reforge && cuts.len() == catalog.pools["normal"].len() + 1 {
                    if check.is_some() {
                        let mut draw = tape;
                        draw.push(0.);
                        queue.push_front((draw, weight));
                    } else {
                        completed += 1;
                    }
                    continue;
                }
                let branches = cuts.len() - 1;
                if (branches > 4 && !(c.kind == "summon" && limit >= 40 && tape.is_empty()))
                    || queue.len() + completed + branches > limit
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
    if !exact(s, c, limit, catalog, Some(&mut result), None)? {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};
    use serde_json::json;

    #[test]
    fn reforge_legality_checks_the_board_without_replacing_the_search_draws() {
        let (catalog, mut s) = play_state(19);
        s.hands[1].push(serde_json::from_value(json!({"id":"card","kind":25})).unwrap());
        place_unit(&mut s, "1", 1, 3., 3., "a", &catalog);
        place_unit(&mut s, "1", 1, 3., 4., "b", &catalog);
        let cast = serde_json::from_value(json!({
            "type":"cast","mode":"double","cardId":"card","sacrificeIds":["a","b"]
        }))
        .unwrap();
        let input = json!(s);
        let removed =
            |state: &State, _: &Catalog| Ok(state.unit("a").is_none() && state.unit("b").is_none());
        assert!(exact_legal(&s, &cast, 64, &catalog, Some(removed)).unwrap());
        assert!(!exact_legal(&s, &cast, 64, &catalog, Some(|_, _| Ok(false))).unwrap());
        let full = distribution(&s, &cast, 64, None, &catalog).unwrap();
        assert!(full.sampled && full.outcomes.is_empty());
        let sampled = distribution(&s, &cast, 64, Some((3, &|| 19)), &catalog).unwrap();
        assert!(sampled.sampled);
        assert_eq!(sampled.outcomes.len(), 3);
        assert!(sampled.outcomes.iter().all(|o| o.weight == 1. / 3.));
        assert_eq!(json!(s), input);
    }

    #[test]
    fn certain_critical_keeps_later_immunities_independent() {
        let (catalog, mut s) = play_state(19);
        let u = place_unit(&mut s, "u8", 1, 3., 3., "attacker", &catalog);
        u.kills = 4.;
        u.hp = 20.;
        u.equipment.push(crate::model::Kind::Text("u28".into()));
        place_unit(&mut s, "17p", 2, 3., 4., "front", &catalog);
        place_unit(&mut s, "17p", 2, 3., 5., "rear", &catalog);
        let attack = serde_json::from_value(json!({
            "type":"attack", "unitId":"attacker", "targetId":"rear",
            "path":[{"x":3,"y":3},{"x":3,"y":4},{"x":3,"y":5}]
        }))
        .unwrap();
        let full = distribution(&s, &attack, 4, None, &catalog).unwrap();
        assert!(!full.sampled);
        assert_eq!(full.attempts, 7);
        let outcomes = |d: &Distribution| {
            d.outcomes
                .iter()
                .map(|o| (o.state.units[1].hp, o.state.units[2].hp, o.weight))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            outcomes(&full),
            [
                (25., 25., 0.25),
                (25., 5., 0.25),
                (5., 25., 0.25),
                (5., 5., 0.25)
            ]
        );
        let seed = || crate::canonical::digest(&json!("test")) as u32;
        let sampled = distribution(&s, &attack, 1, Some((2, &seed)), &catalog).unwrap();
        assert!(sampled.sampled);
        assert_eq!(outcomes(&sampled), [(25., 5., 1.)]);
    }

    #[test]
    fn exact_limit_counts_intervals_and_discards_partial_outcomes() {
        let (catalog, mut s) = play_state(19);
        for x in 1..=6 {
            let id = format!("u{x}");
            let u = place_unit(&mut s, "17p", 2, f64::from(x), 8., &id, &catalog);
            u.effects.push(
                serde_json::from_value(json!({
                    "type":"burn","owner":1,"from":5,"until":10,"amount":5
                }))
                .unwrap(),
            );
        }
        let end = Command::new("end");
        let full = distribution(&s, &end, 64, None, &catalog).unwrap();
        assert!(!full.sampled);
        assert_eq!(full.attempts, 127);
        assert_eq!(full.outcomes.len(), 64);
        assert!(full.outcomes.iter().all(|o| o.weight == 1. / 64.));
        let limited = distribution(&s, &end, 63, None, &catalog).unwrap();
        assert!(limited.sampled);
        assert!(limited.outcomes.is_empty());
    }
}
