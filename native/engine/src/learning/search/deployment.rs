//! 根上同牌同模式的第一轮落点比较。只使用本轮实测，不改变边访问或完整命令评分。
use super::{Node, Options, ROOT_Q_SCALE, Supervision};
use crate::learning::encoding::{ACTION_FEATURES, ACTION_IDS};
use std::sync::Arc;

#[derive(Default)]
pub(super) struct Trials {
    pub active: bool,
    // 同一轮各落点从相同的模拟随机带出发，后续按命令序号配对。
    tape: Vec<u32>,
    values: Vec<(usize, f64)>,
    incomplete: bool,
}

impl Trials {
    pub fn seed(&mut self, depth: usize, fresh: u32) -> u32 {
        if !self.active {
            return fresh;
        }
        // 确定性路径可能命中缓存，跳过的命令不额外抽随机数。
        if self.tape.len() <= depth {
            self.tape.resize(depth + 1, 0);
        }
        let seed = &mut self.tape[depth];
        if *seed == 0 {
            *seed = fresh;
        }
        *seed
    }

    pub fn record(&mut self, choice: usize, value: f64, complete: bool) {
        self.incomplete |= !complete;
        self.values.push((choice, value));
        self.active = false;
    }

    pub fn split(&self, node: &Node, rows: &mut Vec<(usize, Supervision)>) {
        if self.incomplete
            || self.values.len() < 2
            || node
                .edges
                .iter()
                .any(|e| e.outcome(node.info.actor).is_some())
        {
            return;
        }
        // 一个终端参数前缀唯一确定手牌和冲锋模式。单牌的不同模式不互相归一。
        let mut groups = indexmap::IndexMap::<usize, Vec<(usize, f64)>>::new();
        for &(choice, value) in &self.values {
            let edge = &node.edges[choice];
            if edge.paths.len() == 1
                && let &[_, _, (mode, site)] = edge.paths[0].path.as_slice()
            {
                groups.entry(mode).or_default().push((site, value));
            }
        }
        for (mode, sites) in groups {
            if sites.len() < 2 {
                continue;
            }
            let Some((_, full)) = rows.iter_mut().find(|(p, _)| *p == mode) else {
                continue;
            };
            let prior = &node.prefixes[&mode].prior;
            let Some(mut comparison) = conditional(&full.options, prior, &sites) else {
                continue;
            };
            // 沿用原前缀的步内份额，保留全域未访问格与来源、动作两层的权重。
            full.weight *= 0.5;
            comparison.weight = full.weight;
            rows.push((mode, comparison));
        }
    }
}

fn conditional(options: &Options, prior: &[f64], sites: &[(usize, f64)]) -> Option<Supervision> {
    let mut mass = Vec::with_capacity(sites.len());
    let mut sum = 0.;
    let mut base = 0.;
    for &(i, q) in sites {
        let m = prior[i] * (ROOT_Q_SCALE * q).exp();
        mass.push(m);
        base += prior[i];
        sum += m;
    }
    if base <= 0. || sum <= 0. {
        return None;
    }
    let (mut kl, mut tv) = (0., 0.);
    for (&(i, _), m) in sites.iter().zip(&mut mass) {
        let p = prior[i] / base;
        *m /= sum;
        if *m > 0. {
            kl += *m * (m.ln() - p.max(f64::MIN_POSITIVE).ln());
        }
        tv += (*m - p).abs() * 0.5;
    }
    if tv <= 1e-7 {
        return None;
    }
    // 只复制这几个落点的候选行；状态、实体引用与完整部署标签继续共享。
    let mut features = Vec::with_capacity(sites.len() * ACTION_FEATURES);
    let mut ids = Vec::with_capacity(sites.len() * ACTION_IDS);
    debug_assert!(options.paths.is_empty());
    for &(i, _) in sites {
        features
            .extend_from_slice(&options.features[i * ACTION_FEATURES..(i + 1) * ACTION_FEATURES]);
        ids.extend_from_slice(&options.ids[i * ACTION_IDS..(i + 1) * ACTION_IDS]);
    }
    Some(Supervision {
        options: Arc::new(Options {
            features: features.into(),
            ids: ids.into(),
            paths: Arc::default(),
        }),
        target: mass.into_iter().map(|t| t as f32).collect(),
        weight: 0.,
        kl: kl.max(0.),
        tv,
        deployment: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_seeds_stop_at_the_first_round() {
        let mut t = Trials::default();
        assert_eq!(t.seed(0, 9), 9);
        t.active = true;
        assert_eq!(t.seed(1, 18), 18);
        t.record(0, 0.1, true);
        t.active = true;
        assert_eq!(t.seed(0, 13), 13);
        assert_eq!(t.seed(1, 35), 18);
        t.record(1, -0.1, false);
        assert!(t.incomplete);
        assert_eq!(t.seed(1, 77), 77);
    }

    #[test]
    fn conditional_preserves_prior_odds_and_keeps_entity_references() {
        let prior = [0.1, 0.6, 0.3];
        let options = Options {
            features: (0..3 * ACTION_FEATURES).map(|v| v as f32).collect(),
            ids: (0..3 * ACTION_IDS).map(|v| v as i32).collect(),
            paths: Arc::default(),
        };
        assert!(conditional(&options, &prior, &[(2, 0.4), (0, 0.4)]).is_none());
        let row = conditional(&options, &prior, &[(2, 0.1), (0, 0.5)]).unwrap();
        assert!(row.deployment);
        assert_eq!(row.target.len(), 2);
        let odds = row.target[1] / row.target[0];
        assert!((odds as f64 - 1.6_f64.exp() / 3.).abs() < 1e-6);
        assert_eq!(
            &row.options.ids[..ACTION_IDS],
            &options.ids[2 * ACTION_IDS..]
        );
        assert_eq!(
            &row.options.features[ACTION_FEATURES..],
            &options.features[..ACTION_FEATURES]
        );
    }
}
