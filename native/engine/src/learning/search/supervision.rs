//! 从搜索结果生成条件策略目标。只读根的边与先验，确定性胜招单独生成充分监督。
use super::{Environment, Node, Options, Prefix, ROOT_Q_SCALE, deployment};
use indexmap::IndexMap;
use std::sync::Arc;

#[derive(Clone)]
pub struct Supervision {
    pub options: Arc<Options>,
    pub target: Arc<[f32]>,
    pub weight: f64,
    pub kl: f64,
    pub tv: f64,
    pub deployment: bool,
}

// 每个前缀的证败计数、到达概率和条件分布一起累积，标签保持首次访问顺序。
#[derive(Default)]
struct PrefixMass {
    mass: Vec<f64>,
    log_reach: f64,
    eliminated: usize,
}

impl PrefixMass {
    fn label(mut self, prefix: &Prefix) -> Option<Supervision> {
        for v in &mut self.mass {
            *v = v.max(0.);
        }
        let sum: f64 = self.mass.iter().sum();
        if sum == 0. {
            return None;
        }
        let target: Vec<_> = self.mass.iter().map(|x| (x / sum) as f32).collect();
        let changed = target
            .iter()
            .zip(&prefix.prior)
            .any(|(a, b)| (*a - *b as f32).abs() > 1e-7);
        if !changed {
            return None;
        }
        let (mut kl, mut tv) = (0., 0.);
        for (x, &prior) in self.mass.iter().zip(&prefix.prior) {
            let t = x / sum;
            if t > 0. {
                kl += t * (t.ln() - prior.max(f64::MIN_POSITIVE).ln());
            }
            tv += 0.5 * (t - prior).abs();
        }
        Some(Supervision {
            deployment: false,
            kl: kl.max(0.),
            tv,
            options: prefix.options.clone(),
            target: target.into(),
            weight: 0.5 * (self.log_reach + sum.ln()),
        })
    }
}

impl Node {
    pub(super) fn targets(&self, completion: f64, trials: &deployment::Trials) -> Vec<Supervision> {
        if self
            .edges
            .iter()
            .all(|e| e.outcome(self.info.actor) == Some(-1.))
            && self.agenda.is_empty()
        {
            return vec![];
        }
        let mut masses: IndexMap<usize, PrefixMass> = IndexMap::new();
        // 所有合法命令以混合完成值为基线，只回投实测叶相对基线的增量。
        for edge in &self.edges {
            let result = edge.outcome(self.info.actor);
            let gain = match result {
                Some(-1.) => -1.,
                outcome => (ROOT_Q_SCALE
                    * (outcome.unwrap_or_else(|| edge.effective_q(completion)) - completion))
                    .exp_m1(),
            };
            for path in &edge.paths {
                // 先按原路径顺序登记标签，再从叶向根累乘条件质量，深前缀无需相除。
                let mut log_mass = 0.;
                for &(p, i) in &path.path {
                    let prefix = &self.prefixes[&p];
                    if prefix.prior.len() > 1 {
                        let row = masses.entry(p).or_insert_with(|| PrefixMass {
                            mass: prefix.prior.clone(),
                            ..Default::default()
                        });
                        row.log_reach = log_mass;
                    }
                    log_mass += prefix.prior[i].max(f64::MIN_POSITIVE).ln();
                }
                let mut change = gain;
                let mut dead = result == Some(-1.);
                for &(p, i) in path.path.iter().rev() {
                    change *= self.prefixes[&p].prior[i];
                    if let Some(row) = masses.get_mut(&p) {
                        if dead {
                            // 证败子树按合法子项数精确清零，保留极小但仍合法的先验质量。
                            row.mass[i] = 0.;
                            row.eliminated += 1;
                            dead = row.eliminated == row.mass.len();
                        } else {
                            row.mass[i] += change;
                        }
                    }
                }
            }
        }
        // 前缀的目标质量正比于先验到达概率乘局部归一常数，公共根分母在步内约去。
        let mut labels: Vec<_> = masses
            .into_iter()
            .filter_map(|(p, row)| row.label(&self.prefixes[&p]).map(|label| (p, label)))
            .collect();
        let max = labels
            .iter()
            .map(|(_, r)| r.weight)
            .fold(f64::NEG_INFINITY, f64::max);
        for (_, row) in &mut labels {
            row.weight = (row.weight - max).exp().max(1e-12);
        }
        trials.split(self, &mut labels);
        // 根分布确有变化时，归一化后至少占本步策略梯度的三分之一。
        let suffix: f64 = labels
            .iter()
            .filter(|(p, _)| *p != 0)
            .map(|(_, r)| r.weight)
            .sum();
        labels
            .into_iter()
            .map(|(p, mut r)| {
                if p == 0 {
                    r.weight = r.weight.max(suffix * 0.5);
                }
                r
            })
            .collect()
    }
}

// 确定性取胜是独立的充分监督。没有选择的前缀不计入损失，不把证明写成访问率或 WDL。
pub(super) fn proof_labels(
    host: &mut impl Environment,
    id: u64,
    path: &[(usize, usize)],
) -> Result<Vec<Supervision>, String> {
    let mut rows = vec![];
    for &(p, i) in path {
        let front = host.decode(id, p)?;
        if front.next.len() > 1 {
            let mut target = vec![0.; front.next.len()];
            target[i] = 1.;
            rows.push(Supervision {
                deployment: false,
                kl: 0.,
                tv: 0.,
                options: front.options,
                target: target.into(),
                weight: 1.,
            });
        }
    }
    Ok(rows)
}
