//! 实体旁路。坐标候选共享同源查询及在场实体的键值点积。
use super::{ACTION_FEATURES, ACTION_IDS, CATEGORIES, bf16};

pub(super) const EXTRA: usize = 34;
const GATES: usize = CATEGORIES + 7 * 128;
const OUT: usize = GATES + 2;
const MODES: usize = OUT + 1;
const RELATIVE: usize = (MODES + 2) * 16;
const SPATIAL: usize = RELATIVE + 17 * 25 * 9;
pub(super) const WEIGHTS: usize = SPATIAL + 24;

pub(super) struct Head {
    rows: Vec<[f32; 16]>,
    relative: Vec<[f32; 9]>,
    spatial: [[f32; 8]; 3],
    active: bool,
}

impl Head {
    pub(super) fn new(raw: &[f32]) -> Self {
        let rows = raw[..RELATIVE].as_chunks::<16>().0.to_vec();
        let spatial: [[f32; 8]; 3] = raw[SPATIAL..].as_chunks::<8>().0.try_into().unwrap();
        Self {
            active: rows[OUT]
                .iter()
                .chain(spatial.iter().flatten())
                .any(|&w| w != 0.),
            rows,
            relative: raw[RELATIVE..SPATIAL].as_chunks::<9>().0.to_vec(),
            spatial,
        }
    }
}

struct Point {
    x: i32,
    y: i32,
    key: f32,
    value: f32,
    neutral: bool,
    logit: f32,
}

#[derive(Default)]
pub(super) struct Query {
    prefix: Option<([i32; 9], [u32; 2], bool)>,
    q: [f32; 16],
    category: [f32; 16],
    board: Vec<Point>,
}

impl Query {
    pub(super) fn score(
        &mut self,
        head: &Head,
        entities: &[[f32; EXTRA]],
        ids: &[i32; ACTION_IDS],
        a: &[f32; ACTION_FEATURES],
    ) -> f32 {
        if !head.active {
            return 0.;
        }
        let rows = &head.rows;
        // 类别、来源、目标已在主路校验。负引用对应的记录仍由主路读取。
        let modes = [bf16(a[0]), bf16(a[1])];
        let path = bf16(a[28]) > 0.5;
        let prefix = (ids[..9].try_into().unwrap(), modes.map(f32::to_bits), path);
        if self.prefix != Some(prefix) {
            self.prefix = Some(prefix);
            self.board.clear();
            let s = &entities[ids[7].max(0) as usize];
            let t = &entities[ids[8].max(0) as usize];
            self.category.fill(0.);
            for (i, &v) in ids[..7].iter().enumerate() {
                let row = &rows[CATEGORIES + 128 * i + v as usize];
                for (c, w) in self.category.iter_mut().zip(row) {
                    *c += w;
                }
            }
            for j in 0..16 {
                self.q[j] = (s[j]
                    + rows[GATES][j] * entities[0][j]
                    + rows[GATES + 1][j] * t[j]
                    + self.category[j]
                    + modes[0] * rows[MODES][j]
                    + modes[1] * rows[MODES + 1][j])
                    .tanh();
            }
        }
        let mut z = rows[ACTION_FEATURES];
        for (&v, row) in a.iter().zip(rows) {
            if v != 0. {
                let value = bf16(v);
                for (y, w) in z.iter_mut().zip(row) {
                    *y += value * w;
                }
            }
        }
        let mut score = 0.;
        for (j, y) in z.iter().enumerate() {
            score += (y + self.category[j]) * self.q[j] * rows[OUT][j];
        }
        if path || a[6..10].iter().any(|&v| bf16(v) > 0.5) {
            score += self.attend(head, entities, a, path);
        }
        score
    }

    fn attend(&mut self, head: &Head, entities: &[[f32; EXTRA]], a: &[f32], path: bool) -> f32 {
        if self.board.is_empty() {
            for token in entities.iter().filter(|t| t[32] > 0.) {
                let mut key = 0.;
                let mut value = 0.;
                let neutral = token[33] < 0.;
                let out = &head.spatial[if path {
                    1
                } else if neutral {
                    2
                } else {
                    0
                }];
                for j in 0..8 {
                    key += self.q[j] * token[16 + j];
                    value += token[24 + j] * (1. + self.q[8 + j]) * out[j];
                }
                self.board.push(Point {
                    x: token[32] as i32,
                    y: token[33].abs() as i32,
                    neutral: neutral && !path,
                    key,
                    value,
                    logit: 0.,
                });
            }
        }
        if self.board.is_empty() {
            return 0.;
        }
        let coord = |i: usize| (bf16(a[i]) * 13.).round() as i32;
        let x = coord(if path {
            26
        } else if bf16(a[6]) > 0.5 {
            2
        } else {
            5
        });
        let y = coord(if path {
            27
        } else if bf16(a[7]) > 0.5 {
            3
        } else {
            4
        });
        let use_x = i32::from(path || bf16(a[6]) > 0.5 || bf16(a[9]) > 0.5);
        let use_y = i32::from(path || bf16(a[7]) > 0.5 || bf16(a[8]) > 0.5);
        let sign = if entities.get(1).is_some_and(|row| row[33] == 13.) {
            -1
        } else {
            1
        };
        let mut max = f32::NEG_INFINITY;
        let mut other = 0_f32;
        for point in &mut self.board {
            let dx = point.x.saturating_sub(x).clamp(-8, 8) * use_x;
            let dy = point.y.saturating_sub(y).clamp(-12, 12) * use_y * sign;
            let rel = &head.relative[((dy + 12) * 17 + dx + 8) as usize];
            let mut offset = 0.;
            for (q, w) in self.q[8..].iter().zip(&rel[1..]) {
                offset += q * w;
            }
            point.logit = rel[0] + (point.key + offset) * 8f32.sqrt().recip();
            if point.neutral {
                other = other.max(point.logit);
            } else {
                max = max.max(point.logit);
            }
        }
        let (mut sum, mut weighted) = (0., 0.);
        let (mut nsum, mut nweighted) = (0., 0.);
        for point in &self.board {
            if point.neutral {
                let weight = (point.logit - other).exp();
                nsum += weight;
                nweighted += weight * point.value;
                continue;
            }
            let weight = (point.logit - max).exp();
            sum += weight;
            weighted += weight * point.value;
        }
        // 中立池单独保留一个零值空位。单座墓地仍有距离响应，旧池的分母不变。
        let normal = weighted / sum.max(f32::MIN_POSITIVE);
        if nsum > 0. {
            normal + nweighted / (nsum + (-other).exp())
        } else {
            normal
        }
    }
}
