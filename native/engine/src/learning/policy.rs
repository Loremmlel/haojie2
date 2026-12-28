//! v9.3 冻结动作头。每个网络版本一次导入，搜索节点只保留实际实体和记录行。
mod local;
use super::encoding::{ACTION_FEATURES, ACTION_IDS};
use super::ffi::{input, span};
use std::sync::Arc;

pub const WIDTH: usize = 32;
pub const ENTITY_WIDTH: usize = WIDTH + local::EXTRA;
const CATEGORIES: usize = ACTION_FEATURES + 1;
const SLOTS: usize = CATEGORIES + 7 * 128;
const GATES: usize = SLOTS + 7;
const PATH: usize = GATES + 4;
const OUTPUT: usize = PATH + 4;
const MAIN: usize = (OUTPUT + 1) * WIDTH;
pub const WEIGHTS: usize = MAIN + local::WEIGHTS;
type Row = [f32; WIDTH];

pub struct Head {
    pub version: i64,
    rows: Vec<Row>,
    local: local::Head,
}
pub struct Context {
    pub head: Arc<Head>,
    extra: Vec<[f32; local::EXTRA]>,
    rows: Vec<Row>,
}

impl Head {
    pub fn new(version: i64, raw: &[f32]) -> Result<Arc<Self>, String> {
        if version < 0 || raw.len() != WEIGHTS || raw.iter().any(|x| !x.is_finite()) {
            return Err("策略版本、权重长度或数值无效".into());
        }
        Ok(Arc::new(Self {
            version,
            rows: raw[..MAIN].as_chunks::<WIDTH>().0.to_vec(),
            local: local::Head::new(&raw[MAIN..]),
        }))
    }
}

fn add_scaled(y: &mut Row, x: &Row, a: f32) {
    for (to, v) in y.iter_mut().zip(x) {
        *to += a * v;
    }
}
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

// 正常批次全部有限。按位归并让编译器向量化，避免为每个浮点数设置提前返回分支。
fn finite_context(entities: &[f32], records: &[f32]) -> bool {
    entities
        .iter()
        .chain(records)
        .fold(true, |valid, v| valid & v.is_finite())
}

#[test]
fn context_checks_both_slices_including_short_tails() {
    let mut entities = [0.0; ENTITY_WIDTH];
    let mut records = [f32::MAX; WIDTH];
    assert!(finite_context(&[], &[]));
    assert!(finite_context(&entities, &records));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in [0, 31, ENTITY_WIDTH - 1] {
            entities[i] = bad;
            assert!(!finite_context(&entities, &records));
            entities[i] = 0.0;
        }
        records[WIDTH - 1] = bad;
        assert!(!finite_context(&entities, &records));
        records[WIDTH - 1] = 0.0;
    }
}

impl Context {
    pub fn new(head: Arc<Head>, entities: &[f32], records: &[f32]) -> Result<Self, String> {
        if !entities.len().is_multiple_of(ENTITY_WIDTH)
            || !records.len().is_multiple_of(WIDTH)
            || !finite_context(entities, records)
        {
            return Err("非有限策略表示或策略表宽度错误".into());
        }
        let n = entities.len() / ENTITY_WIDTH;
        let mut rows = Vec::with_capacity(n + records.len() / WIDTH);
        let mut extra = Vec::with_capacity(n);
        for token in entities.as_chunks::<ENTITY_WIDTH>().0 {
            rows.push(token[..WIDTH].try_into().unwrap());
            extra.push(token[WIDTH..].try_into().unwrap());
        }
        rows.extend_from_slice(records.as_chunks::<WIDTH>().0);
        Ok(Self { head, extra, rows })
    }

    fn lookup(&self, i: i32) -> Result<&Row, String> {
        let row = if i < 0 {
            self.extra.len() + i.unsigned_abs() as usize - 1
        } else if (i as usize) < self.extra.len() {
            i as usize
        } else {
            return Err("策略实体引用越界".into());
        };
        self.rows.get(row).ok_or_else(|| "策略记录引用越界".into())
    }

    pub fn score(&self, features: &[f32], ids: &[i32], paths: &[i32]) -> Result<Vec<f32>, String> {
        let _scope = super::timing::scope(super::timing::Phase::Policy);
        let count = features.len() / ACTION_FEATURES;
        if count == 0
            || features.len() != count * ACTION_FEATURES
            || ids.len() != count * ACTION_IDS
            || !paths.len().is_multiple_of(4)
        {
            return Err("候选张量布局错误".into());
        }
        let w = &self.head.rows;
        let global = self.lookup(0)?;
        let mut points = if paths.is_empty() {
            vec![]
        } else {
            vec![[0.; WIDTH]; count]
        };
        for p in paths.as_chunks::<4>().0 {
            let result = points.get_mut(p[0] as usize).ok_or("路径索引越界")?;
            let mut z = w[PATH + 3];
            for (i, scale) in [9., 13., 256.].into_iter().enumerate() {
                add_scaled(&mut z, &w[PATH + i], p[1 + i] as f32 / scale);
            }
            for j in 0..WIDTH {
                result[j] += z[j].max(0.);
            }
        }
        let mut scores = Vec::with_capacity(count);
        let mut local = local::Query::default();
        for (k, (a, index)) in features
            .as_chunks::<ACTION_FEATURES>()
            .0
            .iter()
            .zip(ids.as_chunks::<ACTION_IDS>().0)
            .enumerate()
        {
            let mut z = w[ACTION_FEATURES];
            for (i, &v) in a.iter().enumerate() {
                if v != 0. {
                    add_scaled(&mut z, &w[i], bf16(v));
                }
            }
            for (i, &v) in index[..7].iter().enumerate() {
                if !(0..128).contains(&v) {
                    return Err("动作类别越界".into());
                }
                add_scaled(&mut z, &w[CATEGORIES + 128 * i + v as usize], 1.);
            }
            let source = self.lookup(index[7])?;
            let target = self.lookup(index[8])?;
            let mut aux = [0.; WIDTH];
            let mut n = 0;
            for (&v, role) in index[9..]
                .iter()
                .zip([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6])
            {
                if v == 0 {
                    continue;
                }
                let token = self.lookup(v)?;
                n += 1;
                for j in 0..WIDTH {
                    aux[j] += token[j] * w[SLOTS + role][j];
                }
            }
            if n > 0 {
                add_scaled(&mut z, &aux, 1. / n as f32);
            }
            if !points.is_empty() {
                add_scaled(&mut z, &points[k], 1. / (bf16(a[10]) * 256.).max(1.));
            }
            let mut sum = 0.;
            for j in 0..WIDTH {
                let h = z[j]
                    + w[GATES][j] * source[j]
                    + w[GATES + 1][j] * target[j]
                    + w[GATES + 2][j] * global[j]
                    + w[GATES + 3][j] * source[j] * target[j];
                sum += h.max(0.) * w[OUTPUT][j];
            }
            scores.push(sum + local.score(&self.head.local, &self.extra, index, a));
        }
        Ok(scores)
    }
}

/// # Safety
/// 权重数组在调用中可读；返回的独占句柄由 hc_head_close 释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_head_new(
    version: i64,
    weights: *const f32,
    len: usize,
) -> *mut Arc<Head> {
    unsafe { input(weights, len) }
        .and_then(|w| Head::new(version, w))
        .map_or(std::ptr::null_mut(), |h| Box::into_raw(Box::new(h)))
}
/// # Safety
/// 只允许释放仍然存活的独占句柄一次。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_head_close(head: *mut Arc<Head>) {
    if !head.is_null() {
        drop(unsafe { Box::from_raw(head) });
    }
}
/// # Safety
/// 对拍入口。输入连续有效，输出独占且能容纳 count 个分数。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_head_score(
    head: *const Arc<Head>,
    table: *const f32,
    n: usize,
    m: usize,
    features: *const f32,
    ids: *const i32,
    count: usize,
    paths: *const i32,
    path_len: usize,
    out: *mut f32,
) -> i32 {
    let check = || -> Result<(), String> {
        let head = unsafe { input(head, 1)? }[0].clone();
        let table = unsafe {
            input(
                table,
                n.checked_mul(ENTITY_WIDTH)
                    .and_then(|x| x.checked_add(m.checked_mul(WIDTH)?))
                    .ok_or("策略表过大")?,
            )?
        };
        let (entities, records) = table.split_at(n * ENTITY_WIDTH);
        let ctx = Context::new(head, entities, records)?;
        let logits = ctx.score(
            unsafe {
                input(
                    features,
                    count.checked_mul(ACTION_FEATURES).ok_or("候选过多")?,
                )?
            },
            unsafe { input(ids, count.checked_mul(ACTION_IDS).ok_or("候选过多")?)? },
            unsafe { input(paths, path_len)? },
        )?;
        span(out, count)?;
        unsafe {
            std::ptr::copy_nonoverlapping(logits.as_ptr(), out, count);
        }
        Ok(())
    };
    i32::from(check().is_ok())
}
