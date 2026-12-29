//! 将一组请求直接写入可复用锁页张量，每行写有效数据并清零自己的填充。
use super::{
    Pool, RequestEnvelope,
    ffi::{checked, output, pool_ref, span},
};
use crate::learning::encoding::{GEOMETRY, LINKS, RELATION_WIDTH};
use std::ffi::c_void;

#[repr(C)]
pub struct Buffer {
    data: *mut c_void,
    len: usize,
}
impl Buffer {
    fn row<T>(&mut self, i: usize, stride: usize) -> Result<&mut [T], String> {
        let offset = i.checked_mul(stride).ok_or("拼批偏移溢出")?;
        if offset.checked_add(stride).is_none_or(|end| end > self.len) {
            return Err("拼批缓冲过短".into());
        }
        if stride == 0 {
            return Ok(&mut []);
        }
        span(self.data.cast::<T>(), self.len)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.data.cast::<T>().add(offset), stride) })
    }
}
fn bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
pub(super) fn bf16(src: &[f32], dst: &mut [u16]) {
    let (dst, padding) = dst.split_at_mut(src.len());
    padding.fill(0);
    for (&v, out) in src.iter().zip(dst) {
        *out = bf16_bits(v);
    }
}
fn ids(src: &[i32], dst: &mut [i64]) {
    let (dst, padding) = dst.split_at_mut(src.len());
    padding.fill(0);
    for (to, &from) in dst.iter_mut().zip(src) {
        *to = i64::from(from);
    }
}
pub(super) struct PackedRelations {
    geometry: Vec<u16>,
    links: Vec<(u32, u32, [u16; LINKS])>,
}
/// 工作线程已知非空实体对，只为这些位置打包指向关系。几何与指向值都从 FP32 舍入一次。
pub(super) fn relations(b: &super::Bundle) -> PackedRelations {
    let _scope = super::timing::scope(super::Phase::PackRelations);
    let n = b.relation_shape[0];
    let mut geometry = Vec::with_capacity(b.relations.geometry().len() * GEOMETRY);
    for row in b.relations.geometry() {
        geometry.extend_from_slice(&row.map(bf16_bits));
    }
    let links = b
        .relations
        .links()
        .iter()
        .map(|(&i, channels)| ((i / n) as u32, (i % n) as u32, channels.map(bf16_bits)))
        .collect();
    PackedRelations { geometry, links }
}
fn mask(dst: &mut [u8], rows: usize) {
    let (valid, padding) = dst.split_at_mut(rows);
    valid.fill(1);
    padding.fill(0);
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(super) struct Batch {
    pub version: i64,
    pub n: usize,
    pub m: usize,
    pub graph_b: usize,
    pub graph_n: usize,
    pub graph_m: usize,
    pub roots: usize,
    pub boundaries: usize,
    pub entities: usize,
    pub records: usize,
    pub pairs: usize,
    pub links: usize,
}

pub(super) fn graph_rows(count: usize) -> usize {
    [4, 8, 12, 16, 24, 32, 48, 64]
        .into_iter()
        .find(|&v| v >= count)
        .unwrap_or(0)
}

// -1 仅表示排队时尚未绑定的新根，-2 表示每行已经绑定的多版本批。
pub(super) const MIXED_FROZEN: i64 = -2;

impl Batch {
    fn describe(items: &[RequestEnvelope]) -> Result<Self, String> {
        let mut batch = Self {
            version: items.first().ok_or("空推理批")?.model,
            ..Self::default()
        };
        for item in items {
            let r = &item.request;
            let b = &r.bundle;
            let n = b.states.len() / 128;
            let m = b.owners.len();
            if n == 0
                || b.states.len() != n * 128
                || b.records.len() != m * 128
                || b.state_ids.len() != n * 3
                || b.record_ids.len() != m * 3
                || b.relation_shape != [n, RELATION_WIDTH]
                || b.relations.geometry().len() != n * n
                || item.relations.geometry.len() != n * n * GEOMETRY
                || item.model < 0
            {
                return Err("状态布局或批次版本错误".into());
            }
            if item.model != batch.version {
                batch.version = MIXED_FROZEN;
            }
            batch.roots += usize::from(r.context == 0);
            batch.boundaries += usize::from(r.boundary);
            batch.n = batch.n.max(n);
            batch.m = batch.m.max(m);
            batch.entities += n;
            batch.records += m;
            batch.pairs += n * n;
            batch.links += item.relations.links.len();
        }
        batch.n = batch.n.next_multiple_of(8);
        batch.m = batch.m.next_multiple_of(8);
        batch.graph_b = graph_rows(items.len());
        batch.graph_n = if batch.n <= 32 {
            batch.n
        } else {
            batch.n.next_multiple_of(16)
        };
        batch.graph_m = [0, 16, 32, 64, 128, 192, 256, 384, 512]
            .into_iter()
            .find(|&v| v >= batch.m)
            .unwrap_or(0);
        if batch.graph_n > 128 || batch.graph_m < batch.m {
            batch.graph_b = 0;
        }
        Ok(batch)
    }
}

// 版本绑定和大小局拆分完成后封批。描述、拼批和回填只读同一份行序与布局。
#[derive(Default)]
pub(super) struct RequestSlot {
    rows: Vec<RequestEnvelope>,
    sealed: Option<Sealed>,
    pub(super) reply_order: Option<[usize; 8]>,
}

struct Sealed {
    layout: Batch,
    replied: bool,
}

impl RequestSlot {
    pub fn vacant(&mut self) -> Result<&mut Vec<RequestEnvelope>, String> {
        if self.sealed.is_some() || !self.rows.is_empty() {
            return Err("前一请求批次尚未释放".into());
        }
        Ok(&mut self.rows)
    }

    // 已选中的混合批只重排行，不拆组、不等待。先保留命中，再交换尚未命中的行。
    // 新根绑定和动作头按矩阵下标读取。回包按原出队顺序交还，保留各线程的唤醒顺序。
    pub fn reuse_frozen_rows(&mut self, previous: &mut [Option<i64>; 8]) {
        let rows = &mut self.rows;
        if !(2..=8).contains(&rows.len()) || rows.iter().all(|r| r.model == rows[0].model) {
            return;
        }
        let mut original = [0, 1, 2, 3, 4, 5, 6, 7];
        for i in 0..rows.len() {
            if previous[i].is_none() || previous[i] == Some(rows[i].model) {
                continue;
            }
            if let Some(j) = (0..rows.len())
                .find(|&j| previous[i] == Some(rows[j].model) && previous[j] != previous[i])
            {
                rows.swap(i, j);
                original.swap(i, j);
            }
        }
        let mut order = [0; 8];
        for (i, row) in rows.iter().enumerate() {
            order[original[i]] = i;
            previous[i] = Some(row.model);
        }
        self.reply_order = Some(order);
    }

    pub fn seal(&mut self) -> Result<(), String> {
        if self.sealed.is_some() {
            return Err("前一请求批次尚未释放".into());
        }
        if !self.rows.is_empty() {
            self.sealed = Some(Sealed {
                layout: Batch::describe(&self.rows)?,
                replied: false,
            });
        }
        Ok(())
    }

    pub fn view(&self) -> Result<(&Batch, &[RequestEnvelope]), String> {
        let batch = self.sealed.as_ref().ok_or("空推理批")?;
        Ok((&batch.layout, &self.rows))
    }

    // 先校验全部行并构建回包，交给各线程前一次性消费。发送中断会终止整个池。
    pub fn reply<T>(
        &mut self,
        prepare: impl FnOnce(&Batch, &[RequestEnvelope]) -> Result<T, String>,
    ) -> Result<T, String> {
        let batch = self.sealed.as_mut().ok_or("空推理批")?;
        if batch.replied {
            return Err("重复神经回应".into());
        }
        let replies = prepare(&batch.layout, &self.rows)?;
        batch.replied = true;
        Ok(replies)
    }

    pub fn release(&mut self) -> Result<(), String> {
        if self.sealed.as_ref().is_some_and(|batch| !batch.replied) {
            return Err("未回应的神经请求不可释放".into());
        }
        self.sealed = None;
        self.reply_order = None;
        self.rows.clear();
        Ok(())
    }
}

#[repr(C)]
pub(super) struct BatchRow {
    lane: u64,
    game: u64,
    step: u64,
    context: u64,
    entities: u64,
    records: u64,
    index: u64,
}

/// # Safety
/// versions 指向 count 个可写 i64。返回顺序与矩阵行一致，独立于根在描述表中的排列。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_frozen_versions(
    pool: *const Pool,
    slot: usize,
    versions: *mut i64,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let slot = pool.request_batch(slot)?.lock().unwrap();
        let (desc, items) = slot.view()?;
        if items.len() != count || desc.version != MIXED_FROZEN {
            return Err("冻结批版本行数不符".into());
        }
        let dst = unsafe { output(versions, count)? };
        for (v, item) in dst.iter_mut().zip(items) {
            *v = item.model;
        }
        Ok(1)
    })
}

/// # Safety
/// out 指向可写批描述，roots 有 count 行。优先写新根以便提交版本绑定，其余行仅在冻结对照时使用。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_describe(
    pool: *const Pool,
    slot: usize,
    out: *mut Batch,
    roots: *mut BatchRow,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let slot = pool.request_batch(slot)?.lock().unwrap();
        let (batch, held) = slot.view()?;
        if held.len() != count {
            return Err("推理批量不符".into());
        }
        span(out, 1)?;
        let dst = unsafe { output(roots, count)? };
        let (mut first, mut inner) = (0, batch.roots);
        for (index, r) in held.iter().enumerate() {
            let i = if r.request.context == 0 {
                &mut first
            } else {
                &mut inner
            };
            dst[*i] = BatchRow {
                lane: r.lane as u64,
                game: r.game_id,
                step: r.step,
                context: r.request.context,
                entities: (r.request.bundle.states.len() / 128) as u64,
                records: r.request.bundle.owners.len() as u64,
                index: index as u64,
            };
            *i += 1;
        }
        unsafe {
            out.write(*batch);
        }
        Ok(1)
    })
}

fn valid_ids(ids: &[i32]) -> bool {
    ids.as_chunks::<3>()
        .0
        .iter()
        .all(|r| (0..32).contains(&r[0]) && (0..128).contains(&r[1]))
}

/// # Safety
/// buffers 指向十段互不重叠且独占的已初始化缓冲区，可另附图桶下标缓冲区。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_pack(
    pool: *const Pool,
    slot: usize,
    buffers: *mut Buffer,
    len: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let slot = pool.request_batch(slot)?.lock().unwrap();
        let (batch, requests) = slot.view()?;
        let (n, m) = (batch.n, batch.m);
        if !matches!(len, 10 | 11) {
            return Err("拼批缓冲段数错误".into());
        }
        let out = unsafe { output(buffers, len)? };
        let (out, sparse) = out.split_at_mut(8);
        let (indices, values) = sparse.split_at_mut(1);
        let (values, graph) = values.split_at_mut(1);
        let indices = indices[0].row::<i64>(0, batch.links)?;
        let values = values[0].row::<u16>(0, batch.links * LINKS)?;
        let mut graph = graph
            .first_mut()
            .map(|buf| buf.row::<i64>(0, batch.links))
            .transpose()?;
        let mut links = indices
            .iter_mut()
            .zip(values.as_chunks_mut::<LINKS>().0)
            .enumerate();
        for (i, item) in requests.iter().enumerate() {
            let bundle = &item.request.bundle;
            let size = bundle.states.len() / 128;
            let records = bundle.owners.len();
            if !valid_ids(&bundle.state_ids)
                || !valid_ids(&bundle.record_ids)
                || bundle.owners.iter().any(|&x| x < 0 || x as usize >= size)
            {
                return Err("状态或归属索引越界".into());
            }
            for (buf, mask_buf, id_buf, source, categories, max, rows) in [
                (0, 1, 5, &bundle.states, &bundle.state_ids, n, size),
                (2, 3, 6, &bundle.records, &bundle.record_ids, m, records),
            ] {
                bf16(source, out[buf].row::<u16>(i, max * 128)?);
                mask(out[mask_buf].row::<u8>(i, max)?, rows);
                ids(categories, out[id_buf].row::<i64>(i, max * 3)?);
            }
            ids(&bundle.owners, out[4].row::<i64>(i, m)?);
            for &(row_idx, col_idx, features) in &item.relations.links {
                let (j, (offset, row)) = links.next().ok_or("指向关系过多")?;
                let index =
                    |stride| ((i * stride + row_idx as usize) * stride + col_idx as usize) as i64;
                *offset = index(n);
                if let Some(dest) = graph.as_deref_mut() {
                    dest[j] = index(batch.graph_n);
                }
                row.copy_from_slice(&features);
            }
            let stride = n * GEOMETRY;
            let dst = out[7].row::<u16>(i, n * stride)?;
            dst[size * stride..].fill(0);
            if size == n {
                dst.copy_from_slice(&item.relations.geometry);
            } else {
                for (src, row) in item
                    .relations
                    .geometry
                    .chunks_exact(size * GEOMETRY)
                    .zip(dst.chunks_exact_mut(stride))
                {
                    row[..src.len()].copy_from_slice(src);
                    row[src.len()..].fill(0);
                }
            }
        }
        Ok(1)
    })
}

#[cfg(test)]
mod tests {
    use super::super::ffi::input;
    use super::*;
    use crate::learning::{ffi::Host, search::Request};
    use serde_json::json;
    use std::time::Instant;

    #[test]
    fn encode_and_value_pack_into_identical_rows_in_the_explicit_slot() {
        let pool = Pool::new(json!({"workers":1})).unwrap();
        let mut host = Host::new(713).unwrap();
        let (_, bundle) = host.encode_typed(0).unwrap();
        let mut slot = pool.requests[1].lock().unwrap();
        let rows = slot.vacant().unwrap();
        for id in 0..2 {
            rows.push(RequestEnvelope {
                id,
                lane: 0,
                game_id: 0,
                step: 0,
                model: 7,
                at: Instant::now(),
                relations: relations(&bundle),
                request: Request {
                    context: id,
                    boundary: id == 1,
                    bundle: bundle.clone(),
                },
            });
        }
        slot.seal().unwrap();
        let (desc, _) = slot.view().unwrap();
        let (n, m) = (desc.n, desc.m);
        assert_eq!((desc.roots, desc.boundaries), (1, 1));
        drop(slot);
        assert!(!valid_ids(&[32, 1, 0]) && !valid_ids(&[0, -1, 0]));
        let strides = [
            n * 128,
            n,
            m * 128,
            m,
            m,
            n * 3,
            m * 3,
            n * n * GEOMETRY,
            0,
            0,
        ];
        let widths = [2, 1, 2, 1, 8, 8, 8, 2, 8, 2];
        let mut storage: Vec<Vec<u64>> = strides
            .iter()
            .zip(widths)
            .map(|(&s, w)| {
                let mut words = vec![0; (2 * s * w).div_ceil(8)];
                words[..s * w / 8].fill(u64::MAX);
                words
            })
            .collect();
        let mut buffers: Vec<_> = storage
            .iter_mut()
            .zip(strides)
            .map(|(s, stride)| Buffer {
                data: s.as_mut_ptr().cast(),
                len: stride * 2,
            })
            .collect();

        assert_eq!(
            unsafe { hc_pool_pack(&pool, 1, buffers.as_mut_ptr(), buffers.len()) },
            1
        );
        for ((buf, stride), width) in buffers.iter().zip(strides).zip(widths) {
            let row = stride * width;
            let bytes = unsafe { input(buf.data.cast::<u8>(), row * 2) }.unwrap();
            assert_eq!(&bytes[..row], &bytes[row..]);
        }
        assert_eq!(
            unsafe { input(buffers[1].data.cast::<u8>(), n) }.unwrap()[0],
            1
        );
        // 伪造短回复不能绕过混合批里的非边界行，也不能部分消费请求。
        let head =
            crate::learning::policy::Head::new(7, &vec![0.; crate::learning::policy::WEIGHTS])
                .unwrap();
        let values = [0.; 8];
        assert_eq!(
            unsafe {
                super::super::ffi::hc_pool_reply_states(
                    &pool,
                    1,
                    &head,
                    values.as_ptr(),
                    values.len(),
                    false,
                )
            },
            0
        );
        assert!(pool.requests[1].lock().unwrap().release().is_err());
    }
}
