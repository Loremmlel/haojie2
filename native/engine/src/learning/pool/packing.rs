//! 将一组请求直接写入可复用锁页张量，每行写有效数据并清零自己的填充。
use super::{
    Pool,
    ffi::{checked, output, pool_ref, span},
};
use crate::learning::encoding::RELATION_WIDTH;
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
pub(super) fn bf16(src: &[f32], dst: &mut [u16]) {
    let (dst, padding) = dst.split_at_mut(src.len());
    padding.fill(0);
    for (&v, out) in src.iter().zip(dst) {
        let bits = v.to_bits();
        *out = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    }
}
fn ids<I: From<i32> + Copy>(src: &[i32], dst: &mut [I]) {
    let (dst, padding) = dst.split_at_mut(src.len());
    padding.fill(I::from(0));
    for (to, &from) in dst.iter_mut().zip(src) {
        *to = I::from(from);
    }
}
#[inline]
fn bf16_8(src: &[f32; 8]) -> [u16; 8] {
    std::array::from_fn(|i| {
        let bits = src[i].to_bits();
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    })
}
const GEOMETRY: usize = 8;
const LINKS: usize = RELATION_WIDTH - GEOMETRY;
// 放宽图桶尺寸上限以覆盖中后期大盘面，并与合批器的离群剥离共享同一边界。
pub(super) const GRAPH_MAX_N: usize = 160;
pub(super) const GRAPH_MAX_M: usize = 768;

#[inline]
pub(super) fn graphable(n: usize, m: usize) -> bool {
    n <= GRAPH_MAX_N && m <= GRAPH_MAX_M
}
pub(super) struct Relations {
    geometry: Vec<u16>,
    links: Vec<(u32, u32, [u16; LINKS])>,
}
// 几何稠密，但指向关系通常只占实体对的百分之一。每个非空对只发送一次，保留叠层值。
pub(super) fn relations(b: &super::Bundle) -> Relations {
    let _scope = super::timing::scope(super::Phase::PackRelations);
    let n = b.relation_shape[0];
    let pairs = b.relations.as_chunks::<RELATION_WIDTH>().0;
    let mut geometry = Vec::with_capacity(pairs.len() * GEOMETRY);
    let mut links = Vec::with_capacity(n * 2);
    for (i, src) in pairs.iter().enumerate() {
        let geom: &[f32; GEOMETRY] = src[..GEOMETRY].try_into().unwrap();
        geometry.extend_from_slice(&bf16_8(geom));
        let tail: &[f32; LINKS] = src[GEOMETRY..].try_into().unwrap();
        // 掩去符号位再按位 OR：+0.0 / -0.0 均为 0，任意非零值/NaN 均非零，与 x != 0.0 完全等价。
        let nonzero = tail
            .iter()
            .fold(0u32, |acc, &x| acc | (x.to_bits() & 0x7fff_ffff));
        if nonzero != 0 {
            let row = (i / n) as u32;
            let col = (i - row as usize * n) as u32;
            links.push((row, col, bf16_8(tail)));
        }
    }
    Relations { geometry, links }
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

impl Batch {
    pub(super) fn describe(items: &[super::RequestEnvelope]) -> Result<Self, String> {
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
                || b.relations.len() != n * n * RELATION_WIDTH
                || item.relations.geometry.len() != n * n * GEOMETRY
                || item.model != batch.version
            {
                return Err("状态布局或批次版本错误".into());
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
        batch.graph_b = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 192, 256]
            .into_iter()
            .find(|&v| v >= items.len())
            .unwrap_or(0);
        batch.graph_n = if batch.n <= 32 {
            batch.n
        } else {
            batch.n.next_multiple_of(16)
        };
        batch.graph_m = [0, 16, 32, 64, 96, 128, 192, 256, 320, 384, 512, 640, 768]
            .into_iter()
            .find(|&v| v >= batch.m)
            .unwrap_or(0);
        if batch.graph_n > GRAPH_MAX_N || batch.graph_m < batch.m {
            batch.graph_b = 0;
        }
        Ok(batch)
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
        let held = pool.request_batch(slot)?.lock().unwrap();
        if held.len() != count {
            return Err("推理批量不符".into());
        }
        let batch = Batch::describe(&held)?;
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
            out.write(batch);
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
/// buffers 指向十段互不重叠且独占的已初始化缓冲区。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_pack(
    pool: *const Pool,
    slot: usize,
    buffers: *mut Buffer,
    len: usize,
) -> i32 {
    unsafe { hc_pool_pack_padded(pool, slot, buffers, len, 0, 0) }
}

/// # Safety
/// 与 hc_pool_pack 相同。可指定设备的实体和记录跨度，直接按目标步长写入有效行。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_pack_padded(
    pool: *const Pool,
    slot: usize,
    buffers: *mut Buffer,
    len: usize,
    n: usize,
    m: usize,
) -> i32 {
    unsafe { pack::<i64>(pool, slot, buffers, len, n, m, None) }
}

/// # Safety
/// 缓冲区与 hc_pool_pack 相同，整数列改为 i32。包含完整的填充行和稀疏条目容量。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_pack_tpu(
    pool: *const Pool,
    slot: usize,
    buffers: *mut Buffer,
    len: usize,
    rows: usize,
    n: usize,
    m: usize,
) -> i32 {
    unsafe { pack::<i32>(pool, slot, buffers, len, n, m, Some(rows)) }
}

unsafe fn pack<I: From<i32> + TryFrom<usize> + Copy>(
    pool: *const Pool,
    slot: usize,
    buffers: *mut Buffer,
    len: usize,
    n: usize,
    m: usize,
    padded_rows: Option<usize>,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let requests = pool.request_batch(slot)?.lock().unwrap();
        let batch = Batch::describe(&requests)?;
        let (n, m) = if n == 0 && m == 0 && padded_rows.is_none() {
            (batch.n, batch.m)
        } else {
            if n < batch.n || m < batch.m {
                return Err("拼批跨度小于实际输入".into());
            }
            (n, m)
        };
        let rows = padded_rows.unwrap_or(requests.len());
        if rows < requests.len()
            || n.max(m).checked_mul(128).is_none()
            || n.checked_mul(n)
                .and_then(|pairs| pairs.checked_mul(GEOMETRY))
                .and_then(|stride| stride.checked_mul(rows))
                .is_none()
        {
            return Err("拼批跨度溢出".into());
        }
        if len != 10 {
            return Err("拼批缓冲段数错误".into());
        }
        let out = unsafe { output(buffers, len)? };
        let (out, sparse) = out.split_at_mut(8);
        let (indices, values) = sparse.split_at_mut(1);
        let capacity = padded_rows.map_or(batch.links, |_| indices[0].len);
        let pairs = rows * n * n;
        if capacity < batch.links
            || capacity.checked_mul(LINKS).is_none()
            || pairs.checked_add(capacity).is_none()
        {
            return Err("拼批关系容量不足或下标越界".into());
        }
        let indices = indices[0].row::<I>(0, capacity)?;
        let values = values[0].row::<u16>(0, capacity * LINKS)?;
        // 稀疏填充使用严格递增的越界下标，设备 scatter 按 drop 规则跳过。
        for (i, dst) in indices[batch.links..].iter_mut().enumerate() {
            *dst = I::try_from(pairs + i).map_err(|_| "填充关系下标溢出")?;
        }
        values[batch.links * LINKS..].fill(0);
        let mut links = indices.iter_mut().zip(values.as_chunks_mut::<LINKS>().0);
        let (out, geometry) = out.split_at_mut(7);
        let width = n * n * GEOMETRY;
        let geometry = geometry[0].row::<u16>(0, rows * width)?;
        let mut fields = |mut inline: Option<&mut [u16]>| -> Result<(), String> {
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
                    ids(categories, out[id_buf].row::<I>(i, max * 3)?);
                }
                ids(&bundle.owners, out[4].row::<I>(i, m)?);
                for &(row_idx, col_idx, features) in &item.relations.links {
                    let (offset, row) = links.next().ok_or("指向关系过多")?;
                    *offset = I::try_from((i * n + row_idx as usize) * n + col_idx as usize)
                        .map_err(|_| "指向关系下标溢出")?;
                    row.copy_from_slice(&features);
                }
                if let Some(dst) = inline.as_mut() {
                    fill_geometry(item, n, &mut dst[i * width..(i + 1) * width]);
                }
            }
            for i in requests.len()..rows {
                out[0].row::<u16>(i, n * 128)?.fill(0);
                let mask = out[1].row::<u8>(i, n)?;
                mask.fill(0);
                mask[0] = 1;
                out[2].row::<u16>(i, m * 128)?.fill(0);
                out[3].row::<u8>(i, m)?.fill(0);
                out[4].row::<I>(i, m)?.fill(I::from(0));
                out[5].row::<I>(i, n * 3)?.fill(I::from(0));
                out[6].row::<I>(i, m * 3)?.fill(I::from(0));
            }
            Ok(())
        };
        geometry[requests.len() * width..].fill(0);
        // 大局的几何表远大于其余输入。分成两段独占切片拷贝，与状态和稀疏关系转换重叠。
        if pool.config.tpu && requests.len() >= 16 && n >= 96 {
            let half = requests.len().div_ceil(2);
            std::thread::scope(|scope| {
                for (rows, dst) in requests.chunks(half).zip(geometry.chunks_mut(half * width)) {
                    scope.spawn(move || {
                        for (item, row) in rows.iter().zip(dst.chunks_exact_mut(width)) {
                            fill_geometry(item, n, row);
                        }
                    });
                }
                fields(None)
            })?;
        } else {
            fields(Some(geometry))?;
        }
        Ok(1)
    })
}

fn fill_geometry(item: &super::RequestEnvelope, n: usize, dst: &mut [u16]) {
    let size = item.request.bundle.relation_shape[0];
    let stride = n * GEOMETRY;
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

#[cfg(test)]
mod tests {
    use super::super::ffi::input;
    use super::*;
    use crate::learning::{ffi::Host, pool::RequestEnvelope, search::Request};
    use serde_json::json;
    use std::time::Instant;
    #[test]
    fn encode_and_value_pack_into_identical_rows_in_the_explicit_slot() {
        check_pack(2, false);
    }

    #[test]
    fn parallel_geometry_packs_the_odd_tail_and_clears_padding() {
        check_pack(17, true);
    }

    fn check_pack(count: usize, padded: bool) {
        let device = if padded { "tpu" } else { "cpu" };
        let pool = Pool::new(json!({"workers":1, "device":device})).unwrap();
        let mut host = Host::new(713).unwrap();
        let (_, bundle) = host.encode_typed(0).unwrap();
        for id in 0..count as u64 {
            pool.requests[1].lock().unwrap().push(RequestEnvelope {
                id,
                lane: 0,
                game_id: 0,
                step: 0,
                model: 7,
                at: Instant::now(),
                replied: false,
                relations: relations(&bundle),
                request: Request {
                    context: id,
                    boundary: id == 1,
                    bundle: bundle.clone(),
                },
            });
        }
        let desc = Batch::describe(&pool.requests[1].lock().unwrap()).unwrap();
        let (n, m) = if padded { (128, 256) } else { (desc.n, desc.m) };
        assert_eq!((desc.roots, desc.boundaries), (1, 1));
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
                let mut words = vec![0; (count * s * w).div_ceil(8)];
                words[..s * w / 8].fill(u64::MAX);
                words
            })
            .collect();
        let mut buffers: Vec<_> = storage
            .iter_mut()
            .zip(strides)
            .map(|(s, stride)| Buffer {
                data: s.as_mut_ptr().cast(),
                len: stride * count,
            })
            .collect();

        let ptr = buffers.as_mut_ptr();
        let len = buffers.len();
        let result = unsafe {
            if padded {
                hc_pool_pack_padded(&pool, 1, ptr, len, n, m)
            } else {
                hc_pool_pack(&pool, 1, ptr, len)
            }
        };
        assert_eq!(result, 1);
        for ((buf, stride), width) in buffers.iter().zip(strides).zip(widths) {
            let row = stride * width;
            let bytes = unsafe { input(buf.data.cast::<u8>(), row * count) }.unwrap();
            for i in 1..count {
                assert_eq!(&bytes[..row], &bytes[i * row..(i + 1) * row]);
            }
        }
        assert_eq!(
            unsafe { input(buffers[1].data.cast::<u8>(), n) }.unwrap()[0],
            1
        );
        if padded {
            // 各行添加一条非空关系，再让 i32 接口写入带脏数据的末行与稀疏尾部。
            for item in pool.requests[1].lock().unwrap().iter_mut() {
                item.relations.links.push((0, 1, [3; LINKS]));
            }
            let rows = count + 1;
            let mut sizes = strides.map(|s| s * rows);
            sizes[8] = rows;
            sizes[9] = rows * LINKS;
            let mut storage: Vec<_> = sizes
                .iter()
                .zip([2, 1, 2, 1, 4, 4, 4, 2, 4, 2])
                .map(|(&s, w)| vec![u64::MAX; (s * w).div_ceil(8)])
                .collect();
            let mut compact: Vec<_> = storage
                .iter_mut()
                .zip(sizes)
                .map(|(s, len)| Buffer {
                    data: s.as_mut_ptr().cast(),
                    len,
                })
                .collect();
            assert_eq!(
                unsafe { hc_pool_pack_tpu(&pool, 1, compact.as_mut_ptr(), len, rows, n, m) },
                1
            );
            for col in [4, 5, 6] {
                let expected = buffers[col].row::<i64>(0, strides[col] * count).unwrap();
                let result = compact[col].row::<i32>(0, sizes[col]).unwrap();
                assert!(
                    expected
                        .iter()
                        .zip(result.iter())
                        .all(|(&a, &b)| a == b as i64)
                );
                assert!(result[expected.len()..].iter().all(|&v| v == 0));
            }
            let indices = compact[8].row::<i32>(0, rows).unwrap();
            assert_eq!(indices[count - 1] as usize, (count - 1) * n * n + 1);
            assert_eq!(indices[count] as usize, rows * n * n);
            let values = compact[9].row::<u16>(0, sizes[9]).unwrap();
            assert!(values[..count * LINKS].iter().all(|&x| x == 3));
            assert!(values[count * LINKS..].iter().all(|&x| x == 0));
            let mask = compact[1].row::<u8>(count, n).unwrap();
            assert_eq!(mask[0], 1);
            assert!(mask[1..].iter().all(|&x| x == 0));
            let tail = compact[7].row::<u16>(count, strides[7]).unwrap();
            assert!(tail.iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn large_graph_batch_buckets_and_plan_thresholds_scale_beyond_64() {
        let mut host = Host::new(713).unwrap();
        let (_, bundle) = host.encode_typed(0).unwrap();
        let make = |count| -> Vec<RequestEnvelope> {
            (0..count)
                .map(|id| RequestEnvelope {
                    id: id as u64,
                    lane: 0,
                    game_id: 0,
                    step: 0,
                    model: 3,
                    at: Instant::now(),
                    replied: false,
                    relations: relations(&bundle),
                    request: Request {
                        context: id as u64,
                        boundary: true,
                        bundle: bundle.clone(),
                    },
                })
                .collect()
        };
        for (count, expected) in [
            (64, 64),
            (65, 80),
            (81, 96),
            (97, 112),
            (113, 128),
            (129, 192),
            (193, 256),
            (257, 0),
        ] {
            let desc = Batch::describe(&make(count)).unwrap();
            assert_eq!(desc.graph_b, expected);
        }
        let small = super::super::batching::Plan::new(1, 64, 128, super::super::Take::Wait, true);
        assert_eq!(small.threshold, 32);
        let large = super::super::batching::Plan::new(1, 256, 640, super::super::Take::Wait, true);
        assert_eq!(large.threshold, 256);
        assert!(graphable(GRAPH_MAX_N, GRAPH_MAX_M));
        assert!(!graphable(GRAPH_MAX_N + 1, 0));
        assert!(!graphable(64, GRAPH_MAX_M + 1));

        // 核对放宽后的 graph_n / graph_m 上限与越界置零。
        let make_sized = |n: usize, m: usize| -> RequestEnvelope {
            let bundle = std::sync::Arc::new(crate::learning::ffi::Bundle {
                states: vec![0.0; n * 128],
                records: vec![0.0; m * 128],
                owners: vec![0; m],
                state_ids: vec![0; n * 3],
                record_ids: vec![0; m * 3],
                relations: vec![0.0; n * n * RELATION_WIDTH],
                relation_shape: [n, RELATION_WIDTH],
            });
            RequestEnvelope {
                id: 0,
                lane: 0,
                game_id: 0,
                step: 0,
                model: 3,
                at: Instant::now(),
                replied: false,
                relations: relations(&bundle),
                request: Request {
                    context: 0,
                    boundary: true,
                    bundle,
                },
            }
        };
        let d_mid = Batch::describe(&[make_sized(140, 600)]).unwrap();
        assert_eq!((d_mid.graph_b, d_mid.graph_n, d_mid.graph_m), (4, 144, 640));
        let d_cap = Batch::describe(&[make_sized(160, 768)]).unwrap();
        assert_eq!((d_cap.graph_b, d_cap.graph_n, d_cap.graph_m), (4, 160, 768));
        let d_over_n = Batch::describe(&[make_sized(161, 64)]).unwrap();
        assert_eq!(d_over_n.graph_b, 0);
        let d_over_m = Batch::describe(&[make_sized(64, 769)]).unwrap();
        assert_eq!(d_over_m.graph_b, 0);
    }
}
