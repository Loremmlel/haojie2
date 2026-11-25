//! 将一组请求直接写入锁页张量。调用方先清零填充区域，类别和索引从原数值单独提取。
use super::{Pool, ffi::checked};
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
        Ok(unsafe { std::slice::from_raw_parts_mut(self.data.cast::<T>().add(offset), stride) })
    }
}
fn bf16(src: &[f32], dst: &mut [u16]) {
    for (&v, out) in src.iter().zip(dst) {
        let bits = v.to_bits();
        *out = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    }
}
/// # Safety
/// indices 指向 count 个有效槽号。buffers 提供对应模式的互不重叠、已清零和正确对齐的张量。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_pack(
    pool: *const Pool,
    indices: *const usize,
    count: usize,
    n: usize,
    m: usize,
    width: usize,
    buffers: *mut Buffer,
    length: usize,
) -> i32 {
    let pool = unsafe { &*pool };
    checked(pool, 0, || {
        let indices = unsafe { std::slice::from_raw_parts(indices, count) };
        let out = unsafe { std::slice::from_raw_parts_mut(buffers, length) };
        let requests = pool.request_batch().lock().unwrap();
        for (i, &slot) in indices.iter().enumerate() {
            let req = &requests.get(slot).ok_or("无效请求槽")?.request;
            if let Some(bundle) = &req.bundle {
                let size = bundle.states.len() / 128;
                let records = bundle.owners.len();
                if size > n {
                    return Err("实体拼批过短".into());
                }
                if req.kind == 2 {
                    if length != 4 || width != 49 {
                        return Err("棋盘读出布局无效".into());
                    }
                    let dst = out[0].row::<u16>(i, n * 49)?;
                    for (j, row) in bundle.states.as_chunks::<128>().0.iter().enumerate() {
                        bf16(&row[..49], &mut dst[j * 49..]);
                    }
                    out[1].row::<u8>(i, n)?[..size].fill(1);
                    let ids = out[2].row::<i64>(i, n * 2)?;
                    for (j, row) in bundle.states.as_chunks::<128>().0.iter().enumerate() {
                        ids[j * 2] = row[0] as i64;
                        ids[j * 2 + 1] = row[1] as i64;
                    }
                    let dst = out[3].row::<u16>(i, n * 12)?;
                    let [cols, ch] = bundle.relation_shape;
                    for j in 0..size {
                        for k in 0..3 {
                            bf16(
                                &bundle.relations[(j * cols + k) * ch..(j * cols + k) * ch + 4],
                                &mut dst[(j * 3 + k) * 4..],
                            );
                        }
                    }
                } else {
                    if length != 8 || records > m || bundle.relation_shape != [size, 8] {
                        return Err("实体编码拼批布局无效".into());
                    }
                    for (buf, mask, ids, source, max, rows) in [
                        (0, 1, 5, &bundle.states, n, size),
                        (2, 3, 6, &bundle.records, m, records),
                    ] {
                        bf16(source, out[buf].row::<u16>(i, max * 128)?);
                        out[mask].row::<u8>(i, max)?[..rows].fill(1);
                        let indexes = out[ids].row::<i64>(i, max * 2)?;
                        for (j, row) in source.as_chunks::<128>().0.iter().enumerate() {
                            indexes[j * 2] = row[0] as i64;
                            indexes[j * 2 + 1] = row[1] as i64;
                        }
                    }
                    let owners = out[4].row::<i64>(i, m)?;
                    for (v, to) in bundle.owners.iter().zip(owners) {
                        *to = *v as i64;
                    }
                    let dst = out[7].row::<u16>(i, n * n * 8)?;
                    for (j, row) in bundle.relations.chunks_exact(size * 8).enumerate() {
                        bf16(row, &mut dst[j * n * 8..]);
                    }
                }
            } else {
                let size = req.option_count;
                if length != 3 || size == 0 || size > n {
                    return Err("候选拼批布局无效".into());
                }
                let source_width = req.options.len() / size;
                if source_width > width || source_width < 43 {
                    return Err("候选列数无效".into());
                }
                out[1].row::<u8>(i, n)?[..size].fill(1);
                let (front, rest) = out.split_at_mut(2);
                let dest = front[0].row::<u16>(i, n * width)?;
                let ids = rest[0].row::<i64>(i, n * 3)?;
                for (j, row) in req.options.chunks_exact(source_width).enumerate() {
                    bf16(row, &mut dest[j * width..]);
                    ids[j * 3..j * 3 + 3].copy_from_slice(&[
                        row[1] as i64,
                        row[2] as i64,
                        row[42] as i64,
                    ]);
                }
            }
        }
        Ok(1)
    })
}
