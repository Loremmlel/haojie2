//! 将一组请求直接写入锁页张量。调用方先清零填充区域，类别和索引从原数值单独提取。
use super::{
    Pool,
    ffi::{checked, input, output, pool_ref, span},
};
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
    slot: usize,
    indices: *const usize,
    count: usize,
    n: usize,
    m: usize,
    _width: usize,
    buffers: *mut Buffer,
    length: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let indices = unsafe { input(indices, count)? };
        let out = unsafe { output(buffers, length)? };
        let requests = pool.request_batch(slot)?.lock().unwrap();
        // 行内各乘积也必须能寻址，随后 row 再核对各个缓冲的实际容量。
        let strides = match length {
            8 => n
                .checked_mul(n)
                .and_then(|x| x.checked_mul(8))
                .and(n.max(m).checked_mul(128)),
            4 => n
                .checked_mul(22)
                .and(m.checked_mul(4))
                .and(count.checked_mul(n)),
            0 if count == 0 => Some(0),
            _ => return Err("拼批缓冲布局无效".into()),
        };
        strides.ok_or("拼批形状溢出")?;
        let mut path_offset = 0;
        for (i, &slot) in indices.iter().enumerate() {
            let req = &requests.get(slot).ok_or("无效请求槽")?.request;
            if let Some(bundle) = &req.bundle {
                let size = bundle.states.len() / 128;
                let records = bundle.owners.len();
                if size > n {
                    return Err("实体拼批过短".into());
                }
                if length != 8 || records > m || bundle.relation_shape != [size, 8] {
                    return Err("实体编码拼批布局无效".into());
                }
                for (buf, mask, ids, source, categories, max, rows) in [
                    (0, 1, 5, &bundle.states, &bundle.state_ids, n, size),
                    (2, 3, 6, &bundle.records, &bundle.record_ids, m, records),
                ] {
                    bf16(source, out[buf].row::<u16>(i, max * 128)?);
                    out[mask].row::<u8>(i, max)?[..rows].fill(1);
                    for (dst, &v) in out[ids]
                        .row::<i64>(i, max * 3)?
                        .iter_mut()
                        .zip(categories.iter())
                    {
                        *dst = i64::from(v);
                    }
                }
                for (dst, &v) in out[4]
                    .row::<i64>(i, m)?
                    .iter_mut()
                    .zip(bundle.owners.iter())
                {
                    *dst = i64::from(v);
                }
                let dst = out[7].row::<u16>(i, n * n * 8)?;
                for (j, row) in bundle.relations.chunks_exact(size * 8).enumerate() {
                    bf16(row, &mut dst[j * n * 8..]);
                }
            } else {
                use crate::learning::encoding::{ACTION_FEATURES, ACTION_IDS};
                let size = req.option_count;
                if length != 4
                    || size == 0
                    || size > n
                    || req.options.features.len() != size * ACTION_FEATURES
                    || req.options.ids.len() != size * ACTION_IDS
                {
                    return Err("候选拼批布局无效".into());
                }
                out[1].row::<u8>(i, n)?[..size].fill(1);
                bf16(
                    &req.options.features,
                    out[0].row::<u16>(i, n * ACTION_FEATURES)?,
                );
                for (dst, &v) in out[2]
                    .row::<i64>(i, n * ACTION_IDS)?
                    .iter_mut()
                    .zip(req.options.ids.iter())
                {
                    *dst = i64::from(v);
                }
                let paths = out[3].row::<i64>(0, m * 4)?;
                for point in req.options.paths.as_chunks::<4>().0 {
                    let dst = paths
                        .get_mut(path_offset..path_offset + 4)
                        .ok_or("路径拼批过短")?;
                    dst.copy_from_slice(&[
                        (i * n) as i64 + i64::from(point[0]),
                        i64::from(point[1]),
                        i64::from(point[2]),
                        i64::from(point[3]),
                    ]);
                    path_offset += 4;
                }
            }
        }
        Ok(1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{ffi::Host, pool::RequestEnvelope, search::Request};
    use serde_json::json;
    use std::{sync::Arc, time::Instant};

    #[test]
    fn encode_and_value_pack_into_identical_rows_in_the_explicit_slot() {
        let pool = Pool::new(json!({"workers":1})).unwrap();
        let mut host = Host::new(713).unwrap();
        let (info, bundle) = host.encode_typed(0, true).unwrap();
        let n = (bundle.states.len() / 128).next_multiple_of(8);
        let m = bundle.owners.len().next_multiple_of(8);
        for kind in [0, 2] {
            pool.request_batch(1)
                .unwrap()
                .lock()
                .unwrap()
                .push(RequestEnvelope {
                    id: kind.into(),
                    lane: 0,
                    game_id: 0,
                    step: 0,
                    model: 7,
                    at: Instant::now(),
                    replied: false,
                    retained: vec![],
                    request: Request {
                        kind,
                        context: 0,
                        option_count: 0,
                        key: info.key.clone(),
                        bundle: Some(bundle.clone()),
                        options: Arc::default(),
                    },
                });
        }
        let strides = [n * 128, n, m * 128, m, m, n * 3, m * 3, n * n * 8];
        let widths = [2, 1, 2, 1, 8, 8, 8, 2];
        let mut storage: Vec<Vec<u64>> = strides
            .iter()
            .zip(widths)
            .map(|(&s, w)| vec![0; (2 * s * w).div_ceil(8)])
            .collect();
        let mut buffers: Vec<_> = storage
            .iter_mut()
            .zip(strides)
            .map(|(s, stride)| Buffer {
                data: s.as_mut_ptr().cast(),
                len: stride * 2,
            })
            .collect();
        let indices = [1, 0];
        assert_eq!(
            unsafe {
                hc_pool_pack(
                    &pool,
                    1,
                    indices.as_ptr(),
                    2,
                    n,
                    m,
                    0,
                    buffers.as_mut_ptr(),
                    8,
                )
            },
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
    }

    #[test]
    fn buffer_rows_require_typed_alignment_and_accessible_length() {
        let mut words = [0_u64; 2];
        let mut buf = Buffer {
            data: words.as_mut_ptr().cast(),
            len: 2,
        };
        assert_eq!(buf.row::<u64>(1, 1).unwrap().len(), 1);
        assert!(buf.row::<u64>(2, 1).is_err());
        buf.data = buf.data.wrapping_byte_add(1);
        assert!(buf.row::<u64>(0, 1).is_err());
        buf.data = std::ptr::null_mut();
        assert!(buf.row::<u16>(0, 1).is_err());
        assert!(buf.row::<u16>(0, 0).unwrap().is_empty());
    }
}
