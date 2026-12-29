//! C ABI 仅交接批次描述和连续数组；控制与完整命令记录允许低频 JSON。
use super::records::{Array, RecordBatch};
use super::{Control, Pool, Take};
use crate::learning::encoding::{ACTION_FEATURES, ACTION_IDS, STATE_WIDTH};
use crate::learning::search::Reply;
use serde_json::json;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CArray {
    data: *const std::ffi::c_void,
    integer: usize,
    len: usize,
    ndim: usize,
    shape: [usize; 3],
}
impl Default for CArray {
    fn default() -> Self {
        Self {
            data: ptr::null(),
            integer: 0,
            len: 0,
            ndim: 0,
            shape: [0; 3],
        }
    }
}
impl CArray {
    fn view<T>(values: &[T], integer: usize, dimensions: &[usize]) -> Self {
        let mut shape = [0; 3];
        shape[..dimensions.len()].copy_from_slice(dimensions);
        Self {
            data: values.as_ptr().cast(),
            len: values.len(),
            integer,
            ndim: dimensions.len(),
            shape,
        }
    }

    fn from_array(array: &Array) -> Self {
        let floats = |v: &[f32], shape: &[usize]| Self::view(v, 0, shape);
        let ints = |v: &[i32], shape: &[usize]| Self::view(v, 1, shape);
        match array {
            Array::States(b) => floats(&b.states, &[b.states.len() / STATE_WIDTH, STATE_WIDTH]),
            Array::Records(b) => floats(&b.records, &[b.owners.len(), STATE_WIDTH]),
            Array::Owners(b) => ints(&b.owners, &[b.owners.len()]),
            Array::Relations(b) => {
                let [columns, channels] = b.relation_shape;
                floats(
                    b.relations.dense(),
                    &[b.states.len() / STATE_WIDTH, columns, channels],
                )
            }
            Array::StateIds(b) => ints(&b.state_ids, &[b.states.len() / STATE_WIDTH, 3]),
            Array::RecordIds(b) => ints(&b.record_ids, &[b.owners.len(), 3]),
            Array::Features(o, count) => floats(&o.features, &[*count, ACTION_FEATURES]),
            Array::Ids(o, count) => ints(&o.ids, &[*count, ACTION_IDS]),
            Array::Paths(o) => ints(&o.paths, &[o.paths.len() / 4, 4]),
            Array::Target(t) => floats(t, &[t.len()]),
        }
    }
}

pub(super) use crate::learning::ffi::{input, span};
use crate::learning::policy::{Context, ENTITY_WIDTH, Head, WIDTH};
use std::sync::Arc;
/// # Safety
/// 非空输出区须已初始化，调用期间归调用方独占。
pub(super) unsafe fn output<'a, T>(data: *mut T, len: usize) -> Result<&'a mut [T], String> {
    span(data, len)?;
    Ok(if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(data, len) }
    })
}

/// # Safety
/// 非空且对齐的句柄必须仍由 hc_pool_new 持有。
pub(super) unsafe fn pool_ref<'a>(handle: *const Pool) -> Option<&'a Pool> {
    span(handle, 1).ok()?;
    unsafe { handle.as_ref() }
}
pub(super) fn checked<T: Copy>(
    pool: Option<&Pool>,
    fallback: T,
    action: impl FnOnce(&Pool) -> Result<T, String>,
) -> T {
    let Some(pool) = pool else {
        return fallback;
    };
    match catch_unwind(AssertUnwindSafe(|| action(pool))) {
        Ok(Ok(value)) => value,
        failure => {
            let error = match failure {
                Ok(Err(e)) => e,
                _ => "原生池接口 panic".into(),
            };
            pool.shared.fail(error);
            fallback
        }
    }
}

/// # Safety
/// 非空输入必须指向存活的配置字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_new(data: *const u8, length: usize) -> *mut Pool {
    catch_unwind(AssertUnwindSafe(|| {
        let config =
            serde_json::from_slice(unsafe { input(data, length)? }).map_err(|e| e.to_string())?;
        Pool::new(config).map(|p| Box::into_raw(Box::new(p)))
    }))
    .ok()
    .and_then(Result::ok)
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// 控制调用由一个协调线程执行，返回字节在下一次控制前有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_control(
    pool: *const Pool,
    data: *const u8,
    length: usize,
) -> *const u8 {
    checked(unsafe { pool_ref(pool) }, ptr::null(), |pool| {
        let result = unsafe { input(data, length) }
            .and_then(|bytes| serde_json::from_slice(bytes).map_err(|e| e.to_string()))
            .and_then(|v| pool.control(v));
        let value = result.unwrap_or_else(|error| json!({"error":error}));
        let mut response = pool.response.lock().unwrap_or_else(|e| e.into_inner());
        *response = serde_json::to_vec(&value).map_err(|e| e.to_string())?;
        Ok(response.as_ptr())
    })
}

/// # Safety
/// 与控制调用使用同一存活句柄及协调线程。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_response_len(pool: *const Pool) -> usize {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        Ok(pool.response.lock().unwrap().len())
    })
}

/// # Safety
/// 每个槽的请求、视图、拼批和回应均由同一推理所有者管理，释放后才可再次取批。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_take_slot(
    pool: *const Pool,
    slot: usize,
    maximum: usize,
    wait_ms: u64,
    published: i64,
    mode: u32,
) -> usize {
    checked(unsafe { pool_ref(pool) }, usize::MAX, |pool| {
        let mode = match mode {
            0 => Take::Wait,
            1 => Take::Prefetch,
            2 => Take::Drain,
            _ => return Err("取批模式无效".into()),
        };
        pool.take_requests(
            slot,
            maximum,
            wait_ms,
            (published >= 0).then_some(published),
            mode,
        )
    })
}

fn equivalent_cost(
    b: usize,
    n: usize,
    m: usize,
    real_b: usize,
    width: usize,
    layers: usize,
    expansion: usize,
) -> f64 {
    // 默认 (256, 6, 4) 下严格还原 1536 与 24；主干扩容后同步校准二次注意力与记录 MLP 占比。
    let linear_factor = 4. + 2. * expansion as f64;
    let quad_denom = linear_factor / 2. * width as f64;
    let rec_denom = linear_factor / 3. * layers as f64;
    (n as f64 + (n * n) as f64 / quad_denom + m as f64 / rec_denom) * b as f64 / real_b as f64
}

enum ReplyLayout {
    States,
    Values,
    Padded(usize, usize),
}

fn reply_batch(
    pool: &Pool,
    slot: usize,
    head: *const Arc<Head>,
    data: *const f32,
    len: usize,
    graphed: bool,
    layout: ReplyLayout,
) -> Result<i32, String> {
    let head = &unsafe { input(head, 1)? }[0];
    let mut held = pool.request_batch(slot)?.lock().unwrap();
    let desc = super::packing::Batch::describe(&held)?;
    let (input_n, input_m) = match layout {
        ReplyLayout::States => (desc.n, desc.m),
        ReplyLayout::Values if desc.boundaries == held.len() => (0, 0),
        ReplyLayout::Values => {
            return Err("纯价值回应仅适用于全边界批次".into());
        }
        ReplyLayout::Padded(n, m) if n >= desc.n && m >= desc.m => (n, m),
        ReplyLayout::Padded(..) => return Err("推理回复跨度小于有效输入".into()),
    };
    let stride = input_n
        .checked_mul(ENTITY_WIDTH)
        .and_then(|v| v.checked_add(input_m.checked_mul(WIDTH)?))
        .and_then(|v| v.checked_add(4))
        .ok_or("推理回复跨度溢出")?;
    if desc.version != head.version
        || stride.checked_mul(held.len()) != Some(len)
        || (graphed && desc.graph_b == 0)
    {
        return Err("冻结头版本或推理矩阵尺寸错误".into());
    }
    let data = unsafe { input(data, len)? };
    let mut work: Vec<Vec<(usize, u64, Reply)>> =
        (0..pool.senders.len()).map(|_| Vec::new()).collect();
    // 以等效实体数记录实际执行形状；前馈与投影为主，另计二次注意力和局部记录 MLP。
    let (b, n, m) = if graphed {
        (desc.graph_b, desc.graph_n, desc.graph_m)
    } else {
        (held.len(), desc.n, desc.m)
    };
    let cost = equivalent_cost(
        b,
        n,
        m,
        held.len(),
        pool.config.width,
        pool.config.layers,
        pool.config.expansion,
    );
    for (item, raw) in held.iter().zip(data.chunks_exact(stride)) {
        if item.replied {
            return Err("重复神经回应".into());
        }
        let context = if item.request.boundary {
            Context::new(head.clone(), &[], &[])?
        } else {
            let entities = item.request.bundle.states.len() / 128;
            let m = item.request.bundle.owners.len();
            let (tokens, records) = raw[4..].split_at(input_n * ENTITY_WIDTH);
            Context::new(
                head.clone(),
                &tokens[..entities * ENTITY_WIDTH],
                &records[..m * WIDTH],
            )?
        };
        let (worker, local) = pool.destination(item.lane)?;
        work[worker].push((
            local,
            item.id,
            Reply {
                values: raw[..4].try_into().unwrap(),
                cost,
                context,
            },
        ));
    }
    for (sender, replies) in pool.senders.iter().zip(work) {
        if !replies.is_empty() {
            sender
                .send(Control::Replies(replies))
                .map_err(|_| "原生线程已经退出")?;
        }
    }
    for item in &mut *held {
        item.replied = true;
    }
    Ok(1)
}

/// # Safety
/// 输出矩阵按 [B, 4+66×N+32×M] 连续存放，head 为推理版本的存活只读句柄。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_reply_states(
    pool: *const Pool,
    slot: usize,
    head: *const Arc<Head>,
    data: *const f32,
    len: usize,
    graphed: bool,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        reply_batch(pool, slot, head, data, len, graphed, ReplyLayout::States)
    })
}

/// # Safety
/// 与 hc_pool_reply_states 相同。行内跨度按设备补齐后的 N、M 计算，行数只含真实请求。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_reply_padded(
    pool: *const Pool,
    slot: usize,
    head: *const Arc<Head>,
    data: *const f32,
    len: usize,
    n: usize,
    m: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        reply_batch(
            pool,
            slot,
            head,
            data,
            len,
            false,
            ReplyLayout::Padded(n, m),
        )
    })
}

/// # Safety
/// 输出矩阵按 [B, 4] 连续存放，仅用于全部为边界估值请求的批次。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_reply_values(
    pool: *const Pool,
    slot: usize,
    head: *const Arc<Head>,
    data: *const f32,
    len: usize,
    graphed: bool,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        reply_batch(pool, slot, head, data, len, graphed, ReplyLayout::Values)
    })
}

/// # Safety
/// 所有数组视图已经停止使用，且当前批次的每个请求都已经回应。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_release_requests(pool: *const Pool, slot: usize) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let mut held = pool.request_batch(slot)?.lock().unwrap();
        if held.iter().any(|r| !r.replied) {
            return Err("未回应的神经请求不可释放".into());
        }
        held.clear();
        Ok(1)
    })
}

/// # Safety
/// 正式记录批次由一个协调线程所有，前一批次须先释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_take_records(
    pool: *const Pool,
    maximum: usize,
    wait_ms: u64,
) -> usize {
    checked(unsafe { pool_ref(pool) }, usize::MAX, |pool| {
        pool.take_records(maximum, wait_ms)
    })
}

/// # Safety
/// 返回 JSON 字节只在当前记录批次 release 前有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_records_meta(pool: *const Pool) -> *const u8 {
    checked(unsafe { pool_ref(pool) }, ptr::null(), |pool| {
        Ok(pool.records.lock().unwrap().metadata.as_ptr())
    })
}

/// # Safety
/// pool 存活且记录批次未被其他线程释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_records_len(pool: *const Pool) -> usize {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        Ok(pool.records.lock().unwrap().metadata.len())
    })
}

/// # Safety
/// out 可写；数组 view 必须在 release_records 前完成复制或消费。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_record_array(
    pool: *const Pool,
    index: usize,
    out: *mut CArray,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let held = pool.records.lock().unwrap();
        let array = held.arrays.get(index).ok_or("记录数组索引越界")?;
        span(out, 1)?;
        unsafe { out.write(CArray::from_array(array)) };
        Ok(1)
    })
}

fn replay_views(batch: &mut RecordBatch, views: &mut [CArray]) -> Result<(), String> {
    if views.len() != batch.arrays.len() {
        return Err("回放数组数量不匹配".into());
    }
    // 训练回放只存状态与动作特征的 BF16 位。目标分布、权重和所有索引保持原精度。
    fn features(column: &Array) -> Option<&[f32]> {
        match column {
            Array::States(b) => Some(&b.states),
            Array::Records(b) => Some(&b.records),
            Array::Relations(b) => Some(b.relations.dense()),
            Array::Features(o, _) => Some(&o.features),
            _ => None,
        }
    }
    let count = batch
        .arrays
        .iter()
        .filter_map(features)
        .map(<[_]>::len)
        .sum();
    batch.features.resize(count, 0);
    let mut remaining = batch.features.as_mut_slice();
    for (column, view) in batch.arrays.iter().zip(views) {
        *view = CArray::from_array(column);
        if let Some(values) = features(column) {
            let (dst, tail) = remaining.split_at_mut(values.len());
            super::packing::bf16(values, dst);
            view.data = dst.as_ptr().cast();
            view.integer = 2;
            remaining = tail;
        }
    }
    Ok(())
}

/// # Safety
/// 调用方独占记录批次，out 是已初始化的 count 个描述符。释放批次前须复制各列。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_replay_views(
    pool: *const Pool,
    out: *mut CArray,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let mut batch = pool.records.lock().unwrap();
        replay_views(&mut batch, unsafe { output(out, count)? })?;
        Ok(1)
    })
}

/// # Safety
/// pool 存活；Python 已取得所需数组的所有权，随后才可让lane继续。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_ack_records(
    pool: *const Pool,
    lanes: *const u64,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        for lane in unsafe { input(lanes, count)? } {
            let (worker, local) = pool.destination(*lane as usize)?;
            pool.senders[worker]
                .send(Control::Ack(local))
                .map_err(|_| "原生线程已经退出")?;
        }
        Ok(1)
    })
}

/// # Safety
/// 当前记录批次的所有数组 view 已停止使用。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_release_records(pool: *const Pool) {
    checked(unsafe { pool_ref(pool) }, (), |pool| {
        *pool.records.lock().unwrap() = RecordBatch::default();
        Ok(())
    })
}

/// # Safety
/// pool 存活，唤醒操作可与取批次和控制线程并行。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_wake(pool: *const Pool) {
    checked(unsafe { pool_ref(pool) }, (), |pool| {
        pool.wake();
        Ok(())
    })
}

/// # Safety
/// 仅唤醒等待学习完成的记录所有者。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_wake_records(pool: *const Pool) {
    checked(unsafe { pool_ref(pool) }, (), |pool| {
        pool.wake_records();
        Ok(())
    })
}

/// # Safety
/// 所有 Python 调用和数组 view 已结束；仅由句柄所有者释放一次。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_close(pool: *mut Pool) {
    if span(pool, 1).is_ok() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(pool) })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::time::{Duration, Instant};

    #[test]
    fn record_views_keep_columns_alive_across_samples_and_comparisons() {
        use crate::learning::{
            encoding::{Bundle, Options, RELATION_WIDTH},
            pool::records::{Record, policy_arrays},
            search::Supervision,
        };
        let mut states = vec![1.; STATE_WIDTH];
        // 正好在两个 BF16 数中点时舍入到偶数，负数与负零也要按位保留。
        states[..4].copy_from_slice(&[
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
            f32::from_bits(0xbf81_8001),
            -0.,
        ]);
        let bundle = Arc::new(Bundle {
            states,
            records: vec![],
            owners: vec![],
            state_ids: vec![0; 3],
            record_ids: vec![],
            relations: crate::learning::encoding::Relations::new(
                vec![[2.; 8]],
                [(0, [2.; 8])].into(),
            ),
            relation_shape: [1, RELATION_WIDTH],
        });
        let labels = [Supervision {
            options: Arc::new(Options {
                features: vec![1.; ACTION_FEATURES],
                ids: vec![0; ACTION_IDS],
                paths: vec![],
            }),
            target: vec![1.].into(),
            weight: 1.,
            kl: 0.,
            tv: 0.,
            deployment: false,
        }];
        let row = || {
            let mut arrays = vec![];
            let sample = policy_arrays(&mut arrays, &bundle, &labels);
            let comparison = policy_arrays(&mut arrays, &bundle, &labels);
            Record {
                metadata: json!({"sample":sample,"comparison":comparison}),
                arrays,
            }
        };
        let mut batch = RecordBatch::assemble(vec![row(), row()]).unwrap();
        let mut views = [CArray::default(); 40];
        assert!(replay_views(&mut batch, &mut views[..39]).is_err());
        replay_views(&mut batch, &mut views).unwrap();
        for (i, v) in views.iter().enumerate() {
            let source = CArray::from_array(&batch.arrays[i]);
            assert_eq!(
                (v.len, v.ndim, v.shape),
                (source.len, source.ndim, source.shape)
            );
            if matches!(i % 10, 0 | 1 | 3 | 6) {
                assert_eq!(v.integer, 2);
                let after = unsafe { input(v.data.cast::<u16>(), v.len) }.unwrap();
                match i % 10 {
                    0 => assert_eq!(&after[..4], &[0x3f80, 0x3f82, 0xbf82, 0x8000]),
                    1 => assert!(after.is_empty()),
                    3 => assert!(after.iter().all(|v| *v == 0x4000)),
                    _ => assert!(after.iter().all(|v| *v == 0x3f80)),
                }
            } else {
                assert_eq!((v.integer, v.data), (source.integer, source.data));
            }
        }
        let meta: Value = serde_json::from_slice(&batch.metadata).unwrap();
        assert_eq!(meta[1]["sample"]["bundle"], json!([20, 21, 22, 23, 24, 25]));
        let decision = &meta[1]["comparison"]["decisions"][0];
        assert_eq!(decision["options"], json!([36, 37, 38]));
        assert_eq!(decision["target"], 39);
        let states = Arc::downgrade(&bundle);
        let options = Arc::downgrade(&labels[0].options);
        let target = Arc::downgrade(&labels[0].target);
        let relation_ptr = bundle.relations.dense().as_ptr();
        let id_ptr = labels[0].options.ids.as_ptr();
        let target_ptr = labels[0].target.as_ptr();
        drop((bundle, labels));
        let records = CArray::from_array(&batch.arrays[31]);
        assert_eq!((records.len, records.shape), (0, [0, STATE_WIDTH, 0]));
        let record_ids = CArray::from_array(&batch.arrays[35]);
        assert_eq!((record_ids.len, record_ids.shape), (0, [0, 3, 0]));
        let relations = CArray::from_array(&batch.arrays[33]);
        assert_eq!(relations.data, relation_ptr.cast());
        assert_eq!(relations.shape, [1, 1, RELATION_WIDTH]);
        let ids = CArray::from_array(&batch.arrays[37]);
        assert_eq!(ids.data, id_ptr.cast());
        assert_eq!(
            (ids.integer, ids.ndim, ids.shape),
            (1, 2, [1, ACTION_IDS, 0])
        );
        assert_eq!(CArray::from_array(&batch.arrays[38]).shape, [0, 4, 0]);
        let policy = CArray::from_array(&batch.arrays[39]);
        assert_eq!(policy.data, target_ptr.cast());
        assert_eq!((policy.integer, policy.ndim, policy.len), (0, 1, 1));
        assert!(target.upgrade().is_some());
        drop(batch);
        assert!(states.upgrade().is_none() && options.upgrade().is_none());
        assert!(target.upgrade().is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn resumed_effect_clock_and_search_sum_are_exact() {
        // 对应 Python 交给 hc_pool_control 的浮点文本。永久时刻必须保留其特殊值。
        let wire = br#"{"until":9007199254740991.0,"total":0.18443608283996582}"#;
        let restored: Value = serde_json::from_slice(wire).unwrap();
        assert_eq!(restored["until"].as_f64(), Some(9_007_199_254_740_991.0));
        assert_eq!(restored["total"].as_f64(), Some(0.18443608283996582));
    }

    #[test]
    fn empty_buffers_slots_and_null_handles_have_defined_results() {
        unsafe {
            assert!(hc_pool_new(ptr::null(), 0).is_null());
            assert_eq!(hc_pool_take_slot(ptr::null(), 0, 4, 0, 1, 0), usize::MAX);
            assert!(hc_pool_records_meta(ptr::null()).is_null());
            hc_pool_close(ptr::null_mut());
            let pool = Pool::new(json!({"workers":1})).unwrap();
            assert_eq!(hc_pool_ack_records(&pool, ptr::null(), 0), 1);
            assert!(input::<u64>(ptr::null(), 1).is_err());
            assert!(output::<u64>(ptr::null_mut(), 1).is_err());
            let bad = hc_pool_control(&pool, ptr::null(), 1);
            assert!(!bad.is_null());
            assert!(
                serde_json::from_slice::<Value>(input(bad, hc_pool_response_len(&pool)).unwrap())
                    .unwrap()["error"]
                    .is_string()
            );
            assert_eq!(hc_pool_release_requests(&pool, 2), 0);
        }
    }
    fn respond(pool: &Pool, count: usize, version: i64) {
        let desc =
            super::super::packing::Batch::describe(&pool.requests[0].lock().unwrap()).unwrap();
        let head = Head::new(version, &vec![0.; crate::learning::policy::WEIGHTS]).unwrap();
        let data = vec![0.; count * (4 + desc.n * ENTITY_WIDTH + desc.m * WIDTH)];
        assert_eq!(
            unsafe { hc_pool_reply_states(pool, 0, &head, data.as_ptr(), data.len(), false) },
            1
        );
        assert_eq!(unsafe { hc_pool_release_requests(pool, 0) }, 1);
    }

    fn acknowledge(pool: &Pool) -> Vec<Value> {
        let count = unsafe { hc_pool_take_records(pool, 8, 0) };
        assert_ne!(count, usize::MAX);
        if count == 0 {
            unsafe { hc_pool_release_records(pool) };
            return vec![];
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(hc_pool_records_meta(pool), hc_pool_records_len(pool))
        };
        let records: Vec<Value> = serde_json::from_slice(bytes).unwrap();
        let lanes: Vec<_> = records
            .iter()
            .map(|r| r["lane"].as_u64().unwrap())
            .collect();
        unsafe { hc_pool_release_records(pool) };
        assert_eq!(
            unsafe { hc_pool_ack_records(pool, lanes.as_ptr(), lanes.len()) },
            1
        );
        records
    }

    #[test]
    fn evaluation_teacher_record_wakes_neural_wait() {
        let pool = Pool::new(json!({"workers":1,"games_per_worker":1,"max_commands":1})).unwrap();
        pool.control(json!({"op":"assign","lane":0,"game":{"id":0,"seed":713,"learner":2,
            "opponent":"teacher","evaluation":true,"difficulty":"easy","ply_limit":0},
            "rng":{"bit_generator":"PCG64","state":{"state":"17","inc":"31"},"has_uint32":0,"uinteger":0},"restored":null})).unwrap();
        let start = Instant::now();
        assert_eq!(unsafe { hc_pool_take_slot(&pool, 0, 1, 5000, 0, 0) }, 0);
        assert!(start.elapsed() < Duration::from_secs(3));
        let records = acknowledge(&pool);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["steps"], 1);
        assert!(records[0]["error"].is_null());
    }

    #[test]
    fn independent_lane_pause_reply_barrier_and_wake() {
        let pool = Pool::new(json!({"workers":2,"games_per_worker":1,"simulations":1,
            "temperature":0.,"audit":true}))
        .unwrap();
        pool.control(json!({"op":"assign","lane":0,"game":{"id":0,"seed":713,"learner":1,"opponent":"self","ply_limit":0},
            "rng":{"bit_generator":"PCG64","state":{"state":"17","inc":"31"},"has_uint32":0,"uinteger":0},"restored":null})).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let first_count = loop {
            assert!(Instant::now() < deadline, "正常初始局面未进入神经决策");
            let requests = unsafe { hc_pool_take_slot(&pool, 0, 8, 2, 7, 0) };
            assert_ne!(requests, usize::MAX);
            if requests > 0 {
                break requests;
            }
            unsafe { hc_pool_release_requests(&pool, 0) };
            acknowledge(&pool);
        };
        pool.control(json!({"op":"pause"})).unwrap();
        assert_eq!(
            pool.control(json!({"op":"barrier"})).unwrap()["ready"],
            false
        );
        respond(&pool, first_count, 7);
        assert_eq!(
            pool.control(json!({"op":"barrier"})).unwrap()["ready"],
            true
        );
        let snapshot = pool.control(json!({"op":"snapshot"})).unwrap();
        assert_eq!(snapshot["lanes"].as_array().unwrap().len(), 1);
        assert_eq!(snapshot["lanes"][0]["root_version"], 7);
        let status = pool.control(json!({"op":"status"})).unwrap();
        assert_eq!(status["threads"].as_array().unwrap().len(), 2);
        assert!(status["threads"][0].as_u64().unwrap() > 0);
        assert_ne!(status["threads"][0], status["threads"][1]);
        assert!(status["requests_taken"].as_u64().unwrap() > 0);
        // 控制唤醒在没有神经请求时也能让长等待立即返回。
        pool.wake();
        assert_eq!(unsafe { hc_pool_take_slot(&pool, 0, 8, 1000, -1, 0) }, 0);
        unsafe { hc_pool_release_requests(&pool, 0) };
        pool.control(json!({"op":"resume"})).unwrap();
        loop {
            assert!(Instant::now() < deadline);
            let requests = unsafe { hc_pool_take_slot(&pool, 0, 8, 2, 7, 0) };
            assert_ne!(requests, usize::MAX);
            if requests > 0 {
                respond(&pool, requests, 7);
            } else {
                unsafe { hc_pool_release_requests(&pool, 0) };
            }
            let records = acknowledge(&pool);
            if !records.is_empty() {
                assert_eq!(records[0]["sample"]["version"], 7);
                assert_eq!(
                    records[0]["audit"]["rng_after"]["state"]["state"]
                        .as_array()
                        .unwrap()
                        .len(),
                    2
                );
                break;
            }
        }
    }

    #[test]
    fn wave_slots_and_boundary_value_only_reply_work_as_configured() {
        use crate::learning::{ffi::Host, pool::RequestEnvelope, search::Request};
        let pool = Pool::new(json!({"workers":1,"games_per_worker":1,"wave_slots":4,"record_window":6})).unwrap();
        assert_eq!(pool.config.wave_slots, 4);
        assert_eq!(pool.config.record_window, 6);
        assert_eq!(unsafe { hc_pool_release_requests(&pool, 3) }, 1);
        assert_eq!(unsafe { hc_pool_release_requests(&pool, 4) }, 0);
        let mut host = Host::new(713).unwrap();
        let (_, bundle) = host.encode_typed(0).unwrap();
        let head = Head::new(5, &vec![0.0; crate::learning::policy::WEIGHTS]).unwrap();
        let values = [0.25f32, 0.5, 0.25, 0.25];
        // 全边界批接受 [B, 4] 纯价值回应。
        pool.requests[2].lock().unwrap().push(RequestEnvelope {
            id: 1,
            lane: 0,
            game_id: 0,
            step: 0,
            model: 5,
            at: Instant::now(),
            replied: false,
            relations: super::super::packing::relations(&bundle),
            request: Request {
                context: 1,
                boundary: true,
                bundle: bundle.clone(),
            },
        });
        assert_eq!(
            unsafe { hc_pool_reply_values(&pool, 2, &head, values.as_ptr(), values.len(), false) },
            1
        );
        assert_eq!(unsafe { hc_pool_release_requests(&pool, 2) }, 1);
        // 含非边界请求时拒绝纯价值回应。
        pool.requests[3].lock().unwrap().push(RequestEnvelope {
            id: 2,
            lane: 0,
            game_id: 0,
            step: 0,
            model: 5,
            at: Instant::now(),
            replied: false,
            relations: super::super::packing::relations(&bundle),
            request: Request {
                context: 0,
                boundary: false,
                bundle,
            },
        });
        for (n, m, expected) in [
            (1, 128, "跨度小于"),
            (usize::MAX, 128, "跨度溢出"),
            (128, usize::MAX, "跨度溢出"),
            (128, 256, "尺寸错误"),
        ] {
            let error = reply_batch(
                &pool,
                3,
                &head,
                values.as_ptr(),
                values.len(),
                false,
                ReplyLayout::Padded(n, m),
            )
            .unwrap_err();
            assert!(error.contains(expected));
            assert!(!pool.requests[3].lock().unwrap()[0].replied);
        }
        assert_eq!(
            unsafe { hc_pool_reply_values(&pool, 3, &head, values.as_ptr(), values.len(), false) },
            0
        );
        // 核对算力护栏估算在默认 256×6×4 与 512×8×4 下的精确比例。
        let default_cost = equivalent_cost(8, 32, 24, 8, 256, 6, 4);
        let expected_default = 32. + (32. * 32.) / 1536. + 24. / 24.;
        assert!((default_cost - expected_default).abs() < 1e-12);
        let wide_cost = equivalent_cost(8, 32, 32, 8, 512, 8, 4);
        let expected_wide = 32. + (32. * 32.) / 3072. + 32. / 32.;
        assert!((wide_cost - expected_wide).abs() < 1e-12);
    }
}
