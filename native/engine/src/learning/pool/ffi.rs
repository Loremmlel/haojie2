//! C ABI 仅交接批次描述和连续数组；控制与完整命令记录允许低频 JSON。
use super::{Array, Control, Pool, RecordBatch, Take};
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
    fn from_array(array: &Array) -> Self {
        let mut shape = [0; 3];
        shape[..array.shape.len()].copy_from_slice(&array.shape);
        let (data, len, integer) = match &array.values {
            super::Values::Floats(v) => (v.as_ptr().cast(), v.len(), 0),
            super::Values::Integers(v) => (v.as_ptr().cast(), v.len(), 1),
        };
        Self {
            data,
            len,
            integer,
            ndim: array.shape.len(),
            shape,
        }
    }
}

#[repr(C)]
pub struct RequestView {
    id: u64,
    lane: u64,
    game_id: u64,
    step: u64,
    context: u64,
    model: i64,
    kind: u32,
    array_count: u32,
    key: *const u8,
    key_len: usize,
    arrays: [CArray; 6],
}

#[repr(C)]
pub struct ReplyView {
    id: u64,
    data: *const f32,
    len: usize,
    version: i64,
}

pub(super) use crate::learning::ffi::{input, span};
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

/// # Safety
/// 槽中的数组在显式释放之前有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_request_count(pool: *const Pool, slot: usize) -> usize {
    checked(unsafe { pool_ref(pool) }, usize::MAX, |pool| {
        Ok(pool.request_batch(slot)?.lock().unwrap().len())
    })
}

fn request_view(item: &super::RequestEnvelope, include_key: bool) -> RequestView {
    let values = item.arrays();
    let mut arrays = [CArray::default(); 6];
    for (view, value) in arrays.iter_mut().zip(&values) {
        *view = CArray::from_array(value);
    }
    let key = if include_key {
        item.request.key.legacy()
    } else {
        ""
    };
    RequestView {
        id: item.id,
        lane: item.lane as u64,
        game_id: item.game_id,
        step: item.step,
        context: item.request.context,
        model: item.model,
        kind: item.request.kind,
        array_count: values.len() as u32,
        key: key.as_ptr(),
        key_len: key.len(),
        arrays,
    }
}
/// # Safety
/// out 可写，所有借用数组在当前批次释放前有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_request_view(
    pool: *const Pool,
    slot: usize,
    index: usize,
    out: *mut RequestView,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let held = pool.request_batch(slot)?.lock().unwrap();
        let item = held.get(index).ok_or("请求批次索引越界")?;
        span(out, 1)?;
        unsafe { out.write(request_view(item, true)) };
        Ok(1)
    })
}
/// # Safety
/// out 必须容纳 count 个视图，批量读取省去逐条加锁、FFI 和诊断用 SHA。
#[repr(C)]
pub struct BatchView {
    request: RequestView,
    token: [u64; 2],
    retained: *const [u64; 2],
    retained_len: usize,
}
/// # Safety
/// out 必须可写入 count 个 BatchView，借用数组的生命周期由当前批次控制。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_request_views(
    pool: *const Pool,
    slot: usize,
    out: *mut BatchView,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let held = pool.request_batch(slot)?.lock().unwrap();
        if held.len() != count {
            return Err("请求批量长度不符".into());
        }
        span(out, count)?;
        for (i, item) in held.iter().enumerate() {
            let key = item.request.key.short;
            let view = BatchView {
                request: request_view(item, false),
                token: [key as u64, (key >> 64) as u64],
                retained: item.retained.as_ptr(),
                retained_len: item.retained.len(),
            };
            unsafe { out.add(i).write(view) };
        }
        Ok(1)
    })
}
/// # Safety
/// 输入 FP32 数组在调用期间有效；每个 id 必须来自尚未回应的当前批次。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hc_pool_reply(
    pool: *const Pool,
    slot: usize,
    data: *const ReplyView,
    count: usize,
) -> i32 {
    checked(unsafe { pool_ref(pool) }, 0, |pool| {
        let replies = unsafe { input(data, count)? };
        let mut held = pool.request_batch(slot)?.lock().unwrap();
        let ordered = replies.len() == held.len()
            && replies.iter().zip(held.iter()).all(|(r, h)| r.id == h.id);
        let indices = (!ordered).then(|| {
            held.iter()
                .enumerate()
                .map(|(i, h)| (h.id, i))
                .collect::<std::collections::HashMap<_, _>>()
        });
        let mut seen = vec![false; held.len()];
        let mut work: Vec<Vec<(usize, u64, Reply)>> =
            (0..pool.senders.len()).map(|_| Vec::new()).collect();
        for (i, response) in replies.iter().enumerate() {
            let index = match &indices {
                None => i,
                Some(map) => *map.get(&response.id).ok_or("未知神经回应")?,
            };
            let item = &held[index];
            if item.replied || std::mem::replace(&mut seen[index], true) {
                return Err("重复神经回应".into());
            }
            let expected = match item.request.kind {
                0 => 5,
                1 => item.request.option_count,
                2 => 1,
                _ => return Err("未知神经操作".into()),
            };
            if response.len != expected {
                return Err("神经输出长度不匹配".into());
            }
            let values = unsafe { input(response.data, response.len)? }.to_vec();
            let (worker, local) = pool.destination(item.lane)?;
            work[worker].push((
                local,
                item.id,
                Reply {
                    values,
                    version: response.version,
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
        for (item, applied) in held.iter_mut().zip(seen) {
            item.replied |= applied;
        }
        Ok(1)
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
    fn empty_buffers_slots_and_null_handles_have_defined_results() {
        unsafe {
            assert!(hc_pool_new(ptr::null(), 0).is_null());
            assert_eq!(hc_pool_take_slot(ptr::null(), 0, 4, 0, 1, 0), usize::MAX);
            assert!(hc_pool_records_meta(ptr::null()).is_null());
            hc_pool_close(ptr::null_mut());
            let pool = Pool::new(json!({"workers":1})).unwrap();
            assert_eq!(hc_pool_request_views(&pool, 1, ptr::null_mut(), 0), 1);
            assert_eq!(hc_pool_reply(&pool, 1, ptr::null(), 0), 1);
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
            assert_eq!(hc_pool_request_count(&pool, 2), usize::MAX);
        }
    }
    fn respond(pool: &Pool, version: i64) {
        let count = unsafe { hc_pool_request_count(pool, 0) };
        let mut views = vec![];
        for i in 0..count {
            let mut view = std::mem::MaybeUninit::uninit();
            assert_eq!(
                unsafe { hc_pool_request_view(pool, 0, i, view.as_mut_ptr()) },
                1
            );
            views.push(unsafe { view.assume_init() });
        }
        let outputs: Vec<Vec<f32>> = views
            .iter()
            .map(|v| {
                vec![
                    0.;
                    match v.kind {
                        0 => 5,
                        2 => 1,
                        _ => v.arrays[0].shape[0],
                    }
                ]
            })
            .collect();
        let replies: Vec<_> = views
            .iter()
            .zip(&outputs)
            .map(|(v, output)| ReplyView {
                id: v.id,
                data: output.as_ptr(),
                len: output.len(),
                version,
            })
            .collect();
        assert_eq!(
            unsafe { hc_pool_reply(pool, 0, replies.as_ptr(), replies.len()) },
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
    fn independent_lane_pause_reply_barrier_and_wake() {
        let pool = Pool::new(json!({"workers":2,"games_per_worker":1,"simulations":1,
            "temperature":0.,"audit":true}))
        .unwrap();
        pool.control(json!({"op":"assign","lane":0,"game":{"id":0,"seed":713,"learner":1,"opponent":"self","ply_limit":0},
            "rng":{"bit_generator":"PCG64","state":{"state":"17","inc":"31"},"has_uint32":0,"uinteger":0},"restored":null})).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            assert!(Instant::now() < deadline, "正常初始局面未进入神经决策");
            let requests = unsafe { hc_pool_take_slot(&pool, 0, 8, 2, -1, 0) };
            assert_ne!(requests, usize::MAX);
            if requests > 0 {
                break;
            }
            unsafe { hc_pool_release_requests(&pool, 0) };
            acknowledge(&pool);
        }
        pool.control(json!({"op":"pause"})).unwrap();
        assert_eq!(
            pool.control(json!({"op":"barrier"})).unwrap()["ready"],
            false
        );
        respond(&pool, 7);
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
            let requests = unsafe { hc_pool_take_slot(&pool, 0, 8, 2, -1, 0) };
            assert_ne!(requests, usize::MAX);
            if requests > 0 {
                respond(&pool, 7);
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
}
