//! 取消由池所有者发出，不依赖忙线程返回消息循环。单局解码器没有池绑定。
use std::{
    cell::OnceCell,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Default)]
pub(super) struct Worker {
    cancelled: AtomicBool,
    current: Mutex<Position>,
}

#[derive(Default)]
struct Position {
    lane: usize,
    game: u64,
    step: u64,
    unit: String,
    depth: usize,
}

thread_local! {
    static ACTIVE: OnceCell<Arc<Worker>> = const { OnceCell::new() };
}

impl Worker {
    pub(super) fn bind(self: &Arc<Self>) {
        ACTIVE.with(|slot| assert!(slot.set(self.clone()).is_ok()));
    }

    pub(super) fn begin(&self, lane: usize, game: u64, step: u64) {
        let mut p = self.current.lock().unwrap();
        p.lane = lane;
        p.game = game;
        p.step = step;
        p.unit.clear();
    }

    pub(super) fn describe(&self) -> String {
        let Ok(p) = self.current.try_lock() else {
            return "位置更新中".to_owned();
        };
        let mut s = format!("lane={} game={} step={}", p.lane, p.game, p.step);
        if !p.unit.is_empty() {
            s.push_str(&format!(
                " 最近路径=attack-path unit={} depth={}",
                p.unit, p.depth
            ));
        }
        s
    }

    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn path(unit: &str, depth: usize) {
    ACTIVE.with(|slot| {
        if let Some(worker) = slot.get() {
            let mut p = worker.current.lock().unwrap();
            unit.clone_into(&mut p.unit);
            p.depth = depth;
        }
    });
}

#[inline]
pub(crate) fn check() -> Result<(), String> {
    if ACTIVE.with(|slot| {
        slot.get()
            .is_some_and(|w| w.cancelled.load(Ordering::Relaxed))
    }) {
        return Err("原生搜索已取消".into());
    }
    Ok(())
}
