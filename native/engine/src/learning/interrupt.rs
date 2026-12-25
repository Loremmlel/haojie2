//! 搜索和解码只在安全点检查取消。池为每条工作线程绑定一次，独立单局无需绑定。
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

pub(super) fn path(unit: &str, depth: usize) {
    ACTIVE.with(|slot| {
        if let Some(worker) = slot.get() {
            let mut p = worker.current.lock().unwrap();
            unit.clone_into(&mut p.unit);
            p.depth = depth;
        }
    });
}

#[inline]
pub(super) fn check() -> Result<(), String> {
    if ACTIVE.with(|slot| {
        slot.get()
            .is_some_and(|w| w.cancelled.load(Ordering::Relaxed))
    }) {
        return Err("原生搜索已取消".into());
    }
    Ok(())
}
