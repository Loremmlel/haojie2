//! 只读模拟快照复用固定顺序的公开局面键。
use crate::{
    model::{Command, State},
    runtime,
};
use std::{cell::OnceCell, ops::Deref, rc::Rc};

/// 一次手工搜索内的只读快照。分支共享它及其公开键，最后一个引用释放时一起回收。
pub struct SearchState {
    state: State,
    position: OnceCell<Rc<str>>,
    fingerprint: OnceCell<String>,
}
impl SearchState {
    pub fn new(state: State) -> Rc<Self> {
        Rc::new(Self {
            state,
            position: OnceCell::new(),
            fingerprint: OnceCell::new(),
        })
    }
    pub fn position(&self) -> Rc<str> {
        Rc::clone(self.position.get_or_init(|| position(self).into()))
    }
    pub fn fingerprint(&self) -> &str {
        self.fingerprint.get_or_init(|| fingerprint(self))
    }
}
impl Deref for SearchState {
    type Target = State;
    fn deref(&self) -> &State {
        &self.state
    }
}

pub fn position(s: &State) -> String {
    crate::canonical::key(&crate::canonical::PublicKey {
        state: s,
        viewer: runtime::viewer(s),
        serial: 0,
    })
}
pub fn fingerprint(s: &State) -> String {
    crate::canonical::key(&crate::canonical::PublicKey {
        state: s,
        viewer: runtime::viewer(s),
        serial: s.serial,
    })
}
pub fn command(c: &Command) -> String {
    crate::canonical::key(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_protocol_matches_wire_and_seed() {
        let vector = serde_json::json!({"z":-0.,"🦋":[false,null],"é":3.25});
        assert_eq!(crate::canonical::key(&vector), "ak1-4580dbb8ae103a42");
        assert_eq!(crate::canonical::digest(&vector) as u32, 2920299074);
        let catalog = crate::catalog::embedded().unwrap();
        for shrine in [true, false] {
            let mut s = runtime::create(731, shrine, &catalog).unwrap();
            s.extra.insert("private".into(), serde_json::json!("隐私"));
            let viewer = runtime::viewer(&s);
            let mut view = runtime::observe(&s, viewer).unwrap();
            assert_eq!(fingerprint(&s), crate::canonical::key(&view));
            view["serial"] = 0.into();
            assert_eq!(position(&s), crate::canonical::key(&view));
        }
        let c:Command=serde_json::from_value(serde_json::json!({"direction":"left","type":"attack","unitId":"🦋","x":2,"path":[{"x":3,"y":4}]})).unwrap();
        assert_eq!(
            command(&c),
            crate::canonical::key(&serde_json::to_value(c).unwrap())
        );
    }
    #[test]
    fn shared_snapshot_reuses_keys_and_keeps_serial_in_plan_fingerprint() {
        let catalog = crate::catalog::embedded().unwrap();
        let root = SearchState::new(runtime::create(19, false, &catalog).unwrap());
        let mut next = root.fork();
        next.serial += 1;
        let next = SearchState::new(next);
        let shared = Rc::clone(&root);
        assert!(Rc::ptr_eq(&root.position(), &shared.position()));
        assert_eq!(root.position(), next.position());
        assert_ne!(root.fingerprint(), next.fingerprint());
    }
}
