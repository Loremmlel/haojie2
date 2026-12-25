//! 普通局分层解码与 Python 进程内桥接；规则仍由原内核执行。
pub(crate) mod decoder;
pub(crate) mod encoding;
mod ffi;
mod interrupt;
mod parameters;
mod policy;
mod pool;
mod random;
mod repetition;
mod search;
mod timing;
