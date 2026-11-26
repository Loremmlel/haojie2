//! 共享规则内核与可信开发协议入口。
mod ai;
mod commands;
mod core;
mod development;
mod identity;
mod learning;
pub mod model;
mod setup;

use commands::{abilities, combat, damage, lifecycle, preparation, reactions};
pub use commands::{inspection, movement, options, spells};
use core::battle::{attack_profile, firelord, traits};
pub use core::{allocation, geometry, resolution};
use core::{canonical, chance, command, entities, shared, stats};
use setup::shrines;
pub use setup::{catalog, runtime, synthesis};

use std::io;

pub fn run_cli() -> io::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--version" | "--capabilities") => {
            println!("{}", identity::describe());
            Ok(())
        }
        None | Some("--development") => development::serve(),
        Some(_) => Err(io::Error::other("use --version or --development")),
    }
}
