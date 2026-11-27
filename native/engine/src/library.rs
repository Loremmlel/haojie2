//! 共享规则内核与可信开发协议入口。
mod ai;
mod commands;
mod core;
mod development;
mod identity;
mod learning;
mod model;
mod setup;

use commands::{
    abilities, combat, damage, inspection, lifecycle, movement, options, preparation, reactions,
    spells,
};
use core::battle::{attack_profile, firelord, traits};
use core::{allocation, canonical, chance, command, entities, geometry, resolution, shared, stats};
use setup::{catalog, runtime, shrines, synthesis};

use std::io;

pub fn run_cli() -> io::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--version") => {
            println!("{}", identity::describe());
            Ok(())
        }
        None | Some("--development") => development::serve(),
        Some(_) => Err(io::Error::other("use --version or --development")),
    }
}
