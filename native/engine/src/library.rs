#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports))]
//! 共享规则内核与可信开发协议入口。
mod ai;
mod commands;
mod core;
#[cfg(not(target_arch = "wasm32"))]
mod development;
#[cfg(not(target_arch = "wasm32"))]
mod identity;
#[cfg(not(target_arch = "wasm32"))]
mod learning;
mod model;
mod setup;
#[cfg(target_arch = "wasm32")]
mod web;

use commands::{
    abilities, combat, damage, inspection, lifecycle, movement, options, preparation, reactions,
    spells,
};
use core::battle::{attack_profile, firelord, traits};
use core::{allocation, canonical, chance, command, entities, geometry, resolution, shared, stats};
use setup::{catalog, runtime, shrines, synthesis};

#[cfg(not(target_arch = "wasm32"))]
use std::io;

#[cfg(not(target_arch = "wasm32"))]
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
