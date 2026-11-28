//! Test-only helpers for the M13a CLI tests (MILESTONE_13 "M13a: Required tests" 5; SPEC K-8).
//! The batched mock client is the one of the `pimd-socket` M13a tests (written from SPEC K-8);
//! the toy model is the M5 one (`common::mock::toy_energy_forces`), so a batched socket run
//! performs the same floating-point operations as an i-PI socket run and as the in-process
//! `common::ToyPotential`.
#![allow(dead_code)]

#[path = "../../../pimd-socket/tests/batch_common/batch_mock.rs"]
pub mod batch_mock;

use std::path::Path;
use std::thread::JoinHandle;

use crate::common::{mock, set, water_toml};

/// The M5 gas-phase water config (`common::water_toml`, P = 4) at `address` with `n_clients`,
/// switched to `protocol = "batch"` and, if given, `beads_per_batch = c`.
pub fn batch_water_toml(address: &str, n_clients: usize, c: Option<usize>) -> String {
    let t = set(
        &water_toml(address, n_clients),
        "potential",
        "protocol",
        "\"batch\"",
    );
    match c {
        Some(c) => set(&t, "potential", "beads_per_batch", &c.to_string()),
        None => t,
    }
}

/// Starts `n` batched toy-model mock clients that connect to the Unix socket `path` (retrying
/// until the run binds it).
pub fn batch_toy_clients(path: &Path, n: usize) -> JoinHandle<Vec<batch_mock::Log>> {
    batch_mock::spawn_batch_clients(
        batch_mock::Endpoint::Unix(path.to_path_buf()),
        (0..n)
            .map(|_| {
                batch_mock::BatchSpec::new(batch_mock::per_bead_model(|x| {
                    let (e, f) = mock::toy_energy_forces(x);
                    (e, f, [0.0; 9])
                }))
            })
            .collect(),
    )
}
