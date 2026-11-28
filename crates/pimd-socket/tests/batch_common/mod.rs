//! Helpers for the M13a `pimd-socket` tests (MILESTONE_13 "M13a: Required tests"). The batched
//! mock client lives in `batch_mock.rs`; everything here is written from SPEC K-8 and the
//! MILESTONE_13 clarifications, independently of the server under test. Test files that use this
//! module also declare `mod common;` (the M5 helpers).
#![allow(dead_code)]

pub mod batch_mock;

use std::time::Duration;

use batch_mock::{BatchModel, BatchReply, BatchRequest, Endpoint, per_bead_model, per_bead_reply};
use pimd_potentials::PotentialError;
use pimd_socket::{Address, SocketPotential};

/// Generous timeout for tests that are not about timeouts.
pub const PATIENT: Duration = Duration::from_secs(20);

/// The server-side address for a mock endpoint (built directly, not parsed).
pub fn address(ep: &Endpoint) -> Address {
    match ep {
        Endpoint::Unix(p) => Address::Unix(p.clone()),
        Endpoint::Tcp(a) => Address::Tcp(a.clone()),
    }
}

/// The chunks `(first, b)` of MILESTONE_13 "Clarifications (M13a)", enumerated by hand:
/// c = min(beads_per_batch or P, P); first = 0, c, 2c, … < P; b = min(c, P − first).
pub fn chunks(p: usize, beads_per_batch: Option<usize>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if p == 0 {
        return out;
    }
    let c = beads_per_batch.unwrap_or(p).min(p);
    let mut first = 0;
    while first < p {
        out.push((first, c.min(p - first)));
        first += c;
    }
    out
}

/// Binds `ep`, accepts `n_clients` (the mocks must already be connecting) and switches to the
/// batched protocol with `beads_per_batch`.
pub fn batch_server(
    ep: &Endpoint,
    n_atoms: usize,
    n_clients: usize,
    beads_per_batch: Option<usize>,
    timeout: Duration,
) -> SocketPotential {
    SocketPotential::bind_and_accept(&address(ep), n_atoms, n_clients, timeout)
        .unwrap_or_else(|e| panic!("bind_and_accept failed: {e:?}"))
        .with_batch_protocol(beads_per_batch)
        .unwrap_or_else(|e| panic!("with_batch_protocol({beads_per_batch:?}) failed: {e:?}"))
}

/// The M5 hand-made reply (`common::hand_reply`) of one bead as a tuple.
pub fn hand_tuple(x: &[f64]) -> (f64, Vec<f64>, [f64; 9]) {
    let r = crate::common::hand_reply(x);
    (r.energy, r.forces, r.virial)
}

/// `common::hand_reply` applied per bead of a chunk.
pub fn hand_batch_reply(r: &BatchRequest) -> BatchReply {
    per_bead_reply(r, hand_tuple)
}

/// `common::hand_reply` per bead, as a batched mock model.
pub fn hand_batch_model() -> BatchModel {
    per_bead_model(hand_tuple)
}

/// The M5 toy model (`common::mock::toy_energy_forces`, zero virial) per bead, as a batched mock
/// model: the same floating-point operations as the M5 single-bead toy mock.
pub fn toy_batch_model() -> BatchModel {
    per_bead_model(|x| {
        let (e, f) = crate::common::mock::toy_energy_forces(x);
        (e, f, [0.0; 9])
    })
}

/// Every number that follows the word `bead ` (followed by a digit) in `m`, in order.
pub fn bead_numbers(m: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rest = m;
    while let Some(i) = rest.find("bead ") {
        rest = &rest[i + 5..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() {
            out.push(digits.parse().unwrap());
        }
    }
    out
}

/// The `Backend` message of `r`, or a panic naming what was expected.
pub fn backend<T: std::fmt::Debug>(r: Result<T, PotentialError>, what: &str) -> String {
    match r {
        Err(PotentialError::Backend(m)) => m,
        other => panic!("{what}: expected PotentialError::Backend, got {other:?}"),
    }
}

/// Asserts that the `Backend` message names bead `j` and no other bead (K-5, K-8: the lowest
/// failing bead index, written `bead <j>`).
pub fn names_bead(m: &str, j: usize, what: &str) {
    let got = bead_numbers(m);
    assert!(
        !got.is_empty() && got.iter().all(|&k| k == j),
        "{what}: K-8 error must name bead {j} (and no other bead): {m:?}"
    );
}
