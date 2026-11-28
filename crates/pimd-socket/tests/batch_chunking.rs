//! Chunk partitioning, round-robin chunk dispatch and determinism of the batched protocol
//! (MILESTONE_13 "M13a: Required tests" 3; SPEC K-8, K-4, D-3). The expected chunks come from
//! `batch_common::chunks`, enumerated by hand from the MILESTONE_13 clarification (c = min(c, P),
//! first = 0, c, 2c, …, b = min(c, P − first)); chunk m goes to client m mod n_clients (accept
//! order = spawn order), each client in ascending m. The reference values are those of a single
//! M5 i-PI mock client (unbatched K-2) running the same toy model per bead, so equality is
//! bitwise.

mod batch_common;
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use batch_common::batch_mock::{
    BatchModel, BatchRequest, BatchSpec, Endpoint, Log, spawn_batch_clients,
};
use batch_common::{PATIENT, batch_server, chunks, hand_batch_model, toy_batch_model};
use common::{bead_of, bits, coded_positions};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, Potential};

/// One evaluation of `q` through a fresh single-client i-PI (K-2) server with the M5 toy mock.
fn ipi_reference(q: &Beads, cell: Option<&Cell>) -> Evaluation {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = common::mock::Endpoint::Unix(path);
    let mocks = common::mock::spawn_clients(
        ep.clone(),
        vec![common::mock::Spec::new(common::mock::toy_model())],
    );
    let mut pot = common::server(&ep, q.n_atoms(), 1);
    let ev = pot.evaluate(q, cell, None).unwrap();
    drop(pot);
    mocks.join().unwrap();
    ev
}

fn same(a: &Evaluation, b: &Evaluation, what: &str) {
    assert_eq!(bits(&a.energies), bits(&b.energies), "{what}: energies");
    assert_eq!(
        bits(a.forces.as_slice()),
        bits(b.forces.as_slice()),
        "{what}: forces"
    );
    assert_eq!(a.virial, b.virial, "{what}: virial");
}

/// The chunks `(first, b)` client `k` received, in order, identified from the positions.
fn seen_chunks(log: &Log, q: &Beads) -> Vec<(usize, usize)> {
    log.requests()
        .iter()
        .map(|r| {
            let first = bead_of(q, r.bead(0));
            for lb in 0..r.n_beads {
                assert_eq!(
                    bead_of(q, r.bead(lb)),
                    first + lb,
                    "K-8: chunk beads must be consecutive and bead-major"
                );
            }
            assert_eq!(r.n_atoms, q.n_atoms(), "K-8: N in BATCHPOS");
            (first, r.n_beads)
        })
        .collect()
}

/// Checks the K-8 assignment on every log over `calls` identical calls and returns nothing.
fn check_assignment(logs: &[Log], q: &Beads, c: Option<usize>, calls: usize, what: &str) {
    let want_chunks = chunks(q.n_beads(), c);
    let n_clients = logs.len();
    for (k, log) in logs.iter().enumerate() {
        assert!(
            log.violations.is_empty(),
            "{what}: client {k}: {:?}",
            log.violations
        );
        assert!(log.got_exit(), "{what}: client {k}: no EXIT");
        let mine: Vec<(usize, usize)> = want_chunks
            .iter()
            .enumerate()
            .filter(|(m, _)| m % n_clients == k)
            .map(|(_, ch)| *ch)
            .collect();
        let want: Vec<(usize, usize)> = (0..calls).flat_map(|_| mine.clone()).collect();
        assert_eq!(
            seen_chunks(log, q),
            want,
            "K-8: {what}: client {k} of {n_clients}: chunks seen"
        );
    }
}

/// K-8, K-4, D-3: P ∈ {1, 2, 5, 8} × c ∈ {None, 1, 2, 3, 10} × n_clients ∈ {1, 2, 3} (including
/// n_clients > n_chunks, whose idle clients get only `EXIT`), gas phase and an orthorhombic cell:
/// exact chunk ranges per client (two calls each), and results bitwise equal to one unbatched
/// i-PI client.
#[test]
fn chunk_partition_grid() {
    let cell = Cell::new([9.0, 10.0, 11.0]).unwrap();
    for p in [1usize, 2, 5, 8] {
        let q = coded_positions(p, 3);
        let cell_for = |c: Option<usize>| {
            if c.is_some_and(|c| c % 2 == 0) {
                Some(cell)
            } else {
                None
            }
        };
        for c in [None, Some(1usize), Some(2), Some(3), Some(10)] {
            let cl = cell_for(c);
            let reference = ipi_reference(&q, cl.as_ref());
            for n_clients in 1..=3 {
                let what = format!("P = {p}, c = {c:?}, {n_clients} clients");
                let (_d, path) = common::mock::unix_endpoint();
                let ep = Endpoint::Unix(path);
                let mocks = spawn_batch_clients(
                    ep.clone(),
                    (0..n_clients)
                        .map(|_| BatchSpec::new(toy_batch_model()))
                        .collect(),
                );
                let mut pot = batch_server(&ep, 3, n_clients, c, PATIENT);
                let a = pot.evaluate(&q, cl.as_ref(), None).unwrap();
                let b = pot.evaluate(&q, cl.as_ref(), None).unwrap();
                drop(pot);
                let logs = mocks.join().unwrap();
                check_assignment(&logs, &q, c, 2, &what);
                same(&reference, &a, &what);
                same(&reference, &b, &format!("{what}, second call"));
            }
        }
    }
}

/// The hand enumeration itself (guards the checker): P = 8, c = 3 → (0, 3), (3, 3), (6, 2);
/// c ≥ P → one chunk; c = 1 → P chunks of one bead.
#[test]
fn chunk_enumeration_by_hand() {
    assert_eq!(chunks(8, Some(3)), vec![(0, 3), (3, 3), (6, 2)]);
    assert_eq!(chunks(5, Some(10)), vec![(0, 5)]);
    assert_eq!(chunks(5, None), vec![(0, 5)]);
    assert_eq!(chunks(2, Some(1)), vec![(0, 1), (1, 1)]);
    assert_eq!(chunks(0, Some(2)), vec![]);
}

/// K-8, D-3: with randomised answer delays (0–4 ms per chunk, different seeds per client and per
/// repetition, TCP) the assignment is still chunk m → client m mod 3 in ascending m (not finish
/// order) and the results are bitwise those of one unbatched i-PI client. P = 8, c = 2 gives
/// four chunks, so client 0 serves chunks 0 and 3.
#[test]
fn random_delays_do_not_change_results() {
    let q = coded_positions(8, 4);
    let cell = Cell::new([9.0, 10.0, 11.0]).unwrap();
    let reference = ipi_reference(&q, Some(&cell));
    for rep in 0..4u64 {
        let ep = Endpoint::Tcp(format!("127.0.0.1:{}", common::mock::free_port()));
        let specs = (0..3)
            .map(|k| {
                let mut s = BatchSpec::new(toy_batch_model());
                s.max_delay_us = 4000;
                s.seed = 31 * rep + k as u64 + 7;
                s
            })
            .collect();
        let mocks = spawn_batch_clients(ep.clone(), specs);
        let mut pot = batch_server(&ep, 4, 3, Some(2), PATIENT);
        let a = pot.evaluate(&q, Some(&cell), None).unwrap();
        let b = pot.evaluate(&q, Some(&cell), None).unwrap();
        drop(pot);
        let logs = mocks.join().unwrap();
        check_assignment(&logs, &q, Some(2), 2, &format!("delays, repetition {rep}"));
        same(&reference, &a, &format!("delays, repetition {rep}"));
        same(
            &reference,
            &b,
            &format!("delays, repetition {rep}, second call"),
        );
    }
}

/// K-8: when the first client is slow, chunk dispatch still follows m mod n_clients: client 0
/// (250 ms per chunk) gets chunks 0 and 2, client 1 (instant) only chunk 1, with P = 6, c = 2.
#[test]
fn slow_client_keeps_its_chunks() {
    let q = coded_positions(6, 2);
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let m = hand_batch_model();
    let slow: BatchModel = Arc::new(move |r: &BatchRequest| {
        std::thread::sleep(Duration::from_millis(250));
        m(r)
    });
    let mocks = spawn_batch_clients(
        ep.clone(),
        vec![BatchSpec::new(slow), BatchSpec::new(hand_batch_model())],
    );
    let mut pot = batch_server(&ep, 2, 2, Some(2), PATIENT);
    pot.evaluate(&q, None, None).unwrap();
    drop(pot);
    let logs = mocks.join().unwrap();
    check_assignment(&logs, &q, Some(2), 1, "slow client 0");
}

/// K-8 (clients run concurrently): four clients that take 250 ms per chunk, P = 8, c = 2 (one
/// chunk each): an evaluation takes about 250 ms in parallel and 1 s in series; it must finish
/// within 750 ms, on the second call too (persistent workers).
#[test]
fn clients_run_concurrently() {
    let q = coded_positions(8, 2);
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let slow = || {
        let m = hand_batch_model();
        Arc::new(move |r: &BatchRequest| {
            std::thread::sleep(Duration::from_millis(250));
            m(r)
        }) as BatchModel
    };
    let mocks = spawn_batch_clients(ep.clone(), (0..4).map(|_| BatchSpec::new(slow())).collect());
    let mut pot = batch_server(&ep, 2, 4, Some(2), PATIENT);
    for call in 0..2 {
        let t0 = Instant::now();
        pot.evaluate(&q, None, None).unwrap();
        let dt = t0.elapsed();
        assert!(
            dt < Duration::from_millis(750),
            "K-8: call {call}: four 250 ms chunks on four clients took {dt:?}"
        );
    }
    drop(pot);
    mocks.join().unwrap();
}
