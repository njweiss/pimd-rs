//! Persistent socket workers and the `n_clients == 0` guard (MILESTONE_13 "M13a: Required tests"
//! 1; decision 5; "Clarifications (M13a): Persistent workers"; SPEC K-1, K-4, K-5, K-6). The M5
//! tests (`protocol.rs`, `bead_assignment.rs`, `errors.rs`) cover the i-PI behaviour and stay
//! unchanged; this file adds what the persistent-worker rewrite can break: many calls on the same
//! workers, idle workers (n_clients > P) still receiving `EXIT`, dropping after a failed client,
//! and the eager `n_clients == 0` rejection. The mock is the M5 i-PI client (`common/mock.rs`).

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::mock::{
    Action, Endpoint, Model, Request, Spec, free_port, spawn_clients, toy_model, unix_endpoint,
};
use common::{address, bead_of, bits, coded_positions, hand_model, hand_reply, server};
use pimd_core::Cell;
use pimd_potentials::{Potential, PotentialError};
use pimd_socket::SocketPotential;

/// Decision 5, K-1: `bind_and_accept` with `n_clients = 0` is
/// `InvalidParameter { what: "n_clients", value: 0.0 }`, returned before binding: no Unix socket
/// file appears and the call does not wait for the (long) accept timeout. Same for TCP.
#[test]
fn zero_clients_rejected_before_binding() {
    let (_d, path) = unix_endpoint();
    let ep = Endpoint::Unix(path.clone());
    let t0 = Instant::now();
    let r = SocketPotential::bind_and_accept(&address(&ep), 3, 0, Duration::from_secs(30));
    let dt = t0.elapsed();
    assert_eq!(
        r.err(),
        Some(PotentialError::InvalidParameter {
            what: "n_clients",
            value: 0.0
        }),
        "decision 5: n_clients = 0"
    );
    assert!(!path.exists(), "decision 5: no Unix socket file is created");
    assert!(dt < Duration::from_secs(5), "eager check took {dt:?}");

    let tcp = Endpoint::Tcp(format!("127.0.0.1:{}", free_port()));
    let r = SocketPotential::bind_and_accept(&address(&tcp), 3, 0, Duration::from_secs(30));
    assert_eq!(
        r.err(),
        Some(PotentialError::InvalidParameter {
            what: "n_clients",
            value: 0.0
        }),
        "decision 5: n_clients = 0 over TCP"
    );
}

/// Decision 5: the guard comes before binding, so an address that cannot be bound still reports
/// `InvalidParameter` (not `Backend`) when `n_clients = 0`.
#[test]
fn zero_clients_checked_before_bind_errors() {
    let ep = Endpoint::Unix("/nonexistent-dir-pimd-rs-m13/x.sock".into());
    let r = SocketPotential::bind_and_accept(&address(&ep), 3, 0, Duration::from_millis(300));
    assert_eq!(
        r.err(),
        Some(PotentialError::InvalidParameter {
            what: "n_clients",
            value: 0.0
        })
    );
}

/// K-4, D-3 (persistent workers): 40 consecutive calls on the same three workers, at changing
/// positions, give per call the bitwise values of `hand_reply` for each bead (computed here), each
/// client sees its beads j ≡ k (mod 3) in ascending order call after call, and all get `EXIT`.
#[test]
fn many_calls_on_persistent_workers() {
    let (_d, path) = unix_endpoint();
    let ep = Endpoint::Unix(path);
    let mocks = spawn_clients(
        ep.clone(),
        (0..3).map(|_| Spec::new(hand_model())).collect(),
    );
    let mut pot = server(&ep, 2, 3);
    let base = coded_positions(5, 2);
    let mut sent = Vec::new();
    for call in 0..40 {
        let mut q = base.clone();
        for x in q.as_mut_slice() {
            *x += 0.01 * call as f64;
        }
        let ev = pot.evaluate(&q, None, None).unwrap();
        for j in 0..5 {
            let want = hand_reply(&common::row(&q, j));
            assert_eq!(
                ev.energies[j].to_bits(),
                want.energy.to_bits(),
                "call {call}"
            );
            assert_eq!(
                bits(&common::row(&ev.forces, j)),
                bits(&want.forces),
                "call {call}, bead {j}"
            );
        }
        assert_eq!(ev.virial, None, "K-6: P > 1");
        sent.push(q);
    }
    drop(pot);
    let logs = mocks.join().unwrap();
    for (k, log) in logs.iter().enumerate() {
        assert!(
            log.violations.is_empty(),
            "client {k}: {:?}",
            log.violations
        );
        assert!(log.got_exit(), "client {k}: no EXIT");
        let reqs = log.requests();
        let mine: Vec<usize> = (0..5).filter(|j| j % 3 == k).collect();
        assert_eq!(reqs.len(), 40 * mine.len(), "client {k}: request count");
        for (idx, r) in reqs.iter().enumerate() {
            let call = idx / mine.len();
            assert_eq!(
                bead_of(&sent[call], &r.positions),
                mine[idx % mine.len()],
                "K-4: client {k}, request {idx}"
            );
        }
    }
}

/// K-6 (persistent workers): with more clients than beads (P = 1 and P = 2, four clients) the
/// idle clients never get `POSDATA`, and every client, idle or not, gets `EXIT` on drop, after
/// several calls; the socket file is removed. The virial is `Some` at P = 1 (K-6).
#[test]
fn idle_clients_get_exit() {
    for p in [1usize, 2] {
        let (_d, path) = unix_endpoint();
        let ep = Endpoint::Unix(path.clone());
        let mocks = spawn_clients(
            ep.clone(),
            (0..4).map(|_| Spec::new(hand_model())).collect(),
        );
        let mut pot = server(&ep, 3, 4);
        let q = coded_positions(p, 3);
        for _ in 0..3 {
            let ev = pot.evaluate(&q, None, None).unwrap();
            assert_eq!(ev.virial.is_some(), p == 1, "K-6 at P = {p}");
        }
        drop(pot);
        let logs = mocks.join().unwrap();
        for (k, l) in logs.iter().enumerate() {
            assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
            assert!(l.got_exit(), "P = {p}: client {k} got no EXIT");
            let want = if k < p { 3 } else { 0 };
            assert_eq!(l.requests().len(), want, "P = {p}: client {k} requests");
        }
        assert!(!path.exists(), "socket file left behind");
    }
}

/// K-5, K-6 (persistent workers): after one client fails (it hangs up mid-message), the call is
/// `Backend`; dropping the potential then returns promptly (no worker blocks the join), the
/// healthy client still gets `EXIT`, and the socket file is removed.
#[test]
fn drop_after_failed_client_is_prompt() {
    let (_d, path) = unix_endpoint();
    let ep = Endpoint::Unix(path.clone());
    let q = coded_positions(2, 2);
    let qq = q.clone();
    let bad: Model = Arc::new(move |r: &Request| {
        if bead_of(&qq, &r.positions) == 1 {
            Action::Disconnect(-1.0)
        } else {
            Action::Reply(hand_reply(&r.positions))
        }
    });
    let mocks = spawn_clients(ep.clone(), vec![Spec::new(hand_model()), Spec::new(bad)]);
    let mut pot = server(&ep, 2, 2);
    let r = pot.evaluate(&q, None, None);
    assert!(matches!(r, Err(PotentialError::Backend(_))), "{r:?}");
    let t0 = Instant::now();
    drop(pot);
    let dt = t0.elapsed();
    assert!(dt < Duration::from_secs(5), "drop took {dt:?}");
    let logs = mocks.join().unwrap();
    assert!(logs[0].got_exit(), "healthy client 0 got no EXIT");
    assert!(!path.exists(), "socket file left behind");
}

/// K-4, D-3 (persistent workers): repeated calls alternating between the gas phase and a cell,
/// and between P = 3 and P = 6, over TCP with two clients, equal a fresh single-client server's
/// results bitwise (the workers keep no per-call state).
#[test]
fn alternating_shapes_on_same_workers() {
    let cell = Cell::new([9.0, 10.0, 11.0]).unwrap();
    let cases = [
        (3usize, None),
        (6, Some(cell)),
        (3, Some(cell)),
        (6, None),
        (3, None),
    ];
    let reference: Vec<_> = cases
        .iter()
        .map(|(p, c)| {
            let (_d, path) = unix_endpoint();
            let ep = Endpoint::Unix(path);
            let mocks = spawn_clients(ep.clone(), vec![Spec::new(toy_model())]);
            let mut pot = server(&ep, 4, 1);
            let ev = pot
                .evaluate(&coded_positions(*p, 4), c.as_ref(), None)
                .unwrap();
            drop(pot);
            mocks.join().unwrap();
            ev
        })
        .collect();
    let ep = Endpoint::Tcp(format!("127.0.0.1:{}", free_port()));
    let mocks = spawn_clients(ep.clone(), (0..2).map(|_| Spec::new(toy_model())).collect());
    let mut pot = server(&ep, 4, 2);
    for ((p, c), want) in cases.iter().zip(&reference) {
        let ev = pot
            .evaluate(&coded_positions(*p, 4), c.as_ref(), None)
            .unwrap();
        assert_eq!(bits(&ev.energies), bits(&want.energies), "P = {p}");
        assert_eq!(
            bits(ev.forces.as_slice()),
            bits(want.forces.as_slice()),
            "P = {p}"
        );
    }
    drop(pot);
    for (k, l) in mocks.join().unwrap().iter().enumerate() {
        assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
        assert!(l.got_exit(), "client {k}: no EXIT");
    }
}
