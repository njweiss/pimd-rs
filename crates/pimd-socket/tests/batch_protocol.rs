//! Batched wire protocol (MILESTONE_13 "M13a: Required tests" 2; SPEC K-8, K-2, K-3, K-6, P-1).
//! A mock batched client written in the test from K-8 (`batch_common/batch_mock.rs`) records the
//! exact bytes the server sends and answers with hand-made per-bead energies, forces and virials
//! (`common::hand_reply`, M5); the `Evaluation` must equal them bitwise, stored by bead index.
//! Expected `BATCHPOS` payloads are assembled here byte by byte from K-8/K-3: h = diag(L)
//! row-major, h⁻¹ = diag(1/L) (all zeros in the gas phase), int32 b, int32 N, b·N·3 float64
//! positions bead-major, little-endian.

mod batch_common;
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use batch_common::batch_mock::{
    BatchAction, BatchModel, BatchRequest, BatchSpec, Endpoint, Event, NeedInit, batchready,
    spawn_batch_clients,
};
use batch_common::{PATIENT, backend, batch_server, chunks, hand_batch_model, hand_batch_reply};
use common::{bead_of, bits, coded_positions, hand_reply, row};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, Potential};
use pimd_socket::SocketPotential;

/// The `BATCHPOS` payload of K-8/K-3 for beads `first .. first + b` of `q`, built by hand.
fn expected_payload(cell: Option<[f64; 3]>, q: &Beads, first: usize, b: usize) -> Vec<u8> {
    let mut h = [0.0f64; 9];
    let mut hi = [0.0f64; 9];
    if let Some(l) = cell {
        for d in 0..3 {
            h[4 * d] = l[d];
            hi[4 * d] = 1.0 / l[d];
        }
    }
    let mut w = Vec::new();
    for v in h.iter().chain(&hi) {
        w.extend_from_slice(&v.to_le_bytes());
    }
    w.extend_from_slice(&(b as i32).to_le_bytes());
    w.extend_from_slice(&(q.n_atoms() as i32).to_le_bytes());
    for j in first..first + b {
        for v in row(q, j) {
            w.extend_from_slice(&v.to_le_bytes());
        }
    }
    w
}

/// Checks `ev` against `hand_reply` of every bead of `q` bitwise; the virial is `Some(W_0)` (as
/// a row-major 3×3) for P = 1 and `None` for P > 1 (K-6).
fn check_hand_values(ev: &Evaluation, q: &Beads, what: &str) {
    let p = q.n_beads();
    assert_eq!(ev.energies.len(), p, "{what}: energies");
    assert_eq!(
        (ev.forces.n_beads(), ev.forces.n_atoms()),
        (p, q.n_atoms()),
        "{what}: forces shape"
    );
    for j in 0..p {
        let want = hand_reply(&row(q, j));
        assert_eq!(
            ev.energies[j].to_bits(),
            want.energy.to_bits(),
            "{what}: energy of bead {j}"
        );
        assert_eq!(
            bits(&row(&ev.forces, j)),
            bits(&want.forces),
            "{what}: forces of bead {j} (bead-major, stored by bead index)"
        );
    }
    if p == 1 {
        let w = hand_reply(&row(q, 0)).virial;
        assert_eq!(
            ev.virial,
            Some([[w[0], w[1], w[2]], [w[3], w[4], w[5]], [w[6], w[7], w[8]]]),
            "{what}: K-6 virial at P = 1"
        );
    } else {
        assert_eq!(ev.virial, None, "{what}: K-6 virial at P > 1");
    }
}

/// K-8 framing order: every `BATCHPOS` comes right after a `STATUS` and is followed by
/// `GETBATCH` (the mock answered that `STATUS` with `READY`).
fn check_framing(events: &[Event], what: &str) {
    for (i, e) in events.iter().enumerate() {
        if matches!(e, Event::BatchPos(_)) {
            assert!(
                i > 0 && matches!(events[i - 1], Event::Status),
                "{what}: BATCHPOS not preceded by STATUS"
            );
            assert!(
                matches!(events.get(i + 1), Some(Event::GetBatch)),
                "{what}: BATCHPOS not followed by GETBATCH"
            );
        }
    }
}

/// K-8, K-3, K-6: periodic non-cubic cell (10, 12.5, 17 bohr), P = 5, c = 2, one client, Unix
/// socket, two calls at different positions. The client sees chunks (0, 2), (2, 2), (4, 1) in
/// that order each call, each payload byte-exact (h and h⁻¹ not swapped, b and N as int32,
/// bead-major positions); energies, forces equal the per-bead hand replies bitwise, stored by
/// bead index, virial `None` (P > 1). The replies carry a non-empty extra string, so the second
/// call also checks that the stream stays in sync.
#[test]
fn batchpos_bytes_and_values_periodic_unix() {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let model: BatchModel = Arc::new(|r: &BatchRequest| {
        let mut rep = hand_batch_reply(r);
        rep.extra = br#"{"note": "extra strings are read and ignored"}"#.to_vec();
        BatchAction::Reply(rep)
    });
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(model)]);
    let l = [10.0, 12.5, 17.0];
    let cell = Cell::new(l).unwrap();
    let mut pot = batch_server(&ep, 3, 1, Some(2), PATIENT);
    let q1 = coded_positions(5, 3);
    let mut q2 = coded_positions(5, 3);
    for x in q2.as_mut_slice() {
        *x = -0.5 * *x + 0.125;
    }
    for q in [&q1, &q2] {
        let ev = pot.evaluate(q, Some(&cell), None).unwrap();
        check_hand_values(&ev, q, "periodic, c = 2");
    }
    drop(pot);
    let logs = mocks.join().unwrap();
    let log = &logs[0];
    assert!(log.violations.is_empty(), "{:?}", log.violations);
    assert!(log.got_exit(), "K-6: EXIT on drop");
    check_framing(&log.events, "periodic");
    let reqs = log.requests();
    let want = chunks(5, Some(2));
    assert_eq!(want, vec![(0, 2), (2, 2), (4, 1)]);
    assert_eq!(reqs.len(), 2 * want.len(), "BATCHPOS count over two calls");
    for (idx, r) in reqs.iter().enumerate() {
        let q = if idx < want.len() { &q1 } else { &q2 };
        let (first, b) = want[idx % want.len()];
        assert_eq!(
            r.payload,
            expected_payload(Some(l), q, first, b),
            "K-8: BATCHPOS payload of chunk ({first}, {b})"
        );
        assert_eq!(r.cell, [10.0, 0.0, 0.0, 0.0, 12.5, 0.0, 0.0, 0.0, 17.0]);
        assert_eq!(
            r.inv,
            [0.1, 0.0, 0.0, 0.0, 1.0 / 12.5, 0.0, 0.0, 0.0, 1.0 / 17.0]
        );
    }
}

/// K-8, K-3, K-6: gas phase over TCP, P = 1 (default c = P): h and h⁻¹ are all zeros, one
/// `BATCHPOS` with b = 1, and the virial is the client's W_0 (`Some`, row-major).
#[test]
fn gas_phase_tcp_single_bead_virial() {
    let ep = Endpoint::Tcp(format!("127.0.0.1:{}", common::mock::free_port()));
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(hand_batch_model())]);
    let mut pot = batch_server(&ep, 4, 1, None, PATIENT);
    let q = coded_positions(1, 4);
    let ev = pot.evaluate(&q, None, None).unwrap();
    check_hand_values(&ev, &q, "gas phase, P = 1");
    drop(pot);
    let logs = mocks.join().unwrap();
    let log = &logs[0];
    assert!(log.violations.is_empty(), "{:?}", log.violations);
    assert!(log.got_exit(), "K-6: EXIT on drop");
    check_framing(&log.events, "gas phase");
    let reqs = log.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].payload, expected_payload(None, &q, 0, 1));
    assert!(
        reqs[0]
            .cell
            .iter()
            .chain(&reqs[0].inv)
            .all(|v| v.to_bits() == 0),
        "K-3: gas phase sends zero h and h⁻¹"
    );
}

/// K-6, K-8: the virial is `None` for every P > 1, even when each chunk holds a single bead
/// (P = 3, c = 1) or all beads (P = 2, c = None); `Some` at P = 1 with c = 1 and c = 10.
#[test]
fn virial_only_at_p1() {
    for (p, c) in [
        (3usize, Some(1usize)),
        (2, None),
        (1, Some(1)),
        (1, Some(10)),
    ] {
        let (_d, path) = common::mock::unix_endpoint();
        let ep = Endpoint::Unix(path);
        let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(hand_batch_model())]);
        let mut pot = batch_server(&ep, 2, 1, c, PATIENT);
        let q = coded_positions(p, 2);
        let ev = pot.evaluate(&q, None, None).unwrap();
        check_hand_values(&ev, &q, &format!("P = {p}, c = {c:?}"));
        drop(pot);
        mocks.join().unwrap();
    }
}

/// K-8 handshake (as K-4): a client answering `NEEDINIT` (before its first chunk, or before every
/// chunk) is sent `INIT` with the first bead index of the chunk it is about to receive (not the
/// chunk index) and an empty string. P = 5, c = 2, two clients: client 0 gets chunks 0 and 2
/// (first beads 0 and 4), client 1 chunk 1 (first bead 2). Results are unchanged.
#[test]
fn needinit_answered_with_first_bead() {
    let q = coded_positions(5, 2);
    for mode in [NeedInit::Once, NeedInit::Always] {
        let (_d, path) = common::mock::unix_endpoint();
        let ep = Endpoint::Unix(path);
        let specs = (0..2)
            .map(|_| {
                let mut s = BatchSpec::new(hand_batch_model());
                s.needinit = mode;
                s
            })
            .collect();
        let mocks = spawn_batch_clients(ep.clone(), specs);
        let mut pot = batch_server(&ep, 2, 2, Some(2), PATIENT);
        let ev = pot.evaluate(&q, None, None).unwrap();
        check_hand_values(&ev, &q, &format!("{mode:?}"));
        drop(pot);
        let logs = mocks.join().unwrap();
        for (k, log) in logs.iter().enumerate() {
            assert!(
                log.violations.is_empty(),
                "client {k}: {:?}",
                log.violations
            );
            let mut inits = Vec::new();
            for (idx, e) in log.events.iter().enumerate() {
                if let Event::Init { bead, text } = e {
                    assert!(text.is_empty(), "K-8: INIT string must be empty");
                    let first = log.events[idx..]
                        .iter()
                        .find_map(|x| match x {
                            Event::BatchPos(r) => Some(bead_of(&q, r.bead(0))),
                            _ => None,
                        })
                        .expect("INIT not followed by BATCHPOS");
                    assert_eq!(
                        *bead as usize, first,
                        "K-8: client {k}: INIT bead index vs the chunk's first bead"
                    );
                    inits.push(*bead);
                }
            }
            let want: Vec<i32> = match (mode, k) {
                (NeedInit::Once, 0) => vec![0],
                (NeedInit::Once, _) => vec![2],
                (NeedInit::Always, 0) => vec![0, 4],
                (NeedInit::Always, _) => vec![2],
                (NeedInit::Never, _) => unreachable!(),
            };
            assert_eq!(inits, want, "{mode:?}: client {k} INIT beads");
        }
    }
}

/// K-8, Q21: the extra string is read and discarded: a 2 MiB extra string keeps the stream in
/// sync (a second call succeeds with the right values); an announced length of `i32::MAX` with a
/// few bytes and then a closed connection is `Backend` promptly (no wait for 2 GiB, no panic).
#[test]
fn extra_string_discarded() {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let big: BatchModel = Arc::new(|r: &BatchRequest| {
        let mut rep = hand_batch_reply(r);
        rep.extra = vec![b'x'; 2 << 20];
        BatchAction::Reply(rep)
    });
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(big)]);
    let mut pot = batch_server(&ep, 3, 1, None, PATIENT);
    let q = coded_positions(2, 3);
    for call in 0..2 {
        let ev = pot.evaluate(&q, None, None).unwrap();
        check_hand_values(&ev, &q, &format!("2 MiB extra, call {call}"));
    }
    drop(pot);
    assert!(mocks.join().unwrap()[0].violations.is_empty());

    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let liar: BatchModel = Arc::new(|r: &BatchRequest| {
        let mut w = batchready(&hand_batch_reply(r), r.n_beads, r.n_atoms);
        let n = w.len();
        // Replace the trailing extra length (0) by i32::MAX and send a few bytes of it.
        w[n - 4..].copy_from_slice(&i32::MAX.to_le_bytes());
        w.extend_from_slice(b"only sixteen b..");
        BatchAction::RawThenClose(w)
    });
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(liar)]);
    let mut pot = batch_server(&ep, 3, 1, None, Duration::from_secs(10));
    let t0 = Instant::now();
    let r = pot.evaluate(&q, None, None);
    let dt = t0.elapsed();
    backend(r, "extra length i32::MAX then EOF");
    assert!(dt < Duration::from_secs(5), "took {dt:?}");
    drop(pot);
    mocks.join().unwrap();
}

/// K-6, K-8: dropping a batched server sends `EXIT` to every client, including idle ones
/// (three clients, P = 2 with c = None is a single chunk; also without any evaluation), and
/// removes the Unix socket file.
#[test]
fn exit_to_all_clients_on_drop() {
    for evaluate in [true, false] {
        let (_d, path) = common::mock::unix_endpoint();
        let ep = Endpoint::Unix(path.clone());
        let mocks = spawn_batch_clients(
            ep.clone(),
            (0..3).map(|_| BatchSpec::new(hand_batch_model())).collect(),
        );
        let mut pot = batch_server(&ep, 2, 3, None, PATIENT);
        assert!(path.exists(), "socket file exists while serving");
        if evaluate {
            pot.evaluate(&coded_positions(2, 2), None, None).unwrap();
        }
        drop(pot);
        let logs = mocks.join().unwrap();
        for (k, l) in logs.iter().enumerate() {
            assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
            assert!(l.got_exit(), "client {k}: no EXIT (evaluate = {evaluate})");
            let want = usize::from(evaluate && k == 0);
            assert_eq!(l.requests().len(), want, "client {k}: BATCHPOS count");
        }
        assert!(!path.exists(), "socket file left behind");
    }
}

/// MILESTONE_13 "Clarifications (M13a): Chunking edge cases": positions with P = 0 give empty
/// energies and forces and `virial: None` without contacting any client (no `STATUS`, no
/// `BATCHPOS`); a normal call afterwards works.
#[test]
fn zero_beads_contact_no_client() {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let mocks = spawn_batch_clients(
        ep.clone(),
        (0..2).map(|_| BatchSpec::new(hand_batch_model())).collect(),
    );
    let mut pot = batch_server(&ep, 3, 2, Some(2), PATIENT);
    let ev = pot.evaluate(&Beads::zeros(0, 3), None, None).unwrap();
    assert!(ev.energies.is_empty(), "P = 0: energies");
    assert_eq!(ev.forces.n_beads(), 0, "P = 0: forces");
    assert!(ev.forces.as_slice().is_empty(), "P = 0: forces");
    assert_eq!(ev.virial, None, "P = 0: virial");
    let q = coded_positions(3, 3);
    let ev = pot.evaluate(&q, None, None).unwrap();
    check_hand_values(&ev, &q, "after P = 0");
    drop(pot);
    let logs = mocks.join().unwrap();
    // Chunks (0, 2) → client 0, (2, 1) → client 1: one STATUS each, for the second call only.
    for (k, l) in logs.iter().enumerate() {
        assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
        assert_eq!(l.requests().len(), 1, "client {k}: BATCHPOS count");
        let first_pos = l
            .events
            .iter()
            .position(|e| matches!(e, Event::BatchPos(_)))
            .unwrap();
        let before = l.events[..first_pos]
            .iter()
            .filter(|e| matches!(e, Event::Status))
            .count();
        assert!(before >= 1, "client {k}: STATUS before BATCHPOS");
        let r = &l.requests()[0];
        assert_eq!(
            bead_of(&q, r.bead(0)),
            [0, 2][k],
            "client {k}: the P = 0 call must not have been sent"
        );
    }
}

/// K-8 API: `beads_per_batch()` is the configured chunk size (`Some(c)` as given, also c > P),
/// `None` for an unchunked batched server and for an i-PI server.
#[test]
fn beads_per_batch_accessor() {
    for c in [None, Some(1usize), Some(3), Some(10)] {
        let (_d, path) = common::mock::unix_endpoint();
        let ep = Endpoint::Unix(path);
        let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(hand_batch_model())]);
        let pot = batch_server(&ep, 2, 1, c, PATIENT);
        assert_eq!(pot.beads_per_batch(), c);
        drop(pot);
        mocks.join().unwrap();
    }
    let (_d, path) = common::mock::unix_endpoint();
    let ep = common::mock::Endpoint::Unix(path.clone());
    let mocks =
        common::mock::spawn_clients(ep, vec![common::mock::Spec::new(common::hand_model())]);
    let pot =
        SocketPotential::bind_and_accept(&pimd_socket::Address::Unix(path), 2, 1, PATIENT).unwrap();
    assert_eq!(pot.beads_per_batch(), None, "i-PI mode");
    drop(pot);
    mocks.join().unwrap();
}
