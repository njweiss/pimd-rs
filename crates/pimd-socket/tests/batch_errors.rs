//! Errors of the batched protocol (MILESTONE_13 "M13a: Required tests" 4; "Clarifications (M13a):
//! Finite-value error ordering"; SPEC K-8, K-5, P-1, P-4). Each fault comes from the K-8 mock
//! answering with bytes built here by hand. Framing and I/O errors (wrong b or N, negative extra
//! length, unexpected header, EOF, timeout) name the chunk's first bead; a non-finite value names
//! `first + local_b` for the lowest bad bead of the chunk, checking bead by bead (energy, forces,
//! virial of bead local_b); across clients the lowest failing bead wins.
//!
//! Assumption (report): as in the M5 `errors.rs`, the `Backend` message names the failing bead as
//! `bead <j>`; here no other `bead <n>` may appear in it.

mod batch_common;
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use batch_common::batch_mock::{
    BatchAction, BatchModel, BatchReply, BatchRequest, BatchSpec, Endpoint, batchready, hdr,
    spawn_batch_clients,
};
use batch_common::{
    PATIENT, address, backend, batch_server, hand_batch_model, hand_batch_reply, names_bead,
};
use common::{bead_of, coded_positions};
use pimd_core::Beads;
use pimd_potentials::{Potential, PotentialError};
use pimd_socket::SocketPotential;

/// A model that answers with the hand replies, except for the chunk whose first bead (in `q`) is
/// `first`, where `fault` turns the well-formed reply into the action taken.
fn faulty(
    q: &Beads,
    first: usize,
    fault: impl Fn(&BatchRequest, BatchReply) -> BatchAction + Send + Sync + 'static,
) -> BatchModel {
    let q = q.clone();
    Arc::new(move |r: &BatchRequest| {
        let rep = hand_batch_reply(r);
        if bead_of(&q, r.bead(0)) == first {
            fault(r, rep)
        } else {
            BatchAction::Reply(rep)
        }
    })
}

/// Slows a model down by `ms` per chunk.
fn slow(m: BatchModel, ms: u64) -> BatchModel {
    Arc::new(move |r: &BatchRequest| {
        std::thread::sleep(Duration::from_millis(ms));
        m(r)
    })
}

/// Evaluates `q` (gas phase) with one mock per model, chunk size `c` and server timeout
/// `timeout`; returns the result and the elapsed time of the call.
fn evaluate_with(
    models: Vec<BatchModel>,
    q: &Beads,
    c: Option<usize>,
    timeout: Duration,
) -> (Result<(), PotentialError>, Duration) {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let n = models.len();
    let mocks = spawn_batch_clients(ep.clone(), models.into_iter().map(BatchSpec::new).collect());
    let mut pot = batch_server(&ep, q.n_atoms(), n, c, timeout);
    let t0 = Instant::now();
    let r = pot.evaluate(q, None, None).map(|_| ());
    let dt = t0.elapsed();
    drop(pot);
    mocks.join().unwrap();
    (r, dt)
}

const TEN: Duration = Duration::from_secs(10);

/// K-8 API: `with_batch_protocol(Some(0))` is `InvalidParameter { what: "beads per batch",
/// value: 0.0 }` (no divide-by-zero panic); the clients still get `EXIT` when it is dropped.
#[test]
fn zero_beads_per_batch_rejected() {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path.clone());
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(hand_batch_model())]);
    let pot = SocketPotential::bind_and_accept(&address(&ep), 2, 1, PATIENT).unwrap();
    let r = pot.with_batch_protocol(Some(0));
    assert_eq!(
        r.err(),
        Some(PotentialError::InvalidParameter {
            what: "beads per batch",
            value: 0.0
        })
    );
    let logs = mocks.join().unwrap();
    assert!(
        logs[0].got_exit(),
        "K-6: the consumed server still sends EXIT"
    );
    assert!(!path.exists(), "socket file left behind");
}

/// P-4, P-1: `subset = Some` is `Unsupported`; positions with N + 1 atoms are
/// `ShapeMismatch { expected: N, actual: N + 1 }`. Neither reaches the client, and a valid call
/// afterwards works.
#[test]
fn subset_and_shape_mismatch() {
    let (_d, path) = common::mock::unix_endpoint();
    let ep = Endpoint::Unix(path);
    let mocks = spawn_batch_clients(ep.clone(), vec![BatchSpec::new(hand_batch_model())]);
    let mut pot = batch_server(&ep, 3, 1, Some(2), PATIENT);
    let q = coded_positions(3, 3);
    assert_eq!(
        pot.evaluate(&q, None, Some(&[0, 1])).err(),
        Some(PotentialError::Unsupported)
    );
    assert_eq!(
        pot.evaluate(&coded_positions(3, 4), None, None).err(),
        Some(PotentialError::ShapeMismatch {
            expected: 3,
            actual: 4
        })
    );
    pot.evaluate(&q, None, None)
        .expect("valid call after rejected ones");
    drop(pot);
    let logs = mocks.join().unwrap();
    assert!(logs[0].violations.is_empty(), "{:?}", logs[0].violations);
    assert_eq!(
        logs[0].requests().len(),
        2,
        "rejected calls must not reach the client (one call = chunks (0, 2), (2, 1))"
    );
}

/// K-8: a returned bead count b ± 1 or atom count N ± 1 (with the matching number of values) in
/// chunk (2, 2) of P = 5, c = 2 is `Backend` naming bead 2 (the chunk's first bead).
#[test]
fn wrong_bead_or_atom_count() {
    let q = coded_positions(5, 3);
    for (db, dn) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
        let model = faulty(&q, 2, move |r, rep| {
            let b = (r.n_beads as i32 + db) as usize;
            let n = (r.n_atoms as i32 + dn) as usize;
            BatchAction::Raw(batchready(&rep, b, n))
        });
        let (r, _) = evaluate_with(vec![model], &q, Some(2), TEN);
        let m = backend(r, &format!("b {db:+}, N {dn:+}"));
        names_bead(&m, 2, &format!("b {db:+}, N {dn:+}"));
    }
}

/// K-8 error ordering: a non-finite energy, force or virial component in local bead 1 of chunk
/// (2, 2) (P = 5, c = 2) names bead 3 = first + local_b; in local bead 0 it names bead 2. The
/// virial is checked at P > 1 too. Bead 0 of chunk (4, 1) names bead 4.
#[test]
fn non_finite_names_first_plus_local() {
    let q = coded_positions(5, 3);
    type Poison = fn(&mut BatchReply, usize);
    let cases: [(&str, Poison); 4] = [
        ("NaN energy", |r, b| r.energies[b] = f64::NAN),
        ("inf energy", |r, b| r.energies[b] = f64::NEG_INFINITY),
        ("NaN force", |r, b| r.forces[9 * b + 7] = f64::NAN),
        ("inf virial", |r, b| r.virials[b][5] = f64::INFINITY),
    ];
    for (what, poison) in cases {
        for (first, local, want) in [(2usize, 1usize, 3usize), (2, 0, 2), (4, 0, 4)] {
            let model = faulty(&q, first, move |_, mut rep| {
                poison(&mut rep, local);
                BatchAction::Reply(rep)
            });
            let (r, _) = evaluate_with(vec![model], &q, Some(2), TEN);
            let label = format!("{what} in local bead {local} of chunk at {first}");
            let m = backend(r, &label);
            names_bead(&m, want, &label);
        }
    }
}

/// K-8 error ordering within a chunk: bead by bead in ascending local_b (energy, forces, virial
/// of bead local_b). P = 4, c = 4 (one chunk): a NaN force in bead 1 and a NaN energy in bead 2
/// name bead 1 (not the energies first); a NaN virial in bead 0 and a NaN energy in bead 3 name
/// bead 0.
#[test]
fn non_finite_lowest_bead_within_chunk() {
    let q = coded_positions(4, 2);
    let model = faulty(&q, 0, |_, mut rep| {
        rep.forces[6] = f64::NAN; // bead 1 (N = 2: 6 values per bead)
        rep.energies[2] = f64::NAN;
        BatchAction::Reply(rep)
    });
    let (r, _) = evaluate_with(vec![model], &q, Some(4), TEN);
    names_bead(&backend(r, "force 1, energy 2"), 1, "force 1, energy 2");

    let model = faulty(&q, 0, |_, mut rep| {
        rep.virials[0][0] = f64::NAN;
        rep.energies[3] = f64::INFINITY;
        BatchAction::Reply(rep)
    });
    let (r, _) = evaluate_with(vec![model], &q, None, TEN);
    names_bead(&backend(r, "virial 0, energy 3"), 0, "virial 0, energy 3");
}

/// K-8, K-5: an unexpected header in place of `BATCHREADY` (the K-2 `FORCEREADY`, `HAVEDATA`, a
/// near miss) in chunk (3, 3) of P = 6, c = 3 is `Backend` naming bead 3.
#[test]
fn unexpected_header() {
    let q = coded_positions(6, 2);
    for h in [hdr("FORCEREADY"), hdr("HAVEDATA"), hdr("BATCHREADX")] {
        let model = faulty(&q, 3, move |r, rep| {
            let mut w = batchready(&rep, r.n_beads, r.n_atoms);
            w[..12].copy_from_slice(&h);
            BatchAction::RawThenClose(w)
        });
        let (r, _) = evaluate_with(vec![model], &q, Some(3), TEN);
        let label = format!("{:?} instead of BATCHREADY", String::from_utf8_lossy(&h));
        names_bead(&backend(r, &label), 3, &label);
    }
}

/// K-8, K-5: a negative extra-string length in chunk (2, 2) is `Backend` naming bead 2.
#[test]
fn negative_extra_length() {
    let q = coded_positions(4, 2);
    let model = faulty(&q, 2, |r, rep| {
        let mut w = batchready(&rep, r.n_beads, r.n_atoms);
        let n = w.len();
        w[n - 4..].copy_from_slice(&(-5i32).to_le_bytes());
        BatchAction::RawThenClose(w)
    });
    let (r, _) = evaluate_with(vec![model], &q, Some(2), TEN);
    names_bead(
        &backend(r, "negative extra length"),
        2,
        "negative extra length",
    );
}

/// K-8, K-5: a client that closes the connection in the middle of `BATCHREADY` (after the
/// header, b, N and the first energy; or after all but the last virial value) of chunk (2, 2)
/// of P = 5, c = 2 is `Backend` naming bead 2, promptly (not a hang).
#[test]
fn eof_mid_reply() {
    let q = coded_positions(5, 2);
    for cut in [12 + 8 + 8, usize::MAX] {
        let model = faulty(&q, 2, move |r, rep| {
            let mut w = batchready(&rep, r.n_beads, r.n_atoms);
            // usize::MAX: drop the extra length and the last virial value (4 + 8 bytes).
            let keep = if cut == usize::MAX { w.len() - 12 } else { cut };
            w.truncate(keep);
            BatchAction::RawThenClose(w)
        });
        let (r, dt) = evaluate_with(vec![model], &q, Some(2), TEN);
        names_bead(&backend(r, "EOF mid-reply"), 2, "EOF mid-reply");
        assert!(dt < Duration::from_secs(5), "took {dt:?}");
    }
}

/// K-8, K-5: a client that stops answering after `BATCHPOS` of chunk (2, 2) for 3 s is
/// `Backend` naming bead 2 after about the 0.4 s timeout.
#[test]
fn stalled_client_times_out() {
    let q = coded_positions(4, 2);
    let model = faulty(&q, 2, |_, _| BatchAction::Hang(Duration::from_secs(3)));
    let (r, dt) = evaluate_with(vec![model], &q, Some(2), Duration::from_millis(400));
    names_bead(&backend(r, "stalled client"), 2, "stalled client");
    assert!(
        dt < Duration::from_millis(2500),
        "timeout not applied: evaluate took {dt:?}"
    );
}

/// K-8, K-5 across clients: P = 6, c = 2, two clients (client 0: chunks at 0 and 4; client 1:
/// chunk at 2). The lowest failing bead wins whatever the finish order:
/// - client 0 fails at bead 5 (NaN energy, local 1 of chunk 4), slow client 1 at bead 3 (NaN
///   force, local 1 of chunk 2) → bead 3;
/// - slow client 0 fails at bead 1 (NaN energy, local 1 of chunk 0), client 1 at bead 2 (wrong
///   b) → bead 1;
/// - client 0 fails at bead 4 (wrong N), slow client 1 at bead 3 (inf virial) → bead 3.
#[test]
fn lowest_failing_bead_across_clients() {
    let q = coded_positions(6, 2);
    let nan_energy = |local: usize| {
        move |_: &BatchRequest, mut rep: BatchReply| {
            rep.energies[local] = f64::NAN;
            BatchAction::Reply(rep)
        }
    };
    let nan_force_1 = |_: &BatchRequest, mut rep: BatchReply| {
        rep.forces[6] = f64::NAN;
        BatchAction::Reply(rep)
    };
    let wrong_b = |r: &BatchRequest, rep: BatchReply| {
        BatchAction::Raw(batchready(&rep, r.n_beads + 1, r.n_atoms))
    };
    let wrong_n = |r: &BatchRequest, rep: BatchReply| {
        BatchAction::Raw(batchready(&rep, r.n_beads, r.n_atoms + 1))
    };
    let inf_virial_1 = |_: &BatchRequest, mut rep: BatchReply| {
        rep.virials[1][2] = f64::INFINITY;
        BatchAction::Reply(rep)
    };

    let (r, _) = evaluate_with(
        vec![
            faulty(&q, 4, nan_energy(1)),
            slow(faulty(&q, 2, nan_force_1), 150),
        ],
        &q,
        Some(2),
        TEN,
    );
    names_bead(&backend(r, "beads 5 and 3"), 3, "beads 5 and 3");

    let (r, _) = evaluate_with(
        vec![
            slow(faulty(&q, 0, nan_energy(1)), 150),
            faulty(&q, 2, wrong_b),
        ],
        &q,
        Some(2),
        TEN,
    );
    names_bead(&backend(r, "beads 1 and 2"), 1, "beads 1 and 2");

    let (r, _) = evaluate_with(
        vec![
            faulty(&q, 4, wrong_n),
            slow(faulty(&q, 2, inf_virial_1), 150),
        ],
        &q,
        Some(2),
        TEN,
    );
    names_bead(&backend(r, "beads 4 and 3"), 3, "beads 4 and 3");
}
