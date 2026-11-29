//! Errors of `mace_client.py --batch` (MILESTONE_13 "M13b: Required tests" 2, error routes; SPEC
//! K-7, K-8, K-5, K-3, C-2).
//!
//! K-7 / K-8: with `--batch` the error rules are those of single-bead mode: a non-diagonal cell,
//! r_max ≥ L_min/2, an atom count other than the config's and an element the model does not know
//! make the client exit non-zero (before connecting, or on that request); on the engine side a
//! closed connection or a client that never connects is `PotentialError::Backend` (K-5, K-8).
//!
//! Every case has a positive control in the same test (the same client serves a valid batch
//! before the bad one, or the same command with a known element serves one), so a client that
//! fails every request does not pass. Tiny model (e3nn, float64, CPU), test system 1 (19 atoms).
//! `SocketPotential` sends only h = diag(L) or zeros (K-3) and always its N, so the non-diagonal
//! cell and the atom count mismatch come from the raw K-8 server of
//! `crates/pimd-socket/tests/script_common/raw_server.rs` (written from K-8, `#[path]` include).
#![cfg(feature = "torch")]

mod mace_batch_common;
mod mace_client_common;
#[path = "../../pimd-socket/tests/script_common/raw_server.rs"]
mod raw_server;

use std::time::Duration;

use mace_batch_common::{BatchSession, spawn_batch, write_batch_config};
use mace_client_common::{
    ClientOpts, ClientProc, TIMEOUT, beads, cell, is_backend, lock, system1, tiny_model,
};
use pimd_core::units::BOHR_IN_ANGSTROM;
use pimd_core::{Beads, Cell};
use pimd_potentials::Potential;
use pimd_socket::{Address, SocketPotential};
use raw_server::{BatchReply, RawServer, diag_cell, skewed_cell};

/// The client exits non-zero within 60 s (after its connection closed or before connecting).
fn assert_exits_nonzero(c: &mut ClientProc, what: &str) {
    let st = c.wait_for(Duration::from_secs(60));
    assert!(
        st.is_some_and(|s| !s.success()),
        "{what}: the client must exit non-zero, got {st:?}; stderr:\n{}",
        c.stderr()
    );
}

/// The gas-phase control batch (b = 2, N atoms): `BATCHREADY` with b = 2, N and finite values.
fn assert_control(srv: &mut RawServer, c: &ClientProc, q: &Beads) {
    let (b, n) = (q.n_beads(), q.n_atoms());
    let r = srv.batch_request(&[0.0; 9], &[0.0; 9], b as i32, n as i32, q.as_slice());
    let BatchReply {
        b: rb,
        n: rn,
        energies,
        forces,
        ..
    } = r.unwrap_or_else(|e| {
        panic!(
            "control batch (gas phase) failed: {e}; stderr:\n{}",
            c.stderr()
        )
    });
    assert_eq!((rb, rn), (b, n), "control: (b, N)");
    assert!(
        energies.iter().chain(&forces).all(|x| x.is_finite()),
        "control: finite"
    );
}

/// A `--batch` client (defaults: e3nn, float64, CPU, tiny model) on a raw K-8 server in `dir`.
fn raw_client(symbols: &[&str], dir: &std::path::Path) -> (ClientProc, RawServer) {
    let sock = dir.join("k8.sock");
    let config = write_batch_config(dir, symbols, &sock, 1, Some(2));
    let mut c = spawn_batch(
        &ClientOpts::defaults(tiny_model()),
        &config,
        &sock,
        dir,
        "c",
    );
    let srv = RawServer::accept(&sock, &mut c.child, &c.log, TIMEOUT);
    (c, srv)
}

/// K-7, K-8, K-3, K-5: a `BATCHPOS` cell h with a non-zero off-diagonal element (h_xy = 0.5 bohr,
/// otherwise the test box; b = 2) makes the `--batch` client close the connection without
/// `BATCHREADY` and exit non-zero, after it served a gas-phase batch (control).
#[test]
fn batch_non_diagonal_cell_closes_the_connection() {
    let _g = lock();
    let s = system1();
    let dir = tempfile::tempdir().unwrap();
    let (mut c, mut srv) = raw_client(&s.symbols, dir.path());
    assert_control(&mut srv, &c, &beads(&s.cluster, 2, 0.1, 1));
    let (h, hinv) = skewed_cell(cell().lengths(), 0.5);
    let q = beads(&s.boxed, 2, 0.1, 2);
    let r = srv.batch_request(&h, &hinv, 2, s.symbols.len() as i32, q.as_slice());
    assert!(r.is_err(), "non-diagonal h must be refused, got {r:?}");
    eprintln!("non-diagonal h: {}", r.unwrap_err());
    drop(srv);
    assert_exits_nonzero(&mut c, "non-diagonal h");
}

/// K-7, K-8, K-5: a `BATCHPOS` with an atom count other than the config's (N − 1 = 18 of 19 atoms,
/// b = 2, the box cell) makes the `--batch` client close the connection without `BATCHREADY` and
/// exit non-zero, after it served a batch with N atoms (control).
#[test]
fn batch_atom_count_mismatch_closes_the_connection() {
    let _g = lock();
    let s = system1();
    let n = s.symbols.len();
    let dir = tempfile::tempdir().unwrap();
    let (mut c, mut srv) = raw_client(&s.symbols, dir.path());
    assert_control(&mut srv, &c, &beads(&s.cluster, 2, 0.1, 3));
    let full = beads(&s.boxed, 2, 0.1, 4);
    let mut short = Beads::zeros(2, n - 1);
    for j in 0..2 {
        for i in 0..n - 1 {
            short.set(j, i, full.get(j, i));
        }
    }
    let (h, hinv) = diag_cell(cell().lengths());
    let r = srv.batch_request(&h, &hinv, 2, (n - 1) as i32, short.as_slice());
    assert!(r.is_err(), "N − 1 atoms must be refused, got {r:?}");
    eprintln!("N - 1 atoms: {}", r.unwrap_err());
    drop(srv);
    assert_exits_nonzero(&mut c, "atom count");
}

/// K-7, K-8, K-5, C-2: with a cell, r_max < L_min/2 is required in `--batch` mode too. The box
/// L = (L₀, 23.5, 26.0) bohr with L₀ = fl(10 Å / BOHR_IN_ANGSTROM) has L_min/2 = r_max exactly
/// (premises as `mace_client_errors.rs`). It is refused: `evaluate` (P = 2, c = 2) returns
/// `Backend` and the client exits non-zero, after the same client served the gas phase (control).
#[test]
fn batch_cutoff_at_half_the_box_is_backend() {
    let _g = lock();
    let s = system1();
    let l0 = 10.0 / BOHR_IN_ANGSTROM;
    assert_eq!(l0 * BOHR_IN_ANGSTROM, 10.0, "premise: L0 is 10 Å exactly");
    assert_eq!(
        2.0 * (5.0 / BOHR_IN_ANGSTROM),
        l0,
        "premise: r_max = L0/2 in bohr"
    );
    let dir = tempfile::tempdir().unwrap();
    let mut sess = BatchSession::start(
        &ClientOpts::defaults(tiny_model()),
        &s.symbols,
        1,
        Some(2),
        dir.path(),
    );
    sess.eval(&beads(&s.cluster, 2, 0.1, 5), None);
    let small = Cell::new([l0, 23.5, 26.0]).unwrap();
    let r = sess
        .pot
        .evaluate(&beads(&s.boxed, 2, 0.1, 6), Some(&small), None);
    match &r {
        Err(e) if is_backend(e) => eprintln!("L_min/2 = r_max: {e:?}"),
        other => panic!("L_min/2 = r_max must be Backend, got {other:?}"),
    }
    let BatchSession { pot, mut clients } = sess;
    drop(pot);
    assert_exits_nonzero(&mut clients[0], "r_max >= L_min/2");
}

/// K-7, K-8, K-5: an element the model does not know (Si for the H C N O tiny model, atom 3 of
/// test system 1) makes the `--batch` client exit non-zero, either before connecting (the
/// engine's accept times out: `Backend`) or on the first batch (`Backend`, closed connection), as
/// `mace_client_errors.rs`. Control: the same command with C in place of Si connects and serves a
/// batch.
#[test]
fn batch_unknown_element_is_backend() {
    let _g = lock();
    let s = system1();
    let mut bad = s.symbols.clone();
    assert_eq!(bad[3], "C", "premise: atom 3 is the formaldehyde carbon");
    bad[3] = "Si";
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("k8.sock");
    let config = write_batch_config(dir.path(), &bad, &sock, 1, Some(2));
    let mut c = spawn_batch(
        &ClientOpts::defaults(tiny_model()),
        &config,
        &sock,
        dir.path(),
        "c",
    );
    let address = Address::Unix(sock.clone());
    match c.wait_for(Duration::from_secs(60)) {
        Some(st) => {
            assert!(!st.success(), "unknown element: exit status {st}");
            let r =
                SocketPotential::bind_and_accept(&address, bad.len(), 1, Duration::from_secs(2));
            match r {
                Err(e) if is_backend(&e) => eprintln!("exited before connecting ({st}): {e:?}"),
                Err(e) => panic!("expected Backend, got {e:?}"),
                Ok(_) => panic!("a client that exited cannot connect"),
            }
        }
        None => {
            let r = SocketPotential::bind_and_accept(&address, bad.len(), 1, TIMEOUT)
                .and_then(|p| p.with_batch_protocol(Some(2)));
            let mut pot = match r {
                Ok(p) => p,
                Err(e) => panic!("client neither exited nor connected: {e:?}"),
            };
            let r = pot.evaluate(&beads(&s.cluster, 2, 0.0, 0), None, None);
            match &r {
                Err(e) if is_backend(e) => eprintln!("refused on the batch: {e:?}"),
                other => panic!("unknown element must be Backend, got {other:?}"),
            }
            drop(pot);
            assert_exits_nonzero(&mut c, "unknown element");
        }
    }
    drop(c);
    let dir = tempfile::tempdir().unwrap();
    let mut ctl = BatchSession::start(
        &ClientOpts::defaults(tiny_model()),
        &s.symbols,
        1,
        Some(2),
        dir.path(),
    );
    ctl.eval(&beads(&s.cluster, 2, 0.0, 0), None);
    ctl.finish();
}
