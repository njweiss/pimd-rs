//! `serve_batch` of the standalone protocol module `crates/pimd-socket/scripts/ipi_protocol.py`
//! (MILESTONE_13 "M13b: Required tests" 1; SPEC K-8, K-2, K-4, K-6, K-7). Feature
//! `long-validation`; needs a Python with numpy (`script_common`: `PIMD_REF_PYTHON`, else the
//! pixi `ref` environment).
//!
//! The client `tests/clients/ipi_protocol_batch_toy.py` loads the module by path and serves, per
//! bead of each `BATCHPOS`, the toy model of the M5 mock client (`common::mock::toy_energy_forces`,
//! the same floating-point operations) with the virial W_m = (m + 1) x₀ − 0.5 m + h_m, so values
//! through the socket equal the in-process expectation bitwise. Expectations: SPEC K-8 (headers,
//! framing, chunks), the M12 module environment, `toy_energy_forces`, and the bytes of
//! `BATCHREADY` assembled here by hand. The model interface `compute_batch(pos [b, N, 3], h
//! [3, 3]) -> (energies [b], forces [b, N, 3], virials [b, 3, 3])` is QUESTIONS.md Q47.
#![cfg(feature = "long-validation")]

mod common;
mod script_common;

use std::ffi::OsString;
use std::io::Read;
use std::path::Path;

use common::coded_positions;
use common::mock::toy_energy_forces;
use pimd_core::{Beads, Cell};
use pimd_potentials::Potential;
use pimd_socket::{Address, SocketPotential};
use script_common::raw_server::{RawServer, diag_cell, f64_bytes, header};
use script_common::{ClientProc, START, bits_eq, script, spawn, test_client};

/// N atoms of the toy system.
const N: usize = 3;

fn toy_client(address: &str, log: Option<&Path>, dir: &Path, tag: &str) -> ClientProc {
    let mut args: Vec<OsString> = vec![
        test_client("ipi_protocol_batch_toy.py").into(),
        "serve".into(),
        script("ipi_protocol.py").into(),
        address.into(),
    ];
    if let Some(l) = log {
        args.push(l.into());
    }
    spawn(&args, &[], dir, tag)
}

/// The toy client's virial of one bead (row-major): W_m = (m + 1) x₀ − 0.5 m + h_m.
fn toy_virial(x: &[f64], h: &[f64; 9]) -> [f64; 9] {
    std::array::from_fn(|m| (m + 1) as f64 * x[0] - 0.5 * m as f64 + h[m])
}

/// h as the server sends it (K-3): diag(L) row-major, or zeros.
fn h_of(cell: Option<&Cell>) -> [f64; 9] {
    cell.map_or([0.0; 9], |c| diag_cell(c.lengths()).0)
}

/// Bead j of `q` (3N values).
fn row(q: &Beads, j: usize) -> &[f64] {
    let n3 = 3 * q.n_atoms();
    &q.as_slice()[j * n3..(j + 1) * n3]
}

/// `coded_positions(p, N)` moved by 0.1·k bohr per component (distinct positions per call).
fn positions(p: usize, k: usize) -> Beads {
    let mut q = coded_positions(p, N);
    for x in q.as_mut_slice() {
        *x += 0.1 * k as f64;
    }
    q
}

/// Binds `sock`, accepts the clients and switches to K-8 with `c`, showing the clients' stderr
/// on failure.
fn batch_server(sock: &Path, clients: &[ClientProc], c: Option<usize>) -> SocketPotential {
    SocketPotential::bind_and_accept(&Address::Unix(sock.to_path_buf()), N, clients.len(), START)
        .and_then(|p| p.with_batch_protocol(c))
        .unwrap_or_else(|e| {
            let logs: Vec<String> = clients.iter().map(ClientProc::stderr).collect();
            panic!("batch server: {e:?}\nclient stderr: {logs:#?}")
        })
}

fn eval(
    pot: &mut SocketPotential,
    q: &Beads,
    cell: Option<&Cell>,
    clients: &[ClientProc],
) -> pimd_potentials::Evaluation {
    pot.evaluate(q, cell, None).unwrap_or_else(|e| {
        let logs: Vec<String> = clients.iter().map(ClientProc::stderr).collect();
        panic!("evaluate: {e:?}\nclient stderr: {logs:#?}")
    })
}

/// Every bead's energy and forces equal `toy_energy_forces` of its positions bitwise.
fn assert_toy(ev: &pimd_potentials::Evaluation, q: &Beads, what: &str) {
    assert_eq!(ev.energies.len(), q.n_beads(), "{what}: bead count");
    for j in 0..q.n_beads() {
        let (e, f) = toy_energy_forces(row(q, j));
        assert_eq!(
            ev.energies[j].to_bits(),
            e.to_bits(),
            "{what}: energy of bead {j}: {} vs {e}",
            ev.energies[j]
        );
        assert!(
            bits_eq(row(&ev.forces, j), &f),
            "{what}: forces of bead {j}"
        );
    }
}

/// K-8, K-7: the module defines HDRLEN = 12, the nine K-2 headers and `BATCHPOS    `,
/// `GETBATCH    `, `BATCHREADY  ` (constants and `hdr`), and `hdr`, `connect`, `recvall`,
/// `serve`, `serve_batch`; it pins OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS,
/// OMP_MAX_ACTIVE_LEVELS to "1" and OMP_STACKSIZE to "64M" on import (client `check` mode).
#[test]
fn batch_module_constants_and_environment() {
    let o = script_common::ref_python()
        .arg(test_client("ipi_protocol_batch_toy.py"))
        .arg("check")
        .arg(script("ipi_protocol.py"))
        .stdin(std::process::Stdio::null())
        .output()
        .expect("cannot start the reference Python");
    assert!(
        o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "ok",
        "check failed ({:?}): {}{}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}

/// K-8, K-4, K-6: two toy clients on `connect`/`serve_batch` answer
/// `SocketPotential::with_batch_protocol(Some(2))` for P = 5 beads of N = 3 atoms (chunks
/// (0, 2), (2, 2), (4, 1): client 0 gets chunks 0 and 2, the remainder b = 1; client 1 chunk 1),
/// four calls alternating gas phase and the orthorhombic cell 20 × 21 × 22 bohr: every bead's
/// energy and forces equal `toy_energy_forces` bitwise and `virial` is `None` (P > 1). Each
/// `BATCHPOS` reaches the model as one `compute_batch` call of the whole chunk: the clients'
/// call logs are "2 3, 1 3" per call and "2 3" per call (in either accept order). Dropping the
/// potential sends EXIT and both clients exit 0.
#[test]
fn serve_batch_answers_chunked_batch_server() {
    let d = tempfile::tempdir().unwrap();
    let sock = d.path().join("batch.sock");
    let address = format!("unix:{}", sock.display());
    let logs = [d.path().join("calls0.txt"), d.path().join("calls1.txt")];
    let mut clients: Vec<ClientProc> = (0..2)
        .map(|k| toy_client(&address, Some(&logs[k]), d.path(), &format!("toy{k}")))
        .collect();
    let mut pot = batch_server(&sock, &clients, Some(2));
    let cell = Cell::new([20.0, 21.0, 22.0]).unwrap();
    let calls = [None, Some(&cell), None, Some(&cell)];
    for (k, c) in calls.into_iter().enumerate() {
        let q = positions(5, k);
        let ev = eval(&mut pot, &q, c, &clients);
        assert_toy(&ev, &q, &format!("call {k}"));
        assert!(
            ev.virial.is_none(),
            "call {k}: virial must be None at P = 5 (K-6)"
        );
    }
    drop(pot);
    for (k, c) in clients.iter_mut().enumerate() {
        c.assert_exit(true, &format!("client {k} after EXIT"));
    }
    let got: Vec<String> = logs
        .iter()
        .map(|l| std::fs::read_to_string(l).unwrap_or_default())
        .collect();
    let first = "2 3\n1 3\n".repeat(calls.len());
    let second = "2 3\n".repeat(calls.len());
    assert!(
        (got[0] == first && got[1] == second) || (got[0] == second && got[1] == first),
        "compute_batch calls (b N per line) {got:?}, expected {first:?} and {second:?}"
    );
}

/// K-6, K-8: one toy client, `with_batch_protocol(None)`. At P = 1 (box, then gas phase) the
/// energy and forces equal `toy_energy_forces` bitwise and `virial` is `Some(W₀)`, the client's
/// virial W_m = (m + 1) x₀ − 0.5 m + h_m bitwise (so h reaches the model row-major, diag(L) with
/// the cell and zeros without). At P = 3 all beads go in one chunk (call log "3 3") and `virial`
/// is `None`. EXIT: exit status 0.
#[test]
fn serve_batch_single_bead_virial() {
    let d = tempfile::tempdir().unwrap();
    let sock = d.path().join("batch.sock");
    let log = d.path().join("calls.txt");
    let clients = vec![toy_client(
        &format!("unix:{}", sock.display()),
        Some(&log),
        d.path(),
        "toy",
    )];
    let mut pot = batch_server(&sock, &clients, None);
    let cell = Cell::new([20.0, 21.0, 22.0]).unwrap();
    for (k, c) in [Some(&cell), None].into_iter().enumerate() {
        let q = positions(1, k + 3);
        let ev = eval(&mut pot, &q, c, &clients);
        assert_toy(&ev, &q, &format!("P = 1, call {k}"));
        let want = toy_virial(row(&q, 0), &h_of(c));
        let got = ev
            .virial
            .unwrap_or_else(|| panic!("P = 1, call {k}: virial must be Some(W_0) (K-6)"));
        let flat: Vec<f64> = got.iter().flatten().copied().collect();
        assert!(
            bits_eq(&flat, &want),
            "P = 1, call {k}: virial {flat:?}, expected {want:?}"
        );
    }
    let q = positions(3, 7);
    let ev = eval(&mut pot, &q, Some(&cell), &clients);
    assert_toy(&ev, &q, "P = 3");
    assert!(ev.virial.is_none(), "P = 3: virial must be None");
    drop(pot);
    let mut clients = clients;
    clients[0].assert_exit(true, "after EXIT");
    assert_eq!(
        std::fs::read_to_string(&log).unwrap_or_default(),
        "1 3\n1 3\n3 3\n",
        "compute_batch calls (b N per line)"
    );
}

/// The `BATCHREADY` bytes for the toy model on `q` (bead-major) with cell `h`, assembled here
/// from SPEC K-8: header, i32 b, i32 N, b energies, b·N·3 forces, b·9 virials, i32 0 (no extra
/// string).
fn expected_batchready(q: &[f64], b: usize, h: &[f64; 9]) -> Vec<u8> {
    let n3 = q.len() / b;
    let mut w = header("BATCHREADY").to_vec();
    w.extend_from_slice(&(b as i32).to_le_bytes());
    w.extend_from_slice(&((n3 / 3) as i32).to_le_bytes());
    let res: Vec<(f64, Vec<f64>)> = (0..b)
        .map(|j| toy_energy_forces(&q[j * n3..(j + 1) * n3]))
        .collect();
    for (e, _) in &res {
        w.extend_from_slice(&e.to_le_bytes());
    }
    for (_, f) in &res {
        w.extend(f64_bytes(f));
    }
    for j in 0..b {
        w.extend(f64_bytes(&toy_virial(&q[j * n3..], h)));
    }
    w.extend_from_slice(&0i32.to_le_bytes());
    w
}

/// K-8, K-2, K-4: a raw server written from K-8 drives one toy client byte by byte. `STATUS` →
/// `NEEDINIT` before any `INIT`; after `INIT(2, "")` `STATUS` → `READY`; `BATCHPOS` (box,
/// b = 2, N = 3) then `STATUS` → `HAVEDATA`; `GETBATCH` → exactly the `BATCHREADY` bytes
/// assembled from K-8 and the toy model (extra-string length 0); `STATUS` → `READY`; then
/// `BATCHPOS` + `GETBATCH` sent together (gas phase, b = 1: the batch size changes between
/// calls) → the expected bytes again; `STATUS` → `READY`; `EXIT` → the client exits 0 having
/// sent nothing more.
#[test]
fn serve_batch_wire_bytes() {
    let d = tempfile::tempdir().unwrap();
    let sock = d.path().join("raw.sock");
    let mut c = toy_client(&format!("unix:{}", sock.display()), None, d.path(), "toy");
    let mut srv = RawServer::accept(&sock, &mut c.child, &c.log, START);
    let st = |r: Result<[u8; 12], String>| String::from_utf8_lossy(&r.unwrap()).into_owned();
    assert_eq!(st(srv.status()), "NEEDINIT    ", "STATUS before INIT (K-4)");
    srv.send_init(2).unwrap();
    assert_eq!(st(srv.status()), "READY       ", "STATUS after INIT");
    let (h, hinv) = diag_cell([20.0, 21.0, 22.0]);
    let q = positions(2, 1);
    srv.write(&RawServer::batchpos_bytes(
        &h,
        &hinv,
        2,
        N as i32,
        q.as_slice(),
    ))
    .unwrap();
    assert_eq!(st(srv.status()), "HAVEDATA    ", "STATUS after BATCHPOS");
    srv.write(&header("GETBATCH")).unwrap();
    let want = expected_batchready(q.as_slice(), 2, &h);
    let got = srv
        .read_exact(want.len())
        .unwrap_or_else(|e| panic!("BATCHREADY: {e}; stderr:\n{}", c.stderr()));
    assert_eq!(got, want, "BATCHREADY bytes, box, b = 2");
    assert_eq!(st(srv.status()), "READY       ", "STATUS after BATCHREADY");
    let q1 = positions(3, 2);
    let one = row(&q1, 2).to_vec();
    let mut w = RawServer::batchpos_bytes(&[0.0; 9], &[0.0; 9], 1, N as i32, &one);
    w.extend_from_slice(&header("GETBATCH"));
    srv.write(&w).unwrap();
    let want = expected_batchready(&one, 1, &[0.0; 9]);
    let got = srv
        .read_exact(want.len())
        .unwrap_or_else(|e| panic!("BATCHREADY: {e}; stderr:\n{}", c.stderr()));
    assert_eq!(got, want, "BATCHREADY bytes, gas phase, b = 1");
    assert_eq!(
        st(srv.status()),
        "READY       ",
        "STATUS after the second BATCHREADY"
    );
    srv.write(&header("EXIT")).unwrap();
    c.assert_exit(true, "after EXIT");
    let mut rest = Vec::new();
    srv.stream.read_to_end(&mut rest).unwrap();
    assert!(rest.is_empty(), "bytes after EXIT: {rest:?}");
}

/// K-8, K-2, K-5: a closed connection ends `serve_batch` with exit status 0 (as `serve`), and a
/// single-bead `POSDATA` + `GETFORCE` sent to the batched loop is refused: no `FORCEREADY`, the
/// client exits non-zero (QUESTIONS.md Q47: unexpected headers exit non-zero, as `serve`).
#[test]
fn serve_batch_eof_and_single_bead_headers() {
    let d = tempfile::tempdir().unwrap();
    let sock = d.path().join("eof.sock");
    let mut c = toy_client(&format!("unix:{}", sock.display()), None, d.path(), "eof");
    let mut srv = RawServer::accept(&sock, &mut c.child, &c.log, START);
    srv.ready().unwrap();
    drop(srv);
    c.assert_exit(true, "after the server closed the connection");

    let sock = d.path().join("posdata.sock");
    let mut c = toy_client(
        &format!("unix:{}", sock.display()),
        None,
        d.path(),
        "posdata",
    );
    let mut srv = RawServer::accept(&sock, &mut c.child, &c.log, START);
    srv.ready().unwrap();
    let q = positions(1, 0);
    let mut w = RawServer::posdata_bytes(&[0.0; 9], &[0.0; 9], q.as_slice());
    w.extend_from_slice(&header("GETFORCE"));
    srv.write(&w).ok();
    let r = srv.read_forceready();
    assert!(
        r.is_err(),
        "POSDATA to serve_batch must not be answered: {r:?}"
    );
    c.assert_exit(false, "POSDATA to serve_batch");
}
