//! The standalone i-PI protocol module `crates/pimd-socket/scripts/ipi_protocol.py`
//! (MILESTONE_12 required test 5, behaviour; SPEC K-2, K-4, K-6, K-7: "identical in protocol
//! behavior to `ipi_client.py`"). Feature `long-validation`; needs the pixi `ref` environment
//! (numpy) like `bridge.rs`.
//!
//! The client `tests/clients/ipi_protocol_toy.py` loads the module by path and serves the toy
//! model of the mock client (`common::mock::toy_energy_forces`, the same floating-point
//! operations), so energies and forces through the socket equal the in-process values bitwise.
//! Expectations: the module's constants and environment as the brief lists them (checked by the
//! client's `check` mode), and `toy_energy_forces`.
#![cfg(feature = "long-validation")]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use common::mock::toy_energy_forces;
use common::{PATIENT, coded_positions};
use pimd_core::Cell;
use pimd_potentials::Potential;
use pimd_socket::{Address, SocketPotential};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The pixi `ref` interpreter directly when present, else `pixi run -e ref python` (as
/// `bridge.rs`), with the thread variables of the brief removed so the module must set them.
fn python() -> Command {
    let py = root().join(".pixi/envs/ref/bin/python");
    let mut c = if py.exists() {
        Command::new(&py)
    } else {
        let mut c = Command::new("pixi");
        c.args(["run", "-e", "ref", "python"]);
        c
    };
    c.current_dir(root());
    for v in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_MAX_ACTIVE_LEVELS",
        "OMP_STACKSIZE",
    ] {
        c.env_remove(v);
    }
    c
}

fn toy_script() -> PathBuf {
    root().join("crates/pimd-socket/tests/clients/ipi_protocol_toy.py")
}

fn module() -> PathBuf {
    root().join("crates/pimd-socket/scripts/ipi_protocol.py")
}

struct Clients(Vec<Child>);

impl Drop for Clients {
    fn drop(&mut self) {
        for c in &mut self.0 {
            c.kill().ok();
            c.wait().ok();
        }
    }
}

/// K-7 (M12 test 5): the module sets OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS,
/// OMP_MAX_ACTIVE_LEVELS to "1" and OMP_STACKSIZE to "64M" on import, and defines HDRLEN = 12, the
/// nine K-2 headers and `hdr`, `connect`, `recvall`, `serve` (client `check` mode).
#[test]
fn module_constants_and_environment() {
    let o = python()
        .arg(toy_script())
        .arg("check")
        .arg(module())
        .stdin(Stdio::null())
        .output()
        .expect("cannot start the Python client (pixi ref env)");
    assert!(
        o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "ok",
        "check failed ({:?}): {}{}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}

/// K-2, K-4, K-6, K-7 (M12 test 5): two toy clients on the module's `connect`/`serve` loop answer
/// the server (NEEDINIT → INIT, POSDATA, GETFORCE → FORCEREADY) for P = 4 beads of N = 3 atoms,
/// gas phase and in an orthorhombic cell, three evaluations each: every bead's energy and forces
/// equal `toy_energy_forces` of its positions bitwise; dropping the potential sends EXIT and both
/// clients exit with status 0.
#[test]
fn serve_loop_answers_server() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("proto.sock");
    let address = format!("unix:{}", path.display());
    let mut clients = Clients(
        (0..2)
            .map(|_| {
                python()
                    .arg(toy_script())
                    .arg("serve")
                    .arg(module())
                    .arg(&address)
                    .stdin(Stdio::null())
                    .spawn()
                    .expect("cannot start the Python client (pixi ref env)")
            })
            .collect(),
    );
    let mut pot = SocketPotential::bind_and_accept(&Address::Unix(path), 3, 2, PATIENT).unwrap();
    let cell = Cell::new([20.0, 21.0, 22.0]).unwrap();
    for (k, c) in [None, Some(&cell), None].into_iter().enumerate() {
        let mut q = coded_positions(4, 3);
        for x in q.as_mut_slice() {
            *x += 0.1 * k as f64;
        }
        let ev = pot.evaluate(&q, c, None).unwrap();
        for j in 0..4 {
            let (e, f) = toy_energy_forces(&q.as_slice()[j * 9..(j + 1) * 9]);
            assert_eq!(
                ev.energies[j].to_bits(),
                e.to_bits(),
                "energy, bead {j}, call {k}"
            );
            let got = &ev.forces.as_slice()[j * 9..(j + 1) * 9];
            for (a, b) in got.iter().zip(&f) {
                assert_eq!(a.to_bits(), b.to_bits(), "forces, bead {j}, call {k}");
            }
        }
    }
    drop(pot);
    for c in &mut clients.0 {
        let st = c.wait().unwrap();
        assert!(st.success(), "client exit status {st:?} after EXIT");
    }
}
