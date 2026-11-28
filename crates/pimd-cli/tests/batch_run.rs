//! Runs through the batched socket protocol with mock batched clients (MILESTONE_13 "M13a:
//! Required tests" 5, decision 3; SPEC K-8, K-1, D-3, Q18).
//!
//! The batched mocks (`pimd-socket/tests/batch_common/batch_mock.rs`, written from K-8) serve the
//! M5 toy model per bead, deterministic and stateless, so a batched run is bitwise reproducible,
//! independent of n_clients, chunk size and thread count, equal to an i-PI socket run, and equal
//! to the in-process run with `common::ToyPotential`. Decision 3: `Socket` and `SocketBatch` hash
//! alike and `protocol` / `beads_per_batch` are outside the hash, so checkpoints restart across
//! protocols and chunk sizes. The system is the M5 gas-phase water (`common::water_toml`, P = 4).

mod common;
mod m13_common;

use std::path::Path;

use common::{
    OBS_HEADER, ToyPotential, bytes, observables, parse, pool, read_csv, reference_run_with, rel,
    set, text, tmp, toy_clients, water_toml,
};
use m13_common::{batch_toy_clients, batch_water_toml};
use pimd_cli::{CliError, run, run_from_checkpoint};
use pimd_potentials::PotentialError;

/// How a run talks to its clients.
#[derive(Clone, Copy, Debug)]
enum Proto {
    Ipi,
    Batch(Option<usize>),
}

/// The water config at the Unix socket `path` with `n` clients, `n_steps` production steps.
fn cfg_text(proto: Proto, path: &Path, n: usize, n_steps: usize) -> String {
    let addr = format!("unix:{}", path.display());
    let t = match proto {
        Proto::Ipi => water_toml(&addr, n),
        Proto::Batch(c) => batch_water_toml(&addr, n, c),
    };
    set(&t, "sampling", "n_steps", &n_steps.to_string())
}

/// Runs `toml` (socket at `path`, protocol `proto`) with `n` toy clients; returns the number of
/// beads the clients evaluated in total.
fn run_socket(
    proto: Proto,
    toml: &str,
    path: &Path,
    n: usize,
    out: &Path,
    restart: Option<&Path>,
) -> usize {
    let go = |cfg| match restart {
        None => run(&cfg, out).unwrap(),
        Some(ck) => run_from_checkpoint(&cfg, ck, out).unwrap(),
    };
    match proto {
        Proto::Ipi => {
            let clients = toy_clients(path, n);
            go(parse(toml));
            let logs = clients.join().unwrap();
            for (k, l) in logs.iter().enumerate() {
                assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
                assert!(l.got_exit(), "client {k}: no EXIT (K-6)");
            }
            logs.iter().map(|l| l.requests().len()).sum()
        }
        Proto::Batch(_) => {
            let clients = batch_toy_clients(path, n);
            go(parse(toml));
            let logs = clients.join().unwrap();
            for (k, l) in logs.iter().enumerate() {
                assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
                assert!(l.got_exit(), "client {k}: no EXIT (K-6)");
            }
            logs.iter()
                .flat_map(|l| l.requests())
                .map(|r| r.n_beads)
                .sum()
        }
    }
}

/// The three output files compared bytewise.
fn outputs(dir: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    (
        bytes(&dir.join("observables.csv")),
        bytes(&dir.join("trajectory.xyz")),
        bytes(&dir.join("checkpoint.bin")),
    )
}

/// K-8, K-1, I-3, D-3: a batched run (2 clients, c = 3: chunks (0, 3) → client 0 and (3, 1) →
/// client 1, every evaluation) records the same observables as the in-process reference loop
/// (`common::reference_run_with` + `ToyPotential`) to 1e-12 relative, the M5 tolerance; the
/// clients receive (n_equil + n_steps + 1) evaluations of their chunk, gas-phase cell zeros.
#[test]
fn batch_run_equals_in_process_reference() {
    let sock = tmp();
    let path = sock.path().join("b.sock");
    let toml = cfg_text(Proto::Batch(Some(3)), &path, 2, 30);
    let out = tmp();
    let clients = batch_toy_clients(&path, 2);
    pool(1).install(|| run(&parse(&toml), out.path()).unwrap());
    let logs = clients.join().unwrap();
    for (k, l) in logs.iter().enumerate() {
        assert!(l.violations.is_empty(), "client {k}: {:?}", l.violations);
        assert!(l.got_exit(), "client {k}: no EXIT");
        let reqs = l.requests();
        assert_eq!(
            reqs.len(),
            10 + 30 + 1,
            "client {k}: one chunk per evaluation"
        );
        for r in reqs {
            assert_eq!(r.n_beads, [3, 1][k], "K-8: client {k} chunk size");
            assert!(
                r.cell.iter().chain(&r.inv).all(|v| v.to_bits() == 0),
                "K-3: gas phase sends zero h and h⁻¹"
            );
        }
    }
    let cfg = parse(&toml);
    let r = reference_run_with(&cfg, Box::new(ToyPotential), Some(10));
    let rows = observables(out.path());
    assert_eq!(rows.len(), r.rows.len());
    for (got, want) in rows.iter().zip(&r.rows) {
        assert_eq!(got[0] as usize, want.step);
        for (c, w) in [
            (1, want.e_prim),
            (2, want.e_vir),
            (3, want.v),
            (4, want.t_est),
        ] {
            assert!(
                rel(got[c], w, 1e-300) <= 1e-12,
                "step {}: column {c}: {} vs reference {w}",
                want.step,
                got[c]
            );
        }
    }
}

/// D-3, K-8: the outputs (observables, trajectory, checkpoint) are byte-identical between the
/// i-PI protocol and the batched protocol with any chunk size (None, 1, 3, 10) and n_clients
/// (1, 2, 3), at thread counts 1 and 4.
#[test]
fn batch_outputs_identical_to_ipi() {
    let reference = {
        let sock = tmp();
        let path = sock.path().join("r.sock");
        let out = tmp();
        pool(1).install(|| {
            run_socket(
                Proto::Ipi,
                &cfg_text(Proto::Ipi, &path, 1, 20),
                &path,
                1,
                out.path(),
                None,
            )
        });
        outputs(out.path())
    };
    for (c, n, threads) in [
        (None, 1usize, 1usize),
        (Some(1), 3, 4),
        (Some(3), 2, 1),
        (Some(10), 1, 4),
        (Some(2), 3, 1),
    ] {
        let sock = tmp();
        let path = sock.path().join("b.sock");
        let out = tmp();
        let proto = Proto::Batch(c);
        let beads = pool(threads).install(|| {
            run_socket(
                proto,
                &cfg_text(proto, &path, n, 20),
                &path,
                n,
                out.path(),
                None,
            )
        });
        assert_eq!(beads, (10 + 20 + 1) * 4, "c = {c:?}: beads evaluated");
        assert!(
            outputs(out.path()) == reference,
            "c = {c:?}, {n} clients, {threads} threads: outputs differ from the i-PI run"
        );
    }
}

/// Decision 3, D-3, Q18: K + checkpoint + K equals 2K bitwise across protocols and chunk sizes:
/// an uninterrupted batched run (c = None, 1 client) vs an i-PI first half (2 clients) restarted
/// as batched with c = 3 (2 clients), and a batched first half with c = 1 restarted as i-PI
/// (3 clients). The restarts evaluate no bead before their first step (restored state).
#[test]
fn restart_across_protocols_and_chunk_sizes() {
    let full = tmp();
    let s0 = tmp();
    let p0 = s0.path().join("f.sock");
    pool(1).install(|| {
        run_socket(
            Proto::Batch(None),
            &cfg_text(Proto::Batch(None), &p0, 1, 30),
            &p0,
            1,
            full.path(),
            None,
        )
    });
    let (hf, rf) = read_csv(&full.path().join("observables.csv"));
    assert_eq!(hf, OBS_HEADER);
    for (first, second, n1, n2) in [
        (Proto::Ipi, Proto::Batch(Some(3)), 2usize, 2usize),
        (Proto::Batch(Some(1)), Proto::Ipi, 1, 3),
    ] {
        let what = format!("{first:?} then {second:?}");
        let (s1, s2) = (tmp(), tmp());
        let (p1, p2) = (s1.path().join("a.sock"), s2.path().join("b.sock"));
        let (a, b) = (tmp(), tmp());
        pool(1).install(|| {
            run_socket(
                first,
                &cfg_text(first, &p1, n1, 15),
                &p1,
                n1,
                a.path(),
                None,
            );
            let n = run_socket(
                second,
                &cfg_text(second, &p2, n2, 30),
                &p2,
                n2,
                b.path(),
                Some(&a.path().join("checkpoint.bin")),
            );
            assert_eq!(n, 15 * 4, "{what}: Q18: the restart must not re-evaluate");
        });
        assert_eq!(
            bytes(&full.path().join("checkpoint.bin")),
            bytes(&b.path().join("checkpoint.bin")),
            "{what}: final checkpoint"
        );
        let (_, r1) = read_csv(&a.path().join("observables.csv"));
        let (_, r2) = read_csv(&b.path().join("observables.csv"));
        let joined: Vec<Vec<String>> = r1.into_iter().chain(r2).collect();
        assert_eq!(joined, rf, "{what}: observables concatenation");
        let traj = text(&a.path().join("trajectory.xyz")) + &text(&b.path().join("trajectory.xyz"));
        assert_eq!(
            traj,
            text(&full.path().join("trajectory.xyz")),
            "{what}: trajectory concatenation"
        );
    }
}

/// Decision 3, D-3: the potential kind stays in the hash: a batched checkpoint does not restart
/// under LJ, and an LJ checkpoint does not restart under the batched socket
/// (`CliError::Checkpoint`).
#[test]
fn potential_kind_still_in_hash() {
    let sock = tmp();
    let path = sock.path().join("k.sock");
    let batch_toml = cfg_text(Proto::Batch(Some(2)), &path, 1, 10);
    let lj_section = "kind = \"lj\"\nepsilon_kelvin = 35.6\nsigma_angstrom = 1.0\ncutoff_sigma = 3.0\nskin_sigma = 0.25\nshift = true\n";
    // The whole [potential] body is replaced (`protocol` sits before `kind`).
    let start = batch_toml.find("[potential]").unwrap() + "[potential]\n".len();
    let end = batch_toml.find("[sampling]").unwrap();
    let lj_toml = format!(
        "{}{}\n{}",
        &batch_toml[..start],
        lj_section,
        &batch_toml[end..]
    );
    let lj_toml_20 = set(&lj_toml, "sampling", "n_steps", "20");

    let (a, b) = (tmp(), tmp());
    pool(1).install(|| run_socket(Proto::Batch(Some(2)), &batch_toml, &path, 1, a.path(), None));
    let r = pool(1).install(|| {
        run_from_checkpoint(
            &parse(&lj_toml_20),
            &a.path().join("checkpoint.bin"),
            tmp().path(),
        )
    });
    assert!(
        matches!(r, Err(CliError::Checkpoint(_))),
        "batch → LJ: {r:?}"
    );

    pool(1).install(|| run(&parse(&lj_toml), b.path()).unwrap());
    // The run may bind (and wait for a client) before reading the checkpoint, so a client is
    // offered; it is not joined, since it may never be served.
    let sock2 = tmp();
    let path2 = sock2.path().join("x.sock");
    let _clients = batch_toy_clients(&path2, 1);
    let r = pool(1).install(|| {
        run_from_checkpoint(
            &parse(&cfg_text(Proto::Batch(Some(2)), &path2, 1, 20)),
            &b.path().join("checkpoint.bin"),
            tmp().path(),
        )
    });
    assert!(
        matches!(r, Err(CliError::Checkpoint(_))),
        "LJ → batch: {r:?}"
    );
}

/// K-1, K-5: no client within `timeout_s` makes a batched `run` fail with
/// `CliError::Potential(PotentialError::Backend(_))`, after about the timeout.
#[test]
fn no_client_is_backend_error() {
    let sock = tmp();
    let path = sock.path().join("n.sock");
    let toml = set(
        &cfg_text(Proto::Batch(Some(2)), &path, 1, 10),
        "potential",
        "timeout_s",
        "0.3",
    );
    let t0 = std::time::Instant::now();
    let r = run(&parse(&toml), tmp().path());
    assert!(
        matches!(r, Err(CliError::Potential(PotentialError::Backend(_)))),
        "{r:?}"
    );
    assert!(t0.elapsed() < std::time::Duration::from_secs(5));
}
