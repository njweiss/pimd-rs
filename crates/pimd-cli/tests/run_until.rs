//! Cooperative stop: `run_until` and `run_from_checkpoint_until` (MILESTONE_12 required test 3,
//! library part; SPEC D-2, D-3, Y-1; brief "Clarifications: Cooperative stop").
//!
//! The flag is set at a known point of the run: before the call (pre-set), or by a toy-model mock
//! i-PI client (`m12_common::trigger_client`, the M5 mock with the deterministic toy model) while
//! it computes a given bead of a given step, so the step the run stops at is fixed: plain PIMD
//! stops at the end of the step in progress, `[dynamics]` at the end of the cycle in progress.
//! Expectations: the uninterrupted `run` of the same config (D-3: a restart is bitwise), the
//! checkpoint layout of M4 (step at bytes 40..48) and the brief's stop rules.

mod common;
mod dyn_common;
mod m12_common;
mod pacmd_common;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::{BASE, bytes, mock, parse, pool, read_csv, set, tmp, toy_clients};
use dyn_common::{CLUSTER, DYN_TRPMD};
use m12_common::{
    assert_concatenates, ckpt_step, request_in_equilibration_step, request_in_production_step,
    trigger_client, water_dynamics, water_plain,
};
use pimd_cli::{
    CliError, Config, RunSummary, run, run_from_checkpoint, run_from_checkpoint_until, run_until,
};

fn with(base: &str, dynamics: &str) -> String {
    format!("{base}{dynamics}")
}

fn until(cfg: &Config, dir: &Path, stop: &AtomicBool) -> Result<RunSummary, CliError> {
    pool(1).install(|| run_until(cfg, dir, stop))
}

fn files(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// CLI resilience, D-3 (M12 test 3): with the flag unset, `run_until` writes exactly the files of `run`, byte for byte,
/// and the same summary (plain PIMD `BASE` and the TRPMD cluster); `run_from_checkpoint_until`
/// with an unset flag equals `run_from_checkpoint`.
#[test]
fn unset_flag_equals_run() {
    for toml in [BASE.to_string(), with(CLUSTER, DYN_TRPMD)] {
        let cfg = parse(&toml);
        let (a, b) = (tmp(), tmp());
        let stop = AtomicBool::new(false);
        let sa = pool(1).install(|| run(&cfg, a.path())).unwrap();
        let sb = until(&cfg, b.path(), &stop).unwrap();
        assert_eq!(sa, sb, "summary");
        assert_eq!(files(a.path()), files(b.path()));
        for f in files(a.path()) {
            assert_eq!(bytes(&a.path().join(&f)), bytes(&b.path().join(&f)), "{f}");
        }
        let half = parse(&set(&toml, "sampling", "n_steps", "18"));
        let ck = tmp();
        pool(1).install(|| run(&half, ck.path())).unwrap();
        let ckpt = ck.path().join("checkpoint.bin");
        let (c, d) = (tmp(), tmp());
        let sc = pool(1)
            .install(|| run_from_checkpoint(&cfg, &ckpt, c.path()))
            .unwrap();
        let sd = pool(1)
            .install(|| run_from_checkpoint_until(&cfg, &ckpt, d.path(), &stop))
            .unwrap();
        assert_eq!(sc, sd, "restart summary");
        for f in files(c.path()) {
            assert_eq!(
                bytes(&c.path().join(&f)),
                bytes(&d.path().join(&f)),
                "restart {f}"
            );
        }
    }
}

/// CLI resilience (M12 test 3: "setting `stop` during equilibration returns `Interrupted` and writes no
/// `checkpoint.bin`"): a flag set before the call of a run with n_equil = 20 gives
/// `CliError::Io` of kind `Interrupted` and no checkpoint.bin (plain PIMD and TRPMD).
#[test]
fn preset_flag_interrupts_equilibration() {
    for toml in [BASE.to_string(), with(CLUSTER, DYN_TRPMD)] {
        let cfg = parse(&toml);
        assert!(cfg.sampling.n_equil > 0);
        let dir = tmp();
        let stop = AtomicBool::new(true);
        match until(&cfg, dir.path(), &stop) {
            Err(CliError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::Interrupted, "{e}"),
            other => panic!("expected Io(Interrupted), got {other:?}"),
        }
        assert!(
            !dir.path().join("checkpoint.bin").exists(),
            "checkpointed an unequilibrated state"
        );
    }
}

/// CLI resilience, D-3 (M12 test 3; brief: "if `stop` is already `true` when entering production … break immediately
/// after writing the header/checkpoint at `self.step`"): with n_equil = 0 and the flag pre-set,
/// `run_until` returns n_steps = 0 with a checkpoint at step 0 and header-only observables.csv
/// (and segments.csv for `[dynamics]`); restarting it to n_steps equals the uninterrupted run
/// (checkpoint.bin, correlations.csv, observables.csv, segments.csv byte for byte).
#[test]
fn preset_flag_with_no_equilibration_checkpoints_step_zero() {
    for toml in [BASE.to_string(), with(CLUSTER, DYN_TRPMD)] {
        let toml = set(&toml, "sampling", "n_equil", "0");
        let cfg = parse(&toml);
        let dyn_run = cfg.dynamics.is_some();
        let (leg1, leg2, full) = (tmp(), tmp(), tmp());
        let stop = AtomicBool::new(true);
        let s = until(&cfg, leg1.path(), &stop).unwrap();
        assert_eq!(s.n_steps, 0);
        assert_eq!(ckpt_step(&leg1.path().join("checkpoint.bin")), 0);
        let (_, rows) = read_csv(&leg1.path().join("observables.csv"));
        assert!(rows.is_empty(), "observables rows at step 0");
        pool(1)
            .install(|| run_from_checkpoint(&cfg, &leg1.path().join("checkpoint.bin"), leg2.path()))
            .unwrap();
        pool(1).install(|| run(&cfg, full.path())).unwrap();
        let mut same = vec!["checkpoint.bin", "observables.csv"];
        if dyn_run {
            same.extend(["correlations.csv", "segments.csv"]);
        }
        for f in same {
            assert_eq!(
                bytes(&leg2.path().join(f)),
                bytes(&full.path().join(f)),
                "{f}"
            );
        }
    }
}

/// CLI resilience, D-3 (M12 test 3): `run_from_checkpoint_until` with the flag pre-set stops at the checkpoint's step
/// (a cycle end): it returns n_steps = that step, rewrites checkpoint.bin byte-identical to the
/// one it started from, writes header-only observables.csv, and for `[dynamics]` the
/// correlations.csv of the accumulators as saved (equal to leg 1's).
#[test]
fn preset_flag_on_restart_rewrites_same_checkpoint() {
    for toml in [BASE.to_string(), with(CLUSTER, DYN_TRPMD)] {
        let cfg = parse(&toml);
        let half = parse(&set(&toml, "sampling", "n_steps", "18"));
        let (leg1, leg2) = (tmp(), tmp());
        pool(1).install(|| run(&half, leg1.path())).unwrap();
        let ck = leg1.path().join("checkpoint.bin");
        let stop = AtomicBool::new(true);
        let s = pool(1)
            .install(|| run_from_checkpoint_until(&cfg, &ck, leg2.path(), &stop))
            .unwrap();
        assert_eq!(s.n_steps, 18);
        assert_eq!(bytes(&leg2.path().join("checkpoint.bin")), bytes(&ck));
        let (_, rows) = read_csv(&leg2.path().join("observables.csv"));
        assert!(rows.is_empty());
        if cfg.dynamics.is_some() {
            assert_eq!(
                bytes(&leg2.path().join("correlations.csv")),
                bytes(&leg1.path().join("correlations.csv"))
            );
            assert_eq!(s.correlations.as_ref().unwrap().n_segments, 1);
        }
    }
}

/// The socket path inside `dir`.
fn sock(dir: &Path) -> std::path::PathBuf {
    dir.join("pimd.sock")
}

/// Runs `toml_for(socket)` uninterrupted with one toy client, in `out`.
fn socket_run(toml_for: &dyn Fn(&Path) -> String, out: &Path) {
    let s = tmp();
    let cfg = parse(&toml_for(&sock(s.path())));
    let clients = toy_clients(&sock(s.path()), 1);
    pool(1).install(|| run(&cfg, out)).unwrap();
    clients.join().unwrap();
}

/// Runs with a stop flag that the client sets on its `at`-th request; returns the result.
fn socket_until(
    toml_for: &dyn Fn(&Path) -> String,
    out: &Path,
    at: usize,
) -> Result<RunSummary, CliError> {
    let s = tmp();
    let cfg = parse(&toml_for(&sock(s.path())));
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let clients = trigger_client(
        &sock(s.path()),
        at,
        Arc::new(move || flag.store(true, Ordering::SeqCst)),
    );
    let r = pool(1).install(|| run_until(&cfg, out, &stop));
    let logs: Vec<mock::Log> = clients.join().unwrap();
    assert!(logs[0].violations.is_empty(), "{:?}", logs[0].violations);
    assert!(stop.load(Ordering::SeqCst), "the trigger never fired");
    r
}

/// Restarts `ckpt` to the config's n_steps (flag unset) with one toy client, in `out`.
fn socket_restart(toml_for: &dyn Fn(&Path) -> String, ckpt: &Path, out: &Path) {
    let s = tmp();
    let cfg = parse(&toml_for(&sock(s.path())));
    let clients = toy_clients(&sock(s.path()), 1);
    let stop = AtomicBool::new(false);
    pool(1)
        .install(|| run_from_checkpoint_until(&cfg, ckpt, out, &stop))
        .unwrap();
    clients.join().unwrap();
}

/// CLI resilience, D-3 (M12 test 3, plain PIMD: "setting `stop` stops at a step boundary … writes a valid checkpoint,
/// and restarting to `n_steps` produces a final `checkpoint.bin` … and concatenated
/// `observables.csv` … bitwise identical to an uninterrupted run"): gas-phase water (P = 4,
/// n_equil 10, n_steps 30, stride 5, checkpoints every 25 steps, trajectory every 10) with the
/// flag set while bead 0 of production step 13 is computed: the run returns n_steps = 13 with
/// checkpoint.bin at step 13; the restart to 30 gives the uninterrupted checkpoint.bin, and
/// observables.csv and trajectory.xyz of the legs concatenate to the uninterrupted files.
#[test]
fn stop_mid_production_plain_pimd() {
    let t = |p: &Path| water_plain(p, 25);
    let (full, leg1, leg2) = (tmp(), tmp(), tmp());
    socket_run(&t, full.path());
    let s = socket_until(&t, leg1.path(), request_in_production_step(10, 13)).unwrap();
    assert_eq!(s.n_steps, 13, "stopped at the end of the step in progress");
    let ck = leg1.path().join("checkpoint.bin");
    assert_eq!(ckpt_step(&ck), 13);
    socket_restart(&t, &ck, leg2.path());
    assert_eq!(
        bytes(&leg2.path().join("checkpoint.bin")),
        bytes(&full.path().join("checkpoint.bin")),
        "restart from the stop differs from the uninterrupted run"
    );
    assert_concatenates(full.path(), leg1.path(), leg2.path(), "observables.csv");
    let traj = |d: &Path| bytes(&d.join("trajectory.xyz"));
    let mut joined = traj(leg1.path());
    joined.extend(traj(leg2.path()));
    assert!(!traj(leg1.path()).is_empty() && !traj(leg2.path()).is_empty());
    assert_eq!(joined, traj(full.path()), "trajectory.xyz legs");
}

/// CLI resilience, D-3, Y-1 (M12 test 3, `[dynamics]`: "check `stop` only at cycle boundaries … `checkpoint.bin` always
/// lands on a cycle end"): water with a TRPMD cycle of 6 steps (checkpoints every 12,
/// segment_correlations on): the flag set during production step 8 stops the run at step 12 (the
/// end of the cycle in progress), with checkpoint.bin at 12 and correlations.csv of the two
/// segments closed; the restart to 30 gives the uninterrupted checkpoint.bin and correlations.csv,
/// and observables.csv, segments.csv, segment_c_vv.csv and segment_c_xx.csv of the legs
/// concatenate to the uninterrupted files. A flag set during step 12 (the last step of a cycle)
/// also stops at 12; one set during step 13 stops at 18.
#[test]
fn stop_mid_production_dynamics_waits_for_cycle_end() {
    let t = |p: &Path| water_dynamics(p);
    let full = tmp();
    socket_run(&t, full.path());
    for (at_step, want) in [(8, 12), (12, 12), (13, 18)] {
        let (leg1, leg2) = (tmp(), tmp());
        let s = socket_until(&t, leg1.path(), request_in_production_step(10, at_step)).unwrap();
        assert_eq!(s.n_steps, want, "flag at step {at_step}");
        let ck = leg1.path().join("checkpoint.bin");
        assert_eq!(ckpt_step(&ck), want);
        let c = s
            .correlations
            .as_ref()
            .expect("correlations of the stopped run");
        assert_eq!(c.n_segments, want / 6);
        let (_, rows) = read_csv(&leg1.path().join("correlations.csv"));
        assert_eq!(rows.len(), 3, "correlations.csv of the stopped run");
        socket_restart(&t, &ck, leg2.path());
        for f in ["checkpoint.bin", "correlations.csv"] {
            assert_eq!(
                bytes(&leg2.path().join(f)),
                bytes(&full.path().join(f)),
                "{f} (flag at step {at_step})"
            );
        }
        for f in [
            "observables.csv",
            "segments.csv",
            "segment_c_vv.csv",
            "segment_c_xx.csv",
        ] {
            assert_concatenates(full.path(), leg1.path(), leg2.path(), f);
        }
    }
}

/// CLI resilience (M12 test 3): a flag set during equilibration step 3 (socket trigger) gives `Io(Interrupted)`
/// and no checkpoint.bin, for plain PIMD and `[dynamics]`.
#[test]
fn stop_mid_equilibration() {
    let plain = |p: &Path| water_plain(p, 10);
    let dynamics = |p: &Path| water_dynamics(p);
    for t in [&plain as &dyn Fn(&Path) -> String, &dynamics] {
        let out = tmp();
        match socket_until(t, out.path(), request_in_equilibration_step(3)) {
            Err(CliError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::Interrupted, "{e}"),
            other => panic!("expected Io(Interrupted), got {other:?}"),
        }
        assert!(!out.path().join("checkpoint.bin").exists());
    }
}
