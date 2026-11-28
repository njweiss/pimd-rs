//! Graceful `SIGINT`/`SIGTERM` in `pimd-rs` (MILESTONE_12 required test 3, binary signal part;
//! decision 2; brief "Clarifications": the handler sets the stop flag and restores `SIG_DFL`; the
//! run checkpoints at the next step end (PIMD) or cycle end (`[dynamics]`) and exits with
//! 128 + sig; interrupted during equilibration it exits with 128 + sig and no checkpoint).
//!
//! Determinism of the signal's arrival: the run uses one toy-model mock i-PI client
//! (`m12_common::trigger_client`) that, on a given `POSDATA` request (bead 0 of a known step),
//! sends the signal with `kill` and waits 300 ms before computing and answering, so the process
//! holds the signal while it is blocked waiting for that step's forces. Expectations: the same
//! config run uninterrupted by the binary (D-3: a restart is bitwise), the M4 checkpoint layout
//! (step at bytes 40..48), and the exit codes 143 (SIGTERM) and 130 (SIGINT).
#![cfg(unix)]

mod common;
mod dyn_common;
mod m12_common;
mod pacmd_common;

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use common::{bytes, text, tmp, toy_clients};
use m12_common::{
    assert_concatenates, ckpt_step, request_in_equilibration_step, request_in_production_step,
    trigger_client, water_dynamics, water_plain,
};

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

/// One run of the binary: its config dir (with the socket) and output dir.
struct Leg {
    cfg_dir: tempfile::TempDir,
    out: tempfile::TempDir,
}

impl Leg {
    fn new() -> Leg {
        Leg {
            cfg_dir: tmp(),
            out: tmp(),
        }
    }
    fn sock(&self) -> PathBuf {
        self.cfg_dir.path().join("pimd.sock")
    }
    fn out(&self) -> &Path {
        self.out.path()
    }
    /// Writes `toml_for(socket)` and starts `pimd-rs <config> --out <out> <extra>`.
    fn spawn(&self, toml_for: &dyn Fn(&Path) -> String, extra: &[&str]) -> Child {
        let cfg = self.cfg_dir.path().join("config.toml");
        std::fs::write(&cfg, toml_for(&self.sock())).unwrap();
        Command::new(env!("CARGO_BIN_EXE_pimd-rs"))
            .arg(&cfg)
            .arg("--out")
            .arg(self.out())
            .args(extra)
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("cannot start pimd-rs")
    }
}

/// Waits at most 120 s for `child`; returns its status and stderr.
fn wait(mut child: Child) -> (ExitStatus, String) {
    let t0 = Instant::now();
    loop {
        if let Some(_s) = child.try_wait().unwrap() {
            let o = child.wait_with_output().unwrap();
            return (o.status, String::from_utf8_lossy(&o.stderr).into_owned());
        }
        if t0.elapsed() > Duration::from_secs(120) {
            child.kill().ok();
            panic!("pimd-rs did not finish within 120 s");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Uninterrupted binary run with one toy client.
fn full_run(toml_for: &dyn Fn(&Path) -> String) -> Leg {
    let leg = Leg::new();
    let child = leg.spawn(toml_for, &[]);
    let clients = toy_clients(&leg.sock(), 1);
    let (st, err) = wait(child);
    assert!(st.success(), "uninterrupted run failed: {err}");
    clients.join().unwrap();
    leg
}

/// Result of `signalled_run`.
struct Signalled {
    leg: Leg,
    status: ExitStatus,
    stderr: String,
    /// The process was still running 300 ms after the first signal (checked with `kill -0`
    /// before a second signal is sent; `true` when only one signal is sent).
    alive_after_first: bool,
}

/// A binary run whose client sends `signals` (in order, 300 ms apart, then waits 300 ms) to the
/// process on its request `at`.
fn signalled_run(
    toml_for: &dyn Fn(&Path) -> String,
    at: usize,
    signals: &'static [i32],
) -> Signalled {
    let leg = Leg::new();
    let pid = Arc::new(AtomicU32::new(0));
    let alive = Arc::new(AtomicBool::new(true));
    let (p, a) = (pid.clone(), alive.clone());
    let hook = Arc::new(move || {
        let pid = p.load(Ordering::SeqCst);
        assert_ne!(pid, 0, "pid not set");
        for (k, sig) in signals.iter().enumerate() {
            if k > 0 {
                std::thread::sleep(Duration::from_millis(300));
                let probe = Command::new("kill")
                    .args(["-0".to_string(), pid.to_string()])
                    .stderr(Stdio::null())
                    .status()
                    .expect("cannot run kill");
                if !probe.success() {
                    a.store(false, Ordering::SeqCst);
                    return;
                }
            }
            let st = Command::new("kill")
                .args([format!("-{sig}"), pid.to_string()])
                .status()
                .expect("cannot run kill");
            assert!(st.success(), "kill -{sig} {pid} failed");
        }
        std::thread::sleep(Duration::from_millis(300));
    });
    let child = leg.spawn(toml_for, &[]);
    pid.store(child.id(), Ordering::SeqCst);
    let clients = trigger_client(&leg.sock(), at, hook);
    let (status, stderr) = wait(child);
    clients.join().unwrap();
    Signalled {
        leg,
        status,
        stderr,
        alive_after_first: alive.load(Ordering::SeqCst),
    }
}

/// `--restart <ckpt>` with one toy client into a fresh directory, to the config's n_steps.
fn restart_run(toml_for: &dyn Fn(&Path) -> String, ckpt: &Path) -> Leg {
    let leg = Leg::new();
    let child = leg.spawn(toml_for, &["--restart", ckpt.to_str().unwrap()]);
    let clients = toy_clients(&leg.sock(), 1);
    let (st, err) = wait(child);
    assert!(st.success(), "restart failed: {err}");
    clients.join().unwrap();
    leg
}

/// Checks a caught signal: exit code 128 + sig (not killed by the signal), stderr naming the
/// signal, checkpoint at `step`, run.log equal to the uninterrupted run's (up to the socket path).
fn assert_caught(st: ExitStatus, err: &str, sig: i32, leg: &Leg, full: &Leg, step: usize) {
    assert_eq!(st.signal(), None, "killed by signal: {err}");
    assert_eq!(st.code(), Some(128 + sig), "exit code: {err}");
    assert!(
        err.contains(&format!("signal {sig}")),
        "stderr must name the signal: {err}"
    );
    let ck = leg.out().join("checkpoint.bin");
    assert_eq!(ckpt_step(&ck), step, "checkpoint step");
    // run.log echoes the config, whose socket address differs between the two runs.
    let log =
        |l: &Leg| text(&l.out().join("run.log")).replace(&l.sock().display().to_string(), "<sock>");
    assert_eq!(log(leg), log(full), "run.log of the interrupted run");
}

/// CLI resilience, D-3 (M12 test 3, signal, plain PIMD): SIGTERM while bead 0 of production step 13 is computed (water,
/// n_steps 30, checkpoints every 25): exit code 143, checkpoint.bin at step 13 (0 < 13 < 30),
/// run.log as uninterrupted; `--restart` to 30 gives the uninterrupted checkpoint.bin, and
/// observables.csv of the legs concatenate to the uninterrupted file.
#[test]
fn sigterm_plain_pimd() {
    let t = |p: &Path| water_plain(p, 25);
    let full = full_run(&t);
    let r = signalled_run(&t, request_in_production_step(10, 13), &[SIGTERM]);
    let leg = &r.leg;
    assert_caught(r.status, &r.stderr, SIGTERM, leg, &full, 13);
    let leg2 = restart_run(&t, &leg.out().join("checkpoint.bin"));
    assert_eq!(
        bytes(&leg2.out().join("checkpoint.bin")),
        bytes(&full.out().join("checkpoint.bin"))
    );
    assert_concatenates(full.out(), leg.out(), leg2.out(), "observables.csv");
}

/// CLI resilience, D-3, Y-1 (M12 test 3, signal, `[dynamics]`): SIGTERM during production step 8 of the TRPMD water run
/// (cycle 6): exit code 143, checkpoint.bin at the cycle end 12; `--restart` to 30 gives the
/// uninterrupted checkpoint.bin and correlations.csv, and observables.csv, segments.csv and
/// segment_c_vv.csv of the legs concatenate to the uninterrupted files.
#[test]
fn sigterm_dynamics_checkpoints_at_cycle_end() {
    let t = |p: &Path| water_dynamics(p);
    let full = full_run(&t);
    let r = signalled_run(&t, request_in_production_step(10, 8), &[SIGTERM]);
    let leg = &r.leg;
    assert_caught(r.status, &r.stderr, SIGTERM, leg, &full, 12);
    let leg2 = restart_run(&t, &leg.out().join("checkpoint.bin"));
    for f in ["checkpoint.bin", "correlations.csv"] {
        assert_eq!(
            bytes(&leg2.out().join(f)),
            bytes(&full.out().join(f)),
            "{f}"
        );
    }
    for f in ["observables.csv", "segments.csv", "segment_c_vv.csv"] {
        assert_concatenates(full.out(), leg.out(), leg2.out(), f);
    }
}

/// CLI resilience (M12 test 3, decision 2: SIGINT handled like SIGTERM): SIGINT during production step 13 of the
/// plain water run: exit code 130 and checkpoint.bin at step 13.
#[test]
fn sigint_plain_pimd() {
    let t = |p: &Path| water_plain(p, 25);
    let full = full_run(&t);
    let r = signalled_run(&t, request_in_production_step(10, 13), &[SIGINT]);
    assert_caught(r.status, &r.stderr, SIGINT, &r.leg, &full, 13);
}

/// CLI resilience (brief "Clarifications": interrupted during equilibration: `Err`, exit 128 + sig): SIGTERM
/// during equilibration step 3: exit code 143, stderr names the signal, and no checkpoint.bin.
#[test]
fn sigterm_during_equilibration() {
    let t = |p: &Path| water_plain(p, 10);
    let r = signalled_run(&t, request_in_equilibration_step(3), &[SIGTERM]);
    let (st, err) = (r.status, &r.stderr);
    assert_eq!(st.signal(), None, "killed by signal: {err}");
    assert_eq!(st.code(), Some(143), "exit code: {err}");
    assert!(err.contains("signal 15"), "{err}");
    assert!(!r.leg.out().join("checkpoint.bin").exists());
}

/// CLI resilience (brief "Clarifications": the handler restores `SIG_DFL`, "so a second signal kills the process
/// immediately even if blocked in a syscall"): two SIGTERMs 300 ms apart while the process waits
/// for the forces of equilibration step 3: the first is caught (the process is still running 300 ms
/// later), the second terminates it (killed by SIGTERM, no exit code), and no checkpoint.bin is
/// written.
#[test]
fn second_signal_kills() {
    let t = |p: &Path| water_plain(p, 10);
    let r = signalled_run(&t, request_in_equilibration_step(3), &[SIGTERM, SIGTERM]);
    assert!(r.alive_after_first, "the first SIGTERM was not caught");
    assert_eq!(
        r.status.signal(),
        Some(SIGTERM),
        "status {:?}: {}",
        r.status,
        r.stderr
    );
    assert!(!r.leg.out().join("checkpoint.bin").exists());
}
