//! `pimd-rs --overwrite` (MILESTONE_12 required test 3, binary part; decision 3; brief
//! "Clarifications": before parsing the config or binding a potential, refuse to run if
//! `<out>/observables.csv` exists unless `--overwrite` is given, naming `observables.csv` and
//! `--overwrite` on stderr, without touching any file in `<out>`).
//!
//! Expectations: the brief's rule, and a run of the same config into an empty directory (byte for
//! byte the outputs `--overwrite` must produce).

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use common::{BASE, OBS_HEADER, bytes, set, text, tmp};

/// `common::BASE` shortened (n_equil 5, n_steps 10).
fn short() -> String {
    set(
        &set(BASE, "sampling", "n_equil", "5"),
        "sampling",
        "n_steps",
        "10",
    )
}

fn write_config(dir: &Path, toml: &str) -> PathBuf {
    let p = dir.join("config.toml");
    std::fs::write(&p, toml).unwrap();
    p
}

fn pimd_rs(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pimd-rs"))
        .args(args)
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .expect("cannot start pimd-rs")
}

fn run_bin(config: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut a: Vec<&std::ffi::OsStr> = vec![config.as_os_str(), "--out".as_ref(), out.as_os_str()];
    a.extend(extra.iter().map(|s| std::ffi::OsStr::new(*s)));
    pimd_rs(&a)
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// Sorted (name, bytes) of every file in `dir`.
fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                bytes(&e.path()),
            )
        })
        .collect();
    v.sort();
    v
}

/// A directory holding a stale observables.csv and run.log.
fn stale_dir() -> tempfile::TempDir {
    let d = tmp();
    std::fs::write(d.path().join("observables.csv"), "stale observables\n").unwrap();
    std::fs::write(d.path().join("run.log"), "stale log\n").unwrap();
    d
}

/// Asserts the refusal: non-zero exit that is not a panic (101), stderr naming observables.csv and
/// --overwrite, and `out` exactly as before.
fn assert_refused(o: &Output, out: &Path, before: &[(String, Vec<u8>)], what: &str) {
    let err = stderr(o);
    assert!(
        !o.status.success(),
        "{what}: ran into an existing observables.csv"
    );
    assert!(
        o.status.code().is_some_and(|c| c != 101) && !err.contains("panicked"),
        "{what}: must exit with an error, not a panic ({:?}): {err}",
        o.status
    );
    assert!(
        err.contains("observables.csv") && err.contains("--overwrite"),
        "{what}: stderr must name observables.csv and --overwrite: {err}"
    );
    assert_eq!(snapshot(out), before, "{what}: files in --out changed");
}

/// CLI resilience (M12 test 3: "running without `--overwrite` into a directory containing `observables.csv` exits
/// non-zero and leaves `observables.csv` untouched"): for a fresh run and for `--restart`, every
/// file in the directory is unchanged and nothing is added (no checkpoint.bin).
#[test]
fn refuses_existing_observables() {
    let cfgdir = tmp();
    let cfg = write_config(cfgdir.path(), &short());
    let out = stale_dir();
    let before = snapshot(out.path());
    assert_refused(
        &run_bin(&cfg, out.path(), &[]),
        out.path(),
        &before,
        "fresh run",
    );

    let ck = tmp();
    let o = run_bin(&cfg, ck.path(), &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    let ckpt = ck.path().join("checkpoint.bin");
    let restart = run_bin(&cfg, out.path(), &["--restart", ckpt.to_str().unwrap()]);
    assert_refused(&restart, out.path(), &before, "--restart");
}

/// CLI resilience (decision 3, "before parsing/binding potentials"): the check comes first, so a config that does
/// not parse is reported as the existing observables.csv, and a socket config does not bind its
/// address or wait for clients (it returns within 10 s although timeout_s = 30, and creates no
/// socket file).
#[test]
fn check_precedes_parsing_and_binding() {
    let cfgdir = tmp();
    let out = stale_dir();
    let before = snapshot(out.path());
    let garbage = write_config(cfgdir.path(), "this is [not toml\n");
    assert_refused(
        &run_bin(&garbage, out.path(), &[]),
        out.path(),
        &before,
        "bad config",
    );

    let sock = cfgdir.path().join("never.sock");
    let socket_toml = common::water_toml(&format!("unix:{}", sock.display()), 1)
        .replace("timeout_s = 20.0", "timeout_s = 30.0");
    let cfg = write_config(cfgdir.path(), &socket_toml);
    let t0 = Instant::now();
    let o = run_bin(&cfg, out.path(), &[]);
    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "waited for socket clients before the check"
    );
    assert_refused(&o, out.path(), &before, "socket config");
    assert!(!sock.exists(), "bound the socket before the check");
}

/// CLI resilience (M12 test 3: "passing `--overwrite` succeeds"): `--overwrite` runs into the directory with the
/// stale files and writes exactly the outputs of the same run into an empty directory
/// (observables.csv, rdf.csv, checkpoint.bin, run.log byte for byte).
#[test]
fn overwrite_replaces_outputs() {
    let cfgdir = tmp();
    let cfg = write_config(cfgdir.path(), &short());
    let out = stale_dir();
    let o = run_bin(&cfg, out.path(), &["--overwrite"]);
    assert!(o.status.success(), "--overwrite failed: {}", stderr(&o));
    let fresh = tmp();
    let o = run_bin(&cfg, fresh.path(), &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(text(&out.path().join("observables.csv")).starts_with(OBS_HEADER));
    for f in ["observables.csv", "rdf.csv", "checkpoint.bin", "run.log"] {
        assert_eq!(
            bytes(&out.path().join(f)),
            bytes(&fresh.path().join(f)),
            "{f}"
        );
    }
}

/// CLI resilience (decision 3; the guard is only about observables.csv): without `--overwrite` the run proceeds
/// into a directory that does not exist yet, an empty one, and one with other files but no
/// observables.csv; `--overwrite` into a missing directory works too.
#[test]
fn runs_without_existing_observables() {
    let cfgdir = tmp();
    let cfg = write_config(cfgdir.path(), &short());
    let root = tmp();
    let missing = root.path().join("new");
    let missing2 = root.path().join("new2");
    let empty = tmp();
    let other = tmp();
    std::fs::write(other.path().join("run.log"), "old\n").unwrap();
    std::fs::write(other.path().join("notes.txt"), "keep\n").unwrap();
    for (dir, extra) in [
        (missing.as_path(), &[][..]),
        (empty.path(), &[][..]),
        (other.path(), &[][..]),
        (missing2.as_path(), &["--overwrite"][..]),
    ] {
        let o = run_bin(&cfg, dir, extra);
        assert!(
            o.status.success(),
            "{} {extra:?}: {}",
            dir.display(),
            stderr(&o)
        );
        assert!(text(&dir.join("observables.csv")).starts_with(OBS_HEADER));
    }
    assert_eq!(text(&other.path().join("notes.txt")), "keep\n");
}
