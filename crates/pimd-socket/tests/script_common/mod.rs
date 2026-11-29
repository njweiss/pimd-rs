//! Helpers for the M13b tests of the Python socket scripts (MILESTONE_13 "M13b: Required tests"
//! 1 and 3): starting a script with the reference interpreter, watching its exit status and
//! stderr, and the raw K-2 / K-8 server of `raw_server.rs`.
//!
//! Interpreter: `PIMD_REF_PYTHON` when set (QUESTIONS.md Q47: any Python with numpy and ase), else
//! the pixi `ref` environment's Python directly when present, else `pixi run -e ref python` (as
//! `bridge.rs` and `ipi_protocol_script.rs`). The thread variables that `ipi_protocol.py` pins are
//! removed from the child's environment, so the module must set them itself.
#![allow(dead_code)]

pub mod raw_server;

use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Accept timeout for script clients: Python start-up and the numpy / ase imports.
pub const START: Duration = Duration::from_secs(60);

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// `crates/pimd-socket/scripts/<name>`.
pub fn script(name: &str) -> PathBuf {
    root().join("crates/pimd-socket/scripts").join(name)
}

/// `crates/pimd-socket/tests/clients/<name>` (test clients, locked with the tests).
pub fn test_client(name: &str) -> PathBuf {
    root().join("crates/pimd-socket/tests/clients").join(name)
}

/// The reference interpreter (see the module doc), working directory the repository root.
pub fn ref_python() -> Command {
    let mut c = if let Some(py) = std::env::var_os("PIMD_REF_PYTHON") {
        Command::new(py)
    } else {
        let py = root().join(".pixi/envs/ref/bin/python");
        if py.exists() {
            Command::new(py)
        } else {
            let mut c = Command::new("pixi");
            c.args(["run", "-e", "ref", "python"]);
            c
        }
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

/// A running script, killed (if still running) on drop; its stderr goes to `log`.
pub struct ClientProc {
    pub child: Child,
    pub log: PathBuf,
}

impl ClientProc {
    /// The client's stderr so far.
    pub fn stderr(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Waits up to `limit` for the process to exit.
    pub fn wait_for(&mut self, limit: Duration) -> Option<ExitStatus> {
        let end = Instant::now() + limit;
        loop {
            if let Some(s) = self.child.try_wait().expect("try_wait") {
                return Some(s);
            }
            if Instant::now() >= end {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Asserts that the process exits within 60 s, with status 0 if `success`, else non-zero.
    pub fn assert_exit(&mut self, success: bool, what: &str) {
        let st = self.wait_for(Duration::from_secs(60));
        assert!(
            st.is_some_and(|s| s.success() == success),
            "{what}: expected {} exit, got {st:?}; stderr:\n{}",
            if success { "a zero" } else { "a non-zero" },
            self.stderr()
        );
    }
}

impl Drop for ClientProc {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            self.child.kill().ok();
        }
        self.child.wait().ok();
    }
}

/// Starts `ref_python() args…` with the extra environment `envs`, stdin closed, stdout discarded,
/// stderr to `dir/<tag>.log`.
pub fn spawn<S: AsRef<OsStr>>(
    args: &[S],
    envs: &[(&str, &OsStr)],
    dir: &Path,
    tag: &str,
) -> ClientProc {
    let log = dir.join(format!("{tag}.log"));
    let mut cmd = ref_python();
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(&log).unwrap())
        .spawn()
        .expect("cannot start the reference Python (PIMD_REF_PYTHON or the pixi ref env)");
    ClientProc { child, log }
}

/// Bitwise equality of two f64 slices.
pub fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
