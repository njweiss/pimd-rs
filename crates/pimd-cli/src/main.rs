//! `pimd-rs <config.toml> --out <dir> [--restart <checkpoint>] [--overwrite]` (MILESTONE_4,
//! MILESTONE_12).
//!
//! On Unix, the first `SIGINT` or `SIGTERM` asks the run to stop: it checkpoints at the next step
//! end (cycle end with `[dynamics]`) and exits with 128 + the signal number; during equilibration
//! it exits the same way without a checkpoint. A second signal terminates the process.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use clap::Parser;
use pimd_cli::{CliError, Config, run_from_checkpoint_until, run_until};

/// Path-integral MD run driver.
#[derive(Parser)]
#[command(name = "pimd-rs", version)]
struct Args {
    /// TOML config file.
    config: PathBuf,
    /// Output directory.
    #[arg(long)]
    out: PathBuf,
    /// Continue from this checkpoint file.
    #[arg(long)]
    restart: Option<PathBuf>,
    /// Run even if the output directory already holds an observables.csv (its outputs are
    /// overwritten).
    #[arg(long)]
    overwrite: bool,
}

/// Set by the signal handler; polled by the run at step or cycle ends.
static STOP: AtomicBool = AtomicBool::new(false);
/// The signal caught (0 if none).
static SIGNAL: AtomicI32 = AtomicI32::new(0);

#[cfg(unix)]
mod signals {
    use std::sync::atomic::Ordering;

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;

    unsafe extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }

    /// Async-signal-safe: atomic stores and `signal`. Restoring `SIG_DFL` for both signals lets
    /// any second signal terminate the process even while it is blocked waiting for a socket
    /// client. `Release` pairs with `Acquire` on `STOP` so `SIGNAL` is visible across threads.
    extern "C" fn on_signal(sig: i32) {
        let _ = super::SIGNAL.compare_exchange(0, sig, Ordering::Relaxed, Ordering::Relaxed);
        super::STOP.store(true, Ordering::Release);
        // SAFETY: `signal` is async-signal-safe; SIG_DFL is a valid disposition.
        unsafe {
            for s in [SIGINT, SIGTERM] {
                signal(s, SIG_DFL);
            }
        }
    }

    pub fn install() {
        let handler = on_signal as extern "C" fn(i32) as usize;
        for sig in [SIGINT, SIGTERM] {
            // SAFETY: `on_signal` only touches atomics and calls `signal`.
            unsafe {
                signal(sig, handler);
            }
        }
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    // Before the config is read or a potential bound, so a refused run touches nothing.
    if !args.overwrite && args.out.join("observables.csv").exists() {
        eprintln!(
            "error: {} already exists; pass --overwrite to replace the outputs in {}",
            args.out.join("observables.csv").display(),
            args.out.display()
        );
        return ExitCode::FAILURE;
    }
    #[cfg(unix)]
    signals::install();
    let result = (|| -> Result<usize, CliError> {
        let text = std::fs::read_to_string(&args.config)?;
        let config = Config::from_toml_str(&text)?;
        let summary = match &args.restart {
            Some(ckpt) => run_from_checkpoint_until(&config, ckpt, &args.out, &STOP)?,
            None => run_until(&config, &args.out, &STOP)?,
        };
        Ok(summary.n_steps)
    })();
    let _ = STOP.load(Ordering::Acquire);
    let sig = SIGNAL.load(Ordering::Relaxed);
    match result {
        Ok(step) if sig != 0 => {
            eprintln!("pimd-rs: caught signal {sig}, checkpointed at step {step}");
            ExitCode::from(128 + sig as u8)
        }
        Ok(_) => ExitCode::SUCCESS,
        Err(e) if sig != 0 => {
            eprintln!("pimd-rs: caught signal {sig}: {e}");
            ExitCode::from(128 + sig as u8)
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
