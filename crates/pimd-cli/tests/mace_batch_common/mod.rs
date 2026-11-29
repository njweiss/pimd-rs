//! Shared by the tests of `mace_client.py --batch` (MILESTONE_13 "M13b: Required tests" 2; SPEC
//! K-7, K-8): starting the client with `--batch`, driving it through
//! `SocketPotential::with_batch_protocol`, batch configs, and the chunked in-process expectation.
//! Test files that use this module also declare `mod mace_client_common;` (the M10a helpers:
//! systems, tolerances' building blocks, the single-bead `Session`).
#![allow(dead_code)]

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::mace_client_common::{
    ClientOpts, ClientProc, TIMEOUT, adapter, client_script, ml_python, root, socket_config,
};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, Potential};
use pimd_socket::{Address, SocketPotential};
use pimd_torch::{Device, Dtype, MacePotential};

/// Starts the client: `python mace_client.py MODEL --config CONFIG --address unix:SOCK --batch
/// [flags]` (brief "Command lines (M13b)"), from the repository root, stdin closed, stderr to
/// `dir/<tag>.log`.
pub fn spawn_batch(
    opts: &ClientOpts,
    config: &Path,
    sock: &Path,
    dir: &Path,
    tag: &str,
) -> ClientProc {
    let mut cmd = if opts.python.exists() {
        Command::new(&opts.python)
    } else {
        ml_python()
    };
    cmd.current_dir(root())
        .arg(client_script())
        .arg(&opts.model)
        .arg("--config")
        .arg(config)
        .arg("--address")
        .arg(format!("unix:{}", sock.display()))
        .arg("--batch");
    for (flag, v) in [
        ("--backend", opts.backend),
        ("--dtype", opts.dtype),
        ("--device", opts.device),
    ] {
        if let Some(v) = v {
            cmd.arg(flag).arg(v);
        }
    }
    let log = dir.join(format!("{tag}.log"));
    let child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(&log).unwrap())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot start {}: {e}", opts.python.display()));
    ClientProc { child, log }
}

/// `socket_config` with `protocol = "batch"` (and `beads_per_batch = c` when given) in
/// `[potential]` (MILESTONE_13 decision 2).
pub fn batch_config(symbols: &[&str], sock: &Path, k: usize, c: Option<usize>) -> String {
    let text = socket_config(symbols, sock, k);
    let proto = match c {
        None => "protocol = \"batch\"\n".to_string(),
        Some(c) => format!("protocol = \"batch\"\nbeads_per_batch = {c}\n"),
    };
    let out = text.replacen(
        "kind = \"socket\"\n",
        &format!("kind = \"socket\"\n{proto}"),
        1,
    );
    assert_ne!(out, text, "socket_config has no `kind = \"socket\"` line");
    out
}

/// Checks that `text` parses as an engine config with `PotentialConfig::SocketBatch`.
fn check_batch_config(text: &str) {
    let cfg = pimd_cli::Config::from_toml_str(text)
        .unwrap_or_else(|e| panic!("test config rejected by the engine: {e:?}"));
    assert!(
        matches!(cfg.potential, pimd_cli::PotentialConfig::SocketBatch { .. }),
        "test config must be protocol = \"batch\": {:?}",
        cfg.potential
    );
}

/// Writes `batch_config` to `dir/config.toml` (checked to parse as a batch engine config).
pub fn write_batch_config(
    dir: &Path,
    symbols: &[&str],
    sock: &Path,
    k: usize,
    c: Option<usize>,
) -> PathBuf {
    let text = batch_config(symbols, sock, k, c);
    check_batch_config(&text);
    let path = dir.join("config.toml");
    std::fs::write(&path, text).unwrap();
    path
}

/// A batch config whose atoms (symbols and positions, Å) come from `dir/atoms.xyz`, given by
/// its absolute path as `positions_xyz` (K-7); written to `dir/config_xyz.toml`, checked.
pub fn write_batch_config_xyz(
    dir: &Path,
    symbols: &[&str],
    positions_angstrom: &[[f64; 3]],
    sock: &Path,
    k: usize,
    c: Option<usize>,
) -> PathBuf {
    let xyz = dir.join("atoms.xyz");
    let mut t = format!("{}\nMILESTONE_13 M13b test atoms\n", symbols.len());
    for (s, x) in symbols.iter().zip(positions_angstrom) {
        t.push_str(&format!("{s} {} {} {}\n", x[0], x[1], x[2]));
    }
    std::fs::write(&xyz, t).unwrap();
    let inline = batch_config(symbols, sock, k, c);
    let mut text = String::new();
    for line in inline.lines() {
        if line.starts_with("symbols") || line.starts_with("positions_angstrom") {
            continue;
        }
        text.push_str(line);
        text.push('\n');
        if line == "mass_amu = 1.0" {
            text.push_str(&format!("positions_xyz = \"{}\"\n", xyz.display()));
        }
    }
    check_batch_config(&text);
    let path = dir.join("config_xyz.toml");
    std::fs::write(&path, text).unwrap();
    path
}

/// K `--batch` clients of `opts` on a fresh socket, accepted by a `SocketPotential` for
/// `n_atoms` atoms and switched to K-8 with chunk size `c` (chunk m → client m mod K).
pub struct BatchSession {
    pub pot: SocketPotential,
    pub clients: Vec<ClientProc>,
}

impl BatchSession {
    /// Config with inline `symbols` (written to `dir`), socket `dir/k8.sock`.
    pub fn start(
        opts: &ClientOpts,
        symbols: &[&str],
        k: usize,
        c: Option<usize>,
        dir: &Path,
    ) -> BatchSession {
        let sock = dir.join("k8.sock");
        let config = write_batch_config(dir, symbols, &sock, k, c);
        BatchSession::start_with(opts, &config, &sock, symbols.len(), k, c, dir)
    }

    /// Clients reading `config`, socket `sock`, N = `n_atoms`.
    pub fn start_with(
        opts: &ClientOpts,
        config: &Path,
        sock: &Path,
        n_atoms: usize,
        k: usize,
        c: Option<usize>,
        dir: &Path,
    ) -> BatchSession {
        let clients: Vec<ClientProc> = (0..k)
            .map(|m| spawn_batch(opts, config, sock, dir, &format!("client{m}")))
            .collect();
        let address = Address::Unix(sock.to_path_buf());
        let pot = SocketPotential::bind_and_accept(&address, n_atoms, k, TIMEOUT)
            .and_then(|p| p.with_batch_protocol(c))
            .unwrap_or_else(|e| {
                let logs: Vec<String> = clients.iter().map(ClientProc::stderr).collect();
                panic!("batch clients did not connect: {e:?}\nclient stderr: {logs:#?}")
            });
        BatchSession { pot, clients }
    }

    /// Evaluates, panicking with the error and the clients' stderr on failure.
    pub fn eval(&mut self, q: &Beads, cell: Option<&Cell>) -> Evaluation {
        match self.pot.evaluate(q, cell, None) {
            Ok(e) => e,
            Err(e) => {
                let logs: Vec<String> = self.clients.iter().map(ClientProc::stderr).collect();
                panic!("batch socket evaluation failed: {e:?}\nclient stderr: {logs:#?}")
            }
        }
    }

    /// Drops the potential (EXIT to every client, K-6) and checks that every client exits 0.
    pub fn finish(self) {
        let BatchSession { pot, mut clients } = self;
        drop(pot);
        for (k, c) in clients.iter_mut().enumerate() {
            let st = c.wait_for(Duration::from_secs(60));
            assert!(
                st.is_some_and(|s| s.success()),
                "batch client {k} must exit 0 after EXIT, got {st:?}; stderr:\n{}",
                c.stderr()
            );
        }
    }
}

/// The in-process expectation in chunks of `c` beads (P-6 `with_beads_per_graph`; `None` = one
/// graph of all P beads), as the batched client evaluates each K-8 chunk as one graph.
pub fn chunked_adapter(
    export: &Path,
    symbols: &[&str],
    device: Device,
    dtype: Dtype,
    c: Option<usize>,
) -> MacePotential {
    let pot = adapter(export, symbols, device, dtype);
    match c {
        Some(c) => pot
            .with_beads_per_graph(c)
            .unwrap_or_else(|e| panic!("with_beads_per_graph({c}): {e:?}")),
        None => pot,
    }
}
