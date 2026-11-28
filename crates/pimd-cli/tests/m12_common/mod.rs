//! Test-only helpers for the M12 CLI tests (MILESTONE_12; SPEC Y-4, Y-6, Y-7, D-2, D-3).
//!
//! - Fingerprints of outputs written by `pimd-rs` built at 6af6459 (`milestone-12` before any M12
//!   code; M11 merged), for the "unchanged bitwise" requirements.
//! - `reference_pacmd_momenta`: the PA-CMD cycle of Y-7 as a plain loop (as the locked
//!   `pacmd_common::reference_pacmd`, from the SPEC and M7b brief, on library code), returning the
//!   bead momenta at every recorded production step.
//! - `t_est_dynamical` / `t_est_physical`: the Y-6 kinetic temperature by hand (RP-4 matrix and
//!   Y-6 mass factors written from the SPEC in `pacmd_common`), and the bead-space M4 formula.
//! - Trigger clients: the toy-model mock i-PI clients of the M5 tests with a hook that runs once,
//!   on the k-th `POSDATA` request, before the reply (used to set a stop flag or send a signal at
//!   a known point of a run).
#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

use pimd_cli::Config;
use pimd_core::units::K_B_HARTREE_PER_KELVIN;
use pimd_core::{Beads, Rng};
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, Thermostat};
use pimd_potentials::LennardJones;

use crate::common::{bytes, initial_state, lj_params, mock, water_toml};
use crate::pacmd_common::{omega_lambda, ref_mass_factors, ref_matrix};

/// 64-bit FNV-1a of observables.csv written by `pimd-rs` built at 6af6459 for `common::BASE`
/// (plain PIMD, 1 424 bytes), `dyn_common::CLUSTER` + `DYN_RPMD` (3 120 bytes) and + `DYN_TRPMD`
/// (3 103 bytes): `pimd-rs <config>.toml --out <dir>`, recorded 2026-11-28. (The checkpoint.bin
/// of the same runs hash to the recorded cf79a4d and e6008c9 values.)
pub const BASE_OBS_FNV1A_6AF6459: u64 = 0x0393_f60a_135a_3ac5;
pub const CLUSTER_RPMD_OBS_FNV1A_6AF6459: u64 = 0xd5ce_18b8_0405_bd5d;
pub const CLUSTER_TRPMD_OBS_FNV1A_6AF6459: u64 = 0xdf09_98b4_3c6e_5015;

/// The same 6af6459 run of `CLUSTER` + `pacmd_common::DYN_PACMD`: FNV-1a of observables.csv with
/// its fifth column (`t_est_k`) removed from every line, header included (`without_column(.., 4)`;
/// 19 lines), and of checkpoint.bin (2 672 bytes), segments.csv (178) and correlations.csv (628).
pub const CLUSTER_PACMD_OBS_NO_T_FNV1A_6AF6459: u64 = 0x6b58_3017_1978_b99d;
pub const CLUSTER_PACMD_FNV1A_6AF6459: [u64; 3] = [
    0xb04e_902f_01f9_1b78,
    0x0cd5_df5e_f0ea_f000,
    0xfe75_e73d_dee7_3ff2,
];

/// `text` with the comma-separated field `col` (0-based) removed from every line, each line
/// ending in `\n`.
pub fn without_column(text: &str, col: usize) -> String {
    text.lines()
        .map(|l| {
            let f: Vec<&str> = l
                .split(',')
                .enumerate()
                .filter(|(k, _)| *k != col)
                .map(|x| x.1)
                .collect();
            f.join(",") + "\n"
        })
        .collect()
}

/// The production step stored in a checkpoint (MILESTONE_4 layout: magic, version, hash, P, N,
/// then the step, u64 little-endian at bytes 40..48).
pub fn ckpt_step(path: &Path) -> usize {
    let b = bytes(path);
    u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize
}

/// Asserts that `leg1/<f>` followed by `leg2/<f>` without its first (header) line is byte for byte
/// `full/<f>`, and that both legs hold more than the header.
pub fn assert_concatenates(full: &Path, leg1: &Path, leg2: &Path, f: &str) {
    let (a, b, w) = (
        bytes(&leg1.join(f)),
        bytes(&leg2.join(f)),
        bytes(&full.join(f)),
    );
    let nl = b
        .iter()
        .position(|&c| c == b'\n')
        .expect("leg 2: no header line");
    let first = a
        .iter()
        .position(|&c| c == b'\n')
        .expect("leg 1: no header line");
    assert_eq!(a[..=first], b[..=nl], "{f}: headers differ");
    assert!(a.len() > first + 1, "{f}: leg 1 wrote no rows");
    assert!(b.len() > nl + 1, "{f}: leg 2 wrote no rows");
    let mut joined = a.clone();
    joined.extend_from_slice(&b[nl + 1..]);
    assert!(
        joined == w,
        "{f}: the two legs do not concatenate to the uninterrupted file\nleg1:\n{}\nleg2:\n{}\nfull:\n{}",
        String::from_utf8_lossy(&a),
        String::from_utf8_lossy(&b),
        String::from_utf8_lossy(&w)
    );
}

/// The bead momenta after every recorded production step s (s % stride == 0, after the step) of
/// a PA-CMD config, as a plain loop (Y-7 = Y-1 with the Y-6 masses for the whole run): one
/// `Rng::from_seed(seed)` for the M4/M5 initial state; the initial momenta replaced by the
/// amended Y-2 draw (Q32: `resample_momenta` with Ω from a fresh `Rng::from_seed(seed)`, checked
/// against the hand-written draw by the locked `pacmd_common::reference_pacmd`); `n_equil`
/// PILE-L(τ_0) steps; then cycles of `decorrelation_steps` PILE-L(τ_0) steps, the amended Y-2
/// redraw and `segment_steps` steps with `Trpmd { λ }`, production steps counted from 1.
pub fn reference_pacmd_momenta(cfg: &Config) -> Vec<(usize, Beads)> {
    let s = &cfg.sampling;
    let dy = cfg.dynamics.as_ref().expect("[dynamics] config");
    let (omega, lambda) = omega_lambda(cfg);
    let mut rng = Rng::from_seed(s.seed);
    let state = initial_state(cfg, &mut rng);
    let sampling = Thermostat::PileL { tau0: Some(s.tau0) };
    let ig = RingPolymerIntegrator::new(s.dt, s.beta, s.n_beads, sampling)
        .unwrap()
        .with_adiabatic_frequency(omega)
        .unwrap();
    let pot = LennardJones::new(lj_params(cfg)).unwrap();
    let mut sim = RingPolymerSim::new(state, cfg.system.cell, ig, Box::new(pot)).unwrap();
    sim.resample_momenta(&mut Rng::from_seed(s.seed));
    for _ in 0..s.n_equil {
        sim.step(&mut rng).unwrap();
    }
    let c = dy.decorrelation_steps + dy.segment_steps;
    assert_eq!(s.n_steps % c, 0);
    let mut out = Vec::new();
    let mut step = 0;
    let mut advance = |sim: &mut RingPolymerSim, rng: &mut Rng, out: &mut Vec<(usize, Beads)>| {
        sim.step(rng).unwrap();
        step += 1;
        if step % s.stride == 0 {
            out.push((step, sim.state().p.clone()));
        }
    };
    for _ in 0..s.n_steps / c {
        sim.set_thermostat(sampling).unwrap();
        for _ in 0..dy.decorrelation_steps {
            advance(&mut sim, &mut rng, &mut out);
        }
        sim.resample_momenta(&mut rng);
        sim.set_thermostat(Thermostat::Trpmd { lambda }).unwrap();
        for _ in 0..dy.segment_steps {
            advance(&mut sim, &mut rng, &mut out);
        }
    }
    out
}

/// Y-6 by hand, in K: k_B T_est = (1/(3 N P²)) Σ_k Σ_i |p̃_{k,i}|²/(m_i s_k), p̃_k = Σ_j C_{jk} p_j
/// (RP-4 matrix of the test), s from `ref_mass_factors`.
pub fn t_est_dynamical(p: &Beads, masses: &[f64], s: &[f64]) -> f64 {
    let (nb, n) = (p.n_beads(), p.n_atoms());
    let c = ref_matrix(nb);
    let mut acc = 0.0;
    for k in 0..nb {
        for i in 0..n {
            for d in 0..3 {
                let pt: f64 = (0..nb).map(|j| c[j * nb + k] * p.get(j, i)[d]).sum();
                acc += pt * pt / (masses[i] * s[k]);
            }
        }
    }
    acc / (3.0 * n as f64 * (nb * nb) as f64) / K_B_HARTREE_PER_KELVIN
}

/// The M4 bead-space formula, in K: k_B T_est = Σ_{j,i} |p_{j,i}|²/m_i / (3 N P²).
pub fn t_est_physical(p: &Beads, masses: &[f64]) -> f64 {
    let (nb, n) = (p.n_beads(), p.n_atoms());
    let mut acc = 0.0;
    for j in 0..nb {
        for i in 0..n {
            let v = p.get(j, i);
            acc += (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / masses[i];
        }
    }
    acc / (3.0 * n as f64 * (nb * nb) as f64) / K_B_HARTREE_PER_KELVIN
}

/// Y-6 mass factors of a PA-CMD config (by hand, `pacmd_common::ref_mass_factors`).
pub fn mass_factors(cfg: &Config) -> Vec<f64> {
    let (omega, _) = omega_lambda(cfg);
    ref_mass_factors(cfg.sampling.n_beads, cfg.sampling.beta, omega)
}

/// The gas-phase water of `common::water_toml` (P = 4, n_equil = 10, n_steps = 30, stride 5,
/// trajectory every 10) on one toy-model socket client at the Unix socket `path`, with the
/// checkpoint interval set to `checkpoint_every`.
pub fn water_plain(path: &Path, checkpoint_every: usize) -> String {
    water_toml(&format!("unix:{}", path.display()), 1).replace(
        "checkpoint_every = 10",
        &format!("checkpoint_every = {checkpoint_every}"),
    )
}

/// `water_plain` with a TRPMD `[dynamics]` cycle of 2 + 4 = 6 steps (corr_stride 2, L = 3,
/// n_lags 3; n_steps 30 = 5 cycles), checkpoints every 12 steps, per-segment correlation output
/// on (`segment_correlations = true`).
pub fn water_dynamics(path: &Path) -> String {
    let t = water_plain(path, 12).replace(
        "checkpoint_every = 12",
        "checkpoint_every = 12\nsegment_correlations = true",
    );
    format!(
        "{t}\n[dynamics]\nmethod = \"trpmd\"\ntrpmd_lambda = 0.5\ndecorrelation_steps = 2\n\
         segment_steps = 4\ncorr_stride = 2\nn_lags = 3\n"
    )
}

/// Requests per evaluation of the water runs (P = 4 beads, one client).
pub const WATER_REQ_PER_EVAL: usize = 4;

/// The 0-based `POSDATA` request index of the first bead of the evaluation inside production
/// step `s` (1-based) of a fresh water run: evaluation 0 initialises (I-3), evaluations
/// 1 … n_equil are the equilibration steps, evaluation n_equil + s is production step s.
pub fn request_in_production_step(n_equil: usize, s: usize) -> usize {
    WATER_REQ_PER_EVAL * (n_equil + s)
}

/// The request index of the first bead of equilibration step `e` (1-based).
pub fn request_in_equilibration_step(e: usize) -> usize {
    WATER_REQ_PER_EVAL * e
}

/// One toy-model mock client (`common::toy_clients`) for the Unix socket `path` that calls `hook`
/// once, on its `at`-th `POSDATA` (0-based), before computing and answering it.
pub fn trigger_client(
    path: &Path,
    at: usize,
    hook: Arc<dyn Fn() + Send + Sync>,
) -> JoinHandle<Vec<mock::Log>> {
    let toy = mock::toy_model();
    let count = Arc::new(AtomicUsize::new(0));
    let model: mock::Model = Arc::new(move |r: &mock::Request| {
        if count.fetch_add(1, Ordering::SeqCst) == at {
            hook();
        }
        toy(r)
    });
    mock::spawn_clients(
        mock::Endpoint::Unix(path.to_path_buf()),
        vec![mock::Spec::new(model)],
    )
}
