//! `mace_client.py --batch` with cuEquivariance kernels (MILESTONE_13 "M13b: Required tests" 2,
//! `CHECK_CUEQ=1`; SPEC K-7, K-8, D-1, D-3).
//!
//! Runs only with `CHECK_CUEQ=1` and `CUEQ_PYTHON` naming the Python of a venv with
//! cuequivariance installed out of the repository (as `mace_client_cueq.rs`); otherwise it prints
//! SKIP and passes. Needs CUDA. The client runs with `--batch --backend cueq --device cuda` on
//! `tiny_mace_cueq.model` (Q41; same weights as `tiny_mace_v2_f64.pt`), test system 1, gas phase
//! and box, P = 5, c ∈ {2, None} (chunks (0, 2), (2, 2), (4, 1), or one chunk of 5), K = 1.
//!
//! Expectations: the in-process adapter on the v2 export of the same model, chunked like the
//! client (`with_beads_per_graph(c)`), float64 on the CPU and float32 on CUDA (deterministic).
//! D-3: cueq on CUDA is not bitwise reproducible, so only tolerances are claimed; they are the
//! M10a test 6 tolerances (`mace_client_cueq.rs`), whose argument (same model and edges, other
//! kernels and summation order) is unchanged by batching.
#![cfg(feature = "torch")]

mod mace_batch_common;
mod mace_client_common;

use std::path::PathBuf;

use mace_batch_common::{BatchSession, chunked_adapter};
use mace_client_common::{
    ClientOpts, beads, cell, cueq_model, eval_adapter, lock, max_abs, max_diffs, system1,
    tiny_export,
};
use pimd_torch::{Device, Dtype};

const P: usize = 5;
const CHUNKS: [Option<usize>; 2] = [Some(2), None];

/// The cueq venv's Python, or `None` (with a message) unless CHECK_CUEQ=1 and CUEQ_PYTHON is set.
fn cueq_python() -> Option<PathBuf> {
    if std::env::var("CHECK_CUEQ").as_deref() != Ok("1") {
        eprintln!("SKIP cueq batch client tests: set CHECK_CUEQ=1 and CUEQ_PYTHON (README)");
        return None;
    }
    let Some(py) = std::env::var_os("CUEQ_PYTHON").map(PathBuf::from) else {
        eprintln!("SKIP cueq batch client tests: CHECK_CUEQ=1 but CUEQ_PYTHON is not set");
        return None;
    };
    assert!(py.exists(), "CUEQ_PYTHON={} does not exist", py.display());
    Some(py)
}

/// K-7, K-8, D-3: `--batch --backend cueq --dtype float64 --device cuda` equals the chunked
/// adapter at float64 (CPU), gas phase and box, c ∈ {2, None}: per bead |ΔE| ≤ 1e-11 Eh and
/// |ΔF| ≤ 1e-11 · max|F| + 1e-14 Eh/bohr (M10a test 6).
#[test]
fn cueq_float64_cuda_batch_equals_adapter_float64() {
    let Some(py) = cueq_python() else { return };
    let _g = lock();
    let s = system1();
    let c = cell();
    let gas = beads(&s.cluster, P, 0.2, 161);
    let boxed = beads(&s.boxed, P, 0.2, 162);
    for ch in CHUNKS {
        let mut pot = chunked_adapter(&tiny_export(), &s.symbols, Device::Cpu, Dtype::F64, ch);
        let want = [
            eval_adapter(&mut pot, &gas, None),
            eval_adapter(&mut pot, &boxed, Some(&c)),
        ];
        drop(pot);
        let opts = ClientOpts {
            python: py.clone(),
            model: cueq_model(),
            backend: Some("cueq"),
            dtype: Some("float64"),
            device: Some("cuda"),
        };
        let dir = tempfile::tempdir().unwrap();
        let mut sess = BatchSession::start(&opts, &s.symbols, 1, ch, dir.path());
        let got = [sess.eval(&gas, None), sess.eval(&boxed, Some(&c))];
        sess.finish();
        for (what, g, w) in [("gas", &got[0], &want[0]), ("box", &got[1], &want[1])] {
            let (de, df) = max_diffs(g, w);
            let f_tol = 1e-11 * max_abs(w) + 1e-14;
            eprintln!(
                "cueq f64 c = {ch:?} {what}: max|dE| {de:.3e} Eh, max|dF| {df:.3e} Eh/bohr \
                 (tol {f_tol:.1e})"
            );
            assert!(de <= 1e-11, "c = {ch:?} {what}: |dE| {de:e} Eh");
            assert!(
                df <= f_tol,
                "c = {ch:?} {what}: |dF| {df:e} Eh/bohr > {f_tol:e}"
            );
        }
    }
}

/// K-7, K-8, D-1: `--batch --backend cueq --dtype float32 --device cuda` equals the chunked
/// adapter at float32 on CUDA, gas phase and box, c ∈ {2, None}, to the M10a test 6 float32
/// tolerances: per bead |ΔE| ≤ 2^-16 · max(|E_int|, N eV) and |ΔF| ≤ 2^-16 · (max|F| + 1 eV/Å),
/// with E_int = E − Σ E0 (tiny E0 table −13.6, −1029, −1485, −2042 eV for H, C, N, O;
/// gen_tiny_mace.py).
#[test]
fn cueq_float32_cuda_batch_equals_adapter_float32_cuda() {
    let Some(py) = cueq_python() else { return };
    let _g = lock();
    let s = system1();
    let c = cell();
    let gas = beads(&s.cluster, P, 0.2, 163);
    let boxed = beads(&s.boxed, P, 0.2, 164);
    let e0 = |sym: &str| match sym {
        "H" => -13.6,
        "C" => -1029.0,
        "N" => -1485.0,
        "O" => -2042.0,
        _ => unreachable!(),
    };
    let e0_sum: f64 = s.symbols.iter().map(|x| e0(x)).sum();
    let n = s.symbols.len() as f64;
    let ev = pimd_core::units::HARTREE_IN_EV;
    let tol32 = 2f64.powi(-16);
    for ch in CHUNKS {
        let mut pot = chunked_adapter(&tiny_export(), &s.symbols, Device::Cuda(0), Dtype::F32, ch);
        let want = [
            eval_adapter(&mut pot, &gas, None),
            eval_adapter(&mut pot, &boxed, Some(&c)),
        ];
        drop(pot);
        let opts = ClientOpts {
            python: py.clone(),
            model: cueq_model(),
            backend: Some("cueq"),
            dtype: Some("float32"),
            device: Some("cuda"),
        };
        let dir = tempfile::tempdir().unwrap();
        let mut sess = BatchSession::start(&opts, &s.symbols, 1, ch, dir.path());
        let got = [sess.eval(&gas, None), sess.eval(&boxed, Some(&c))];
        sess.finish();
        for (what, g, w) in [("gas", &got[0], &want[0]), ("box", &got[1], &want[1])] {
            for j in 0..P {
                let e_int = w.energies[j] * ev - e0_sum;
                let e_tol = tol32 * e_int.abs().max(n) / ev;
                let de = (g.energies[j] - w.energies[j]).abs();
                eprintln!(
                    "cueq f32 c = {ch:?} {what} bead {j}: |dE| {de:.3e} Eh (tol {e_tol:.2e})"
                );
                assert!(
                    de <= e_tol,
                    "c = {ch:?} {what} bead {j}: |dE| {de:e} Eh > {e_tol:e}"
                );
            }
            let f_tol = tol32 * (max_abs(w) + pimd_core::units::BOHR_IN_ANGSTROM / ev);
            let (_, df) = max_diffs(g, w);
            eprintln!("cueq f32 c = {ch:?} {what}: max|dF| {df:.3e} Eh/bohr (tol {f_tol:.2e})");
            assert!(
                df <= f_tol,
                "c = {ch:?} {what}: |dF| {df:e} Eh/bohr > {f_tol:e}"
            );
        }
    }
}
