//! PA-CMD kinetic temperature in observables.csv (MILESTONE_12 required test 1; SPEC Y-6, Y-7,
//! D-3).
//!
//! Y-6: under PA-CMD, k_B T_est = (1/(3 N P²)) Σ_k Σ_i |p̃_{k,i}|²/(m_i s_k) in normal-mode space
//! with the dynamical masses. Expectations: (i) that formula evaluated by hand in the test
//! (`m12_common::t_est_dynamical`: RP-4 matrix and Y-6 factors written from the SPEC) on the
//! momenta of the plain-loop reference cycle (`m12_common::reference_pacmd_momenta`); (ii) the
//! equipartition value T (normal-mode momenta of variance m_i·s_k·P/β, Y-6, give
//! ⟨|p̃_{k,i}|²/(m_i s_k)⟩ = 3P/β per mode and atom, so ⟨k_B T_est⟩ = 3NP·P/β / (3NP²) = 1/β);
//! (iii) FNV-1a of outputs written by `pimd-rs` built at 6af6459, before M12.
#![allow(clippy::needless_range_loop)]

mod common;
mod dyn_common;
mod m12_common;
mod pacmd_common;

use std::path::Path;

use common::{bytes, mean_and_sigma, observables, parse, pool, set, text, tmp};
use dyn_common::{CLUSTER, DYN_RPMD, DYN_TRPMD, fnv1a};
use m12_common::{
    BASE_OBS_FNV1A_6AF6459, CLUSTER_PACMD_FNV1A_6AF6459, CLUSTER_PACMD_OBS_NO_T_FNV1A_6AF6459,
    CLUSTER_RPMD_OBS_FNV1A_6AF6459, CLUSTER_TRPMD_OBS_FNV1A_6AF6459, mass_factors,
    reference_pacmd_momenta, t_est_dynamical, t_est_physical, without_column,
};
use pacmd_common::DYN_PACMD;
use pimd_cli::{Config, run};

fn with(dynamics: &str) -> String {
    format!("{CLUSTER}{dynamics}")
}

fn run_in(cfg: &Config, dir: &Path) {
    pool(1).install(|| run(cfg, dir)).unwrap();
}

/// Y-6, Y-7 (M12 test 1): every observables.csv row of a PA-CMD run of the 8-atom cluster
/// (P = 4, Ω = 412.5 cm⁻¹, so s_k ≈ 0.04–0.07 ≪ 1) has `t_est_k` equal to the Y-6 formula by hand
/// on the reference cycle's momenta at that step, to 1e-12 relative; and the M4 physical-mass
/// formula on the same momenta differs from it by more than a factor 2 (so the check is not
/// vacuous: T·(1 + Σ_{k≥1} s_k)/P ≈ 0.3 T in expectation). Also with λ = 0.25 and with P = 3
/// (odd P: no (−1)^j column).
#[test]
fn pa_cmd_t_est_uses_dynamical_masses() {
    let lam = with(&DYN_PACMD.replace("cmd_lambda = 1.0", "cmd_lambda = 0.25"));
    let p3 = set(&with(DYN_PACMD), "sampling", "n_beads", "3");
    for toml in [with(DYN_PACMD), lam, p3] {
        let cfg = parse(&toml);
        let dir = tmp();
        run_in(&cfg, dir.path());
        let rows = observables(dir.path());
        let want = reference_pacmd_momenta(&cfg);
        assert_eq!(rows.len(), want.len(), "recorded rows");
        let s = mass_factors(&cfg);
        assert!(s[1..].iter().all(|&x| x < 0.2), "s_k ≪ 1: {s:?}");
        let m = &cfg.system.masses;
        for (r, (step, p)) in rows.iter().zip(&want) {
            assert_eq!(r[0] as usize, *step, "row step");
            let t_dyn = t_est_dynamical(p, m, &s);
            let t_phys = t_est_physical(p, m);
            assert!(
                (r[4] - t_dyn).abs() <= 1e-12 * t_dyn,
                "step {step}: t_est_k {} vs Y-6 {t_dyn} (physical-mass formula {t_phys})",
                r[4]
            );
            assert!(
                t_phys < 0.5 * t_dyn,
                "step {step}: physical {t_phys} vs dynamical {t_dyn}"
            );
        }
    }
}

/// Y-6 (M12 test 1, "non-PA-CMD unchanged"; decision: only `t_est_k` changes): the PA-CMD cluster
/// run's observables.csv without its `t_est_k` column, its checkpoint.bin, segments.csv and
/// correlations.csv hash to the values written by `pimd-rs` at 6af6459.
#[test]
fn pa_cmd_other_outputs_unchanged_since_6af6459() {
    let dir = tmp();
    run_in(&parse(&with(DYN_PACMD)), dir.path());
    let obs = text(&dir.path().join("observables.csv"));
    assert_eq!(
        fnv1a(without_column(&obs, 4).as_bytes()),
        CLUSTER_PACMD_OBS_NO_T_FNV1A_6AF6459,
        "observables.csv outside t_est_k"
    );
    for (f, w) in ["checkpoint.bin", "segments.csv", "correlations.csv"]
        .iter()
        .zip(CLUSTER_PACMD_FNV1A_6AF6459)
    {
        assert_eq!(fnv1a(&bytes(&dir.path().join(f))), w, "{f}");
    }
}

/// Y-6, Y-7 (M12 test 1: "Non-PA-CMD runs (plain PIMD, RPMD, TRPMD) remain bitwise identical"):
/// observables.csv of the M4 neon run (`common::BASE`) and of the M7a RPMD and TRPMD cluster runs
/// hash to the values written by `pimd-rs` at 6af6459 (their t_est_k keeps the bead-space M4
/// formula).
#[test]
fn non_pa_cmd_observables_unchanged_since_6af6459() {
    for (toml, want) in [
        (common::BASE.to_string(), BASE_OBS_FNV1A_6AF6459),
        (with(DYN_RPMD), CLUSTER_RPMD_OBS_FNV1A_6AF6459),
        (with(DYN_TRPMD), CLUSTER_TRPMD_OBS_FNV1A_6AF6459),
    ] {
        let dir = tmp();
        run_in(&parse(&toml), dir.path());
        assert_eq!(
            fnv1a(&bytes(&dir.path().join("observables.csv"))),
            want,
            "observables.csv of\n{toml}"
        );
    }
}

/// Y-6, Y-7 (M12 test 1): over an equilibrated PA-CMD run of the cluster (P = 4, 20 K, 500
/// equilibration steps, then 400 cycles = 7 200 production steps recorded at every step),
/// mean(t_est_k) is T = 20 K (derivation in the module doc) within 5σ plus a discretisation
/// allowance, σ block-averaged (blocks of 72 steps = 4 cycles, and of 288; the larger σ). The M4
/// formula would give ≈ T·(1 + Σ_{k≥1} s_k)/P ≈ 5.9 K, far outside.
///
/// Discretisation allowance 0.1 K (0.5 %). The throwaway reference implementation gave, as
/// mean − T ± σ (same σ method): −0.08 ± 0.11 K (this seed, 777), +0.02 ± 0.12 K and
/// −0.02 ± 0.08 K (seeds 778, 779) at dt = 2 fs; −0.015 ± 0.08 K and −0.024 ± 0.09 K (seeds 777,
/// 778) at dt = 1 fs (1 000 equilibration and 14 400 production steps, decorrelation, segment and
/// corr_stride steps doubled, blocks of 144). No Δt bias is resolved; it is below 0.05 K, a tenth
/// of the 5σ ≈ 0.5 K tolerance.
#[test]
fn pa_cmd_mean_t_est_is_temperature() {
    let t = set(
        &set(
            &set(
                &set(&with(DYN_PACMD), "sampling", "n_equil", "500"),
                "sampling",
                "n_steps",
                "7200",
            ),
            "sampling",
            "stride",
            "1",
        ),
        "output",
        "checkpoint_every",
        "7200",
    );
    let cfg = parse(&t);
    let dir = tmp();
    run_in(&cfg, dir.path());
    let t_est: Vec<f64> = observables(dir.path()).iter().map(|r| r[4]).collect();
    assert_eq!(t_est.len(), 7200);
    let (mean, sigma) = mean_and_sigma(&t_est, 72, "t_est_k");
    let target = 20.0; // temperature_kelvin of CLUSTER
    let tol = 5.0 * sigma + 0.1;
    assert!(
        (mean - target).abs() <= tol,
        "mean t_est_k {mean} K vs T = {target} K (σ = {sigma}, tol {tol})"
    );
    assert!(sigma < 0.3, "σ = {sigma} K: run too short to discriminate");
}
