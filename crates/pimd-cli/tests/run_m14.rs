//! MILESTONE_14 required tests 4 (outputs): `cv.csv` and `k_vir.csv` from `pimd_cli::run`,
//! against an in-process reference run (`m14_common::reference_snaps`: the brief's run with
//! `RestrainedPotential` around LJ, decision 1a) and independent checkers for the CV values (R-1,
//! R-2, with its own minimum image) and K_vir,i (E-10 written out).
//!
//! Formats pinned here (decisions 3a, 4a; Q48):
//! - `cv.csv`: header `step,time_fs,u_bias_eh,cv_<m>_<unit>…` with `<unit>` `angstrom` for
//!   distance and distance_diff and `deg` for dihedral, m the restraint index; one row after every
//!   production step s with s % cv_every == 0 (equilibration never recorded); `time_fs` = s·dt in
//!   fs; `u_bias_eh` = Σ_m U_m(s_m(q̄)) in Eh (not times P); CV values in Å and in degrees in
//!   (−180, 180].
//! - `k_vir.csv`: header `step,time_fs,k_vir_<i>_eh…` in `k_vir_atoms` order; one row at every
//!   recorded step (s % stride == 0, as observables.csv); values K_vir,i (E-10) in Eh with the
//!   run's positions and forces.
//! - `observables.csv` is the brief's (biased) one, bitwise equal to the reference run.
//!
//! Numbers are compared to rel 1e-10 (formatting with `{}` is exact; the conversion and summation
//! order of the implementation may differ in the last bits); steps and headers exactly.

mod common;
mod m14_common;

use std::path::Path;

use common::{BASE, parse, pool, reference_run_with, set, tmp};
use m14_common::{
    DIFF, DIH, DIST, GAS, MON, checker_cvs, k_vir_atom, numeric_csv, reference_snaps,
    restrained_lj, with_restraints,
};
use pimd_cli::{Config, run};
use pimd_core::units::{BOHR_IN_ANGSTROM, FS_IN_ATOMIC_TIME};
use pimd_potentials::Cv;

fn close(a: f64, b: f64, floor: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-10 * b.abs().max(floor),
        "{what}: {a} vs {b}"
    );
}

/// The `cv.csv` header for the config's restraints.
fn cv_header(cfg: &Config) -> String {
    let mut h = "step,time_fs,u_bias_eh".to_string();
    for (m, r) in cfg.restraints.iter().enumerate() {
        let unit = match r.cv {
            Cv::Dihedral { .. } => "deg",
            _ => "angstrom",
        };
        h.push_str(&format!(",cv_{m}_{unit}"));
    }
    h
}

/// Checks `cv.csv`, `k_vir.csv` and `observables.csv` in `dir` against the reference run of `cfg`.
fn check_outputs(cfg: &Config, dir: &Path) {
    let snaps = reference_snaps(cfg);
    let s = &cfg.sampling;
    let lengths = cfg.system.cell.map(|c| c.lengths());
    // observables.csv: bitwise the reference run's (biased energies and forces, decision 1a).
    let refrun = reference_run_with(cfg, Box::new(restrained_lj(cfg)), None);
    let obs = common::observables(dir);
    assert_eq!(obs.len(), refrun.rows.len(), "observables rows");
    for (row, want) in obs.iter().zip(&refrun.rows) {
        assert_eq!(row[0] as usize, want.step);
        for (k, w) in [
            (1, want.e_prim),
            (2, want.e_vir),
            (3, want.v),
            (4, want.t_est),
        ] {
            assert_eq!(
                row[k].to_bits(),
                w.to_bits(),
                "observables step {}: col {k}",
                want.step
            );
        }
    }
    // cv.csv.
    let cv_every = cfg.output.cv_every.expect("restraints configured");
    let (header, rows) = numeric_csv(&dir.join("cv.csv"));
    assert_eq!(header, cv_header(cfg), "cv.csv header");
    let want_steps: Vec<usize> = (1..=s.n_steps).filter(|k| k % cv_every == 0).collect();
    let got_steps: Vec<usize> = rows.iter().map(|r| r[0] as usize).collect();
    assert_eq!(got_steps, want_steps, "cv.csv steps");
    for row in &rows {
        let step = row[0] as usize;
        let snap = &snaps[step - 1];
        assert_eq!(snap.step, step);
        close(
            row[1],
            step as f64 * s.dt / FS_IN_ATOMIC_TIME,
            1.0,
            "time_fs",
        );
        let (u, cvs) = checker_cvs(&cfg.restraints, &snap.q, lengths);
        close(row[2], u, 1e-6, &format!("step {step}: u_bias_eh"));
        assert_eq!(row.len(), 3 + cvs.len());
        for (m, r) in cfg.restraints.iter().enumerate() {
            let (want, what) = match r.cv {
                Cv::Dihedral { .. } => (cvs[m].to_degrees(), "deg"),
                _ => (cvs[m] * BOHR_IN_ANGSTROM, "angstrom"),
            };
            close(
                row[3 + m],
                want,
                1.0,
                &format!("step {step}: cv_{m}_{what}"),
            );
            if what == "deg" {
                assert!(row[3 + m] > -180.0 && row[3 + m] <= 180.0);
            }
        }
    }
    // k_vir.csv.
    let atoms = cfg
        .output
        .k_vir_atoms
        .clone()
        .expect("k_vir_atoms configured");
    let (header, rows) = numeric_csv(&dir.join("k_vir.csv"));
    let mut want_h = "step,time_fs".to_string();
    for i in &atoms {
        want_h.push_str(&format!(",k_vir_{i}_eh"));
    }
    assert_eq!(header, want_h, "k_vir.csv header");
    let want_steps: Vec<usize> = (1..=s.n_steps).filter(|k| k % s.stride == 0).collect();
    let got_steps: Vec<usize> = rows.iter().map(|r| r[0] as usize).collect();
    assert_eq!(got_steps, want_steps, "k_vir.csv steps");
    let scale = 1.5 / s.beta;
    for row in &rows {
        let step = row[0] as usize;
        let snap = &snaps[step - 1];
        close(
            row[1],
            step as f64 * s.dt / FS_IN_ATOMIC_TIME,
            1.0,
            "time_fs",
        );
        assert_eq!(row.len(), 2 + atoms.len());
        for (c, &i) in atoms.iter().enumerate() {
            let want = k_vir_atom(&snap.q, &snap.forces, s.beta, i);
            assert!(
                (row[2 + c] - want).abs() <= 1e-10 * scale,
                "step {step}: k_vir_{i}_eh = {} vs {want}",
                row[2 + c]
            );
        }
    }
}

/// R-1 … R-3, E-10, C-1, decisions 1a, 3a, 4a: gas phase, all CV kinds plus a monitor-only one,
/// `cv_every = 3` (not a multiple of stride 5), `k_vir_atoms = [3, 0]` (order kept).
#[test]
fn gas_phase_outputs() {
    let t = with_restraints(GAS, &[DIST, DIFF, DIH, MON]);
    let t = set(
        &set(&t, "output", "cv_every", "3"),
        "output",
        "k_vir_atoms",
        "[3, 0]",
    );
    let cfg = parse(&t);
    let dir = tmp();
    run(&cfg, dir.path()).unwrap();
    check_outputs(&cfg, dir.path());
}

/// Periodic restraints on `common::BASE` (see `periodic_outputs`).
const PBC_DIST: &str = r#"kind = "distance"
atoms = [0, 3]
target_angstrom = 3.125
k_kcal_mol_angstrom2 = 1.0"#;

const PBC_DIFF: &str = r#"kind = "distance_diff"
atoms = [0, 3, 4, 7]
target_angstrom = 0.0
half_width_angstrom = 0.05
k_kcal_mol_angstrom2 = 1.0"#;

const PBC_DIH: &str = r#"kind = "dihedral"
atoms = [3, 0, 4, 7]
target_deg = 0.0
half_width_deg = 5.0
k_kcal_mol_rad2 = 0.2"#;

/// R-1, C-1, C-2: periodic box (`common::BASE`, 32 atoms on the 4×4×4 lattice of spacing 3.125 Å
/// in a 12.5 Å box). Atoms 0 and 3 are lattice neighbours across the x face (plain difference
/// 9.375 Å, minimum image 3.125 Å), likewise 4 and 7: the distance restraint, the distance
/// difference and the dihedral 3-0-4-7 need the minimum image. Default `cv_every` (= stride),
/// `k_vir_atoms = "all"`.
#[test]
fn periodic_outputs() {
    let t = with_restraints(BASE, &[PBC_DIST, PBC_DIFF, PBC_DIH]);
    let cfg = parse(&set(&t, "output", "k_vir_atoms", "\"all\""));
    assert_eq!(cfg.output.cv_every, Some(5));
    let dir = tmp();
    run(&cfg, dir.path()).unwrap();
    check_outputs(&cfg, dir.path());
    // The first recorded distance is near 3.125 Å, not near the plain-difference 9.375 Å.
    let (_, rows) = numeric_csv(&dir.path().join("cv.csv"));
    assert!((rows[0][3] - 3.125).abs() < 1.0, "cv_0 = {} Å", rows[0][3]);
}

/// R-4, decision 1a: monitor-only restraints (k = 0) leave `observables.csv` byte-identical to
/// the unrestrained run and log U_bias = 0 in `cv.csv`.
#[test]
fn monitor_only_leaves_observables_unchanged() {
    let mon_dist = r#"kind = "distance"
atoms = [1, 3]
target_angstrom = 2.0
k_kcal_mol_angstrom2 = 0.0"#;
    let (plain, mon) = (tmp(), tmp());
    run(&parse(GAS), plain.path()).unwrap();
    let cfg = parse(&with_restraints(GAS, &[MON, mon_dist]));
    run(&cfg, mon.path()).unwrap();
    assert_eq!(
        common::bytes(&plain.path().join("observables.csv")),
        common::bytes(&mon.path().join("observables.csv"))
    );
    let (header, rows) = numeric_csv(&mon.path().join("cv.csv"));
    assert_eq!(header, "step,time_fs,u_bias_eh,cv_0_deg,cv_1_angstrom");
    assert_eq!(rows.len(), 8);
    for r in rows {
        assert_eq!(r[2], 0.0, "u_bias_eh");
    }
}

/// E-10, D-3 (decision 5a): without `[[restraints]]` and `k_vir_atoms` no `cv.csv` or `k_vir.csv` is written;
/// `k_vir_atoms` alone writes `k_vir.csv` (values as E-10) and no `cv.csv`.
#[test]
fn files_only_when_configured() {
    let dir = tmp();
    run(&parse(GAS), dir.path()).unwrap();
    assert!(!dir.path().join("cv.csv").exists());
    assert!(!dir.path().join("k_vir.csv").exists());
    let dir = tmp();
    let cfg = parse(&set(GAS, "output", "k_vir_atoms", "[2]"));
    run(&cfg, dir.path()).unwrap();
    assert!(!dir.path().join("cv.csv").exists());
    let (header, rows) = numeric_csv(&dir.path().join("k_vir.csv"));
    assert_eq!(header, "step,time_fs,k_vir_2_eh");
    let snaps = reference_snaps(&cfg);
    assert_eq!(rows.len(), 8);
    for r in rows {
        let step = r[0] as usize;
        let want = k_vir_atom(
            &snaps[step - 1].q,
            &snaps[step - 1].forces,
            cfg.sampling.beta,
            2,
        );
        assert!((r[2] - want).abs() <= 1e-10 * 1.5 / cfg.sampling.beta);
    }
    // Observables unchanged by k_vir_atoms (an output selector).
    let plain = tmp();
    run(&parse(GAS), plain.path()).unwrap();
    assert_eq!(
        common::bytes(&plain.path().join("observables.csv")),
        common::bytes(&dir.path().join("observables.csv"))
    );
}

/// D-3: `cv.csv`, `k_vir.csv` and `observables.csv` are byte-identical in 1- and 4-thread pools
/// (periodic LJ evaluates in parallel).
#[test]
fn outputs_independent_of_thread_count() {
    let t = set(
        &with_restraints(BASE, &[PBC_DIST, PBC_DIH]),
        "output",
        "k_vir_atoms",
        "\"all\"",
    );
    let cfg = parse(&set(&t, "output", "cv_every", "2"));
    let (a, b) = (tmp(), tmp());
    pool(1).install(|| run(&cfg, a.path()).unwrap());
    pool(4).install(|| run(&cfg, b.path()).unwrap());
    for f in ["observables.csv", "cv.csv", "k_vir.csv", "checkpoint.bin"] {
        assert_eq!(
            common::bytes(&a.path().join(f)),
            common::bytes(&b.path().join(f)),
            "{f}"
        );
    }
}
