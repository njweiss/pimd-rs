//! Test-only helpers for the MILESTONE_14 `pimd-cli` tests: configs with `[[restraints]]`, the
//! `config hash` of a run, and an in-process reference run that records every production step.
//! CV values are recomputed with the R-1/R-2 checker of the `pimd-potentials` M14 tests
//! (`cvcheck`, its own minimum image), K_vir,i with E-10 written out here; neither calls the code
//! under test.
#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

#[path = "../../../pimd-potentials/tests/m14_common/mod.rs"]
pub mod cvcheck;

use std::path::Path;

use pimd_cli::{CliError, Config, run};
use pimd_core::{Beads, Rng};
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, Thermostat};
use pimd_potentials::{Cv, LennardJones, RestrainedPotential, Restraint};

use crate::common::{initial_state, lj_params, set, text, tmp};

/// Four neon-like atoms in the gas phase (unequal masses, a non-planar chain about 3.1 Å apart),
/// LJ without a cell, P = 4, 40 production steps, stride 5, checkpoint every 10.
pub const GAS: &str = r#"
[system]
n_atoms = 4
masses_amu = [20.1797, 20.1797, 21.0, 22.0]
positions_angstrom = [[0.0, 0.0, 0.0], [3.1, 0.0, 0.0], [4.1, 2.9, 0.0], [5.6, 4.0, 2.5]]

[potential]
kind = "lj"
epsilon_kelvin = 35.6
sigma_angstrom = 2.749
cutoff_sigma = 2.5
skin_sigma = 0.25
shift = true

[sampling]
temperature_kelvin = 30.0
n_beads = 4
dt_fs = 1.0
tau0_fs = 100.0
n_equil = 10
n_steps = 40
stride = 5
seed = 2024

[output]
checkpoint_every = 10
"#;

/// `config hash` of `GAS` printed by `pimd-rs` built at aed61e1 (main 9a75115 plus M14 docs; no
/// M14 code), i.e. the pre-M14 hash.
pub const GAS_HASH_MAIN: &str = "0xa41df01dcdc05264";

/// `config hash` of `common::BASE` printed by `pimd-rs` built at aed61e1 (pre-M14).
pub const BASE_HASH_MAIN: &str = "0xbc768f3a57024bdf";

/// Harmonic distance restraint, atoms 0–1, 3.2 Å, 2 kcal/(mol·Å²).
pub const DIST: &str = r#"kind = "distance"
atoms = [0, 1]
target_angstrom = 3.2
k_kcal_mol_angstrom2 = 2.0"#;

/// Flat-bottom distance difference |r_02| − |r_13|, 0.5 Å ± 0.1 Å, 1.5 kcal/(mol·Å²).
pub const DIFF: &str = r#"kind = "distance_diff"
atoms = [0, 2, 1, 3]
target_angstrom = 0.5
half_width_angstrom = 0.1
k_kcal_mol_angstrom2 = 1.5"#;

/// Flat-bottom dihedral 0-1-2-3, 60° ± 20°, 0.5 kcal/(mol·rad²).
pub const DIH: &str = r#"kind = "dihedral"
atoms = [0, 1, 2, 3]
target_deg = 60.0
half_width_deg = 20.0
k_kcal_mol_rad2 = 0.5"#;

/// Monitor-only dihedral 3-2-1-0 (k = 0).
pub const MON: &str = r#"kind = "dihedral"
atoms = [3, 2, 1, 0]
target_deg = 0.0
k_kcal_mol_rad2 = 0.0"#;

/// `toml` followed by one `[[restraints]]` table per block.
pub fn with_restraints(toml: &str, blocks: &[&str]) -> String {
    let mut s = toml.to_string();
    for b in blocks {
        s.push_str("\n[[restraints]]\n");
        s.push_str(b);
        s.push('\n');
    }
    s
}

/// The `config hash = …` value of `dir/run.log`.
pub fn hash_line(dir: &Path) -> String {
    text(&dir.join("run.log"))
        .lines()
        .find(|l| l.starts_with("config hash = "))
        .expect("config hash line")
        .trim_start_matches("config hash = ")
        .to_string()
}

/// The config hash `pimd_cli::run` reports for `toml` (run with n_steps = 0, which is outside
/// the hash, MILESTONE_4).
pub fn hash_of(toml: &str) -> String {
    let cfg = crate::common::parse(&set(toml, "sampling", "n_steps", "0"));
    let dir = tmp();
    run(&cfg, dir.path()).unwrap();
    hash_line(dir.path())
}

/// Asserts that `err` names `key`: `Parse` whose message contains it, or `InvalidValue` whose
/// `what` contains it.
pub fn assert_names(err: &CliError, key: &str) {
    let ok = match err {
        CliError::Parse(m) => m.contains(key),
        CliError::InvalidValue { what, .. } => what.contains(key),
        _ => false,
    };
    assert!(ok, "error {err:?} does not name `{key}`");
}

/// Parses `toml`, expecting an error naming `key`.
pub fn rejects(toml: &str, key: &str) {
    match Config::from_toml_str(toml) {
        Ok(c) => panic!("accepted, want an error naming `{key}`: {:?}", c.restraints),
        Err(e) => assert_names(&e, key),
    }
}

/// One production step of the reference run.
pub struct Snap {
    pub step: usize,
    pub q: Beads,
    pub forces: Beads,
}

/// The run of the brief written as a plain loop (as `common::reference_run`): one `Rng`, the
/// initial state of MILESTONE_4/5, PILE-L(τ_0) BAOAB, `RestrainedPotential` around LJ with the
/// config's restraints (MILESTONE_14 decision 1a), `n_equil` steps, then every production step's
/// positions and forces.
pub fn reference_snaps(cfg: &Config) -> Vec<Snap> {
    let s = &cfg.sampling;
    let mut rng = Rng::from_seed(s.seed);
    let state = initial_state(cfg, &mut rng);
    let ig = RingPolymerIntegrator::new(
        s.dt,
        s.beta,
        s.n_beads,
        Thermostat::PileL { tau0: Some(s.tau0) },
    )
    .unwrap();
    let pot = restrained_lj(cfg);
    let mut sim = RingPolymerSim::new(state, cfg.system.cell, ig, Box::new(pot)).unwrap();
    for _ in 0..s.n_equil {
        sim.step(&mut rng).unwrap();
    }
    (1..=s.n_steps)
        .map(|step| {
            sim.step(&mut rng).unwrap();
            Snap {
                step,
                q: sim.state().q.clone(),
                forces: sim.forces().clone(),
            }
        })
        .collect()
}

/// `RestrainedPotential` around the config's LJ with the config's restraints.
pub fn restrained_lj(cfg: &Config) -> RestrainedPotential {
    RestrainedPotential::new(
        Box::new(LennardJones::new(lj_params(cfg)).unwrap()),
        cfg.system.n_atoms,
        cfg.restraints.clone(),
    )
    .unwrap()
}

/// (U_bias in Eh, CV values in bohr or rad) at the centroids of `q` from the R-1/R-2 checker.
pub fn checker_cvs(rs: &[Restraint], q: &Beads, lengths: Option<[f64; 3]>) -> (f64, Vec<f64>) {
    let (p, n) = (q.n_beads(), q.n_atoms());
    let mut x = vec![[0.0; 3]; n];
    for i in 0..n {
        for j in 0..p {
            for d in 0..3 {
                x[i][d] += q.get(j, i)[d];
            }
        }
        x[i] = x[i].map(|v| v / p as f64);
    }
    let mut u = 0.0;
    let mut s = Vec::new();
    for r in rs {
        let (v, delta) = match r.cv {
            Cv::Distance { a, b } => {
                let v = cvcheck::distance(&x, a, b, lengths);
                (v, v - r.target)
            }
            Cv::DistanceDiff { a, b, c, d } => {
                let v = cvcheck::distance(&x, a, b, lengths) - cvcheck::distance(&x, c, d, lengths);
                (v, v - r.target)
            }
            Cv::Dihedral { a, b, c, d } => {
                let v = cvcheck::dihedral(&x, a, b, c, d, lengths);
                (v, cvcheck::wrap_pi(v - r.target))
            }
        };
        u += cvcheck::bias(delta, r.half_width, r.k);
        s.push(v);
    }
    (u, s)
}

/// E-10 written out: K_vir,i = 3/(2β) − (1/(2P)) Σ_j (q_{j,i} − q̄_i)·F_{j,i}, Eh.
pub fn k_vir_atom(q: &Beads, f: &Beads, beta: f64, i: usize) -> f64 {
    let p = q.n_beads();
    let mut c = [0.0; 3];
    for j in 0..p {
        for d in 0..3 {
            c[d] += q.get(j, i)[d] / p as f64;
        }
    }
    let mut s = 0.0;
    for j in 0..p {
        for d in 0..3 {
            s += (q.get(j, i)[d] - c[d]) * f.get(j, i)[d];
        }
    }
    1.5 / beta - s / (2.0 * p as f64)
}

/// Header and numeric rows of a CSV file (every value parsed as f64).
pub fn numeric_csv(path: &Path) -> (String, Vec<Vec<f64>>) {
    let (h, rows) = crate::common::read_csv(path);
    let rows = rows
        .iter()
        .map(|r| {
            r.iter()
                .map(|v| {
                    v.parse::<f64>()
                        .unwrap_or_else(|_| panic!("{}: not a number: {v}", path.display()))
                })
                .collect()
        })
        .collect();
    (h, rows)
}

/// Lines of a CSV file after the header, the header checked against `header`.
pub fn data_lines(path: &Path, header: &str) -> Vec<String> {
    let t = text(path);
    let mut lines = t.lines();
    assert_eq!(lines.next(), Some(header), "{}: header", path.display());
    lines
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}
