//! MILESTONE_14 required tests 3 ("NVE conservation", SPEC T-3, R-3): `RingPolymerSim` with
//! `Thermostat::Off` and a `RestrainedPotential` (all three CV kinds and an active flat-bottom
//! wall) around `Harmonic` at P = 4 conserves H_P with error O(dt²): the maximum |H_P(t) − H_P(0)|
//! over the same time span drops by about 4 from dt to dt/2. H_P is written out from RP-3 here,
//! with Σ_j E_j from the simulation's energies, which carry P·U_bias(q̄) (R-3).
#![allow(clippy::needless_range_loop)]

use pimd_core::{Beads, Rng};
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, RingState, Thermostat};
use pimd_potentials::{Cv, Harmonic, RestrainedPotential, Restraint};

const BETA: f64 = 2.0;
const P: usize = 4;

/// RP-3: Σ_{j,i} |p|²/(2m) + Σ_{j,i} ½ m ω_P² |q_j − q_{j+1}|² + Σ_j E_j, ω_P = P/β.
fn h_p(sim: &RingPolymerSim) -> f64 {
    let st = sim.state();
    let wp = P as f64 / BETA;
    let mut h = sim.energies().iter().sum::<f64>();
    for j in 0..P {
        for (i, &m) in st.masses.iter().enumerate() {
            let (p, a, b) = (st.p.get(j, i), st.q.get(j, i), st.q.get((j + 1) % P, i));
            for d in 0..3 {
                h += p[d] * p[d] / (2.0 * m) + 0.5 * m * wp * wp * (a[d] - b[d]).powi(2);
            }
        }
    }
    h
}

fn centroids(q: &Beads) -> Vec<[f64; 3]> {
    (0..q.n_atoms())
        .map(|i| {
            let mut c = [0.0; 3];
            for j in 0..q.n_beads() {
                for d in 0..3 {
                    c[d] += q.get(j, i)[d] / q.n_beads() as f64;
                }
            }
            c
        })
        .collect()
}

fn dist(c: &[[f64; 3]], a: usize, b: usize) -> f64 {
    (0..3)
        .map(|d| (c[b][d] - c[a][d]).powi(2))
        .sum::<f64>()
        .sqrt()
}

const CENTRES: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0],
    [2.6, 1.9, 0.0],
    [4.0, 2.4, 1.5],
];

/// Flat-bottom restraint 3: Distance(1, 2) around its initial value 2.0 with w = 0.1.
const FB_TARGET: f64 = 1.992;
const FB_W: f64 = 0.1;

/// (max |H_P − H_P(0)|, steps with the flat-bottom CV outside its wall, steps inside, spread of
/// Σ_j E_j) over a run of total time `t_total` with step `dt`.
fn run(dt: f64, t_total: f64) -> (f64, usize, usize, f64) {
    let masses = vec![1.0, 1.5, 2.0, 2.5];
    let rs = vec![
        Restraint {
            cv: Cv::Distance { a: 0, b: 1 },
            target: 2.2,
            half_width: 0.0,
            k: 3.0,
        },
        Restraint {
            cv: Cv::DistanceDiff {
                a: 0,
                b: 2,
                c: 1,
                d: 3,
            },
            target: 0.6,
            half_width: 0.0,
            k: 2.0,
        },
        Restraint {
            cv: Cv::Dihedral {
                a: 0,
                b: 1,
                c: 2,
                d: 3,
            },
            target: -2.0,
            half_width: 0.0,
            k: 1.0,
        },
        Restraint {
            cv: Cv::Distance { a: 1, b: 2 },
            target: FB_TARGET,
            half_width: FB_W,
            k: 4.0,
        },
    ];
    // Same initial state for every dt: thermal momenta (RP-3) and bead positions spread by 0.1.
    let mut rng = Rng::from_seed(7_14);
    let mut q = Beads::zeros(P, 4);
    let mut mom = Beads::zeros(P, 4);
    for (i, &m) in masses.iter().enumerate() {
        let sd = (m * P as f64 / BETA).sqrt();
        for j in 0..P {
            let c = CENTRES[i];
            q.set(j, i, [0, 1, 2].map(|d| c[d] + 0.1 * rng.normal()));
            mom.set(
                j,
                i,
                [sd * rng.normal(), sd * rng.normal(), sd * rng.normal()],
            );
        }
    }
    let state = RingState {
        q,
        p: mom,
        masses: masses.clone(),
    };
    let ig = RingPolymerIntegrator::new(dt, BETA, P, Thermostat::Off).unwrap();
    let pot =
        RestrainedPotential::new(Box::new(Harmonic::new(masses, 0.3).unwrap()), 4, rs).unwrap();
    let mut sim = RingPolymerSim::new(state, None, ig, Box::new(pot)).unwrap();
    let h0 = h_p(&sim);
    let mut max_dh: f64 = 0.0;
    let (mut outside, mut inside) = (0, 0);
    let (mut e_min, mut e_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let n = (t_total / dt).round() as usize;
    let mut rng = Rng::from_seed(0);
    for _ in 0..n {
        sim.step(&mut rng).unwrap();
        max_dh = max_dh.max((h_p(&sim) - h0).abs());
        let s = dist(&centroids(&sim.state().q), 1, 2);
        if (s - FB_TARGET).abs() > FB_W {
            outside += 1;
        } else {
            inside += 1;
        }
        let e: f64 = sim.energies().iter().sum();
        e_min = e_min.min(e);
        e_max = e_max.max(e);
    }
    (max_dh, outside, inside, e_max - e_min)
}

/// T-3, R-3, I-1, I-2: max |ΔH_P| over t = 40 ħ/Eh at dt = 0.01 and 0.005: ratio within [3, 5]
/// (O(dt²): 4), and small against the energy exchanged with the restraints and the trap (the
/// spread of Σ_j E_j, about 22 Eh; the reference implementation gave max |ΔH_P| ≈ 0.036 and
/// 0.0096 Eh, ratio 3.8). The flat-bottom wall is crossed (steps both inside and outside it).
#[test]
fn h_p_conserved_with_dt_squared_scaling() {
    let (d1, out1, in1, spread) = run(0.01, 40.0);
    let (d2, _, _, _) = run(0.005, 40.0);
    assert!(
        out1 > 0 && in1 > 0,
        "flat bottom not exercised: {out1} outside, {in1} inside"
    );
    assert!(
        spread > 0.5,
        "potential energy should vary substantially, spread {spread}"
    );
    assert!(
        d1 < 5e-3 * spread,
        "max |dH| = {d1:e} at dt = 0.01 vs spread {spread}"
    );
    let ratio = d1 / d2;
    assert!(
        (3.0..=5.0).contains(&ratio),
        "max |dH|: {d1:e} (dt) / {d2:e} (dt/2) = {ratio}, want about 4"
    );
}
