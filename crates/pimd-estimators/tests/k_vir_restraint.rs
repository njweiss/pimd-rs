//! MILESTONE_14 required tests 3 ("zero contamination of K_vir,i"): during a live P = 4 PILE-L
//! run of `RestrainedPotential` around `Harmonic` (SPEC R-3), `kinetic_virial_per_atom` with the
//! biased forces the simulation holds equals it with the unbiased `Harmonic` forces at the same
//! positions, to rounding (E-10: a centroid force contributes Σ_j (q_j − q̄)·G = 0).
#![allow(clippy::needless_range_loop)]

use pimd_core::{Beads, Rng};
use pimd_estimators::kinetic_virial_per_atom;
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, RingState, Thermostat};
use pimd_potentials::{Cv, Harmonic, Potential, RestrainedPotential, Restraint};

/// E-10, R-3, RP-3: biased vs unbiased forces give the same K_vir,i at every step of a 3000-step
/// run (4 atoms, unequal masses, all three CV kinds and a flat-bottom wall); the bias forces are
/// checked to be sizeable so the comparison is not trivial.
#[test]
fn centroid_restraints_do_not_contaminate_k_vir() {
    let (beta, p, dt) = (2.0, 4, 0.05);
    let masses = vec![1.0, 2.0, 3.0, 4.0];
    let omega = 0.8;
    let centres = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.5, 2.0, 0.0],
        [4.0, 2.5, 1.5],
    ];
    let rs = vec![
        Restraint {
            cv: Cv::Distance { a: 0, b: 1 },
            target: 1.0,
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
            target: 0.5,
            half_width: 0.1,
            k: 2.0,
        },
        Restraint {
            cv: Cv::Dihedral {
                a: 0,
                b: 1,
                c: 2,
                d: 3,
            },
            target: 2.5,
            half_width: 0.2,
            k: 1.5,
        },
    ];
    let mut rng = Rng::from_seed(1410);
    let mut q = Beads::zeros(p, 4);
    let mut mom = Beads::zeros(p, 4);
    for (i, &m) in masses.iter().enumerate() {
        let sd = (m * p as f64 / beta).sqrt();
        for j in 0..p {
            q.set(j, i, centres[i]);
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
    let ig =
        RingPolymerIntegrator::new(dt, beta, p, Thermostat::PileL { tau0: Some(1.0) }).unwrap();
    let pot = RestrainedPotential::new(
        Box::new(Harmonic::new(masses.clone(), omega).unwrap()),
        4,
        rs,
    )
    .unwrap();
    let mut sim = RingPolymerSim::new(state, None, ig, Box::new(pot)).unwrap();
    let mut plain = Harmonic::new(masses, omega).unwrap();
    let mut max_bias_force: f64 = 0.0;
    for step in 0..3000 {
        sim.step(&mut rng).unwrap();
        let q = &sim.state().q;
        let unbiased = plain.evaluate(q, None, None).unwrap().forces;
        let a = kinetic_virial_per_atom(q, sim.forces(), beta);
        let b = kinetic_virial_per_atom(q, &unbiased, beta);
        for i in 0..4 {
            assert!(
                (a[i] - b[i]).abs() <= 1e-12 * b[i].abs().max(1.0),
                "step {step}, atom {i}: biased {} vs unbiased {}",
                a[i],
                b[i]
            );
        }
        for (x, y) in sim.forces().as_slice().iter().zip(unbiased.as_slice()) {
            max_bias_force = max_bias_force.max((x - y).abs());
        }
    }
    assert!(
        max_bias_force > 0.1,
        "the restraints should exert sizeable forces (max {max_bias_force})"
    );
}
