//! MILESTONE_14 required tests 3 ("exact P-independent centroid distribution", SPEC R-3): two
//! free atoms (`Harmonic` with ω = 0) with a harmonic centroid `Distance` restraint, sampled with
//! PILE-L BAOAB at P = 1 and P = 8, reproduce the exact ⟨(d − d₀)²⟩ of the centroid distance.
//!
//! Exact reference. For free particles the RP-3 weight factorises into the centroids q̄ and the
//! internal normal modes (RP-4/RP-5: the springs involve only k ≥ 1); the bias enters H_P as
//! P·U(q̄) (R-3) at β/P, i.e. as exp(−β U(q̄)) for every P. The centroid separation r = q̄_b − q̄_a
//! therefore has density ∝ exp(−β k (|r| − d₀)²/2) in 3D, and d = |r| has density
//! ∝ d² exp(−β k (d − d₀)²/2) on d > 0. ⟨(d − d₀)²⟩ is computed below by composite Simpson
//! quadrature (deterministic; 20 000 intervals on [0, d₀ + 14σ], σ = 1/√(βk), error < 1e-12).
//! A missing or extra factor of P in the centroid force changes the effective k to k·P^{±1}, i.e.
//! the variance by about a factor 8 at P = 8.
//!
//! Tolerance (WORKFLOW): 5σ of the block-averaged mean (blocks of 1000 steps, checked against
//! 4000) plus a Δt-bias allowance of 1 % (validated at dt and dt/2 with the reference
//! implementation: bias below a third of the tolerance).
#![allow(clippy::needless_range_loop)]

use pimd_core::{Beads, Rng};
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, RingState, Thermostat};
use pimd_potentials::{Cv, Harmonic, RestrainedPotential, Restraint};

/// ⟨(d − d₀)²⟩ for the density ∝ d² exp(−βk(d − d₀)²/2), d > 0 (module doc).
fn exact_msd(beta: f64, k: f64, d0: f64) -> f64 {
    let sigma = 1.0 / (beta * k).sqrt();
    let (lo, hi) = (0.0, d0 + 14.0 * sigma);
    let n = 20_000;
    let h = (hi - lo) / n as f64;
    let w = |d: f64| d * d * (-0.5 * beta * k * (d - d0) * (d - d0)).exp();
    let (mut z, mut m) = (0.0, 0.0);
    for s in 0..=n {
        let d = lo + s as f64 * h;
        let c = if s == 0 || s == n {
            1.0
        } else if s % 2 == 1 {
            4.0
        } else {
            2.0
        };
        z += c * w(d);
        m += c * w(d) * (d - d0) * (d - d0);
    }
    m / z
}

/// Block-averaged mean and σ: blocks of `len`, checked against blocks of `4·len` (σ_4 ≤ 1.5 σ_1),
/// the larger σ returned.
fn mean_and_sigma(x: &[f64], len: usize) -> (f64, f64) {
    let block = |len: usize| {
        let nb = x.len() / len;
        assert!(nb >= 20, "too few blocks: {nb}");
        let means: Vec<f64> = (0..nb)
            .map(|b| x[b * len..(b + 1) * len].iter().sum::<f64>() / len as f64)
            .collect();
        let m = means.iter().sum::<f64>() / nb as f64;
        let var = means.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (nb - 1) as f64;
        (m, (var / nb as f64).sqrt())
    };
    let (m, s1) = block(len);
    let (_, s4) = block(4 * len);
    assert!(
        s4 <= 1.5 * s1,
        "block length {len} too short ({s1:e} vs {s4:e})"
    );
    (m, s1.max(s4))
}

/// Samples (d − d₀)² of the centroid distance after every step.
fn sample(p: usize, dt: f64, n_steps: usize, seed: u64, beta: f64, k: f64, d0: f64) -> Vec<f64> {
    let masses = vec![1.0, 1.0];
    let mut rng = Rng::from_seed(seed);
    let mut q = Beads::zeros(p, 2);
    let mut mom = Beads::zeros(p, 2);
    for i in 0..2 {
        let sd = (masses[i] * p as f64 / beta).sqrt();
        for j in 0..p {
            q.set(j, i, [d0 * i as f64, 0.0, 0.0]);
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
        RingPolymerIntegrator::new(dt, beta, p, Thermostat::PileL { tau0: Some(0.7) }).unwrap();
    let pot = RestrainedPotential::new(
        Box::new(Harmonic::new(masses, 0.0).unwrap()),
        2,
        vec![Restraint {
            cv: Cv::Distance { a: 0, b: 1 },
            target: d0,
            half_width: 0.0,
            k,
        }],
    )
    .unwrap();
    let mut sim = RingPolymerSim::new(state, None, ig, Box::new(pot)).unwrap();
    for _ in 0..2000 {
        sim.step(&mut rng).unwrap();
    }
    let mut out = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        sim.step(&mut rng).unwrap();
        // Centroids written out (mean over beads), independently of the code under test.
        let q = &sim.state().q;
        let mut r = [0.0; 3];
        for j in 0..p {
            let (a, b) = (q.get(j, 0), q.get(j, 1));
            for d in 0..3 {
                r[d] += (b[d] - a[d]) / p as f64;
            }
        }
        let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        out.push((dist - d0) * (dist - d0));
    }
    out
}

fn check(p: usize, seed: u64) {
    let (beta, k, d0, dt) = (1.0, 1.0, 4.0, 0.05);
    let exact = exact_msd(beta, k, d0);
    let x = sample(p, dt, 100_000, seed, beta, k, d0);
    let (mean, sigma) = mean_and_sigma(&x, 1000);
    let tol = 5.0 * sigma + 0.01 * exact;
    assert!(
        (mean - exact).abs() <= tol,
        "P = {p}: <(d - d0)^2> = {mean} +- {sigma}, exact {exact}, tol {tol}"
    );
}

/// R-3, RP-6, T-1: P = 1, the classical restrained distribution.
#[test]
fn centroid_distance_distribution_p1() {
    check(1, 2024);
}

/// R-3, RP-3, T-1: P = 8, the same exact centroid distribution (no factor of P in it).
#[test]
fn centroid_distance_distribution_p8() {
    check(8, 2025);
}

/// R-3 (checker): the quadrature against a closed form: for d₀ ≫ σ the cut at d = 0 is negligible (e^{−800} at
/// d₀ = 40σ) and, with x = d − d₀ Gaussian of variance σ², ⟨x²(d₀ + x)²⟩/⟨(d₀ + x)²⟩ =
/// (d₀²σ² + 3σ⁴)/(d₀² + σ²). σ = 1, d₀ = 40: 1603/1601.
#[test]
fn quadrature_matches_closed_form() {
    let v = exact_msd(1.0, 1.0, 40.0);
    assert!((v - 1603.0 / 1601.0).abs() < 1e-10, "{v}");
}
