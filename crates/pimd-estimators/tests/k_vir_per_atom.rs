//! MILESTONE_14 required tests 1: `kinetic_virial_per_atom` (SPEC E-10). Expectations come from
//! hand values, from the merged E-2 estimator `kinetic_virial` (the per-atom values must sum to
//! it), from the exact finite-P harmonic result (E-9 resolved per atom, derived below) and from
//! invariances stated in E-10.
#![allow(clippy::needless_range_loop)]

mod common;

use common::mean_and_sigma;
use pimd_core::{Beads, Cell, Rng};
use pimd_estimators::{kinetic_virial, kinetic_virial_per_atom};
use pimd_integrators::{RingPolymerIntegrator, RingPolymerSim, RingState, Thermostat};
use pimd_potentials::{Evaluation, Potential, PotentialError};

/// SplitMix64 (Steele, Lea, Flood 2014): seeded, deterministic, test-only.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn beads(&mut self, p: usize, n: usize, lo: f64, hi: f64) -> Beads {
        let data = (0..p * n * 3).map(|_| self.range(lo, hi)).collect();
        Beads::from_vec(p, n, data).unwrap()
    }
}

/// Σ_j |(q_{j,i} − q̄_i)·F_{j,i}| / (2P) + 3/(2β) for atom i: the scale of the rounding error.
fn scale(q: &Beads, f: &Beads, beta: f64, i: usize) -> f64 {
    let c = q.centroid();
    let p = q.n_beads();
    let mut s = 0.0;
    for j in 0..p {
        for d in 0..3 {
            s += ((q.get(j, i)[d] - c[i][d]) * f.get(j, i)[d]).abs();
        }
    }
    s / (2.0 * p as f64) + 1.5 / beta
}

/// E-10 on hand values, P = 2, N = 2, β = 0.5 (3/(2β) = 3):
/// atom 0: q = (1,0,0), (−1,0,0), q̄ = 0, F = (2,0,0), (−4,0,0): Σ_j (q − q̄)·F = 2 + 4 = 6,
/// K_0 = 3 − 6/(2·2) = 1.5;
/// atom 1: q = (0,1,2), (0,3,2), q̄ = (0,2,2), F = (0,5,0), (0,1,0): Σ = −5 + 1 = −4,
/// K_1 = 3 + 4/4 = 4.
#[test]
fn hand_values() {
    let q = Beads::from_vec(2, 2, vec![1., 0., 0., 0., 1., 2., -1., 0., 0., 0., 3., 2.]).unwrap();
    let f = Beads::from_vec(2, 2, vec![2., 0., 0., 0., 5., 0., -4., 0., 0., 0., 1., 0.]).unwrap();
    let k = kinetic_virial_per_atom(&q, &f, 0.5);
    assert_eq!(k.len(), 2);
    assert!((k[0] - 1.5).abs() < 1e-14, "K_0 = {}", k[0]);
    assert!((k[1] - 4.0).abs() < 1e-14, "K_1 = {}", k[1]);
}

/// E-10, E-2: Σ_i K_vir,i equals `kinetic_virial` to rounding, for random positions and forces of
/// both signs, P ∈ {1, 2, 3, 4, 8}, N ∈ {1, 3, 7}, two temperatures.
#[test]
fn sum_matches_kinetic_virial() {
    let mut rng = SplitMix64(10);
    for p in [1, 2, 3, 4, 8] {
        for n in [1, 3, 7] {
            for beta in [0.5, 1500.0] {
                let q = rng.beads(p, n, -3.0, 5.0);
                let f = rng.beads(p, n, -2.0, 2.0);
                let k = kinetic_virial_per_atom(&q, &f, beta);
                assert_eq!(k.len(), n, "P = {p}, N = {n}: length");
                let total: f64 = k.iter().sum();
                let want = kinetic_virial(&q, &f, beta);
                let sc: f64 = (0..n).map(|i| scale(&q, &f, beta, i)).sum();
                assert!(
                    (total - want).abs() <= 1e-13 * sc,
                    "P = {p}, N = {n}, beta = {beta}: sum {total} vs K_vir {want}"
                );
            }
        }
    }
}

/// E-10, RP-6: at P = 1 every atom has K_vir,i = 3/(2β) (q = q̄, so the virial term vanishes),
/// whatever the forces.
#[test]
fn p1_is_three_over_two_beta() {
    let mut rng = SplitMix64(11);
    for beta in [0.25, 1.0, 3157.0] {
        let q = rng.beads(1, 5, -4.0, 4.0);
        let f = rng.beads(1, 5, -1e6, 1e6);
        let want = 3.0 / (2.0 * beta);
        for (i, k) in kinetic_virial_per_atom(&q, &f, beta).iter().enumerate() {
            assert!(
                (k - want).abs() <= 4.0 * f64::EPSILON * want,
                "beta = {beta}, atom {i}: {k} vs {want}"
            );
        }
    }
}

/// E-10: adding an arbitrary force G_i to every bead of atom i (a pure centroid force, as a
/// centroid restraint adds, R-3) changes K_vir,i only by rounding: Σ_j (q_{j,i} − q̄_i)·G_i = 0.
#[test]
fn invariant_under_centroid_force() {
    let mut rng = SplitMix64(12);
    for p in [2, 4, 8] {
        let n = 4;
        let q = rng.beads(p, n, 10.0, 20.0);
        let f = rng.beads(p, n, -1.0, 1.0);
        let mut g = f.clone();
        for i in 0..n {
            let extra = [0, 1, 2].map(|_| rng.range(-50.0, 50.0));
            for j in 0..p {
                let v = f.get(j, i);
                g.set(j, i, [0, 1, 2].map(|d| v[d] + extra[d]));
            }
        }
        let (a, b) = (
            kinetic_virial_per_atom(&q, &f, 2.0),
            kinetic_virial_per_atom(&q, &g, 2.0),
        );
        for i in 0..n {
            // Rounding of Σ_j (q − q̄) is ~ε·P·|q| ≈ 1e-14; times |G| ≤ 87, over 2P.
            assert!(
                (a[i] - b[i]).abs() <= 1e-11,
                "P = {p}, atom {i}: {} vs {}",
                a[i],
                b[i]
            );
        }
    }
}

/// E-10, Q4 ("panics on mismatched shapes"): forces with another bead count panic, with a message
/// naming the shapes (as `kinetic_virial`'s; Q48).
#[test]
#[should_panic(expected = "shape")]
fn bead_count_mismatch_panics() {
    kinetic_virial_per_atom(&Beads::zeros(4, 2), &Beads::zeros(3, 2), 1.0);
}

/// E-10, Q4: forces with another atom count panic, the message naming the shapes (Q48).
#[test]
#[should_panic(expected = "shape")]
fn atom_count_mismatch_panics() {
    kinetic_virial_per_atom(&Beads::zeros(4, 2), &Beads::zeros(4, 3), 1.0);
}

/// D-3: repeated calls, and calls from four threads at once, give bitwise identical values.
#[test]
fn deterministic() {
    let mut rng = SplitMix64(13);
    let q = rng.beads(8, 16, -3.0, 3.0);
    let f = rng.beads(8, 16, -3.0, 3.0);
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<u64>>();
    let first = bits(kinetic_virial_per_atom(&q, &f, 0.7));
    assert_eq!(first, bits(kinetic_virial_per_atom(&q, &f, 0.7)));
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| s.spawn(|| bits(kinetic_virial_per_atom(&q, &f, 0.7))))
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), first);
        }
    });
}

/// V = Σ_i ½ κ_i |q_i|² per bead (an isotropic trap with its own stiffness per atom), force −κ_i q.
struct PerAtomTrap(Vec<f64>);

impl Potential for PerAtomTrap {
    fn evaluate(
        &mut self,
        q: &Beads,
        _cell: Option<&Cell>,
        _subset: Option<&[usize]>,
    ) -> Result<Evaluation, PotentialError> {
        let (p, n) = (q.n_beads(), q.n_atoms());
        let mut energies = vec![0.0; p];
        let mut forces = Beads::zeros(p, n);
        for j in 0..p {
            for (i, &k) in self.0.iter().enumerate() {
                let x = q.get(j, i);
                energies[j] += 0.5 * k * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                forces.set(j, i, x.map(|v| -k * v));
            }
        }
        Ok(Evaluation {
            energies,
            forces,
            virial: None,
        })
    }
}

/// Exact finite-P ⟨K_vir,i⟩ of an atom in an isotropic trap of frequency ω (E-9 per atom).
///
/// Derivation: per Cartesian component, in the RP-4 normal modes q̃_k (q̃_0 = √P q̄,
/// Σ_j (q_j − q̄)² = Σ_{k≥1} q̃_k²) the RP-3 weight is exp(−(β/P) Σ_k ½ m (ω_k² + ω²) q̃_k²), so
/// ⟨q̃_k²⟩ = P/(β m (ω_k² + ω²)). With F = −mω² q, E-10 per component is
/// 1/(2β) + (mω²/(2P)) Σ_{k≥1} q̃_k² (the centroid part Σ_j (q_j − q̄)·q̄ vanishes), whose mean is
/// 1/(2β) [1 + Σ_{k≥1} ω²/(ω_k² + ω²)]. Three components and the k = 0 term ω²/(0 + ω²) = 1 give
/// ⟨K_vir,i⟩ = (3/(2β)) Σ_{k=0}^{P−1} ω²/(ω_k² + ω²): half the per-atom E-9 total energy, and
/// independent of the mass. ω_k from RP-2/RP-4: ω_P = P/β, ω_k = 2 ω_P sin(mπ/P) for the pair
/// k = 2m−1, 2m, and 2 ω_P for the last mode of even P.
fn exact_k_vir(omega: f64, beta: f64, p: usize) -> f64 {
    let wp = p as f64 / beta;
    let mut wk = vec![0.0];
    for m in 1..=(p - 1) / 2 {
        let w = 2.0 * wp * (m as f64 * std::f64::consts::PI / p as f64).sin();
        wk.push(w);
        wk.push(w);
    }
    if p.is_multiple_of(2) {
        wk.push(2.0 * wp);
    }
    assert_eq!(wk.len(), p);
    1.5 / beta
        * wk.iter()
            .map(|w| omega * omega / (w * w + omega * omega))
            .sum::<f64>()
}

/// E-10, E-9, RP-3, T-1: unequal masses and frequencies at P = 4 under PILE-L BAOAB.
/// Atom 0: m = 1, κ = 1 (ω = 1); atom 1: m = 3, κ = 12 (ω = 2); β = 1 (a.u.). Exact means
/// (`exact_k_vir`): 1.6143… and 1.9216… Eh. 200 000 steps of dt = 0.05 (ω_max·dt = 0.1), τ_0 = 0.5,
/// 2000 steps equilibration, seed 1414; one sample per step.
///
/// Tolerance (WORKFLOW): 5σ from blocks of 1000 steps (checked against 4000-step blocks) plus a
/// Δt-bias allowance of 0.4 % of the exact value; the reference implementation gave a bias below a
/// third of the tolerance at dt and at dt/2 (see the M14 test report).
#[test]
fn harmonic_finite_p_unequal_masses() {
    let (beta, p, dt, tau0) = (1.0, 4, 0.05, 0.5);
    let masses: Vec<f64> = vec![1.0, 3.0];
    let kappa: Vec<f64> = vec![1.0, 12.0];
    let omegas: Vec<f64> = kappa
        .iter()
        .zip(&masses)
        .map(|(k, m)| (k / m).sqrt())
        .collect();
    let mut rng = Rng::from_seed(1414);
    let mut mom = Beads::zeros(p, 2);
    for (i, &m) in masses.iter().enumerate() {
        let sd = (m * p as f64 / beta).sqrt();
        for j in 0..p {
            mom.set(
                j,
                i,
                [sd * rng.normal(), sd * rng.normal(), sd * rng.normal()],
            );
        }
    }
    let state = RingState {
        q: Beads::zeros(p, 2),
        p: mom,
        masses: masses.clone(),
    };
    let ig =
        RingPolymerIntegrator::new(dt, beta, p, Thermostat::PileL { tau0: Some(tau0) }).unwrap();
    let mut sim = RingPolymerSim::new(state, None, ig, Box::new(PerAtomTrap(kappa))).unwrap();
    for _ in 0..2000 {
        sim.step(&mut rng).unwrap();
    }
    let n_steps = 200_000;
    let mut series = [Vec::with_capacity(n_steps), Vec::with_capacity(n_steps)];
    for _ in 0..n_steps {
        sim.step(&mut rng).unwrap();
        let k = kinetic_virial_per_atom(&sim.state().q, sim.forces(), beta);
        series[0].push(k[0]);
        series[1].push(k[1]);
    }
    for i in 0..2 {
        let exact = exact_k_vir(omegas[i], beta, p);
        let (mean, sigma) = mean_and_sigma(&series[i], 1000, &format!("K_vir,{i}"));
        let tol = 5.0 * sigma + 0.004 * exact;
        assert!(
            (mean - exact).abs() <= tol,
            "atom {i}: <K_vir,i> = {mean} +- {sigma}, exact finite-P {exact}, tol {tol}"
        );
    }
    // The two exact values differ by far more than the tolerance, so a mix-up of atoms fails.
    assert!((exact_k_vir(omegas[0], beta, p) - exact_k_vir(omegas[1], beta, p)).abs() > 0.2);
}
