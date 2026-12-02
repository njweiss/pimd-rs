//! MILESTONE_14 required tests 2 (gradients): `RestrainedPotential::evaluate` against central
//! finite differences of its own total energy Σ_j E_j = Σ_j V(q_j) + P·U_bias(q̄) (SPEC R-3) for
//! every bead j, atom i and component d, at P = 1 (RP-6) and P = 4, in the gas phase and in an
//! orthorhombic cell with molecules split across the box faces (C-1, C-2). Each case also checks
//! the per-bead energies against the inner energies plus U_bias from the R-1/R-2 checker, and that
//! the bias force is the same on every bead of an atom (a pure centroid force, E-10).
//!
//! Finite differences: h = 1e-5 bohr; truncation ~h²·|U'''| ≲ 1e-9 and rounding ~ε·|E|/h ≲ 1e-10
//! for these energies (≲ 10 Eh), so the tolerance 1e-6·max(1, |F|) is far above both and far
//! below any factor-of-P error. No geometry sits within h of a flat-bottom wall.
#![allow(clippy::needless_range_loop)]

mod m14_common;

use std::f64::consts::PI;

use m14_common::{Inner, beads_around, bias, dihedral, distance, ring_offsets, wrap_pi};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Cv, LennardJones, LjParams, Potential, RestrainedPotential, Restraint};

const H: f64 = 1e-5;

fn deg(x: f64) -> f64 {
    x * PI / 180.0
}

fn restraint(cv: Cv, target: f64, half_width: f64, k: f64) -> Restraint {
    Restraint {
        cv,
        target,
        half_width,
        k,
    }
}

/// U_bias(q̄) from the checker (R-1, R-2).
fn checker_bias(rs: &[Restraint], x: &[[f64; 3]], l: Option<[f64; 3]>) -> f64 {
    rs.iter()
        .map(|r| {
            let (s, dihedral_cv) = match r.cv {
                Cv::Distance { a, b } => (distance(x, a, b, l), false),
                Cv::DistanceDiff { a, b, c, d } => {
                    (distance(x, a, b, l) - distance(x, c, d, l), false)
                }
                Cv::Dihedral { a, b, c, d } => (dihedral(x, a, b, c, d, l), true),
            };
            let delta = if dihedral_cv {
                wrap_pi(s - r.target)
            } else {
                s - r.target
            };
            bias(delta, r.half_width, r.k)
        })
        .sum()
}

fn total(pot: &mut RestrainedPotential, q: &Beads, cell: Option<&Cell>) -> f64 {
    pot.evaluate(q, cell, None).unwrap().energies.iter().sum()
}

/// Runs every check of the module doc for `restraints` around `centroids` at P beads. Returns
/// U_bias at the centroids (checker) so cases can assert they test what they claim.
fn check(rs: Vec<Restraint>, centroids: &[[f64; 3]], lengths: Option<[f64; 3]>, p: usize) -> f64 {
    let n = centroids.len();
    let cell = lengths.map(|l| Cell::new(l).unwrap());
    let q = beads_around(centroids, &ring_offsets(p, n));
    let inner = Inner::new(0.3, false);
    let (e_inner, f_inner) = inner.reference(&q);
    let mut pot = RestrainedPotential::new(Box::new(inner), n, rs.clone()).unwrap();
    let ev = pot.evaluate(&q, cell.as_ref(), None).unwrap();
    let u = checker_bias(&rs, centroids, lengths);
    let what = format!("P = {p}, cell = {lengths:?}");
    assert_eq!(ev.energies.len(), p);
    assert_eq!((ev.forces.n_beads(), ev.forces.n_atoms()), (p, n));
    for j in 0..p {
        let want = e_inner[j] + u;
        assert!(
            (ev.energies[j] - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{what}: energies[{j}] = {} want inner + U_bias = {want}",
            ev.energies[j]
        );
    }
    // Pure centroid force: F − F_inner identical on every bead of an atom.
    for i in 0..n {
        let f0: Vec<f64> = (0..3)
            .map(|d| ev.forces.get(0, i)[d] - f_inner.get(0, i)[d])
            .collect();
        for j in 1..p {
            for d in 0..3 {
                let fj = ev.forces.get(j, i)[d] - f_inner.get(j, i)[d];
                assert!(
                    (fj - f0[d]).abs() <= 1e-12 * f0[d].abs().max(1.0),
                    "{what}: bias force on bead {j} atom {i} differs from bead 0"
                );
            }
        }
    }
    let mut qp = q.clone();
    for j in 0..p {
        for i in 0..n {
            for d in 0..3 {
                let x0 = q.get(j, i);
                let mut x = x0;
                x[d] = x0[d] + H;
                qp.set(j, i, x);
                let ep = total(&mut pot, &qp, cell.as_ref());
                x[d] = x0[d] - H;
                qp.set(j, i, x);
                let em = total(&mut pot, &qp, cell.as_ref());
                qp.set(j, i, x0);
                let fd = -(ep - em) / (2.0 * H);
                let f = ev.forces.get(j, i)[d];
                assert!(
                    (fd - f).abs() <= 1e-6 * f.abs().max(1.0),
                    "{what}: force[{j}, {i}, {d}] = {f}, finite difference {fd}"
                );
            }
        }
    }
    u
}

/// A four-atom chain with a gauche-like torsion (bohr), well away from any singular geometry.
fn chain() -> Vec<[f64; 3]> {
    vec![
        [0.5, 0.25, 0.0],
        [3.0, 0.5, 0.25],
        [4.0, 3.0, 0.5],
        [5.5, 4.0, 2.75],
    ]
}

/// The chain moved to a box corner, each atom replaced by a periodic image, so every bond crosses
/// a face (C-2 must recover the chain); the box is large enough (L/2 > every bond component).
fn split_chain(l: [f64; 3]) -> Vec<[f64; 3]> {
    let shift = [l[0] - 2.0, l[1] - 1.5, l[2] - 1.0];
    let images = [[0, 0, 0], [-1, 0, 1], [-1, -1, 0], [-2, -1, -1]];
    chain()
        .iter()
        .zip(images)
        .map(|(c, n)| {
            [0, 1, 2].map(|d| {
                let v = c[d] + shift[d];
                v - l[d] * (v / l[d]).floor() + n[d] as f64 * l[d]
            })
        })
        .collect()
}

const L: [f64; 3] = [9.0, 10.0, 11.0];

fn all_kinds() -> Vec<Restraint> {
    vec![
        restraint(Cv::Distance { a: 0, b: 1 }, 2.0, 0.0, 0.7),
        restraint(
            Cv::DistanceDiff {
                a: 0,
                b: 2,
                c: 1,
                d: 3,
            },
            -0.5,
            0.0,
            1.3,
        ),
        restraint(
            Cv::Dihedral {
                a: 0,
                b: 1,
                c: 2,
                d: 3,
            },
            deg(-30.0),
            0.0,
            0.4,
        ),
    ]
}

/// R-1, R-2, R-3, RP-6, C-1: harmonic restraints of every kind, gas phase, P = 1 and P = 4.
#[test]
fn harmonic_all_kinds_gas() {
    for p in [1, 4] {
        let u = check(all_kinds(), &chain(), None, p);
        assert!(u > 0.1, "bias should be sizeable, got {u}");
    }
}

/// R-1, R-2, R-3, RP-6, C-1, C-2: the same restraints on the chain split across the faces of an
/// orthorhombic box, P = 1 and P = 4; the bias equals the gas-phase bias of the unsplit chain.
#[test]
fn harmonic_all_kinds_pbc_split() {
    let gas = checker_bias(&all_kinds(), &chain(), None);
    for p in [1, 4] {
        let u = check(all_kinds(), &split_chain(L), Some(L), p);
        assert!((u - gas).abs() < 1e-9, "split chain bias {u} vs {gas}");
    }
}

/// R-2, R-3: flat-bottom walls, outside (above and below the target, every kind) at P = 1 and
/// P = 4, gas and PBC.
#[test]
fn flat_bottom_outside_wall() {
    let x = chain();
    let s01 = distance(&x, 0, 1, None);
    let sdd = distance(&x, 0, 2, None) - distance(&x, 1, 3, None);
    let phi = dihedral(&x, 0, 1, 2, 3, None);
    let rs = vec![
        // s above s_0 + w.
        restraint(Cv::Distance { a: 0, b: 1 }, s01 - 1.0, 0.4, 0.9),
        // s below s_0 − w.
        restraint(
            Cv::DistanceDiff {
                a: 0,
                b: 2,
                c: 1,
                d: 3,
            },
            sdd + 0.8,
            0.3,
            1.1,
        ),
        restraint(
            Cv::Dihedral {
                a: 0,
                b: 1,
                c: 2,
                d: 3,
            },
            phi + deg(50.0),
            deg(20.0),
            0.6,
        ),
    ];
    for p in [1, 4] {
        let u = check(rs.clone(), &x, None, p);
        // 0.5·0.9·0.6² + 0.5·1.1·0.5² + 0.5·0.6·(30°)²
        let want = 0.5 * 0.9 * 0.36 + 0.5 * 1.1 * 0.25 + 0.5 * 0.6 * deg(30.0).powi(2);
        assert!((u - want).abs() < 1e-12, "checker bias {u} vs {want}");
        check(rs.clone(), &split_chain(L), Some(L), p);
    }
}

/// R-2, R-3: every restraint inside its flat bottom: energies and forces are exactly the inner
/// potential's, at P = 1 and P = 4, gas and PBC.
#[test]
fn flat_bottom_inside_is_exactly_zero() {
    let x = chain();
    let s01 = distance(&x, 0, 1, None);
    let sdd = distance(&x, 0, 2, None) - distance(&x, 1, 3, None);
    let phi = dihedral(&x, 0, 1, 2, 3, None);
    let rs = vec![
        restraint(Cv::Distance { a: 0, b: 1 }, s01 + 0.2, 0.5, 5.0),
        restraint(
            Cv::DistanceDiff {
                a: 0,
                b: 2,
                c: 1,
                d: 3,
            },
            sdd - 0.1,
            0.5,
            5.0,
        ),
        restraint(
            Cv::Dihedral {
                a: 0,
                b: 1,
                c: 2,
                d: 3,
            },
            phi - deg(10.0),
            deg(25.0),
            5.0,
        ),
    ];
    for (lens, xs) in [(None, x.clone()), (Some(L), split_chain(L))] {
        for p in [1, 4] {
            let q = beads_around(&xs, &ring_offsets(p, 4));
            let inner = Inner::new(0.3, false);
            let (e_inner, f_inner) = inner.reference(&q);
            let mut pot = RestrainedPotential::new(Box::new(inner), 4, rs.clone()).unwrap();
            let cell = lens.map(|l| Cell::new(l).unwrap());
            let ev = pot.evaluate(&q, cell.as_ref(), None).unwrap();
            assert_eq!(ev.energies, e_inner, "P = {p}, {lens:?}: energies");
            assert_eq!(ev.forces, f_inner, "P = {p}, {lens:?}: forces");
        }
    }
}

/// R-2, R-3: dihedral restraints across the ±π branch cut (φ ≈ −175°, s_0 = +170°, harmonic and
/// flat-bottom with the wall active), P = 1 and P = 4, gas and PBC: finite differences through
/// the cut and the bias of δ = wrap(φ − s_0) ≈ +15°, not −345°.
#[test]
fn dihedral_across_branch_cut() {
    // Chain with φ = −175°: b at the origin, c on +z, a on +x, d at azimuth −175°.
    let phi = deg(-175.0);
    let x = vec![
        [1.2, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.5],
        [1.1 * phi.cos(), 1.1 * phi.sin(), 1.5],
    ];
    let shifted: Vec<[f64; 3]> = x
        .iter()
        .map(|v| [v[0] + 4.0, v[1] + 4.5, v[2] + 4.0])
        .collect();
    assert!((dihedral(&x, 0, 1, 2, 3, None) - phi).abs() < 1e-12);
    let cv = Cv::Dihedral {
        a: 0,
        b: 1,
        c: 2,
        d: 3,
    };
    for (w, want) in [
        (0.0, 0.5 * 2.0 * deg(15.0).powi(2)),
        (deg(5.0), 0.5 * 2.0 * deg(10.0).powi(2)),
    ] {
        let rs = vec![restraint(cv.clone(), deg(170.0), w, 2.0)];
        for p in [1, 4] {
            let u = check(rs.clone(), &x, None, p);
            assert!((u - want).abs() < 1e-12, "w = {w}: U {u} vs {want}");
            check(rs.clone(), &shifted, Some(L), p);
        }
    }
}

/// R-4, R-5: k = 0 (monitor only): energies, forces and the inner virial are exactly the inner
/// potential's, at P = 1 and P = 4.
#[test]
fn monitor_only_is_exactly_inner() {
    let rs: Vec<Restraint> = all_kinds()
        .into_iter()
        .map(|mut r| {
            r.k = 0.0;
            r
        })
        .collect();
    for p in [1, 4] {
        let q = beads_around(&chain(), &ring_offsets(p, 4));
        let inner = Inner::new(0.3, true);
        let (e_inner, f_inner) = inner.reference(&q);
        let mut pot = RestrainedPotential::new(Box::new(inner), 4, rs.clone()).unwrap();
        let ev = pot.evaluate(&q, None, None).unwrap();
        assert_eq!(ev.energies, e_inner, "P = {p}: energies");
        assert_eq!(ev.forces, f_inner, "P = {p}: forces");
        assert_eq!(ev.virial, Some(m14_common::INNER_VIRIAL), "P = {p}: virial");
    }
}

/// R-3: restraints are applied on top of the inner potential and accumulate: two restraints on
/// the same CV give twice the bias energy and force of one (restraint index order, D-3).
#[test]
fn restraints_accumulate() {
    let one = vec![restraint(Cv::Distance { a: 0, b: 1 }, 2.0, 0.0, 0.7)];
    let two = vec![one[0].clone(), one[0].clone()];
    let q = beads_around(&chain(), &ring_offsets(4, 4));
    let ev = |rs: Vec<Restraint>| {
        let mut pot = RestrainedPotential::new(Box::new(Inner::new(0.0, false)), 4, rs).unwrap();
        pot.evaluate(&q, None, None).unwrap()
    };
    let (e1, e2) = (ev(one), ev(two));
    for j in 0..4 {
        let (u1, u2) = (
            e1.energies[j] - 0.01 * j as f64,
            e2.energies[j] - 0.01 * j as f64,
        );
        assert!((u2 - 2.0 * u1).abs() < 1e-12, "bead {j}: {u2} vs 2·{u1}");
        for i in 0..4 {
            for d in 0..3 {
                let (f1, f2) = (e1.forces.get(j, i)[d], e2.forces.get(j, i)[d]);
                assert!((f2 - 2.0 * f1).abs() < 1e-12, "force [{j},{i},{d}]");
            }
        }
    }
}

/// D-3: a restrained Lennard-Jones evaluation (P = 4, 8 atoms, PBC) is bitwise identical in a
/// 1-thread and a 4-thread rayon pool and on repeated calls.
#[test]
fn deterministic_across_thread_counts() {
    let l = [12.0, 12.0, 12.0];
    let cell = Cell::new(l).unwrap();
    let mut rng = m14_common::SplitMix64(7);
    let sites: Vec<[f64; 3]> = (0..8)
        .map(|k| {
            let s = [(k % 2) as f64, ((k / 2) % 2) as f64, (k / 4) as f64];
            [0, 1, 2].map(|d| 6.0 * s[d] + 3.0 + rng.range(-0.3, 0.3))
        })
        .collect();
    let q = beads_around(&sites, &ring_offsets(4, 8));
    let lj = LjParams {
        epsilon: 1.0e-3,
        sigma: 5.0,
        cutoff: 5.5,
        skin: 0.5,
        shift: true,
    };
    let rs = all_kinds();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut pot = RestrainedPotential::new(
                    Box::new(LennardJones::new(lj).unwrap()),
                    8,
                    rs.clone(),
                )
                .unwrap();
                let a = pot.evaluate(&q, Some(&cell), None).unwrap();
                let b = pot.evaluate(&q, Some(&cell), None).unwrap();
                assert_eq!(a, b, "{threads} threads: repeated call differs");
                a
            })
    };
    let (a, b) = (run(1), run(4));
    let bits = |e: &pimd_potentials::Evaluation| -> Vec<u64> {
        e.energies
            .iter()
            .chain(e.forces.as_slice())
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(bits(&a), bits(&b), "1 vs 4 threads");
}
