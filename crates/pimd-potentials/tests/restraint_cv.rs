//! MILESTONE_14 required tests 2 (CV values): `Distance`, `DistanceDiff` and `Dihedral` on
//! hand-built centroid geometries (SPEC R-1), the unified bias and its centroid forces on hand
//! values (R-2), and `RestrainedPotential::eval_cvs` (R-1 … R-3). Expected numbers are worked out
//! in the comments; the general geometries are checked against the R-1 formulas written out in
//! `m14_common` with their own minimum image (C-2), independently of the code under test.
#![allow(clippy::needless_range_loop)]

mod m14_common;

use std::f64::consts::PI;

use m14_common::{
    Inner, SplitMix64, beads_around, bias, dihedral, distance, ring_offsets, wrap_pi,
};
use pimd_core::Cell;
use pimd_potentials::{Cv, RestrainedPotential, Restraint};

const TOL: f64 = 1e-12;

fn restraint(cv: Cv, target: f64, half_width: f64, k: f64) -> Restraint {
    Restraint {
        cv,
        target,
        half_width,
        k,
    }
}

/// (s, U, forces added to zeroed buffers) from `Restraint::evaluate_centroid`.
fn eval(r: &Restraint, x: &[[f64; 3]], cell: Option<&Cell>) -> (f64, f64, Vec<[f64; 3]>) {
    let mut f = vec![[0.0; 3]; x.len()];
    let (s, u) = r.evaluate_centroid(x, cell, &mut f).unwrap();
    (s, u, f)
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: {a} vs {b} (|diff| {:e})",
        (a - b).abs()
    );
}

fn close3(a: [f64; 3], b: [f64; 3], tol: f64, what: &str) {
    for d in 0..3 {
        close(a[d], b[d], tol, &format!("{what}[{d}]"));
    }
}

fn deg(x: f64) -> f64 {
    x * PI / 180.0
}

/// The dihedral test frame: b at the origin, c on +z, a on +x, d at azimuth φ above c.
/// IUPAC (Klyne–Prelog; IUPAC Gold Book "torsion angle"): looking along b → c, the torsion is
/// positive when the near bond a–b has to turn clockwise (by at most 180°) to eclipse the far bond
/// c–d. Looking along +z (from b towards c), a turn from +x towards +y is clockwise, so d at
/// azimuth +φ gives torsion +φ.
fn frame(phi: f64) -> Vec<[f64; 3]> {
    vec![
        [1.2, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.5],
        [1.1 * phi.cos(), 1.1 * phi.sin(), 1.5],
    ]
}

const DIH: Cv = Cv::Dihedral {
    a: 0,
    b: 1,
    c: 2,
    d: 3,
};

/// R-1 `Distance`, gas phase: |(3, 4, 0) − 0| = 5 bohr; with k = 0 (R-4) U = 0 and no force.
#[test]
fn distance_hand_value_gas() {
    let x = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]];
    let (s, u, f) = eval(
        &restraint(Cv::Distance { a: 0, b: 1 }, 5.0, 0.0, 0.0),
        &x,
        None,
    );
    close(s, 5.0, TOL, "distance");
    assert_eq!(u, 0.0, "k = 0 monitors only");
    assert_eq!(f, vec![[0.0; 3]; 2], "k = 0 adds no force");
}

/// R-1, C-1, C-2: centroids split across the faces of an orthorhombic box L = (10, 12, 14) bohr.
/// a = (9.6, 11.5, 1.0), b = (0.4, 0.5, 2.0): plain difference (−9.2, −11, 1), minimum image
/// (0.8, 1.0, 1.0), so s = √2.64 with the cell and √(9.2² + 11² + 1) = √206.64 without it.
/// b shifted by (+2L_x, −L_y, +3L_z) (an unwrapped copy) gives the same minimum-image distance.
#[test]
fn distance_split_across_box_faces() {
    let cell = Cell::new([10.0, 12.0, 14.0]).unwrap();
    let r = restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 0.0);
    let x = [[9.6, 11.5, 1.0], [0.4, 0.5, 2.0]];
    close(eval(&r, &x, Some(&cell)).0, 2.64f64.sqrt(), TOL, "PBC");
    close(eval(&r, &x, None).0, 206.64f64.sqrt(), TOL, "gas");
    let far = [[9.6, 11.5, 1.0], [0.4 + 20.0, 0.5 - 12.0, 2.0 + 42.0]];
    close(
        eval(&r, &far, Some(&cell)).0,
        2.64f64.sqrt(),
        1e-11,
        "PBC, far image",
    );
    // The same pair reversed (r_ba = −r_ab): same distance.
    let rev = restraint(Cv::Distance { a: 1, b: 0 }, 1.0, 0.0, 0.0);
    close(
        eval(&rev, &x, Some(&cell)).0,
        2.64f64.sqrt(),
        TOL,
        "PBC, b→a",
    );
}

/// R-1 `DistanceDiff`: |x_1 − x_0| − |x_3 − x_2| = 5 − 2 = 3 bohr; sharing an atom between the two
/// distances is allowed (a ≠ b and c ≠ d only): |x_1 − x_0| − |x_2 − x_0| = 5 − √3.
#[test]
fn distance_diff_hand_values() {
    let x = [
        [0.0, 0.0, 0.0],
        [3.0, 4.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 3.0],
    ];
    let r = restraint(
        Cv::DistanceDiff {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
        },
        0.0,
        0.0,
        0.0,
    );
    close(eval(&r, &x, None).0, 3.0, TOL, "5 - 2");
    let shared = restraint(
        Cv::DistanceDiff {
            a: 0,
            b: 1,
            c: 0,
            d: 2,
        },
        0.0,
        0.0,
        0.0,
    );
    close(
        eval(&shared, &x, None).0,
        5.0 - 3f64.sqrt(),
        TOL,
        "5 - sqrt 3",
    );
}

/// R-1 `DistanceDiff` with a cell (C-2): the first pair split across the x face (minimum image
/// (0.5, 0, 0)), the second pair inside the box (|(0, 3, 4)| = 5): s = 0.5 − 5 = −4.5 bohr.
#[test]
fn distance_diff_split_across_box_face() {
    let cell = Cell::new([10.0, 10.0, 10.0]).unwrap();
    let x = [
        [9.75, 5.0, 5.0],
        [0.25, 5.0, 5.0],
        [2.0, 2.0, 2.0],
        [2.0, 5.0, 6.0],
    ];
    let r = restraint(
        Cv::DistanceDiff {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
        },
        0.0,
        0.0,
        0.0,
    );
    close(eval(&r, &x, Some(&cell)).0, -4.5, TOL, "PBC");
    close(eval(&r, &x, None).0, 9.5 - 5.0, TOL, "gas");
}

/// R-1 IUPAC sign: in `frame(φ)` the torsion is +φ (see `frame`): gauche+ 60°, gauche− −60°,
/// cis 0°, 120°, −150°.
#[test]
fn dihedral_iupac_sign() {
    for phi_deg in [60.0, -60.0, 0.0, 120.0, -150.0, 90.0, -90.0] {
        let (s, _, _) = eval(&restraint(DIH, 0.0, 0.0, 0.0), &frame(deg(phi_deg)), None);
        close(s, deg(phi_deg), 1e-12, &format!("torsion {phi_deg} deg"));
    }
}

/// R-1: φ lies in (−π, π]. Anti-periplanar geometries (exactly 180°) in several orientations and
/// mirror images give +π, never −π; ±179° stay on their side of the cut.
#[test]
fn dihedral_range_at_180() {
    let trans = |sx: f64, sy: f64, swap: bool| -> Vec<[f64; 3]> {
        let (u, v) = if swap { (1, 0) } else { (0, 1) };
        let mut a = [0.0; 3];
        let mut d = [0.0; 3];
        a[u] = 1.25 * sx;
        a[v] = 0.0 * sy;
        d[u] = -0.75 * sx;
        d[v] = -0.0 * sy;
        d[2] = 1.5;
        vec![a, [0.0; 3], [0.0, 0.0, 1.5], d]
    };
    for sx in [1.0, -1.0] {
        for sy in [1.0, -1.0] {
            for swap in [false, true] {
                let (s, _, _) = eval(&restraint(DIH, 0.0, 0.0, 0.0), &trans(sx, sy, swap), None);
                assert!(
                    s > 0.0 && (s - PI).abs() <= 1e-12,
                    "anti-periplanar ({sx}, {sy}, {swap}) gave {s}, want +pi"
                );
            }
        }
    }
    let (s, _, _) = eval(&restraint(DIH, 0.0, 0.0, 0.0), &frame(deg(179.0)), None);
    close(s, deg(179.0), 1e-12, "179 deg");
    let (s, _, _) = eval(&restraint(DIH, 0.0, 0.0, 0.0), &frame(deg(-179.0)), None);
    close(s, deg(-179.0), 1e-12, "-179 deg");
}

/// R-1, C-1, C-2: the gauche frame (φ = 60°) translated to a box corner and with atoms replaced by
/// periodic images (a molecule split across three faces) has φ = 60° with the cell; without the
/// cell the plain differences give the R-1 value of the unwrapped coordinates (checker).
#[test]
fn dihedral_split_across_box_faces() {
    let l = [6.0, 7.0, 8.0];
    let cell = Cell::new(l).unwrap();
    let shift = [5.5, 6.5, 7.2];
    let images = [[0, 0, 0], [-1, 0, 0], [0, -1, -1], [1, 1, -1]];
    let x: Vec<[f64; 3]> = frame(deg(60.0))
        .iter()
        .zip(images)
        .map(|(p, n)| {
            [0, 1, 2].map(|d| {
                let v = p[d] + shift[d];
                v - l[d] * (v / l[d]).floor() + n[d] as f64 * l[d]
            })
        })
        .collect();
    let r = restraint(DIH, 0.0, 0.0, 0.0);
    close(eval(&r, &x, Some(&cell)).0, deg(60.0), 1e-11, "PBC");
    close(
        eval(&r, &x, None).0,
        dihedral(&x, 0, 1, 2, 3, None),
        1e-11,
        "gas (plain differences)",
    );
    assert!(
        (dihedral(&x, 0, 1, 2, 3, None) - deg(60.0)).abs() > 1e-3,
        "test geometry must differ without the cell"
    );
}

/// R-1: random centroid geometries (gas phase and inside/outside a box, with unwrapped copies),
/// every CV kind against the checker.
#[test]
fn random_geometries_match_r1_formulas() {
    let mut rng = SplitMix64(14);
    let l = [9.0, 10.0, 11.0];
    let cell = Cell::new(l).unwrap();
    for trial in 0..50 {
        let x: Vec<[f64; 3]> = (0..5)
            .map(|_| [0, 1, 2].map(|d| rng.range(-1.5 * l[d], 2.5 * l[d])))
            .collect();
        for (c, lens) in [(None, None), (Some(&cell), Some(l))] {
            let what = format!("trial {trial}, cell {}", c.is_some());
            let d = eval(
                &restraint(Cv::Distance { a: 3, b: 1 }, 0.0, 0.0, 0.0),
                &x,
                c,
            )
            .0;
            close(
                d,
                distance(&x, 3, 1, lens),
                1e-10,
                &format!("{what}: distance"),
            );
            let dd = eval(
                &restraint(
                    Cv::DistanceDiff {
                        a: 0,
                        b: 4,
                        c: 2,
                        d: 1,
                    },
                    0.0,
                    0.0,
                    0.0,
                ),
                &x,
                c,
            )
            .0;
            close(
                dd,
                distance(&x, 0, 4, lens) - distance(&x, 2, 1, lens),
                1e-10,
                &format!("{what}: distance_diff"),
            );
            let cv = Cv::Dihedral {
                a: 4,
                b: 0,
                c: 3,
                d: 2,
            };
            let phi = eval(&restraint(cv, 0.0, 0.0, 0.0), &x, c).0;
            close(
                phi,
                dihedral(&x, 4, 0, 3, 2, lens),
                1e-9,
                &format!("{what}: dihedral"),
            );
            assert!(
                phi > -PI && phi <= PI,
                "{what}: dihedral {phi} outside (-pi, pi]"
            );
        }
    }
}

/// R-2 harmonic (w = 0) and R-3 centroid force on hand values: a = 0, b = (3, 4, 0), s = 5,
/// s_0 = 4, k = 2: δ = 1, U = ½·2·1² = 1, dU/ds = 2, r̂_ab = (0.6, 0.8, 0), so the force on b is
/// −2·r̂ = (−1.2, −1.6, 0) and on a (1.2, 1.6, 0). `forces_out` is accumulated into, not
/// overwritten (atom 2 is untouched).
#[test]
fn harmonic_distance_energy_and_forces() {
    let x = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [7.0, 7.0, 7.0]];
    let r = restraint(Cv::Distance { a: 0, b: 1 }, 4.0, 0.0, 2.0);
    let mut f = vec![[0.5, -0.25, 1.0], [1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]];
    let (s, u) = r.evaluate_centroid(&x, None, &mut f).unwrap();
    close(s, 5.0, TOL, "s");
    close(u, 1.0, TOL, "U");
    close3(
        f[0],
        [0.5 + 1.2, -0.25 + 1.6, 1.0],
        TOL,
        "force a (accumulated)",
    );
    close3(
        f[1],
        [1.0 - 1.2, 2.0 - 1.6, 3.0],
        TOL,
        "force b (accumulated)",
    );
    assert_eq!(f[2], [-4.0, 5.0, -6.0], "atom outside the CV untouched");
}

/// R-2 flat-bottom on hand values (same pair, s = 5, k = 2):
/// - s_0 = 4, w = 0.25: δ = 1 > w, e = 0.75, U = ½·2·0.5625 = 0.5625, dU/ds = 1.5, force on b
///   −1.5·(0.6, 0.8, 0) = (−0.9, −1.2, 0);
/// - s_0 = 6, w = 0.5: δ = −1, e = 0.5, U = 0.25, dU/ds = −2·0.5 = −1 (the sign of δ), force on b
///   +(0.6, 0.8, 0), pushing the atoms apart;
/// - s_0 = 4.9, w = 0.25 and s_0 = 5.2, w = 0.25: |δ| ≤ w, U = 0 and no force, exactly;
/// - |δ| = w exactly (s_0 = 4.5, w = 0.5): U = 0, no force.
#[test]
fn flat_bottom_distance_hand_values() {
    let x = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]];
    let cv = Cv::Distance { a: 0, b: 1 };
    let (_, u, f) = eval(&restraint(cv.clone(), 4.0, 0.25, 2.0), &x, None);
    close(u, 0.5625, TOL, "outside above: U");
    close3(f[1], [-0.9, -1.2, 0.0], TOL, "outside above: force b");
    close3(f[0], [0.9, 1.2, 0.0], TOL, "outside above: force a");
    let (_, u, f) = eval(&restraint(cv.clone(), 6.0, 0.5, 2.0), &x, None);
    close(u, 0.25, TOL, "outside below: U");
    close3(f[1], [0.6, 0.8, 0.0], TOL, "outside below: force b");
    close3(f[0], [-0.6, -0.8, 0.0], TOL, "outside below: force a");
    for (s0, w) in [(4.9, 0.25), (5.2, 0.25), (4.5, 0.5)] {
        let (s, u, f) = eval(&restraint(cv.clone(), s0, w, 2.0), &x, None);
        close(s, 5.0, TOL, "s");
        assert_eq!(u, 0.0, "inside (s0 = {s0}, w = {w}): U must be exactly 0");
        assert_eq!(
            f,
            vec![[0.0; 3]; 2],
            "inside (s0 = {s0}, w = {w}): no force"
        );
    }
}

/// R-2 `Dihedral` wrap of δ into (−π, π]: φ = −175° with s_0 = +175° is δ = +10° (not −350°), so
/// U = ½ k (10° in rad)²; φ = +170°, s_0 = −170°: δ = −20°. With w = 15° the first is inside
/// (U = 0, no force) and the second gives e = 5°. k = 3 Eh/rad².
#[test]
fn dihedral_bias_wraps_across_branch_cut() {
    let k = 3.0;
    let x = frame(deg(-175.0));
    let (s, u, _) = eval(&restraint(DIH, deg(175.0), 0.0, k), &x, None);
    close(s, deg(-175.0), 1e-12, "phi");
    close(u, 0.5 * k * deg(10.0).powi(2), 1e-12, "U across the cut");
    let (_, u, f) = eval(&restraint(DIH, deg(175.0), deg(15.0), k), &x, None);
    assert_eq!(u, 0.0, "inside the flat bottom across the cut");
    assert_eq!(f, vec![[0.0; 3]; 4], "no force inside the flat bottom");
    let x = frame(deg(170.0));
    let (_, u, _) = eval(&restraint(DIH, deg(-170.0), 0.0, k), &x, None);
    close(u, 0.5 * k * deg(20.0).powi(2), 1e-12, "U, delta = -20 deg");
    let (_, u, _) = eval(&restraint(DIH, deg(-170.0), deg(15.0), k), &x, None);
    close(
        u,
        0.5 * k * deg(5.0).powi(2),
        1e-12,
        "U, flat bottom, e = 5 deg",
    );
}

/// R-1, R-2 `Dihedral` forces on hand values. In `frame(φ)` d sits at azimuth φ and radius
/// ρ = 1.1 about the b–c axis (z), so ∂φ/∂x_d = ê_φ/ρ with ê_φ = (−sin φ, cos φ, 0) and the force
/// on d is −(dU/dφ)·ê_φ/ρ. φ = 60°, s_0 = 40°, k = 2: δ = 20°, dU/dφ = 2·(20° in rad). The bias
/// depends on relative positions only, so the forces on the four atoms have zero sum and zero
/// torque.
#[test]
fn dihedral_force_on_hand_values() {
    let phi = deg(60.0);
    let x = frame(phi);
    let k = 2.0;
    let (_, u, f) = eval(&restraint(DIH, deg(40.0), 0.0, k), &x, None);
    let du = k * deg(20.0);
    close(u, 0.5 * k * deg(20.0).powi(2), 1e-12, "U");
    let rho = 1.1;
    close3(
        f[3],
        [du * phi.sin() / rho, -du * phi.cos() / rho, 0.0],
        1e-12,
        "force on d",
    );
    let mut net = [0.0; 3];
    let mut torque = [0.0; 3];
    for i in 0..4 {
        for d in 0..3 {
            net[d] += f[i][d];
        }
        let t = m14_common::cross(x[i], f[i]);
        for d in 0..3 {
            torque[d] += t[d];
        }
    }
    close3(net, [0.0; 3], 1e-12, "net force");
    close3(torque, [0.0; 3], 1e-12, "net torque");
}

/// R-1, R-2, R-3 `eval_cvs`: at P = 4 (exact zero-sum bead offsets, so q̄ is the given centroids)
/// it returns Σ_m U_m(s_m(q̄)) and every s_m in restraint order, from the checker, without calling
/// the inner potential; with a cell the minimum image applies.
#[test]
fn eval_cvs_matches_checker_and_skips_inner() {
    let centroids = vec![
        [0.5, 0.25, 0.0],
        [3.0, 0.5, 0.25],
        [4.0, 3.0, 0.5],
        [5.5, 4.0, 2.75],
    ];
    let l = [6.0, 6.5, 7.0];
    let cell = Cell::new(l).unwrap();
    let rs = vec![
        restraint(Cv::Distance { a: 0, b: 1 }, 2.0, 0.0, 0.7),
        restraint(DIH, deg(-30.0), deg(10.0), 0.4),
        restraint(
            Cv::DistanceDiff {
                a: 0,
                b: 2,
                c: 1,
                d: 3,
            },
            0.5,
            0.25,
            1.3,
        ),
        restraint(Cv::Distance { a: 3, b: 0 }, 1.0, 0.0, 0.0),
    ];
    let q = beads_around(&centroids, &ring_offsets(4, 4));
    for (c, lens) in [(None, None), (Some(&cell), Some(l))] {
        let inner = Inner::new(0.3, false);
        let calls = inner.calls.clone();
        let pot = RestrainedPotential::new(Box::new(inner), 4, rs.clone()).unwrap();
        let (u, s) = pot.eval_cvs(&q, c).unwrap();
        assert_eq!(calls.get(), 0, "eval_cvs must not call the inner potential");
        let x = &centroids;
        let want_s = [
            distance(x, 0, 1, lens),
            dihedral(x, 0, 1, 2, 3, lens),
            distance(x, 0, 2, lens) - distance(x, 1, 3, lens),
            distance(x, 3, 0, lens),
        ];
        assert_eq!(s.len(), 4);
        for m in 0..4 {
            close(
                s[m],
                want_s[m],
                1e-12,
                &format!("cell {}: s_{m}", c.is_some()),
            );
        }
        let want_u = bias(want_s[0] - 2.0, 0.0, 0.7)
            + bias(wrap_pi(want_s[1] - deg(-30.0)), deg(10.0), 0.4)
            + bias(want_s[2] - 0.5, 0.25, 1.3);
        assert!(want_u > 0.1, "test geometry should have a sizeable bias");
        close(u, want_u, 1e-12, &format!("cell {}: U_bias", c.is_some()));
    }
}

/// R-4, R-5: `eval_cvs` with no restraints is (0, []); with only k = 0 restraints U = 0.
#[test]
fn eval_cvs_empty_and_monitor_only() {
    let q = beads_around(&[[0.0; 3], [1.0, 2.0, 2.0]], &ring_offsets(4, 2));
    let pot = RestrainedPotential::new(Box::new(Inner::new(0.3, false)), 2, vec![]).unwrap();
    assert_eq!(pot.eval_cvs(&q, None).unwrap(), (0.0, vec![]));
    let pot = RestrainedPotential::new(
        Box::new(Inner::new(0.3, false)),
        2,
        vec![restraint(Cv::Distance { a: 0, b: 1 }, 7.0, 0.0, 0.0)],
    )
    .unwrap();
    let (u, s) = pot.eval_cvs(&q, None).unwrap();
    assert_eq!(u, 0.0);
    close(s[0], 3.0, TOL, "monitored distance");
}
