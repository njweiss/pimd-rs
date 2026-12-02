//! MILESTONE_14 required tests 2 (validation and errors): `RestrainedPotential::new` parameter
//! validation (SPEC R-5), singular geometries (R-4), `subset` (P-4), atom-count mismatch (P-1) and
//! the virial rule (R-5, P-5).

mod m14_common;

use std::f64::consts::PI;

use m14_common::{INNER_VIRIAL, Inner, beads_around, ring_offsets};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Cv, Potential, PotentialError, RestrainedPotential, Restraint};

fn restraint(cv: Cv, target: f64, half_width: f64, k: f64) -> Restraint {
    Restraint {
        cv,
        target,
        half_width,
        k,
    }
}

fn build(n: usize, rs: Vec<Restraint>) -> Result<RestrainedPotential, PotentialError> {
    RestrainedPotential::new(Box::new(Inner::new(0.3, true)), n, rs)
}

fn assert_invalid(n: usize, r: Restraint, what: &str) {
    match build(n, vec![r.clone()]) {
        Err(PotentialError::InvalidParameter { .. }) => {}
        Err(e) => panic!("{what}: {r:?} gave {e:?}, want InvalidParameter"),
        Ok(_) => panic!("{what}: {r:?} accepted, want InvalidParameter"),
    }
    // Also when it is not the first restraint.
    let ok = restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 1.0);
    assert!(
        matches!(
            build(n, vec![ok, r.clone()]),
            Err(PotentialError::InvalidParameter { .. })
        ),
        "{what}: {r:?} accepted as second restraint"
    );
}

fn dihedral(a: usize, b: usize, c: usize, d: usize) -> Cv {
    Cv::Dihedral { a, b, c, d }
}

fn diff(a: usize, b: usize, c: usize, d: usize) -> Cv {
    Cv::DistanceDiff { a, b, c, d }
}

/// R-5, R-1: atom indices must be < n_atoms and distinct as R-1 requires (a ≠ b; a ≠ b and c ≠ d
/// for `DistanceDiff`; four distinct atoms for `Dihedral`).
#[test]
fn bad_atom_indices() {
    let n = 5;
    assert_invalid(
        n,
        restraint(Cv::Distance { a: 0, b: 5 }, 1.0, 0.0, 1.0),
        "b = n",
    );
    assert_invalid(
        n,
        restraint(Cv::Distance { a: 9, b: 1 }, 1.0, 0.0, 1.0),
        "a > n",
    );
    assert_invalid(
        n,
        restraint(Cv::Distance { a: 2, b: 2 }, 1.0, 0.0, 1.0),
        "a = b",
    );
    assert_invalid(n, restraint(diff(0, 0, 1, 2), 1.0, 0.0, 1.0), "diff a = b");
    assert_invalid(n, restraint(diff(0, 1, 3, 3), 1.0, 0.0, 1.0), "diff c = d");
    assert_invalid(n, restraint(diff(0, 1, 2, 5), 1.0, 0.0, 1.0), "diff d = n");
    for (a, b, c, d) in [
        (0, 0, 1, 2),
        (0, 1, 0, 2),
        (0, 1, 2, 0),
        (0, 1, 1, 2),
        (0, 1, 2, 1),
        (0, 1, 2, 2),
        (0, 1, 2, 5),
        (7, 1, 2, 3),
    ] {
        assert_invalid(
            n,
            restraint(dihedral(a, b, c, d), 0.0, 0.0, 1.0),
            &format!("dihedral ({a},{b},{c},{d})"),
        );
    }
    // Index checks apply with k = 0 (monitor only) too.
    assert_invalid(
        n,
        restraint(Cv::Distance { a: 0, b: 0 }, 1.0, 0.0, 0.0),
        "k = 0, a = b",
    );
}

/// R-1, R-5: valid index patterns are accepted: the two distances of `DistanceDiff` may share
/// atoms (only a ≠ b and c ≠ d are required); an empty restraint list is valid.
#[test]
fn valid_indices_accepted() {
    for rs in [
        vec![restraint(diff(0, 1, 0, 2), 0.0, 0.0, 1.0)],
        vec![restraint(diff(0, 1, 1, 0), 0.0, 0.0, 1.0)],
        vec![restraint(diff(0, 1, 2, 3), 0.0, 0.0, 1.0)],
        vec![restraint(dihedral(4, 3, 2, 1), 0.0, 0.0, 1.0)],
        vec![restraint(Cv::Distance { a: 4, b: 0 }, 1.0, 0.0, 1.0)],
        vec![],
    ] {
        assert!(build(5, rs.clone()).is_ok(), "{rs:?} rejected");
    }
}

/// R-5, R-2: k ≥ 0, w ≥ 0, every parameter finite, w ≤ π for `Dihedral` (w = π allowed); a
/// distance half-width above π is fine.
#[test]
fn bad_parameters() {
    let n = 4;
    let dist = Cv::Distance { a: 0, b: 1 };
    let dih = dihedral(0, 1, 2, 3);
    for cv in [dist.clone(), diff(0, 1, 2, 3), dih.clone()] {
        for (t, w, k, what) in [
            (1.0, 0.0, -1e-12, "negative k"),
            (1.0, 0.0, f64::NAN, "NaN k"),
            (1.0, 0.0, f64::INFINITY, "infinite k"),
            (1.0, -0.1, 1.0, "negative half_width"),
            (1.0, f64::NAN, 1.0, "NaN half_width"),
            (1.0, f64::INFINITY, 1.0, "infinite half_width"),
            (f64::NAN, 0.0, 1.0, "NaN target"),
            (f64::NEG_INFINITY, 0.0, 1.0, "infinite target"),
        ] {
            assert_invalid(
                n,
                restraint(cv.clone(), t, w, k),
                &format!("{cv:?}: {what}"),
            );
        }
    }
    assert_invalid(
        n,
        restraint(dih.clone(), 0.0, PI + 1e-9, 1.0),
        "dihedral w > pi",
    );
    assert_invalid(
        n,
        restraint(dih.clone(), 0.0, 4.0, 0.0),
        "dihedral w > pi, k = 0",
    );
    assert!(
        build(n, vec![restraint(dih, 0.0, PI, 1.0)]).is_ok(),
        "w = pi"
    );
    assert!(
        build(n, vec![restraint(dist, 3.0, 5.0, 1.0)]).is_ok(),
        "distance w = 5 bohr"
    );
}

fn chain() -> Vec<[f64; 3]> {
    vec![
        [0.5, 0.25, 0.0],
        [3.0, 0.5, 0.25],
        [4.0, 3.0, 0.5],
        [5.5, 4.0, 2.75],
    ]
}

/// P-4: `subset = Some` is `Unsupported`, with and without restraints.
#[test]
fn subset_is_unsupported() {
    let q = beads_around(&chain(), &ring_offsets(4, 4));
    for rs in [
        vec![],
        vec![restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 1.0)],
    ] {
        let mut pot = build(4, rs).unwrap();
        assert_eq!(
            pot.evaluate(&q, None, Some(&[0, 1])).unwrap_err(),
            PotentialError::Unsupported
        );
    }
}

/// P-1, R-5: positions with a different atom count are `ShapeMismatch { expected: n_atoms,
/// actual }` from `evaluate` (also with an inner potential that accepts any count) and from
/// `eval_cvs`.
#[test]
fn atom_count_mismatch() {
    let rs = vec![restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 1.0)];
    let mut pot = build(4, rs).unwrap();
    for n in [3, 5] {
        let q = Beads::zeros(2, n);
        let want = PotentialError::ShapeMismatch {
            expected: 4,
            actual: n,
        };
        assert_eq!(pot.evaluate(&q, None, None).unwrap_err(), want);
        assert_eq!(pot.eval_cvs(&q, None).unwrap_err(), want);
    }
}

fn is_backend<T: std::fmt::Debug>(r: Result<T, PotentialError>, what: &str) {
    match r {
        Err(PotentialError::Backend(_)) => {}
        other => panic!("{what}: got {other:?}, want Backend"),
    }
}

/// R-4: a zero centroid distance (gas phase, and two periodic images on top of each other with a
/// cell) with k > 0 is `Backend`, never NaN, from `evaluate` and `evaluate_centroid`; also as the
/// second distance of a `DistanceDiff`.
#[test]
fn zero_distance_is_backend() {
    let l = [8.0, 8.0, 8.0];
    let cell = Cell::new(l).unwrap();
    type Case<'a> = (Vec<[f64; 3]>, Option<&'a Cell>, &'a str);
    let cases: [Case; 2] = [
        (
            vec![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0; 3], [5.0; 3]],
            None,
            "gas",
        ),
        (
            vec![[1.0, 2.0, 3.0], [9.0, -6.0, 3.0], [0.0; 3], [5.0; 3]],
            Some(&cell),
            "periodic images",
        ),
    ];
    for (x, c, what) in cases {
        for p in [1, 4] {
            // Identical offsets on both atoms keep every bead pair coincident too.
            let offs: Vec<Vec<[f64; 3]>> = ring_offsets(p, 1)
                .into_iter()
                .map(|o| vec![o[0]; 4])
                .collect();
            let q = beads_around(&x, &offs);
            for r in [
                restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 1.0),
                restraint(diff(2, 3, 1, 0), 1.0, 0.0, 1.0),
            ] {
                let mut pot = build(4, vec![r.clone()]).unwrap();
                is_backend(
                    pot.evaluate(&q, c, None),
                    &format!("{what}, P = {p}: {r:?}"),
                );
                let mut f = vec![[0.0; 3]; 4];
                is_backend(
                    r.evaluate_centroid(&x, c, &mut f),
                    &format!("{what}: evaluate_centroid {r:?}"),
                );
            }
        }
    }
}

/// R-4: collinear dihedral bonds (|b₁ × b₂| = 0 or |b₂ × b₃| = 0) are `Backend` for `evaluate`,
/// `evaluate_centroid` and `eval_cvs`, with k > 0 and with k = 0 (φ is undefined).
#[test]
fn collinear_dihedral_is_backend() {
    let first = vec![[0.0, 0.0, -1.0], [0.0; 3], [0.0, 0.0, 1.5], [1.0, 0.5, 2.0]];
    let last = vec![[1.0, 0.5, -0.5], [0.0; 3], [0.0, 0.0, 1.5], [0.0, 0.0, 3.0]];
    for (x, what) in [(first, "a-b-c collinear"), (last, "b-c-d collinear")] {
        for k in [1.0, 0.0] {
            let r = restraint(dihedral(0, 1, 2, 3), 0.5, 0.0, k);
            let q = beads_around(&x, &ring_offsets(4, 4));
            let mut pot = build(4, vec![r.clone()]).unwrap();
            is_backend(pot.evaluate(&q, None, None), &format!("{what}, k = {k}"));
            is_backend(
                pot.eval_cvs(&q, None),
                &format!("{what}, k = {k}: eval_cvs"),
            );
            let mut f = vec![[0.0; 3]; 4];
            is_backend(
                r.evaluate_centroid(&x, None, &mut f),
                &format!("{what}, k = {k}: evaluate_centroid"),
            );
        }
    }
}

/// R-5, P-5: `virial` is `None` when any restraint has k > 0, and the inner potential's virial
/// (passed through unchanged) when every k is 0 or there are no restraints.
#[test]
fn virial_rule() {
    let q = beads_around(&chain(), &ring_offsets(1, 4));
    let mon = restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 0.0);
    let on = restraint(dihedral(0, 1, 2, 3), 0.5, 0.0, 0.25);
    let inside = restraint(Cv::Distance { a: 0, b: 1 }, 2.5, 3.0, 1.0);
    for (rs, want) in [
        (vec![], Some(INNER_VIRIAL)),
        (vec![mon.clone()], Some(INNER_VIRIAL)),
        (vec![mon.clone(), mon.clone()], Some(INNER_VIRIAL)),
        (vec![mon.clone(), on.clone()], None),
        (vec![on.clone()], None),
        // k > 0 even though the flat bottom contains the CV: still None (the rule is on k).
        (vec![inside], None),
    ] {
        let mut pot = build(4, rs.clone()).unwrap();
        assert_eq!(pot.evaluate(&q, None, None).unwrap().virial, want, "{rs:?}");
    }
}

/// R-5, P-1: `evaluate` delegates to the inner potential exactly once per call (I-3 relies on a
/// single evaluation per step).
#[test]
fn inner_called_once_per_evaluate() {
    let inner = Inner::new(0.3, false);
    let calls = inner.calls.clone();
    let mut pot = RestrainedPotential::new(
        Box::new(inner),
        4,
        vec![restraint(Cv::Distance { a: 0, b: 1 }, 1.0, 0.0, 1.0)],
    )
    .unwrap();
    let q = beads_around(&chain(), &ring_offsets(4, 4));
    pot.evaluate(&q, None, None).unwrap();
    pot.evaluate(&q, None, None).unwrap();
    assert_eq!(calls.get(), 2);
}
