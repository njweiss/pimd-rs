//! `CentroidCorrelation::last_segment` (MILESTONE_12 required test 2; SPEC Y-4, D-3; decision 5).
//!
//! Expected values are hand computations of the Y-4 formula on small integer sequences (the same
//! segments as the M7 `correlation.rs` tests, derivations repeated here). Every Y-4 sum is an
//! exact integer, so C_seg = sum / (N·(L − τ)) is one correctly rounded division and the values
//! are compared bitwise with `a / b` written in the test.

use pimd_estimators::CentroidCorrelation;

type Sample = Vec<[f64; 3]>;

/// Segment A (N = 2, L = 4), n_lags = 3, x_i(s):
///   s = 0: (1,0,0), (0,2,0);  s = 1: (2,1,0), (0,1,1);
///   s = 2: (0,0,3), (1,1,1);  s = 3: (1,1,1), (2,0,0).
/// τ = 0: (1+4) + (5+2) + (9+3) + (3+4) = 31, /(N·L) = /8 → 31/8.
/// τ = 1: (2+2) + (0+2) + (3+2) = 11, /(N·(L−1)) = /6 → 11/6.
/// τ = 2: (0+2) + (3+0) = 5, /(N·(L−2)) = /4 → 5/4.
fn seg_a() -> Vec<Sample> {
    vec![
        vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[2.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        vec![[0.0, 0.0, 3.0], [1.0, 1.0, 1.0]],
        vec![[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]],
    ]
}
const C_A: [f64; 3] = [31.0 / 8.0, 11.0 / 6.0, 5.0 / 4.0];

/// Segment B (N = 2, L = 3 = n_lags):
///   s = 0: (1,1,0), (0,0,1);  s = 1: (0,1,0), (1,0,1);  s = 2: (2,0,0), (0,0,−1).
/// τ = 0: (2+1) + (1+2) + (4+1) = 11, /6 → 11/6.
/// τ = 1: (1+1) + (0−1) = 1, /4 → 1/4.
/// τ = 2: (2−1) = 1, /2 → 1/2.
fn seg_b() -> Vec<Sample> {
    vec![
        vec![[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
        vec![[2.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    ]
}
const C_B: [f64; 3] = [11.0 / 6.0, 1.0 / 4.0, 1.0 / 2.0];

fn push_all(c: &mut CentroidCorrelation, seg: &[Sample]) {
    for x in seg {
        c.push(x).unwrap();
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Y-4 (M12 test 2): `last_segment()` is `None` on a new accumulator and while the first segment
/// is still open; after segment A it is C_A, while segment B is open it stays C_A, after B it is
/// C_B (not the running mean (C_A + C_B)/2), length n_lags, bitwise.
#[test]
fn last_segment_follows_closed_segments() {
    let mut c = CentroidCorrelation::new(3, 2).unwrap();
    assert_eq!(c.last_segment(), None, "new accumulator");
    push_all(&mut c, &seg_a()[..2]);
    assert_eq!(c.last_segment(), None, "first segment still open");
    push_all(&mut c, &seg_a()[2..]);
    c.end_segment().unwrap();
    assert_eq!(c.last_segment().map(bits), Some(bits(&C_A)), "after A");
    push_all(&mut c, &seg_b()[..1]);
    assert_eq!(
        c.last_segment().map(bits),
        Some(bits(&C_A)),
        "B open: still A"
    );
    push_all(&mut c, &seg_b()[1..]);
    c.end_segment().unwrap();
    assert_eq!(c.last_segment().map(bits), Some(bits(&C_B)), "after B");
    assert_eq!(c.n_segments(), 2);
}

/// Y-4, D-3 (M12 test 2, decision 5): `last_segment` is additive only: after one segment
/// `mean()` equals C_A bitwise (the sum over one segment, divided by 1) and after two the Y-4
/// mean (C_A + C_B)/2 summed in segment order, exactly as without `last_segment`.
#[test]
fn mean_unchanged_by_last_segment() {
    let mut c = CentroidCorrelation::new(3, 2).unwrap();
    push_all(&mut c, &seg_a());
    c.end_segment().unwrap();
    assert_eq!(bits(&c.mean()), bits(&C_A));
    assert_eq!(c.last_segment().map(bits), Some(bits(&c.mean())));
    push_all(&mut c, &seg_b());
    c.end_segment().unwrap();
    let want: Vec<f64> = (0..3).map(|t| (C_A[t] + C_B[t]) / 2.0).collect();
    assert_eq!(bits(&c.mean()), bits(&want));
}

/// Y-4 (M12 test 2): a rejected `end_segment` (fewer than n_lags samples, "nothing changes")
/// leaves `last_segment()` as it was: `None` before any segment, C_A after segment A.
#[test]
fn rejected_end_segment_leaves_last_segment() {
    let mut c = CentroidCorrelation::new(3, 2).unwrap();
    push_all(&mut c, &seg_a()[..2]);
    assert!(c.end_segment().is_err(), "2 samples < n_lags = 3");
    assert_eq!(c.last_segment(), None, "rejected first segment");
    push_all(&mut c, &seg_a()[2..]);
    c.end_segment().unwrap();
    // The two rejected samples stayed, so segment A is complete: C_A.
    assert_eq!(c.last_segment().map(bits), Some(bits(&C_A)));
    push_all(&mut c, &seg_b()[..2]);
    assert!(c.end_segment().is_err(), "2 samples < n_lags = 3");
    assert_eq!(
        c.last_segment().map(bits),
        Some(bits(&C_A)),
        "rejected end_segment changed last_segment"
    );
    assert_eq!(c.n_segments(), 1);
}

/// Y-4 (M12 test 2, decision 5): `to_bytes` is unchanged (8·(3 + 2·n_lags) bytes, the M7 layout:
/// no `last_segment` in it); `from_bytes` gives `last_segment() == None`, and
/// `from_bytes(&c.to_bytes()) == c` still holds for an accumulator whose `last_segment` is set.
#[test]
fn bytes_round_trip_drops_last_segment() {
    let mut c = CentroidCorrelation::new(3, 2).unwrap();
    push_all(&mut c, &seg_a());
    c.end_segment().unwrap();
    push_all(&mut c, &seg_b());
    c.end_segment().unwrap();
    assert!(c.last_segment().is_some());
    let b = c.to_bytes().unwrap();
    assert_eq!(b.len(), 8 * (3 + 2 * 3), "to_bytes layout changed");
    let r = CentroidCorrelation::from_bytes(&b).unwrap();
    assert_eq!(r.last_segment(), None, "from_bytes must not restore it");
    assert_eq!(r, c, "from_bytes(to_bytes(c)) == c");
    assert_eq!(r.to_bytes().unwrap(), b);
    // The restored accumulator continues: its next segment is reported.
    let mut r = r;
    push_all(&mut r, &seg_a());
    r.end_segment().unwrap();
    assert_eq!(r.last_segment().map(bits), Some(bits(&C_A)));
    assert_eq!(r.n_segments(), 3);
}
