//! Test-only checkers for the MILESTONE_14 restraint tests, written from SPEC R-1, R-2, C-2 and
//! the IUPAC torsion definition, independently of `pimd_potentials::restraint`.
#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, Potential, PotentialError};

/// Minimum image of C-2 written out: each component x − L·round(x/L), then moved into
/// [−L/2, L/2). `None` (gas phase) returns `d` unchanged (C-1).
pub fn mic(d: [f64; 3], lengths: Option<[f64; 3]>) -> [f64; 3] {
    let Some(l) = lengths else { return d };
    let mut out = [0.0; 3];
    for k in 0..3 {
        let mut x = d[k] - l[k] * (d[k] / l[k]).round();
        while x >= 0.5 * l[k] {
            x -= l[k];
        }
        while x < -0.5 * l[k] {
            x += l[k];
        }
        out[k] = x;
    }
    out
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// R-1 `Distance`: |MIC(x_b − x_a)|.
pub fn distance(x: &[[f64; 3]], a: usize, b: usize, l: Option<[f64; 3]>) -> f64 {
    norm(mic(sub(x[b], x[a]), l))
}

/// R-1 `Dihedral`: atan2(|b2| b1·(b2×b3), (b1×b2)·(b2×b3)) with MIC bond vectors, mapped into
/// (−π, π] (atan2 can return −π for a −0.0 first argument).
pub fn dihedral(
    x: &[[f64; 3]],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    l: Option<[f64; 3]>,
) -> f64 {
    let b1 = mic(sub(x[b], x[a]), l);
    let b2 = mic(sub(x[c], x[b]), l);
    let b3 = mic(sub(x[d], x[c]), l);
    let n1 = cross(b1, b2);
    let n2 = cross(b2, b3);
    let phi = (norm(b2) * dot(b1, n2)).atan2(dot(n1, n2));
    if phi <= -PI { phi + 2.0 * PI } else { phi }
}

/// x wrapped into (−π, π].
pub fn wrap_pi(x: f64) -> f64 {
    let mut y = x % (2.0 * PI);
    if y > PI {
        y -= 2.0 * PI;
    }
    if y <= -PI {
        y += 2.0 * PI;
    }
    y
}

/// R-2: U = 0 for |δ| ≤ w, ½ k (|δ| − w)² otherwise.
pub fn bias(delta: f64, w: f64, k: f64) -> f64 {
    let e = delta.abs() - w;
    if e <= 0.0 { 0.0 } else { 0.5 * k * e * e }
}

/// Every bead of atom i at `centroids[i]` plus the offset `offsets[j][i]`; for the hand-value
/// tests the offsets are exact binary fractions summing to zero over j, so the stored centroid is
/// exactly `centroids[i]`.
pub fn beads_around(centroids: &[[f64; 3]], offsets: &[Vec<[f64; 3]>]) -> Beads {
    let (p, n) = (offsets.len(), centroids.len());
    let mut q = Beads::zeros(p, n);
    for j in 0..p {
        for i in 0..n {
            let o = offsets[j][i];
            let c = centroids[i];
            q.set(j, i, [c[0] + o[0], c[1] + o[1], c[2] + o[2]]);
        }
    }
    q
}

/// Zero-sum offsets for P beads (P = 1: none; P = 4: ±1/4, ±1/8 patterns, exact in binary), per
/// atom index `i` slightly different so beads of different atoms do not coincide.
pub fn ring_offsets(p: usize, n: usize) -> Vec<Vec<[f64; 3]>> {
    let base: Vec<[f64; 3]> = match p {
        1 => vec![[0.0; 3]],
        4 => vec![
            [0.25, -0.125, 0.0625],
            [-0.25, 0.125, 0.0625],
            [0.125, 0.25, -0.0625],
            [-0.125, -0.25, -0.0625],
        ],
        _ => panic!("ring_offsets: P = {p} not tabulated"),
    };
    (0..p)
        .map(|j| {
            (0..n)
                .map(|i| {
                    let s = if i % 2 == 0 { 1.0 } else { -0.5 };
                    base[j].map(|x| s * x)
                })
                .collect()
        })
        .collect()
}

/// SplitMix64 (Steele, Lea, Flood 2014): seeded, deterministic, test-only.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// The virial the `Inner` test potential reports (arbitrary, distinct entries).
pub const INNER_VIRIAL: [[f64; 3]; 3] = [[1.5, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.25]];

/// Inner potential for the wrapper tests: V(q_j) = Σ_i ½ κ |q_{j,i}|² + 0.01·j (Eh), force −κ q,
/// virial `Some(INNER_VIRIAL)` when `with_virial`. Ignores the cell; accepts any atom count.
/// Counts its calls.
pub struct Inner {
    pub kappa: f64,
    pub with_virial: bool,
    pub calls: std::rc::Rc<std::cell::Cell<usize>>,
}

impl Inner {
    pub fn new(kappa: f64, with_virial: bool) -> Inner {
        Inner {
            kappa,
            with_virial,
            calls: Default::default(),
        }
    }

    /// Energies and forces of this potential, computed directly (expectation side).
    pub fn reference(&self, q: &Beads) -> (Vec<f64>, Beads) {
        let (p, n) = (q.n_beads(), q.n_atoms());
        let mut e = vec![0.0; p];
        let mut f = Beads::zeros(p, n);
        for j in 0..p {
            e[j] = 0.01 * j as f64;
            for i in 0..n {
                let x = q.get(j, i);
                e[j] += 0.5 * self.kappa * dot(x, x);
                f.set(j, i, x.map(|v| -self.kappa * v));
            }
        }
        (e, f)
    }
}

impl Potential for Inner {
    fn evaluate(
        &mut self,
        positions: &Beads,
        _cell: Option<&Cell>,
        _subset: Option<&[usize]>,
    ) -> Result<Evaluation, PotentialError> {
        self.calls.set(self.calls.get() + 1);
        let (energies, forces) = self.reference(positions);
        Ok(Evaluation {
            energies,
            forces,
            virial: self.with_virial.then_some(INNER_VIRIAL),
        })
    }
}
