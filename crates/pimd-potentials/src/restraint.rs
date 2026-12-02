//! Centroid collective-variable restraints (SPEC R-1 … R-5).

use std::f64::consts::PI;

use pimd_core::{Beads, Cell};

use crate::error::PotentialError;
use crate::potential::{Evaluation, Potential};

/// Collective variable evaluated on bead centroids q̄_i = (1/P) Σ_j q_{j,i} (R-1). Displacements
/// use `Cell::min_image` with a cell and plain differences without one (C-1, C-2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cv {
    /// Minimum-image distance |q̄_b − q̄_a| (bohr); a ≠ b.
    Distance {
        /// First atom index.
        a: usize,
        /// Second atom index.
        b: usize,
    },
    /// Difference |q̄_b − q̄_a| − |q̄_d − q̄_c| (bohr); a ≠ b, c ≠ d.
    DistanceDiff {
        /// First atom of the first distance.
        a: usize,
        /// Second atom of the first distance.
        b: usize,
        /// First atom of the subtracted distance.
        c: usize,
        /// Second atom of the subtracted distance.
        d: usize,
    },
    /// Proper torsion angle a–b–c–d in (−π, π] (rad, IUPAC sign convention); four distinct atoms.
    Dihedral {
        /// First atom.
        a: usize,
        /// Second atom (start of the central bond).
        b: usize,
        /// Third atom (end of the central bond).
        c: usize,
        /// Fourth atom.
        d: usize,
    },
}

/// One centroid CV restraint (R-2): harmonic when `half_width == 0.0`, flat-bottom otherwise;
/// `k == 0.0` only monitors the CV (R-4).
///
/// Units: bohr and Eh/bohr² for `Distance` / `DistanceDiff`; rad and Eh/rad² for `Dihedral`.
#[derive(Debug, Clone, PartialEq)]
pub struct Restraint {
    /// The collective variable s.
    pub cv: Cv,
    /// Target s_0 (bohr or rad).
    pub target: f64,
    /// Flat-bottom half-width w ≥ 0 (bohr or rad; w ≤ π for `Dihedral`).
    pub half_width: f64,
    /// Force constant k ≥ 0 (Eh/bohr² or Eh/rad²).
    pub k: f64,
}

impl Restraint {
    /// Evaluates the CV value s (bohr or rad) and the bias energy U(s) (Eh) at the centroids
    /// `centroids` (length N, bohr), and adds the centroid forces −∇_{q̄_i} U (Eh/bohr) to
    /// `forces_out` (length N). With k = 0 or |δ| ≤ w, U = 0 and nothing is added.
    ///
    /// Errors: `PotentialError::InvalidParameter` for invalid atom indices or parameters (R-5);
    /// `PotentialError::ShapeMismatch` when `forces_out.len() != centroids.len()`;
    /// `PotentialError::Backend` for a singular geometry (zero distance, collinear dihedral
    /// bonds; R-4), whatever k and w.
    pub fn evaluate_centroid(
        &self,
        centroids: &[[f64; 3]],
        cell: Option<&Cell>,
        forces_out: &mut [[f64; 3]],
    ) -> Result<(f64, f64), PotentialError> {
        self.validate(centroids.len())?;
        if forces_out.len() != centroids.len() {
            return Err(PotentialError::ShapeMismatch {
                expected: centroids.len(),
                actual: forces_out.len(),
            });
        }
        let (s, u, _) = self.apply(centroids, cell, forces_out)?;
        Ok((s, u))
    }

    /// As `evaluate_centroid`, also reporting whether the bias is active (k > 0 and |δ| > w),
    /// i.e. whether anything was added to `forces_out`.
    fn apply(
        &self,
        centroids: &[[f64; 3]],
        cell: Option<&Cell>,
        forces_out: &mut [[f64; 3]],
    ) -> Result<(f64, f64, bool), PotentialError> {
        let geometry = CvGeometry::new(&self.cv, centroids, cell)?;
        let s = geometry.value();
        let delta = match self.cv {
            Cv::Dihedral { .. } => wrap_pi(s - self.target),
            Cv::Distance { .. } | Cv::DistanceDiff { .. } => s - self.target,
        };
        let excess = delta.abs() - self.half_width;
        if self.k == 0.0 || excess <= 0.0 {
            return Ok((s, 0.0, false));
        }
        let u = 0.5 * self.k * excess * excess;
        let du_ds = self.k * delta.signum() * excess;
        geometry.add_scaled_gradient(-du_ds, forces_out);
        Ok((s, u, true))
    }

    fn atoms(&self) -> Vec<usize> {
        match self.cv {
            Cv::Distance { a, b } => vec![a, b],
            Cv::DistanceDiff { a, b, c, d } | Cv::Dihedral { a, b, c, d } => vec![a, b, c, d],
        }
    }

    fn validate(&self, n_atoms: usize) -> Result<(), PotentialError> {
        let atoms = self.atoms();
        if let Some(&i) = atoms.iter().find(|&&i| i >= n_atoms) {
            return Err(PotentialError::InvalidParameter {
                what: "restraint atom index",
                value: i as f64,
            });
        }
        let distinct = match self.cv {
            Cv::Distance { a, b } => a != b,
            Cv::DistanceDiff { a, b, c, d } => a != b && c != d,
            Cv::Dihedral { .. } => (0..4).all(|x| (x + 1..4).all(|y| atoms[x] != atoms[y])),
        };
        if !distinct {
            return Err(PotentialError::InvalidParameter {
                what: "restraint atom indices (must be distinct)",
                value: atoms[0] as f64,
            });
        }
        if !self.target.is_finite() {
            return Err(PotentialError::InvalidParameter {
                what: "restraint target",
                value: self.target,
            });
        }
        if !(self.k.is_finite() && self.k >= 0.0) {
            return Err(PotentialError::InvalidParameter {
                what: "restraint k",
                value: self.k,
            });
        }
        let max_width = match self.cv {
            Cv::Dihedral { .. } => PI,
            Cv::Distance { .. } | Cv::DistanceDiff { .. } => f64::INFINITY,
        };
        if !(self.half_width.is_finite() && self.half_width >= 0.0 && self.half_width <= max_width)
        {
            return Err(PotentialError::InvalidParameter {
                what: "restraint half_width",
                value: self.half_width,
            });
        }
        Ok(())
    }
}

/// x wrapped into (−π, π].
fn wrap_pi(x: f64) -> f64 {
    let mut y = x % (2.0 * PI);
    if y > PI {
        y -= 2.0 * PI;
    }
    if y <= -PI {
        y += 2.0 * PI;
    }
    y
}

fn displacement(from: [f64; 3], to: [f64; 3], cell: Option<&Cell>) -> [f64; 3] {
    let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    match cell {
        Some(c) => c.min_image(d),
        None => d,
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add_scaled(out: &mut [f64; 3], scale: f64, v: [f64; 3]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o += scale * x;
    }
}

/// One minimum-image bond a → b with its length (> 0).
struct Bond {
    a: usize,
    b: usize,
    r: [f64; 3],
    len: f64,
}

impl Bond {
    fn new(
        a: usize,
        b: usize,
        x: &[[f64; 3]],
        cell: Option<&Cell>,
    ) -> Result<Bond, PotentialError> {
        let r = displacement(x[a], x[b], cell);
        let len = dot(r, r).sqrt();
        if !(r.into_iter().all(f64::is_finite) && len > 0.0 && len.is_finite()) {
            return Err(PotentialError::Backend(format!(
                "restraint: zero or non-finite distance between atoms {a} and {b} (R-4)"
            )));
        }
        Ok(Bond { a, b, r, len })
    }

    /// Adds scale·∇|r_ab| (∂/∂x_b = r̂, ∂/∂x_a = −r̂).
    fn add_scaled_gradient(&self, scale: f64, out: &mut [[f64; 3]]) {
        let unit = self.r.map(|v| v / self.len);
        add_scaled(&mut out[self.b], scale, unit);
        add_scaled(&mut out[self.a], -scale, unit);
    }
}

/// A CV evaluated at fixed centroids, with what its gradient needs (R-1).
enum CvGeometry {
    Distance(Bond),
    DistanceDiff(Bond, Bond),
    Dihedral {
        atoms: [usize; 4],
        b1: [f64; 3],
        b2: [f64; 3],
        b3: [f64; 3],
        m: [f64; 3],
        n: [f64; 3],
    },
}

impl CvGeometry {
    fn new(cv: &Cv, x: &[[f64; 3]], cell: Option<&Cell>) -> Result<CvGeometry, PotentialError> {
        Ok(match *cv {
            Cv::Distance { a, b } => CvGeometry::Distance(Bond::new(a, b, x, cell)?),
            Cv::DistanceDiff { a, b, c, d } => {
                CvGeometry::DistanceDiff(Bond::new(a, b, x, cell)?, Bond::new(c, d, x, cell)?)
            }
            Cv::Dihedral { a, b, c, d } => {
                let b1 = displacement(x[a], x[b], cell);
                let b2 = displacement(x[b], x[c], cell);
                let b3 = displacement(x[c], x[d], cell);
                let b2_sq = dot(b2, b2);
                let m = cross(b1, b2);
                let n = cross(b2, b3);
                let m_sq = dot(m, m);
                let n_sq = dot(n, n);
                let finite_vecs = b1.into_iter().chain(b2).chain(b3).all(f64::is_finite);
                if !(finite_vecs
                    && b2_sq > 0.0
                    && b2_sq.is_finite()
                    && m_sq > 0.0
                    && m_sq.is_finite()
                    && n_sq > 0.0
                    && n_sq.is_finite())
                {
                    return Err(PotentialError::Backend(format!(
                        "restraint: collinear or non-finite bonds in dihedral {a}-{b}-{c}-{d} (R-4)"
                    )));
                }
                CvGeometry::Dihedral {
                    atoms: [a, b, c, d],
                    b1,
                    b2,
                    b3,
                    m,
                    n,
                }
            }
        })
    }

    /// s in bohr, or the IUPAC torsion in (−π, π] rad.
    fn value(&self) -> f64 {
        match self {
            CvGeometry::Distance(r) => r.len,
            CvGeometry::DistanceDiff(r1, r2) => r1.len - r2.len,
            CvGeometry::Dihedral { b1, b2, m, n, .. } => {
                let phi = (dot(*b2, *b2).sqrt() * dot(*b1, *n)).atan2(dot(*m, *n));
                // atan2 returns −π for a −0.0 first argument; R-1 wants (−π, π].
                if phi <= -PI { phi + 2.0 * PI } else { phi }
            }
        }
    }

    /// Adds scale·∇_{q̄_i} s to `out[i]` for every atom of the CV.
    fn add_scaled_gradient(&self, scale: f64, out: &mut [[f64; 3]]) {
        match self {
            CvGeometry::Distance(r) => r.add_scaled_gradient(scale, out),
            CvGeometry::DistanceDiff(r1, r2) => {
                r1.add_scaled_gradient(scale, out);
                r2.add_scaled_gradient(-scale, out);
            }
            CvGeometry::Dihedral {
                atoms: [a, b, c, d],
                b1,
                b2,
                b3,
                m,
                n,
            } => {
                // Blondel & Karplus, J. Comput. Chem. 17, 1132 (1996), in bond-vector form.
                let b2_sq = dot(*b2, *b2);
                let b2_len = b2_sq.sqrt();
                let grad_a = m.map(|v| -b2_len * v / dot(*m, *m));
                let grad_d = n.map(|v| b2_len * v / dot(*n, *n));
                let f1 = dot(*b1, *b2) / b2_sq;
                let f3 = dot(*b3, *b2) / b2_sq;
                let grad_b: [f64; 3] =
                    std::array::from_fn(|k| f3 * grad_d[k] - (1.0 + f1) * grad_a[k]);
                let grad_c: [f64; 3] =
                    std::array::from_fn(|k| f1 * grad_a[k] - (1.0 + f3) * grad_d[k]);
                add_scaled(&mut out[*a], scale, grad_a);
                add_scaled(&mut out[*b], scale, grad_b);
                add_scaled(&mut out[*c], scale, grad_c);
                add_scaled(&mut out[*d], scale, grad_d);
            }
        }
    }
}

/// Wraps any `Potential` with centroid CV restraints (R-1 … R-5): adds U_bias(q̄) to every bead's
/// energy and −∇_{q̄_i} U_bias to every bead's force on atom i (R-3).
pub struct RestrainedPotential {
    inner: Box<dyn Potential>,
    n_atoms: usize,
    restraints: Vec<Restraint>,
}

impl RestrainedPotential {
    /// Wraps `inner` for `n_atoms` atoms with `restraints` (applied in order, D-3).
    ///
    /// Errors: `PotentialError::InvalidParameter` for an atom index ≥ `n_atoms`, indices that
    /// R-1 requires to be distinct but are not, a non-finite parameter, k < 0, w < 0, or w > π
    /// for `Dihedral` (R-5).
    pub fn new(
        inner: Box<dyn Potential>,
        n_atoms: usize,
        restraints: Vec<Restraint>,
    ) -> Result<Self, PotentialError> {
        for r in &restraints {
            r.validate(n_atoms)?;
        }
        Ok(RestrainedPotential {
            inner,
            n_atoms,
            restraints,
        })
    }

    /// Evaluates the total bias U_bias(q̄) (Eh) and every restraint's CV value (bohr or rad, in
    /// restraint order) for `positions` (`[P, N, 3]`, bohr) without invoking the inner potential
    /// (for `cv.csv` logging).
    ///
    /// Errors: `ShapeMismatch` for a wrong atom count; `Backend` for a singular geometry (R-4) or
    /// for P = 0 with restraints (no centroid).
    pub fn eval_cvs(
        &self,
        positions: &Beads,
        cell: Option<&Cell>,
    ) -> Result<(f64, Vec<f64>), PotentialError> {
        self.check_atoms(positions)?;
        if self.restraints.is_empty() {
            return Ok((0.0, Vec::new()));
        }
        if positions.n_beads() == 0 {
            return Err(PotentialError::Backend(
                "restraint: no beads, so no centroid".to_string(),
            ));
        }
        let (u, values, _, _) = self.bias(&positions.centroid(), cell)?;
        Ok((u, values))
    }

    fn check_atoms(&self, positions: &Beads) -> Result<(), PotentialError> {
        if positions.n_atoms() != self.n_atoms {
            return Err(PotentialError::ShapeMismatch {
                expected: self.n_atoms,
                actual: positions.n_atoms(),
            });
        }
        Ok(())
    }

    /// (U_bias, CV values, centroid forces −∇U_bias, whether any restraint is active), restraints
    /// accumulated in index order (D-3).
    #[allow(clippy::type_complexity)]
    fn bias(
        &self,
        centroids: &[[f64; 3]],
        cell: Option<&Cell>,
    ) -> Result<(f64, Vec<f64>, Vec<[f64; 3]>, bool), PotentialError> {
        let mut forces = vec![[0.0; 3]; centroids.len()];
        let mut u_total = 0.0;
        let mut values = Vec::with_capacity(self.restraints.len());
        let mut active = false;
        for r in &self.restraints {
            let (s, u, on) = r.apply(centroids, cell, &mut forces)?;
            values.push(s);
            if on {
                u_total += u;
                active = true;
            }
        }
        Ok((u_total, values, forces, active))
    }
}

impl Potential for RestrainedPotential {
    /// The inner potential's energies and forces plus the centroid bias (R-3). `virial` is `None`
    /// when any restraint has k > 0, else the inner potential's (R-5). When no restraint is
    /// active (all k = 0 or inside the flat bottom) the inner energies and forces are returned
    /// unchanged, bit for bit.
    ///
    /// Errors: `Unsupported` for `subset = Some` (P-4); `ShapeMismatch` for a wrong atom count
    /// (P-1); `Backend` for a singular geometry (R-4); errors of the inner potential.
    fn evaluate(
        &mut self,
        positions: &Beads,
        cell: Option<&Cell>,
        subset: Option<&[usize]>,
    ) -> Result<Evaluation, PotentialError> {
        if subset.is_some() {
            return Err(PotentialError::Unsupported);
        }
        self.check_atoms(positions)?;
        let mut eval = self.inner.evaluate(positions, cell, None)?;
        if self.restraints.iter().any(|r| r.k > 0.0) {
            eval.virial = None;
        }
        let p = positions.n_beads();
        if self.restraints.is_empty() || p == 0 {
            return Ok(eval);
        }
        let (u_bias, _, bias_forces, active) = self.bias(&positions.centroid(), cell)?;
        if !active {
            return Ok(eval);
        }
        for e in &mut eval.energies {
            *e += u_bias;
        }
        for j in 0..p {
            for (i, g) in bias_forces.iter().enumerate() {
                let f = eval.forces.get(j, i);
                eval.forces
                    .set(j, i, [f[0] + g[0], f[1] + g[1], f[2] + g[2]]);
            }
        }
        Ok(eval)
    }
}
