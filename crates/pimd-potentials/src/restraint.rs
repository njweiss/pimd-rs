//! Centroid collective-variable restraints (SPEC R-1 … R-5).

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
    /// `forces_out` (length N).
    ///
    /// Errors: `PotentialError::Backend` for a singular geometry (zero distance, collinear
    /// dihedral bonds; R-4).
    pub fn evaluate_centroid(
        &self,
        centroids: &[[f64; 3]],
        cell: Option<&Cell>,
        forces_out: &mut [[f64; 3]],
    ) -> Result<(f64, f64), PotentialError> {
        let _ = (centroids, cell, forces_out);
        unimplemented!("M14: Restraint::evaluate_centroid (R-1, R-2)")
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
        let _ = (inner, n_atoms, restraints);
        unimplemented!("M14: RestrainedPotential::new (R-5)")
    }

    /// Evaluates the total bias U_bias(q̄) (Eh) and every restraint's CV value (bohr or rad, in
    /// restraint order) for `positions` (`[P, N, 3]`, bohr) without invoking the inner potential
    /// (for `cv.csv` logging).
    ///
    /// Errors: `ShapeMismatch` for a wrong atom count; `Backend` for a singular geometry (R-4).
    pub fn eval_cvs(
        &self,
        positions: &Beads,
        cell: Option<&Cell>,
    ) -> Result<(f64, Vec<f64>), PotentialError> {
        let _ = (positions, cell, &self.inner, self.n_atoms, &self.restraints);
        unimplemented!("M14: RestrainedPotential::eval_cvs (R-1, R-2)")
    }
}

impl Potential for RestrainedPotential {
    /// The inner potential's energies and forces plus the centroid bias (R-3). `virial` is `None`
    /// when any restraint has k > 0, else the inner potential's (R-5).
    ///
    /// Errors: `Unsupported` for `subset = Some` (P-4); `ShapeMismatch` for a wrong atom count
    /// (P-1); `Backend` for a singular geometry (R-4); errors of the inner potential.
    fn evaluate(
        &mut self,
        positions: &Beads,
        cell: Option<&Cell>,
        subset: Option<&[usize]>,
    ) -> Result<Evaluation, PotentialError> {
        let _ = (positions, cell, subset);
        unimplemented!("M14: RestrainedPotential::evaluate (R-3, R-5)")
    }
}
