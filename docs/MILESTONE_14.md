# Milestone 14: centroid CV restraints, umbrella sampling outputs, and per-atom `K_vir`

Status: **approved (owner, 2026-12-01)**; decisions 1a, 2a, 3a, 4a, 5a confirmed and SPEC `E-10` / `R-1` … `R-5` added. One engine phase (A/B/C per `docs/WORKFLOW.md`).

Crates touched:
- `pimd-estimators`: per-atom virial kinetic energy `kinetic_virial_per_atom` (`E-10`).
- `pimd-potentials`: centroid collective variables (`distance`, `dihedral`, `distance_diff`), harmonic and flat-bottom centroid restraints (`Restraint`, `RestrainedPotential` wrapper implementing `Potential`, `R-1` … `R-5`).
- `pimd-cli`: `[[restraints]]` TOML array, `[output]` `cv_every` / `k_vir_atoms`, `cv.csv` and `k_vir.csv` outputs (checkpoint/restart safe), `Config::hash()` update (restraints inside hash; new output selectors outside hash).

`pimd-core`, `pimd-integrators`, `pimd-socket`, and `pimd-torch` are unchanged. Allowed new dependencies: none.

---

## Goal

Enable free-energy calculations (umbrella sampling PMFs and per-atom mass-TI / H/D isotope-effect decomposition) for hypothesis-driven condensed-phase ML-PIMD studies (starting with `docs/experiments/chameleonic-imhb-nqe.md`), while preserving exact ring-polymer statistics, $O(\Delta t^2)$ Hamiltonian conservation, bitwise determinism (`D-3`), and gas-phase/PBC unity (`C-1`):

1. **Centroid collective-variable restraints (`R-1` … `R-5`):** Harmonic and flat-bottom bias potentials acting on bead centroids $\bar{q}_i = \frac{1}{P}\sum_{j=0}^{P-1} q_{j,i}$ for `distance`, `dihedral`, and `distance_diff` CVs, wrapped cleanly around any `Potential` without modifying `pimd-integrators` or any model backend.
2. **CV output (`cv.csv`):** Deterministic per-step log of bias energy $U_{\text{bias}}(\bar{q})$ and every configured CV value for WHAM/MBAR post-processing.
3. **Per-atom virial kinetic energy (`E-10`, `k_vir.csv`):** Decompose `E-2` into per-atom contributions $K_{\text{vir}, i}$ so thermodynamic integration over atomic mass ($m_i(\lambda) = m_i / \lambda^2$, already supported via `system.masses_amu`) gives exact per-atom NQE and H/D isotope free energies.

---

## Already done

M1–M13 merged (`main` at `9a75115`). Relevant pieces:
- `pimd_estimators::kinetic_virial` (`E-2`): computes total $K_{\text{vir}} = \frac{3N}{2\beta} - \frac{1}{2P}\sum_{j,i} (q_{j,i} - \bar{q}_i)\cdot F_{j,i}$.
- `pimd_core::Cell::min_image`: orthorhombic minimum-image vector (`C-2`).
- `pimd_cli`: `system.masses_amu` already supports arbitrary per-atom masses (including scaled masses for mass-TI and deuterium); `Driver` checkpoint/restart with `Config::hash()`.

---

## Decisions for owner confirmation

1. **Bias energy in `observables.csv` vs. `cv.csv`:**
   - **Recommended (1a):** `RestrainedPotential` adds $+U_{\text{bias}}(\bar{q})$ to each bead's `energies[j]` and $-\nabla_{\bar{q}_i} U_{\text{bias}}(\bar{q})$ to each bead's `forces[j, i]`. This keeps $\sum_j E_j = \sum_j V(q_j) + P\cdot U_{\text{bias}}(\bar{q})$ exact for `hamiltonian()` (`H_P` conservation under `Thermostat::Off`, `T-3`) and keeps `RingPolymerSim` completely untouched. `observables.csv` logs total (biased) `v_mean` / `e_prim` / `e_vir` consistently, while `cv.csv` logs `u_bias_eh` so unbiased potential energy is `v_mean - u_bias_eh / N`.
   - Alternative (1b): teach `RingPolymerSim` / `Driver` to separate `V` and `U_bias` so `observables.csv` logs unbiased `v_mean` (more invasive; `E_vir` would disagree with `H_P` unless a new column is added).
2. **Restraint parameterization (harmonic + flat-bottom unified):**
   - **Recommended (2a):** One unified bias form per restraint: `target` ($s_0$), `k` (force constant $\ge 0$), and optional `half_width` ($w \ge 0$, default `0.0`).
     - Excess displacement $\delta = \text{diff}(s, s_0)$ (signed difference, wrapped into $(-\pi, \pi]$ for `dihedral`).
     - If $|\delta| \le w$: $U = 0$, $\partial U/\partial s = 0$.
     - If $|\delta| > w$: let $e = |\delta| - w$; $U = \frac{1}{2} k e^2$, $\partial U/\partial s = k \cdot \text{sign}(\delta) \cdot e$.
     - With `half_width = 0.0` this is a standard harmonic umbrella window; with `half_width > 0.0` it is a symmetric flat-bottom basin wall (handles dihedral wrap-around at $\pm 180^\circ$ seamlessly without branch-cut jumps).
     - Note: allowing `k = 0.0` turns any `[[restraints]]` entry into a **monitoring-only CV** (logged to `cv.csv` with zero bias force — handy for auxiliary dihedrals like $\phi, \psi$ in Ac-Ala-NHMe!).
   - Alternative (2b): separate `kind = "harmonic"` vs `kind = "flat_bottom"` with `lower`/`upper` bounds (more keys; dihedral lower/upper requires wrap conventions).
3. **TOML units for `[[restraints]]`:**
   - **Recommended (3a):** User-facing chemistry units matching the rest of `pimd-cli` (`U-3`, converted at parse time via `pimd_core::units`, which already defines `HARTREE_IN_KCAL_PER_MOL` in `U-2`):
     - `distance` / `distance_diff`: `target_angstrom`, `half_width_angstrom` (Å), `k_kcal_mol_angstrom2` (kcal/(mol·Å²)).
     - `dihedral`: `target_deg`, `half_width_deg` (degrees), `k_kcal_mol_rad2` (kcal/(mol·rad²)).
     - `cv.csv` columns: `step, time_fs, u_bias_eh, cv_0_angstrom` / `cv_0_deg`, … (distances in Å, dihedrals in degrees `(-180, 180]`).
   - Alternative (3b): atomic units (`bohr`, `rad`, `Eh/bohr²`) or `eV` instead of `kcal/mol`.
4. **Per-atom `K_vir` output (`k_vir.csv`):**
   - **Recommended (4a):** `[output]` optional key `k_vir_atoms`: either a list of 0-based atom indices (`k_vir_atoms = [0, 1, 2]`, non-empty, unique or ordered as given, each `< n_atoms`) or `"all"` (all `0..n_atoms`). When present, writes `k_vir.csv` every `stride` production steps (matching `observables.csv` cadence and restart append behavior) with columns `step, time_fs, k_vir_<idx>_eh, ...` in Eh. Also expose `pimd_estimators::kinetic_virial_per_atom(&q, &forces, beta) -> Vec<f64>`.
   - Alternative (4b): always write only the time-averaged per-atom summary at run end (loses block-averaging error bars unless computed per step!). Per-step `k_vir.csv` at `stride` gives full block-averaged SEM for any subset of atoms and is tiny (~50 KB for 20 solute atoms × 2000 rows).
5. **Checkpoint & `Config::hash()` rules:**
   - **Recommended (5a):** `restraints` (CV types, atom indices, targets, half-widths, force constants) are **inside `Config::hash()`** (they alter the forces and trajectory). `cv_every` (default `stride` when `restraints` is non-empty) and `k_vir_atoms` live in `[output]` and stay **outside `Config::hash()`**, matching `trajectory_every` and `rdf`. No checkpoint format version bump needed (restarting appends to `cv.csv` and `k_vir.csv` from `step + 1`, exactly like `observables.csv` and `trajectory.xyz`, with zero change to existing runs that omit `[[restraints]]` and `k_vir_atoms`).

---

## SPEC text to add (upon owner approval)

### Section 8 (Estimators), after E-9:
- **E-10** Per-atom virial kinetic energy: $K_{\text{vir}, i} = \frac{3}{2\beta} - \frac{1}{2P}\sum_{j=0}^{P-1} (q_{j,i} - \bar{q}_i)\cdot F_{j,i}$ in Eh for each atom $i = 0 \dots N-1$, summed $j$ ascending then dimension $d$ ascending (`D-3`). At $P = 1$, $K_{\text{vir}, i} = \frac{3}{2\beta}$ for every $i$. $\sum_i K_{\text{vir}, i} = K_{\text{vir}}$ (`E-2`) to floating-point rounding. Forces are $-\nabla V$ (`S-3`, `E-6`); any pure centroid restraint adds an identical force to every bead of atom $i$ and therefore contributes identically zero to $K_{\text{vir}, i}$.

### New Section 9b (Centroid collective-variable restraints):
- **R-1** Centroid collective variables evaluate a scalar function $s(\bar{q})$ on the bead centroids $\bar{q}_i = \frac{1}{P}\sum_{j=0}^{P-1} q_{j,i}$ (in bohr, `U-1`). All inter-atomic displacement vectors use `Cell::min_image` when `cell = Some` and plain differences when `cell = None` (`C-1`, `C-2`):
  - `Distance { a, b }`: $s = |r_{ab}|$, $r_{ab} = \text{MIC}(\bar{q}_b - \bar{q}_a)$ (bohr; $a \ne b$).
  - `DistanceDiff { a, b, c, d }`: $s = |r_{ab}| - |r_{cd}|$ (bohr; $a \ne b$, $c \ne d$).
  - `Dihedral { a, b, c, d }`: proper torsion angle $\phi \in (-\pi, \pi]$ (rad, IUPAC sign convention: $\text{atan2}(|b_2|\,b_1\cdot(b_2\times b_3),\, (b_1\times b_2)\cdot(b_2\times b_3))$ with $b_1 = \text{MIC}(\bar{q}_b - \bar{q}_a)$, $b_2 = \text{MIC}(\bar{q}_c - \bar{q}_b)$, $b_3 = \text{MIC}(\bar{q}_d - \bar{q}_c)$; four distinct atoms).
- **R-2** Unified flat-bottom / harmonic bias: for target $s_0$, half-width $w \ge 0$, force constant $k \ge 0$ (all in atomic units: Eh/bohr² or Eh/rad²):
  - $\delta = s - s_0$ for `Distance`/`DistanceDiff`; $\delta = \text{wrap}_{(-\pi,\pi]}(s - s_0)$ for `Dihedral` ($w \le \pi$).
  - $U(s) = 0$ for $|\delta| \le w$; $U(s) = \frac{1}{2} k (|\delta| - w)^2$ for $|\delta| > w$.
  - $dU/ds = 0$ for $|\delta| \le w$; $dU/ds = k\,\text{sign}(\delta)\,(|\delta| - w)$ for $|\delta| > w$.
- **R-3** Ring-polymer coupling (`RP-3`): because the ring polymer is sampled at $\beta_P = \beta / P$, adding physical free-energy bias $U_{\text{bias}}(\bar{q}) = \sum_m U_m(s_m(\bar{q}))$ adds $P\cdot U_{\text{bias}}(\bar{q})$ to $H_P$. Therefore `RestrainedPotential` adds $+U_{\text{bias}}(\bar{q})$ to every bead's `energies[j]` and adds $-\nabla_{\bar{q}_i} U_{\text{bias}}(\bar{q}) = -\sum_m \frac{dU_m}{ds_m}\nabla_{\bar{q}_i} s_m(\bar{q})$ to every bead's `forces[j, i]` (accumulated in restraint index order, `D-3`). For `P = 1` this reduces to the classical restraint (`RP-6`).
- **R-4** Singular geometries: zero distance $|r_{ab}| = 0$ or collinear dihedral bonds $|b_1 \times b_2| = 0$ or $|b_2 \times b_3| = 0$ unconditionally return `PotentialError::Backend(String)` (never `NaN`/`Inf`, even with `k = 0` or inside a flat bottom; Q48 item 2). `k = 0.0` (monitoring-only) adds zero energy and zero force for non-singular geometries.
- **R-5** Validation & delegation: `RestrainedPotential::new` validates atom indices (distinct as required by `R-1`, `< n_atoms`), finite parameters, $k \ge 0$, $w \ge 0$ ($w \le \pi$ for `Dihedral`), else `PotentialError::InvalidParameter`. `evaluate` checks `subset = Some` → `Unsupported` (`P-4`) and atom count → `ShapeMismatch` (`P-1`), delegates to the inner potential, returns `virial: None` when any restraint has `k > 0.0` (else passes inner `virial` through), and combines energies/forces deterministically (`D-3`).

---

## Clarifications (Q48, confirmed 2026-12-01)

- `R-4` singular geometries: zero distance (`|r_ab| == 0`) and collinear dihedral bonds unconditionally return `PotentialError::Backend`, regardless of `k` or flat-bottom interior.
- `Restraint::evaluate_centroid` accumulates `−∇_{q̄_i} U` into `forces_out` (leaving prefilled values and non-CV atoms untouched); `RestrainedPotential::eval_cvs` checks atom count, never invokes the inner potential, and returns unscaled `U_bias` (not `× P`); `evaluate` delegates once and returns `virial: None` whenever any `k > 0.0`.
- `Config` gains `restraints: Vec<Restraint>`, `OutputConfig` gains `cv_every: Option<usize>` and `k_vir_atoms: Option<Vec<usize>>`; `cv_every` without `[[restraints]]` is rejected; `k_vir_atoms` entries must be distinct and `"all"` is case-sensitive; `half_width_deg = 180` is accepted; pre-M14 hashes without restraints stay unchanged.
- `cv.csv` (`step,time_fs,u_bias_eh,cv_<m>_<angstrom|deg>...` at `s % cv_every == 0`) and `k_vir.csv` (`step,time_fs,k_vir_<i>_eh...` at `s % stride == 0`) write header + post-checkpoint rows on restart (matching `observables.csv`); monitor-only (`k = 0`) restraints leave `observables.csv` byte-identical to unrestrained runs.
- `kinetic_virial_per_atom` shape-mismatch panics include `"shape"` in the message.

## In scope

| ID | Crate | What |
|---|---|---|
| E-10 | `pimd-estimators` | `kinetic_virial_per_atom(q, forces, beta) -> Vec<f64>` |
| R-1 … R-5 | `pimd-potentials` | `Cv`, `Restraint`, `RestrainedPotential<P>` (or `Box<dyn Potential>`); analytic CV values & gradients, gas phase + PBC (`C-1`, `C-2`), unified harmonic/flat-bottom bias, exact `H_P` coupling |
| Config & CLI | `pimd-cli` | `[[restraints]]` TOML array, `[output]` `cv_every` and `k_vir_atoms`, `cv.csv` and `k_vir.csv` writers (checkpoint/restart safe), `Config::hash()` including restraints |

---

## Public API (stubs)

```rust
// pimd_estimators::energy (re-exported from pimd_estimators)
/// Per-atom virial kinetic energy K_vir,i (Eh) for each atom i = 0..N (E-10, E-2).
/// `q` and `forces` have shape `[P, N, 3]` (bohr, Eh/bohr); `beta` in Eh^-1.
/// Panics on mismatched shapes (Q4).
pub fn kinetic_virial_per_atom(q: &Beads, forces: &Beads, beta: f64) -> Vec<f64>;
```

```rust
// pimd_potentials::restraint (re-exported from pimd_potentials)
/// Collective variable evaluated on bead centroids (R-1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cv {
    /// Minimum-image distance |q̄_b − q̄_a| (bohr).
    Distance { a: usize, b: usize },
    /// Difference |q̄_b − q̄_a| − |q̄_d − q̄_c| (bohr).
    DistanceDiff { a: usize, b: usize, c: usize, d: usize },
    /// Proper torsion angle a–b–c–d in (−π, π] (rad, IUPAC sign convention).
    Dihedral { a: usize, b: usize, c: usize, d: usize },
}

/// One centroid CV restraint (R-2): harmonic when `half_width == 0.0`, flat-bottom otherwise.
/// Units: bohr and Eh/bohr² for Distance/DistanceDiff; rad and Eh/rad² for Dihedral.
#[derive(Debug, Clone, PartialEq)]
pub struct Restraint {
    pub cv: Cv,
    pub target: f64,
    pub half_width: f64,
    pub k: f64,
}

impl Restraint {
    /// Evaluates CV value s (bohr or rad), bias energy U(s) (Eh), and accumulates
    /// centroid forces −∇_{q̄_i} U (Eh/bohr) into `forces_out` (len N, `[f64; 3]`).
    pub fn evaluate_centroid(
        &self,
        centroids: &[[f64; 3]],
        cell: Option<&Cell>,
        forces_out: &mut [[f64; 3]],
    ) -> Result<(f64, f64), PotentialError>;
}

/// Wraps any `Potential` with centroid CV restraints (R-1 … R-5).
pub struct RestrainedPotential { /* inner: Box<dyn Potential>, restraints: Vec<Restraint>, n_atoms: usize */ }

impl RestrainedPotential {
    pub fn new(
        inner: Box<dyn Potential>,
        n_atoms: usize,
        restraints: Vec<Restraint>,
    ) -> Result<Self, PotentialError>;

    /// Evaluates CV values and total U_bias (Eh) for `positions` (`[P, N, 3]`, bohr)
    /// without invoking the inner potential (for `cv.csv` logging).
    pub fn eval_cvs(
        &self,
        positions: &Beads,
        cell: Option<&Cell>,
    ) -> Result<(f64, Vec<f64>), PotentialError>;
}
impl Potential for RestrainedPotential { /* ... */ }
```

### TOML config format (`pimd-cli`)

```toml
[[restraints]]
kind = "dihedral"          # "distance" | "distance_diff" | "dihedral"
atoms = [0, 1, 2, 3]       # 2 indices for distance; 4 for distance_diff or dihedral (0-based)
target_deg = 0.0           # or target_angstrom for distance / distance_diff
half_width_deg = 40.0      # optional, default 0.0 (harmonic); or half_width_angstrom
k_kcal_mol_rad2 = 50.0     # or k_kcal_mol_angstrom2 (≥ 0; 0 = monitor only)

[output]
checkpoint_every = 100
cv_every = 1               # optional (default: stride when [[restraints]] is present)
k_vir_atoms = [0, 1, 2]    # optional: list of 0-based atom indices or "all"
```

---

## Required tests (deterministic, default `./scripts/check.sh`)

1. **`kinetic_virial_per_atom` (`pimd-estimators/tests/`):**
   - Exact sum matches `kinetic_virial` (`E-2`) to round-off; `P = 1` gives exact `3/(2β)` for every atom; finite-P harmonic oscillator (`E-9`) with unequal masses (`m_1 != m_2`) gives independent exact analytical per-atom $\langle K_{\text{vir}, i}\rangle$ (`E-9` per atom!); invariance under adding an arbitrary centroid-only force to all beads of atom $i$ (exact bitwise or round-off zero change); shape mismatch panics; thread-count invariance (`D-3`).
2. **CV values & analytic gradients (`pimd-potentials/tests/`):**
   - `Distance`, `DistanceDiff`, `Dihedral`: hand-computed reference geometries (including $\pm 180^\circ$ wrap-around, cis/trans/gauche sign check against IUPAC definition, and unwrapped molecules split across periodic box faces for `Some(&cell)`).
   - Central finite-difference check of `RestrainedPotential::evaluate` forces against `P * U_bias(q̄)` for every bead $j$ and atom $i$ at $P = 1$ and $P = 4$, both gas phase and orthorhombic PBC, for harmonic (`half_width = 0`), flat-bottom inside (exact 0 force) and outside wall, dihedral across the $\pm \pi$ branch cut, and `k = 0` monitor-only.
   - Validation & error tests: out-of-range/duplicate atom indices, negative `k`, negative `half_width`, `half_width > π` for dihedral, collinear dihedral / zero distance → error (never NaN), `subset = Some` → `Unsupported`, shape mismatch → `ShapeMismatch`.
3. **Ring-polymer thermodynamics & NVE conservation (`pimd-integrators` / `pimd-potentials` tests):**
   - **Exact $P$-independent centroid distribution (`R-3`):** Free particle (`Harmonic` with $\omega = 0$) or 2-atom gas with centroid `Distance` harmonic restraint $k$ at $P = 1$ and $P = 8$ reproduces exact analytical $\langle (d - d_0)^2 \rangle$ (catching a missing or extra factor of $P$ immediately!).
   - **NVE conservation (`T-3`):** `RingPolymerSim` with `Thermostat::Off` and `RestrainedPotential` (all 3 CV kinds + flat-bottom) at $P = 4$ conserves $H_P$ with $O(\Delta t^2)$ scaling ($\Delta t$ vs $\Delta t/2$ drops drift by $4\times$).
   - **Zero contamination of $K_{\text{vir}, i}$:** Under `RestrainedPotential` + `Harmonic` at $P = 4$, `kinetic_virial_per_atom` using biased forces equals `kinetic_virial_per_atom` using unbiased forces to round-off.
4. **CLI config, outputs & restart determinism (`pimd-cli/tests/`):**
   - TOML parsing of `[[restraints]]`, `cv_every`, `k_vir_atoms` (list and `"all"`), exact U-2/U-3 unit conversions (`Å`, `deg`, `kcal/mol`), rejection of mismatched unit keys (`target_deg` on `distance`), bad atom counts/duplicates/indices, negative `k`/`half_width`.
   - `Config::hash()` changes when any restraint changes; unchanged when `cv_every` or `k_vir_atoms` changes; unchanged for existing configs without restraints (`M4`/`M13` bitwise compatibility).
   - End-to-end `pimd_cli::run` + checkpoint/restart produces bitwise identical `observables.csv`, `cv.csv`, and `k_vir.csv` compared to an uninterrupted run (`D-3`).

### Mutant ideas

- Missing factor of $P$ in centroid energy or extra $1/P$ in centroid force (fails both NVE $O(\Delta t^2)$ conservation AND $P = 8$ centroid variance test!).
- Dihedral sign flipped (wrong IUPAC chirality) or missing $(-\pi, \pi]$ wrap on $\phi - \phi_0$ (fails branch-cut finite difference).
- Plain difference instead of `Cell::minimum_image` in `Distance` or `Dihedral` bond vectors (fails PBC split-molecule test).
- Flat-bottom derivative missing `sign(δ)` or applying force inside `|δ| ≤ w`.
- `kinetic_virial_per_atom` dividing by $N$ twice, forgetting `3/(2β)`, or flipping the sign of `-(1/2P) Σ (q - q̄)·F`.
- `restraints` omitted from `Config::hash()` (allows corrupt restart with different window).

---

## Out of scope

- Barostat (NPT) — solvent densities are pre-equilibrated externally in classical NPT as in M8b.
- Plumed / metadynamics / adaptive biasing — static umbrella windows + external WHAM/MBAR on `cv.csv` keep the engine deterministic and minimal.
- Bead-level (non-centroid) CVs — centroid CVs preserve exact quantum statistics and keep $K_{\text{vir}, i}$ uncontaminated.
- Built-in WHAM/MBAR analysis binary — stays in Python study scripts (`studies/*/analyze.py`).

---

## Acceptance

- [x] Owner confirms decisions 1–5 and approves this brief + SPEC `E-10` / `R-1`–`R-5` additions (2026-12-01)
- [x] Phase A (`tests(m14):`), Phase B (`./scripts/check.sh` green, test lock intact), Phase C review with no blocking findings (2026-12-01)
- [x] `CLAUDE.md`, `docs/USAGE.md`, `docs/SPEC.md` roadmap updated; `QUESTIONS.md` has no open entries (2026-12-01)
