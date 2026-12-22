# Study: nuclear quantum effects on chameleonic intramolecular hydrogen-bond switching

Status: **plan approved (owner, 2026-12-01); Amendment 1 approved (owner, 2026-12-21); Step 0 is next.** No path-integral run has been made.

Experiment record (WORKFLOW "Experiments"): the plan and hypotheses are written and approved before measuring; the log is appended as work proceeds; the writeup comes last and cites log entries. Runs use merged engine code only (M14+ on `main`). Scripts and configs will live in `studies/chameleonic-imhb-nqe/`; trajectories and model weights stay git-ignored (`studies/*/out/`); small summary tables and figures go in `studies/chameleonic-imhb-nqe/results/`.

---

## Plan

### Scientific motivation

Beyond-Rule-of-5 (bRo5) and oral-drug "molecular chameleons" achieve passive membrane permeability by closing an intramolecular hydrogen bond (IMHB) in apolar membrane interiors (hiding polarity) and opening it to form solvent hydrogen bonds in water. In structure-based drug discovery this is quantified by the solvent-dependent conformational free-energy shift:

$$\Delta\Delta G_{\text{switch}} = \Delta G_{\text{closed}\to\text{open}}(\text{apolar}) - \Delta G_{\text{closed}\to\text{open}}(\text{water}).$$

Classical MD (even with quantum-accurate MLIPs) ignores nuclear quantum effects (NQE: zero-point energy and proton delocalisation), implicitly assuming H-bond ZPE cancels between the closed IMHB state and the open solvent-bonded state. In reality, **competing quantum effects** govern H-bonding:

- Stretching along the donor–acceptor axis softens in strong, near-linear H-bonds, lowering ZPE and **stabilising** the H-bond.
- Out-of-plane bending / librational modes stiffen upon H-bond formation, raising ZPE and **destabilising** weak or geometrically bent H-bonds.

Whether NQEs stabilise or destabilise chameleonic IMHBs — and by how much in explicit water versus an apolar membrane-proxy solvent — directly determines whether classical MLIP-MD systematically mispredicts membrane-active conformer populations and switching kinetics.

### Questions

1. **Direction and magnitude of $\Delta\Delta G_{\text{NQE}}$ across IMHB strength (competing quantum effects).** Across a matched series spanning a strong resonance-assisted IMHB (RAHB), a peptidomimetic C7 IMHB chameleon, and a weak IMHB control, how much do NQEs shift $\Delta G_{\text{closed}\to\text{open}}$ in gas phase, explicit $\text{CHCl}_3$, and explicit $\text{H}_2\text{O}$ — and does the sign of the NQE shift reverse between strong and weak IMHBs?
2. **Solute vs. solvent-shell NQE decomposition.** How much of the total solvated NQE shift comes from the solute's own IMHB proton and scaffold (measured directly via solute-only per-atom $K_{\text{vir}}$ thermodynamic integration, free of bulk-water $\sqrt{N}$ variance) versus reorganisation of quantum first-shell solvent H-bonds (the difference between full $P=32$ umbrella PMF shifts and solute-only mass-TI)?
3. **Chameleonic switching barrier ($\Delta\Delta G^\ddagger_{\text{NQE}}$).** Do NQEs lower the conformational interconversion barrier between closed and open states, and does solvent modulate the barrier shift?
4. **Experimental observable — H/D isotope shift ($\Delta\Delta G_{\text{H}\to\text{D}}$).** What is the predicted equilibrium H/D isotope shift on the closed/open ratio (measurable by NMR/IR in $\text{CDCl}_3$ vs. $\text{D}_2\text{O}$)?
5. **Force-field & long-range electrostatics sensitivity.** Does switching from a short-range message-passing MLIP (MACE-OFF24 medium) to a distinct MLIP family with explicit long-range electrostatics and D3 dispersion (AIMNet2, via `ase_client.py --batch`) preserve the sign and magnitude of the NQE shift?

### Hypotheses (written before measuring)

- **H1 (Strong RAHB — 2-hydroxyacetophenone, 6-ring $\text{O–H}\cdots\text{O=C}$):**
  - In gas phase and $\text{CHCl}_3$, the softened anharmonic $\text{O–H}$ stretch in the closed 6-ring RAHB lowers ZPE more than bending modes raise it, so NQEs **stabilise the closed state** by $0.5\text{–}1.5\text{ kcal/mol}$ relative to classical MD ($\Delta G_{\text{closed}\to\text{open}}^{\text{PIMD}} > \Delta G_{\text{closed}\to\text{open}}^{\text{class}}$).
  - In explicit water, competition with strong intermolecular $\text{O–H}\cdots\text{OH}_2$ H-bonds partially cancels the solute ZPE gain, reducing the closed-state quantum stabilisation relative to $\text{CHCl}_3$ by $0.3\text{–}1.0\text{ kcal/mol}$ (so NQEs increase the chameleonic switch $\Delta\Delta G_{\text{switch}}$ in favour of permeability).
- **H2 (Weak IMHB control — 2-fluoro-N-methylbenzamide, 6-ring $\text{N–H}\cdots\text{F}$):**
  - Because the $\text{N–H}\cdots\text{F}$ IMHB is weak and causes minimal $\text{N–H}$ stretch softening while constraining amide librations, NQEs are near zero or **weakly destabilise** the closed state ($|\Delta\Delta G_{\text{NQE}}| \lesssim 0.3\text{ kcal/mol}$, opposite sign to or much smaller than H1 — demonstrating competing quantum effects / sign reversal).
- **H3 (Peptidomimetic bRo5 chameleon — Ac-Ala-NHMe, C7 $\text{N–H}\cdots\text{O=C}$):**
  - Intermediate behaviour: in $\text{CHCl}_3$, NQEs modestly favour the C7 closed conformer over extended C5/open conformers ($\sim 0.2\text{–}0.6\text{ kcal/mol}$), while in water intermolecular hydration weakens or reverses the closed preference.
- **H4 (Solute vs. solvent decomposition & H/D isotope effect):**
  - For H1, $>70\%$ of the solute mass-TI shift originates from the single phenolic IMHB proton ($K_{\text{vir, H}_{\text{OH}}}$), producing a measurable H/D equilibrium isotope shift $\Delta\Delta G_{\text{H}\to\text{D}} \approx 0.2\text{–}0.5\text{ kcal/mol}$ in $\text{CHCl}_3$.
  - Total NQE from full $P=32$ umbrella PMFs differs from solute-only mass-TI in water by the first-shell water H-bond NQE contribution ($\sim 0.2\text{–}0.6\text{ kcal/mol}$).
- **H5 (Barrier lowering):**
  - NQEs lower the closed $\to$ open transition-state barrier $\Delta G^\ddagger$ in 2-hydroxyacetophenone by $\sim 0.5\text{–}1.5\text{ kcal/mol}$ (loss of $\text{O–H}$ stretch softening and release of out-of-plane bend confinement at the $90^\circ$ twisted transition state).
- **H6 (MLIP robustness):**
  - AIMNet2 (explicit long-range Coulomb + D3) agrees with MACE-OFF24 medium on the **sign** of $\Delta\Delta G_{\text{NQE}}$ in gas phase and explicit solvent, and within $\sim 0.3\text{ kcal/mol}$ on its magnitude.

*Falsification criterion:* if all three scaffolds show $|\Delta\Delta G_{\text{NQE}}| < 0.2\text{ kcal/mol}$ (within $3\sigma$ of zero) in both $\text{CHCl}_3$ and water under both MACE-OFF24 and AIMNet2, the hypothesis that NQEs meaningfully impact med-chem chameleonic IMHB switching is falsified — which is itself a clean, publishable negative result justifying classical MLIP-MD for IMHB scoring.

---

### Molecule panel & collective variables

All three molecules are neutral, single-H-bond-donor (or clean C7) switches with no competing alternate IMHBs, elements strictly within $\{\text{H, C, N, O, F}\}$:

| # | Molecule | Atoms | IMHB motif | Primary CV (centroid) | Closed basin | Open basin |
|---|---|---|---|---|---|---|
| 1 | **2-hydroxyacetophenone** | 18 | Strong 6-ring $\text{O–H}\cdots\text{O=C}$ RAHB | Dihedral $\phi = \text{C}_{\text{ipso}}\text{–C}_2\text{–O–H}$ | $|\phi| \le 40^\circ$ | $|\phi| \ge 140^\circ$ |
| 2 | **2-fluoro-N-methylbenzamide** | 19 | Weak 6-ring $\text{N–H}\cdots\text{F}$ control | Dihedral $\phi = \text{C}_2(\text{F})\text{–C}_1\text{–C(=O)–N}$ | $|\phi| \le 40^\circ$ | $|\phi| \ge 140^\circ$ |
| 3 | **Ac-Ala-NHMe** (alanine dipeptide) | 22 | Peptidomimetic C7 $\text{N–H}\cdots\text{O=C}$ bRo5 chameleon | Distance $d = |\bar{q}_{\text{O(Ac)}} - \bar{q}_{\text{H(NHMe)}}|$ (with auxiliary $\phi,\psi$ monitoring) | $d \le 2.5\text{ \AA}$ (C7) | $d \ge 4.2\text{ \AA}$ (extended/open) |

*(Optional secondary CV on molecule 1: proton-transfer coordinate $s = d(\text{O}_{\text{donor}}\text{–H}) - d(\text{O}_{\text{carbonyl}}\text{–H})$ monitored in `cv.csv` to check for partial proton sharing at $P = 32$.)*

### Media & simulation boxes

1. **Gas phase (Tier 0 baseline):** 18–22 atoms, `cell = None`.
2. **Explicit Chloroform ($\text{CHCl}_3$):** 1 solute + ~64 $\text{CHCl}_3$ (~340 atoms, cubic $L \approx 20.5\text{ \AA}$, $\varepsilon \approx 4.8$; standard experimental NMR/IR IMHB reference solvent).
3. **Explicit Water ($\text{H}_2\text{O}$):** 1 solute + ~180 $\text{H}_2\text{O}$ (~560 atoms, cubic $L \approx 17.8\text{–}18.0\text{ \AA}$, $> 3 r_{\max}$ for MACE-OFF24 medium's $r_{\max} = 6.0\text{ \AA}$ → verify $L_{\min}/2 > 6.0\text{ \AA}$, i.e., $L \ge 18\text{ \AA}$).

Box lengths are determined once per solvent by external classical NPT pre-equilibration at 300 K / 1 bar with the primary MLIP (matching M8b); all `pimd-rs` runs are NVT at 300 K, $dt = 0.5\text{ fs}$, BAOAB + PILE-L ($\tau_0 = 100\text{ fs}$).

### Potential models

- **Primary:** **MACE-OFF24 medium** (or MACE-OFF23 medium if Tier 0 flags a cutoff/stability issue), run via `crates/pimd-torch/scripts/mace_client.py --batch --backend cueq --dtype float32 --device cuda` (K-7/K-8), single client $K = 1$, chunk size $c$ tuned to fit 24 GB VRAM on RTX 4090 (expected $c = 16$ or $32$).
- **Cross-check:** **AIMNet2** ($\omega\text{B97M-D3}$, explicit long-range Coulomb + D3 dispersion), run via `crates/pimd-socket/scripts/ase_client.py --batch` (K-9) on gas phase (all 3 molecules) + 1 solvated closed/open pair.

---

### Free-energy methodology (avoiding the bulk-solvent $\sqrt{N}$ $K_{\text{vir}}$ trap)

All-atom $K_{\text{vir}}$ mass-TI across 180 waters suffers $\sim 0.5\text{–}1.0\text{ kcal/mol}$ statistical variance from summing 360 fluctuating bulk water hydrogens. We eliminate this completely by combining two complementary estimators:

1. **Solute-only per-atom $K_{\text{vir}}$ mass-TI (all 3 molecules $\times$ 3 media):**
   - Keep solvent masses physical ($P = 32$ quantum solvent); scale **solute H masses** as $m(\lambda) = m_\text{H} / \lambda^2$ across a 4-point Gauss-Legendre grid in $\lambda \in (0, 1]$ (plus $\lambda = 1/\sqrt{2}$ for exact $\text{H}\to\text{D}$, or polynomial interpolation of $\langle K_{\text{vir}}(\lambda)\rangle / \lambda$).
   - Restrict each simulation to the closed or open basin with a **flat-bottom centroid restraint** (zero force inside the basin minimum; zero contamination of $K_{\text{vir},i}$ identically because centroid forces sum to zero against $(q_{j,i} - \bar{q}_i)$).
   - Yields exact **solute NQE** $\Delta\Delta G_{\text{NQE}}^{\text{solute}}$ and **solute H/D isotope shift** $\Delta\Delta G_{\text{H}\to\text{D}}^{\text{solute}}$ to $< 0.05\text{ kcal/mol}$, plus atom-by-atom decomposition via `k_vir.csv`.
2. **Classical ($P = 1$) umbrella sampling PMFs (all 3 molecules $\times$ 3 media):**
   - 12–16 harmonic centroid windows spanning closed $\to$ TS $\to$ open, analysed with MBAR/WHAM on `cv.csv`. Gives classical $\Delta G_{\text{closed}\to\text{open}}$ and $\Delta G^\ddagger$.
3. **Full quantum ($P = 32$) umbrella sampling PMFs (2 hero molecules $\times$ 2 solvents):**
   - Direct $P = 32$ umbrella windows on the 2 most informative molecules (expected: 2-hydroxyacetophenone + Ac-Ala-NHMe).
   - Captures **total** NQE (solute + first-shell solvent) with zero bulk-water $\sqrt{N}$ kinetic-energy noise, yields quantum barrier lowering $\Delta\Delta G^\ddagger_{\text{NQE}}$, and cleanly isolates the solvent-shell NQE via $\Delta\Delta G_{\text{NQE}}^{\text{solvent}} = \Delta\Delta G_{\text{PMF}} - \Delta\Delta G_{\text{mass-TI}}^{\text{solute}}$.

---

### Phased execution & cloud RTX 4090 budget (~$50–$120)

| Tier | Where | Scope | Est. GPU-h / Cost | Go / No-Go Gate |
|---|---|---|---|---|
| **Tier 0** | Local RTX 4060 + 1h 4090 check | Gas-phase $P=1$ & $P=32$ PMFs + solute mass-TI for all 3 molecules (MACE-OFF24 medium & AIMNet2); NPT solvent density prep; 10-step 4090 throughput benchmark | Local ($0) + <$2 | Confirm MACE-OFF24 medium vs OFF23 small speed/accuracy, verify AIMNet2 `ase_client --batch`, verify H1/H2/H3 gas-phase signal & $P$-convergence ($P=16$ vs $32$) |
| **Tier 1** | Cloud RTX 4090 | Solvated ($\text{CHCl}_3$ & $\text{H}_2\text{O}$) $P=1$ umbrella PMFs + solute-only $K_{\text{vir}}$ mass-TI across all 3 molecules | ~60–110 GPU-h (~$25–$50) | Check $\Delta\Delta G_{\text{NQE}}^{\text{solute}}$ error bars $<0.05\text{ kcal/mol}$; pick the 2 hero molecules for Tier 2 |
| **Tier 2** | Cloud RTX 4090 | Full $P=32$ umbrella PMFs on the 2 hero molecules ($\text{CHCl}_3$ & $\text{H}_2\text{O}$) + AIMNet2 solvated cross-check on 1 open/closed pair | ~90–160 GPU-h (~$35–$70) | Thermodynamic-cycle & solvent-shell NQE decomposition converged within $<0.15\text{ kcal/mol}$ |

---

## Amendment 1 (approved by the owner, 2026-12-21)

Drafted after a review of the approved plan and the committed Tier 0 scripts, before any result was seen. The plan above is kept as approved on 2026-12-01. This amendment wins wherever the two differ; everything it does not mention stands. Estimates below are marked with their source, and none of them is a measurement of this study's systems.

### Owner decisions

D1–D5 are approved as proposed.

| # | Decision | Approved | Alternative considered |
|---|---|---|---|
| D1 | Ac-Ala-NHMe open basin | Everything beyond the closed cutoff ($d > 2.5$ Å), with $\phi < 0$ enforced by a wall | $\phi/\psi$ basins |
| D2 | Atoms scaled in the NQE mass-TI | All solute atoms | H only, plus a heavy-atom correction run |
| D3 | Model for solvated sampling | Choose after the solvated benchmark, by the rule in A6 | Fix MACE-OFF24 medium now and accept fewer systems |
| D4 | Tier 1 panel | 2-hydroxyacetophenone and Ac-Ala-NHMe; 2-fluoro-N-methylbenzamide in gas phase only | All three, at about 1.5× the TI cost |
| D5 | DFT reference for Step 0 | $\omega$B97M-D3(BJ) for shared-functional consistency plus one independent higher-level check | Cross-model comparison only |

D5 uses Psi4 in its own pixi environment, `dft`; `ref` and `ml` are unchanged. The levels are $\omega$B97M-D3(BJ)/def2-TZVP and, as the independent check, the double hybrid DSD-PBEP86-D3(BJ)/def2-TZVP.

### A1. Hypotheses

**H1 and H5 conflict as approved.** Both the open state and the $90^\circ$ transition state lose the softened O–H stretch. In a harmonic picture they differ mainly by the free O–H torsion, whose quantum correction is about 0.05 kcal/mol at 300 K. NQEs therefore cannot stabilise the closed state by 0.5–1.5 kcal/mol and also lower the closed → open barrier by 0.5–1.5 kcal/mol.

The approved magnitudes are also probably too large. The estimate uses $kT\ln[2\sinh(u/2)/u]$ per mode with typical literature-style frequencies (free: 3650, 1180 and 310 cm⁻¹; hydrogen-bonded: 3050–3200, 1390 and 714–800 cm⁻¹):

| Quantity (2-hydroxyacetophenone, gas) | Harmonic estimate (kcal/mol) | Approved |
|---|---|---|
| NQE shift of $\Delta G_{\text{closed}\to\text{open}}$ | +0.15 to +0.27 | +0.5 to +1.5 |
| NQE shift of the barrier | +0.09 to +0.22 | −0.5 to −1.5 |
| Isotope shift $\Delta G(\text{H}) - \Delta G(\text{D})$ | 0.00 to +0.04 | 0.2 to 0.5 |

Replacement hypotheses:

- **H1′:** NQEs stabilise the closed state of 2-hydroxyacetophenone by 0.1–0.4 kcal/mol in gas phase and $\text{CHCl}_3$, and by less in water.
- **H4′:** The equilibrium isotope shift of the exchangeable proton, $\Delta G(\text{H}) - \Delta G(\text{D})$, is between 0 and 0.05 kcal/mol in gas phase and $\text{CHCl}_3$. The phenolic proton still carries more than 70 % of the H contribution to the solute shift.
- **H5′:** NQEs change the centroid-PMF barrier of 2-hydroxyacetophenone by the H1′ shift to within 0.15 kcal/mol, so they do not lower it by more than 0.1 kcal/mol.
- **H2, H3 and H6** stand, evaluated on the basins in A3 and the cells in A2.

Step 0 (A6) may revise these magnitudes once, by a dated log entry made before any path-integral run.

### A2. Falsification criterion

The approved criterion needs AIMNet2 results for three molecules in two solvents, but only one solvated AIMNet2 pair is planned. It also treats a noisy result as a null one. Replacement:

- **Scope:** every solvated (molecule, solvent) cell run with the primary model.
- **Falsified** if the 95 % confidence interval of $\Delta\Delta G_{\text{NQE}}$ lies inside ±0.2 kcal/mol in every cell.
- **Supported** if the interval lies outside ±0.2 kcal/mol in at least one cell.
- **Unresolved** otherwise, and reported as such.
- **AIMNet2** tests sign agreement in gas phase and on the one solvated pair. It does not enter the criterion.

H1′ sits close to the 0.2 line, so "unresolved" is a realistic outcome unless the standard error is about 0.05 kcal/mol or better.

### A3. States

**Ac-Ala-NHMe.** The approved cutoffs ($d \le 2.5$ Å, $d \ge 4.2$ Å) leave out the main extended and helical conformers. Distances from `build_ala` with ideal internal coordinates:

| Conformer | $\phi, \psi$ | $d$ (Å) | Approved state |
|---|---|---|---|
| C7ax | 72°, −60° | 1.65 | closed |
| C7eq | −82°, 72° | 2.06 | closed |
| αR | −65°, −42° | 3.62 | none |
| PPII | −75°, 145° | 3.83 | none |
| β | −120°, 130° | 3.96 | none |
| C5 | −155°, 155° | 4.76 | open |

- **Closed:** $d \le 2.5$ Å. **Open:** $d > 2.5$ Å, as a flat bottom with target 6.25 Å and half-width 3.75 Å.
- **Excluded region:** every run adds a flat-bottom wall on $\phi$ (target −100°, half-width 100°) to keep out C7ax and αL. Results apply to this restricted ensemble.
- **Umbrella range:** windows run from 1.8 to 5.6 Å and bins to 6.0 Å. The present 4.8 Å limit cuts through C5; the largest $d$ on the ideal-geometry $\phi < 0$ map is 5.3 Å.
- **Convergence:** $\phi/\psi$ populations must agree between runs started from PPII and from αR. If they do not, $\psi$ needs its own bias before any $\Delta G$ is quoted.

**Aromatic solutes.** The acetyl group of 2-hydroxyacetophenone can flip in the open state, and the open minimum of 2-fluoro-N-methylbenzamide may be twisted close to the 140° cutoff. Step 0 scans both, and the cutoffs are fixed from those scans before Tier 0.

**Same state in both methods.** Mass-TI uses soft walls and the PMF uses hard cutoffs. The PMF basin integrals are therefore weighted by $e^{-\beta U_{\text{wall}}}$ with the mass-TI wall, so both methods measure the same states.

### A4. Free-energy cycle

- **NQE mass-TI:** all solute masses scale as $m_i/\lambda^2$ with quantum solvent. $\Delta\Delta G_{\text{PMF}} - \Delta\Delta G_{\text{mass-TI}}$ then contains solvent NQE only. With H-only scaling it also contains the solute heavy-atom NQE.
- **Interpretation:** the split depends on the order in which atoms are made quantum. Here it is the solvent contribution around a classical solute.
- **Quadrature:** 5-point Gauss-Lobatto, as the scripts already do, replaces the 4-point Gauss-Legendre grid.
- **Per-atom terms:** only atoms whose masses are scaled contribute to the integral. The analyser's `heavy` group is not a free energy in H-only runs.
- **Isotope effect:** a separate short path takes only the exchangeable protons from D to H (3 Gauss-Legendre nodes between $\lambda = 0.7074$ and 1), with every other mass physical.
- **Sign:** report $\Delta G(\text{H}) - \Delta G(\text{D})$ for closed → open. The analyser's `dg_hd_kcal` already has this sign, but its label says H → D.
- **Comparison with experiment:** $\text{CDCl}_3$ only. In $\text{D}_2\text{O}$ the solvent is deuterated too, which these runs do not model. 2-hydroxyacetophenone is a strong-bond control; its open population is probably too small to measure.

### A5. Precision and sampling

The noise estimate assumes harmonic modes at $P = 32$. The open − closed error of the all-solute mass-TI is then:

| Target error (kcal/mol) | Independent samples per run |
|---|---|
| 0.10 | 1 200 |
| 0.05 | 4 800 |

The present 20 ps runs save 4 000 rows each, so they cannot reach 0.05 even if every row is independent. The isotope path is far quieter: about 200 independent samples per run give 0.03.

- Tier 0 measures the integrated autocorrelation time of $K_{\text{vir}}$, and that sets the Tier 1 run length.
- Targets are 0.05 kcal/mol for the solute mass-TI and 0.10 for the PMF differences. The solvent term inherits the errors of all three calculations.
- Every solvated umbrella set is run twice, seeded from the closed side and from the open side. The two $\Delta G$ values must agree within $2\sigma$.

### A6. Phases, gates and budget

**Step 0, before any path-integral run (local).** Harmonic frequencies of the closed, open and transition-state structures, plus relaxed scans of the primary CVs and the acetyl rotation, with MACE-OFF24 medium, MACE-OFF23 small, AIMNet2 and the D5 reference. Both model families are trained on $\omega$B97M-family data, so their agreement alone does not test the reference method.

| Gate | Go condition |
|---|---|
| Step 0 → Tier 0 | The primary model's harmonic NQE shift is within 0.15 kcal/mol of the reference, with the same sign |
| Tier 0 → Tier 1 | Gas-phase PMF and all-solute mass-TI shifts agree within $2\sigma$; $P = 16$ and 32 shifts agree within 0.1 kcal/mol; projected Tier 1 cost fits the approved budget |
| Tier 1 → Tier 2 | Solute errors are at most 0.05 kcal/mol; the two seeding directions agree |

**Box sizes.** `mace_client.py` requires $L > 2r_{\max}$: 12 Å for MACE-OFF24 medium, not 18 Å. About 180 waters give $L \approx 17.7$ Å; 128 waters give about 15.9 Å and 28 % fewer edges per bead. The smaller box is proposed if the solute stays clear of its images.

**Cost.** Estimates for 180 waters and 64 $\text{CHCl}_3$, assuming an RTX 4090 is 4× the local RTX 4060:

| Model | Basis | s per step, water / $\text{CHCl}_3$ | TI, 2 molecules × 2 solvents, 25 ps per run | $P = 32$ PMFs, 28 windows per solvent, 15 ps |
|---|---|---|---|---|
| MACE-OFF24 medium | M8 spike, 7.4 µs per edge, with an assumed 5.5× from cuEquivariance | 0.54 / 0.13 | 148 h | 155 h |
| MACE-OFF23 small | M13b, 332 ms per step at 660 atoms | 0.07 / 0.02 | 19 h | 20 h |

- These are floors: they leave out the $P = 1$ PMFs, the second seeding direction, the longer runs from A5 and AIMNet2. The approved Tier 1 budget is 60–110 h.
- AIMNet2 evaluates periodic beads one at a time. One solvated pair (8 runs) takes about 35–70 h at an assumed 10–20 ms per bead.
- The benchmark must therefore cover solvated boxes in both solvents, with both MACE models, at several chunk sizes. Chunks of 16 or 32 MACE-OFF24 water beads are unlikely to fit in 24 GB.
- **Rule for D3:** use MACE-OFF24 medium if the projected Tier 1 cost at the A5 precision fits the approved budget. Otherwise use MACE-OFF23 small, provided it passes the Step 0 gate. If neither holds, stop and return to the owner.

### Script changes

- `molecules.py`: Ac-Ala-NHMe basins, $\phi$ wall and windows; aromatic cutoffs from Step 0.
- `make_configs.py`: all-solute mass-TI, the isotope path, solvated benchmarks; the second seeding direction with the Tier 1 configs.
- `analyse.py`:
  - basin integrals weighted by the mass-TI walls;
  - `heavy` reported only for all-solute runs, and the isotope label corrected;
  - folded-dihedral bias corrected. `abs(φ)` is applied before the bias is evaluated, which is wrong for windows near 0° and 180°. The folded bias is $-kT\ln[e^{-\beta U(\phi)} + e^{-\beta U(-\phi)}]$. On two synthetic potentials the present form shifted $\Delta G$ by at most 0.02 kcal/mol and single PMF bins by up to 0.07. The self-test needs samples at negative angles to catch it.

---

## Log

*(Append-only; entries added once Milestone 14 merges and Tier 0 begins.)*

### 2026-12-21 Plan review; Amendment 1 drafted

Milestone 14 is merged and the Tier 0 scripts are committed (`87134ef`, `9c2427c`). This checkout holds no `out/` or `results/` directory. The approved plan and the scripts were reviewed, and Amendment 1 was drafted for owner approval. `analyse.py --self-test` passes. No simulation was run.

### 2026-12-21 Amendment 1 approved; Step 0 tooling and Tier 0 configs updated

The owner approved D1–D5. Changes, all checked on the owner's Mac without a production model:

- **`step0.py` (new):** minima, saddle points, relaxed scans, harmonic NQE and the Step 0 gate, with MACE, AIMNet2 and Psi4 backends.
- **`build_boxes.py` (new):** solvated benchmark boxes: 128 and 180 waters ($L$ = 15.96 and 17.79 Å) and 64 $\text{CHCl}_3$ (20.59 Å). They are packed, not equilibrated.
- **Configs regenerated** with new seeds (15001 onwards): all-solute mass-TI, the D → H path, the Ac-Ala-NHMe basins and $\phi$ wall, PPII and αR seed runs, and the solvated benchmark.
- **`analyse.py`:** wall-weighted basins, folded-dihedral bias, isotope path, $K_{\text{vir}}$ autocorrelation times, PMF against mass-TI. The self-tests now sample negative angles and pass.
- **`run_tier0.sh`:** refuses to reuse an output directory that holds a different config.

One config of each new kind ran for 220 steps or fewer through the engine and `ase_client.py` with a toy force model.

**GFN2-xTB test of `step0.py`.** This was a check of the script, not a Step 0 result, but its numbers were seen before Step 0 (harmonic, gas phase, kcal/mol, relative to closed):

| State | $\Delta E$ | NQE shift | $\Delta G(\text{H}) - \Delta G(\text{D})$ |
|---|---|---|---|
| hap open | +9.29 | +0.245 | +0.073 |
| hap open, acetyl flipped | +6.59 | +0.268 | +0.079 |
| hap saddle point | +13.23 | +0.071 | +0.024 |
| fmb open | +3.00 | −0.054 | −0.026 |
| ala open (C5) | +1.71 | −0.036 | −0.014 |

- The H1′ size and sign hold in xTB. The isotope shift is above the H4′ range, and the barrier shift differs from the open shift by more than the 0.15 of H5′. H1′, H4′ and H5′ are not changed on this basis; Step 0 decides.
- The acetyl-flipped rotamer is the lower open state of hap, by 2.7 kcal/mol.
- The fmb open minimum lies at 126°, outside the approved $\ge 140^\circ$ basin, and its closed minimum at 25°.
- The planar analytical seeds relax to saddle points, so `step0.py` follows unwanted downhill modes before accepting a minimum.

The hap and fmb Tier 0 configs still carry the approved 40° and 140° cutoffs. They are regenerated once Step 0 fixes the basins.

---

## Writeup

*(To be written after Tier 2 completes, citing log entries.)*
