# Study: nuclear quantum effects on chameleonic intramolecular hydrogen-bond switching

Status: **plan approved (owner, 2026-12-01), awaiting Milestone 14 merge before Tier 0.** No production or pilot measurements have been run yet.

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

## Log

*(Append-only; entries added once Milestone 14 merges and Tier 0 begins.)*

---

## Writeup

*(To be written after Tier 2 completes, citing log entries.)*
