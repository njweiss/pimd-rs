# Open questions

Numbered entries. Test authors and implementers add entries; only the owner resolves them. Format:

```
## Q<n> (open | resolved) — <title>
Milestone: <N>   Raised by: test author | implementer | reviewer
Spec text: <rule ID and quote>
Test or code: <file:line>
What seems wrong / ambiguous:
Proposed resolution:
Owner decision:
```

Number new entries from Q48. Once an entry is resolved and its decision is written into SPEC, WORKFLOW or a
brief, it moves to the index below; the full text stays in git history.

## Resolved (index)

Code and tests cite these numbers. Each decision now lives where the last column says.

| Q | Decision | Codified in |
|---|---|---|
| Q1 | i-PI's LJ client is LAMMPS `fix ipi` with `pair_style lj/cut` | WORKFLOW Phase 0; MILESTONE_4 "vs i-PI" |
| Q2 | Atom-count mismatch → `PotentialError::ShapeMismatch`; normal-mode transforms panic on bead-count mismatch | SPEC P-1, RP-4; MILESTONE_1 |
| Q3 | `Harmonic` and `DoubleWell` ignore the cell (tested in M1/M2) | SPEC P-2 |
| Q4 | Energy estimators (E-1 … E-5, H_P) return `f64` and panic on shape mismatch; `EstimatorError` is used only by M3's fallible estimators | SPEC §8; MILESTONE_2, MILESTONE_3 |
| Q5 | `validation/verify_reference_data.py` regenerates and compares all reference JSON | WORKFLOW "Long validation" |
| Q6 | `Thermostat::Off` draws no random numbers | SPEC T-3 |
| Q7 | C-4 violated in `LennardJones::evaluate` → `PotentialError::InvalidParameter` (doc widened) | SPEC C-4; MILESTONE_3 |
| Q8 | `VelocityVerlet::step` keeps its M3 signature; M4's run driver keeps the last `Evaluation` | MILESTONE_3, MILESTONE_4 |
| Q9 | Plain differences for ring-polymer estimators only; the RDF uses the minimum image | SPEC C-5 |
| Q10 | Strict `<` at cutoff + skin; `needs_rebuild` true on atom-count change; `kinetic_classical` panics for P ≠ 1; `Rdf::new` needs N ≥ 2; `g` before samples is zeros | SPEC N-1, N-2, E-7; MILESTONE_3 |
| Q11 | `LennardJones` rebuilds its lists when the cell changes (incl. `None` ↔ `Some`); found in M3 review | SPEC N-3; MILESTONE_3 |
| Q12 | RDF bins are [0, r_max), rounding past the last bin is clamped into it; P = 0 → `ShapeMismatch` | SPEC E-7; MILESTONE_3 |
| Q13 | `units::HARTREE_IN_EV` = 27.211386245988 (CODATA 2018) for the meV output columns | SPEC U-2; MILESTONE_4 |
| Q14 | `Rdf::counts()` and `Rdf::from_parts(..)` let the driver checkpoint the RDF without a second E-7 histogram | MILESTONE_4 |
| Q15 | Eight details pinned by the M4 tests (Config layout, error naming, one RNG, byte-identical checkpoints, corrupt-checkpoint cases, exact cube root, RDF keys together, `run` creates `out_dir`) | MILESTONE_4 "Clarifications" |
| Q16 | The checkpoint stores the RDF's n_bins and r_max; a restart whose RDF settings differ is `CliError::Checkpoint` (`[output]` stays outside the hash); found in M4 review | MILESTONE_4 "Restart determinism" |
| Q17 | Amended in M5 (was declined in M4): sizes that cannot be allocated are `InvalidValue` at parse time (P·N·3 or P² f64 values over `isize::MAX` bytes); sizes that merely exceed memory still fail by OOM | MILESTONE_5 "After review" |
| Q18 | Restart keeps the bitwise re-evaluation check in M4; revisit before M5 (non-bitwise potentials would make every restart fail; alternative: restore saved forces into `RingPolymerSim`) | MILESTONE_4 "Clarifications" |
| Q19 | `trajectory_every` stands alone: a frame at every production step with s % trajectory_every == 0, independent of `stride` | MILESTONE_5 "Clarifications" |
| Q20 | `potential.timeout_s` is at most 1e9 s; larger values are `InvalidValue` at parse time (an unrepresentable deadline panicked); found in M5 review | MILESTONE_5 "After review" |
| Q21 | The client's FORCEREADY extra string is read and discarded in bounded chunks, never allocated at the client's stated length; found in M5 review | MILESTONE_5 "After review" |
| Q22 | Each `system.symbols` entry is non-empty and has no whitespace, else `InvalidValue` (it would corrupt `trajectory.xyz`); found in M5 review | MILESTONE_5 "After review" |
| Q23 | `RingPolymerSim::from_parts` rejects non-finite given forces or energies as `InvalidValue`; found in M5 review | MILESTONE_5 "After review" |
| Q24 | `PotentialConfig::Mace { model, device, dtype, threads, deterministic }` (feature `torch` only; "cuda" = device 0); bad strings are `InvalidValue` or `Parse` naming the field; when the model bytes are hashed is the implementer's choice | MILESTONE_6 "Clarifications" |
| Q25 | `pimd-cli` has its own `build.rs` with libtorch's rpath and `--no-as-needed` (link args do not propagate to dependent crates) | MILESTONE_6 "Clarifications" |
| Q26 | `PIMD_MACE_MODEL` names the MACE `.model` file; the long test exports it to a temporary directory | MILESTONE_6 "Clarifications" |
| Q27 | A float32 export is refused for `Dtype::F64` (`Backend`); found in M6b review (N6) | SPEC P-6; MILESTONE_6 "After review" |
| Q28 | Adding `Thermostat::Trpmd` allows one `unreachable!` arm in the M2 test `baoab.rs`, nothing else | MILESTONE_7 decision 3; commit 28cf388 |
| Q29 | `[dynamics]` key errors: misplaced or unknown key is `Parse` (key in message) or `InvalidValue` naming it; non-multiple is `InvalidValue("dynamics.segment_steps")`; range rules name their own key | MILESTONE_7 "Clarifications" |
| Q30 | Required tests 10 and 11 drive the Y-1 cycle through the library; `segments.csv` counts segments from 0, `step` = production step at the segment end | MILESTONE_7 "Clarifications", tests 10–11 |
| Q31 | Adding `DynamicsMethod::PaCmd` allows one `unreachable!` arm in the M7a helper `dyn_common/mod.rs`, nothing else | MILESTONE_7 M7b "Clarifications"; commit d6c369b |
| Q32 | A `pa-cmd` run's initial momenta use the amended Y-2 draw (√s_k per mode); other runs unchanged | MILESTONE_7 M7b "Clarifications" |
| Q33 | Eight details pinned by the M7b tests (key errors, run.log by value, P = 1 bitwise, e6008c9 fingerprints, Ω with any thermostat, cm⁻¹ rounding, panic messages) | MILESTONE_7 M7b "Clarifications" |
| Q34 | Test 7 float32 energy tolerance is 0.25 eV per bead (M6 5e-3 eV is below float32 resolution at 660 atoms); force tolerance unchanged | MILESTONE_8 M8a "Clarifications" |
| Q35 | `gen_m8_boxes.py` is bitwise reproducible; `m8_boxes.json` supersedes the spike's xyz boxes | MILESTONE_8 M8a "Clarifications" |
| Q36 | Test 8 design (periodic client, protocol, P = 8 production 15 ps, σ from three block lengths, slow/model-gated generators) | MILESTONE_8 M8a "Clarifications" |
| Q37 | Details pinned by the M8a config tests (xyz parsing, error naming, hash as on 3e6a5bd, run.log echo, chunked run differs) | MILESTONE_8 M8a "Clarifications" |
| Q38 | M9a test 2 uses a mixed-sign ≈1e6 eV E0 table; v2 float32 tolerance 2^-24·2^8·max(|E_int|, N eV) per bead; float64 row 1e-8 eV absolute | MILESTONE_9 M9a "Clarifications" |
| Q39 | Details pinned by the M9a tests (determinism per thread count, machine-specific v1 bits, ±∞/missing E0 → `Backend`, stub bit equality, script refusal without traceback, test 6 forces) | MILESTONE_9 M9a "Clarifications" |
| Q40 | Details pinned by the M9b tests (extxyz layout, wrap shift, molecules made whole once in the first kept frame by a BFS of minimum-image offsets, `--every` over the joined sequence, P/N fixed by the first frame, error naming, test 6 and 4 details, binary-only stub) | MILESTONE_9 M9b "Clarifications" |
| Q41 | Test 6 uses `tiny_mace_cueq.model` (`use_reduced_cg = False`); the cueq converter trusts that flag; README notes the failure mode | MILESTONE_10 "Clarifications" |
| Q42 | Details pinned by the M10a tests (hand-written i-PI server for test 4, unknown-element routes, strict r_max < L_min/2, relative `positions_xyz` resolved against the working directory, equivalent cutoff mutants, test data sources) | MILESTONE_10 "Clarifications"; SPEC K-7 |
| Q43 | Primitive-estimator Δt bias at large P documented in SPEC E-1 (prefer E_vir at large P); BCOCB deferred | SPEC E-1; MILESTONE_12 decision 1 |
| Q44 | Expanding `atomic_number` to H..Og allows replacing `"Xe"` with `"Uue"` (and updating the doc comment) in locked M6 test `crates/pimd-cli/tests/config_mace.rs:171,179` | MILESTONE_12 decision 4; Clarifications |
| Q45 | "All outputs unchanged bitwise" with `segment_correlations = false` refers to data files (`observables.csv`, `segments.csv`, `correlations.csv`, `checkpoint.bin`, `rdf.csv`, `trajectory.xyz`); the extra `{config:#?}` line in `run.log` is accepted | MILESTONE_12 Clarifications |
| Q46 | Ten details pinned by the M13a tests (`bead <j>` error text, `STATUS`→`BATCHPOS`→`GETBATCH`, P = 0 silent, `beads_per_batch()` returns configured `Some(c)`, drop cleanup on `Some(0)`, TCP `n_clients == 0` pre-bind, `mace` foreign keys before `torch` gate, `SocketBatch` validation, behavioral worker checks, branch `milestone-13`) | MILESTONE_13 Clarifications (M13a) |
| Q47 | Eleven details pinned by the M13b tests (`serve_batch` `model.compute_batch(pos, h)` interface & loop, `ase_client.py` zero virials, `--factory` Calculator or batch callable `fn(list[Atoms]) -> (E, F)`, `ase.Atoms` cell/pbc construction, bad CLI exit, equivalent N check, `PIMD_REF_PYTHON` test override, static `.serve`/`.serve_batch` checks, M10a MACE tolerances, `check.sh` wiring for `mace_client_batch_cueq` & `long_mace_client_batch`) | MILESTONE_13 Clarifications (M13b) |

## Q48 (open) — Details pinned by the M14 tests
Milestone: 14   Raised by: test author
Spec text: E-10, R-1 … R-5; MILESTONE_14 decisions 1a–5a, "Public API (stubs)", "TOML config format".
Test or code: `crates/pimd-{potentials,estimators,integrators,cli}/tests/` (M14 files), stubs in
`pimd_potentials::restraint`, `pimd_estimators::energy`, `pimd_cli::config`.
What seems wrong / ambiguous, and what the tests pin:
1. Naming: R-1 and the brief say `Cell::minimum_image`; the method is `Cell::min_image` (C-2). The
   `evaluate_centroid` doc in the brief says `grad_out`, the parameter is `forces_out`. Tests pin:
   `evaluate_centroid` returns (s, U) and *adds* −∇_{q̄_i}U to `forces_out` (prefilled values kept,
   atoms outside the CV untouched); with k = 0 or |δ| ≤ w it adds nothing and returns U = 0.
2. R-4 vs the brief: the brief qualifies zero distance as an error "when dU/ds ≠ 0 or evaluating the
   gradient", R-4 does not. Tests pin `Backend` for zero distance only with k > 0 (Distance, the
   second pair of DistanceDiff, coincident periodic images), and for collinear dihedrals with k > 0
   and k = 0 (φ undefined), from `evaluate`, `evaluate_centroid` and (dihedral) `eval_cvs`. Zero
   distance with k = 0 or inside a flat bottom is not tested; owner to decide.
3. `RestrainedPotential`: `eval_cvs` returns `ShapeMismatch` for a wrong atom count, never calls the
   inner potential, and its U_bias is not multiplied by P; `evaluate` calls the inner potential
   exactly once, checks the atom count itself (even if the inner potential accepts any N), and
   returns `virial: None` whenever any k > 0 (also when every CV is inside its flat bottom).
   `InvalidParameter` is checked by variant only (`what` free). Duplicate restraints are allowed and
   add up.
4. `pimd_cli::Config` gains `restraints: Vec<pimd_potentials::Restraint>` (atomic units, file
   order); `OutputConfig` gains `cv_every: Option<usize>` (`None` without restraints, else the key
   or `stride`) and `k_vir_atoms: Option<Vec<usize>>` ("all" resolved to 0 … N−1, a list kept in
   the order given). No existing test builds `Config` or `OutputConfig` literally (grep of
   `crates/pimd-cli/tests/`), so the new fields break nothing.
5. Error naming (lenient): `Parse` whose message contains the key, or `InvalidValue` whose `what`
   contains it. An unknown `kind` is `Parse`. Pinned choices: `cv_every` without `[[restraints]]` is
   an error naming `cv_every` (as `segment_correlations` without `[dynamics]`); `k_vir_atoms` must be
   distinct (the brief's "unique or ordered as given" read as distinct, order kept); "all" is
   case-sensitive; any finite `target_deg` is accepted (δ is wrapped); `half_width_deg = 180` is
   accepted, 180.5 rejected; non-finite target, k or half-width rejected naming the key.
6. Units: Å → bohr x/B, degrees → rad x·π/180 (plain maths, not a U-2 constant; `to_radians` is
   fine), kcal/(mol·Å²) → Eh/bohr² k·B²/H, kcal/(mol·rad²) → Eh/rad² k/H; compared to 4 ulp.
7. `cv.csv`: header `step,time_fs,u_bias_eh,cv_<m>_<angstrom|deg>…` (m = restraint index,
   `angstrom` for distance and distance_diff); a row after every production step s with
   s % cv_every == 0; `time_fs` = s·dt in fs; `u_bias_eh` = Σ_m U_m (not ×P); dihedrals in degrees in
   (−180, 180]. `k_vir.csv`: header `step,time_fs,k_vir_<i>_eh…` in `k_vir_atoms` order, a row at
   every s % stride == 0, values E-10 from the run's (biased) forces. Numbers compared to rel 1e-10.
   With `k_vir_atoms` alone, `k_vir.csv` and no `cv.csv`; with neither key, neither file.
8. Decision 1a in the CLI: `observables.csv` of a restrained run is bitwise the reference loop
   `RingPolymerSim` + `RestrainedPotential::new(LennardJones, N, restraints)`; monitor-only (k = 0)
   restraints leave `observables.csv` byte-identical to the unrestrained run (they must add exactly
   zero).
9. Restart: each restarted file (`observables.csv`, `cv.csv`, `k_vir.csv`) holds its header and only
   rows after the checkpoint (as since M4); concatenation equals the uninterrupted file. A restart
   with other `cv_every` or `k_vir_atoms` is accepted.
10. Hash: without restraints the `config hash` lines equal those of `pimd-rs` built at aed61e1
    (`0xa41df01dcdc05264` for the M14 gas config, `0xbc768f3a57024bdf` for `common::BASE`); restraint
    order, kind, atoms, target, half-width and k all enter it.
11. `kinetic_virial_per_atom` shape-mismatch panics carry a message containing "shape" (as
    `kinetic_virial`'s), so the `should_panic` tests fail on the `unimplemented!()` stub. Its D-3
    test is repeat calls plus four `std::thread`s (`pimd-estimators` has no `rayon` dev-dependency);
    1-vs-4-thread invariance of `k_vir.csv` is tested in `pimd-cli`.
12. Placement: the "zero contamination" test is in `pimd-estimators/tests` (it needs
    `kinetic_virial_per_atom`; `pimd-integrators` cannot depend on `pimd-estimators` without a new
    dev-dependency); the centroid-distribution and NVE tests are in `pimd-integrators/tests` with
    their own H_P and centroids.
13. Statistical tolerances (WORKFLOW): per-atom ⟨K_vir,i⟩ 5σ + 0.4 % (reference: |bias| ≤ 0.05 % at dt
    and dt/2); centroid ⟨(d − d₀)²⟩ 5σ + 1 % (reference: no bias resolved beyond ~1σ ≈ 0.6 % at dt and
    dt/2, 16× longer runs); NVE ratio of max |ΔH_P| at dt = 0.01 vs 0.005 in [3, 5] (reference 3.8).
Proposed resolution: accept items 1, 3–13 as pinned; decide item 2.
Owner decision:
