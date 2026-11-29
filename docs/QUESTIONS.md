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

Number new entries from Q47. Once an entry is resolved and its decision is written into SPEC, WORKFLOW or a
brief, it moves to the index below; the full text stays in git history.

## Q47 (open) — Details pinned by the M13b tests (`serve_batch`, `mace_client.py --batch`, `ase_client.py`)
Milestone: 13b   Raised by: test author
Spec text: K-8 "Handshake … and shutdown … as K-2 / K-4 / K-6"; K-7 "With `--batch`, speaks K-8 (`serve_batch` in `ipi_protocol.py`) … same … error rules as single-bead mode"; K-9 "wrapping a user-supplied ASE `Calculator` or batch callable (`--calculator module:Class [--kwargs JSON]` or `--factory file.py:func`) … checking orthorhombic/gas-phase cells and atom counts as K-7, and keeping no state between calls".
Test or code: `crates/pimd-socket/tests/ipi_protocol_batch_script.rs`, `ase_client.rs`, `ase_client_units.rs`, `script_common/`, `clients/ipi_protocol_batch_toy.py`, `clients/ase_toy_calcs.py`; `crates/pimd-cli/tests/mace_client_batch*.rs`, `long_mace_client_batch.rs`, `mace_batch_common/`.
What seems wrong / ambiguous: the brief names `serve_batch(sock, model)` and the `ase_client.py` command line but not the model interface, the factory contract, the ASE client's virial, or how the new tests find a Python. The tests pin:
1. **`serve_batch` model interface:** one `model.compute_batch(pos, h)` call per `BATCHPOS` with the whole chunk; `pos` a float64 numpy array `[b, N, 3]` (bohr), `h` a float64 `[3, 3]` array (row-major as sent, zeros in the gas phase); it returns `(energies [b] Eh, forces [b, N, 3] Eh/bohr, virials [b, 3, 3] Eh)` as array-likes, sent as `BATCHREADY` with extra-string length 0.
2. **`serve_batch` loop (as `serve`):** `STATUS` → `NEEDINIT` until `INIT`, `HAVEDATA` while a result is held, `READY` otherwise; `BATCHPOS` and `GETBATCH` may arrive together or with a `STATUS` between; `EXIT` or a closed connection returns 0; any other header, including the K-2 `POSDATA`/`GETFORCE`, exits non-zero.
3. **`ase_client.py` virial:** always zeros, as K-7 (so `virial == Some(zeros)` at P = 1, even with ase's `LennardJones`, which has a stress). The alternative is W = −σ·V from the calculator's stress when available; zeros keep K-7 and K-9 alike, and no estimator uses the P = 1 virial of a socket client.
4. **`--factory path.py:func`:** `func` is called with no arguments. A returned object with `get_potential_energy` (an ASE `Calculator`) is used as the calculator; any other callable is a batch callable `fn(list of b ase.Atoms) -> (energies [b] eV, forces [b, N, 3] eV/Å)`. Either works in either mode: a `Calculator` is called bead by bead within a `--batch` chunk, a batch callable gets a list of one `Atoms` per bead in single-bead mode. With `--batch` the batch callable gets each chunk in one call. Whether `--kwargs` also applies to `--factory` is left open (untested).
5. **The `ase.Atoms` the client builds:** symbols in config order, positions q·B (Å); gas phase (h = 0): cell zeros and `pbc = False` on all axes; orthorhombic h: cell diag(L)·B (Å) and `pbc = True` on all axes. The probe calculator (`ase_toy_calcs.py`) makes each of these visible in the energy.
6. **Bad command lines** (both or neither of `--calculator`/`--factory`, no `module:Class` colon, unknown class, `--kwargs` not JSON, missing factory file, unknown factory function, missing config, config with neither `symbols` nor `positions_xyz`) exit non-zero and serve nothing. Checking before or after connecting are both accepted.
7. **Atom-count mismatch in `ase_client.py`:** passes whether the client checks N itself or lets `ase.Atoms` refuse N − 1 positions for N symbols (either way it exits non-zero). The mutant "no explicit N check" is therefore equivalent and survives.
8. **`PIMD_REF_PYTHON`:** the new `pimd-socket` script tests (`script_common::ref_python`) use this interpreter when set, else `.pixi/envs/ref/bin/python`, else `pixi run -e ref python`. It lets the tests run where the pixi `ref` env cannot be installed (the test author's macOS machine). The M12 test `ipi_protocol_script.rs` is unchanged and does not read it.
9. **Static test** (`ase_client_units.rs`, default `check.sh`): beyond the brief's U-2 / no-`ase.units` / imports-`ipi_protocol.py` / no-`tests/` checks, the script text must name `.serve` and `.serve_batch`, and must not contain `from ase import … units`.
10. **`mace_client.py --batch` tolerances:** the float64 and float32 bounds are the M10a ones (`mace_client.rs`, `mace_client_cueq.rs`, `long_mace_client.rs`), applied against the adapter chunked like the client (`with_beads_per_graph(c)`) and, at float64 CPU, also against the single-bead client. They were not measured for the batched client in Phase A because torch/libtorch cannot be installed on the test author's machine. The torch test files were type-checked and clippy-checked (toolchain 1.96.0) against a signature-only stand-in for `pimd_torch` but have not been run.
11. **`scripts/check.sh` (Phase B):** the new torch binaries `mace_client_batch` and `mace_client_batch_errors` already run in the `CHECK_TORCH=1` step (lines 69–71, all pimd-cli torch tests). Phase B should add `--test mace_client_batch_cueq` to the cueq-only step (line 107), and `--test long_mace_client_batch` to the torch long step (lines 92–93) and the cueq long step (line 110). The `pimd-socket` `long-validation` tests already run in the `CHECK_LONG=1` workspace step and need numpy and ase in the `ref` env (both in `pixi.toml`).
Proposed resolution: accept 1–11 as written; codify 1–5 in SPEC K-8/K-9 (or MILESTONE_13 "Clarifications (M13b)").
Owner decision:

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
