# Milestone 12: pre-release polish, PA-CMD temperature fix, operational resilience, and Release Gate R1

Status: **approved (owner, 2026-11-28)**; decisions 1–6 confirmed and SPEC edits applied. Flow: A/B/C (`docs/WORKFLOW.md`).

| Phase | Flow | Output |
| --- | --- | --- |
| M12 | A/B/C | PA-CMD `t_est_k` fix; per-segment correlation output; graceful `SIGINT`/`SIGTERM` checkpointing + `--overwrite` guard; orthorhombic `--box-angstrom` in `pimd-traj`; standalone Python i-PI protocol module; Z = 1..118 in `pimd-torch` |
| R1 | docs / gate | Q43 closed in SPEC + `QUESTIONS.md` (done); `validation/RESULTS.md` updated through M10a; full gate + GitHub release tag `v0.1.0` |

Crates touched: `pimd-estimators` (`CentroidCorrelation::last_segment`), `pimd-cli` (PA-CMD `t_est_k`, optional `segment_correlations`, `run_until` / `run_from_checkpoint_until`, signal handling + `--overwrite` in `pimd-rs`, orthorhombic `pimd-traj`), `pimd-socket` (new non-test `scripts/ipi_protocol.py`), `pimd-torch` (`scripts/mace_client.py` import; Z = 1..118 in `mace.rs`). `pimd-core`, `pimd-potentials` and `pimd-integrators` are unchanged. Allowed new dependencies: none.

## Goal

Fix the verified PA-CMD `t_est_k` bug in `observables.csv`, close the operational gaps encountered in M8b and M11 (interrupted long runs, inability to bootstrap per-segment spectra, `mace_client.py` importing from a locked test directory, cubic-only `pimd-traj`, H..I element limit), resolve open question Q43, bring `validation/RESULTS.md` current through M10a, and pass Release Gate R1 (`v0.1.0` on GitHub).

## Already done

M1–M10a merged; M11 tiers 1 and 2 accepted (2026-11-15, 2026-11-28). Relevant context:

- **PA-CMD `t_est_k` bug (`crates/pimd-cli/src/run.rs:577-585`).** M7b decision 7 stated that `t_est` did not depend on momenta (`docs/MILESTONE_7.md:404`), but `record()` computes `k_B T_est = Σ_{j,i} |p_{j,i}|²/m_i / (3 N P²)`. Under PA-CMD (SPEC Y-6), normal-mode momenta have variance `m_i·s_k·P/β` rather than `m_i·P/β`, so `t_est_k` converges to `T·(1 + Σ_{k≥1} s_k)/P` instead of `T`. By contrast, `h_per_atom` (`run.rs:526-535`) already switches to `hamiltonian_dynamical` when `adiabatic_frequency().is_some()`.
- **Q43 (resolved, 2026-11-28).** M11 tier 2 showed `E_prim − E_vir` at `P = 128`, `T = 300 K` falls from `−4.49 ± 0.61` (`Δt = 0.25 fs`) to `−2.12 ± 0.62` (`0.125 fs`) and `+0.14 ± 0.64 × 10⁻⁴ Eh/molecule` (`0.0625 fs`), while `E_vir` stays within 2σ of exact at all three `Δt`. Codified as a note in SPEC E-1; BCOCB remains deferred.
- **Interrupted runs (M8b, M11 tier 2).** Stopping the M11 tier 2 queue lost ≈ 2 h on `q4_T300_pa-cmd_P128`, and restarting into an existing `--out` directory silently overwrites `observables.csv`, `segments.csv`, `trajectory.xyz`, and `run.log`.
- **Per-segment correlations (M11 tier 1).** `correlations.csv` only stores mean and SEM per lag, so bootstrapping spectral metrics required running extra independent replicas.
- **Test-directory coupling (`crates/pimd-torch/scripts/mace_client.py:30`).** The supported M10a client imports `connect` and `serve` by relative path from `crates/pimd-socket/tests/clients/ipi_client.py`.
- **Locked fingerprints.** `crates/pimd-cli/tests/pacmd_run.rs` pins the exact FNV-1a hashes of `checkpoint.bin`, `segments.csv`, and `correlations.csv` for M7a RPMD and TRPMD runs (`e6008c9`). Every change in M12 keeps all existing non-PA-CMD runs and M7a fingerprints **bitwise identical**.

## Decisions (owner, 2026-11-28)

1. **Q43 resolution:** Closed with a SPEC note on `E-1` (prefer `E_vir` at large P; BCOCB deferred).
2. **Signal handling:** Zero new Rust dependencies. Use a minimal `#[cfg(unix)]` `extern "C"` `signal()` handler in `pimd-cli/src/main.rs` setting an `AtomicBool` / `AtomicI32` (`Ordering::Relaxed`).
3. **Non-clobbering `--out`:** CLI-only guard in the `pimd-rs` binary (`src/main.rs`), refusing to run if `<out>/observables.csv` already exists unless `--overwrite` is passed. `pimd_cli::run` and `pimd_cli::run_from_checkpoint` keep their existing behavior and signatures unchanged.
4. **`pimd_torch::atomic_number`:** Expanded to all 118 IUPAC element symbols H (1) through Og (118). Phase A is authorized to amend `atomic_number_h_through_i` in `crates/pimd-torch/tests/errors.rs` (like Q28/Q31) so it tests H..Og instead of rejecting Xe, Cs, U.
5. **`CentroidCorrelation` numerics:** Keep Y-4 direct sum and `(sum, sum_sq)` serialization untouched so `m7a_runs_unchanged_since_e6008c9` (`pacmd_run.rs:230`) stays bitwise identical. Add `last_segment()` only.
6. **Release Gate R1:** GitHub tag/release `v0.1.0` only (not published to crates.io).

## In scope

| ID | What |
| --- | --- |
| Y-6, Y-7 | PA-CMD `t_est_k` in `observables.csv` computed with dynamical masses `m_i·s_k` in normal-mode space; non-PA-CMD unchanged bitwise |
| E-1 (Q43) | SPEC note on primitive-estimator Δt bias at large P (applied) |
| Y-4 | `CentroidCorrelation::last_segment(&self) -> Option<&[f64]>` and optional `[output] segment_correlations = true` writing `segment_c_vv.csv` (and `segment_c_xx.csv` without a cell) |
| CLI resilience | `run_until` / `run_from_checkpoint_until` cooperative stop in `pimd-cli`; `pimd-rs` binary `SIGINT`/`SIGTERM` flush + checkpoint at next checkpointable boundary (step end in PIMD, cycle end in `[dynamics]`), exiting with `128 + sig`; refuse existing `<out>/observables.csv` unless `--overwrite` |
| `pimd-traj` | `--box-angstrom` accepts `L` (cubic, byte-identical to M9b) or `Lx,Ly,Lz` (orthorhombic), writing `Lattice="Lx 0 0 0 Ly 0 0 0 Lz" pbc="T T T"` and applying per-axis C-2/C-3 |
| K-7 | Standalone `crates/pimd-socket/scripts/ipi_protocol.py` imported by `crates/pimd-torch/scripts/mace_client.py` (locked M5 `tests/clients/ipi_client.py` unchanged) |
| P-6 | `pimd_torch::atomic_number` covers H (1) through Og (118) |

## Public API & CLI (stubs)

```rust
// pimd_estimators::CentroidCorrelation (additive only)
impl CentroidCorrelation {
    /// C_seg of the most recently closed segment, length `n_lags`; `None` before the first
    /// `end_segment` call or after `from_bytes` (not serialised in checkpoints).
    pub fn last_segment(&self) -> Option<&[f64]>;
}
```

```rust
// pimd_cli::OutputConfig (additive field; default `false` in TOML; outside Config::hash)
pub struct OutputConfig {
    pub rdf: Option<RdfConfig>,
    pub checkpoint_every: usize,
    pub trajectory_every: Option<usize>,
    /// Write per-segment correlation rows (`segment_c_vv.csv`, and `segment_c_xx.csv` without a
    /// cell) when `[dynamics]` is configured (default `false`; outside config hash).
    pub segment_correlations: bool,
}
```

```rust
// pimd_cli (additive cooperative-stop entry points; re-exported at crate root)
// `run` and `run_from_checkpoint` keep their exact signatures and call these with an unset flag.
pub fn run_until(
    config: &Config,
    out_dir: &Path,
    stop: &std::sync::atomic::AtomicBool,
) -> Result<RunSummary, CliError>;

pub fn run_from_checkpoint_until(
    config: &Config,
    checkpoint: &Path,
    out_dir: &Path,
    stop: &std::sync::atomic::AtomicBool,
) -> Result<RunSummary, CliError>;
```

### Clarifications & exact behavior

- **PA-CMD `t_est_k` (Y-6, Y-7):**
  - When `self.sim.integrator().adiabatic_frequency().is_some()`, transform `st.p` to normal modes with `ig.modes().to_normal(&st.p)` and compute `p2m = Σ_{k=0}^{P-1} Σ_{i=0}^{N-1} |p̃_{k,i}|² / (m_i * s_k)` (mode `k` outer, atom `i` inner), then `t_est = p2m / (3.0 * nf * (p * p) as f64) / K_B_HARTREE_PER_KELVIN`.
  - When `adiabatic_frequency().is_none()`, keep the existing bead-space loop unchanged bitwise.
- **`CentroidCorrelation::last_segment` and `[output] segment_correlations`:**
  - `CentroidCorrelation::to_bytes()` and `from_bytes()` wire layout is **unchanged** (decision 5). `from_bytes()` sets `last_segment` to `None`. Note `PartialEq` on `CentroidCorrelation` must still hold for `from_bytes(&c.to_bytes()?) == c` (either compare only the serialized accumulator state, or keep `last_segment` outside `PartialEq` — `bytes_round_trip` in `correlation.rs:229` asserts `assert_eq!(r, c)`!).
  - In TOML, `[output] segment_correlations` is optional `bool`, defaulting to `false`. Setting `segment_correlations = true` without `[dynamics]` is rejected as `CliError::Parse` naming `segment_correlations`.
  - `[output] segment_correlations` is outside `Config::hash()` (like other `[output]` fields).
  - When `segment_correlations = true` (with `[dynamics]`):
    - Write `segment_c_vv.csv` (always) and `segment_c_xx.csv` (only when `config.system.cell.is_none()`, matching `correlations.csv`).
    - Header: `segment,step,lag_0,lag_1,...,lag_{n_lags-1}`
    - One row per closed segment (`segment` counted from 0, `step` = production step at segment end, matching `segments.csv`), values in atomic units formatted with `{}`.
    - Flushed on checkpoint and at end of run. After a restart, the new `out_dir` holds only rows for segments after the checkpoint (concatenating with earlier legs gives all segments).
  - When `segment_correlations = false`: no `segment_c_*.csv` files are created; all data outputs (`observables.csv`, `segments.csv`, `correlations.csv`, `checkpoint.bin`, `rdf.csv`, `trajectory.xyz`) and `e6008c9` hashes are unchanged bitwise; `run.log` gains `segment_correlations: false,` in its `{config:#?}` echo (Q45).
- **Cooperative stop (`run_until`, `run_from_checkpoint_until`) and `pimd-rs` signal handling:**
  - During equilibration (`n_equil`), check `stop.load(Ordering::Relaxed)` before each step; if set, stop immediately without writing `checkpoint.bin` and return `Err(CliError::Io(std::io::Error::new(std::io::ErrorKind::Interrupted, "interrupted during equilibration")))` (so an unequilibrated state is never checkpointed).
  - During production:
    - Plain PIMD: check `stop.load(Ordering::Relaxed)` at the start of each step (or right after completing the current step, before starting the next); if set, break out of the loop, flush all output writers, write `checkpoint.bin`, write `rdf.csv` if configured, and return `Ok(RunSummary { n_steps: self.step, ... })`.
    - `[dynamics]`: check `stop.load(Ordering::Relaxed)` only at cycle boundaries (`self.step.is_multiple_of(cycle)`), so any started cycle finishes cleanly and `checkpoint.bin` always lands on a cycle end; flush all writers, write `checkpoint.bin`, `correlations.csv`, `rdf.csv` (if configured), and return `Ok(RunSummary { n_steps: self.step, ... })`.
    - Note: if `stop` is already `true` when entering production (`self.step == 0` in `run_until`, or `self.step == ckpt_step` in `run_from_checkpoint_until`), break immediately after writing the header/checkpoint at `self.step` (which is a cycle boundary since `0` and checkpoint steps are multiples of `cycle`).
  - In `pimd-rs` (`crates/pimd-cli/src/main.rs`):
    - Add `--overwrite` boolean flag (default `false`). Before parsing/binding potentials or calling `run_until`/`run_from_checkpoint_until`, if `!args.overwrite && args.out.join("observables.csv").exists()`, print an error naming `observables.csv` and `--overwrite` to stderr and exit non-zero without touching any file in `args.out`.
    - On `#[cfg(unix)]`, install a C `signal()` handler for `SIGINT` (2) and `SIGTERM` (15) that stores the signal number in a static `AtomicI32`, sets the static `AtomicBool` stop flag, and restores `SIG_DFL` (so a second signal kills the process immediately even if blocked in a syscall).
    - If `run_until` / `run_from_checkpoint_until` returns after a signal was caught (`sig != 0`):
      - On `Ok(summary)`: print one line to stderr (`pimd-rs: caught signal {sig}, checkpointed at step {}`) and return `ExitCode::from(128 + sig as u8)`. (`run.log` stays unchanged and deterministic.)
      - On `Err(_)` (e.g. interrupted during equilibration): print one line to stderr and return `ExitCode::from(128 + sig as u8)`.
- **Orthorhombic `--box-angstrom` in `pimd-traj`:**
  - `--box-angstrom` takes a string parsed as either one positive finite `f64` `L` (cubic: `[L, L, L]`, output byte-identical to M9b) or three comma-separated positive finite `f64` values `Lx,Ly,Lz` (no spaces required; trimmed around commas or exact — reject empty parts, wrong counts, `<= 0`, `NaN`, `inf`).
  - Header writes `Lattice="{lx} 0 0 0 {ly} 0 0 0 {lz}" pbc="T T T"` (for cubic `L`, identical to M9b).
  - Minimum image (`min_image`), BFS make-whole offsets (`molecules`), and per-molecule wrap shifts (`-floor(c_d / L_d) * L_d`) use per-axis `L_d` (`d = 0, 1, 2`).
- **Standalone Python i-PI protocol (`crates/pimd-socket/scripts/ipi_protocol.py`):**
  - Provides the single-thread env setup (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_MAX_ACTIVE_LEVELS` = `"1"`, `OMP_STACKSIZE` = `"64M"`), constants (`HDRLEN`, `STATUS`, `READY`, `NEEDINIT`, `HAVEDATA`, `INIT`, `POSDATA`, `GETFORCE`, `FORCEREADY`, `EXIT`), and functions (`hdr`, `connect`, `recvall`, `serve`) identical in protocol behavior to `ipi_client.py`.
  - `crates/pimd-torch/scripts/mace_client.py` imports `../../pimd-socket/scripts/ipi_protocol.py` instead of `../../pimd-socket/tests/clients/ipi_client.py`.
  - `crates/pimd-socket/tests/clients/ipi_client.py` is **not modified** (locked M5 test code).
- **`pimd_torch::atomic_number` (decision 4):**
  - Maps all 118 IUPAC element symbols `"H"` (1) through `"Og"` (118) to `Some(z)`; anything else (empty, wrong case, whitespace, `"D"`, `"T"`, `"X"`, unknown) returns `None`.
  - `crates/pimd-torch/tests/errors.rs::atomic_number_h_through_i` is updated in Phase A to test all 118 elements (removing `"Xe"`, `"Cs"`, `"U"` from the rejected list), and `crates/pimd-cli/tests/config_mace.rs:171,179` replaces `"Xe"` with `"Uue"` (Q44).

## Required tests (Phase A)

Deterministic (default `./scripts/check.sh`):

1. **PA-CMD `t_est_k` (Y-6, Y-7):**
   - For a PA-CMD run (LJ cluster, P = 4, Ω chosen so `s_k ≪ 1`), every row of `observables.csv` matches `Σ_k Σ_i |p̃_{k,i}|² / (3 N P² m_i s_k k_B)` computed independently in the test to 1e-12 relative (and differs starkly from the physical-mass formula).
   - Over an equilibrated PA-CMD run, `mean(t_est_k)` sits near `temperature_kelvin` (within 5σ, not scaled by `mean(s_k)`).
   - Non-PA-CMD runs (plain PIMD, RPMD, TRPMD) remain bitwise identical (`m7a_runs_unchanged_since_e6008c9` still passes untouched).
2. **`CentroidCorrelation::last_segment` and `segment_correlations` (Y-4, D-3):**
   - `last_segment()` is `None` initially and after `from_bytes()`, equals `C_A` after segment A and `C_B` after segment B; rejected `end_segment()` leaves `last_segment()` unchanged; `from_bytes(&c.to_bytes()?) == c` still passes.
   - With `segment_correlations = true`: `segment_c_vv.csv` (and `segment_c_xx.csv` in gas phase; absent with a cell) matches the independent reference `C_seg` per segment to 1e-12, and the column-wise mean and SEM over rows match `correlations.csv` to 1e-12 / 1e-9.
   - Restart splits `segment_c_vv.csv` (and `segment_c_xx.csv`) cleanly so the two legs concatenate to the uninterrupted file byte-for-byte.
   - `segment_correlations = false` (default) writes no `segment_c_*.csv` and leaves `e6008c9` hashes untouched; `segment_correlations = true` without `[dynamics]` is `CliError::Parse` naming `segment_correlations`.
   - `[output] segment_correlations` is outside the config hash (a checkpoint written with `false` restarts with `true` and vice versa).
3. **Cooperative stop, graceful signal checkpointing, and `--overwrite`:**
   - Library tests for `run_until` / `run_from_checkpoint_until`: setting `stop` stops at a step boundary (plain PIMD) or cycle boundary (`[dynamics]`), writes a valid checkpoint, and restarting to `n_steps` produces a final `checkpoint.bin`, `correlations.csv`, and concatenated `observables.csv` / `segments.csv` bitwise identical to an uninterrupted run; setting `stop` during equilibration returns `Interrupted` and writes no `checkpoint.bin`.
   - Binary tests (`pimd-rs`): running without `--overwrite` into a directory containing `observables.csv` exits non-zero and leaves `observables.csv` untouched; passing `--overwrite` succeeds.
   - Binary signal test (`#[cfg(unix)]`): sending `SIGTERM` to a running `pimd-rs` process (driven via a deterministic slow mock socket client so the signal arrives reliably mid-run, both plain PIMD and `[dynamics]`) exits with code 143, writes a valid `checkpoint.bin` at `0 < step < n_steps` (and on a cycle end for `[dynamics]`), and `--restart` to `n_steps` matches an uninterrupted run bitwise.
4. **Orthorhombic `pimd-traj` (C-2, C-3):**
   - Hand-written 2-frame input with `--box-angstrom 8,10,12`: exact `Lattice="8 0 0 0 10 0 0 0 12" pbc="T T T"`, molecule split across different axes made whole with per-axis offsets, wrapped into `[0, 8) × [0, 10) × [0, 12)`.
   - All existing cubic `--box-angstrom L` tests pass unchanged; malformed strings (`8,10`, `8,10,12,14`, `8,0,12`, `8,-1,12`, `8,NaN,12`, `8,,12`) fail cleanly.
5. **Standalone Python i-PI protocol (`mace_client_units.rs` + `CHECK_TORCH=1`):**
   - Static check (no torch needed): `crates/pimd-socket/scripts/ipi_protocol.py` exists, and `crates/pimd-torch/scripts/mace_client.py` contains no `tests/` path reference.
   - All existing M10a `mace_client` tests pass under `CHECK_TORCH=1`.
6. **`atomic_number` Z = 1..118 (`CHECK_TORCH=1`):**
   - Exact enumeration of all 118 IUPAC symbols `"H"` (1) … `"Og"` (118) in `crates/pimd-torch/tests/errors.rs`; invalid strings return `None`.

## Mutant ideas

- PA-CMD `t_est_k` using physical masses `m_i` instead of `m_i·s_k`, or `√s_k` instead of `s_k`, or omitting the transform to normal modes (`p` instead of `p̃`).
- `segment_c_vv.csv` writing the running mean instead of `C_seg`, or omitting `segment_c_xx.csv` in gas phase, or writing `segment_c_xx.csv` with a cell.
- `run_until` / signal handler exiting without writing `checkpoint.bin`, or writing a checkpoint mid-dynamics-segment, or writing a checkpoint when interrupted during equilibration.
- `--overwrite` check inverted (refusing empty dirs or clobbering without `--overwrite`).
- Orthorhombic `pimd-traj` using `L_x` for all three axes in `min_image` or `wrap`, or writing wrong diagonal entries in `Lattice`.
- `atomic_number` off-by-one above Z = 53 (e.g. `"Xe"` → 55) or missing an element.

## Out of scope

- Batched socket protocol / persistent socket workers (M13).
- Collective-variable restraints, umbrella sampling, per-atom `K_vir` (M14).
- Cayley free propagator (BCOCB), PIGLET, RPC, QCMD, NPT, triclinic cells.
- Rewriting `pimd-torch/build.rs` for non-Linux targets.
- Changing `CentroidCorrelation` default summation or serialization (decision 5).

## Acceptance

- [x] Owner confirms decisions 1–6 and approves this brief + SPEC edits (2026-11-28)
- [x] Q43 moved to resolved index in `docs/QUESTIONS.md`; SPEC E-1, Y-6, K-7 updated (2026-11-28)
- [x] Phase A (`tests(m12):` `d2aa701`, Q44/Q45 `6974d7b`) committed on `milestone-12`, 38 mutants caught
- [x] Phase B (`./scripts/check.sh` green on macOS, 812 test passes at 1 and 4 threads, test lock intact)
- [x] Phase C review (Gemini 4 Neon) with no blocking findings; should-fix + nit fixed; `QUESTIONS.md` has no open entries
- [x] `validation/RESULTS.md` updated through M10a; `CLAUDE.md` and `README.md` status tables updated
- [ ] Full Linux/GPU validation gate (`CHECK_LONG=1`, `CHECK_TORCH=1`, `CHECK_CUEQ=1`) green
- [ ] **Release Gate R1:** owner approves merge to `main` and GitHub tag `v0.1.0`

## After review (2026-11-28)

Phase C review (Gemini 4 Neon, read-only against `446dcb7`, test lock `6974d7b`) found no blocking issues and two non-blocking signal-handling issues, both fixed before merge:

1. **Cross-thread ordering (`crates/pimd-cli/src/main.rs`, `run.rs`).** Changed `on_signal` to preserve the first signal via `SIGNAL.compare_exchange(0, sig, Relaxed, Relaxed)` before `STOP.store(true, Release)`, paired with `stop.load(Acquire)` in `run.rs` and `STOP.load(Acquire)` before reading `SIGNAL` in `main.rs`, preventing a cross-thread `Relaxed` race on weakly-ordered CPUs.
2. **Any second signal terminates (`crates/pimd-cli/src/main.rs`).** Restored `SIG_DFL` for both `SIGINT` and `SIGTERM` in `on_signal` (not only `sig`), so `SIGTERM` followed by `SIGINT` (or vice versa) kills immediately.
