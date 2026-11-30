# Milestone 13: batched socket protocol, persistent workers, and batched MLIP clients

Status: **approved (owner, 2026-11-28)**; decisions 1–5 confirmed and SPEC K-8 / K-7 / K-9 added. Two engine/client phases, each A/B/C (`docs/WORKFLOW.md`):

| Phase | Flow | Output |
| --- | --- | --- |
| M13a | A/B/C | Persistent worker threads in `pimd-socket`; opt-in batched socket protocol (`K-8`); `protocol = "batch"` and `beads_per_batch` in `pimd-cli` |
| M13b | A/B/C | `serve_batch` in `ipi_protocol.py`; `--batch` mode in `mace_client.py` (e3nn and cuEquivariance, periodic + gas phase); generic `ase_client.py` (`K-9`, single + batch) for AIMNet2 / UMA / MACE-OFF24 / any ASE calculator |

Crates touched: `pimd-socket` (M13a: persistent workers, batched wire protocol, `n_clients == 0` guard; M13b: `scripts/ipi_protocol.py`, new `scripts/ase_client.py`), `pimd-cli` (M13a: `PotentialConfig::SocketBatch`, TOML `protocol` / `beads_per_batch`), `pimd-torch` (M13b: `--batch` mode in `scripts/mace_client.py`). `pimd-core`, `pimd-potentials`, `pimd-integrators` and `pimd-estimators` are unchanged. Allowed new dependencies: none.

## Goal

Eliminate the per-bead socket bottleneck and multi-process RAM wall identified in the M10 profiling spike and M11 tier 2:

1. **Throughput & RAM:** In M10 (`docs/experiments/m10-profiling-spike.md`), running MACE-OFF23 small with cuEquivariance through `K = 4` single-bead clients hit 4.6× speedup (413 ms/step at P = 32 on 660 atoms) while consuming 4 × 1.2–2.3 GB of host RAM (OOM at K = 8), whereas a single batched cuEquivariance graph of `c = 16` beads reached ~300 ms/step (**~6.4×**) in one process. In M11 tier 2, `water_mux.py` had to spoof `K = P = 128` simultaneous sockets (spawning 128 OS threads per step in `pimd-socket`) to get single-process batching.
2. **Model breadth for drug-discovery studies:** A clean batched socket protocol plus a generic `ase_client.py` lets any modern MLIP (MACE-OFF24, AIMNet2, FairChem UMA/OMol25, Orb, SevenNet — including charged/long-range models) run at full batched GPU throughput on an RTX 4090 without adding a Rust FFI crate per model family.
3. **Zero regression on standard i-PI:** Default `protocol = "ipi"` keeps K-1 … K-6 wire-identical (compatible with i-PI, LAMMPS, GFN2-xTB, and all existing clients) while switching internally to persistent worker threads.

## Already done

M1–M12 merged; Release Gate R1 tagged `v0.1.0` (2026-11-28). Relevant pieces:

- `crates/pimd-socket/src/lib.rs`: `SocketPotential` implementing K-1 … K-6 over Unix/TCP sockets, currently spawning `min(n_clients, P)` OS threads via `thread::scope` on every `evaluate` call.
- `crates/pimd-socket/scripts/ipi_protocol.py` (M12): standalone single-bead i-PI protocol module (`connect`, `recvall`, `serve`, single-thread env setup).
- `crates/pimd-torch/scripts/mace_client.py` (M10a, M12): supported MACE socket client (e3nn/cueq, U-2 constants, v2 f64 Σ E0, gas phase + orthorhombic PBC), currently single-bead only.
- `studies/m11-dynamics-failure/water_mux.py`: study-only prototype proving single-process batched cuEquivariance beats multi-process clients in both speed and RAM.

## Decisions (owner, 2026-11-28)

1. **Wire protocol naming & framing (`K-8`):** Minimal extension of `K-2`: keep `STATUS`/`READY`/`NEEDINIT`/`INIT`/`EXIT` unchanged; add `BATCHPOS    `, `GETBATCH    `, `BATCHREADY  ` (little-endian `i32`/`f64`, Hartree atomic units), carrying per-bead virials (`b * 9` `f64`) on the wire (`virial = Some(W_0)` for `P = 1`, `None` for `P > 1`).
2. **`PotentialConfig` representation:** `[potential]` keeps `kind = "socket"` with optional `protocol = "ipi"` (default) or `"batch"` and optional `beads_per_batch = c` (batch only). `protocol = "ipi"` / omitted parses to `PotentialConfig::Socket` unchanged (zero edits to locked M5 tests); `protocol = "batch"` parses to additive variant `PotentialConfig::SocketBatch { address, n_clients, timeout_s, beads_per_batch }`.
3. **Config hash for `protocol` and `beads_per_batch`:** Outside `Config::hash()` (`Socket` and `SocketBatch` both hash as tag `1`, matching `address`/`n_clients`), so checkpoints move seamlessly across chunk sizes and between local 8 GB and cloud 24 GB GPUs.
4. **`ase_client.py` (`K-9`):** Included in M13b (`--calculator module:Class [--kwargs JSON]` or `--factory file.py:func`, single-bead and `--batch` modes, U-2 constants only).
5. **Eager `n_clients == 0` guard:** `SocketPotential::bind_and_accept` returns `PotentialError::InvalidParameter { what: "n_clients", value: 0.0 }` before binding a socket.

## Clarifications (M13a)

- **Chunking edge cases (`K-8`):** If `positions.n_beads() == 0`, return empty `energies`/`forces` and `virial: None` without contacting clients. Otherwise `c = beads_per_batch.unwrap_or(p).min(p)` (guaranteed `>= 1`), yielding consecutive chunks `(first, b)` for `first = 0, c, 2c, ...` with `b = c.min(p - first)`.
- **Finite-value error ordering (`K-5`, `K-8`):** Inside a chunk `(first, b)`, check beads in ascending `local_b = 0..b` (energy, forces of bead `local_b`, virial of bead `local_b`) so the error names `bead {first + local_b}` for the lowest non-finite bead in the chunk. Framing/I/O errors (bad header, wrong `b` or `N`, negative `extra_len`, EOF, timeout) name `bead {first}`. Across clients, return the error of the lowest failing bead index.
- **Persistent workers (`K-1`..`K-8`):** `bind_and_accept` spawns `n_clients` persistent worker threads once and communicates over channels (no `thread::scope` per `evaluate`). `Drop` signals every worker to send `EXIT` (including idle clients when `n_clients > P` or `n_clients > n_chunks`), joins all workers, and removes any Unix socket file it created.
- **TOML error naming (`pimd-cli`):**
  - `protocol` with `kind = "lj"` or `kind = "mace"` → `CliError::Parse` naming `protocol`.
  - `beads_per_batch` with `kind = "lj"`, `kind = "mace"`, or `kind = "socket"` + `protocol = "ipi"` (or omitted) → `CliError::Parse` naming `beads_per_batch`.
  - Unknown `protocol` value → `CliError::Parse` naming `protocol`.
  - `beads_per_batch = 0` → `CliError::InvalidValue { what: "potential.beads_per_batch", value: 0.0 }`.
- **Pinned by M13a tests (`cc1b6cf`, Q46, confirmed 2026-11-28):** K-8 `Backend` messages name `bead <j>` and no other `bead <n>`; every `BATCHPOS` follows `STATUS`→`READY` and precedes `GETBATCH`; P = 0 contacts no client; `beads_per_batch()` returns configured `Some(c)` even when `c > P`; dropping the server consumed by `with_batch_protocol(Some(0))` still sends `EXIT` and removes the Unix socket file; `n_clients == 0` precedes bind for TCP too; `kind = "mace"` checks foreign `protocol`/`beads_per_batch` keys before the feature-`torch` error; `SocketBatch` validates socket fields and rejects LJ keys as `Socket` does; tests live on branch `milestone-13`.

## SPEC text to add (upon owner approval)

Section 9a, after K-7:

- **K-8** Batched socket protocol (`SocketPotential::with_batch_protocol`, config `protocol = "batch"`). Extends K-2 with three 12-byte ASCII headers (`BATCHPOS    `, `GETBATCH    `, `BATCHREADY  `), little-endian `i32`/`f64`, atomic units (U-1):
  - Handshake (`STATUS`, `READY`, `NEEDINIT`, `INIT` with the chunk's first bead index and empty string) and shutdown (`EXIT`) as K-2 / K-4 / K-6.
  - `BATCHPOS`: cell `h` (9 `f64`, row-major, K-3), `h⁻¹` (9 `f64`), chunk bead count `b` (`i32`, `b ≥ 1`), atom count `N` (`i32`), `b·N·3` positions (`f64`, bead-major `[b, N, 3]`, bohr); followed by `GETBATCH`.
  - `BATCHREADY`: bead count `b` (`i32`), atom count `N` (`i32`), `b` energies (`f64`, Eh), `b·N·3` forces (`f64`, Eh/bohr, bead-major), `b·9` virials (`f64`, Eh, row-major per bead), extra-string length (`i32`, ≥ 0) and extra bytes (discarded in bounded chunks, Q21).
  - Chunking: the P beads are split into consecutive chunks of size `c = beads_per_batch` (default `c = P`; last chunk holds `P mod c` beads). Chunk `m` (0-based) is evaluated by client `m mod n_clients` in ascending `m` per client; clients run concurrently; results are stored by bead index (D-3).
  - Errors (K-5): wrong `b` or `N`, non-finite energy/force/virial, unexpected header, EOF, or timeout → `PotentialError::Backend` naming the lowest failing bead index (the chunk's first bead for framing/I/O errors, or `first + local_b` for non-finite values in bead `local_b`). `virial` is `Some(W_0)` for `P = 1` and `None` for `P > 1` (K-6).
- **K-7 (added sentence):** With `--batch`, `crates/pimd-torch/scripts/mace_client.py` speaks K-8 (`serve_batch` in `ipi_protocol.py`), evaluating all `b` beads of each `BATCHPOS` as one batched MACE graph with the same edges, f64 Σ E0, U-2 constants, precision, and error rules as single-bead mode.
- **K-9** (if decision 4a approved) `crates/pimd-socket/scripts/ase_client.py` is an i-PI (K-2) and batched (K-8, `--batch`) socket client wrapping a user-supplied ASE `Calculator` or batch callable (`--calculator module:Class [--kwargs JSON]` or `--factory file.py:func`), reading species from `--config` (as K-7), converting bohr ↔ Å and eV ↔ Eh with the U-2 constants only (never `ase.units`), checking orthorhombic/gas-phase cells and atom counts as K-7, and keeping no state between calls.

## M13a: batched socket protocol & persistent workers

### In scope (M13a)

| ID | What |
| --- | --- |
| K-1 … K-6 | `SocketPotential` uses persistent per-client worker threads (spawned in `bind_and_accept`, shut down cleanly with `EXIT` on `Drop`); `n_clients == 0` → `InvalidParameter`; all existing i-PI behavior bitwise unchanged |
| K-8 | `SocketPotential::with_batch_protocol`, chunk partitioning and round-robin chunk dispatch, `BATCHPOS`/`GETBATCH`/`BATCHREADY` framing and validation, lowest-failing-bead error reporting |
| Config (CLI) | `[potential]` `protocol = "ipi" \| "batch"` (default `"ipi"`) and `beads_per_batch` (≥ 1, batch only); `PotentialConfig::SocketBatch`; hash per decision 3 |

### Public API (M13a stubs)

```rust
// pimd_socket
impl SocketPotential {
    // Existing `bind_and_accept` signature unchanged; now also returns
    // `Err(PotentialError::InvalidParameter { what: "n_clients", value: 0.0 })` when n_clients == 0.

    /// Switches this server to the batched wire protocol (K-8), sending consecutive chunks of
    /// `beads_per_batch` beads (default `None` = all P beads in one chunk).
    ///
    /// Errors: `PotentialError::InvalidParameter { what: "beads per batch", value: 0.0 }` if
    /// `beads_per_batch == Some(0)`.
    pub fn with_batch_protocol(
        self,
        beads_per_batch: Option<usize>,
    ) -> Result<SocketPotential, PotentialError>;

    /// Configured chunk size for the batched protocol, or `None` if unchunked or in i-PI mode.
    pub fn beads_per_batch(&self) -> Option<usize>;
}
```

```rust
// pimd_cli::PotentialConfig (additive variant; existing `Socket` variant unchanged)
pub enum PotentialConfig {
    Lj(LjParams),
    Socket {
        address: Address,
        n_clients: usize,
        timeout_s: f64,
    },
    /// `kind = "socket"`, `protocol = "batch"` (K-8).
    SocketBatch {
        address: Address,
        n_clients: usize,
        timeout_s: f64,
        /// `beads_per_batch`: chunk size c ≥ 1, or `None` (all P beads in one batch).
        beads_per_batch: Option<usize>,
    },
    #[cfg(feature = "torch")]
    Mace { /* unchanged */ },
}
```

### Required tests (M13a, deterministic, default `./scripts/check.sh`)

1. **K-1 … K-6 regression + `n_clients == 0`:** All existing M5 `pimd-socket` and `pimd-cli` socket tests pass unchanged with persistent workers (including concurrent timing test `clients_run_concurrently`, `Drop` sending `EXIT` to idle clients, Unix socket cleanup). `bind_and_accept(..., n_clients = 0, ...)` returns `InvalidParameter { what: "n_clients", .. }` and creates no Unix socket file.
2. **K-8 wire protocol & values:** Hand-written mock batch client verifies exact `BATCHPOS` / `GETBATCH` / `BATCHREADY` bytes (Unix and TCP), gas phase (zeros) and orthorhombic cell `h` / `h⁻¹`, `NEEDINIT` → `INIT(first_bead, "")`, bead-major positions/forces, `virial = Some(W_0)` at `P = 1` and `None` at `P > 1`, bounded extra-string discard, and `EXIT` on drop.
3. **K-8 chunk partitioning & determinism (D-3):** For `P ∈ {1, 2, 5, 8}`, `c ∈ {None, Some(1), Some(2), Some(3), Some(10)}`, and `n_clients ∈ {1, 2, 3}` (including `n_clients > n_chunks`): exact chunk ranges assigned to client `m mod n_clients` in ascending `m`, clients run concurrently (timing check), randomised answer delays produce bitwise identical `Evaluation` to single-client unbatched `K-2`.
4. **K-8 errors (K-5, P-1, P-4):** `with_batch_protocol(Some(0))` → `InvalidParameter`; `subset = Some` → `Unsupported`; wrong input atom count → `ShapeMismatch`; wrong returned `b` or `N`, non-finite energy/force/virial (reporting `first + local_b`), unexpected header, EOF mid-reply, timeout, and multi-client failure reporting lowest failing bead index → `Backend`.
5. **CLI config & end-to-end batch run:** `protocol = "ipi"` (explicit or omitted) parses to `PotentialConfig::Socket`; `protocol = "batch"` with/without `beads_per_batch` parses to `PotentialConfig::SocketBatch`; foreign/bad keys (`beads_per_batch` with `"ipi"` / `"lj"` / `"mace"`, `protocol` with `"lj"` / `"mace"`, bad `protocol` string, `beads_per_batch = 0`) rejected naming the key; hash behavior per decision 3; a full `pimd_cli::run` + restart through a mock batch server equals the in-process toy reference bitwise.

### Mutant ideas (M13a)

- Chunk remainder dropped (`P / c` instead of `div_ceil`); off-by-one in last chunk size; chunk `m` assigned by finish order instead of `m mod n_clients`; `INIT` sent with chunk index `m` instead of `first_bead`; `BATCHPOS` cell `h` and `h⁻¹` swapped; forces assembled in chunk-finish order instead of bead index; non-finite check skipped on beads `> 0` of a chunk; `virial` kept at `P > 1` or dropped at `P = 1`; `EXIT` not sent to idle clients when `n_clients > n_chunks`; `beads_per_batch = 0` panics with divide-by-zero; `n_clients = 0` accepted.

## M13b: batched MACE client & generic ASE client

### Clarifications (M13b, Q47, confirmed 2026-11-29)

- **`serve_batch(sock, model)` (`ipi_protocol.py`, K-8):** One `model.compute_batch(pos, h)` call per `BATCHPOS`, where `pos` is a float64 numpy array `[b, N, 3]` (bohr) and `h` is `[3, 3]` float64 (row-major, zeros in gas phase), returning `(energies [b] Eh, forces [b, N, 3] Eh/bohr, virials [b, 3, 3] Eh)`; sent as `BATCHREADY` with extra-string length 0. State machine matches `serve` (`STATUS` → `NEEDINIT` until `INIT`, `HAVEDATA` while a result is held, `READY` otherwise; `EXIT` or EOF returns 0; unexpected headers including K-2 `POSDATA`/`GETFORCE` exit non-zero).
- **`ase_client.py` (`K-9`):**
  - Virial is always zeros (matching K-7).
  - `--factory path.py:func` calls `func()` with no arguments; an object with `get_potential_energy` is treated as an ASE `Calculator` (looped bead-by-bead under `--batch`), any other callable is a batch callable `fn(list[Atoms]) -> (energies [b] eV, forces [b, N, 3] eV/Å)` (called with `[atoms]` in single-bead mode and with the full chunk list in `--batch` mode).
  - `ase.Atoms` construction: symbols in config order, positions `q * BOHR_IN_ANGSTROM`; gas phase (`h = 0`) uses zero cell and `pbc = False`; orthorhombic `h` uses `diag(L) * BOHR_IN_ANGSTROM` and `pbc = True`.
  - Bad command lines (both/neither of `--calculator`/`--factory`, malformed spec/JSON/config) exit non-zero and serve nothing. Static check also verifies `.serve`, `.serve_batch`, and no `from ase import ... units`.
- **Test runner (`scripts/check.sh` & `PIMD_REF_PYTHON`):** New `pimd-socket` script tests honor optional `PIMD_REF_PYTHON` (falling back to `.pixi/envs/ref/bin/python` then `pixi run -e ref python`). Phase B wires `--test mace_client_batch_cueq` and `--test long_mace_client_batch` into `scripts/check.sh` (`CHECK_CUEQ=1` / `CHECK_LONG=1 CHECK_TORCH=1` steps). MACE batch tolerances reuse the M10a bounds pending Linux/CUDA verification.

### In scope (M13b)

| ID | What |
| --- | --- |
| K-8 (`ipi_protocol.py`) | `BATCHPOS`, `GETBATCH`, `BATCHREADY` constants and `serve_batch(sock, model)` in `crates/pimd-socket/scripts/ipi_protocol.py` |
| K-7, K-8 (`mace_client.py`) | `--batch` mode on `crates/pimd-torch/scripts/mace_client.py` (gas phase + orthorhombic PBC, e3nn + cueq, f64 + f32, CPU + CUDA, f64 Σ E0, per-bead O(N²) edge build concatenated into one batched graph, 2-entry constant-tensor cache) |
| K-9 (`ase_client.py`, per decision 4a) | `crates/pimd-socket/scripts/ase_client.py` supporting single-bead (`serve`) and `--batch` (`serve_batch`), `--calculator` and `--factory`, U-2 constants, orthorhombic + gas phase |

### Command lines (M13b)

```bash
# Batched MACE client (single process, K = 1, chunk size c in config's beads_per_batch):
pixi run -e ml .venv-cueq/bin/python crates/pimd-torch/scripts/mace_client.py \
    MODEL --config CONFIG.toml --address unix:/path --batch \
    --backend cueq --dtype float32 --device cuda

# Generic ASE client (single-bead or --batch):
pixi run -e ref python crates/pimd-socket/scripts/ase_client.py \
    --config CONFIG.toml --address unix:/path [--batch] \
    (--calculator module:Class [--kwargs '{"...": ...}'] | --factory path.py:func) \
    [--patience 120]
```

### Required tests (M13b)

1. **`serve_batch` protocol (`pimd-socket/tests/`, `long-validation` with `pixi run -e ref`):** `ipi_protocol.py`'s `serve_batch` driven by `SocketPotential::with_batch_protocol` across gas phase, orthorhombic cell, `P = 5, c = 2, K = 2`, `NEEDINIT`, and clean `EXIT`.
2. **`mace_client.py --batch` (`CHECK_TORCH=1`):**
   - e3nn f64 CPU (gas phase + orthorhombic 4-water box, `P = 5, c = 2` and `c = None`, `K = 1` and `K = 2`): matches in-process `MacePotential` v2 to near round-off, and matches single-bead `mace_client.py`!
   - e3nn f32 CPU with `tiny_mace_bige0.model`: no float32 E0 offset (same check as M10a test 2).
   - Statelessness (CPU f64): identical results after different positions.
   - Error routes (`r_max ≥ L_min/2`, non-diagonal cell, wrong atom count, unknown element) → `Backend`.
   - `CHECK_CUEQ=1`: cueq f64 & f32 CUDA `--batch` matches in-process adapter to stated tolerances.
   - Long (`CHECK_LONG=1 CHECK_TORCH=1`, plus `CHECK_CUEQ=1`): MACE-OFF23 small on NMA + 216 waters, `P = 4, c = 2, K = 1`, matches in-process float32 v2 adapter.
3. **`ase_client.py` (if decision 4a approved):**
   - Static test (default `check.sh`, no Python needed): U-2 constants in `ase_client.py` match `pimd_core::units` bitwise, no `ase.units` import, imports `ipi_protocol.py` (no `tests/`).
   - Integration test (`long-validation`, `pixi run -e ref`): toy LJ / harmonic calculator via `--factory` and `--calculator` in single-bead and `--batch` modes (gas phase + orthorhombic PBC) matches in-process `LennardJones` / analytic expectation to 1e-12 relative, plus bad-cell / atom-mismatch error exits.
4. **Throughput measurement (acceptance, not gated):** Append to `docs/experiments/m10-profiling-spike.md` the wall time per step and host RAM of NMA + 216 waters at `P = 32`, `K = 1`, `protocol = "batch"`, `beads_per_batch = 16`, `--backend cueq --dtype float32 --device cuda` (expecting ~300–340 ms/step and ~1/4 the host RAM of K = 4 unbatched clients).

### Mutant ideas (M13b)

- `mace_client.py --batch`: edge receiver/sender indices not offset by `b * N`; `ptr` wrong for remainder chunk (cache returning wrong `B`); `E0` summed in float32 or multiplied by `B` per bead; `forces` reshaped `(N, B, 3)` instead of `(B, N, 3)`; minimum-image dropped on periodic batch; `compute_batch` caching state between calls.
- `ase_client.py`: `ase.units` used instead of U-2; forces not converted `eV/Å → Eh/bohr`; gas-phase `pbc` set to `True`; non-orthorhombic cell accepted silently.

## Out of scope

- Collective-variable restraints, umbrella sampling, per-atom `K_vir` (M14).
- Dynamic work-stealing across heterogeneous clients (round-robin chunk dispatch keeps K-4/D-3 simple and predictable; revisit only if variable-cost DFT SCF stragglers become a bottleneck).
- Non-orthorhombic cells, real virials at `P > 1`, starting client processes from `pimd-rs`.
- PyO3 / embedded Python / AOTInductor.

## Acceptance

- [x] Owner confirms decisions 1–5 and approves this brief + SPEC K-8 / K-7 / K-9 additions (2026-11-28)
- [x] M13a: Phase A (`tests(m13a):`), Phase B (`./scripts/check.sh` green, test lock intact), Phase C review with no blocking findings (2026-11-28)
- [x] M13b: Phase A (`tests(m13b):`), Phase B (`./scripts/check.sh`, `CHECK_TORCH=1`, `CHECK_CUEQ=1`, `CHECK_LONG=1` green on the RTX 4060 machine at 0af47f5, 2026-11-30), Phase C review with no blocking findings
- [x] M13b throughput/RAM measurement appended to `docs/experiments/m10-profiling-spike.md` (2026-11-30: c = 8, 332 ms per step, ¼ the host RAM of K = 4; c = 16 exceeds an 8 GB card)
- [x] `README.md`, `CLAUDE.md`, `docs/SPEC.md` roadmap updated (2026-11-30); `QUESTIONS.md` has no open entries
