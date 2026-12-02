# Using pimd-rs

The user guide: config reference, potentials and force clients, outputs, and operational notes.
The rules behind each behaviour are in [`SPEC.md`](SPEC.md) (cited by ID).

## Running

```bash
pimd-rs <config.toml> --out <dir> [--restart <dir>/checkpoint.bin] [--overwrite]
```

- **Restart:** `--restart` continues from a checkpoint; the restarted run continues the same
  trajectory bitwise (D-3). A checkpoint whose config hash differs from the config's is refused.
- **Overwrite guard:** `pimd-rs` refuses to start when `<dir>/observables.csv` exists, before it
  reads the config or binds a socket. `--overwrite` replaces that directory's outputs (needed to
  restart into the directory of the earlier run).
- **Stopping:** on Unix, the first `SIGINT` or `SIGTERM` stops the run at the next step end (cycle
  end with `[dynamics]`), writes a checkpoint and exits with 128 + the signal number. During
  equilibration it exits the same way without a checkpoint. A second signal terminates at once,
  even while the engine waits for a socket client.

Repeated runs with the same config give byte-identical files (D-3; see
[Reproducibility](#reproducibility) for the backends where this holds only to a tolerance).

## Config reference

TOML in user units (Å, K, fs, amu, cm⁻¹); unknown keys are rejected. Liquid neon at 30 K with 16
beads ([`validation/configs/neon_p16.toml`](../validation/configs/neon_p16.toml)):

```toml
[system]
n_atoms = 108
mass_amu = 20.1797
box_angstrom = 14.1

[potential]
kind = "lj"
epsilon_kelvin = 35.6
sigma_angstrom = 2.749
cutoff_sigma = 2.2
skin_sigma = 0.3
shift = true

[sampling]
temperature_kelvin = 30.0
n_beads = 16
dt_fs = 2.0
tau0_fs = 100.0
n_equil = 5000
n_steps = 200000
stride = 10
seed = 2026

[output]
rdf_bins = 70
rdf_rmax_angstrom = 7.0
checkpoint_every = 2500
```

### `[system]`

| Key | Meaning |
|---|---|
| `n_atoms` | N |
| `mass_amu` or `masses_amu` | one mass for every atom, or one per atom |
| `box_angstrom` | orthorhombic periodic cell: one value (cube) or three; omit for the gas phase (C-1) |
| `symbols`, `positions_angstrom` | per-atom element symbols and starting positions |
| `positions_xyz` | an xyz file giving both symbols and positions (relative paths resolve against the working directory) |

Without positions, atoms start on a lattice in the box (a cell is then required). MACE and the
Python force clients need the symbols.

### `[potential]`

| `kind` | Keys | Notes |
|---|---|---|
| `"lj"` | `epsilon_kelvin`, `sigma_angstrom`, `cutoff_sigma`, `skin_sigma`, `shift` | Lennard-Jones with Verlet neighbor lists (P-3, N-1 … N-3) |
| `"socket"` | `address` (`"unix:/path"` or `"host:port"`), `n_clients`, `timeout_s` (≤ 1e9), `protocol` (`"ipi"` default, or `"batch"`), `beads_per_batch` (batch only) | external force clients (K-1 … K-8); see [Force clients](#force-clients) |
| `"mace"` | `model`, `device` (`"cpu"`, `"cuda"`, `"cuda:N"`), `dtype` (`"float64"`, `"float32"`), `threads` (default 1), `deterministic` (default `true`), `beads_per_graph` | in-process MACE, binary built with feature `torch` (P-6); see [In-process MACE](#in-process-mace) |

### `[sampling]`

`temperature_kelvin`, `n_beads` (P), `dt_fs`, `tau0_fs` (centroid thermostat, T-2), `n_equil`,
`n_steps`, `stride` (observables every `stride`-th production step), `seed`, and optionally
`normal_modes = "matrix"` (default) or `"fft"` (agrees with `"matrix"` to a stated tolerance, not
bitwise).

### `[output]`

| Key | Meaning |
|---|---|
| `checkpoint_every` | write `checkpoint.bin` every this many production steps, and at the end |
| `rdf_bins`, `rdf_rmax_angstrom` | radial distribution function (E-7); both or neither; needs a cell |
| `trajectory_every` | a `trajectory.xyz` frame every this many production steps |
| `segment_correlations` | with `[dynamics]`, write each segment's correlation function (default `false`) |
| `cv_every` | write `cv.csv` every this many production steps (requires `[[restraints]]`; default `[sampling]` `stride`) |
| `k_vir_atoms` | `"all"` or a list of distinct 0-based atom indices for `k_vir.csv` |

### `[dynamics]`

Turns production into cycles of thermostatted sampling, a momentum redraw and a dynamics segment
(Y-1 … Y-7).

| Key | Meaning |
|---|---|
| `method` | `"rpmd"`, `"trpmd"` or `"pa-cmd"` |
| `decorrelation_steps` | PILE-L steps before each segment |
| `segment_steps` | dynamics steps per segment, a multiple of `corr_stride` |
| `corr_stride` | centroid sample every this many segment steps |
| `n_lags` | lags 0 … n_lags − 1, at most `segment_steps/corr_stride + 1` |
| `trpmd_lambda` | TRPMD only, default 0.5 (T-4) |
| `cmd_omega_cm`, `cmd_lambda` | PA-CMD only, both required: the adiabatic frequency Ω (cm⁻¹) and the internal-mode friction λ (Y-6) |

**Choosing the PA-CMD parameters.** A starting Ω, once the run is converged in P, is
P^{P/(P−1)}/β (ħ = 1). Ω should sit well above the physical frequencies of interest and Ω·dt well
below π; check results at two Ω. λ has no consensus value: Rossi et al. (2014)'s 1/2 is for TRPMD,
while Castro, Trenins, Kapil and Rossi (arXiv:2508.16246) use 0.001–0.01. PA-CMD also needs a
small enough Δt at low temperature: at Δt = 0.1 fs and Ω = 16 000 cm⁻¹ it crashed below about
150–200 K in 1D and silently sampled a wrong ensemble in 3D
([`experiments/m11-dynamics-failure-modes.md`](experiments/m11-dynamics-failure-modes.md)).

### `[[restraints]]`

Optional array of centroid collective-variable restraints acting on bead centroids q̄ (R-1 … R-5); each bias is applied equally to every bead so ring-polymer statistics and per-atom `K_vir` remain exact.

| Key | Meaning |
|---|---|
| `kind` | `"distance"` (2 atoms), `"distance_diff"` (\|r_ab\| − \|r_cd\|, 4 atoms), or `"dihedral"` (proper torsion a–b–c–d in (−180°, 180°], 4 distinct atoms) |
| `atoms` | 0-based atom indices (`[a, b]` for `distance`; `[a, b, c, d]` for `distance_diff` and `dihedral`) |
| `target_angstrom`, `target_deg` | target s₀ (Å for `distance` / `distance_diff`; degrees for `dihedral`) |
| `half_width_angstrom`, `half_width_deg` | optional flat-bottom half-width w ≥ 0 (default 0.0, harmonic; w ≤ 180° for `dihedral`) |
| `k_kcal_mol_angstrom2`, `k_kcal_mol_rad2` | force constant k ≥ 0 (kcal/(mol·Å²) or kcal/(mol·rad²)); `k = 0` monitors the CV in `cv.csv` with zero bias energy and force |

Restraints enter the checkpoint config hash; `[output]` `cv_every` and `k_vir_atoms` do not.

## Outputs

| File | Content |
|---|---|
| `observables.csv` | per-atom primitive and virial total energies, mean potential and kinetic temperature at every `stride`-th production step (Eh, meV, K) |
| `cv.csv` | step, time (fs), total centroid bias `u_bias_eh` (Eh) and each CV (`cv_<m>_angstrom` or `cv_<m>_deg`) every `cv_every`-th step, with `[[restraints]]` |
| `k_vir.csv` | step, time (fs) and per-atom virial kinetic energy `k_vir_<i>_eh` (Eh, E-10) for each atom in `k_vir_atoms` at every `stride`-th step, with `k_vir_atoms` |
| `rdf.csv` | g(r), with `rdf_bins` |
| `trajectory.xyz` | bead positions, with `trajectory_every` |
| `correlations.csv` | C_vv, C_xx and the Green–Kubo D(τ) with error bars, with `[dynamics]` |
| `segments.csv` | H_P at each segment's start and end, with `[dynamics]` |
| `segment_c_vv.csv`, `segment_c_xx.csv` | one row per segment (C_xx only in the gas phase), with `segment_correlations` |
| `checkpoint.bin`, `run.log` | restart state; version, seed, config hash and the config in atomic units |

At large P prefer the virial energy: the primitive estimator carries a Δt bias that grows with P
(E-1).

## Force clients

With `kind = "socket"` the engine is an i-PI protocol server: it binds `address`, waits for
`n_clients` clients and sends them bead positions. It never starts the clients; start them
yourself, each pointing at the same address. Clients exit when the run ends.

- **`protocol = "ipi"`** (default) is the standard i-PI wire format (K-2): one bead per request,
  bead j to client j mod `n_clients`. Any i-PI client works (i-PI drivers, LAMMPS `fix ipi`,
  tblite/GFN2-xTB through a small Python client).
- **`protocol = "batch"`** (K-8) sends consecutive chunks of `beads_per_batch` beads (default all P)
  in one request, chunk m to client m mod `n_clients`. One client can then evaluate a whole chunk
  as one batched model call. `protocol` and `beads_per_batch` are outside the config hash, so a
  checkpoint can be continued with a different chunk size, for example on a larger GPU.

Both clients below read the atoms from the same engine config (`--config`), convert units with the
CODATA constants of U-2, accept gas-phase and orthorhombic cells only, keep no state between calls,
and retry connecting for `--patience` seconds (default 120). Run them from the directory you run
`pimd-rs` from when the config uses a relative `positions_xyz`.

### MACE client

[`crates/pimd-torch/scripts/mace_client.py`](../crates/pimd-torch/scripts/mace_client.py) (K-7)
evaluates a MACE model file (the pickled `.model`, not a TorchScript export) with the same edges,
f64 reference energies and unit constants as the in-process adapter. Options: `--backend e3nn`
(default) or `cueq` (CUDA only), `--dtype float64` (default) or `float32`, `--device cpu` (default)
or `cuda`, `--batch` for `protocol = "batch"`.

Its point is NVIDIA's cuEquivariance kernels, which cannot run inside the engine. One batched
client replaces several per-bead clients and their host RAM:

```toml
[potential]
kind = "socket"
address = "unix:/tmp/pimd-mace.sock"
n_clients = 1
timeout_s = 600.0
protocol = "batch"
beads_per_batch = 8
```

```bash
pixi run -e ml .venv-cueq/bin/python crates/pimd-torch/scripts/mace_client.py \
    ff_models/mace_off23/MACE-OFF23_small.model --config run.toml \
    --address unix:/tmp/pimd-mace.sock --batch --backend cueq --dtype float32 --device cuda &
pimd-rs run.toml --out out/
```

Without cuEquivariance, use `pixi run -e ml python` and the default `--backend e3nn`.

**Choosing `beads_per_batch`.** The chunk has to fit in GPU memory. On an 8 GB RTX 4060 (WSL2),
MACE-OFF23 small in float32 on the 660-atom NMA + 216 water box at P = 32:

| client setup | ms per step | client host RAM | GPU peak |
|---|---|---|---|
| in-process adapter (`kind = "mace"`, c = 8) | 1 906 | (engine) | |
| 4 single-bead clients | 455 | 10.4 GB | 1.8 GB |
| 1 batched client, c = 8 | **332** | **2.6 GB** | 3.2 GB |
| 1 batched client, c = 16 | 565 | 2.6 GB | 7.9 GB (card full) |

At c = 16 the card is full and the run slows down instead of failing, as with an oversized in-process
graph below. Each single-bead client holds about 2.6 GB of host RAM, so batching also removes the
host-RAM limit on the number of clients
([`experiments/m10-profiling-spike.md`](experiments/m10-profiling-spike.md), M13b measurement).

**Installing cuEquivariance.** Its kernel packages are under NVIDIA's proprietary licence, so they
are not part of the pixi environments. Install them into a local venv layered on the `ml`
environment, `.venv-cueq/` (ignored by git), with the tested versions:

```bash
pixi run -e ml python -m venv --system-site-packages .venv-cueq
pixi run -e ml .venv-cueq/bin/python -m pip install \
    cuequivariance-torch==0.13.0 cuequivariance-ops-torch-cu13==0.13.0
```

The pin is deliberate: mace-torch 0.3.17 declares older ranges for its own `cueq` extra, but 0.13.0
is the version the tests run with. Run the venv's python inside `pixi run -e ml` (Triton needs that
environment's `ptxas`).

**`use_reduced_cg`.** `--backend cueq` converts the model with `mace.cli.convert_e3nn_cueq`, which
trusts the model's `use_reduced_cg` flag. A model trained with mace ≥ 0.3.1x in an environment
without cuEquivariance uses the full Clebsch–Gordan basis but stores `use_reduced_cg = True`; the
conversion then fails with an einsum size error ("subscript a has size 7 for operand 1 which does
not broadcast with previously seen size 9"). Set the attribute to `False` on the loaded model and
save it again, or convert with mace's own tools in an environment that has cuEquivariance (Q41).
MACE-OFF23 converts as downloaded.

### ASE client

[`crates/pimd-socket/scripts/ase_client.py`](../crates/pimd-socket/scripts/ase_client.py) (K-9)
wraps any ASE calculator, so models such as AIMNet2, FairChem UMA, Orb, SevenNet or MACE-OFF24 run
without engine changes:

```bash
python crates/pimd-socket/scripts/ase_client.py --config run.toml --address unix:/tmp/pimd.sock \
    [--batch] (--calculator module:Class [--kwargs '{"key": "value"}'] | --factory path.py:func)
```

- `--calculator module:Class` builds `Class(**kwargs)` from the JSON object of `--kwargs`.
- `--factory path.py:func` calls `func()` with no arguments. If the result has
  `get_potential_energy` it is used as an ASE `Calculator`, evaluated bead by bead (also within a
  `--batch` chunk). Otherwise it is a batch callable `fn(list[Atoms]) -> (energies [b] eV, forces
  [b, N, 3] eV/Å)`, which receives the whole chunk with `--batch`.
- Every bead is a fresh `ase.Atoms` (positions in Å; gas phase with a zero cell and no
  periodicity, or the orthorhombic box, periodic on all axes). The virial is returned as zeros.

Run it with the Python environment that has your model installed; the client itself needs only
numpy and ASE.

## In-process MACE

Build `pimd-rs` with feature `torch` (see the README), then export the model to TorchScript:

```bash
pixi run -e ml python crates/pimd-torch/scripts/export_mace.py MODEL --out OUT.pt [--dtype float32]
```

and point `potential.model` at the export. The export (interface v2) returns the interaction
energy and the engine adds the reference energies Σ E0 in f64, so float32 runs carry no constant
energy offset. `--interface 1` writes the older export, which the engine still loads; exports made
before v2 carried a float32 offset (+0.093 eV per 660-atom box in M8b) and are best regenerated.

**GPU memory and `beads_per_graph`.** By default the P beads are evaluated as one batched graph. On
a GPU with limited memory, set `beads_per_graph = c` to evaluate them in consecutive chunks of c
beads (P-6). Results depend on c to stated tolerances, and c < P enters the config hash. Safe sizes
on an 8 GB card: about 190–200 k edges per graph for MACE-OFF23 small in float32, 95 k for small in
float64, 60 k for medium in float32 and 30 k for medium in float64; one bead of the 660-atom
NMA + 216 water box has about 25 k edges with small (so c = 8 in float32). On WSL2 an oversized
graph does not fail but spills into shared system memory and runs several times slower, and the
engine has no free-memory check. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces
fragmentation (the engine does not set it).

## Reproducibility

- Native potentials and in-process MACE on CPU: bitwise reproducible across runs, thread counts and
  restart, for a fixed libtorch thread count (D-3).
- In-process MACE on CUDA: bitwise only with `deterministic = true` (the default).
- Socket clients: bitwise only if every client is deterministic and stateless. On CUDA the MACE
  client is not bitwise reproducible with either backend: repeat runs agree to about 1e-8 Eh, and
  with the in-process adapter to the float32 tolerances of the tests.

## Viewing trajectories: `pimd-traj`

```bash
pimd-traj <trajectory.xyz>... --out <file.extxyz> [--beads] [--box-angstrom L | Lx,Ly,Lz]
          [--every n] [--no-wrap] [--bond-angstrom 1.6]
```

Converts `trajectory.xyz` to extended XYZ that OVITO, VMD and ASE read directly. It streams, so
multi-GB trajectories are fine.

- **Inputs:** files from a restarted run go in run order (`part0/trajectory.xyz part1/… ./…`); a
  frame whose step is ≥ the next file's first step is dropped.
- **Output:** by default the N ring-polymer centroids per frame. `--beads` writes all P·N beads with
  a `bead` column (0 … P−1) to colour by. `--every n` keeps every n-th frame.
- **Box:** with `--box-angstrom` (cubic, or orthorhombic `Lx,Ly,Lz`) the output carries
  `Lattice`/`pbc`. Molecules (bonds shorter than `--bond-angstrom` in the first frame, minimum
  image) are made whole once, then shifted as a unit each frame so that their first atom's centroid
  lies in the box; neither molecules nor ring polymers are split. `--no-wrap` writes positions as
  they are.
