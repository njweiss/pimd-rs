#!/usr/bin/env python3
"""Generate all Tier 0 (bench, 0a, 0b) pimd-rs TOML configs for the chameleonic IMHB study.

Every config uses the batched socket protocol (K-8) with n_clients = 1 and relative
positions_xyz paths resolved from the repository root (matching docs/USAGE.md).
Configs are deterministic (explicit per-run seeds) and committed under configs/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from molecules import (
    LOBATTO_RUN_NODES,
    MOLECULES,
    CvSpec,
    MoleculeSpec,
)

CONFIG_DIR = STUDY_DIR / "configs"
START_REL = Path("studies/chameleonic-imhb-nqe/out/start")


def _fmt_list(vals) -> str:
    return "[" + ", ".join(str(v) for v in vals) + "]"


def _fmt_float_list(vals: list[float]) -> str:
    return "[" + ", ".join(f"{v:.10g}" for v in vals) + "]"


def _fmt_restraint(cv: CvSpec, target: float, k: float, half_width: float = 0.0) -> str:
    lines = [
        "[[restraints]]",
        f'kind = "{cv.kind}"',
        f"atoms = {_fmt_list(cv.atoms)}",
    ]
    if cv.kind == "dihedral":
        lines.append(f"target_deg = {target:.6g}")
        if half_width > 0.0:
            lines.append(f"half_width_deg = {half_width:.6g}")
        lines.append(f"k_kcal_mol_rad2 = {k:.6g}")
    else:
        lines.append(f"target_angstrom = {target:.6g}")
        if half_width > 0.0:
            lines.append(f"half_width_angstrom = {half_width:.6g}")
        lines.append(f"k_kcal_mol_angstrom2 = {k:.6g}")
    return "\n".join(lines)


def render_config(
    *,
    title: str,
    mol: MoleculeSpec,
    xyz_rel: Path,
    masses: list[float],
    sock_path: str,
    n_beads: int,
    beads_per_batch: int,
    n_equil: int,
    n_steps: int,
    stride: int,
    cv_every: int,
    checkpoint_every: int,
    trajectory_every: int | None,
    seed: int,
    restraints_toml: list[str],
    k_vir_all: bool,
) -> str:
    traj_line = f"trajectory_every = {trajectory_every}\n" if trajectory_every else ""
    k_vir_line = 'k_vir_atoms = "all"\n' if k_vir_all else ""
    restraints_block = "\n\n".join(restraints_toml)
    return (
        f"# {title}\n"
        "[system]\n"
        f"n_atoms = {mol.n_atoms}\n"
        f"masses_amu = {_fmt_float_list(masses)}\n"
        f'positions_xyz = "{xyz_rel.as_posix()}"\n'
        "\n"
        "[potential]\n"
        'kind = "socket"\n'
        f'address = "unix:{sock_path}"\n'
        "n_clients = 1\n"
        "timeout_s = 600.0\n"
        'protocol = "batch"\n'
        f"beads_per_batch = {beads_per_batch}\n"
        "\n"
        "[sampling]\n"
        "temperature_kelvin = 300.0\n"
        f"n_beads = {n_beads}\n"
        "dt_fs = 0.5\n"
        "tau0_fs = 100.0\n"
        f"n_equil = {n_equil}\n"
        f"n_steps = {n_steps}\n"
        f"stride = {stride}\n"
        f"seed = {seed}\n"
        "\n"
        "[output]\n"
        f"checkpoint_every = {checkpoint_every}\n"
        f"{traj_line}"
        f"cv_every = {cv_every}\n"
        f"{k_vir_line}"
        "\n"
        f"{restraints_block}\n"
    )


def _monitors_toml(mol: MoleculeSpec) -> list[str]:
    return [_fmt_restraint(m, 0.0, 0.0) for m in mol.monitors]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def generate_all(config_root: Path = CONFIG_DIR) -> list[Path]:
    written: list[Path] = []
    seed_counter = 14000

    def next_seed() -> int:
        nonlocal seed_counter
        seed_counter += 1
        return seed_counter

    # 1. Benchmark configs (100 steps on hap closed basin, P = 1 and P = 32)
    hap = MOLECULES["hap"]
    for p in (1, 32):
        cfg = render_config(
            title=f"Tier 0 benchmark: hap closed, P={p}, 100 steps",
            mol=hap,
            xyz_rel=START_REL / "hap" / "closed.xyz",
            masses=hap.masses_amu(1.0),
            sock_path=f"/tmp/pimd-chameleon-bench-p{p}.sock",
            n_beads=p,
            beads_per_batch=p,
            n_equil=20,
            n_steps=100,
            stride=10,
            cv_every=10,
            checkpoint_every=100,
            trajectory_every=None,
            seed=next_seed(),
            restraints_toml=[
                _fmt_restraint(
                    hap.primary_cv,
                    hap.closed_basin.target,
                    hap.closed_basin.k,
                    hap.closed_basin.half_width,
                ),
                *_monitors_toml(hap),
            ],
            k_vir_all=True,
        )
        out = config_root / "bench" / f"hap_p{p}.toml"
        _write(out, cfg)
        written.append(out)

    # 2. Tier 0a: Classical (P = 1) umbrella PMFs (5 ps equil + 45 ps prod = 90 000 steps)
    for key, mol in MOLECULES.items():
        for idx, target in enumerate(mol.umbrella_targets):
            cfg = render_config(
                title=f"Tier 0a P=1 umbrella: {mol.label} w{idx:02d} target={target}",
                mol=mol,
                xyz_rel=START_REL / key / f"w{idx:02d}.xyz",
                masses=mol.masses_amu(1.0),
                sock_path=f"/tmp/pimd-chameleon-u1-{key}-w{idx:02d}.sock",
                n_beads=1,
                beads_per_batch=1,
                n_equil=10_000,   # 5 ps
                n_steps=90_000,   # 45 ps
                stride=20,        # 10 fs
                cv_every=20,      # 10 fs -> 4500 CV samples/window
                checkpoint_every=15_000,
                trajectory_every=None,
                seed=next_seed(),
                restraints_toml=[
                    _fmt_restraint(mol.primary_cv, target, mol.umbrella_k),
                    *_monitors_toml(mol),
                ],
                k_vir_all=False,
            )
            out = config_root / "tier0a_umbrella_p1" / f"{key}_w{idx:02d}.toml"
            _write(out, cfg)
            written.append(out)

    # 3. Tier 0a: Solute-H 5-point Gauss-Lobatto mass-TI at P = 32 (5 ps equil + 20 ps prod)
    for key, mol in MOLECULES.items():
        for basin in (mol.closed_basin, mol.open_basin):
            for tag, lam in LOBATTO_RUN_NODES:
                # Save sparse trajectory on physical lambda=1 runs for f64 re-eval spot check.
                traj_every = 2000 if tag == "l4" else None
                cfg = render_config(
                    title=(
                        f"Tier 0a mass-TI (solute H): {mol.label} {basin.name} "
                        f"{tag} (lambda={lam:.6f}), P=32"
                    ),
                    mol=mol,
                    xyz_rel=START_REL / key / f"{basin.name}.xyz",
                    masses=mol.masses_amu(lam, scale_all_atoms=False),
                    sock_path=f"/tmp/pimd-chameleon-ti-{key}-{basin.name}-{tag}.sock",
                    n_beads=32,
                    beads_per_batch=32,
                    n_equil=10_000,   # 5 ps
                    n_steps=40_000,   # 20 ps
                    stride=10,        # 5 fs -> 4000 K_vir samples
                    cv_every=20,
                    checkpoint_every=10_000,
                    trajectory_every=traj_every,
                    seed=next_seed(),
                    restraints_toml=[
                        _fmt_restraint(mol.primary_cv, basin.target, basin.k, basin.half_width),
                        *_monitors_toml(mol),
                    ],
                    k_vir_all=True,
                )
                out = config_root / "tier0a_massti_p32" / f"{key}_{basin.name}_{tag}.toml"
                _write(out, cfg)
                written.append(out)

    # 4. Tier 0b: Gas-phase P = 32 umbrella PMFs (3 ps equil + 12 ps prod = 24 000 steps)
    for key, mol in MOLECULES.items():
        for idx, target in enumerate(mol.umbrella_targets):
            cfg = render_config(
                title=f"Tier 0b P=32 umbrella: {mol.label} w{idx:02d} target={target}",
                mol=mol,
                xyz_rel=START_REL / key / f"w{idx:02d}.xyz",
                masses=mol.masses_amu(1.0),
                sock_path=f"/tmp/pimd-chameleon-u32-{key}-w{idx:02d}.sock",
                n_beads=32,
                beads_per_batch=32,
                n_equil=6_000,    # 3 ps
                n_steps=24_000,   # 12 ps
                stride=20,
                cv_every=20,      # 1200 CV samples/window
                checkpoint_every=6_000,
                trajectory_every=None,
                seed=next_seed(),
                restraints_toml=[
                    _fmt_restraint(mol.primary_cv, target, mol.umbrella_k),
                    *_monitors_toml(mol),
                ],
                k_vir_all=True,
            )
            out = config_root / "tier0b_umbrella_p32" / f"{key}_w{idx:02d}.toml"
            _write(out, cfg)
            written.append(out)

    # 5. Tier 0b convergence checks on 2-hydroxyacetophenone:
    #    (a) P = 16 mass-TI (checks P-convergence of K_vir vs P = 32)
    #    (b) All-atom mass-TI at P = 32 (checks heavy-atom NQE vs H-only)
    for basin in (hap.closed_basin, hap.open_basin):
        for tag, lam in LOBATTO_RUN_NODES:
            cfg_p16 = render_config(
                title=f"Tier 0b P=16 convergence check: hap {basin.name} {tag} (lambda={lam:.6f})",
                mol=hap,
                xyz_rel=START_REL / "hap" / f"{basin.name}.xyz",
                masses=hap.masses_amu(lam, scale_all_atoms=False),
                sock_path=f"/tmp/pimd-chameleon-p16-hap-{basin.name}-{tag}.sock",
                n_beads=16,
                beads_per_batch=16,
                n_equil=10_000,
                n_steps=40_000,
                stride=10,
                cv_every=20,
                checkpoint_every=10_000,
                trajectory_every=None,
                seed=next_seed(),
                restraints_toml=[
                    _fmt_restraint(hap.primary_cv, basin.target, basin.k, basin.half_width),
                    *_monitors_toml(hap),
                ],
                k_vir_all=True,
            )
            out_p16 = config_root / "tier0b_checks" / f"hap_p16_{basin.name}_{tag}.toml"
            _write(out_p16, cfg_p16)
            written.append(out_p16)

            cfg_all = render_config(
                title=f"Tier 0b all-atom mass-TI check: hap {basin.name} {tag} (lambda={lam:.6f})",
                mol=hap,
                xyz_rel=START_REL / "hap" / f"{basin.name}.xyz",
                masses=hap.masses_amu(lam, scale_all_atoms=True),
                sock_path=f"/tmp/pimd-chameleon-all-hap-{basin.name}-{tag}.sock",
                n_beads=32,
                beads_per_batch=32,
                n_equil=10_000,
                n_steps=40_000,
                stride=10,
                cv_every=20,
                checkpoint_every=10_000,
                trajectory_every=None,
                seed=next_seed(),
                restraints_toml=[
                    _fmt_restraint(hap.primary_cv, basin.target, basin.k, basin.half_width),
                    *_monitors_toml(hap),
                ],
                k_vir_all=True,
            )
            out_all = config_root / "tier0b_checks" / f"hap_allatom_{basin.name}_{tag}.toml"
            _write(out_all, cfg_all)
            written.append(out_all)

    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CONFIG_DIR)
    args = ap.parse_args()
    paths = generate_all(args.out)
    print(f"Generated {len(paths)} TOML configs under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
