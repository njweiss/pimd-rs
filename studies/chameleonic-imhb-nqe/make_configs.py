#!/usr/bin/env python3
"""Generate the Tier 0 and solvated-benchmark pimd-rs TOML configs for the chameleonic IMHB study.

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

from build_boxes import BENCH_BOXES, SOLVENTS
from molecules import (
    ALA_OPEN_SEEDS,
    ELEMENT_MASSES,
    HD_RUN_NODES,
    LOBATTO_RUN_NODES,
    MOLECULES,
    BasinSpec,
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
    n_atoms: int,
    box_angstrom: float | None,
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
    box_line = f"box_angstrom = {box_angstrom:.6f}\n" if box_angstrom else ""
    k_vir_line = 'k_vir_atoms = "all"\n' if k_vir_all else ""
    restraints_block = "\n\n".join(restraints_toml)
    return (
        f"# {title}\n"
        "[system]\n"
        f"n_atoms = {n_atoms}\n"
        f"{box_line}"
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


def _restraints_toml(mol: MoleculeSpec, primary: str) -> list[str]:
    """Primary CV first (cv_0 of cv.csv), then the walls, then the k = 0 monitors."""
    walls = [_fmt_restraint(w.cv, w.target, w.k, w.half_width) for w in mol.walls]
    return [primary, *walls, *(_fmt_restraint(m, 0.0, 0.0) for m in mol.monitors)]


def _basin_restraints(mol: MoleculeSpec, basin: BasinSpec) -> list[str]:
    return _restraints_toml(
        mol, _fmt_restraint(mol.primary_cv, basin.target, basin.k, basin.half_width)
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def generate_all(config_root: Path = CONFIG_DIR) -> list[Path]:
    written: list[Path] = []
    # 14001-14124 belong to the configs of commit 87134ef.
    seed = 15000

    def emit(set_name: str, name: str, mol: MoleculeSpec, *, title: str, **kw) -> None:
        nonlocal seed
        seed += 1
        opts = {
            "xyz_rel": START_REL / mol.key / "closed.xyz",
            "masses": mol.masses_amu(),
            "box_angstrom": None,
            "trajectory_every": None,
            "k_vir_all": True,
            "checkpoint_every": 10_000,
            "cv_every": 20,
            "stride": 10,
        } | kw
        opts.setdefault("beads_per_batch", opts["n_beads"])
        text = render_config(
            title=title,
            n_atoms=len(opts["masses"]),
            sock_path=f"/tmp/pimd-chameleon-{set_name}-{name}.sock",
            seed=seed,
            **opts,
        )
        path = config_root / set_name / f"{name}.toml"
        _write(path, text)
        written.append(path)

    hap = MOLECULES["hap"]

    for p in (1, 32):
        emit(
            "bench",
            f"hap_p{p}",
            hap,
            title=f"Tier 0 benchmark: hap closed, P={p}, 100 steps",
            n_beads=p,
            n_equil=20,
            n_steps=100,
            checkpoint_every=100,
            restraints_toml=_basin_restraints(hap, hap.closed_basin),
        )

    # The step-count difference of the short and long runs removes the start-up time.
    for box in BENCH_BOXES:
        masses = hap.masses_amu() + [ELEMENT_MASSES[s] for s in SOLVENTS[box.solvent].symbols] * box.n
        for chunk in (1, 2, 4, 8, 16, 32):
            for tag, n_steps in (("short", 10), ("long", 40)):
                emit(
                    "bench_solvated",
                    f"{box.name}_c{chunk:02d}_{tag}",
                    hap,
                    title=f"Solvated benchmark: hap + {box.n} {box.solvent}, P=32, chunk {chunk}",
                    xyz_rel=START_REL / "boxes" / f"{box.name}.xyz",
                    masses=masses,
                    box_angstrom=box.side_angstrom,
                    n_beads=32,
                    beads_per_batch=chunk,
                    n_equil=5,
                    n_steps=n_steps,
                    cv_every=10,
                    checkpoint_every=n_steps,
                    k_vir_all=False,
                    restraints_toml=_basin_restraints(hap, hap.closed_basin),
                )

    for key, mol in MOLECULES.items():
        for idx, target in enumerate(mol.umbrella_targets):
            umbrella = {
                "xyz_rel": START_REL / key / f"w{idx:02d}.xyz",
                "stride": 20,
                "restraints_toml": _restraints_toml(
                    mol, _fmt_restraint(mol.primary_cv, target, mol.umbrella_k)
                ),
            }
            emit(
                "tier0a_umbrella_p1",
                f"{key}_w{idx:02d}",
                mol,
                title=f"Tier 0a P=1 umbrella: {mol.label} w{idx:02d} target={target}",
                n_beads=1,
                n_equil=10_000,  # 5 ps
                n_steps=90_000,  # 45 ps
                checkpoint_every=15_000,
                k_vir_all=False,
                **umbrella,
            )
            emit(
                "tier0b_umbrella_p32",
                f"{key}_w{idx:02d}",
                mol,
                title=f"Tier 0b P=32 umbrella: {mol.label} w{idx:02d} target={target}",
                n_beads=32,
                n_equil=6_000,  # 3 ps
                n_steps=24_000,  # 12 ps
                checkpoint_every=6_000,
                **umbrella,
            )

        for basin in (mol.closed_basin, mol.open_basin):
            common = {
                "xyz_rel": START_REL / key / f"{basin.name}.xyz",
                "restraints_toml": _basin_restraints(mol, basin),
                "n_equil": 10_000,  # 5 ps
            }
            for tag, lam in LOBATTO_RUN_NODES:
                emit(
                    "tier0a_massti_p32",
                    f"{key}_{basin.name}_{tag}",
                    mol,
                    title=(
                        f"Tier 0a mass-TI (all solute atoms): {mol.label} {basin.name} "
                        f"{tag} (lambda={lam:.6f}), P=32"
                    ),
                    masses=mol.masses_amu(lam),
                    n_beads=32,
                    n_steps=40_000,  # 20 ps
                    # lambda = 1 frames are re-evaluated in float64 as a spot check.
                    trajectory_every=2000 if tag == "l4" else None,
                    **common,
                )
                if mol is hap:
                    emit(
                        "tier0b_checks",
                        f"hap_p16_{basin.name}_{tag}",
                        mol,
                        title=f"Tier 0b P=16 check: hap {basin.name} {tag} (lambda={lam:.6f})",
                        masses=mol.masses_amu(lam),
                        n_beads=16,
                        n_steps=40_000,
                        **common,
                    )
            for tag, lam in HD_RUN_NODES:
                emit(
                    "tier0a_isotope_p32",
                    f"{key}_{basin.name}_{tag}",
                    mol,
                    title=(
                        f"Tier 0a D -> H path (exchangeable H): {mol.label} {basin.name} "
                        f"{tag} (lambda={lam:.6f}), P=32"
                    ),
                    masses=mol.masses_amu(lam, mol.exchangeable_h),
                    n_beads=32,
                    n_steps=20_000,  # 10 ps
                    **common,
                )

    ala = MOLECULES["ala"]
    for name in ALA_OPEN_SEEDS:
        emit(
            "tier0a_seeds_p1",
            f"ala_open_{name}",
            ala,
            title=f"Tier 0a P=1 open-basin run of {ala.label} started from {name}",
            xyz_rel=START_REL / "ala" / f"open_{name}.xyz",
            n_beads=1,
            n_equil=10_000,
            n_steps=400_000,  # 200 ps
            checkpoint_every=50_000,
            k_vir_all=False,
            restraints_toml=_basin_restraints(ala, ala.open_basin),
        )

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
