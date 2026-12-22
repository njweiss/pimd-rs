#!/usr/bin/env python3
"""Generate starting .xyz geometries for all Tier 0 basins and umbrella windows.

Usage:
    # Analytical seed geometries only (fast, no MLIP needed):
    python studies/chameleonic-imhb-nqe/build_geometries.py --no-relax

    # Relax closed/open minima with MACE-OFF24 medium (recommended on 4060 box before Tier 0):
    pixi run -e ml python studies/chameleonic-imhb-nqe/build_geometries.py \
        --mace ff_models/mace_off24/MACE-OFF24_medium.model --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from molecules import (
    ALA_OPEN_SEEDS,
    MOLECULES,
    build_ala,
    build_conformer,
    measure_cv,
    write_xyz,
)

OUT_START = STUDY_DIR / "out" / "start"


def _relax_with_mace(symbols, pos, calc, fmax=0.02, steps=120):
    from ase import Atoms
    from ase.optimize import BFGS

    atoms = Atoms(symbols=list(symbols), positions=pos.copy(), pbc=False)
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms.get_positions().copy()


def _make_mace_calc(model_path: str, device: str):
    from mace.calculators import MACECalculator

    return MACECalculator(model_paths=model_path, device=device, default_dtype="float64")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mace", help="path to MACE .model file for BFGS relaxation of basins")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--no-relax", action="store_true", help="write analytical seeds without BFGS")
    ap.add_argument("--out", type=Path, default=OUT_START, help="output directory for .xyz files")
    args = ap.parse_args()

    if not args.no_relax and not args.mace:
        ap.error("pass either --mace MODEL or --no-relax")

    calc = None if args.no_relax else _make_mace_calc(args.mace, args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    for key, mol in MOLECULES.items():
        mol_dir = args.out / key
        mol_dir.mkdir(parents=True, exist_ok=True)

        # Basin starting geometries (closed and open).
        basin_seeds = {
            "closed": mol.umbrella_targets[0] if mol.primary_cv.kind == "dihedral" else 2.0,
            "open": mol.umbrella_targets[-1] if mol.primary_cv.kind == "dihedral" else 4.5,
        }
        for bname, seed_target in basin_seeds.items():
            pos = build_conformer(key, seed_target)
            if calc is not None:
                pos = _relax_with_mace(mol.symbols, pos, calc)
            cv_val = measure_cv(pos, mol.primary_cv)
            mons = ", ".join(f"{m.name}={measure_cv(pos, m):.2f}" for m in mol.monitors)
            comment = f"{mol.label} {bname} {mol.primary_cv.name}={cv_val:.3f} {mons}"
            write_xyz(mol_dir / f"{bname}.xyz", mol.symbols, pos, comment)
            print(f"[basin] {key}/{bname}.xyz: {comment}")

        if key == "ala":
            for name, (phi, psi) in ALA_OPEN_SEEDS.items():
                comment = f"{mol.label} open seed {name} phi={phi} psi={psi}"
                write_xyz(mol_dir / f"open_{name}.xyz", mol.symbols, build_ala(phi, psi), comment)

        # Per-window starting geometries (analytical scan along CV; pimd-rs equilibrates each).
        for idx, target in enumerate(mol.umbrella_targets):
            pos = build_conformer(key, target)
            cv_val = measure_cv(pos, mol.primary_cv)
            comment = f"{mol.label} w{idx:02d} target={target} init_{mol.primary_cv.name}={cv_val:.3f}"
            write_xyz(mol_dir / f"w{idx:02d}.xyz", mol.symbols, pos, comment)
        print(f"[windows] {key}: wrote {len(mol.umbrella_targets)} umbrella seeds in {mol_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
