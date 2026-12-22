#!/usr/bin/env python3
"""Pack the solvated benchmark boxes: 2-hydroxyacetophenone (closed) in rigid CHCl3 or water.

Molecules are placed at random, then clashes are removed by minimising a soft repulsion over
rigid-body moves. The boxes have liquid density and no clashes, which is what a timing needs; they
are not equilibrated and must not start a production run.

    pixi run -e ref python studies/chameleonic-imhb-nqe/build_boxes.py
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from molecules import ELEMENT_MASSES, MOLECULES, build_hap, write_xyz

AVOGADRO = 6.02214076e23
# Contact distances of the soft repulsion (angstrom), below liquid contact distances.
RADIUS = {"H": 0.95, "C": 1.55, "N": 1.45, "O": 1.45, "F": 1.35, "Cl": 1.65}


@dataclass(frozen=True)
class Solvent:
    symbols: tuple[str, ...]
    geometry: np.ndarray  # angstrom
    density: float  # g/cm^3 near 298 K


def _water() -> np.ndarray:
    a = math.radians(104.52 / 2.0)
    return 0.9572 * np.array(
        [[0.0, 0.0, 0.0], [math.sin(a), math.cos(a), 0.0], [-math.sin(a), math.cos(a), 0.0]]
    )


def _chloroform() -> np.ndarray:
    # C-H 1.09, C-Cl 1.76 angstrom, H-C-Cl 107.5 deg.
    t = math.radians(107.5)
    cl = [
        [1.76 * math.sin(t) * math.cos(p), 1.76 * math.sin(t) * math.sin(p), 1.76 * math.cos(t)]
        for p in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    ]
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.09], *cl])


SOLVENTS = {
    "water": Solvent(("O", "H", "H"), _water(), 0.997),
    "chcl3": Solvent(("C", "H", "Cl", "Cl", "Cl"), _chloroform(), 1.479),
}


@dataclass(frozen=True)
class BenchBox:
    name: str
    solvent: str
    n: int

    @property
    def side_angstrom(self) -> float:
        """Cube edge from the solvent density, counting the solute mass as solvent."""
        mass = sum(MOLECULES["hap"].masses_amu())
        mass += self.n * sum(ELEMENT_MASSES[s] for s in SOLVENTS[self.solvent].symbols)
        volume = mass / AVOGADRO / SOLVENTS[self.solvent].density * 1e24
        return round(volume ** (1.0 / 3.0), 6)


BENCH_BOXES = (
    BenchBox("water128", "water", 128),
    BenchBox("water180", "water", 180),
    BenchBox("chcl3_64", "chcl3", 64),
)


def _rotation(v: np.ndarray) -> np.ndarray:
    """Rotation matrices [M, 3, 3] of rotation vectors [M, 3] (rad)."""
    angle = np.linalg.norm(v, axis=1)
    axis = v / np.maximum(angle, 1e-12)[:, None]
    k = np.zeros((len(v), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k -= k.transpose(0, 2, 1)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def pack(box: BenchBox, seed: int, max_steps: int = 4000) -> tuple[list[str], np.ndarray, float]:
    """Symbols, positions (angstrom) and the largest remaining contact overlap (angstrom)."""
    rng = np.random.default_rng(seed)
    solvent, side = SOLVENTS[box.solvent], box.side_angstrom
    solute = build_hap(0.0)
    solute = solute - solute.mean(axis=0) + 0.5 * side
    n_s, n_a = len(solute), len(solvent.symbols)
    body = solvent.geometry - solvent.geometry.mean(axis=0)
    centres = rng.uniform(0.0, side, size=(box.n, 3))
    local = np.einsum("mij,aj->mai", _rotation(rng.uniform(-np.pi, np.pi, (box.n, 3))), body)

    symbols = list(MOLECULES["hap"].symbols) + list(solvent.symbols) * box.n
    radius = np.array([RADIUS[s] for s in symbols])
    contact = radius[:, None] + radius[None, :]
    molecule = np.concatenate([np.zeros(n_s, int), np.repeat(np.arange(1, box.n + 1), n_a)])
    contact[molecule[:, None] == molecule[None, :]] = 0.0

    overlap = np.inf
    for _ in range(max_steps):
        q = np.concatenate([solute, (centres[:, None] + local).reshape(-1, 3)])
        d = q[:, None] - q[None, :]
        d -= side * np.round(d / side)
        r = np.linalg.norm(d, axis=2)
        gap = np.maximum(0.0, contact - r)
        overlap = float(gap.max())
        if overlap < 0.1:
            break
        push = (gap / np.maximum(r, 1e-6))[:, :, None] * d
        force = push.sum(axis=1)[n_s:].reshape(box.n, n_a, 3)
        torque = np.cross(local, force).sum(axis=1)
        shift, turn = 0.15 * force.sum(axis=1), 0.10 * torque
        shift *= np.minimum(1.0, 0.3 / np.maximum(np.linalg.norm(shift, axis=1), 1e-12))[:, None]
        turn *= np.minimum(1.0, 0.3 / np.maximum(np.linalg.norm(turn, axis=1), 1e-12))[:, None]
        centres = centres + shift
        local = np.einsum("mij,maj->mai", _rotation(turn), local)
    centres = np.mod(centres, side)
    return symbols, np.concatenate([solute, (centres[:, None] + local).reshape(-1, 3)]), overlap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=STUDY_DIR / "out" / "start" / "boxes")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed, box in enumerate(BENCH_BOXES, start=1):
        symbols, pos, overlap = pack(box, seed)
        if overlap >= 0.1:
            raise SystemExit(f"{box.name}: contacts still overlap by {overlap:.2f} A")
        comment = f"hap + {box.n} {box.solvent}, benchmark only, L={box.side_angstrom:.6f} A"
        write_xyz(args.out / f"{box.name}.xyz", tuple(symbols), pos, comment)
        print(f"{box.name}: {len(symbols)} atoms, L = {box.side_angstrom:.3f} A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
