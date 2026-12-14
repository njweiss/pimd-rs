"""Stateless batched AIMNet2 factory for crates/pimd-socket/scripts/ase_client.py (SPEC K-9).

Usage:
    pixi run -e ml .venv-aimnet2/bin/python crates/pimd-socket/scripts/ase_client.py \
        --config CONFIG.toml --address unix:/path --batch \
        --factory studies/chameleonic-imhb-nqe/aimnet2_factory.py:make_batch

Environment variables:
    AIMNET2_MODEL   model name or path (default: "aimnet2", wB97M-D3 neutral)
    AIMNET2_DEVICE  "cuda" or "cpu" (default: "cuda" if available else "cpu")
"""

from __future__ import annotations

import os

import numpy as np


def _load_aimnet2_calculator(model_name: str, device: str):
    """Loads AIMNet2 from either the modern `aimnet` package or legacy `aimnet2calc`."""
    try:
        from aimnet.calculators import AIMNet2Calculator

        return AIMNet2Calculator(model_name, device=device)
    except ImportError:
        from aimnet2calc import AIMNet2Calculator  # type: ignore[import-not-found]

        return AIMNet2Calculator(model_name)


def _to_f64_numpy(val) -> np.ndarray:
    """Converts a CPU/CUDA torch.Tensor or array-like to a host float64 numpy array."""
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=np.float64)


def make_batch():
    """Returns a stateless batch callable fn(list[ase.Atoms]) -> (energies_eV [b], forces [b,N,3]).

    Uses AIMNet2's native batched evaluation over all b beads in one GPU forward/backward
    pass for gas-phase systems (all beads share species and zero charge), and falls back to
    per-bead evaluation for periodic boxes where AIMNet2's neighbor list takes one cell.
    """
    import torch

    torch.set_num_threads(1)
    model_name = os.environ.get("AIMNET2_MODEL", "aimnet2")
    default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = os.environ.get("AIMNET2_DEVICE", default_dev)
    calc = _load_aimnet2_calculator(model_name, device)
    run_eval = calc.eval if hasattr(calc, "eval") else calc

    def evaluate_batch(atoms_list):
        b = len(atoms_list)
        if b == 0:
            raise ValueError("aimnet2_factory: empty batch")
        n = len(atoms_list[0])
        periodic = bool(np.any(atoms_list[0].pbc))

        if not periodic:
            coords = np.stack([a.get_positions() for a in atoms_list], axis=0).astype(np.float64)
            numbers = np.broadcast_to(
                atoms_list[0].get_atomic_numbers()[None, :], (b, n)
            ).copy()
            data = {
                "coord": coords,
                "numbers": numbers,
                "charge": np.zeros(b, dtype=np.float64),
            }
            out = run_eval(data, forces=True)
            energies = _to_f64_numpy(out["energy"]).reshape(b)
            forces = _to_f64_numpy(out["forces"]).reshape(b, n, 3)
            return energies, forces

        # Periodic boxes: evaluate each bead with its orthorhombic cell, stateless.
        energies = np.empty(b, dtype=np.float64)
        forces = np.empty((b, n, 3), dtype=np.float64)
        for m, atoms in enumerate(atoms_list):
            data = {
                "coord": atoms.get_positions().astype(np.float64),
                "numbers": atoms.get_atomic_numbers().copy(),
                "charge": 0.0,
                "cell": np.asarray(atoms.cell.array, dtype=np.float64),
            }
            out = run_eval(data, forces=True)
            energies[m] = float(_to_f64_numpy(out["energy"]).reshape(-1)[0])
            forces[m] = _to_f64_numpy(out["forces"]).reshape(n, 3)
        return energies, forces

    return evaluate_batch
