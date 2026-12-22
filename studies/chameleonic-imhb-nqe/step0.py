#!/usr/bin/env python3
"""Step 0 of docs/experiments/chameleonic-imhb-nqe.md: harmonic NQE check and relaxed scans.

For each molecule: relax the closed and open minima, scan the primary CV (and the acetyl rotation
of 2-hydroxyacetophenone with O-H open), find the saddle point from the top of the scan, and take
harmonic frequencies. The harmonic NQE is kT sum ln[2 sinh(u/2) / u], u = h nu / kT, over the real
modes, so the imaginary mode of the saddle point is left out.

    pixi run -e ml python studies/chameleonic-imhb-nqe/step0.py run --tag mace24 \\
        --backend mace:ff_models/mace_off24/MACE-OFF24_medium.model
    pixi run -e ml .venv-aimnet2/bin/python studies/chameleonic-imhb-nqe/step0.py run \\
        --tag aimnet2 --backend aimnet2
    pixi run -e dft python studies/chameleonic-imhb-nqe/step0.py run --tag wb97m \\
        --backend psi4:wb97m-d3bj/def2-tzvp --seed-from mace24
    pixi run -e dft python studies/chameleonic-imhb-nqe/step0.py compare \\
        --reference wb97m mace24 mace23s aimnet2

`--seed-from` starts from the structures and saddle Hessian of another tag and replaces the scans
by single points on its geometries. Psi4 gradients are cached under out/step0/<tag>/cache, so an
interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from molecules import (
    ELEMENT_MASSES,
    MASS_D,
    MOLECULES,
    CvSpec,
    MoleculeSpec,
    build_conformer,
    measure_cv,
)

OUT = STUDY_DIR / "out" / "step0"
# SPEC U-2 constants (CODATA 2018).
HARTREE_IN_EV = 27.211386245988
BOHR_IN_ANGSTROM = 0.529177210903
KCAL_PER_EV = 627.5094740631 / HARTREE_IN_EV
KT_KCAL = 3.1668115634556e-6 * 627.5094740631 * 300.0
KT_CM1 = 3.1668115634556e-6 * 219474.6313632 * 300.0
# sqrt(eV / (angstrom^2 amu)) as a wavenumber.
CM1_PER_SQRT = math.sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27) / (2.0 * math.pi * 2.99792458e10)
GATE_KCAL = 0.15

# Energies (eV) [b] and gradients (eV/angstrom) [b, N, 3] of positions [b, N, 3].
Evaluator = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def make_evaluator(backend: str, symbols: tuple[str, ...], cache: Path, threads: int) -> Evaluator:
    kind, _, spec = backend.partition(":")
    if kind == "mace":
        import torch
        from ase import Atoms
        from mace.calculators import MACECalculator

        device = "cuda" if torch.cuda.is_available() else "cpu"
        calc = MACECalculator(model_paths=spec, device=device, default_dtype="float64")

        def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            e, g = [], []
            for x in q:
                atoms = Atoms(list(symbols), positions=x)
                atoms.calc = calc
                e.append(atoms.get_potential_energy())
                g.append(-atoms.get_forces())
            return np.array(e), np.array(g)

        return evaluate
    if kind == "aimnet2":
        from ase import Atoms

        from aimnet2_factory import make_batch

        batch = make_batch()

        def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            e, f = batch([Atoms(list(symbols), positions=x) for x in q])
            return e, -f

        return evaluate
    if kind == "psi4":
        import psi4

        cache.mkdir(parents=True, exist_ok=True)
        os.chdir(cache)  # Psi4 writes timer.dat to the working directory.
        psi4.core.set_output_file(str(cache / "psi4.out"), False)
        psi4.set_num_threads(threads)
        psi4.set_memory("8 GB")
        psi4.set_options({"e_convergence": 1e-9, "d_convergence": 1e-8})

        def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            e, g = [], []
            for x in q:
                text = spec + "".join(symbols) + np.array2string(np.round(x, 8), threshold=10**6)
                path = cache / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.npz"
                if not path.is_file():
                    rows = [f"{s} {a:.10f} {b:.10f} {c:.10f}" for s, (a, b, c) in zip(symbols, x)]
                    mol = psi4.geometry(
                        "\n".join(["0 1", *rows, "units angstrom", "symmetry c1", "no_com", "no_reorient"])
                    )
                    grad, wfn = psi4.gradient(spec, molecule=mol, return_wfn=True)
                    np.savez(path, e=wfn.energy(), g=np.asarray(grad))
                    psi4.core.clean()
                with np.load(path) as d:
                    e.append(float(d["e"]) * HARTREE_IN_EV)
                    g.append(d["g"] * HARTREE_IN_EV / BOHR_IN_ANGSTROM)
            return np.array(e), np.array(g)

        return evaluate
    raise SystemExit(f"unknown backend {backend!r}")


def internal_basis(x: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    """Orthonormal basis [3N, 3N-6] orthogonal to translations and rotations."""
    w = np.sqrt(masses) if masses is not None else np.ones(len(x))
    centred = x - np.average(x, axis=0, weights=w * w)
    rigid = [np.outer(w, axis).ravel() for axis in np.eye(3)]
    rigid += [(w[:, None] * np.cross(axis, centred)).ravel() for axis in np.eye(3)]
    u, _, _ = np.linalg.svd(np.array(rigid).T, full_matrices=True)
    return u[:, 6:]


def hessian(evaluate: Evaluator, x: np.ndarray, delta: float) -> np.ndarray:
    """Symmetrised central-difference Hessian (eV/angstrom^2)."""
    n = x.size
    h = np.empty((n, n))
    for i in range(n):
        step = np.zeros(n)
        step[i] = delta
        _, g = evaluate(np.array([x + step.reshape(x.shape), x - step.reshape(x.shape)]))
        h[i] = (g[0] - g[1]).ravel() / (2.0 * delta)
    return 0.5 * (h + h.T)


def optimise(
    evaluate: Evaluator,
    x: np.ndarray,
    h: np.ndarray | None = None,
    saddle: bool = False,
    fmax: float = 0.003,
    max_steps: int = 400,
) -> tuple[np.ndarray, float]:
    """Quasi-Newton search for a minimum, or for a first-order saddle along the softest mode."""
    x = x.copy()
    h = 70.0 * np.eye(x.size) if h is None else h.copy()
    (e,), (g,) = evaluate(x[None])
    for _ in range(max_steps):
        if np.linalg.norm(g, axis=1).max() < fmax:
            return x, float(e)
        basis = internal_basis(x)
        w, v = np.linalg.eigh(basis.T @ h @ basis)
        scale = np.maximum(np.abs(w), 0.5)
        if saddle:
            scale[0] *= -1.0
        step = -(basis @ (v @ ((v.T @ (basis.T @ g.ravel())) / scale))).reshape(x.shape)
        step *= min(1.0, 0.1 / np.linalg.norm(step, axis=1).max())
        (e_new,), (g_new,) = evaluate((x + step)[None])
        s, y = step.ravel(), (g_new - g).ravel()
        if saddle:
            r = y - h @ s
            sr, ss, rr = s @ r, s @ s, r @ r
            phi = sr * sr / (ss * rr) if rr > 0.0 else 0.0
            if abs(sr) > 1e-12:
                h += phi * np.outer(r, r) / sr
            h += (1.0 - phi) * (
                (np.outer(r, s) + np.outer(s, r)) / ss - sr * np.outer(s, s) / ss**2
            )
        elif s @ y > 1e-10:
            hs = h @ s
            h += np.outer(y, y) / (s @ y) - np.outer(hs, hs) / (s @ hs)
        x, e, g = x + step, e_new, g_new
    raise RuntimeError(f"no convergence: max force {np.linalg.norm(g, axis=1).max():.4f} eV/A")


def restrained(evaluate: Evaluator, terms: list[tuple[CvSpec, float]]) -> Evaluator:
    """Adds stiff harmonic restraints (20 eV/rad^2 or 40 eV/angstrom^2) at the given CV targets."""

    def wrapped(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e, g = (a.copy() for a in evaluate(q))
        for b, x in enumerate(q):
            for cv, target in terms:
                periodic = cv.kind == "dihedral"

                def excess(y: np.ndarray, cv=cv, target=target, periodic=periodic) -> float:
                    d = measure_cv(y, cv) - target
                    return math.radians((d + 180.0) % 360.0 - 180.0) if periodic else d

                k, d0 = (20.0 if periodic else 40.0), excess(x)
                e[b] += 0.5 * k * d0 * d0
                for a in set(cv.atoms):
                    for c in range(3):
                        y = x.copy()
                        y[a, c] += 1e-5
                        up = excess(y)
                        y[a, c] -= 2e-5
                        g[b, a, c] += k * d0 * (up - excess(y)) / 2e-5
        return e, g

    return wrapped


def wavenumbers(h: np.ndarray, x: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Harmonic wavenumbers (cm^-1), ascending; imaginary modes are negative."""
    m = np.repeat(np.sqrt(masses), 3)
    basis = internal_basis(x, masses)
    w = np.linalg.eigvalsh(basis.T @ (h / np.outer(m, m)) @ basis)
    return np.sign(w) * np.sqrt(np.abs(w)) * CM1_PER_SQRT


def harmonic_nqe(nu: np.ndarray) -> float:
    """Quantum minus classical harmonic free energy (kcal/mol) at 300 K over the real modes."""
    u = nu[nu > 0.0] / KT_CM1
    return KT_KCAL * float(np.sum(u / 2.0 + np.log(-np.expm1(-u)) - np.log(u)))


def stationary_point(
    evaluate: Evaluator,
    x: np.ndarray,
    delta: float,
    h: np.ndarray | None = None,
    saddle: bool = False,
    max_kicks: int = 5,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Relaxes to a point with 0 (minimum) or 1 (saddle) negative Hessian eigenvalues.

    The analytical seeds are planar, and a symmetric search stays on a symmetric saddle point, so
    each unwanted downhill mode is followed for 0.15 angstrom before relaxing again.
    """
    wanted = 1 if saddle else 0
    for _ in range(max_kicks):
        x, e = optimise(evaluate, x, h, saddle)
        h = hessian(evaluate, x, delta)
        basis = internal_basis(x)
        w, v = np.linalg.eigh(basis.T @ h @ basis)
        n_down = int(np.sum(w < 0.0))
        if n_down == wanted:
            return x, e, h
        if n_down < wanted:
            raise RuntimeError("the saddle search ended in a minimum")
        mode = (basis @ v[:, wanted]).reshape(x.shape)
        x = x + 0.15 * mode / np.linalg.norm(mode, axis=1).max()
        h = h if saddle else None
    raise RuntimeError(f"{n_down} downhill modes left after {max_kicks} relaxations")


def characterise(mol: MoleculeSpec, x: np.ndarray, e: float, h: np.ndarray) -> dict:
    protium = np.array([ELEMENT_MASSES[s] for s in mol.symbols])
    deuterated = protium.copy()
    deuterated[list(mol.exchangeable_h)] = MASS_D
    nu = wavenumbers(h, x, protium)
    nqe = harmonic_nqe(nu)
    return {
        "energy_ev": e,
        "cv": measure_cv(x, mol.primary_cv),
        "monitors": {m.name: measure_cv(x, m) for m in mol.monitors},
        "n_imaginary": int(np.sum(nu < 0.0)),
        "nqe_kcal": nqe,
        "nqe_h_minus_d_kcal": nqe - harmonic_nqe(wavenumbers(h, x, deuterated)),
        "wavenumbers_cm1": nu.round(2).tolist(),
    }


def relaxed_scan(evaluate: Evaluator, x: np.ndarray, cv: CvSpec, targets, held=()) -> np.ndarray:
    """Geometries [n, N, 3] relaxed at each target, each started from the previous one."""
    path = []
    for t in targets:
        x, _ = optimise(restrained(evaluate, [(cv, t), *held]), x, fmax=0.01)
        path.append(x)
    return np.array(path)


def run_molecule(evaluate: Evaluator, key: str, tag: str, seed: str | None, delta: float) -> None:
    mol = MOLECULES[key]
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"molecule": key, "tag": tag, "seed_from": seed, "scans": {}}
    arrays: dict[str, np.ndarray] = {}

    if seed:
        with np.load(OUT / seed / f"{key}.npz") as d:
            start = dict(d)
        paths = {k.removeprefix("scan_"): v for k, v in start.items() if k.startswith("scan_")}
    else:
        ends = (mol.umbrella_targets[0], mol.umbrella_targets[-1])
        if mol.primary_cv.kind == "distance":
            ends = (2.0, 4.5)
        start = {n: build_conformer(key, t) for n, t in zip(("closed", "open"), ends, strict=True)}
        paths = {}

    def add_state(name: str, x: np.ndarray, h: np.ndarray | None = None, saddle: bool = False):
        x, e, h = stationary_point(evaluate, x, delta, h, saddle)
        result[name] = characterise(mol, x, e, h)
        arrays.update({name: x, f"hess_{name}": h})

    for name in ("closed", "open"):
        add_state(name, start[name])

    if not seed:
        if mol.primary_cv.kind == "dihedral":
            targets = np.arange(0.0, 181.0, 15.0)
        else:
            targets = np.arange(1.8, measure_cv(arrays["open"], mol.primary_cv), 0.2)
        paths["primary"] = relaxed_scan(evaluate, arrays["closed"], mol.primary_cv, targets)
        if key == "hap":
            acetyl = next(m for m in mol.monitors if m.name == "acetyl_dihedral")
            paths["acetyl_open"] = relaxed_scan(
                evaluate,
                arrays["open"],
                acetyl,
                np.arange(0.0, 181.0, 30.0),
                held=[(mol.primary_cv, 180.0)],
            )
    if key == "hap":
        add_state("open_flipped", start.get("open_flipped", paths["acetyl_open"][-1]))

    energies = {}
    for name, path in paths.items():
        cv = mol.primary_cv
        if name == "acetyl_open":
            cv = next(m for m in mol.monitors if m.name == "acetyl_dihedral")
        energies[name], _ = evaluate(path)
        arrays[f"scan_{name}"] = path
        rel = (energies[name] - result["closed"]["energy_ev"]) * KCAL_PER_EV
        result["scans"][name] = [
            {"cv": measure_cv(x, cv), "energy_kcal": float(v)} for x, v in zip(path, rel, strict=True)
        ]

    if seed and "ts" in start:
        x0, h0 = start["ts"], start["hess_ts"]
    elif seed:
        x0 = None
    else:
        cvs = np.array([p["cv"] for p in result["scans"]["primary"]])
        lo, hi = sorted(abs(result[n]["cv"]) for n in ("closed", "open"))
        between = np.where((np.abs(cvs) > lo) & (np.abs(cvs) < hi), energies["primary"], -np.inf)
        x0 = paths["primary"][int(np.argmax(between))]
        h0 = hessian(evaluate, x0, delta)
    if x0 is not None:
        try:
            add_state("ts", x0, h0, saddle=True)
        except RuntimeError as err:
            result["ts_error"] = str(err)

    c = result["closed"]
    for name in ("open", "open_flipped", "ts"):
        if name in result:
            s = result[name]
            result[f"{name}_minus_closed"] = {
                "energy_kcal": (s["energy_ev"] - c["energy_ev"]) * KCAL_PER_EV,
                "nqe_kcal": s["nqe_kcal"] - c["nqe_kcal"],
                "nqe_h_minus_d_kcal": s["nqe_h_minus_d_kcal"] - c["nqe_h_minus_d_kcal"],
            }
    np.savez(out / f"{key}.npz", **arrays)
    (out / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name in ("open", "open_flipped", "ts"):
        if f"{name}_minus_closed" in result:
            print(f"{tag}/{key}: {name} - closed {result[f'{name}_minus_closed']}")
    if "ts_error" in result:
        print(f"{tag}/{key}: no saddle point: {result['ts_error']}")


def compare(reference: str, tags: list[str]) -> None:
    """Table of harmonic shifts and the Step 0 gate against `reference`."""
    summary: dict = {"reference": reference, "gate_kcal": GATE_KCAL, "molecules": {}}
    print("molecule tag state dE NQE H-D gate")
    for key in MOLECULES:
        rows = {
            t: json.loads((OUT / t / f"{key}.json").read_text())
            for t in (reference, *tags)
            if (OUT / t / f"{key}.json").is_file()
        }
        table: dict = {}
        for tag, r in rows.items():
            table[tag] = {}
            for state in ("open", "open_flipped", "ts"):
                shift = r.get(f"{state}_minus_closed")
                if shift is None:
                    continue
                passed = None
                ref = rows.get(reference, {}).get(f"{state}_minus_closed")
                if state != "ts" and tag != reference and ref:
                    a, b = shift["nqe_kcal"], ref["nqe_kcal"]
                    passed = abs(a - b) <= GATE_KCAL and a * b > 0.0
                table[tag][state] = {**shift, "gate_passed": passed}
                print(
                    f"{key} {tag} {state} {shift['energy_kcal']:+.2f} {shift['nqe_kcal']:+.3f} "
                    f"{shift['nqe_h_minus_d_kcal']:+.3f} {passed}"
                )
        summary["molecules"][key] = table
    path = STUDY_DIR / "results" / "step0.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def self_test() -> None:
    """HOOH-like toy with a cos(2 phi) torsion: known frequencies, saddle and barrier."""
    barrier = 0.30  # eV
    bonds = ((0, 1, 0.97, 45.0), (1, 2, 1.45, 30.0), (2, 3, 0.97, 45.0), (0, 2, 1.9, 8.0), (1, 3, 1.9, 8.0))
    torsion = CvSpec("phi", "dihedral", (0, 1, 2, 3))

    def energy(x: np.ndarray) -> float:
        e = sum(0.5 * k * (np.linalg.norm(x[a] - x[b]) - r) ** 2 for a, b, r, k in bonds)
        return e + barrier * math.sin(math.radians(measure_cv(x, torsion))) ** 2

    def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = np.empty_like(q)
        for b, x in enumerate(q):
            for i in np.ndindex(x.shape):
                y = x.copy()
                y[i] += 1e-5
                up = energy(y)
                y[i] -= 2e-5
                g[b][i] = (up - energy(y)) / 2e-5
        return np.array([energy(x) for x in q]), g

    x0 = np.array([[0.9, 0.35, 0.1], [0.0, 0.0, 0.0], [0.0, -1.45, 0.0], [0.9, -1.8, -0.1]])
    x_min, e_min = optimise(evaluate, x0)
    path = relaxed_scan(evaluate, x_min, torsion, (30.0, 60.0, 80.0))
    x_ts, e_ts = optimise(evaluate, path[-1], hessian(evaluate, path[-1], 0.005), saddle=True)
    phi = abs(measure_cv(x_ts, torsion))
    print(f"[self-test] barrier={e_ts - e_min:.5f} want={barrier} eV, phi={phi:.2f} want=90")
    assert abs(e_ts - e_min - barrier) < 1e-3
    assert abs(phi - 90.0) < 0.5

    masses = np.array([1.007825032, 15.999, 15.999, 1.007825032])
    n_min = wavenumbers(hessian(evaluate, x_min, 0.005), x_min, masses)
    n_ts = wavenumbers(hessian(evaluate, x_ts, 0.005), x_ts, masses)
    print(f"[self-test] min {n_min.round(1)}, ts {n_ts.round(1)} cm^-1")
    assert (n_min > 0.0).all()
    assert (n_ts < 0.0).sum() == 1

    pair = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [5.0, 0.0, 0.0]])
    h = np.zeros((9, 9))
    h[np.ix_([2, 5], [2, 5])] = 50.0 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    mu = 1.0 / (1.0 / 1.007825032 + 1.0 / 15.999)
    got = wavenumbers(h, pair, np.array([1.007825032, 15.999, 1e9]))[-1]
    want = math.sqrt(50.0 / mu) * CM1_PER_SQRT
    print(f"[self-test] diatomic {got:.2f} want {want:.2f} cm^-1")
    assert abs(got - want) < 0.5

    u = 17.0
    want = KT_KCAL * math.log(2.0 * math.sinh(u / 2.0) / u)
    assert abs(harmonic_nqe(np.array([-500.0, u * KT_CM1])) - want) < 1e-10
    print("ALL SELF-TESTS PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--backend", required=True, help="mace:MODEL | aimnet2 | psi4:METHOD/BASIS")
    run.add_argument("--tag", required=True, help="output name under out/step0/")
    run.add_argument("--mol", nargs="+", default=list(MOLECULES), choices=list(MOLECULES))
    run.add_argument("--seed-from", help="tag whose structures and scan geometries are reused")
    run.add_argument("--delta", type=float, default=0.005, help="Hessian displacement (angstrom)")
    run.add_argument("--threads", type=int, default=8, help="Psi4 threads")
    cmp = sub.add_parser("compare")
    cmp.add_argument("--reference", required=True)
    cmp.add_argument("tags", nargs="+")
    sub.add_parser("self-test")
    args = ap.parse_args()

    if args.command == "run":
        for key in args.mol:
            symbols = MOLECULES[key].symbols
            cache = OUT / args.tag / "cache"
            evaluate = make_evaluator(args.backend, symbols, cache, args.threads)
            run_molecule(evaluate, key, args.tag, args.seed_from, args.delta)
    elif args.command == "compare":
        compare(args.reference, args.tags)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
