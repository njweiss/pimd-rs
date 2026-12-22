#!/usr/bin/env python3
"""Self-contained analysis for studies/chameleonic-imhb-nqe (pure numpy/scipy).

Implements:
  - Multi-part restart-safe CSV loading (cv.csv, k_vir.csv, observables.csv)
  - All-solute mass-TI (5-point Gauss-Lobatto) with per-atom decomposition, and the D -> H path
    of the exchangeable protons (3-point Gauss-Legendre)
  - Integrated autocorrelation times of K_vir
  - MBAR umbrella PMFs (folded dihedral or distance) with block-bootstrap errors, and basin free
    energies weighted by the mass-TI walls
  - --bench: ms per step of the solvated benchmark
  - --self-test: every solver against exact benchmarks

Usage:
    python studies/chameleonic-imhb-nqe/analyse.py --self-test
    pixi run -e ref python studies/chameleonic-imhb-nqe/analyse.py --model mace24
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from molecules import (
    ALA_OPEN_SEEDS,
    HD_RUN_NODES,
    HD_WEIGHTS,
    LAMBDA_D,
    LOBATTO_5_WEIGHTS,
    LOBATTO_RUN_NODES,
    MOLECULES,
    BasinSpec,
    MoleculeSpec,
)

# SPEC U-2 constants (CODATA 2018).
K_B_HARTREE_PER_KELVIN = 3.1668115634556e-6
HARTREE_IN_KCAL_PER_MOL = 627.5094740631
K_B_KCAL_PER_MOL_K = K_B_HARTREE_PER_KELVIN * HARTREE_IN_KCAL_PER_MOL


def load_joined_csv(run_dir: Path, filename: str) -> tuple[list[str], np.ndarray]:
    """Joins part0/, part1/, ..., and run_dir/<filename>, keeping latest rows on step overlap."""
    parts: list[Path] = []
    k = 0
    while (run_dir / f"part{k}").is_dir():
        p = run_dir / f"part{k}" / filename
        if p.is_file():
            parts.append(p)
        k += 1
    main_file = run_dir / filename
    if main_file.is_file():
        parts.append(main_file)
    if not parts:
        raise FileNotFoundError(f"no {filename} under {run_dir}")

    header: list[str] | None = None
    rows_by_step: dict[int, list[float]] = {}
    for p in parts:
        with open(p, encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            hdr = next(reader)
            if header is None:
                header = hdr
            elif hdr != header:
                raise ValueError(f"header mismatch in {p}: {hdr} != {header}")
            for row in reader:
                if not row:
                    continue
                vals = [float(x) for x in row]
                rows_by_step[round(vals[0])] = vals

    steps = sorted(rows_by_step)
    data = np.array([rows_by_step[s] for s in steps], dtype=np.float64)
    assert header is not None
    return header, data


def block_mean_sem(x: np.ndarray, n_blocks: int = 10) -> tuple[float, float]:
    """Mean and block-averaged standard error (n_blocks contiguous blocks)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise ValueError("empty series")
    m = min(n_blocks, x.size)
    if m < 2:
        return float(x.mean()), 0.0
    usable = (x.size // m) * m
    blocks = x[:usable].reshape(m, -1).mean(axis=1)
    return float(x.mean()), float(blocks.std(ddof=1) / math.sqrt(m))


def autocorr_time(x: np.ndarray) -> float:
    """Integrated autocorrelation time in samples (1 = uncorrelated), window m >= 5 tau."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(f * np.conj(f), 2 * n)[:n]
    if c[0] <= 0.0:
        return 1.0
    taus = 2.0 * np.cumsum(c / c[0]) - 1.0
    settled = np.arange(n) >= 5.0 * taus
    return float(max(1.0, taus[np.argmax(settled)] if settled.any() else taus[-1]))


def integrate_massti(
    k_vir_by_node: dict[str, np.ndarray],
    run_nodes: tuple[tuple[str, float], ...],
    weights: tuple[float, ...],
    atom_indices: list[int] | None = None,
    temperature_k: float = 300.0,
    n_blocks: int = 10,
) -> dict[str, float]:
    """Integrates f(lambda) = 2 <K_vir - K_cl> / lambda (kcal/mol) over the simulated nodes.

    k_vir_by_node maps tag -> [n_samples, n_atoms] (Eh); the sum runs over `atom_indices`, which
    must be atoms whose masses the path scales.
    """
    k_cl_eh = 1.5 * K_B_HARTREE_PER_KELVIN * temperature_k
    total, var = 0.0, 0.0
    for (tag, lam), w in zip(run_nodes, weights, strict=True):
        arr = np.asarray(k_vir_by_node[tag], dtype=np.float64)
        sel = arr if atom_indices is None else arr[:, atom_indices]
        dk = (sel.sum(axis=1) - sel.shape[1] * k_cl_eh) * HARTREE_IN_KCAL_PER_MOL
        mean, sem = block_mean_sem(dk, n_blocks=n_blocks)
        total += w * 2.0 * mean / lam
        var += (w * 2.0 * sem / lam) ** 2
    return {"dg_kcal": total, "sem_kcal": math.sqrt(var)}


def _bias_kcal(
    samples: np.ndarray,
    target: float,
    k_val: float,
    half_width: float,
    periodic_deg: bool,
) -> np.ndarray:
    """Evaluates R-2 restraint energy (kcal/mol) for samples in deg (periodic) or A (scalar)."""
    if periodic_deg:
        delta_deg = (samples - target + 180.0) % 360.0 - 180.0
        excess = np.maximum(0.0, np.abs(delta_deg) - half_width)
        excess_rad = np.deg2rad(excess)
        return 0.5 * k_val * excess_rad * excess_rad
    excess = np.maximum(0.0, np.abs(samples - target) - half_width)
    return 0.5 * k_val * excess * excess


def _solve_mbar_f(u_kn: np.ndarray, n_k: np.ndarray, tol: float = 1e-11) -> np.ndarray:
    """Convex MBAR free energies f_k (dimensionless, f_0 = 0) via L-BFGS-B.

    u_kn: shape [K, N_tot] reduced bias potentials beta * U_k(x_n).
    n_k:  shape [K] sample counts per window.
    """
    n_f = n_k.astype(np.float64)
    log_n = np.log(n_f)
    n_tot = float(n_f.sum())

    def obj_and_grad(f: np.ndarray) -> tuple[float, np.ndarray]:
        shifted = (log_n + f)[:, None] - u_kn
        log_denom = logsumexp(shifted, axis=0)
        val = (float(np.sum(log_denom)) - float(np.dot(n_f, f))) / n_tot
        log_p = shifted - log_denom[None, :]
        grad = (np.exp(logsumexp(log_p, axis=1)) - n_f) / n_tot
        return val, grad

    res = minimize(
        obj_and_grad,
        np.zeros(len(n_k), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": tol, "ftol": 0.0, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"MBAR L-BFGS-B did not converge: {res.message}")
    f = res.x - res.x[0]
    return f


def _folded_bias_kcal(x: np.ndarray, target: float, k_val: float, beta: float) -> np.ndarray:
    """Effective bias on |phi| when V(phi) = V(-phi) but the window bias is not symmetric:
    exp(-beta U_eff(|phi|)) = exp(-beta U(phi)) + exp(-beta U(-phi)).
    """
    u_pos = _bias_kcal(x, target, k_val, 0.0, True)
    u_neg = _bias_kcal(-x, target, k_val, 0.0, True)
    return -np.logaddexp(-beta * u_pos, -beta * u_neg) / beta


def solve_mbar_pmf(
    windows: list[dict],
    *,
    basins: tuple[BasinSpec, BasinSpec],
    dihedral: bool,
    bin_edges: np.ndarray,
    temperature_k: float = 300.0,
    n_bootstrap: int = 200,
    n_blocks: int = 10,
    seed: int = 42,
) -> dict:
    """1D umbrella PMF and closed -> open free energy by MBAR, with block-bootstrap errors.

    Each window has "samples" (deg or angstrom), "target" and "k" (kcal/mol per rad^2 or A^2).
    Dihedral samples are folded onto [0, 180]. `basins` are the (closed, open) mass-TI walls:
    dG = -kT ln(<exp(-beta U_open)> / <exp(-beta U_closed)>) over the unbiased ensemble.
    """
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature_k)
    series = [np.asarray(w["samples"], dtype=np.float64) for w in windows]
    if dihedral:
        series = [np.abs(s) for s in series]

    def solve(x: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, float]:
        u_kn = np.array(
            [
                beta * _folded_bias_kcal(x, w["target"], w["k"], beta)
                if dihedral
                else beta * _bias_kcal(x, w["target"], w["k"], 0.0, False)
                for w in windows
            ]
        )
        f_k = _solve_mbar_f(u_kn, counts)
        log_w = -logsumexp((np.log(counts.astype(np.float64)) + f_k)[:, None] - u_kn, axis=0)
        pmf = np.full(len(bin_edges) - 1, np.nan)
        idx = np.digitize(x, bin_edges) - 1
        for b in range(pmf.size):
            mask = idx == b
            if np.any(mask):
                pmf[b] = -float(logsumexp(log_w[mask])) / beta
        pmf -= np.nanmin(pmf)
        log_z = [
            float(logsumexp(log_w - beta * _bias_kcal(x, b.target, b.k, b.half_width, dihedral)))
            for b in basins
        ]
        return pmf, -(log_z[1] - log_z[0]) / beta

    pmf_main, dg_main = solve(np.concatenate(series), np.array([s.size for s in series]))

    hists = [np.histogram(s, bins=bin_edges)[0] / max(s.size, 1) for s in series]
    overlaps = [float(np.sum(np.sqrt(a * b))) for a, b in itertools.pairwise(hists)]

    rng = np.random.default_rng(seed)
    blocks = []
    for s in series:
        nb = min(n_blocks, max(1, s.size // 5))
        blocks.append(s[: (s.size // nb) * nb].reshape(nb, -1))
    boots = []
    for _ in range(n_bootstrap):
        drawn = [b[rng.integers(0, len(b), size=len(b))].reshape(-1) for b in blocks]
        boots.append(solve(np.concatenate(drawn), np.array([d.size for d in drawn])))
    if len(boots) > 1:
        pmf_sem = np.nanstd([b[0] for b in boots], axis=0, ddof=1)
        dg_sem = float(np.std([b[1] for b in boots], ddof=1))
    else:
        pmf_sem, dg_sem = np.zeros_like(pmf_main), 0.0

    return {
        "centers": 0.5 * (bin_edges[:-1] + bin_edges[1:]),
        "pmf_kcal": pmf_main,
        "pmf_sem_kcal": pmf_sem,
        "dg_kcal": dg_main,
        "dg_sem_kcal": dg_sem,
        "min_overlap": min(overlaps) if overlaps else 1.0,
    }


def _load_nodes(set_dir: Path, stem: str, nodes) -> dict[str, np.ndarray] | None:
    """tag -> [n_samples, n_atoms] K_vir (Eh), or None unless every node has data."""
    if not all((set_dir / f"{stem}_{tag}" / "k_vir.csv").is_file() for tag, _ in nodes):
        return None
    return {
        tag: load_joined_csv(set_dir / f"{stem}_{tag}", "k_vir.csv")[1][:, 2:] for tag, _ in nodes
    }


def _open_minus_closed(o: dict[str, float], c: dict[str, float]) -> dict[str, float]:
    return {
        "ddg_kcal": o["dg_kcal"] - c["dg_kcal"],
        "sem_kcal": math.hypot(o["sem_kcal"], c["sem_kcal"]),
    }


def analyse_massti(set_dir: Path, prefix: str, mol: MoleculeSpec) -> dict | None:
    """Closed -> open NQE shift of an all-solute mass-TI set, split by atom group."""
    data = {b: _load_nodes(set_dir, f"{prefix}_{b}", LOBATTO_RUN_NODES) for b in ("closed", "open")}
    if data["closed"] is None or data["open"] is None:
        return None
    heavy = [i for i in range(mol.n_atoms) if i not in mol.h_indices]
    groups = {
        "all_solute": None,
        "imhb_h": [mol.imhb_h_index],
        "other_h": [i for i in mol.h_indices if i != mol.imhb_h_index],
        "heavy": heavy,
    }
    out: dict = {}
    for name, atoms in groups.items():
        c, o = (
            integrate_massti(data[b], LOBATTO_RUN_NODES, LOBATTO_5_WEIGHTS[1:], atoms)
            for b in ("closed", "open")
        )
        out[name] = _open_minus_closed(o, c)
    out["k_vir_autocorr_samples"] = {
        f"{b}_{tag}": autocorr_time(arr.sum(axis=1)) for b in data for tag, arr in data[b].items()
    }
    return out


def analyse_isotope(set_dir: Path, key: str, mol: MoleculeSpec) -> dict | None:
    """dG(H) - dG(D) of closed -> open for the exchangeable protons."""
    data = [_load_nodes(set_dir, f"{key}_{b}", HD_RUN_NODES) for b in ("closed", "open")]
    if any(d is None for d in data):
        return None
    c, o = (integrate_massti(d, HD_RUN_NODES, HD_WEIGHTS, list(mol.exchangeable_h)) for d in data)
    return _open_minus_closed(o, c)


def analyse_umbrella(set_dir: Path, key: str, mol: MoleculeSpec) -> dict | None:
    dirs = [set_dir / f"{key}_w{i:02d}" for i in range(len(mol.umbrella_targets))]
    if not all((d / "cv.csv").is_file() for d in dirs):
        return None
    # cv.csv columns: step, time_fs, u_bias_eh, cv_0 (primary), ...
    windows = [
        {"samples": load_joined_csv(d, "cv.csv")[1][:, 3], "target": t, "k": mol.umbrella_k}
        for d, t in zip(dirs, mol.umbrella_targets, strict=True)
    ]
    dihedral = mol.primary_cv.kind == "dihedral"
    edges = np.linspace(0.0, 180.0, 37) if dihedral else np.linspace(1.6, 6.0, 45)
    res = solve_mbar_pmf(
        windows, basins=(mol.closed_basin, mol.open_basin), dihedral=dihedral, bin_edges=edges
    )
    return {
        k: [None if not math.isfinite(x) else float(x) for x in v]
        if isinstance(v, np.ndarray)
        else v
        for k, v in res.items()
    }


def analyse_ala_seeds(set_dir: Path) -> dict | None:
    """Fraction of open-basin time with psi in [-120, 60) deg, per starting conformer."""
    out = {}
    for seed in ALA_OPEN_SEEDS:
        d = set_dir / f"ala_open_{seed}"
        if not (d / "cv.csv").is_file():
            return None
        header, data = load_joined_csv(d, "cv.csv")
        psi = data[:, len(header) - 1]
        mean, sem = block_mean_sem(((psi >= -120.0) & (psi < 60.0)).astype(np.float64))
        out[seed] = {"alpha_fraction": mean, "sem": sem}
    return out


def analyse_model(model_name: str, out_root: Path, results_root: Path) -> dict:
    root = out_root / model_name
    summary: dict = {"model": model_name}
    for key, mol in MOLECULES.items():
        entry = {
            "massti": analyse_massti(root / "tier0a_massti_p32", key, mol),
            "isotope_h_minus_d": analyse_isotope(root / "tier0a_isotope_p32", key, mol),
            "pmf_p1": analyse_umbrella(root / "tier0a_umbrella_p1", key, mol),
            "pmf_p32": analyse_umbrella(root / "tier0b_umbrella_p32", key, mol),
        }
        if key == "hap":
            entry["massti_p16"] = analyse_massti(root / "tier0b_checks", "hap_p16", mol)
        if key == "ala":
            entry["open_seed_check"] = analyse_ala_seeds(root / "tier0a_seeds_p1")
        ti, p1, p32 = entry["massti"], entry["pmf_p1"], entry["pmf_p32"]
        if ti and p1 and p32:
            ddg = p32["dg_kcal"] - p1["dg_kcal"]
            sem = math.hypot(p32["dg_sem_kcal"], p1["dg_sem_kcal"])
            diff = ddg - ti["all_solute"]["ddg_kcal"]
            sigma = math.hypot(sem, ti["all_solute"]["sem_kcal"])
            entry["pmf_vs_massti"] = {
                "pmf_ddg_kcal": ddg,
                "pmf_sem_kcal": sem,
                "difference_kcal": diff,
                "difference_sem_kcal": sigma,
                "within_2_sigma": abs(diff) <= 2.0 * sigma,
            }
        summary[key] = {k: v for k, v in entry.items() if v is not None}

    results_root.mkdir(parents=True, exist_ok=True)
    out_json = results_root / f"tier0_{model_name}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return summary


def analyse_bench(model_name: str, out_root: Path) -> None:
    """ms per step from the wall-time difference of the long and short benchmark runs."""
    root = out_root / model_name / "bench_solvated"
    print("box chunk ms_per_step")
    for long_dir in sorted(root.glob("*_long")):
        name = long_dir.name.removesuffix("_long")
        walls = []
        for d in (root / f"{name}_short", long_dir):
            lines = (d / "wall.txt").read_text().splitlines() if (d / "wall.txt").is_file() else []
            fields = lines[0].split() if len(lines) == 1 else []
            walls.append((float(fields[1]), int(fields[3])) if fields else None)
        box, chunk = name.rsplit("_c", 1)
        if None in walls:
            print(f"{box} {chunk} failed")
            continue
        (w0, n0), (w1, n1) = walls
        print(f"{box} {chunk} {1000.0 * (w1 - w0) / (n1 - n0):.0f}")


def run_self_test() -> None:
    """Checks every solver against an exact result."""
    rng = np.random.default_rng(2026)
    temp_k = 300.0
    kt = K_B_KCAL_PER_MOL_K * temp_k
    beta = 1.0 / kt
    kt_eh = K_B_HARTREE_PER_KELVIN * temp_k
    u_full = 3400.0 / 219474.6313632 / kt_eh  # O-H stretch, SPEC U-2 cm^-1 -> Eh

    def exact(u: float) -> float:
        return 3.0 * kt * math.log(2.0 * math.sinh(0.5 * u) / u)

    def k_vir(lam: float) -> np.ndarray:
        u = u_full * lam
        noise = rng.normal(0.0, 1e-6, size=200)
        value = 1.5 * kt_eh * 0.5 * u / math.tanh(0.5 * u)
        return (value + noise - noise.mean())[:, None]

    for name, nodes, weights, want in (
        ("mass-TI", LOBATTO_RUN_NODES, LOBATTO_5_WEIGHTS[1:], exact(u_full)),
        ("H minus D", HD_RUN_NODES, HD_WEIGHTS, exact(u_full) - exact(u_full * LAMBDA_D)),
    ):
        got = integrate_massti({tag: k_vir(lam) for tag, lam in nodes}, nodes, weights)["dg_kcal"]
        print(f"[self-test {name}] got={got:.6f} want={want:.6f} kcal/mol")
        assert abs(got - want) < 5e-3

    rho = 0.8
    x = np.empty(200_000)
    x[0] = 0.0
    eps = rng.normal(size=x.size)
    for i in range(1, x.size):
        x[i] = rho * x[i - 1] + eps[i]
    want_tau = (1.0 + rho) / (1.0 - rho)
    got_tau = autocorr_time(x)
    print(f"[self-test autocorrelation] got={got_tau:.2f} want={want_tau:.2f} samples")
    assert abs(got_tau - want_tau) < 0.05 * want_tau

    def v_dihedral(d: np.ndarray) -> np.ndarray:
        r = np.deg2rad(d)
        return 2.0 * (1.0 - np.cos(r)) + 0.8 * (1.0 - np.cos(2.0 * r))

    def v_distance(d: np.ndarray) -> np.ndarray:
        return 1.5 * np.cos(2.0 * np.pi * (d - 2.0) / 3.0 + np.pi) + 0.4 * (d - 2.0)

    hap, ala = MOLECULES["hap"], MOLECULES["ala"]
    # The dihedral windows are sampled on the full circle, so windows near 0 and 180 deg cross them.
    for name, mol, v, grid, edges in (
        ("dihedral", hap, v_dihedral, np.linspace(-180, 180, 7201)[1:], np.linspace(0, 180, 37)),
        ("distance", ala, v_distance, np.linspace(1.0, 7.5, 6501), np.linspace(1.6, 6.0, 45)),
    ):
        dihedral = name == "dihedral"
        windows = []
        for t in mol.umbrella_targets:
            logp = -beta * (v(grid) + _bias_kcal(grid, t, mol.umbrella_k, 0.0, dihedral))
            p = np.exp(logp - logsumexp(logp))
            samples = rng.choice(grid, size=20_000, p=p)
            windows.append({"samples": samples, "target": t, "k": mol.umbrella_k})
        basins = (mol.closed_basin, mol.open_basin)
        res = solve_mbar_pmf(
            windows, basins=basins, dihedral=dihedral, bin_edges=edges, n_bootstrap=2
        )
        log_z = [
            logsumexp(-beta * (v(grid) + _bias_kcal(grid, b.target, b.k, b.half_width, dihedral)))
            for b in basins
        ]
        want = -(log_z[1] - log_z[0]) / beta
        coord = np.abs(grid) if dihedral else grid
        boltz, _ = np.histogram(coord, bins=edges, weights=np.exp(-beta * v(grid)))
        truth = -np.log(boltz) / beta
        err = float(np.max(np.abs(res["pmf_kcal"] - truth + truth.min())))
        print(
            f"[self-test MBAR {name}] dG got={res['dg_kcal']:.4f} want={want:.4f}, "
            f"max|PMF error|={err:.4f} kcal/mol, min overlap={res['min_overlap']:.2f}"
        )
        assert abs(res["dg_kcal"] - want) < 0.05
        assert err < 0.12
        assert res["min_overlap"] > 0.3
    print("ALL SELF-TESTS PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="verify solvers on exact benchmarks")
    ap.add_argument("--bench", action="store_true", help="print the solvated benchmark table")
    ap.add_argument("--model", default="mace24", help="subdirectory of out/ (mace24|mace23s|aimnet2)")
    ap.add_argument("--out-root", type=Path, default=STUDY_DIR / "out")
    ap.add_argument("--results-root", type=Path, default=STUDY_DIR / "results")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.bench:
        analyse_bench(args.model, args.out_root)
    else:
        analyse_model(args.model, args.out_root, args.results_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
