#!/usr/bin/env python3
"""Self-contained analysis for studies/chameleonic-imhb-nqe (pure numpy/scipy).

Implements:
  - Multi-part restart-safe CSV loading (cv.csv, k_vir.csv, observables.csv)
  - 5-point Gauss-Lobatto mass-TI with block-averaged SEM, per-atom decomposition,
    and exact Lagrange-polynomial H -> D isotope-shift integration
  - Log-sum-exp MBAR umbrella PMF solver (periodic dihedral & scalar distance) with
    block-bootstrap error bars and adjacent-window overlap diagnostics
  - --self-test mode verifying both solvers against exact analytical benchmarks

Usage:
    python studies/chameleonic-imhb-nqe/analyse.py --self-test
    pixi run -e ref python studies/chameleonic-imhb-nqe/analyse.py --model mace24
"""

from __future__ import annotations

import argparse
import csv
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
    LAMBDA_D,
    LOBATTO_5_WEIGHTS,
    LOBATTO_RUN_NODES,
    MOLECULES,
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


def _lagrange_hd_weights(nodes: np.ndarray, lam_low: float, lam_high: float = 1.0) -> np.ndarray:
    """Exact linear quadrature weights w_j such that sum_j w_j f(nodes[j]) equals the
    integral from lam_low to lam_high of the unique polynomial through (0, 0) and
    (nodes[j], f(nodes[j])).
    """
    all_x = np.concatenate([[0.0], nodes])
    n_pos = len(nodes)
    weights = np.zeros(n_pos, dtype=np.float64)
    for j in range(n_pos):
        # Construct basis polynomial L_{j+1}(x) vanishing at 0 and all other nodes.
        others = np.delete(all_x, j + 1)
        poly = np.poly(others)
        denom = float(np.polyval(poly, nodes[j]))
        poly = poly / denom
        antideriv = np.polyint(poly)
        weights[j] = float(np.polyval(antideriv, lam_high) - np.polyval(antideriv, lam_low))
    return weights


def integrate_lobatto_massti(
    k_vir_samples_by_node: dict[str, np.ndarray],
    temperature_k: float = 300.0,
    atom_indices: list[int] | None = None,
    n_blocks: int = 10,
) -> dict[str, float]:
    """Integrates Delta G_NQE and Delta G_{H->D} (kcal/mol) from 5-point Gauss-Lobatto nodes.

    k_vir_samples_by_node maps tag ("l1".."l4") -> array of shape [n_samples, n_atoms] (Eh).
    If atom_indices is given, sums K_vir over those columns before integrating.
    """
    beta_eh = 1.0 / (K_B_HARTREE_PER_KELVIN * temperature_k)
    k_cl_eh = 1.5 / beta_eh

    nodes = np.array([lam for _, lam in LOBATTO_RUN_NODES], dtype=np.float64)
    weights_nqe = np.array(LOBATTO_5_WEIGHTS[1:], dtype=np.float64)
    weights_hd = _lagrange_hd_weights(nodes, LAMBDA_D, 1.0)

    f_means = np.zeros(len(LOBATTO_RUN_NODES), dtype=np.float64)
    f_sems = np.zeros(len(LOBATTO_RUN_NODES), dtype=np.float64)

    for idx, (tag, lam) in enumerate(LOBATTO_RUN_NODES):
        arr = np.asarray(k_vir_samples_by_node[tag], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        sel = arr if atom_indices is None else arr[:, atom_indices]
        n_sel = sel.shape[1]
        # Summed (K_vir - K_cl) in kcal/mol at each step.
        dk_kcal = (sel.sum(axis=1) - n_sel * k_cl_eh) * HARTREE_IN_KCAL_PER_MOL
        mean_dk, sem_dk = block_mean_sem(dk_kcal, n_blocks=n_blocks)
        f_means[idx] = 2.0 * mean_dk / lam
        f_sems[idx] = 2.0 * sem_dk / lam

    dg_nqe = float(np.dot(weights_nqe, f_means))
    sem_nqe = float(np.sqrt(np.dot(weights_nqe**2, f_sems**2)))
    dg_hd = float(np.dot(weights_hd, f_means))
    sem_hd = float(np.sqrt(np.dot(weights_hd**2, f_sems**2)))
    return {
        "dg_nqe_kcal": dg_nqe,
        "sem_nqe_kcal": sem_nqe,
        "dg_hd_kcal": dg_hd,
        "sem_hd_kcal": sem_hd,
    }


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


def solve_mbar_pmf(
    windows: list[dict],
    *,
    temperature_k: float = 300.0,
    periodic_deg: bool = False,
    bin_edges: np.ndarray,
    n_bootstrap: int = 200,
    n_blocks: int = 10,
    seed: int = 42,
) -> dict:
    """Solves 1D umbrella PMF via exact MBAR with block-bootstrap uncertainty.

    Each entry in `windows` has keys:
      - "samples": 1D float64 array (deg if periodic_deg else angstrom)
      - "target": float
      - "k": float (kcal/(mol*rad^2) if periodic_deg else kcal/(mol*A^2))
      - "half_width": float (default 0.0)
    """
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature_k)
    k_win = len(windows)
    all_x = np.concatenate([np.asarray(w["samples"], dtype=np.float64) for w in windows])
    n_k = np.array([len(w["samples"]) for w in windows], dtype=np.int64)

    def build_u(x_arr: np.ndarray) -> np.ndarray:
        u = np.empty((k_win, x_arr.size), dtype=np.float64)
        for i, w in enumerate(windows):
            u[i] = beta * _bias_kcal(
                x_arr, w["target"], w["k"], w.get("half_width", 0.0), periodic_deg
            )
        return u

    def pmf_from_samples(x_arr: np.ndarray, counts: np.ndarray) -> np.ndarray:
        u_kn = build_u(x_arr)
        f_k = _solve_mbar_f(u_kn, counts)
        log_n = np.log(counts.astype(np.float64))
        # Unbiased log-weights log w_n = -logsumexp_l(log N_l + f_l - u_{l,n})
        log_w = -logsumexp((log_n + f_k)[:, None] - u_kn, axis=0)
        # Histogram weighted probabilities into bin_edges.
        n_bins = len(bin_edges) - 1
        pmf = np.full(n_bins, np.nan, dtype=np.float64)
        idx = np.digitize(x_arr, bin_edges) - 1
        for b in range(n_bins):
            mask = idx == b
            if np.any(mask):
                pmf[b] = -(1.0 / beta) * float(logsumexp(log_w[mask]))
        finite = np.isfinite(pmf)
        if np.any(finite):
            pmf -= float(np.nanmin(pmf))
        return pmf

    pmf_main = pmf_from_samples(all_x, n_k)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Adjacent-window overlap diagnostic (Bhattacharyya coefficient on common histogram).
    overlaps = []
    for i in range(k_win - 1):
        h1, _ = np.histogram(windows[i]["samples"], bins=bin_edges, density=False)
        h2, _ = np.histogram(windows[i + 1]["samples"], bins=bin_edges, density=False)
        p1 = h1 / max(h1.sum(), 1)
        p2 = h2 / max(h2.sum(), 1)
        overlaps.append(float(np.sum(np.sqrt(p1 * p2))))

    # Block-bootstrap uncertainty preserving time correlations within each window.
    rng = np.random.default_rng(seed)
    boot_pmfs = []
    if n_bootstrap > 0:
        win_blocks = []
        for w in windows:
            s = np.asarray(w["samples"], dtype=np.float64)
            nb = min(n_blocks, max(1, s.size // 5))
            usable = (s.size // nb) * nb
            win_blocks.append(s[:usable].reshape(nb, -1))
        for _ in range(n_bootstrap):
            xs = []
            cs = []
            for blocks in win_blocks:
                nb = blocks.shape[0]
                pick = rng.integers(0, nb, size=nb)
                drawn = blocks[pick].reshape(-1)
                xs.append(drawn)
                cs.append(drawn.size)
            boot_pmfs.append(pmf_from_samples(np.concatenate(xs), np.array(cs, dtype=np.int64)))
        boot_arr = np.array(boot_pmfs, dtype=np.float64)
        pmf_sem = np.nanstd(boot_arr, axis=0, ddof=1)
    else:
        boot_arr = np.empty((0, len(centers)), dtype=np.float64)
        pmf_sem = np.zeros_like(pmf_main)

    return {
        "centers": centers,
        "pmf_kcal": pmf_main,
        "sem_kcal": pmf_sem,
        "boot_pmfs": boot_arr,
        "min_overlap": min(overlaps) if overlaps else 1.0,
        "overlaps": overlaps,
    }


def basin_dg_from_pmf(
    centers: np.ndarray,
    pmf_kcal: np.ndarray,
    closed_mask: np.ndarray,
    open_mask: np.ndarray,
    temperature_k: float = 300.0,
) -> float:
    """Delta G (closed -> open) in kcal/mol from 1D PMF bins."""
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature_k)
    c_vals = pmf_kcal[closed_mask & np.isfinite(pmf_kcal)]
    o_vals = pmf_kcal[open_mask & np.isfinite(pmf_kcal)]
    if c_vals.size == 0 or o_vals.size == 0:
        return float("nan")
    log_z_c = float(logsumexp(-beta * c_vals))
    log_z_o = float(logsumexp(-beta * o_vals))
    return -(1.0 / beta) * (log_z_o - log_z_c)


def _basin_masks(mol: MoleculeSpec, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mol.primary_cv.kind == "dihedral":
        closed = np.abs(centers) <= 40.0
        opened = np.abs(centers) >= 140.0
        return closed, opened
    closed = centers <= 2.5
    opened = centers >= 4.2
    return closed, opened


def analyse_model(model_name: str, out_root: Path, results_root: Path) -> dict:
    model_dir = out_root / model_name
    summary: dict = {"model": model_name, "massti": {}, "pmf_p1": {}, "pmf_p32": {}}

    # 1. Mass-TI analysis (tier0a_massti_p32)
    ti_dir = model_dir / "tier0a_massti_p32"
    if ti_dir.is_dir():
        for key, mol in MOLECULES.items():
            mol_ti: dict = {}
            basin_nodes: dict[str, dict[str, np.ndarray]] = {}
            for bname in ("closed", "open"):
                node_data: dict[str, np.ndarray] = {}
                complete = True
                for tag, _ in LOBATTO_RUN_NODES:
                    rdir = ti_dir / f"{key}_{bname}_{tag}"
                    if not (rdir / "k_vir.csv").is_file():
                        complete = False
                        break
                    _, data = load_joined_csv(rdir, "k_vir.csv")
                    # Columns: step, time_fs, k_vir_0_eh, ...
                    node_data[tag] = data[:, 2:]
                if complete:
                    basin_nodes[bname] = node_data
                    mol_ti[bname] = {
                        "all_solute_h": integrate_lobatto_massti(
                            node_data, atom_indices=list(mol.h_indices)
                        ),
                        "imhb_h": integrate_lobatto_massti(
                            node_data, atom_indices=[mol.imhb_h_index]
                        ),
                        "other_h": integrate_lobatto_massti(
                            node_data,
                            atom_indices=[i for i in mol.h_indices if i != mol.imhb_h_index],
                        ),
                        "heavy": integrate_lobatto_massti(
                            node_data,
                            atom_indices=[
                                i for i in range(mol.n_atoms) if i not in mol.h_indices
                            ],
                        ),
                    }
            if "closed" in mol_ti and "open" in mol_ti:
                diff = {}
                for grp in ("all_solute_h", "imhb_h", "other_h", "heavy"):
                    c = mol_ti["closed"][grp]
                    o = mol_ti["open"][grp]
                    diff[grp] = {
                        "ddg_nqe_kcal": o["dg_nqe_kcal"] - c["dg_nqe_kcal"],
                        "sem_nqe_kcal": math.hypot(o["sem_nqe_kcal"], c["sem_nqe_kcal"]),
                        "ddg_hd_kcal": o["dg_hd_kcal"] - c["dg_hd_kcal"],
                        "sem_hd_kcal": math.hypot(o["sem_hd_kcal"], c["sem_hd_kcal"]),
                    }
                mol_ti["open_minus_closed"] = diff
            if mol_ti:
                summary["massti"][key] = mol_ti

    # 2. Umbrella PMFs (P=1 and P=32)
    for label, subdir in (("pmf_p1", "tier0a_umbrella_p1"), ("pmf_p32", "tier0b_umbrella_p32")):
        udir = model_dir / subdir
        if not udir.is_dir():
            continue
        for key, mol in MOLECULES.items():
            windows = []
            complete = True
            for idx, target in enumerate(mol.umbrella_targets):
                rdir = udir / f"{key}_w{idx:02d}"
                if not (rdir / "cv.csv").is_file():
                    complete = False
                    break
                _, data = load_joined_csv(rdir, "cv.csv")
                # Columns: step, time_fs, u_bias_eh, cv_0, ...
                samples = data[:, 3]
                if mol.primary_cv.kind == "dihedral":
                    # Mirror symmetry phi <-> -phi maps all samples cleanly onto [0, 180].
                    samples = np.abs(samples)
                windows.append(
                    {"samples": samples, "target": target, "k": mol.umbrella_k, "half_width": 0.0}
                )
            if not complete:
                continue
            if mol.primary_cv.kind == "dihedral":
                edges = np.linspace(0.0, 180.0, 37)  # 5 deg bins
                periodic = True
            else:
                edges = np.linspace(1.6, 4.8, 33)  # 0.1 A bins
                periodic = False
            res = solve_mbar_pmf(windows, periodic_deg=periodic, bin_edges=edges)
            cmask, omask = _basin_masks(mol, res["centers"])
            dg = basin_dg_from_pmf(res["centers"], res["pmf_kcal"], cmask, omask)
            boot_dgs = [
                basin_dg_from_pmf(res["centers"], b, cmask, omask) for b in res["boot_pmfs"]
            ]
            dg_sem = float(np.nanstd(boot_dgs, ddof=1)) if boot_dgs else 0.0
            summary[label][key] = {
                "dg_closed_to_open_kcal": dg,
                "sem_kcal": dg_sem,
                "min_overlap": res["min_overlap"],
                "centers": res["centers"].tolist(),
                "pmf_kcal": [None if not math.isfinite(v) else v for v in res["pmf_kcal"]],
                "pmf_sem_kcal": [None if not math.isfinite(v) else v for v in res["sem_kcal"]],
            }

    results_root.mkdir(parents=True, exist_ok=True)
    out_json = results_root / f"tier0_{model_name}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return summary


def run_self_test() -> None:
    """Verifies Lobatto mass-TI and MBAR solvers against exact analytical benchmarks."""
    rng = np.random.default_rng(2026)

    # 1. Analytical 1D quantum harmonic oscillator mass-TI at T = 300 K, omega = 3400 cm^-1 (O-H).
    # Exact: E_vib(u) = (u/2) coth(u/2) * kT where u = beta * hbar * omega * lambda.
    # K_vir(lambda) - K_cl = (1/2) * (E_vib(u) - kT) per degree of freedom (virial theorem!).
    # Exact Delta G_NQE = kT * ln(2 sinh(u/2) / u).
    temp_k = 300.0
    beta_eh = 1.0 / (K_B_HARTREE_PER_KELVIN * temp_k)
    omega_eh = 3400.0 / 219474.6313632  # SPEC U-2 cm^-1 -> Eh
    u_full = beta_eh * omega_eh

    def exact_dg_kcal(u: float) -> float:
        # 3D isotropic harmonic oscillator of frequency omega -> 3 * kT * ln(2 sinh(u/2) / u)
        return 3.0 * (K_B_KCAL_PER_MOL_K * temp_k) * math.log(2.0 * math.sinh(0.5 * u) / u)

    want_nqe = exact_dg_kcal(u_full)
    want_hd = exact_dg_kcal(u_full) - exact_dg_kcal(u_full * LAMBDA_D)

    node_samples = {}
    for tag, lam in LOBATTO_RUN_NODES:
        u = u_full * lam
        # 3D isotropic harmonic oscillator exact K_vir = 3 * (1/2) * (u/2) * coth(u/2) / beta_eh
        k_vir_exact = 3.0 * 0.5 * (0.5 * u / math.tanh(0.5 * u)) / beta_eh
        # Add tiny zero-mean noise to test block SEM too.
        noise = rng.normal(0.0, 1e-6, size=200)
        noise -= noise.mean()
        node_samples[tag] = (k_vir_exact + noise)[:, None]

    got = integrate_lobatto_massti(node_samples, temperature_k=temp_k)
    err_nqe = abs(got["dg_nqe_kcal"] - want_nqe)
    err_hd = abs(got["dg_hd_kcal"] - want_hd)
    print(
        f"[self-test Lobatto 3400 cm^-1] NQE: got={got['dg_nqe_kcal']:.6f} want={want_nqe:.6f} "
        f"(|err|={err_nqe:.2e} kcal/mol)"
    )
    print(
        f"[self-test Lobatto H->D]       H->D: got={got['dg_hd_kcal']:.6f} want={want_hd:.6f} "
        f"(|err|={err_hd:.2e} kcal/mol)"
    )
    assert err_nqe < 5e-3, f"Lobatto NQE error too large: {err_nqe}"
    assert err_hd < 5e-3, f"Lagrange H->D error too large: {err_hd}"

    # 2. Analytical MBAR test: periodic asymmetric cosine potential
    #    V(phi) = 2.0 * (1 - cos(phi)) + 0.8 * (1 - cos(2*phi))  (kcal/mol, phi in rad)
    #    with 13 umbrella windows on [0, 180 deg] sampled by exact rejection sampling.
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temp_k)

    def v_true_deg(phi_deg: np.ndarray) -> np.ndarray:
        r = np.deg2rad(phi_deg)
        return 2.0 * (1.0 - np.cos(r)) + 0.8 * (1.0 - np.cos(2.0 * r))

    targets = [float(a) for a in range(0, 181, 15)]
    k_umb = 30.0
    windows = []
    grid_fine = np.linspace(0.0, 180.0, 3601)
    for t in targets:
        # Exact discrete sampling from exp(-beta * (V + U_bias)) on fine grid [0, 180].
        u_tot = v_true_deg(grid_fine) + _bias_kcal(grid_fine, t, k_umb, 0.0, True)
        logp = -beta * u_tot
        logp -= logsumexp(logp)
        p = np.exp(logp)
        samples = rng.choice(grid_fine, size=2500, p=p)
        windows.append({"samples": samples, "target": t, "k": k_umb, "half_width": 0.0})

    edges = np.linspace(0.0, 180.0, 37)
    res = solve_mbar_pmf(windows, temperature_k=temp_k, periodic_deg=True, bin_edges=edges, n_bootstrap=40)
    truth = v_true_deg(res["centers"])
    truth -= truth.min()
    max_err = float(np.nanmax(np.abs(res["pmf_kcal"] - truth)))
    print(
        f"[self-test MBAR periodic] max|PMF - exact| = {max_err:.4f} kcal/mol, "
        f"min_overlap = {res['min_overlap']:.3f}"
    )
    assert max_err < 0.12, f"MBAR PMF error too large: {max_err}"
    assert res["min_overlap"] > 0.3, f"window overlap too low: {res['min_overlap']}"
    print("ALL SELF-TESTS PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="verify solvers on exact benchmarks")
    ap.add_argument("--model", default="mace24", help="model subdir under out/ (mace24|mace23s|aimnet2)")
    ap.add_argument("--out-root", type=Path, default=STUDY_DIR / "out")
    ap.add_argument("--results-root", type=Path, default=STUDY_DIR / "results")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    analyse_model(args.model, args.out_root, args.results_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
