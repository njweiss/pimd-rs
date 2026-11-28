"""M11 tier 2: production centroid velocity spectra, results/tier2/spectra.png.

    pixi run -e ref python studies/m11-dynamics-failure/plot_spectra_t2.py

Rows: 300 K (P = 64) and 150 K (P = 128). Columns: bend and stretch regions. Each method's
replica-averaged spectrum (analyse.spectrum) is normalised to unit area over ω ≥ 1000 cm⁻¹.
Solid grey lines: the surface's band origins (ν2, ν1, ν3); dotted: free ring-polymer frequencies
ω_k (RPMD and TRPMD only; PA-CMD moves its internal modes to Ω).
"""

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse as A  # noqa: E402
import analyse_t2 as T  # noqa: E402

# Default categorical slots 1-4 in fixed order, with line style as secondary encoding.
METHODS = [("classical", "Classical", "#257de0", "-"), ("rpmd", "RPMD", "#f47230", "--"),
           ("trpmd", "TRPMD", "#00b894", "-."), ("pa-cmd", "PA-CMD", "#f2a600", ":")]
KT_CM = {300: 208.5, 150: 104.3}
P_OF = {300: 64, 150: 128}


def main():
    ref = T.reference()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey="row")
    for row, t in enumerate((300, 150)):
        for key, label, colour, ls in METHODS:
            dirs = sorted(glob.glob(os.path.join(HERE, f"out/tier2/prod/T{t}_{key}_r*")))
            cs = [np.genfromtxt(os.path.join(d, "correlations.csv"), delimiter=",", names=True) for d in dirs]
            i = A.spectrum(cs[0]["t_fs"] * A.FS, np.mean([c["c_vv_au"] for c in cs], 0))
            cm = A.OMEGA * A.CM
            i = i / np.trapezoid(np.clip(i, 0, None) * (cm >= 1000), cm)
            for col, (lo, hi) in enumerate(((1000, 2100), (2700, 4400))):
                s = (cm >= lo) & (cm <= hi)
                axes[row, col].plot(cm[s], i[s] * 1e3, color=colour, ls=ls, lw=1.6, label=label)
        wk = [2 * P_OF[t] * KT_CM[t] * np.sin(k * np.pi / P_OF[t]) for k in range(1, 8)]
        for col, (lo, hi) in enumerate(((1000, 2100), (2700, 4400))):
            ax = axes[row, col]
            for k in ("nu2", "nu1", "nu3"):
                if lo <= ref[k] <= hi:
                    ax.axvline(ref[k], color="#555555", lw=0.8, zorder=0)
            for w in wk:
                if lo <= w <= hi:
                    ax.axvline(w, color="#999999", lw=0.8, ls=(0, (1, 3)), zorder=0)
            ax.set_xlim(lo, hi)
            ax.grid(alpha=0.25, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"{t} K, P = {P_OF[t]}: {'bend' if col == 0 else 'stretch'}", fontsize=10, loc="left")
        axes[row, 0].set_ylabel("I(ω), normalised (×10⁻³ per cm⁻¹)")
    for ax in axes[1]:
        ax.set_xlabel("ω (cm⁻¹)")
    axes[0, 1].legend(frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Solid grey: band origins ν2, ν1, ν3 (MACE-OFF23 small, J = 0). "
             "Dotted: ring-polymer frequencies ω_k.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = os.path.join(HERE, "results/tier2/spectra.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
