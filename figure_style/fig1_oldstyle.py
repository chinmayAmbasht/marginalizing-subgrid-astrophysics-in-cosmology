"""Paper Fig. 1 at z = 0, k <= 9.92, in the style of the original Neurips/Figures panels. Colours sampled from the original PDFs.
 (a) pk_suppression_cv: S(k) of the 27 CV boxes per suite, median line + 16-84% band, all native bins with k <= 9.92.
 (b) fb_contours_k1p1: 1 sigma (68%) KDE credible regions of S(k=1.11) against f_b/(Omega_b/Omega_m) of halos with
     5e12 < M < 1e14 Msun/h (the f_b of D = Omega_b/Omega_m - f_b), LH boxes with 0.2 < Omega_m < 0.4, as in the original panel.
Usage: python -m figure_style.fig1_oldstyle [kmax]

S(k) = P_hydro / P_DMO - 1 is the suppression of the matter power spectrum, k in h/Mpc. CV boxes share one set of
parameters and differ only in their initial phases; LH boxes span the Latin hypercube of cosmological and feedback
parameters. f_b is the baryon fraction of halos in the mass range above, divided here by the cosmic value
Omega_b / Omega_m.

Inputs:  artifacts/data/pk_suppression_z000_allk.h5 (panel a) and the engine's loader core.data.suppression_io
         (panel b, which reads artifacts/data/)
Outputs: figure_style/out/pk_suppression_cv.{pdf,png} and fb_contours_k1p1.{pdf,png}
style() is "the plotting scheme" that other figure scripts of the repository copy (for example
gaia_bh_prescriptions/scripts/make_figure.py).
"""
import sys
from pathlib import Path

M = Path(__file__).resolve().parents[1]                  # the repository root (figure_style/..)
sys.path.insert(0, str(M))                               # makes core/ importable

import h5py
import matplotlib

matplotlib.use("Agg")                                    # no display: figures are only saved to files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from core.common import config as C
import core.data.camels_inputs as camels_inputs

OUT = M / "figure_style" / "out"                # output folder of both panels
DATA = M / "artifacts" / "data"                          # processed CAMELS data (HDF5)
# one colour per suite, sampled from the original panels
COL = {"IllustrisTNG": "#2a78d6", "SIMBA": "#eb6834", "Astrid": "#1baf7a", "Swift-EAGLE": "#4a3aa7"}


def style():
    '''
    Set the matplotlib defaults of the paper figures: LaTeX text in a serif font, inward ticks on all four sides with
    minor ticks, and framed legends.
    '''
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 15, "axes.labelsize": 17,
                         "legend.fontsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.linewidth": 1.1,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                         "xtick.minor.visible": True, "ytick.minor.visible": True,
                         "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
                         "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": True, "legend.framealpha": 1.0,
                         "text.latex.preamble": r"\usepackage{amsmath}"})


def save(fig, name):
    '''
    Save a figure as PDF and as PNG (200 dpi) in OUT, then close it.

    Parameters
    ----------

    fig             ::   matplotlib.figure.Figure
                         the figure

    name            ::   str
                         file name without extension
    '''
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_a(kmax):
    '''
    Panel (a): S(k) of the 27 CV boxes of each suite, median line and 16-84 percentile band, for k <= kmax.

    Parameters
    ----------

    kmax            ::   float
                         largest k drawn, h/Mpc
    '''
    style()
    fig, ax = plt.subplots(figsize=(6.8, 5.2))           # inches
    with h5py.File(DATA / "pk_suppression_z000_allk.h5") as h:
        # every native k bin (h/Mpc) and the bins up to kmax (1e-9 absorbs rounding of the stored k)
        k = h["k_hmpc"][:]; m = k <= kmax + 1e-9
        for s in C.SUITES:
            d = h[f"{s}/CV/delta"][:]                    # S of the CV boxes, shape (27, number of k bins)
            # percentiles over the boxes, bin by bin
            lo, med, hi = (np.percentile(d, q, axis=0) for q in (16, 50, 84))
            ax.fill_between(k[m], lo[m], hi[m], color=COL[s], alpha=0.2, lw=0)
            ax.plot(k[m], med[m], color=COL[s], lw=2.2, label=s)
    ax.axhline(0, color="0.5", lw=0.9, ls="--")          # S = 0: no suppression
    ax.set_xscale("log"); ax.set_xlim(k[m][0], 10.05)
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())        # no labels on the minor ticks of the log axis
    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax.set_ylabel(r"$\mathcal{S}(k) = P_\mathrm{hydro}/P_\mathrm{dmo} - 1$")
    ax.legend(loc="lower left")
    save(fig, "pk_suppression_cv")


def hpd_level(z, frac=0.68):
    '''
    The density level of a highest-density region on a grid: the region where the density exceeds the level holds
    the fraction frac of the total (grid cells of equal area assumed).

    Parameters
    ----------

    z               ::   numpy.ndarray
                         density on a regular grid, any shape

    frac            ::   float
                         enclosed fraction, 0.68 for a 1 sigma region


    Returns
    -------
    level           :   float
                         the density value at which the cumulative sum, highest values first, reaches frac
    '''
    # sort the grid values from high to low and normalise their running sum to 1
    zs = np.sort(z.ravel())[::-1]; c = np.cumsum(zs); c /= c[-1]
    return zs[np.searchsorted(c, frac)]


def fig_b(k_t=1.1):
    '''
    Panel (b): 1 sigma KDE regions of S at the k bin nearest k_t against f_b / (Omega_b / Omega_m), one per suite,
    from the LH boxes with 0.2 < Omega_m < 0.4.

    Parameters
    ----------

    k_t             ::   float
                         target k, h/Mpc; the nearest bin of the engine's 16-bin grid is used (1.11 h/Mpc for 1.1)
    '''
    style()
    fig, ax = plt.subplots(figsize=(7.0, 5.6))           # inches
    import os
    os.environ.setdefault("PK_NS_DIR", str(M / "cache" / "ns_fig1"))    # engine's registry/log folder; cache/ is git-ignored
    from core.data import suppression_io as IO
    # index of the k bin nearest k_t in the engine's grid, and the grid itself (h/Mpc)
    i = int(np.argmin(abs(np.asarray(C.K_GRID) - k_t))); k = np.asarray(C.K_GRID)
    # evaluation grid of the KDE: x = f_b / (Omega_b / Omega_m) from 0 to 1.1, y = S from -0.4 to 0.1; 300 x 300 points
    X, Y = np.meshgrid(np.linspace(0.0, 1.1, 300), np.linspace(-0.4, 0.1, 300))
    for s in C.SUITES:
        d = IO.load(s, "LH")       # the analysis loader: the boxes, D and f_b every fit uses (D = Omega_b/Omega_m - f_b)
        om = np.asarray(d.obs["Omega_m"], float); w = np.asarray(d.obs["Omega_b_over_Omega_m"], float)
        D = np.asarray(d.obs["D"], float).reshape(len(om), -1)[:, 0]        # one D per box
        # f_b / (Omega_b / Omega_m) = (Omega_b / Omega_m - D) / (Omega_b / Omega_m), and S in the chosen bin
        x = (w - D) / w; y = d.y[:, i]
        # boxes with finite values, a valid bin, and 0.2 < Omega_m < 0.4
        ok = np.isfinite(x) & np.isfinite(y) & d.mask[:, i] & (om > 0.2) & (om < 0.4)
        # Gaussian kernel density estimate of the (x, y) points, evaluated on the grid
        kde = gaussian_kde(np.vstack([x[ok], y[ok]]))
        Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        lev = hpd_level(Z)                                # density level of the 68% region
        # filled region above the level, and its outline
        ax.contourf(X, Y, Z, levels=[lev, Z.max() * 1.01], colors=[COL[s]], alpha=0.22)
        ax.contour(X, Y, Z, levels=[lev], colors=[COL[s]], linewidths=2.2)
        print(s, "boxes", int(ok.sum()), "of", len(om))
    ax.axhline(0, color="0.4", lw=0.8, ls=":")           # S = 0: no suppression
    ax.set_xlim(0.12, 1.0); ax.set_ylim(-0.31, 0.075)
    ax.set_xlabel(r"$f_b/(\Omega_b/\Omega_m)$"); ax.set_title(rf"$k={k[i]:.1f}\ h/\mathrm{{Mpc}}$", fontsize=17)
    # the halo-mass range of f_b and the Omega_m cut, written in the top-left corner (axes coordinates)
    ax.text(0.03, 0.975, r"$5\times10^{12} < M\ (M_\odot/h) < 10^{14}$" "\n" r"$0.2 < \Omega_m < 0.4$", transform=ax.transAxes,
            color="0.45", fontsize=13, va="top")
    # legend: one filled patch per suite and a line for the region outline
    hs = [Patch(fc=COL[s], ec=COL[s], alpha=0.25, lw=1.5) for s in C.SUITES] + [Line2D([], [], color="0.25", lw=1.8)]
    ax.legend(hs, list(C.SUITES) + [r"$1\sigma$ credible region"], loc="lower right")
    save(fig, "fb_contours_k1p1")


if __name__ == "__main__":
    camels_inputs.require_files(camels_inputs.ENGINE_DATA_FILES)   # stops with a message if ./reproduce.sh build has not been run
    # optional first argument: kmax of panel (a) in h/Mpc (default config.KMAX)
    fig_a(float(sys.argv[1]) if len(sys.argv) > 1 else C.KMAX); fig_b()
