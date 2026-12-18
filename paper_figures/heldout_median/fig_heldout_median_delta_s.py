"""Residual Delta S = S_model - S_sim of the held-out median box of every suite: one figure that combines the
appendix held-out fits (fig:heldout_fits), the literature comparison (fig:literature_fits) and the prior comparison
(fig:prior_fits).

Box: in each held-out suite, the box closest to the median of S(k = 9.92 h/Mpc) among the boxes with Omega_b/Omega_m
inside the BCemu domain [0.10, 0.25] (the rule of fig:literature_fits), so that every curve of a column uses the same
box. SIMBA exception (the median box, row 357, is an outlier, at the 90th percentile of the rank-1
Gaussian L_MAP): among the 15 in-domain SIMBA boxes closest to the median S(k = 9.92), row 799 is the one closest to the
suite medians of both L_0 and L_MAP (log distance; 68.5 and 18.0 against medians 73.4 and 16.1 over the 734 boxes).
Row 228, closest to the medians of the three no-prior losses as well, was tried and not kept.
Set MEDIAN_ROW_SIMBA=799 for median_box_predictions.py.
Rows:
    top     population prior, per-box MAP of the marginalized coefficients: rank 1 under the Gaussian prior ({k1, E}),
            its zero-shot prediction (none marg.), rank 1 under the flat prior ({k1, k0}), and halo model + SR ({b2}; constrained PySR)
            with its zero-shot prediction (seed form removed). From median_box_predictions.py (the v4 engine on the chosen boxes).
    bottom  maximum likelihood (no prior; renamed from "No prior"), three coefficients fitted per box, the others at the median of the training-suite fits: rank 1
            ({k1, E, A}), the van Daalen+20 refit ({b, C, A}) and BCemu ({log10 M_c, theta_ej, delta_eta}). From
            bcemu_comparison/out/*_in_domain.npz.
Band: light grey +-sqrt(diag C_survey), C_survey = V_bcemu (the survey term of C_fit). No C_fv band (Fig. 3
shows C_fv for P(k), so a C_fv band of S here would confuse).

Notation: S(k) = P_hydro/P_DMO - 1 at z = 0 on 16 k nodes [h/Mpc]; Delta S is dimensionless. The likelihood covariance
is C_fit = C_fv/h + C_survey (README.md); only its survey term is drawn here.

Input files:
    paper_figures/heldout_median/inputs/{T64,C_c10}.npz    median_box_predictions.py format: per suite <suite>__rows
                                                           (4,), __truth, __zs, __gaussian, __flat (T64 only), each
                                                           (4, 16); the median box is at position 3 (MEDIAN_INDEX);
                                                           MAP curves rewritten by
                                                           paper_figures/multistart/regenerate_inputs.py
    paper_figures/bcemu_comparison/out/{rank1,vandaalen,bcemu}_in_domain.npz
                                                           three-coefficient fits of every in-domain box (keys suite,
                                                           box_row, truth, prediction)
    vbcemu/out/v_bcemu.npz                                 V_bcemu_flat, the (16, 16) survey covariance of S

Output: paper_figures/heldout_median/heldout_median_delta_s.png (review, 200 dpi); with --paper <pdf> also the paper
        PDF at 500 dpi through pdflatex (pgf backend).

Run (repo root):  python paper_figures/heldout_median/fig_heldout_median_delta_s.py [--paper <pdf>]
"""
import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")                                      # file output only, no display; must precede the pyplot import
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402
from matplotlib.patches import Patch                # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
FIGURE_DIR   = Path(__file__).resolve().parent
REPO_DIR     = FIGURE_DIR.parents[1]                # repository root
INPUT_DIR    = FIGURE_DIR / "inputs"                # median_box_predictions.py outputs
DOMAIN_DIR   = REPO_DIR / "paper_figures" / "bcemu_comparison" / "out"
SURVEY_FILE  = REPO_DIR / "vbcemu" / "out" / "v_bcemu.npz"
OUTPUT_PNG   = FIGURE_DIR / "heldout_median_delta_s.png"
REVIEW_DPI   = 200
PAPER_DPI    = 500
SUITES       = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]   # one column each, left to right
MEDIAN_INDEX = 3                                    # position of the median box in the inputs' rows (after Fig. 6's)
FS           = 9                                    # base font size [pt]
K_LABEL      = r"$k\ [h\,\mathrm{Mpc}^{-1}]$"
K_TICKS      = [0.5, 1, 2, 5, 10]                   # h/Mpc
PANEL_HEIGHT = 1.55                                 # inches per row
Y_LIMITS     = (-0.125, 0.125)                     # no curve clipped (max |Delta S| = 0.115)
Y_TICKS      = [-0.1, -0.05, 0.0, 0.05, 0.1]
SURVEY_COLOR = "0.82"                             # light grey: the IBM gold (BCemu) would vanish on yellow
SURVEY_ALPHA = 0.7
# PDF through pdflatex: keeps the LaTeX minus signs that matplotlib's usetex PDF output can drop
PGF_SETTINGS = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}

# IBM Design Library colour-blind-safe palette:
# one colour per model, the agent loop in both rows
IBM_BLUE    = "#648FFF"     # agent loop
IBM_PURPLE  = "#785EF0"     # agent loop, flat prior
IBM_MAGENTA = "#DC267F"     # halo model + SR
IBM_ORANGE  = "#FE6100"     # van Daalen+20 refit
IBM_GOLD    = "#FFB000"     # BCemu
# top row: array names refer to the keys <suite>__<array> of inputs/<input file>.npz
# (gaussian / flat: per-box MAP under that prior; zs: zero-shot, all coefficients at the fold prior mean)
PRIOR_CURVES = [   # (input file, array, label, style)
    ("T64",   "gaussian", r"Agentic loop ($k_1$, $E$ marg.)",           {"color": IBM_BLUE, "ls": "-",  "lw": 1.6}),
    ("T64",   "zs",       r"Agentic loop (none marg.)",                 {"color": IBM_BLUE, "ls": "--", "lw": 1.1}),
    ("T64",   "flat",     r"Agentic loop, flat prior ($k_1$, $k_0$ marg.)", {"color": IBM_PURPLE, "ls": "-", "lw": 1.3}),
    ("C_c10", "gaussian", r"Halo model + SR ($b_2$ marg.)",           {"color": IBM_MAGENTA, "ls": "-",  "lw": 1.3}),
    ("C_c10", "zs",       r"Halo model + SR (none marg.)",            {"color": IBM_MAGENTA, "ls": "--", "lw": 1.1}),
]
# bottom row: files in DOMAIN_DIR, the maximum-likelihood fits of three coefficients per box (no prior)
LITERATURE_CURVES = [   # (in-domain file, label, style)
    ("rank1_in_domain",     r"Agentic loop ($k_1$, $E$, $A$ fitted)",                         {"color": IBM_BLUE, "ls": "-", "lw": 1.6}),
    ("vandaalen_in_domain", r"van Daalen+20 refit ($b$, $C$, $A$ fitted)",                  {"color": IBM_ORANGE, "ls": "-", "lw": 1.3}),
    ("bcemu_in_domain",     r"BCemu ($\log_{10}M_\mathrm{c}$, $\theta_\mathrm{ej}$, $\delta_\eta$ fitted)", {"color": IBM_GOLD, "ls": "-", "lw": 1.3}),
]
ROW_NAMES = ["Population prior\n(per-box MAP)", "Maximum likelihood\n(3 coefficients fitted)"]


def style():
    '''
    The appendix figures' rcParams (core/figures/panelspec.py).

    Sets LaTeX text rendering, serif fonts at FS points and inward ticks on all four sides.
    '''
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": FS, "axes.labelsize": FS,
                         "legend.fontsize": FS - 1, "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1,
                         "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})


def survey_sigma():
    '''
    sqrt(diag C_survey), C_survey = V_bcemu_flat.

    V_bcemu_flat is the LSST Y10 cosmic-shear covariance of S restricted to the BCemu family with flat priors on the
    emulator domain (built by vbcemu/build_v_bcemu.py); it is the survey term of C_fit.

    Returns
    -------
    sigma           :   numpy.ndarray
                         (16,), the 1-sigma survey uncertainty of S at each k node
    '''
    with np.load(SURVEY_FILE) as stored:
        return np.sqrt(np.diag(stored["V_bcemu_flat"]))


def median_boxes():
    '''
    The median box of every suite, with its truth, from the engine predictions (checked against the in-domain files).

    The check against the in-domain files happens in literature_prediction, which asserts that the same box has the
    same S there.

    Returns
    -------
    boxes           :   dict
                         suite -> (box row, truth (16,))
    '''
    predictions = np.load(INPUT_DIR / "T64.npz")
    boxes = {}
    for suite in SUITES:
        boxes[suite] = (int(predictions[f"{suite}__rows"][MEDIAN_INDEX]),
                        predictions[f"{suite}__truth"][MEDIAN_INDEX])
    return boxes


def literature_prediction(name, suite, row, truth):
    '''
    The no-prior three-coefficient fit of one model to one box.

    Parameters
    ----------
    name            ::   str
                         in-domain file stem
    suite           ::   str
                         held-out suite
    row             ::   int
                         box row in the suite
    truth           ::   numpy.ndarray
                         S of the box, to check that the files agree

    Returns
    -------
    prediction      :   numpy.ndarray
                         (16,)
    '''
    data     = np.load(DOMAIN_DIR / f"{name}.npz", allow_pickle=True)

    # the file holds only boxes inside BCemu's domain, all suites stacked; a box is the pair (suite, block row)
    position = np.where((data["suite"] == suite) & (data["box_row"] == row))[0]
    assert len(position) == 1, f"{name}: {suite} row {row} not in the BCemu domain"

    # both inputs must describe the same simulated box (agreement in S to 1e-6)
    assert np.max(np.abs(data["truth"][position[0]] - truth)) < 1e-6, f"{name}: truth of {suite} row {row} differs"
    return data["prediction"][position[0]]


def draw(figure_path=None):
    '''
    Draw the figure and save the review PNG (and the paper PDF if figure_path is given).

    Layout: 2 rows (top: population prior, bottom: maximum likelihood) x 4 columns (held-out suites), every panel
    showing Delta S = S_model - S_sim of that suite's median box over the grey +-sqrt(diag C_survey) band.

    Parameters
    ----------
    figure_path     ::   pathlib.Path or None
                         where to write the paper PDF; None writes the review PNG only
    '''
    style()

    # the median box of every suite, the k nodes, the survey band and the top-row inputs (T64 and C_c10)
    boxes        = median_boxes()
    k_values     = np.load(INPUT_DIR / "T64.npz")["k"]
    sigma_survey = survey_sigma()
    predictions  = {key: np.load(INPUT_DIR / f"{key}.npz") for key in {curve[0] for curve in PRIOR_CURVES}}

    figure, axes = plt.subplots(2, len(SUITES), figsize=(6.6, 2 * PANEL_HEIGHT + 1.45), sharex=True, sharey=True,
                                 squeeze=False)
    for column, suite in enumerate(SUITES):
        row_of_box, truth = boxes[suite]

        # common panel frame: survey band, zero line, log k axis
        for row in range(2):
            axis = axes[row, column]
            axis.fill_between(k_values, -sigma_survey, sigma_survey, color=SURVEY_COLOR, alpha=SURVEY_ALPHA, lw=0,
                              zorder=1)
            axis.axhline(0.0, color="0.35", lw=0.5, zorder=2)
            axis.set_xscale("log")
            axis.set_ylim(*Y_LIMITS)
            axis.set_yticks(Y_TICKS)
            axis.set_xticks(K_TICKS)
            axis.set_xticklabels([f"{tick:g}" for tick in K_TICKS])
            axis.set_xlim(k_values[0] * 0.92, k_values[-1] * 1.08)      # a little room around the first and last k

        # top row: residuals of the population-prior curves (every input must hold the same median box)
        for key, array, _, line_style in PRIOR_CURVES:
            stored = predictions[key]
            assert int(stored[f"{suite}__rows"][MEDIAN_INDEX]) == row_of_box
            axes[0, column].plot(k_values, stored[f"{suite}__{array}"][MEDIAN_INDEX] - truth, zorder=3, **line_style)

        # bottom row: residuals of the maximum-likelihood three-coefficient fits
        for name, _, line_style in LITERATURE_CURVES:
            axes[1, column].plot(k_values, literature_prediction(name, suite, row_of_box, truth) - truth, zorder=3,
                                 **line_style)
        axes[0, column].set_title(suite, fontsize=FS)
        axes[1, column].set_xlabel(K_LABEL)

    # y labels, and the row names written left of them (axes-fraction x = -0.62)
    for row in range(2):
        axes[row, 0].set_ylabel(r"$\Delta\mathcal{S}(k)$")
        axes[row, 0].text(-0.62, 0.5, ROW_NAMES[row], transform=axes[row, 0].transAxes, rotation=90, ha="center",
                          va="center", fontsize=FS - 0.5)

    # two legends below the panels: population-prior curves on the left, maximum-likelihood curves and band on the right
    prior_handles = [Line2D([], [], **curve[3]) for curve in PRIOR_CURVES]
    prior_labels  = [curve[2] for curve in PRIOR_CURVES]
    lit_handles   = [Line2D([], [], **curve[2]) for curve in LITERATURE_CURVES]
    lit_labels    = [curve[1] for curve in LITERATURE_CURVES]
    band_handles  = [Patch(color=SURVEY_COLOR, alpha=SURVEY_ALPHA, lw=0)]
    band_labels   = [r"LSST Y10 ($C_\mathrm{survey}$)"]
    figure.subplots_adjust(left=0.15, right=0.99, top=0.95, bottom=0.35, wspace=0.06, hspace=0.08)
    legend_style = dict(frameon=False, fontsize=FS - 1.5, handlelength=2.0, title_fontsize=FS - 1, alignment="left")
    figure.legend(prior_handles, prior_labels, loc="upper left", bbox_to_anchor=(0.13, 0.27),
                  title="Population prior", **legend_style)
    figure.legend(lit_handles + band_handles, lit_labels + band_labels, loc="upper left",
                  bbox_to_anchor=(0.56, 0.27), title="Maximum likelihood", **legend_style)

    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    if figure_path is not None:
        # the paper PDF through pdflatex (pgf backend)
        mpl.rcParams.update(PGF_SETTINGS)
        figure.savefig(figure_path, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
    plt.close(figure)


def main():
    '''
    Parse --paper and draw the figure. The help text is the first line of this module's docstring.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper", type=Path, default=None, help="also write the paper PDF (pgf backend) here")
    arguments = parser.parse_args()
    draw(arguments.paper)


if __name__ == "__main__":
    main()
