"""PRX appendix figure: the two covariances of the C_survey engine, per suite.

The C_survey engine (cfit_engine/p_engine_cfit.py) uses C_fit = C_fv/h + diag(1 + S) C_survey diag(1 + S), with
C_survey the LSST Y10 survey covariance of P / P_hydro - 1 at the 16 CAMELS k bins (ctol/out/c_survey.npz). The
paper's final likelihood uses V_bcemu instead of this survey term; its appendix figure is drawn by
paper_figures/covariances/fig_covariances_vbcemu.py.

Correlations are drawn on a linear scale rather than a symmetric-log scale, because symlog makes 1e-6 entries look as
large as the diagonal. The figure separates size from structure:
    top row        correlation matrix of C_S,j / h per suite (CV covariance of S over the 27 CV boxes, engine C_fv,
                   shrinkage 0.10 toward the diagonal; h = 9/26 cancels in the correlation), linear scale -1 to 1
    bottom left    correlation matrix of C_survey (the same for every suite: diag(1 + S_bar_j) cancels)
    bottom right   standard deviation per k bin: sqrt(diag C_S,j / h) (solid) and sqrt(diag C_survey in S) (dashed),
                   C_survey in S = diag(1 + S_bar_j) C_survey diag(1 + S_bar_j), S_bar_j = mean S over the complete LH
                   boxes of suite j, the term the C_survey engine adds to C_S,j / h in Stage 1
Here C_S,j is the same matrix as C_fv,j in the paper (the label on the figure), and h = (27 - 16 - 2)/(27 - 1) is the
Hartlap factor.

Input:  ctol/out/c_survey.npz (C_survey), the processed CAMELS data read by core.data.suppression_io
Output: ctol/figs/out/covariances_survey.{pdf,png}. The summary numbers of each matrix are printed.
Run (from the repository root):  python ctol/figs/fig_covariances_survey.py
"""
import os
import sys
from pathlib import Path

# the repository root goes on sys.path before the project imports below; PK_NS_DIR is the engine cache folder that
# core.common.config reads at import (default: cache/covariances_survey/ns in the repository, which git ignores)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PK_NS_DIR", str(REPOSITORY_ROOT / "cache" / "covariances_survey" / "ns"))
sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import finite_volume_loss.Lcorr as correlated_loss
import core.common.config as config
import core.data.suppression_io as suppression_io
import core.figures.panelspec as panel_style

#####################################################################
# Settings
#####################################################################
SURVEY_FILE     = REPOSITORY_ROOT / "ctol" / "out" / "c_survey.npz"
OUTPUT_PATH     = REPOSITORY_ROOT / "ctol" / "figs" / "out" / "covariances_survey"     # suffix added at save time
PAPER_DPI       = 500            # every paper figure at 500 dpi (the correlation images are raster)
# PDF through pdflatex: matplotlib's usetex Type-1 subsetting drops the cmsy10 minus sign from the PDF
PGF_SETTINGS    = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                   "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}
HARTLAP         = correlated_loss.H    # (27 - 16 - 2) / (27 - 1)
TICK_BINS       = [0, 4, 8, 12, 15]    # k-bin indices labelled on both axes
K_AXIS_LABEL    = r"$k\ [h\,\mathrm{Mpc}^{-1}]$"


def survey_covariance():
    '''
    C_survey per native CAMELS k bin, a covariance of P / P_hydro - 1 (survey_covariance.py, not in this release;
    its output ctol/out/c_survey.npz is).

    Returns
    -------
    covariance      :   numpy.ndarray
                         array of shape (16, 16)
    '''
    stored = np.load(SURVEY_FILE)
    return np.array(stored["survey_covariance"])


def mean_one_plus_suppression(suite):
    '''
    Mean of 1 + S over the complete LH boxes of one suite, the factor that maps C_survey to S.
    Since P / P_hydro - 1 = (S_model - S) / (1 + S), a covariance of P / P_hydro - 1 becomes a covariance of S
    after multiplying by (1 + S) on both sides; S_bar_j is used for the whole suite.

    Parameters
    ----------

    suite           ::   str
                         suite name


    Returns
    -------
    mean_factor     :   numpy.ndarray
                         1d array of shape (16,)
    '''
    data     = suppression_io.load(suite, "LH")             # data.y: (n_boxes, 16) S; data.mask: valid k bins
    complete = np.all(data.mask, axis=1)                    # boxes with every k bin valid
    return np.mean(1.0 + data.y[complete], axis=0)


def covariances_of_suite(suite):
    '''
    The two matrices drawn for one suite.

    Parameters
    ----------

    suite           ::   str
                         suite name


    Returns
    -------
    cv_over_hartlap :   numpy.ndarray
                         C_S,j / h, shape (16, 16)

    survey_in_s     :   numpy.ndarray
                         diag(1 + S_bar_j) C_survey diag(1 + S_bar_j), shape (16, 16)
    '''
    cv_over_hartlap = correlated_loss.cfv(suite) / HARTLAP          # suite j's own CV covariance of S, over h
    mean_factor     = mean_one_plus_suppression(suite)
    # outer(f, f) * C equals diag(f) C diag(f), entry by entry
    survey_in_s     = np.outer(mean_factor, mean_factor) * survey_covariance()
    return cv_over_hartlap, survey_in_s


def print_summary(suite, matrix, name):
    '''
    Diagonal range and median off-diagonal correlation of one matrix, for the appendix text.

    Parameters
    ----------

    suite           ::   str
                         suite name

    matrix          ::   numpy.ndarray
                         covariance, shape (16, 16)

    name            ::   str
                         label printed with the numbers
    '''
    standard_deviation = np.sqrt(np.diag(matrix))
    correlation        = matrix / np.outer(standard_deviation, standard_deviation)
    off_diagonal       = correlation[~np.eye(len(matrix), dtype=bool)]       # the 16 * 15 off-diagonal entries
    print(f"{suite:12s} {name:10s} diag {np.diag(matrix).min():.2e} - {np.diag(matrix).max():.2e}, "
          f"median off-diag corr {np.median(off_diagonal):.2f}, min corr {off_diagonal.min():.2f}")


def correlation_of(covariance):
    '''
    Correlation matrix of a covariance.

    Parameters
    ----------

    covariance      ::   numpy.ndarray
                         array of shape (16, 16)


    Returns
    -------
    correlation     :   numpy.ndarray
                         array of shape (16, 16), unit diagonal
    '''
    standard_deviation = np.sqrt(np.diag(covariance))
    return covariance / np.outer(standard_deviation, standard_deviation)


def draw_correlation(axis, correlation, tick_labels):
    '''
    One correlation matrix on the linear -1 to 1 scale.

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         panel to draw on

    correlation     ::   numpy.ndarray
                         array of shape (16, 16)

    tick_labels     ::   list of str
                         k values at TICK_BINS


    Returns
    -------
    image           :   matplotlib.image.AxesImage
                         the drawn image, for the colour bar
    '''
    image = axis.matshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)      # red positive, blue negative
    axis.set_xticks(TICK_BINS, tick_labels, fontsize=panel_style.FS - 3)
    axis.set_yticks(TICK_BINS, tick_labels, fontsize=panel_style.FS - 3)
    axis.xaxis.set_ticks_position("bottom")                                 # matshow puts them on top by default
    return image


def main():
    '''
    Draw the correlation matrices and the standard deviations, and save the figure.
    '''
    # both matrices for every suite, and the k labels at TICK_BINS
    panel_style.style()
    k_values    = np.asarray(config.K_GRID)                                 # the 16 k nodes, h/Mpc
    matrices    = {suite: covariances_of_suite(suite) for suite in config.SUITES}
    tick_labels = [f"{k_values[index]:.2g}" for index in TICK_BINS]

    # two stacked subfigures with independent layouts, so the sigma panel's y label does not widen one matrix column
    figure = plt.figure(figsize=(7.2, 4.1), layout="constrained")          # inches
    top_subfigure, bottom_subfigure = figure.subfigures(2, 1, height_ratios=[1.0, 1.05])
    top_axes = top_subfigure.subplots(1, len(config.SUITES))
    bottom_axes = bottom_subfigure.subplots(1, 2, width_ratios=[1.0, 2.6])

    # top row: correlation of C_S,j / h, one panel per suite
    for column, suite in enumerate(config.SUITES):
        cv_over_hartlap, survey_in_s = matrices[suite]
        axis  = top_axes[column]
        image = draw_correlation(axis, correlation_of(cv_over_hartlap), tick_labels)
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        if column == 0:
            axis.set_ylabel(r"$C_{\mathrm{fv},j}/h$" + "\n" + K_AXIS_LABEL, fontsize=panel_style.FS - 1)
        print_summary(suite, cv_over_hartlap, "C_S/h")
        print_summary(suite, survey_in_s, "C_survey")

    # bottom left: correlation of C_survey (suite independent)
    survey_axis = bottom_axes[0]
    draw_correlation(survey_axis, correlation_of(survey_covariance()), tick_labels)
    survey_axis.set_ylabel(r"$C_\mathrm{survey}$" + "\n" + K_AXIS_LABEL, fontsize=panel_style.FS - 1)
    survey_axis.set_xlabel(K_AXIS_LABEL, fontsize=panel_style.FS - 1)

    # bottom right: standard deviations of S per k bin, solid C_S,j / h and dashed C_survey in S
    sigma_axis = bottom_axes[1]
    for suite in config.SUITES:
        cv_over_hartlap, survey_in_s = matrices[suite]
        colour = panel_style.SUITE_COLOR[suite]
        sigma_axis.plot(k_values, np.sqrt(np.diag(cv_over_hartlap)), color=colour, lw=1.2, label=panel_style.SUITE_TEX[suite])
        sigma_axis.plot(k_values, np.sqrt(np.diag(survey_in_s)), color=colour, lw=1.0, ls="--")
    # empty lines that only add the solid / dashed line styles to the legend
    sigma_axis.plot([], [], color="0.3", lw=1.2, label=r"$\sqrt{\mathrm{diag}\,C_{\mathrm{fv},j}/h}$")
    sigma_axis.plot([], [], color="0.3", lw=1.0, ls="--", label=r"$\sqrt{\mathrm{diag}\,C_\mathrm{survey}}$ in $\mathcal{S}$")
    sigma_axis.set_xscale("log")
    sigma_axis.set_yscale("log")
    sigma_axis.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    sigma_axis.minorticks_off()
    sigma_axis.set_xlabel(K_AXIS_LABEL, fontsize=panel_style.FS - 1)
    sigma_axis.set_ylabel(r"standard deviation of $\mathcal{S}$", fontsize=panel_style.FS - 1)
    sigma_axis.legend(ncol=2, frameon=False, fontsize=panel_style.FS - 2, loc="lower right")

    # one colour bar for the four top panels (all on the same -1 to 1 scale)
    colorbar = top_subfigure.colorbar(image, ax=list(top_axes), shrink=0.9, pad=0.02)
    colorbar.set_label("correlation", fontsize=panel_style.FS - 1)

    # save PDF (through pgf) and PNG
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PGF_SETTINGS):
        figure.savefig(OUTPUT_PATH.with_suffix(".pdf"), dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")   # keeps the minus signs
    figure.savefig(OUTPUT_PATH.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(OUTPUT_PATH.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
