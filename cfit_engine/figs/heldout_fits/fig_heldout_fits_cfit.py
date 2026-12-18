"""PRX appendix figure: held-out (leave-one-suite-out) fits with C_fit.

The layout of ctol/figs/fig_heldout_fits_survey.py (and the ML4PS appendix figure): rows = the forms of Table III
(rank 1 T59, T23, the best seed S2, constrained symbolic regression C_c14 and the van Daalen+20 refit), columns = held-out
suite, square panels with a common y axis. Each panel shows three held-out boxes of that suite (10th, 50th and 90th
percentiles of S at k = 9.92 h/Mpc), the data with error bars +-sqrt(diag C_fv,j) (CAMELS cosmic variance, as ML4PS),
the per-box MAP (solid) and the zero-shot prediction at the Stage-2 fold prior mean (dashed), and in the corner the mean
L_MAP and L_0 = r^T [C_fit,b^(-j)]^-1 r over every box of the held-out suite.

Colours come from colors.py in this folder (ACTIVE_SCHEME, or --scheme <name>).
Reads cfit_engine/out/heldout_fits/<key>.{npz,json} for the keys of MODEL_KEYS (written by heldout_fits_cfit.py; the
files of these six models ship with this release). The npz holds k and, per suite, "<suite>__truth", "<suite>__map" and "<suite>__zs"
(each of shape (3, 16): the three boxes, strongest suppression first); the json holds the row label data and the
per-suite mean losses.
Output: this folder, heldout_fits_v03.png (heldout_fits_v03_<scheme>.png per scheme with --scheme all). For the paper,
the PDF is saved through PGF_SETTINGS, which keeps the minus signs.
The paper's held-out fits figure is drawn by paper_figures/heldout_fits/fig_heldout_fits_v4.py, which imports this
script, points FITS_DIR at its own staged inputs (same format) and calls draw_figure().
Run (from the repository root):  python cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py [--scheme ember | --scheme all]
                           [--paper]  (writes paper_outputs/Figures/heldout_fits.pdf instead of the PNG)
It needs the repository root on the import path (added below) and a LaTeX installation (panelspec uses usetex).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

FIGURE_DIR  = Path(__file__).resolve().parent         # cfit_engine/figs/heldout_fits/
RUN_DIR     = FIGURE_DIR.parents[1]                    # cfit_engine/
REPOSITORY_ROOT = RUN_DIR.parent                           # the repository root
# the repository root for core/ and this folder for colors.py
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(FIGURE_DIR))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import colors
import core.common.config as config
import core.data.camels_inputs as camels_inputs
import core.figures.panelspec as panel_style

#####################################################################
# Settings
#####################################################################
FITS_DIR        = RUN_DIR / "out" / "heldout_fits"
ERROR_FILE      = REPOSITORY_ROOT / "finite_volume_loss" / "sigma_k_hartlap.json"   # per-suite sigma of S at CAMELS volume
OUTPUT_PATH     = FIGURE_DIR / "heldout_fits_v03"        # PNG name without its suffix (per-box MAP refits only R)
PAPER_PDF       = REPOSITORY_ROOT / "paper_outputs" / "Figures" / "heldout_fits.pdf"
PAPER_DPI       = 500            # every paper figure at 500 dpi
MODEL_KEYS      = ("T59", "T23", "S2", "S4", "C_c14", "VD")             # rows: Table III plus the seed S4
PAPER_MODEL_KEYS = ("T59", "T23", "S2", "C_c14", "VD")                  # paper rows: Table III, as the caption lists
SYMBOL_OF_NAME  = {"k0": "k_0", "k1": "k_1", "b1": "b_1", "A0": "A_0"}
# PDF through pdflatex: matplotlib's usetex Type-1 subsetting drops the cmsy10 minus sign from the PDF
PGF_SETTINGS    = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                   "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}
PANEL_HEIGHT_IN = 1.62                 # inches per row, as ML4PS
Y_LIMITS        = (-0.56, 0.13)        # common S range, as ML4PS (S is dimensionless)
Y_TICKS         = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0]
K_TICKS         = [0.5, 1, 2, 5, 10]   # h/Mpc
ROW_NAME_X      = (-0.62, -0.47)       # axes-fraction x of the row-name lines (name, coefficients)


def camels_sigma(suite):
    '''
    Error bar of S per k bin for one suite: sqrt(diag C_fv,j), as the ML4PS appendix figure.
    This is the CAMELS-volume scatter of S only, without the Hartlap factor and without C_survey, so the error bars
    are not the C_fit errors that enter the losses.

    Parameters
    ----------

    suite           ::   str
                         suite name


    Returns
    -------
    sigma           :   numpy.ndarray
                         1d array of shape (16,)
    '''
    # the file stores sqrt(diag C_fv,j / h); multiplying by sqrt(h) undoes the Hartlap factor
    stored = json.loads(ERROR_FILE.read_text())
    sigma  = np.asarray(stored["per_suite"][suite]) * np.sqrt(stored["hartlap_h"])
    return sigma


def row_label(summary):
    '''
    The y-axis label of one row: rank or comparator name, number of coefficients and marginalized coefficients.

    Parameters
    ----------

    summary         ::   dict
                         json summary of heldout_fits_cfit.py for one model


    Returns
    -------
    label           :   str
                         LaTeX label, two lines plus the axis quantity
                         (name line, then "$p=<number of coefficients>$; <marginalized symbols>",
                         then the S(k) axis label)
    '''
    # a loop form is named by its rank; a comparator (rank None) by its name
    if summary["rank"] is not None:
        name = f"Rank {summary['rank']} ({summary['key']})"
    else:
        name = summary["name"]
    # the marginalized coefficients R, each as a LaTeX symbol
    symbols = ", ".join(f"${SYMBOL_OF_NAME.get(coefficient, coefficient)}$" for coefficient in summary["marginalized"])
    return f"{name}\n$p={summary['n_coeff']}$; {symbols}\n" + r"$\mathcal{S}(k)$"


def draw_row_name(axis, lines):
    '''
    The row name left of the y-axis label, one rotated text per line (a multi-line usetex label overlaps its lines).

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         first panel of the row

    lines           ::   list of str
                         label lines, outermost first (name, then coefficients)

    Returns
    -------
    None
    '''
    # x positions in axes fractions (negative: left of the panel); y = 0.5 centres the text on the row
    for line_index, line in enumerate(lines):
        axis.text(ROW_NAME_X[line_index], 0.5, line, transform=axis.transAxes, rotation=90, ha="center", va="center",
                  fontsize=panel_style.FS - 1)


def draw_panel(axis, k_values, fits, summary, suite, colour_scheme):
    '''
    Three held-out boxes of one suite with their MAP and zero-shot predictions, and the suite's mean losses.

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         panel to draw on

    k_values        ::   numpy.ndarray
                         1d array of shape (16,), h/Mpc

    fits            ::   numpy.lib.npyio.NpzFile
                         arrays of heldout_fits_cfit.py for one model

    summary         ::   dict
                         json summary of heldout_fits_cfit.py for that model

    suite           ::   str
                         held-out suite of this panel

    colour_scheme   ::   dict
                         colors.scheme(...): boxes, legend_line, loss_text

    Returns
    -------
    None
    '''
    # the three boxes: data with error bars, per-box MAP (solid, on top) and zero-shot prediction (dashed, below)
    sigma = camels_sigma(suite)
    for box_index, colour in enumerate(colour_scheme["boxes"]):
        axis.errorbar(k_values, fits[f"{suite}__truth"][box_index], yerr=sigma, fmt="o", ms=1.8, lw=0.6,
                      color=colour, zorder=3)
        axis.plot(k_values, fits[f"{suite}__map"][box_index], color=colour, lw=1.1, zorder=4)
        axis.plot(k_values, fits[f"{suite}__zs"][box_index], color=colour, lw=0.9, ls="--", zorder=2)

    # the suite's mean losses over all its complete boxes, in the lower-left corner
    losses = summary["suites"][suite]
    axis.text(0.04, 0.05, rf"$L_\mathrm{{MAP}}={losses['L_map']:.1f}$" "\n" rf"$L_0={losses['L_zero']:.0f}$",
              transform=axis.transAxes, fontsize=panel_style.FS - 2, color=colour_scheme["loss_text"], va="bottom")
    # log k axis (h/Mpc), a dotted S = 0 line (no suppression), square panels
    axis.set_xscale("log")
    axis.axhline(0, color="0.6", lw=0.4, ls=":")
    axis.set_box_aspect(1)
    axis.set_xticks(K_TICKS)
    axis.set_xticklabels([f"{tick:g}" for tick in K_TICKS])
    axis.minorticks_off()


def draw_figure(keys, colour_scheme):
    '''
    The grid of models x held-out suites, with its legend.

    Parameters
    ----------

    keys            ::   sequence of str
                         model keys, one row each, in the order given

    colour_scheme   ::   dict
                         colors.scheme(...)


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    # one row per model and one column per held-out suite, all panels sharing both axes; figure width 6.6 inches
    panel_style.style()
    number_of_rows    = len(keys)
    number_of_columns = len(config.SUITES)
    figure, axes = plt.subplots(number_of_rows, number_of_columns,
                                figsize=(6.6, PANEL_HEIGHT_IN * number_of_rows + 0.75),
                                sharex=True, sharey=True, squeeze=False)

    for row, key in enumerate(keys):
        # the inputs of one model (written by heldout_fits_cfit.py or staged in the same format)
        fits     = np.load(FITS_DIR / f"{key}.npz")
        summary  = json.loads((FITS_DIR / f"{key}.json").read_text())
        k_values = fits["k"]
        for column, suite in enumerate(config.SUITES):
            axis = axes[row, column]
            draw_panel(axis, k_values, fits, summary, suite, colour_scheme)
            if row == 0:
                axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
            if row == number_of_rows - 1:
                axis.set_xlabel(panel_style.K_LABEL)
        # y axis and row name on the first column only (the axes are shared)
        axes[row, 0].set_ylim(*Y_LIMITS)
        axes[row, 0].set_yticks(Y_TICKS)
        axes[row, 0].set_ylabel(r"$\mathcal{S}(k)$", fontsize=panel_style.FS - 1)
        draw_row_name(axes[row, 0], row_label(summary).split("\n")[:2])

    # legend: one entry per box colour, then the solid and dashed line styles; it sits below the panels
    box_handles  = [Line2D([], [], color=colour, lw=1.1, marker="o", ms=2.5) for colour in colour_scheme["boxes"]]
    line_handles = [Line2D([], [], color=colour_scheme["legend_line"], lw=1.1),
                    Line2D([], [], color=colour_scheme["legend_line"], lw=0.9, ls="--")]
    box_names    = [rf"held-out box, {percentile}th pct of $\mathcal{{S}}(k\simeq10)$" for percentile in (10, 50, 90)]
    line_names   = ["adapted (per-box MAP)", "zero-shot (prior mean)"]
    # leave 0.55 inches at the bottom for the legend, as a fraction of the figure height
    bottom_margin = 0.55 / (PANEL_HEIGHT_IN * number_of_rows + 0.75)
    figure.subplots_adjust(left=0.15, right=0.99, top=0.97, bottom=bottom_margin + 0.04, wspace=0.06, hspace=0.06)
    figure.legend(box_handles + line_handles, box_names + line_names, loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.56, -0.005), fontsize=panel_style.FS - 1, columnspacing=1.5, handlelength=1.8)
    return figure


def main():
    '''
    Draw the figure with the chosen colour scheme and save it as PNG (or, with --paper, as the paper PDF).

    Returns
    -------
    None
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scheme", default=None,
                        help=f"one of {sorted(colors.SCHEMES)}, or 'all' for one file per scheme "
                             f"(heldout_fits_v03_<scheme>.png); default colors.ACTIVE_SCHEME")
    parser.add_argument("--paper", action="store_true",
                        help="write the PDF (through pgf, which keeps the minus signs) to paper_outputs/Figures/heldout_fits.pdf "
                             "instead of the PNG")
    arguments = parser.parse_args()

    if arguments.paper:
        save_paper_pdf(arguments.scheme)
    elif arguments.scheme == "all":
        for scheme_name in colors.SCHEMES:
            save_figure(scheme_name, OUTPUT_PATH.with_name(f"{OUTPUT_PATH.name}_{scheme_name}.png"))
    else:
        save_figure(arguments.scheme, OUTPUT_PATH.with_suffix(".png"))


def save_figure(scheme_name, output_file):
    '''
    Draw the figure in one colour scheme and save it as PNG.

    Parameters
    ----------

    scheme_name     ::   str or None
                         key of colors.SCHEMES; None selects colors.ACTIVE_SCHEME

    output_file     ::   pathlib.Path
                         PNG file to write

    Returns
    -------
    None
    '''
    # all six rows (MODEL_KEYS), 200 dpi for review
    figure = draw_figure(MODEL_KEYS, colors.scheme(scheme_name))
    figure.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(output_file)


def save_paper_pdf(scheme_name):
    '''
    Draw the figure in one colour scheme and write the paper's PDF copy, PAPER_PDF
    (paper_outputs/Figures/heldout_fits.pdf).

    Parameters
    ----------

    scheme_name     ::   str or None
                         key of colors.SCHEMES; None selects colors.ACTIVE_SCHEME

    Returns
    -------
    None
    '''
    # the paper rows (PAPER_MODEL_KEYS), saved through the pgf backend with pdflatex at 500 dpi
    figure = draw_figure(PAPER_MODEL_KEYS, colors.scheme(scheme_name))
    with mpl.rc_context(PGF_SETTINGS):
        figure.savefig(PAPER_PDF, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
    plt.close(figure)
    print(PAPER_PDF)


if __name__ == "__main__":
    main()
