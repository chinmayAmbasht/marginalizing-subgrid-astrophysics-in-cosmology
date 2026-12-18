"""
Toy model against rank 1 for one typical held-out box per suite, with the terms of the toy model. A supporting figure
of the toy-model study, laid out as a comparison row and a terms row; SIMBA only, in the IBM colour scheme, at the
held-out box of the money plot: SIMBA box 835, D = 0.080, q = 0.22.

The toy model is the 8-constant variant of fit_toy_model.py: ejected mass on a W_4 window, core, inner W_4 and
condensation, fitted to rank 1 on all 3726 held-out boxes. Its S is 2 du + du^2, so the bottom row draws each linear
term as 2 x (term) and the quadratic piece as du^2; the five bottom curves add up to the dashed toy-model curve on top.
The top row draws rank 1 at the mean of its fold means (the curve the toy model was fitted to) and the box's S with
error bars sqrt(diag C_fv,j), the raw finite-volume scatter of the suite's own CV boxes (the file stores
sqrt(diag C_fv,j / h); the script multiplies by sqrt(h), h the Hartlap factor). The box is the held-out SIMBA box of the
money plot (cfit_engine/out/money_plot_predictions.json; the script checks that its S matches).

Where it sits in the pipeline:
    reads   toy_model/box_features.npz (stage_box_features.py), toy_model/toy_model_fit.json (fit_toy_model.py),
            coefficients/rank1_fold_coefficients.json, finite_volume_loss/sigma_k_hartlap.json,
            cfit_engine/out/money_plot_predictions.{json,npz}
    writes  toy_model/toy_terms_by_suite.png (SIMBA only)
Run from the repository root:  python paper_figures/toy_model/fig_toy_terms_by_suite.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # draw to files only, no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

TOY_MODEL_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT   = TOY_MODEL_DIR.parents[1]                    # the repository root
sys.path.insert(0, str(TOY_MODEL_DIR))
sys.path.insert(0, str(REPOSITORY_ROOT))
from fit_toy_model import VARIANTS, toy_terms             # noqa: E402
from rank1_form import rank_one_terms                      # noqa: E402
import core.data.camels_inputs as camels_inputs                 # noqa: E402
import core.figures.panelspec as panel_style            # noqa: E402  font size FS, k label, suite names

#####################################################################
# Settings
#####################################################################
FEATURE_FILE     = TOY_MODEL_DIR / "box_features.npz"
FIT_FILE         = TOY_MODEL_DIR / "toy_model_fit.json"
COEFFICIENT_FILE = TOY_MODEL_DIR.parent / "coefficients" / "rank1_fold_coefficients.json"
# per-suite sqrt(diag C_fv,j / h) of S ("per_suite") and the Hartlap factor h ("hartlap_h" = 9/26)
ERROR_FILE       = REPOSITORY_ROOT / "finite_volume_loss" / "sigma_k_hartlap.json"
MONEY_PLOT_BOX_FILE = REPOSITORY_ROOT / "cfit_engine" / "out" / "money_plot_predictions.json"   # suite, box_row
FIGURE_FILE      = TOY_MODEL_DIR / "toy_terms_by_suite.png"
SHOWN_VARIANT    = "W4 ejection + core + inner W4 + condensation"   # a key of VARIANTS in fit_toy_model.py
LAST_BIN         = -1                    # k = 9.92 h/Mpc
LINEAR_FACTOR    = 2.0                   # S = 2 du + du^2: each linear term enters S twice
K_TICKS          = [0.5, 1, 2, 5, 10]    # h/Mpc
SHOWN_SUITES     = ["SIMBA"]
FIGURE_SIZE      = (3.4, 4.4)            # inches; PRX one-column width
ROW_HEIGHTS      = [1.25, 1.0]           # comparison row, terms row
SUM_Y_LIMITS     = (-0.28, 0.02)         # y range of S in the comparison row
TERM_Y_LIMITS    = (-0.18, 0.03)         # y range of the terms row
DATA_COLOR       = "0.45"
# IBM colour-blind-safe palette (Fig. 1a of the paper)
IBM_BLUE, IBM_PURPLE, IBM_MAGENTA, IBM_ORANGE, IBM_YELLOW = "#648fff", "#785ef0", "#dc267f", "#fe6100", "#ffb000"
SMALL_FONT       = panel_style.FS - 1.5
TICK_STYLE       = {"xtick.top": True, "ytick.right": True, "xtick.direction": "in", "ytick.direction": "in",
                    "ytick.minor.visible": True}
# top row: curve -> (colour, line style, line width, legend label)
SUM_STYLE  = {"rank_one":     ("black",   "-",  1.4, r"rank 1"),
              "toy_sum":      (IBM_MAGENTA, "--", 1.4, r"toy model")}
# bottom row: toy term -> (colour, line style, line width, legend label); linear terms enter S as 2 x term
TERM_STYLE = {"ejection_w4":  (IBM_BLUE,   "-", 1.2, r"ejection ($W_4$)"),
              "core":         (IBM_PURPLE, "-", 1.2, r"core"),
              "inner":        (IBM_YELLOW, "-", 1.2, r"inner ($W_4$)"),
              "condensation": (IBM_ORANGE, "-", 1.2, r"condensation"),
              "du_squared":   ("0.5",     ":",  1.2, r"$\delta\tilde u^{2}$")}


def money_plot_box_index(suite, suites, box_rows):
    '''
    Index of the held-out box that the money plot shows, read from the money-plot summary
    cfit_engine/out/money_plot_predictions.json (suite and block row of the box).

    Parameters
    ----------
    suite           ::   str
                         suite name; must be the money plot's suite
    suites          ::   numpy.ndarray
                         (N,) suite of each box
    box_rows        ::   numpy.ndarray
                         (N,) row of each box in its suite's engine block (the suite's LH boxes)

    Returns
    -------
    box_index       :   int
                         row in box_features.npz
    '''
    summary = json.loads(MONEY_PLOT_BOX_FILE.read_text())
    assert summary["suite"] == suite, f"the money plot shows {summary['suite']}, not {suite}"
    matches = np.where((suites == suite) & (box_rows == summary["box_row"]))[0]
    assert len(matches) == 1, "money-plot box not found once in box_features.npz"
    return int(matches[0])


def curves_for_box(box_index, features, toy_parameters, rank_one_coefficients):
    '''
    The toy-model terms (as contributions to S), the toy sum and rank 1 for one box.

    Parameters
    ----------
    box_index       ::   int
                         row in box_features.npz
    features        ::   numpy.lib.npyio.NpzFile
                         box_features.npz
    toy_parameters  ::   dict
                         fitted constants of the shown variant
    rank_one_coefficients :: dict
                         rank-1 coefficients at the mean of the fold means

    Returns
    -------
    curves          :   dict
                         toy term, "du_squared", "toy_sum" or "rank_one" -> (16,) contribution to S
    '''
    # [[box_index]] keeps a length-1 box axis, so the (N, 16) functions return (1, 16) arrays
    k_values        = features["k"]
    deficit         = features["D"][[box_index]]
    halo_fraction   = features["f_b"][[box_index]]
    cosmic_fraction = features["omega_b"][[box_index]]
    term_names      = VARIANTS[SHOWN_VARIANT]

    toy      = toy_terms(toy_parameters, term_names, k_values, deficit, halo_fraction)
    rank_one = rank_one_terms(k_values, deficit, halo_fraction, cosmic_fraction, rank_one_coefficients)

    # [0] drops the box axis; 2 x each linear term + du^2 = S_toy
    curves = {name: LINEAR_FACTOR * toy[name][0] for name in term_names}
    curves["du_squared"] = toy["du"][0] ** 2
    curves["toy_sum"]    = toy["S"][0]
    curves["rank_one"]   = (rank_one["u"] + rank_one["x"] + rank_one["high_k"])[0]
    return curves


def format_axis(axis, y_limits, is_bottom_row):
    '''
    Shared look of every panel: log k, a dotted zero line, k labels only on the bottom row.

    Parameters
    ----------
    axis            ::   matplotlib.axes.Axes
                         the panel
    y_limits        ::   tuple of float
                         (lower, upper) of S
    is_bottom_row   ::   bool
                         whether the panel is in the bottom row
    '''
    axis.axhline(0, color="0.6", lw=0.4, ls=":", zorder=1)
    axis.set_xscale("log")
    axis.set_xticks(K_TICKS, [f"{tick:g}" for tick in K_TICKS])
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())      # no minor ticks between the labelled k values
    axis.set_ylim(*y_limits)
    if is_bottom_row:
        axis.set_xlabel(panel_style.K_LABEL)
    else:
        axis.tick_params(labelbottom=False)


def add_legends(figure, legend_axis):
    '''
    Legend of the comparison row inside its last panel, legend of the terms below the figure.

    Parameters
    ----------
    figure          ::   matplotlib.figure.Figure
                         the figure
    legend_axis     ::   matplotlib.axes.Axes
                         top-row panel that holds the comparison legend
    '''
    # Comparison legend: rank 1, the toy model and the data points
    sum_handles = [plt.Line2D([], [], color=colour, ls=line_style, lw=width)
                   for colour, line_style, width, _ in SUM_STYLE.values()]
    sum_handles.append(plt.Line2D([], [], color=DATA_COLOR, marker="o", ms=2.2, ls="none"))
    sum_names = [label for *_, label in SUM_STYLE.values()] + ["held-out box"]
    legend_axis.legend(sum_handles, sum_names, loc="lower left", frameon=False, fontsize=SMALL_FONT,
                       handlelength=1.8, borderaxespad=0.3)

    # Terms legend, outside the axes below the figure (constrained layout makes room for it)
    term_handles = [plt.Line2D([], [], color=colour, ls=line_style, lw=width)
                    for colour, line_style, width, _ in TERM_STYLE.values()]
    term_names   = [label for *_, label in TERM_STYLE.values()]
    figure.legend(term_handles, term_names, loc="outside lower center", ncol=2, frameon=False, fontsize=SMALL_FONT,
                  handlelength=1.8, columnspacing=1.2)


def main():
    '''
    Top row: the held-out box, rank 1 and the toy model. Bottom row: the terms of the toy model. One column per suite
    of SHOWN_SUITES (SIMBA only, since the box must be the money plot's box).
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Inputs: box features, the toy fit, rank 1's mean fold coefficients and the per-suite error bars
    panel_style.style()
    plt.rcParams.update(TICK_STYLE)
    features              = np.load(FEATURE_FILE, allow_pickle=True)
    toy_parameters        = json.loads(FIT_FILE.read_text())[SHOWN_VARIANT]["parameters"]
    rank_one_coefficients = json.loads(COEFFICIENT_FILE.read_text())["mean_over_folds"]
    errors                = json.loads(ERROR_FILE.read_text())
    k_values              = features["k"]

    figure, axes = plt.subplots(2, len(SHOWN_SUITES), figsize=FIGURE_SIZE, sharex=True, sharey="row",
                                gridspec_kw={"height_ratios": ROW_HEIGHTS}, layout="constrained", squeeze=False)
    for column, suite in enumerate(SHOWN_SUITES):
        sum_axis  = axes[0, column]
        term_axis = axes[1, column]
        # the money plot's box; its truth must equal the S stored with the money plot
        box_index = money_plot_box_index(suite, features["suite"], features["box_row"])
        assert np.allclose(features["truth"][box_index], np.load(MONEY_PLOT_BOX_FILE.with_suffix(".npz"))["truth"])
        curves    = curves_for_box(box_index, features, toy_parameters, rank_one_coefficients)
        # sqrt(diag C_fv,j / h) * sqrt(h) = sqrt(diag C_fv,j), the raw scatter of the suite's CV boxes
        sigma     = np.asarray(errors["per_suite"][suite]) * np.sqrt(errors["hartlap_h"])

        # Top row: data with error bars, rank 1 and the toy sum; bottom row: the toy terms
        sum_axis.errorbar(k_values, features["truth"][box_index], yerr=sigma, fmt="o", ms=2.2, lw=0.6,
                          color=DATA_COLOR, zorder=2)
        for name, (colour, line_style, width, _) in SUM_STYLE.items():
            sum_axis.plot(k_values, curves[name], color=colour, ls=line_style, lw=width, zorder=3)
        for name, (colour, line_style, width, _) in TERM_STYLE.items():
            term_axis.plot(k_values, curves[name], color=colour, ls=line_style, lw=width, zorder=3)
        format_axis(sum_axis, SUM_Y_LIMITS, is_bottom_row=False)
        format_axis(term_axis, TERM_Y_LIMITS, is_bottom_row=True)

        # Suite title and the box's D and q
        sum_axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        deficit        = features["D"][box_index]
        retained_share = features["f_b"][box_index] / features["omega_b"][box_index]   # q = f_b / (Omega_b/Omega_m)
        sum_axis.text(0.95, 0.93, rf"$D={deficit:.3f}$" "\n" rf"$q={retained_share:.2f}$",
                      transform=sum_axis.transAxes, fontsize=SMALL_FONT, va="top", ha="right")
        print(f"{suite:12s} D {deficit:.3f} q {retained_share:.2f}  toy {curves['toy_sum'][LAST_BIN]:+.3f}  "
              f"rank 1 {curves['rank_one'][LAST_BIN]:+.3f}  data {features['truth'][box_index][LAST_BIN]:+.3f}")
    axes[0, 0].set_ylabel(r"$\mathcal{S}(k)$")
    axes[1, 0].set_ylabel(r"term of $\mathcal{S}(k)$")
    add_legends(figure, axes[0, -1])

    figure.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("saved", FIGURE_FILE)


if __name__ == "__main__":
    main()
