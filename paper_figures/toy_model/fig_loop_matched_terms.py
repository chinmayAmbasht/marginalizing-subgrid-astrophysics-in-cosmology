"""
Rank 1 and the toy model, both scored as the per-box loop scores rank 1 (loop_matched_fits.py), for one held-out box,
term by term (by default the SIMBA box of the money plot; Paul Tol's bright colours, after Wong 2011). This script
draws the paper's toy-model figure (Sec. V B).

The two forms share their coefficient names, so the terms pair one to one:
    A, k0    rank 1 u term -D W_4(u)[A + 1.15 V_1(u)]          toy ejection    -A D W_4(u)
    E, k1    rank 1 E part  E omega_b x^2/(1+x^6)^(1/3)          toy core        +E f_b W(k D-tilde^0.91 / k1)
    C        rank 1 C part -C D^3/omega_b^2 x^2/(1+x^6)^(1/3)    toy condensation +C f_b W(k / k_cond)
    fixed    rank 1 -0.72 D q^(1/2) V_1[(k/5)^4]                toy inner       -g D W_4(k / k_in)
E and k1 are the per-box MAP values, A, C, k0 their conditional prior means (the loop's R = {k1, E}); with --all-free
all five coefficients are per-box MAP values. With --toy-v2-no-condensation (the paper's toy model) the toy core and
condensation become the far step E omega_b G(1.18 x) and its depletion part C D G(1.18 x), G(y) = 1 - exp(-y^2).

Default layout. Top panel: the box's S with error bars sqrt(diag C_fit^(-j)), the covariance of the loop's likelihood
for that box (C_fv^(-j)/h + V_bcemu; the bins are correlated, median correlation ~0.7), and rank 1 and the toy model at
their MAP. Bottom panel: each toy term minus its rank-1 partner, divided by sqrt(diag C_fit^(-j)), one colour per pair,
and the difference of the totals (dashed), over the +-1 band. The box is the held-out SIMBA box of the money plot
(box 835), or for another suite (--suite) the box with the median S at k = 9.92 h/Mpc.

Pair-grid layout (--pair-grid, or --horizontal for the paper's two-column version): the comparison panel, with error
bars sqrt(diag C_fv,j) of the suite's own CV boxes, plus a 2 x 2 grid with one small panel per term pair, rank 1 solid
and the toy model dashed.

Command-line options of this script (the toy-variant flags are read by loop_matched_fits.py, imported below):
    --suite <name>   suite of the box (default SIMBA, the money plot's suite)
    --over-truth, --over-toy, --over-rank1
                     divide the bottom panel by |S_true|, |S_toy| or |S_rank1| instead of sqrt(diag C_fit^(-j))
    --pair-grid, --horizontal
                     the pair-grid layout (vertical one-column or horizontal two-column)
    --paper <pdf>    also save the paper PDF
    --all-free, --multistart, --toy-v2-no-condensation, ...   select the input files (see loop_matched_fits.py)

Where it sits in the pipeline:
    reads   toy_model/loop_matched/{T64,<toy key>}<suffix>_boxes.npz and toy_model/loop_matched/error_bars.npz
            (both written by loop_matched_fits.py), cfit_engine/out/money_plot_predictions.json (the money-plot box)
    writes  toy_model/loop_matched_terms<variant><suffix><suite><layout>.png; with --paper <pdf path> also the paper
            PDF through pdflatex (pgf backend, which keeps the usetex minus signs) at 500 dpi
Run from the repository root:  python paper_figures/toy_model/fig_loop_matched_terms.py
Paper figure (the toy model v2 of Sec. V B, no separate condensation term, key toy_v2_nocond,
PNG loop_matched_terms_toy_v2_allfree_Swift-EAGLE_pair_grid_horizontal.png):
    ... fig_loop_matched_terms.py --toy-v2-no-condensation --all-free --suite Swift-EAGLE --horizontal \
        --paper "paper_outputs/Figures/toy_model_terms_v4.pdf"
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # draw to files only, no display needed
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
import numpy as np

TOY_MODEL_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT   = TOY_MODEL_DIR.parents[1]                  # the repository root
sys.path.insert(0, str(TOY_MODEL_DIR))
sys.path.insert(0, str(REPOSITORY_ROOT))
from rank1_form import DEFICIT_PIVOT, FIXED_HIGH_K_WEIGHT, FIXED_U_AMPLITUDE, HIGH_K_PIVOT, saturating, window  # noqa: E402
import core.data.camels_inputs as camels_inputs                 # noqa: E402
# importing loop_matched_fits parses the same command-line flags, so the toy variant and the input files match the run
# that wrote them (the import also loads the engine, but no fit is run)
from loop_matched_fits import (CONDENSATION_WAVENUMBER, CORE_OMEGA_B, CORE_POWER, INNER_AMPLITUDE,   # noqa: E402
                               INNER_WAVENUMBER, MARGINALIZED, SET_SUFFIX, TOY_KEY, TWO_STEP,
                               PAPER_TOY, EJECTION_WINDOW_POWER, TOY_V2, TOY_V2_DEPTH,
                               TOY_V2_NO_CONDENSATION, FAR_GAUSSIAN_SCALE)
import core.figures.panelspec as panel_style            # noqa: E402  font size FS, k label, suite names

#####################################################################
# Settings
#####################################################################
INPUT_DIR        = TOY_MODEL_DIR / "loop_matched"
PAPER_DPI        = 500                            # every paper figure at 500 dpi
# pgf backend settings for the paper PDF: pdflatex with the paper's maths packages, matplotlib's own fonts off
PGF_SETTINGS     = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                    "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}
PAPER_FILE       = Path(sys.argv[sys.argv.index("--paper") + 1]) if "--paper" in sys.argv else None
# the loop's sqrt(diag C_fit^(-j)) per box (written by loop_matched_fits.py --error-bars)
ERROR_FILE       = INPUT_DIR / "error_bars.npz"
# the toy variant follows the flags of loop_matched_fits.py (--core-omega-b, --two-step, ...); this maps its key to
# the part of the PNG name that names the variant
VARIANT_SUFFIX   = {"toy": "", "toy_omegab": "_core_omegab", "toy_twostep": "_two_step",
                    "toy_paper": "_paper_toy", "toy_v2": "_toy_v2_condensation", "toy_v2_depth": "_toy_v2_depth",
                    "toy_v2_nocond": "_toy_v2"}[TOY_KEY]
# --suite <name>; default SIMBA, the money plot's suite
SUITE            = sys.argv[sys.argv.index("--suite") + 1] if "--suite" in sys.argv else "SIMBA"
SUITE_SUFFIX     = "" if SUITE == "SIMBA" else f"_{SUITE}"
# --over-truth: lower panel divided by |S_true| instead of sqrt(C_fit)
OVER_TRUTH       = "--over-truth" in sys.argv
OVER_TOY         = "--over-toy" in sys.argv     # divide by |S_toy|
OVER_RANK_ONE    = "--over-rank1" in sys.argv   # rank 1 is what is interpreted
RELATIVE         = OVER_TRUTH or OVER_TOY or OVER_RANK_ONE   # relative versions draw no C_fit band
# --pair-grid:
# the lower panel becomes a 2 x 2 grid, one small panel per term pair, rank 1 solid and toy dashed
PAIR_GRID        = "--pair-grid" in sys.argv or "--horizontal" in sys.argv
HORIZONTAL       = "--horizontal" in sys.argv
# part of the PNG name that names the layout
NORMALIZE_SUFFIX = ("_pair_grid_horizontal" if HORIZONTAL else "_pair_grid" if PAIR_GRID else "_over_truth" if OVER_TRUTH else "_over_toy" if OVER_TOY
                    else "_over_rank1" if OVER_RANK_ONE else "")
PAIR_GRID_SIZE   = (3.4, 5.3)            # inches; PRX one-column width
PAIR_GRID_HEIGHTS = [1.35, 0.8, 0.8]     # comparison panel, two rows of term panels
HORIZONTAL_SIZE  = (7.0, 3.2)            # inches; PRX two-column width: comparison left, 2 x 2 term grid right
HORIZONTAL_WIDTHS = [1.5, 1.0, 1.0]      # comparison panel, two columns of term panels
# titles of the small term panels (pair name -> text written inside the panel)
PAIR_GRID_TITLES = {"ejection": r"near rearrangement ($A$, $k_0$)", "core": r"far ejection ($E$, $k_1$)",
                    # rank 1's C term is an outward step, only the toy's C term is a condensation
                    "condensation": "$C$ term (rank 1: outward step;\ntoy model: condensation)",
                    "inner": r"inner rearrangement (fixed)"}
if TOY_V2_NO_CONDENSATION:
    # the C term of toy v2 is the far step's depletion part, C D G(1.18 x),
    # like for like with rank 1's -C D^3/omega_b^2 X(x)
    PAIR_GRID_TITLES["condensation"] = r"far ejection, depletion part ($C$)"
TINY_FONT        = panel_style.FS - 2.5
FIGURE_FILE      = TOY_MODEL_DIR / f"loop_matched_terms{VARIANT_SUFFIX}{SET_SUFFIX}{SUITE_SUFFIX}{NORMALIZE_SUFFIX}.png"
LINE_MARGIN      = 1.3                   # y range of the --over-truth panel: this factor times the largest |line|
MONEY_PLOT_BOX_FILE = REPOSITORY_ROOT / "cfit_engine" / "out" / "money_plot_predictions.json"   # suite, box_row
LAST_BIN        = -1                     # index of the last k node, k = 9.92 h/Mpc
SUM_TOLERANCE    = 1e-6                  # |sum of terms - engine prediction|
K_TICKS          = [0.5, 1, 2, 5, 10]    # h/Mpc
FIGURE_SIZE      = (3.4, 4.6)            # inches; PRX one-column width
ROW_HEIGHTS      = [1.15, 1.0]
SMALL_FONT       = panel_style.FS - 1.5
DATA_COLOR       = "0.45"
ERROR_BAND_COLOR = "0.9"                 # +-1 sigma of the loop's likelihood, lower panel
LEGEND_FONT      = panel_style.FS - 2.5  # in-panel legend of the lower panel
LEGEND_HEADROOM  = 0.30                  # extra y range above the lower panel's data, as a fraction of its span
TICK_STYLE       = {"xtick.top": True, "ytick.right": True, "xtick.direction": "in", "ytick.direction": "in",
                    "ytick.minor.visible": True}
# Paul Tol's "bright" colour-blind-safe palette (personal.sron.nl/~pault)
TOL_BLUE, TOL_GREEN, TOL_RED, TOL_YELLOW, TOL_PURPLE = "#4477aa", "#228833", "#ee6677", "#ccbb44", "#aa3377"
# IBM colour-blind-safe palette (Fig. 1a of the paper); for the term grids
IBM_BLUE, IBM_PURPLE, IBM_MAGENTA, IBM_ORANGE, IBM_YELLOW = "#648fff", "#785ef0", "#dc267f", "#fe6100", "#ffb000"
USE_IBM          = PAIR_GRID
TOY_COLOR        = IBM_YELLOW if USE_IBM else TOL_PURPLE
# term pair -> (colour, legend label); the order of this dict is the order of the pairs everywhere below
PAIR_STYLE = {"ejection":     (IBM_BLUE if USE_IBM else TOL_BLUE,     r"ejection ($A$, $k_0$)"),
              "core":         (IBM_PURPLE if USE_IBM else TOL_GREEN,  r"far ejection ($E$, $k_1$)" if TWO_STEP
                                                                      else r"core ($E$, $k_1$)"),
              "condensation": (IBM_ORANGE if USE_IBM else TOL_RED,    r"condensation ($C$)"),
              "inner":        (IBM_MAGENTA if USE_IBM else TOL_YELLOW, r"inner (fixed)")}
if TOY_V2_NO_CONDENSATION:
    PAIR_STYLE["condensation"] = (PAIR_STYLE["condensation"][0], r"far depletion ($C$)")


def rank_one_pairs(k_values, deficit, halo_fraction, cosmic_fraction, coefficients):
    '''
    Rank 1 split into the four pieces that pair with the toy terms (its x term split into the E and C parts).

    Parameters
    ----------
    k_values        ::   numpy.ndarray
                         (16,) h/Mpc
    deficit, halo_fraction, cosmic_fraction :: float
                         D, f_b, omega_b of the box
    coefficients    ::   dict
                         native A, C, E, k0, k1

    Returns
    -------
    terms           :   dict
                         pair name -> (16,) contribution to S; the four add up to rank 1's S
    '''
    # Scaled wavenumbers of Eq. (rank1) and the shared shape X(x) = x^2 / (1 + x^6)^(1/3) of the E and C parts
    u_scaled = k_values / coefficients["k0"] * np.sqrt(deficit / halo_fraction)
    x_scaled = k_values * (deficit / DEFICIT_PIVOT) ** 0.75 / coefficients["k1"]
    x_window = x_scaled ** 2 / (1.0 + x_scaled ** 6) ** (1.0 / 3.0)
    retention = halo_fraction / cosmic_fraction                     # q = f_b / omega_b
    return {"ejection":     -deficit * window(u_scaled, 4) * (coefficients["A"]
                                                              + FIXED_U_AMPLITUDE * saturating(u_scaled, 1)),
            "core":         coefficients["E"] * cosmic_fraction * x_window,
            "condensation": -coefficients["C"] * deficit ** 3 / cosmic_fraction ** 2 * x_window,
            "inner":        (-FIXED_HIGH_K_WEIGHT * deficit * np.sqrt(retention)
                             * saturating((k_values / HIGH_K_PIVOT) ** 4, 1))}


def toy_pairs(k_values, deficit, halo_fraction, cosmic_fraction, coefficients):
    '''
    The four terms of the loop-form toy model (the expression of loop_matched_fits.py, term by term).

    Three branches: toy v2 without condensation (Gaussian far step on E omega_b + C D), toy v2 and its depth variant
    (--toy-v2, --toy-v2-depth: Gaussian far step on E (omega_b + D) and a condensation term), and the W-window forms
    of the default, --core-omega-b, --two-step and --paper-toy variants. main() checks that the four terms add up to
    the engine's MAP prediction.

    Parameters
    ----------
    k_values        ::   numpy.ndarray
                         (16,) h/Mpc
    deficit, halo_fraction, cosmic_fraction :: float
                         D, f_b, omega_b of the box
    coefficients    ::   dict
                         native A, C, E, k0, k1

    Returns
    -------
    terms           :   dict
                         pair name -> (16,) contribution to S
    '''
    # Scaled wavenumbers of the near ejection (u) and of the core or far step
    core_fraction = cosmic_fraction if CORE_OMEGA_B else halo_fraction
    u_scaled    = k_values / coefficients["k0"] * np.sqrt(deficit / halo_fraction)
    core_scaled = k_values * (deficit / DEFICIT_PIVOT) ** CORE_POWER / coefficients["k1"]
    inner_term = -INNER_AMPLITUDE * deficit * window(k_values / INNER_WAVENUMBER, 4)   # fixed, as rank 1's k^4 term
    if TOY_V2_NO_CONDENSATION:
        # toy v2 without condensation: E omega_b and C D share the Gaussian far-step window G(1.18 x)
        far_scaled      = k_values * (deficit / DEFICIT_PIVOT) ** 0.75 / coefficients["k1"]
        gaussian_window = 1.0 - np.exp(-(FAR_GAUSSIAN_SCALE * far_scaled) ** 2)   # Gaussian ejected-gas profile
        return {"ejection":     -coefficients["A"] * deficit * window(u_scaled, 4),
                "core":         coefficients["E"] * cosmic_fraction * gaussian_window,
                "condensation": coefficients["C"] * deficit * gaussian_window,
                "inner":        inner_term}
    if TOY_V2:
        # toy v2 (--toy-v2): W_4 near ejection, Gaussian far step E (omega_b + D) G(1.18 x) with x on D-tilde^(3/4),
        # condensation C f_b W(k / k_cond) and the fixed inner term
        far_scaled      = k_values * (deficit / DEFICIT_PIVOT) ** 0.75 / coefficients["k1"]
        gaussian_window = 1.0 - np.exp(-(FAR_GAUSSIAN_SCALE * far_scaled) ** 2)   # Gaussian ejected-gas profile
        ejection_depth  = coefficients["A"]                                       # depth of the near ejection
        if TOY_V2_DEPTH:
            # --toy-v2-depth: rank 1's depth growth, -D W_4(u) [A + 1.15 V_1(u)]
            ejection_depth = coefficients["A"] + FIXED_U_AMPLITUDE * saturating(u_scaled, 1)
        condensation_window = window(k_values / CONDENSATION_WAVENUMBER, 2)
        return {"ejection":     -ejection_depth * deficit * window(u_scaled, 4),
                "core":         coefficients["E"] * (cosmic_fraction + deficit) * gaussian_window,
                "condensation": coefficients["C"] * halo_fraction * condensation_window,
                "inner":        inner_term}
    return {"ejection":     -coefficients["A"] * deficit * window(u_scaled, EJECTION_WINDOW_POWER),
            "core":         coefficients["E"] * core_fraction * window(core_scaled, 2),
            "condensation": coefficients["C"] * halo_fraction * window(k_values / CONDENSATION_WAVENUMBER, 2),
            "inner":        inner_term}


def box_record(boxes, index):
    '''
    Features and MAP coefficients of one box of SUITE.

    Parameters
    ----------
    boxes           ::   numpy.lib.npyio.NpzFile
                         <key>_boxes.npz
    index           ::   int
                         position among the suite's complete boxes

    Returns
    -------
    record          :   dict
                         D, f_b, omega_b (float), truth and map ((16,) S), box_row (int, row in the suite block),
                         coefficients (dict of native MAP coefficients)
    '''
    prefix = f"{SUITE}__"
    # keys "<suite>__coefficient_<name>" -> {name: value}
    coefficients = {name.split("coefficient_")[1]: float(boxes[name][index])
                    for name in boxes.files if name.startswith(prefix + "coefficient_")}
    return {"D": float(boxes[prefix + "D"][index]), "f_b": float(boxes[prefix + "f_b"][index]),
            "omega_b": float(boxes[prefix + "omega_b"][index]), "truth": boxes[prefix + "truth"][index],
            "map": boxes[prefix + "map"][index], "box_row": int(boxes[prefix + "box_row"][index]),
            "coefficients": coefficients}


def median_box(boxes):
    '''
    Position of the box of SUITE whose S at the last k bin is the median of the suite (the rule of the rank-1 term
    figure of an earlier engine version, not part of this release).

    Parameters
    ----------
    boxes           ::   numpy.lib.npyio.NpzFile
                         <key>_boxes.npz

    Returns
    -------
    index           :   int
                         position among the suite's complete boxes
    '''
    last_bin = boxes[f"{SUITE}__truth"][:, LAST_BIN]                # S(k = 9.92 h/Mpc) of every box of the suite
    return int(np.argmin(np.abs(last_bin - np.median(last_bin))))


def money_plot_box(boxes):
    '''
    Position of the money plot's held-out box among the complete boxes of SUITE.

    Parameters
    ----------
    boxes           ::   numpy.lib.npyio.NpzFile
                         <key>_boxes.npz

    Returns
    -------
    index           :   int
                         position among the suite's complete boxes
    '''
    # money_plot_predictions.json names the money plot's box by suite and block row (SIMBA, row 835)
    summary = json.loads(MONEY_PLOT_BOX_FILE.read_text())
    assert summary["suite"] == SUITE, f"the money plot shows {summary['suite']}"
    matches = np.where(boxes[f"{SUITE}__box_row"] == summary["box_row"])[0]
    assert len(matches) == 1, "money-plot box not found once"
    return int(matches[0])


def format_axis(axis, is_bottom_row):
    '''
    Log k, a dotted zero line, k labels only on the bottom row.

    Parameters
    ----------
    axis            ::   matplotlib.axes.Axes
                         the panel
    is_bottom_row   ::   bool
                         whether the panel is the bottom one
    '''
    axis.axhline(0, color="0.6", lw=0.4, ls=":", zorder=1)
    axis.set_xscale("log")
    axis.set_xticks(K_TICKS, [f"{tick:g}" for tick in K_TICKS])
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())      # no minor ticks between the labelled k values
    if is_bottom_row:
        axis.set_xlabel(panel_style.K_LABEL)
    else:
        axis.tick_params(labelbottom=False)


def draw_pair_grid(pair_axes, k_values, rank_terms, toy_terms):
    '''
    One small panel per term pair: the rank-1 term (solid) and its toy-model partner (dashed), in the pair's colour.

    Parameters
    ----------
    pair_axes       ::   list of matplotlib.axes.Axes
                         four panels, row by row
    k_values        ::   numpy.ndarray
                         (16,) h/Mpc
    rank_terms, toy_terms :: dict
                         pair name -> (16,) contribution to S
    '''
    # panels 0 and 1 form the top row of the grid, 2 and 3 the bottom row; panels 0 and 2 are the left column
    for position, (axis, name) in enumerate(zip(pair_axes, PAIR_STYLE)):
        colour = PAIR_STYLE[name][0]
        axis.plot(k_values, rank_terms[name], color=colour, lw=1.4, zorder=3)
        axis.plot(k_values, toy_terms[name], color=colour, lw=1.4, ls="--", zorder=3)
        is_bottom_row = position >= 2
        format_axis(axis, is_bottom_row)
        # lower left, where every term is still near zero
        axis.text(0.04, 0.05, PAIR_GRID_TITLES[name], transform=axis.transAxes, fontsize=TINY_FONT, va="bottom",
                  ha="left")
        axis.tick_params(labelsize=TINY_FONT)
        if position % 2 == 0:
            axis.set_ylabel(r"term of $\mathcal{S}$", fontsize=TINY_FONT)
        else:
            axis.tick_params(labelleft=False)               # the y axis is shared
        if is_bottom_row:
            axis.xaxis.label.set_size(TINY_FONT)
    # one legend for the line styles, in the last panel
    style_handles = [plt.Line2D([], [], color="0.3", lw=1.4), plt.Line2D([], [], color="0.3", lw=1.4, ls="--")]
    pair_axes[-1].legend(style_handles, ["rank 1", "toy model"], loc="center right", frameon=False,
                         fontsize=TINY_FONT, handlelength=1.6, labelspacing=0.2, borderaxespad=0.3)


def main():
    '''
    Draw the comparison and the paired terms for the chosen box.

    Steps: load both forms' per-box fits, pick the box, split both MAP curves into their four paired terms (checked
    to add up to the stored MAP curves), print each form's chi^2 r^T C_fit^-1 r, then draw either the pair-grid layout
    or the default two-panel layout.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    panel_style.style()
    plt.rcParams.update(TICK_STYLE)
    import core.common.config as config
    # Per-box fits of rank 1 and of the toy model (same boxes, same order)
    k_values   = np.asarray(config.K_GRID)                               # (16,) h/Mpc
    rank_boxes = np.load(INPUT_DIR / f"T64{SET_SUFFIX}_boxes.npz")
    toy_boxes  = np.load(INPUT_DIR / f"{TOY_KEY}{SET_SUFFIX}_boxes.npz")
    assert np.array_equal(rank_boxes[f"{SUITE}__box_row"], toy_boxes[f"{SUITE}__box_row"])
    index  = money_plot_box(toy_boxes) if SUITE == "SIMBA" else median_box(toy_boxes)

    # Split both MAP curves into the paired terms and check that the terms add up to the engine's predictions
    rank_one = box_record(rank_boxes, index)
    toy      = box_record(toy_boxes, index)
    rank_terms = rank_one_pairs(k_values, rank_one["D"], rank_one["f_b"], rank_one["omega_b"], rank_one["coefficients"])
    toy_terms  = toy_pairs(k_values, toy["D"], toy["f_b"], toy["omega_b"], toy["coefficients"])
    assert np.max(np.abs(sum(rank_terms.values()) - rank_one["map"])) < SUM_TOLERANCE, "rank-1 terms do not add up"
    assert np.max(np.abs(sum(toy_terms.values()) - toy["map"])) < SUM_TOLERANCE, "toy terms do not add up"
    # The box's C_fit^(-j), rebuilt from the stored sigma and correlation, and each form's chi^2 against it
    errors     = np.load(ERROR_FILE)
    error_row  = int(np.where(errors[f"{SUITE}__box_row"] == rank_one["box_row"])[0][0])
    sigma      = errors[f"{SUITE}__sigma"][error_row]                     # (16,) sqrt(diag C_fit^(-j))
    covariance = errors[f"{SUITE}__correlation"][error_row] * np.outer(sigma, sigma)    # (16, 16)
    for label, prediction in (("rank 1", rank_one["map"]), ("toy model", toy["map"])):
        residual = prediction - rank_one["truth"]
        # np.linalg.solve gives C^-1 r without forming the inverse
        print(f"{label}: r^T C_fit^-1 r = {residual @ np.linalg.solve(covariance, residual):.2f} (16 bins)")

    # Figure layout: horizontal pair grid (paper), vertical pair grid, or the default two panels
    if HORIZONTAL:
        figure    = plt.figure(figsize=HORIZONTAL_SIZE, layout="constrained")
        grid      = figure.add_gridspec(2, 3, width_ratios=HORIZONTAL_WIDTHS)
        sum_axis  = figure.add_subplot(grid[:, 0])                         # comparison panel spans both rows
        first_pair_axis = figure.add_subplot(grid[0, 1], sharex=sum_axis)
        # the other three term panels share k with the comparison panel and the y axis with the first term panel
        pair_axes = [first_pair_axis] + [figure.add_subplot(grid[position // 2, 1 + position % 2], sharex=sum_axis,
                                                            sharey=first_pair_axis)
                                         for position in range(1, 4)]
    elif PAIR_GRID:
        figure    = plt.figure(figsize=PAIR_GRID_SIZE, layout="constrained")
        grid      = figure.add_gridspec(3, 2, height_ratios=PAIR_GRID_HEIGHTS)
        sum_axis  = figure.add_subplot(grid[0, :])                         # comparison panel spans both columns
        first_pair_axis = figure.add_subplot(grid[1, 0], sharex=sum_axis)
        pair_axes = [first_pair_axis] + [figure.add_subplot(grid[1 + position // 2, position % 2], sharex=sum_axis,
                                                            sharey=first_pair_axis)
                                         for position in range(1, 4)]
    else:
        figure, (sum_axis, term_axis) = plt.subplots(2, 1, figsize=FIGURE_SIZE, sharex=True, layout="constrained",
                                                     gridspec_kw={"height_ratios": ROW_HEIGHTS})
    # Comparison panel: the box's data, rank 1 and the toy model at their MAP
    # (SIMBA shows the money-plot box)
    box_description = "held-out box" if SUITE == "SIMBA" else "median box"
    data_label      = f"{panel_style.SUITE_TEX[SUITE]} {box_description}" if PAIR_GRID else "held-out box"
    # error bars: in the pair-grid layouts, the suite's
    # own finite-volume covariance C_fv,j (raw, no Hartlap factor); the loss printed above still uses C_fit^(-j)
    data_sigma = errors[f"{SUITE}__sigma_own_finite_volume"] if PAIR_GRID else sigma
    sum_axis.errorbar(k_values, rank_one["truth"], yerr=data_sigma, fmt="o", ms=2.2, lw=0.6, color=DATA_COLOR, zorder=2,
                      label=data_label)
    sum_axis.plot(k_values, rank_one["map"], color="black", lw=1.4, zorder=3, label="rank 1")
    sum_axis.plot(k_values, toy["map"], color=TOY_COLOR, lw=1.4, ls="--", zorder=3, label="toy model")
    sum_axis.legend(loc="lower left", frameon=False, fontsize=SMALL_FONT, handlelength=1.8)
    retained_share = rank_one["f_b"] / rank_one["omega_b"]                  # q = f_b / omega_b
    if PAIR_GRID:
        # clear of the dotted zero line
        sum_axis.text(0.95, 0.86, rf"$D={rank_one['D']:.3f}$" "\n" rf"$q={retained_share:.2f}$",
                      transform=sum_axis.transAxes, fontsize=SMALL_FONT, va="top", ha="right", linespacing=1.3)
    else:
        sum_axis.text(0.95, 0.93, rf"$D={rank_one['D']:.3f}$" "\n" rf"$q={retained_share:.2f}$",
                      transform=sum_axis.transAxes, fontsize=SMALL_FONT, va="top", ha="right")
        sum_axis.set_title(panel_style.SUITE_TEX[SUITE], fontsize=panel_style.FS)
    sum_axis.set_ylabel(r"$\mathcal{S}(k)$")
    if PAIR_GRID:
        format_axis(sum_axis, is_bottom_row=HORIZONTAL)     # vertical: k is labelled on the small panels below
        draw_pair_grid(pair_axes, k_values, rank_terms, toy_terms)
        save_and_report(figure, rank_one, toy, rank_terms, toy_terms)
        return
    format_axis(sum_axis, is_bottom_row=False)

    # Default layout, lower panel: toy term minus its rank-1 partner
    # in units of the loop's error, (S_toy - S_rank 1) / sqrt(diag C_fit), or with --over-truth
    # relative to the true suppression, (S_toy - S_rank 1) / |S_true|, with the error band scaled the same way
    if OVER_TRUTH:
        normalizer, normalizer_label = np.abs(rank_one["truth"]), r"|\mathcal{S}_\mathrm{true}|"
    elif OVER_TOY:
        normalizer, normalizer_label = np.abs(toy["map"]), r"|\mathcal{S}_\mathrm{toy}|"
    elif OVER_RANK_ONE:
        normalizer, normalizer_label = np.abs(rank_one["map"]), r"|\mathcal{S}_\mathrm{rank\,1}|"
    else:
        normalizer, normalizer_label = sigma, r"\sqrt{C_\mathrm{fit}}"
    # one difference curve per pair, then the difference of the totals (last entry)
    differences = [(toy_terms[name] - rank_terms[name]) / normalizer for name in PAIR_STYLE]
    differences.append((toy["map"] - rank_one["map"]) / normalizer)
    if not RELATIVE:                       # no C_fit band in the relative versions
        term_axis.axhspan(-1.0, 1.0, color=ERROR_BAND_COLOR, lw=0, zorder=1)            # +-1 in units of sqrt(C_fit)
    # zip stops after the four pairs, so the total is drawn separately (black dashed)
    for difference, (colour, _) in zip(differences, PAIR_STYLE.values()):
        term_axis.plot(k_values, difference, color=colour, lw=1.3, zorder=3)
    term_axis.plot(k_values, differences[-1], color="black", lw=1.4, ls="--", zorder=4)
    if RELATIVE:
        largest = LINE_MARGIN * max(np.max(np.abs(difference)) for difference in differences)
        term_axis.set_ylim(-largest, largest)
    term_axis.set_ylabel(rf"$(\mathcal{{S}}_\mathrm{{toy}}-\mathcal{{S}}_\mathrm{{rank\,1}})/{normalizer_label}$")
    format_axis(term_axis, is_bottom_row=True)

    # Legend of the lower panel: one entry per pair colour, the total and (in units of sqrt(C_fit)) the +-1 band
    colour_handles = [plt.Line2D([], [], color=colour, lw=1.3) for colour, _ in PAIR_STYLE.values()]
    sum_handles    = [plt.Line2D([], [], color="black", lw=1.4, ls="--")]
    sum_labels     = [r"total"]
    if not RELATIVE:
        sum_handles.append(matplotlib.patches.Patch(color=ERROR_BAND_COLOR, lw=0))
        sum_labels.append(r"$\pm1$")
    # headroom above the band holds it
    lower_limit, upper_limit = term_axis.get_ylim()
    term_axis.set_ylim(lower_limit, upper_limit + LEGEND_HEADROOM * (upper_limit - lower_limit))
    term_axis.legend(colour_handles + sum_handles,
                     [label for _, label in PAIR_STYLE.values()] + sum_labels,
                     loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
                     fancybox=False, fontsize=LEGEND_FONT, handlelength=1.4,
                     columnspacing=0.8, labelspacing=0.25, borderaxespad=0.3)

    save_and_report(figure, rank_one, toy, rank_terms, toy_terms)


def save_and_report(figure, rank_one, toy, rank_terms, toy_terms):
    '''
    Save the figure and print the box, the MAP coefficients and the terms at the last k bin.

    The PNG is saved at 300 dpi; with --paper the same figure is also saved as a PDF through the pgf backend
    (pdflatex) at PAPER_DPI.

    Parameters
    ----------
    figure          ::   matplotlib.figure.Figure
                         the figure
    rank_one, toy   ::   dict
                         box records (box_record) of rank 1 and the toy model
    rank_terms, toy_terms :: dict
                         pair name -> (16,) contribution to S
    '''
    retained_share = rank_one["f_b"] / rank_one["omega_b"]                  # q = f_b / omega_b
    figure.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")
    if PAPER_FILE is not None:
        with matplotlib.rc_context(PGF_SETTINGS):
            figure.savefig(PAPER_FILE, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
        print("saved", PAPER_FILE)
    plt.close(figure)
    print(f"{SUITE} box {rank_one['box_row']}: D {rank_one['D']:.3f} q {retained_share:.2f}")
    print("rank 1 coefficients", {name: round(value, 3) for name, value in rank_one["coefficients"].items()})
    print("toy    coefficients", {name: round(value, 3) for name, value in toy["coefficients"].items()})
    for name in PAIR_STYLE:
        print(f"  {name:13s} rank 1 {rank_terms[name][LAST_BIN]:+.4f}  toy {toy_terms[name][LAST_BIN]:+.4f}")
    print(f"  total         rank 1 {rank_one['map'][LAST_BIN]:+.4f}  toy {toy['map'][LAST_BIN]:+.4f}  "
          f"data {rank_one['truth'][LAST_BIN]:+.4f}")
    print("saved", FIGURE_FILE)


if __name__ == "__main__":
    main()
