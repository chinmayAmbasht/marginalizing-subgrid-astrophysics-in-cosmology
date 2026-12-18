"""
Purpose : show per-box S(k) MAP fits from a single start (the loop's single Nelder-Mead fit) and from the multistart,
          for the held-out boxes where the multistart changed the fit. One row per suite in which it changed any box
          (Astrid: no box changes, so it has no row); columns are the boxes with the largest, the 90th-percentile and
          the median chi^2 drop among the boxes whose chi^2 dropped by more than 0.01. Under each fit, the residuals
          in units of the per-node error bar.
          The chi^2 and the error bars use the box's held-out covariance C_fit^(-j) (chi2_per_box of
          fig_toy_vs_rank1_multistart.py). A suite needs at least three changed boxes to get a row.
Inputs  : loop_matched/<model>_allfree_boxes.npz (single start), loop_matched/<model>_allfree_multistart_boxes.npz,
          loop_matched/error_bars.npz, ../bcemu_comparison/inputs/rank1_3free.npz (k nodes)
          (the loop_matched files are written by loop_matched_fits.py)
Output  : figs/multistart_vs_single_<model>.png; the picked boxes and their chi^2 printed to the terminal
Run     : python paper_figures/toy_model/fig_multistart_vs_single_boxes.py [T64|toy_v2_nocond]
          (from the repository root; default T64)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                              # draw to files only, no display needed
import matplotlib.pyplot as pyplot
import numpy

TOY_MODEL_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(TOY_MODEL_DIRECTORY))
from fig_toy_vs_rank1_multistart import chi2_per_box      # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

FITS_DIRECTORY = TOY_MODEL_DIRECTORY / "loop_matched"
K_NODE_FILE = TOY_MODEL_DIRECTORY.parent / "bcemu_comparison" / "inputs" / "rank1_3free.npz"   # key "k", (16,) h/Mpc
SUITES = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
MODEL_NAMES = {"T64": "rank 1", "toy_v2_nocond": "toy model"}   # command-line model key -> name in the title
CHANGED_CHI2_DROP = 0.01                          # a box counts as changed when its chi^2 drops by more than this
COLUMN_PICKS = [("largest drop", 100), ("90th pct. drop", 90), ("median drop", 50)]   # (title, percentile of drop)
FIT_STYLES = {"single start": {"color": "#999999", "linestyle": "--"},
              "multistart": {"color": "#0072B2", "linestyle": "-"}}


def pick_box(chi2_drop, changed, percentile, already_picked):
    """
    The changed box, not picked yet, whose chi^2 drop is closest to a percentile of the changed boxes' drops.

    The percentile is taken over the changed boxes not picked yet, so the three columns of a row show three
    different boxes.

    Parameters:
        chi2_drop :: numpy.ndarray           -- single-start chi^2 minus multistart chi^2, per box
        changed :: numpy.ndarray             -- bool per box, chi2_drop > CHANGED_CHI2_DROP
        percentile :: float                  -- 0-100; 100 picks the largest drop
        already_picked :: list of int        -- positions picked for earlier columns of the row

    Returns:
        position :: int                      -- position of the box in the per-box arrays
    """
    # candidates: changed boxes that are not shown yet
    changed_positions = numpy.flatnonzero(changed)
    changed_positions = changed_positions[~numpy.isin(changed_positions, already_picked)]
    target = numpy.percentile(chi2_drop[changed_positions], percentile)
    closest = numpy.argmin(numpy.abs(chi2_drop[changed_positions] - target))
    return int(changed_positions[closest])


def draw_box(fit_axes, residual_axes, k_nodes, truth, sigma, prediction_of_fit, chi2_of_fit, title):
    """
    One box: the truth with error bars, both fits on top, residuals / sigma below.

    Parameters:
        fit_axes :: matplotlib Axes          -- upper panel (S and the fits)
        residual_axes :: matplotlib Axes     -- lower panel (residuals), sharing k with fit_axes
        k_nodes :: numpy.ndarray             -- the 16 k nodes [h/Mpc]
        truth :: numpy.ndarray               -- S of the box at the nodes
        sigma :: numpy.ndarray               -- error bar at the nodes, sqrt(diag C_fit)
        prediction_of_fit :: dict            -- "single start" / "multistart" -> MAP prediction at the nodes
        chi2_of_fit :: dict                  -- the same keys -> chi^2 of the box
        title :: str                         -- panel title

    Returns:
        None
    """
    # Upper panel: data and both fits; lower panel: (fit - truth) / sigma per node, with the +-1 band in grey
    fit_axes.errorbar(k_nodes, truth, yerr=sigma, color="black", marker="o", markersize=3, linestyle="none",
                      capsize=2, label="box")
    for fit, style in FIT_STYLES.items():
        fit_axes.plot(k_nodes, prediction_of_fit[fit], linewidth=1.6, label=rf"{fit} ($\chi^2$ = {chi2_of_fit[fit]:.1f})",
                      **style)
        residual_axes.plot(k_nodes, (prediction_of_fit[fit] - truth) / sigma, marker="o", markersize=3,
                           linewidth=1.0, **style)
    residual_axes.axhline(0.0, color="black", linewidth=0.8)
    residual_axes.axhspan(-1.0, 1.0, color="0.9", zorder=0)
    fit_axes.set_xscale("log")
    fit_axes.set_title(title, fontsize=9)
    fit_axes.legend(frameon=False, fontsize=7, loc="lower left")
    fit_axes.tick_params(labelbottom=False)


def main():
    """
    Pick the boxes per suite, print their chi^2 values and draw the grid.

    The model is the first command-line argument (T64 or toy_v2_nocond, default T64).

    Parameters:
        None

    Returns:
        None
    """
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Load both fit sets of the chosen model, the per-box error bars and the k nodes
    model = sys.argv[1] if len(sys.argv) > 1 else "T64"
    single_fits = numpy.load(FITS_DIRECTORY / f"{model}_allfree_boxes.npz")
    multistart_fits = numpy.load(FITS_DIRECTORY / f"{model}_allfree_multistart_boxes.npz")
    error_bars = numpy.load(FITS_DIRECTORY / "error_bars.npz")
    k_nodes = numpy.load(K_NODE_FILE)["k"]

    # Per suite: the chi^2 drop of every box, and which boxes changed; keep suites with enough changed boxes
    rows = []
    for suite in SUITES:
        assert numpy.array_equal(single_fits[f"{suite}__box_row"], multistart_fits[f"{suite}__box_row"])
        chi2_drop = chi2_per_box(single_fits, error_bars, suite) - chi2_per_box(multistart_fits, error_bars, suite)
        changed = chi2_drop > CHANGED_CHI2_DROP
        print(f"{suite:12s}: {changed.sum()} of {changed.size} boxes changed")
        if changed.sum() >= len(COLUMN_PICKS):
            rows.append((suite, chi2_drop, changed))

    # Grid: per suite a fit row (height 3) and a residual row (1.1), and a spacer row (0.7) between suites
    figure = pyplot.figure(figsize=(13, 3.3 * len(rows)))
    height_ratios = []
    for row_index in range(len(rows)):
        height_ratios += [3, 1.1, 0.7] if row_index < len(rows) - 1 else [3, 1.1]
    grid = figure.add_gridspec(len(height_ratios), 3, height_ratios=height_ratios, hspace=0.08, wspace=0.22)
    for row_index, (suite, chi2_drop, changed) in enumerate(rows):
        chi2_single = chi2_per_box(single_fits, error_bars, suite)
        chi2_multistart = chi2_per_box(multistart_fits, error_bars, suite)
        picked_positions = []
        for column, (pick_label, percentile) in enumerate(COLUMN_PICKS):
            position = pick_box(chi2_drop, changed, percentile, picked_positions)
            picked_positions.append(position)
            # grid rows 3 * row_index (fit) and 3 * row_index + 1 (residual) belong to this suite
            fit_axes = figure.add_subplot(grid[3 * row_index, column])
            residual_axes = figure.add_subplot(grid[3 * row_index + 1, column], sharex=fit_axes)
            box_row = single_fits[f"{suite}__box_row"][position]
            title = f"{suite}: {pick_label} (row {box_row})"
            draw_box(fit_axes, residual_axes, k_nodes,
                     truth=single_fits[f"{suite}__truth"][position],
                     sigma=error_bars[f"{suite}__sigma"][position],
                     prediction_of_fit={"single start": single_fits[f"{suite}__map"][position],
                                        "multistart": multistart_fits[f"{suite}__map"][position]},
                     chi2_of_fit={"single start": chi2_single[position], "multistart": chi2_multistart[position]},
                     title=title)
            if column == 0:
                fit_axes.set_ylabel(f"$S(k)$\n{changed.sum()} of {changed.size} boxes changed", fontsize=9)
                residual_axes.set_ylabel(r"$\Delta/\sigma$")
            if row_index == len(rows) - 1:
                residual_axes.set_xlabel(r"$k$ [$h$/Mpc]")
            print(f"  {pick_label:15s} row {box_row:4d}: chi2 {chi2_single[position]:7.2f} -> "
                  f"{chi2_multistart[position]:7.2f}")
    figure.suptitle(f"{MODEL_NAMES[model]}, held-out per-box MAP fits, all coefficients free: single start against "
                    "multistart (suites with fewer than 3 changed boxes left out)", y=0.995)
    figure_path = TOY_MODEL_DIRECTORY / "figs" / f"multistart_vs_single_{model}.png"
    figure_path.parent.mkdir(exist_ok=True)                            # figs/ is created on first use
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"wrote {figure_path}")


if __name__ == "__main__":
    main()
