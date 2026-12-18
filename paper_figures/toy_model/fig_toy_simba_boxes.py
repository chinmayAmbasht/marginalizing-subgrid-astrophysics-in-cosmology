"""
Purpose : show the per-box MAP fits of the toy model (v2, no condensation) and rank 1 (T64) in held-out SIMBA boxes,
          both with every coefficient free and fitted from several starting points (multistart MAP).
          Top row: the three shared boxes of the paper's held-out fits figures (shared_boxes.py: in-domain boxes at
          the 10th, 50th and 90th percentiles of S at k = 9.92 h/Mpc). Bottom row: three boxes picked by the chi^2
          gap, toy minus rank 1, at its 10th, 50th and 90th percentiles over all SIMBA boxes.
          Under each panel, the residuals in units of the per-node error bar.
          The chi^2 and the error bars use the box's held-out covariance C_fit^(-j) (chi2_per_box of
          fig_toy_vs_rank1_multistart.py); a negative gap means the toy model fits the box better.
Inputs  : loop_matched/{T64,toy_v2_nocond}_allfree_multistart_boxes.npz, loop_matched/error_bars.npz
          (written by loop_matched_fits.py), ../bcemu_comparison/inputs/rank1_3free.npz (through shared_boxes.py)
Output  : figs/toy_simba_boxes.png; the chi^2 of every shown box printed to the terminal
Run     : python paper_figures/toy_model/fig_toy_simba_boxes.py      (from the repository root)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                              # draw to files only, no display needed
import matplotlib.pyplot as pyplot
import numpy

TOY_MODEL_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(TOY_MODEL_DIRECTORY.parent))                        # paper_figures/, for shared_boxes.py
import shared_boxes                                                       # noqa: E402
from fig_toy_vs_rank1_multistart import chi2_per_box, MODEL_COLORS        # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

FITS_DIRECTORY = TOY_MODEL_DIRECTORY / "loop_matched"
FIGURE_PATH = TOY_MODEL_DIRECTORY / "figs" / "toy_simba_boxes.png"
SUITE = "SIMBA"
GAP_PERCENTILES = [10, 50, 90]                    # percentiles of chi2_toy - chi2_rank1 for the bottom row
SHARED_BOX_LABELS = ["10th pct. of S(9.92)", "50th pct. of S(9.92)", "90th pct. of S(9.92)"]


def position_of_row(box_rows, box_row):
    """
    The position of one box in a per-box array.

    Parameters:
        box_rows :: numpy.ndarray            -- block rows of every box in the file, shape (boxes,)
        box_row :: int                       -- the block row wanted

    Returns:
        position :: int                      -- index into the per-box arrays; the row must occur exactly once
    """
    positions = numpy.flatnonzero(box_rows == box_row)
    assert positions.size == 1, f"block row {box_row} found {positions.size} times"
    return int(positions[0])


def pick_gap_boxes(chi2_gap):
    """
    The boxes whose chi^2 gap (toy minus rank 1) is closest to each of GAP_PERCENTILES.

    Parameters:
        chi2_gap :: numpy.ndarray            -- chi2_toy - chi2_rank1 per box, shape (boxes,)

    Returns:
        positions :: list of int             -- positions in the per-box arrays
    """
    positions = []
    for percentile in GAP_PERCENTILES:
        target = numpy.percentile(chi2_gap, percentile)
        positions.append(int(numpy.argmin(numpy.abs(chi2_gap - target))))
    return positions


def draw_box(fit_axes, residual_axes, k_nodes, box, title):
    """
    One box: the truth with its error bars and both MAP fits on top, residuals / sigma below.

    Parameters:
        fit_axes :: matplotlib Axes          -- upper panel (S and the fits)
        residual_axes :: matplotlib Axes     -- lower panel (residuals), sharing k with fit_axes
        k_nodes :: numpy.ndarray             -- the 16 k nodes [h/Mpc]
        box :: dict                          -- "truth", "sigma", "rank 1", "toy model" (arrays of 16), "chi2" (dict)
        title :: str                         -- panel title

    Returns:
        None
    """
    # Upper panel: data and both fits; lower panel: (fit - truth) / sigma per node, with the +-1 band in grey
    fit_axes.errorbar(k_nodes, box["truth"], yerr=box["sigma"], color="black", marker="o", markersize=3,
                      linestyle="none", capsize=2, label="SIMBA box")
    for model, color in MODEL_COLORS.items():
        label = rf"{model} ($\chi^2$ = {box['chi2'][model]:.1f})"
        fit_axes.plot(k_nodes, box[model], color=color, linewidth=1.6, label=label)
        normalized_residual = (box[model] - box["truth"]) / box["sigma"]
        residual_axes.plot(k_nodes, normalized_residual, color=color, marker="o", markersize=3, linewidth=1.0)
    residual_axes.axhline(0.0, color="black", linewidth=0.8)
    residual_axes.axhspan(-1.0, 1.0, color="0.9", zorder=0)
    fit_axes.set_xscale("log")
    residual_axes.set_xscale("log")
    fit_axes.set_title(title, fontsize=9)
    fit_axes.legend(frameon=False, fontsize=7, loc="lower left")
    fit_axes.tick_params(labelbottom=False)
    residual_axes.set_xlabel(r"$k$ [$h$/Mpc]")


def collect_box(rank1_fits, toy_fits, error_bars, chi2_of_model, position):
    """
    The arrays of one box for draw_box.

    Parameters:
        rank1_fits :: numpy NpzFile          -- rank 1's per-box fits (T64_allfree_multistart_boxes.npz)
        toy_fits :: numpy NpzFile            -- the toy model's per-box fits, same boxes
        error_bars :: numpy NpzFile          -- error_bars.npz, same boxes
        chi2_of_model :: dict                -- model -> chi^2 per box
        position :: int                      -- position of the box in the per-box arrays

    Returns:
        box :: dict                          -- "truth", "sigma", "rank 1", "toy model" ((16,) arrays) and "chi2"
                                                (model -> chi^2 of this box)
    """
    return {
        "truth": rank1_fits[f"{SUITE}__truth"][position],
        "sigma": error_bars[f"{SUITE}__sigma"][position],
        "rank 1": rank1_fits[f"{SUITE}__map"][position],
        "toy model": toy_fits[f"{SUITE}__map"][position],
        "chi2": {model: chi2_of_model[model][position] for model in MODEL_COLORS},
    }


def main():
    """
    Pick the six SIMBA boxes and draw them.

    Parameters:
        None

    Returns:
        None
    """
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Load both models' multistart fits and the error bars; all three files must list the same boxes
    rank1_fits = numpy.load(FITS_DIRECTORY / "T64_allfree_multistart_boxes.npz")
    toy_fits = numpy.load(FITS_DIRECTORY / "toy_v2_nocond_allfree_multistart_boxes.npz")
    error_bars = numpy.load(FITS_DIRECTORY / "error_bars.npz")
    box_rows = rank1_fits[f"{SUITE}__box_row"]
    assert numpy.array_equal(box_rows, toy_fits[f"{SUITE}__box_row"])
    assert numpy.array_equal(box_rows, error_bars[f"{SUITE}__box_row"])

    # chi^2 of both models per box, and the six boxes to show
    chi2_of_model = {"rank 1": chi2_per_box(rank1_fits, error_bars, SUITE),
                     "toy model": chi2_per_box(toy_fits, error_bars, SUITE)}
    chi2_gap = chi2_of_model["toy model"] - chi2_of_model["rank 1"]
    k_nodes, _ = shared_boxes.shared_box_truths()
    shared_positions = [position_of_row(box_rows, row) for row in shared_boxes.shared_box_rows()[SUITE]]
    gap_positions = pick_gap_boxes(chi2_gap)

    # (position, title) of the six panels: three shared boxes first, then the three gap boxes
    panels = []
    for position, label in zip(shared_positions, SHARED_BOX_LABELS):
        panels.append((position, f"shared box, {label} (row {box_rows[position]})"))
    for position, percentile in zip(gap_positions, GAP_PERCENTILES):
        gap_label = rf"{percentile}th pct. of $\chi^2_{{\rm toy}}-\chi^2_{{\rm rank\,1}}$"
        panels.append((position, f"{gap_label} (row {box_rows[position]})"))

    # Grid rows: fit, residual, spacer, fit, residual
    figure = pyplot.figure(figsize=(13, 9.0))
    grid = figure.add_gridspec(5, 3, height_ratios=[3, 1.1, 0.55, 3, 1.1], hspace=0.08, wspace=0.22)   # row 2: gap
    for panel_index, (position, title) in enumerate(panels):
        row_block = 3 * (panel_index // 3)                        # grid rows 0-1 and 3-4
        column = panel_index % 3
        fit_axes = figure.add_subplot(grid[row_block, column])
        residual_axes = figure.add_subplot(grid[row_block + 1, column], sharex=fit_axes)
        box = collect_box(rank1_fits, toy_fits, error_bars, chi2_of_model, position)
        draw_box(fit_axes, residual_axes, k_nodes, box, title)
        if column == 0:
            fit_axes.set_ylabel(r"$S(k)=P_{\rm hydro}/P_{\rm DMO}-1$")
            residual_axes.set_ylabel(r"$\Delta/\sigma$")
        print(f"row {box_rows[position]:4d}: chi2 rank 1 {box['chi2']['rank 1']:7.2f}, "
              f"toy {box['chi2']['toy model']:7.2f}  ({title})")
    figure.suptitle("Held-out SIMBA boxes: per-box MAP fits, all coefficients free, multistart", y=0.93)
    FIGURE_PATH.parent.mkdir(exist_ok=True)                            # figs/ is created on first use
    figure.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    print(f"wrote {FIGURE_PATH}")


if __name__ == "__main__":
    main()
