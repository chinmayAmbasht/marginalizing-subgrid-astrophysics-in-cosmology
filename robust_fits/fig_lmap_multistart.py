"""
Rank 1's per-box MAP losses before (v4, one Nelder-Mead from the prior mean) and after the multistart MAP fits.

Left: mean L_MAP per held-out suite under the Gaussian prior (R = {k1, E}) and the flat prior (R = {k1, k0}), v4 and
the multistart run. Right: L_MAP of every held-out box, v4 against the multistart run (Gaussian prior), one colour per suite.

Input:  a results folder with out/ (v4) and out_multistart/: losses/<key>__<prior>__<set>.json and
        box_losses/<key>__<prior>__<set>.npz. By default robust_fits/inputs/lmap_multistart/, which holds the six
        files of rank 1 (T64) that the figure reads, copied from the two runs' outputs (the per-box arrays of the
        analysis are otherwise not part of this release).
Output: robust_fits/figs/lmap_multistart_<key>.png
Run (from the repository root):  python robust_fits/fig_lmap_multistart.py [<results folder> [key]]

L_MAP of a box is its whitened residual squared, r^T [C_fit,b^(-j)]^-1 r with r = S_truth - S_MAP, at the per-box MAP
of the marginalized set; the suite value is its mean over the suite's held-out boxes. The sets are rank 1's selected
sets under each prior ({k1, E} Gaussian, {k1, k0} flat). Where it sits: a check figure of the multistart run, drawn
from the outputs of robust_fits/run_robust_node.sh (out_multistart) next to the v4 run's (out); not a paper
figure.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

STORED_INPUTS = Path(__file__).resolve().parent / "inputs" / "lmap_multistart"   # the stored T64 inputs
RESULTS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else STORED_INPUTS   # holds out/ and out_multistart/
MODEL_KEY   = sys.argv[2] if len(sys.argv) > 2 else "T64"          # T64 is the rank 1 equation
FIGURE_DIR  = Path(__file__).resolve().parent / "figs"
SUITES      = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
SUITE_COLORS = {"IllustrisTNG": "#0072B2", "SIMBA": "#D55E00", "Astrid": "#009E73", "Swift-EAGLE": "#CC79A7"}  # Okabe-Ito
SETS        = [("gaussian", "k1+E", "Gaussian {k1, E}"), ("flat", "k1+k0", "flat {k1, k0}")]   # (prior, set, label)
BAR_STYLES  = {("gaussian", "out"): ("#56B4E9", "Gaussian, v4"), ("gaussian", "out_multistart"): ("#0072B2", "Gaussian, multistart"),
               ("flat", "out"): ("#F0E442", "flat, v4"), ("flat", "out_multistart"): ("#E69F00", "flat, multistart")}
BAR_WIDTH   = 0.2                    # four bars per group, centred on the group position
REVIEW_DPI  = 200                    # resolution of the PNG


def suite_losses(version, prior, set_name):
    """
    Mean L_MAP per suite and pooled for one version, prior and set.

    Parameters:
        version  :: str -- "out" (v4) or "out_multistart"
        prior    :: str -- "gaussian" or "flat"
        set_name :: str -- e.g. "k1+E"

    Returns:
        losses :: dict[str, float] -- suite (and "pooled") -> mean L_MAP
    """
    summary = json.loads((RESULTS_DIR / version / "losses" / f"{MODEL_KEY}__{prior}__{set_name}.json").read_text())
    losses = {suite: summary["suites"][suite]["L_map"] for suite in SUITES}
    losses["pooled"] = summary["L_map"]
    return losses


def draw_suite_bars(axis):
    """
    Grouped bars of mean L_MAP per suite: Gaussian and flat prior, v4 and the multistart run.

    Parameters:
        axis :: matplotlib Axes -- the panel

    Returns:
        None
    """
    # one group of four bars per suite (and pooled): Gaussian v4, Gaussian multistart, flat v4, flat multistart; bar i
    # of a group sits at (i - 1.5) bar widths from the group centre
    groups = SUITES + ["pooled"]
    positions = np.arange(len(groups))
    bar_index = 0
    for prior, set_name, _ in SETS:
        for version in ("out", "out_multistart"):
            color, label = BAR_STYLES[(prior, version)]
            losses = suite_losses(version, prior, set_name)
            heights = [losses[group] for group in groups]
            offsets = positions + (bar_index - 1.5) * BAR_WIDTH
            axis.bar(offsets, heights, BAR_WIDTH, color=color, edgecolor="0.2", linewidth=0.5, label=label)
            for offset, height in zip(offsets, heights):                    # the value above each bar
                axis.text(offset, height, f"{height:.1f}", ha="center", va="bottom", fontsize=6, rotation=90)
            bar_index += 1
    axis.set_xticks(positions)
    axis.set_xticklabels(groups, fontsize=8)
    axis.set_ylabel(r"mean $L_\mathrm{MAP}$ per held-out box")
    axis.set_title(f"{MODEL_KEY}: Gaussian {{k1, E}} and flat {{k1, k0}}", fontsize=9)
    axis.legend(fontsize=7, frameon=False)


def draw_box_scatter(axis):
    """
    L_MAP of every held-out box, v4 against the multistart run (Gaussian prior, R = {k1, E}).

    Parameters:
        axis :: matplotlib Axes -- the panel

    Returns:
        None
    """
    file_name = f"{MODEL_KEY}__gaussian__k1+E.npz"
    old_boxes = np.load(RESULTS_DIR / "out" / "box_losses" / file_name, allow_pickle=True)
    new_boxes = np.load(RESULTS_DIR / "out_multistart" / "box_losses" / file_name, allow_pickle=True)
    # both files must list the same boxes in the same order, so that the points pair up box by box
    assert (old_boxes["box_row"] == new_boxes["box_row"]).all() and (old_boxes["suite"] == new_boxes["suite"]).all()
    for suite in SUITES:
        in_suite = old_boxes["suite"] == suite
        old_loss = old_boxes["L_map"][in_suite]
        new_loss = new_boxes["L_map"][in_suite]
        improved = np.mean(new_loss < old_loss - 1.0)                        # share of boxes lower by more than 1
        axis.scatter(old_loss, new_loss, s=3, alpha=0.5, color=SUITE_COLORS[suite],
                     label=f"{suite}: {improved:.0%} of boxes lower by > 1")
    # the same log range on both axes and the diagonal: points below it are boxes the multistart fit improved
    limits = [0.3, max(float(old_boxes["L_map"].max()), 1.0) * 1.5]
    axis.plot(limits, limits, color="0.3", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel(r"$L_\mathrm{MAP}$, v4 (one start)")
    axis.set_ylabel(r"$L_\mathrm{MAP}$, multistart")
    axis.set_title("every held-out box, Gaussian {k1, E}", fontsize=9)
    axis.legend(fontsize=6.5, frameon=False, markerscale=3, loc="upper left")


def main():
    """
    Draw both panels and save the PNG.

    Returns:
        None
    """
    FIGURE_DIR.mkdir(exist_ok=True)
    figure, (bar_axis, scatter_axis) = plt.subplots(1, 2, figsize=(11, 4.4))
    draw_suite_bars(bar_axis)
    draw_box_scatter(scatter_axis)
    figure.tight_layout()
    output_file = FIGURE_DIR / f"lmap_multistart_{MODEL_KEY}.png"
    figure.savefig(output_file, dpi=REVIEW_DPI)
    print(output_file)


if __name__ == "__main__":
    main()
