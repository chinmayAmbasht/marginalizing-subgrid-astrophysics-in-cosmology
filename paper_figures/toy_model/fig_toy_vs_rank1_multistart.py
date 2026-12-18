"""
Purpose : compare the per-box fits of the toy model (v2, no condensation) and rank 1 (T64), both with every
          coefficient free, before and after the multistart MAP (robust_fits/robust_fits.py).
          The question is whether the toy model's better chi^2 in most boxes survives once both fits start from
          several points, or whether it came from rank 1's fits stopping in local minima.
          Left panel: per suite, the share of held-out boxes in which the toy model has the lower chi^2, for the
          single-start and the multistart fits. Right panel: the median chi^2 per box of both models.
          The chi^2 of a box is r^T C_fit^(-j)^-1 r over its 16 k nodes, r = S_true - S_MAP, with the box's held-out
          covariance C_fit^(-j) = C_fv^(-j)/h + V_bcemu (the covariance of the loop's per-box likelihood).
Inputs  : loop_matched/{T64,toy_v2_nocond}_allfree[_multistart]_boxes.npz   (truth and MAP prediction per box)
          loop_matched/error_bars.npz                                     (sigma and correlation per suite)
          all written by loop_matched_fits.py (--toy-v2-no-condensation --all-free [--multistart], and --error-bars)
Output  : figs/toy_vs_rank1_multistart.png; a summary table printed to the terminal
Run     : python paper_figures/toy_model/fig_toy_vs_rank1_multistart.py      (from the repository root)
Also a small library: fig_toy_simba_boxes.py and fig_multistart_vs_single_boxes.py import chi2_per_box and
MODEL_COLORS from here.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                              # draw to files only, no display needed
import matplotlib.pyplot as pyplot
import matplotlib.ticker
import numpy

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

TOY_MODEL_DIRECTORY = Path(__file__).resolve().parent
FITS_DIRECTORY = TOY_MODEL_DIRECTORY / "loop_matched"
FIGURE_PATH = TOY_MODEL_DIRECTORY / "figs" / "toy_vs_rank1_multistart.png"
SUITES = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
CLEARLY_WORSE_CHI2 = 5.0                           # a box counts as "clearly worse" beyond this chi^2 gap
FIT_VARIANTS = {"single start": "_allfree", "multistart": "_allfree_multistart"}   # variant -> file-name suffix
VARIANT_COLORS = {"single start": "#999999", "multistart": "#0072B2"}       # Okabe-Ito grey and blue
MODEL_COLORS = {"rank 1": "#D55E00", "toy model": "#009E73"}                # Okabe-Ito vermillion and green


def chi2_per_box(fits, error_bars, suite):
    """
    The chi^2 of each box's MAP prediction against its truth, with the stored per-box covariance.

    The covariance of each box is rebuilt as C = diag(sigma) R diag(sigma) from the stored sigma and correlation R,
    and chi^2 = r^T C^-1 r with r = truth - MAP. The rows of fits and error_bars are assumed to be the same boxes in
    the same order (both follow the complete boxes of the suite block).

    Parameters:
        fits :: numpy NpzFile                -- per-box arrays "<suite>__truth" and "<suite>__map", shape (boxes, 16)
        error_bars :: numpy NpzFile          -- "<suite>__sigma" (boxes, 16) and "<suite>__correlation" (boxes, 16, 16)
        suite :: str                         -- the held-out suite

    Returns:
        chi2 :: numpy.ndarray                -- shape (boxes,), summed over the 16 k nodes
    """
    residual = fits[f"{suite}__truth"] - fits[f"{suite}__map"]                 # (boxes, 16)
    sigma = error_bars[f"{suite}__sigma"]                                      # (boxes, 16)
    correlation = error_bars[f"{suite}__correlation"]                          # (boxes, 16, 16)
    covariance = sigma[:, :, None] * correlation * sigma[:, None, :]           # (boxes, 16, 16)
    # C^-1 r for every box at once (solve instead of an explicit inverse); [..., None] makes r a column vector
    whitened_residual = numpy.linalg.solve(covariance, residual[..., None])[..., 0]
    # r . (C^-1 r) per box
    return numpy.einsum("bi,bi->b", residual, whitened_residual)


def load_chi2_tables(error_bars):
    """
    The chi^2 per box for both models and both fit variants.

    Parameters:
        error_bars :: numpy NpzFile          -- see chi2_per_box

    Returns:
        chi2_of :: dict                      -- chi2_of[variant][model][suite] = numpy.ndarray of shape (boxes,)
    """
    chi2_of = {}
    for variant, suffix in FIT_VARIANTS.items():
        rank1_fits = numpy.load(FITS_DIRECTORY / f"T64{suffix}_boxes.npz")
        toy_fits = numpy.load(FITS_DIRECTORY / f"toy_v2_nocond{suffix}_boxes.npz")
        chi2_of[variant] = {"rank 1": {}, "toy model": {}}
        for suite in SUITES:
            # both models must have been fitted to the same boxes, so their chi^2 compare box by box
            same_boxes = numpy.array_equal(rank1_fits[f"{suite}__box_row"], toy_fits[f"{suite}__box_row"])
            assert same_boxes, f"{variant} {suite}: rank 1 and the toy model were fitted to different boxes"
            chi2_of[variant]["rank 1"][suite] = chi2_per_box(rank1_fits, error_bars, suite)
            chi2_of[variant]["toy model"][suite] = chi2_per_box(toy_fits, error_bars, suite)
    return chi2_of


def print_summary(chi2_of):
    """
    Print, per variant and suite, the share of boxes the toy model fits better and the median chi^2 of both models.

    Also printed: the share of boxes in which each model is worse than the other by more than CLEARLY_WORSE_CHI2.

    Parameters:
        chi2_of :: dict                      -- see load_chi2_tables

    Returns:
        None
    """
    for variant in FIT_VARIANTS:
        for suite in SUITES:
            chi2_rank1 = chi2_of[variant]["rank 1"][suite]
            chi2_toy = chi2_of[variant]["toy model"][suite]
            # numpy.mean of a boolean array is the share of boxes where it is True
            toy_better_share = numpy.mean(chi2_toy < chi2_rank1)
            rank1_clearly_worse_share = numpy.mean(chi2_rank1 - chi2_toy > CLEARLY_WORSE_CHI2)
            toy_clearly_worse_share = numpy.mean(chi2_toy - chi2_rank1 > CLEARLY_WORSE_CHI2)
            print(f"{variant:12s} {suite:12s} toy better in {toy_better_share:4.0%}; "
                  f"median chi2 rank 1 {numpy.median(chi2_rank1):6.2f}, toy {numpy.median(chi2_toy):6.2f}; "
                  f"worse by >{CLEARLY_WORSE_CHI2:.0f}: rank 1 {rank1_clearly_worse_share:4.0%}, "
                  f"toy {toy_clearly_worse_share:4.0%}")


def draw_toy_better_share(axes, chi2_of):
    """
    Bars of the share of boxes in which the toy model has the lower chi^2, per suite and fit variant.

    Parameters:
        axes :: matplotlib Axes              -- the panel to draw in
        chi2_of :: dict                      -- see load_chi2_tables

    Returns:
        None
    """
    bar_width = 0.38
    suite_positions = numpy.arange(len(SUITES))
    for variant_index, variant in enumerate(FIT_VARIANTS):
        shares = [numpy.mean(chi2_of[variant]["toy model"][suite] < chi2_of[variant]["rank 1"][suite])
                  for suite in SUITES]
        # single start left of the suite's tick, multistart right of it
        offset = (variant_index - 0.5) * bar_width
        bars = axes.bar(suite_positions + offset, shares, bar_width, color=VARIANT_COLORS[variant], label=variant)
        axes.bar_label(bars, labels=[f"{share:.0%}" for share in shares], fontsize=8)
    axes.axhline(0.5, color="black", linewidth=0.8, linestyle=":")        # 50%: neither model fits better more often
    axes.set_xticks(suite_positions, SUITES)
    axes.set_ylim(0, 1)
    axes.set_ylabel("share of boxes where the toy model fits better")
    axes.legend(frameon=False, loc="upper right")


def draw_median_chi2(axes, chi2_of):
    """
    Median chi^2 per box of both models, per suite: hollow markers single start, filled markers multistart.

    Parameters:
        axes :: matplotlib Axes              -- the panel to draw in
        chi2_of :: dict                      -- see load_chi2_tables

    Returns:
        None
    """
    suite_positions = numpy.arange(len(SUITES))
    model_offsets = {"rank 1": -0.2, "toy model": 0.2}                  # rank 1 left of the tick, toy model right
    variant_offsets = {"single start": -0.06, "multistart": 0.06}       # so equal medians stay visible side by side
    for model, model_offset in model_offsets.items():
        for variant, variant_offset in variant_offsets.items():
            medians = [numpy.median(chi2_of[variant][model][suite]) for suite in SUITES]
            filled = variant == "multistart"
            axes.plot(suite_positions + model_offset + variant_offset, medians, linestyle="none", marker="o",
                      markersize=7,
                      markeredgecolor=MODEL_COLORS[model],
                      markerfacecolor=MODEL_COLORS[model] if filled else "none",
                      label=f"{model}, {variant}")
    axes.set_xticks(suite_positions, SUITES)
    axes.set_yscale("log")
    # plain numbers (not powers of ten) on the log axis
    axes.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    axes.set_ylabel(r"median $\chi^2$ per box (16 nodes)")
    axes.legend(frameon=False, fontsize=8)


def main():
    """
    Compute the chi^2 tables, print the summary and draw the two-panel figure.

    Parameters:
        None

    Returns:
        None
    """
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    error_bars = numpy.load(FITS_DIRECTORY / "error_bars.npz")
    chi2_of = load_chi2_tables(error_bars)
    print_summary(chi2_of)
    figure, (share_axes, median_axes) = pyplot.subplots(1, 2, figsize=(11, 4.2))
    draw_toy_better_share(share_axes, chi2_of)
    draw_median_chi2(median_axes, chi2_of)
    figure.suptitle("Held-out per-box MAP fits, all coefficients free: toy model against rank 1")
    figure.tight_layout()
    FIGURE_PATH.parent.mkdir(exist_ok=True)                            # figs/ is created on first use
    figure.savefig(FIGURE_PATH, dpi=150)
    print(f"wrote {FIGURE_PATH}")


if __name__ == "__main__":
    main()
