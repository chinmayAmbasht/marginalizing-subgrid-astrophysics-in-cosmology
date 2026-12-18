"""PRX appendix figure (app:dependence_prior): held-out fits of rank 1 (T64) under the Gaussian and the flat fold
prior.

The figure is drawn by the v3 script cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py, imported, not
edited, in the layout of the paper's held-out fits figure: columns = held-out suite; three boxes per panel, the shared boxes
of every held-out fits figure (shared_boxes.py, the literature figure's boxes, 10th, 50th and 90th
percentiles of S at k = 9.92 h/Mpc among the boxes inside BCemu's domain); data with +-sqrt(diag C_fv,j) error bars; per-box MAP solid; the
suite's mean L_MAP in the corner. The zero-shot curves and L_0 that the v3 script draws are removed after drawing
(it is the fold mean under either prior, so the two rows share it).
    rows       rank 1 under the Gaussian prior at its selected set {k1, E}, and under the flat prior at its selected
               set {k1, k0}
    curves     the per-box MAP of each row at the shared boxes, from the multistart MAP fits
               (paper_figures/multistart/regenerate_inputs.py)
    losses     per-suite means of L_0 and L_MAP over all held-out boxes, from the same multistart fits
The inputs are in the v3 format in paper_figures/prior_comparison/fits_inputs/<row id>.{npz,json}. main() draws the
figure from them as they are; stage_inputs() and print_suite_losses() below read the earlier single-start fits of the
v4 run and are not called.

The two priors (README.md, paper appendix):
    Gaussian   the fold prior N(mu, Sigma) on the coefficients, from the fits to the three training suites; the
               per-box MAP refits the coefficients in R and sets the others to their conditional prior mean
    flat       a uniform prior on the coefficients in R between per-suite bounds set by per-box fits to the training
               suites; the other coefficients sit at the fold mean mu
L_MAP is the held-out loss r^T [C_fit,b^(-j)]^-1 r, r = S_model - S_box, at the per-box MAP, averaged over the boxes
of a suite.

Input files (paper_figures/prior_comparison/fits_inputs/<row id>.*):
    .npz       k (16,) [h/Mpc], and per suite <suite>__rows (3,), __truth, __zs, __map (each (3, 16))
    .json      key, rank (None), name, n_coeff, marginalized, suites -> {L_zero, L_map}

Output: paper_figures/prior_comparison/prior_fits_v4.png (review); with --paper <pdf path> also the PDF
        through pdflatex (pgf backend) at 500 dpi.
Run (from the repository root):  python paper_figures/prior_comparison/fig_prior_fits_v4.py [--paper <pdf>]
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # paper_figures
import shared_boxes                      # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                     # repository root
ANALYSIS_OUT_DIR  = (REPOSITORY_ROOT / "agentic_loop" / "analysis" / "out")    # the v4 run's single-start losses/predictions
V3_FIGURE_SCRIPT = REPOSITORY_ROOT / "cfit_engine" / "figs" / "heldout_fits" / "fig_heldout_fits_cfit.py"
FIGURE_DIR       = Path(__file__).resolve().parent
INPUT_DIR        = FIGURE_DIR / "fits_inputs"                              # staged figure inputs (read by main)
OUTPUT_PNG       = FIGURE_DIR / "prior_fits_v4.png"
REVIEW_DPI       = 200
PAPER_DPI        = 500                       # every paper figure at 500 dpi
RANK1_KEY        = "T64"
# rows: row id (staged file name), prior, row name (no trial ids), marginalized set R selected under that prior
ROWS = [{"row": "rank1_gaussian", "prior": "gaussian", "name": "Rank 1, Gaussian prior", "marginalized": ["k1", "E"]},
        {"row": "rank1_flat",     "prior": "flat",     "name": "Rank 1, flat prior",     "marginalized": ["k1", "k0"]}]
ZERO_SHOT_STYLE  = "--"                    # line style of the v3 script's zero-shot curves
ZERO_SHOT_LABEL  = "zero-shot (prior mean)"  # its legend entry
# inches below the bottom row for the k-axis labels and the two-line legend; the v3 margin (0.55 in plus 4% of the
# figure height) is sized for five rows and lets the legend overlap the axis labels with two
BOTTOM_MARGIN_IN = 0.75


def file_stem_of(row):
    '''
    The v4 file stem of one row, e.g. "T64__flat__k1+k0".

    Parameters
    ----------
    row             ::   dict
                         entry of ROWS

    Returns
    -------
    file_stem       :   str
                         "<key>__<prior>__<R joined by +>"
    '''
    set_name = "+".join(row["marginalized"])
    return f"{RANK1_KEY}__{row['prior']}__{set_name}"


def stage_inputs():
    '''
    Write the held-out fit arrays of each row (at the shared boxes) and its summary in the v3 format (key,
    rank, name, n_coeff, marginalized, per-suite L_zero and L_map); rank is None, so the v3 row label is the row name
    alone.

    Not called by main(): the files in fits_inputs/ now hold the multistart MAP fits written by
    paper_figures/multistart/regenerate_inputs.py, and calling this function would overwrite them with the v4 run's
    single-start fits.
    '''
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for row in ROWS:
        # the v4 run's per-suite losses of this row; check that it scored the same set R
        file_stem = file_stem_of(row)
        losses    = json.loads((ANALYSIS_OUT_DIR / "losses" / f"{file_stem}.json").read_text())
        assert losses["marginalized"] == row["marginalized"], f"{file_stem}: set {losses['marginalized']}"

        # curves at the shared boxes, in the v3 .npz format
        predictions = np.load(ANALYSIS_OUT_DIR / "predictions" / f"{file_stem}.npz")
        np.savez(INPUT_DIR / f"{row['row']}.npz", **shared_boxes.figure_arrays(predictions))

        # per-suite mean losses and the row label, in the v3 .json format
        suites = {}
        for suite, suite_losses in losses["suites"].items():
            suites[suite] = {"L_zero": suite_losses["L_zero"], "L_map": suite_losses["L_map"]}
        summary = {"key": RANK1_KEY, "rank": None, "name": row["name"], "n_coeff": losses["n_coeff"],
                   "marginalized": row["marginalized"], "suites": suites}
        (INPUT_DIR / f"{row['row']}.json").write_text(json.dumps(summary, indent=1))


def load_v3_figure_module():
    '''
    Import the v3 held-out fits script as a module and point it at the staged inputs.

    The script is loaded from its file path (it is not on the import path), and its module global FITS_DIR, the folder
    it reads <row id>.{npz,json} from, is redirected to INPUT_DIR.

    Returns
    -------
    module          :   module
                         fig_heldout_fits_cfit.py reading INPUT_DIR
    '''
    specification = importlib.util.spec_from_file_location("fig_heldout_fits_cfit", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.FITS_DIR = INPUT_DIR
    return module


def remove_zero_shot(figure, figure_module):
    '''
    Remove what the v3 script draws for the zero-shot prediction: the dashed curves, the L_0 line of each corner
    text and the legend entry; the legend is redrawn with the v3 placement.

    The zero-shot prediction is S at the fold mean mu, which is the same under both priors, so it carries no
    information about the choice of prior.

    Parameters
    ----------
    figure          ::   matplotlib.figure.Figure
                         the drawn figure

    figure_module   ::   module
                         the v3 held-out fits script (for its panel style)
    '''
    # in every panel: drop the dashed zero-shot curves, and keep only the first line ("L_MAP = ...") of the corner text
    # (the row-name texts of the first column are single lines, so they are left as they are)
    for axis in figure.axes:
        for line in list(axis.get_lines()):
            if line.get_linestyle() == ZERO_SHOT_STYLE:
                line.remove()
        for text in axis.texts:
            first_line = text.get_text().split("\n")[0]
            text.set_text(first_line)                  # keeps L_MAP, drops L_0

    # rebuild the figure legend without the zero-shot entry, at the v3 script's position and font size
    old_legend = figure.legends[0]
    handles    = []
    labels     = []
    for handle, text in zip(old_legend.legend_handles, old_legend.get_texts()):
        if text.get_text() == ZERO_SHOT_LABEL:
            continue
        handles.append(handle)
        labels.append(text.get_text())
    old_legend.remove()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.56, -0.005),
                  fontsize=figure_module.panel_style.FS - 1, columnspacing=1.5, handlelength=1.8)


def make_room_for_legend(figure):
    '''
    Raise the bottom row so that the legend sits below the k-axis labels.

    Parameters
    ----------
    figure          ::   matplotlib.figure.Figure
                         the drawn figure
    '''
    # subplots_adjust takes the margin as a fraction of the figure height
    figure_height_in = figure.get_figheight()
    figure.subplots_adjust(bottom=BOTTOM_MARGIN_IN / figure_height_in)


def print_suite_losses():
    '''
    Print the per-suite mean losses and at-bound shares that the appendix paragraph quotes.

    Reads the v4 run's single-start loss files (agentic_loop/analysis/out/losses/); not called by main(). Per suite it
    prints the mean L_MAP, the median over boxes of the rms over k of (S_MAP - S)/(1 + S) (the fractional residual of
    P_hydro, from agentic_loop/box_predictions.py), and the percentage of boxes whose fitted coefficients end at a bound
    of the flat prior.
    '''
    for row in ROWS:
        losses = json.loads((ANALYSIS_OUT_DIR / "losses" / f"{file_stem_of(row)}.json").read_text())
        print(f"== {row['name']} {row['marginalized']}")
        for suite, values in losses["suites"].items():
            print(f"  {suite:12s} L_map {values['L_map']:6.1f}"
                  f"  rms median {100 * values['fractional_rms_median']:.2f}%"
                  f"  at a bound {100 * values['at_bound_fraction']:.0f}%")


def main():
    '''
    Draw the figure with the v3 script from the staged multistart inputs, save the review PNG and, with --paper, the
    PDF.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    figure_module = load_v3_figure_module()
    row_keys      = [row["row"] for row in ROWS]       # one figure row per staged file: Gaussian, then flat

    # draw with the v3 script (colors.scheme(None): its active colour scheme), then adapt the figure to two rows
    figure = figure_module.draw_figure(row_keys, figure_module.colors.scheme(None))
    remove_zero_shot(figure, figure_module)
    make_room_for_legend(figure)
    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    print(OUTPUT_PNG)

    if "--paper" in sys.argv:
        # the PDF goes through pdflatex (pgf backend), which keeps the LaTeX minus signs in the labels
        paper_path = Path(sys.argv[sys.argv.index("--paper") + 1])
        with mpl.rc_context(figure_module.PGF_SETTINGS):
            figure.savefig(paper_path, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
        print(paper_path)
    plt.close(figure)


if __name__ == "__main__":
    main()
