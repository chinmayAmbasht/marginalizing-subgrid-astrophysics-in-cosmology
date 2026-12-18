"""PRX appendix figure for the v4 per-box loop: held-out fits of the forms of tab:results. The figure is
drawn by the v3 script cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py, imported, not edited (rows =
models, columns = held-out suite; three boxes per panel, the shared boxes of every held-out fits figure
(shared_boxes.py, the literature figure's boxes, 10th, 50th and 90th percentiles of S at
k = 9.92 h/Mpc among the boxes inside BCemu's domain),
data with +-sqrt(diag C_fv,j) error bars, per-box MAP solid and zero-shot dashed, mean L_MAP and L_0 in the corner).

This wrapper swaps the rows and their inputs (no trial ids in labels; the best seed form and constrained SR
are kept):
    rows       rank 1 (T64) with M = 1, 2 and 3 coefficients marginalized per box ({k1}, the selected {k1, E}, and
               {k1, E, A}, which the open ladder did not promote), then the best seed form (S3), the best constrained
               PySR equation by log Z_cross (C_c10), each at its selected set (the van Daalen+20 row moved to the
               literature comparison on 2026-12-11)
    curves     the per-box MAP of each row at the shared boxes, from the multistart MAP fits
               (paper_figures/multistart/regenerate_inputs.py), and the zero-shot curves at the fold means
    losses     per-suite means of L_0 and L_MAP over all held-out boxes, from the same multistart fits
The inputs are in the v3 format in paper_figures/heldout_fits/inputs/<row id>.{npz,json}. main() draws the figure from
them as they are; stage_inputs() below wrote the earlier single-start version of these files from the v4 run's
predictions and is not called.

Notation (as in the paper and README.md):
    S(k)       = P_hydro/P_DMO - 1 at z = 0
    L_0        zero-shot loss of one held-out box, r^T [C_fit,b^(-j)]^-1 r with r = S_model - S_box and every
               coefficient at the fold prior mean (no information from the box)
    L_MAP      the same loss after the coefficients in R are refitted to the box (per-box MAP under the fold prior)
    C_fv,j     the finite-volume (cosmic variance) covariance of S in suite j; the error bars are sqrt of its diagonal

Input files (paper_figures/heldout_fits/inputs/<row id>.*):
    .npz       k (16,) [h/Mpc], and per suite <suite>__rows (3,), __truth, __zs, __map (each (3, 16)); see
               shared_boxes.figure_arrays
    .json      key, rank (None here, so the row label is the row name alone), name, n_coeff, marginalized, and
               suites -> {L_zero, L_map} (per-suite means over all held-out boxes)

Output: paper_figures/heldout_fits/heldout_fits_v4.png (review); with --paper <pdf path> also the PDF
        through pdflatex (pgf backend) at 500 dpi.
Run (from the repository root):  python paper_figures/heldout_fits/fig_heldout_fits_v4.py [--paper <pdf>]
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
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                          # repository root
TRACK_DIR        = (REPOSITORY_ROOT / "agentic_loop")
ANALYSIS_OUT_DIR  = TRACK_DIR / "analysis" / "out"                               # the v4 run's losses and predictions
M3_OUT_DIR       = TRACK_DIR / "scratch" / "round2" / "out_sets" / "T64_M3_A"     # rank 1 with {k1, E, A}
V3_FIGURE_SCRIPT = REPOSITORY_ROOT / "cfit_engine" / "figs" / "heldout_fits" / "fig_heldout_fits_cfit.py"
FIGURE_DIR       = Path(__file__).resolve().parent
SHARED_DIR       = FIGURE_DIR / "shared_box_predictions"                       # predict_shared_boxes.py
INPUT_DIR        = FIGURE_DIR / "inputs"                                       # staged figure inputs (read by main)
OUTPUT_PNG       = FIGURE_DIR / "heldout_fits_v4.png"
REVIEW_DPI       = 200
PAPER_DPI        = 500                       # every paper figure at 500 dpi
# rows: row id (staged file name), form key, row name (no trial ids), marginalized set R, folder of its losses,
# folder of its predictions at the shared boxes
# ("source" and "curves" are read only by stage_inputs, which main() does not call)
ANALYSIS_PREDICTIONS = ANALYSIS_OUT_DIR / "predictions"
ROWS = [{"row": "rank1_M1", "key": "T64",   "name": r"Rank 1, $M=1$",  "marginalized": ["k1"],
         "source": ANALYSIS_OUT_DIR, "curves": SHARED_DIR},
        {"row": "rank1_M2", "key": "T64",   "name": r"Rank 1, $M=2$",  "marginalized": ["k1", "E"],
         "source": ANALYSIS_OUT_DIR, "curves": ANALYSIS_PREDICTIONS},
        {"row": "rank1_M3", "key": "T64",   "name": r"Rank 1, $M=3$",  "marginalized": ["k1", "E", "A"],
         "source": M3_OUT_DIR,      "curves": SHARED_DIR},
        {"row": "seed",     "key": "S3",    "name": "Best seed form",  "marginalized": ["k0", "A"],
         "source": ANALYSIS_OUT_DIR, "curves": ANALYSIS_PREDICTIONS},
        {"row": "pysr",     "key": "C_c10", "name": "Halo model + SR", "marginalized": ["b2"],
         "source": ANALYSIS_OUT_DIR, "curves": ANALYSIS_PREDICTIONS}]
# (the van Daalen+20
# row moved to the literature comparison, paper_figures/bcemu_comparison/)
EXTRA_SYMBOLS = {"b2": "b_2"}                # LaTeX of coefficient names the v3 script does not know


def set_name(marginalized):
    '''
    The file-name form of a set of marginalized coefficients.

    Parameters
    ----------
    marginalized    ::   list
                         coefficient names, e.g. ["k1", "E"]

    Returns
    -------
    name            :   str
                         e.g. "k1+E", or "none" for the empty set
    '''
    if not marginalized:
        return "none"
    return "+".join(marginalized)


def stage_inputs():
    '''
    Write the held-out fit arrays of each row at the shared boxes and its summary in the v3 format (key, rank, name,
    n_coeff, marginalized, per-suite L_zero and L_map); rank is None, so the v3 row label is the row name alone.

    Not called by main(): the files in inputs/ now hold the multistart MAP fits written by
    paper_figures/multistart/regenerate_inputs.py, and calling this function would overwrite them with the earlier
    single-start fits.
    '''
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for row in ROWS:
        # the v4 run's file stem, e.g. "T64__gaussian__k1+E"
        file_stem = f"{row['key']}__gaussian__{set_name(row['marginalized'])}"
        losses    = json.loads((row["source"] / "losses" / f"{file_stem}.json").read_text())

        # curves at the shared boxes, in the v3 .npz format
        predictions = np.load(row["curves"] / f"{file_stem}.npz")
        np.savez(INPUT_DIR / f"{row['row']}.npz", **shared_boxes.figure_arrays(predictions))

        # per-suite mean losses and the row label, in the v3 .json format
        suites = {}
        for suite, suite_losses in losses["suites"].items():
            suites[suite] = {"L_zero": suite_losses["L_zero"], "L_map": suite_losses["L_map"]}
        summary = {"key": row["key"], "rank": None, "name": row["name"], "n_coeff": losses["n_coeff"],
                   "marginalized": row["marginalized"], "suites": suites}
        (INPUT_DIR / f"{row['row']}.json").write_text(json.dumps(summary, indent=1))


def load_v3_figure_module():
    '''
    Import the v3 held-out fits script as a module and point it at the staged v4 inputs.

    The v3 script is loaded from its file path (it is not on the import path) and two of its module globals are
    changed after import: FITS_DIR, the folder it reads <row id>.{npz,json} from, and SYMBOL_OF_NAME, its map from
    coefficient names to LaTeX.

    Returns
    -------
    module          :   module
                         cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py with v4 inputs
    '''
    # import the script under its own name without running its main()
    specification = importlib.util.spec_from_file_location("fig_heldout_fits_cfit", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)

    # redirect its inputs to this folder and teach it the coefficient names of the new rows
    module.FITS_DIR = INPUT_DIR
    module.SYMBOL_OF_NAME.update(EXTRA_SYMBOLS)
    return module


def main():
    '''
    Draw the figure with the v3 script from the staged multistart inputs, save the review PNG and, with --paper, the
    PDF.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    figure_module = load_v3_figure_module()
    row_keys      = [row["row"] for row in ROWS]       # one figure row per staged file, top to bottom

    # colors.scheme(None) selects the v3 script's active colour scheme
    figure = figure_module.draw_figure(row_keys, figure_module.colors.scheme(None))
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
