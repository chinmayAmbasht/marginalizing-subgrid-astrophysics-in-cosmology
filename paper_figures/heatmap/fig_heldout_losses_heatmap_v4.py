"""PRX held-out heatmap for the v4 per-box loop. The figure is drawn by the v3 script cfit_engine/figs/loss_dotplot/fig_heldout_losses_cfit.py,
imported, not edited: three panels of models x (held-out suites, pooled), the log evidence per held-out box (the
per-box evidence the paper calls log Z_cross), the zero-shot loss L_0 and the adapted loss L_MAP.

This wrapper swaps the rows and their inputs. The rows are those of the held-out fits figure, labelled by role, without
trial ids:
    rows       rank 1 (T64) with M = 1, 2 and 3 coefficients marginalized per box ({k1}, the selected {k1, E}, and
               {k1, E, A}, which the open ladder did not promote), the best seed form (S3), the best constrained PySR
               equation by log Z_cross (C_c10) and the van Daalen+20 refit, each at its selected set
    evidence   log Z of each held-out fold over the suite's boxes; pooled, the total over all 3726 held-out boxes.
               The converged per-box evidence of
               results/converged_evidence/per_box_gaussian/<key>.json, except M = 3: it has no set of three coefficients,
               so M3_EVIDENCE chooses the v4 round-2 open-ladder cache (single-start MAP, unconverged evidence;
               scratch/round2/cache_T64_openR/harness_T64_openR/per_box/T01.json) or a dash
    forest     random forest: last row,
               zero-shot loss only (random_forest_zero_shot.py, scored with the same C_fit,b^(-j)); it has no
               evidence and no adapted fit, so those cells show a dash
    losses     losses/<key>__gaussian__<R>.json per suite; pooled, the mean over all held-out boxes of
               box_losses/<key>__gaussian__<R>.npz (every box weighs the same, as v3); M = 3 from
               scratch/round2/out_sets/T64_M3_A

Losses are whitened chi^2 values per box, L = r^T [C_fit,b^(-j)]^-1 r with r = S_model - S on the 16 k bins and
C_fit = C_fv/h + C_survey the held-out covariance: L_0 at the fold prior mean (zero-shot), L_MAP at the per-box MAP of
the marginalized coefficients (adapted). log Z is in nats per held-out box. The figure is the "held-out losses
(heatmap)" of the README table.

Inputs : agentic_loop/analysis/out/{losses,box_losses}/, results/converged_evidence/per_box_gaussian/,
         agentic_loop/scratch/round2/ (the M = 3 row), paper_figures/heatmap/out/random_forest_zero_shot.npz.
Output: paper_figures/heatmap/heldout_losses_heatmap_v4.png (review); with --paper <pdf path> also the
        PDF through pdflatex (pgf backend, minus signs kept) at 500 dpi, labels in regular weight as the v3 paper PDF.
Run (from the repository root):  python paper_figures/heatmap/fig_heldout_losses_heatmap_v4.py [--paper <pdf>]
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                                         # the repository root
TRACK_DIR        = (REPOSITORY_ROOT / "agentic_loop")
ANALYSIS_OUT_DIR  = TRACK_DIR / "analysis" / "out"                       # losses of the analysis of all 152 equations
M3_OUT_DIR       = TRACK_DIR / "scratch" / "round2" / "out_sets" / "T64_M3_A"                  # losses of {k1, E, A}
M3_EVIDENCE_FILE = TRACK_DIR / "scratch" / "round2" / "cache_T64_openR" / "harness_T64_openR" / "per_box" / "T01.json"
CONVERGED_DIR      = (REPOSITORY_ROOT / "results" / "converged_evidence"
                    / "per_box_gaussian")                      # converged per-box evidence of the 152 forms
M3_EVIDENCE      = "v4"                                  # "v4" (M3_EVIDENCE_FILE) or "missing" (a dash)
V3_FIGURE_SCRIPT = REPOSITORY_ROOT / "cfit_engine" / "figs" / "loss_dotplot" / "fig_heldout_losses_cfit.py"
OUTPUT_PNG       = Path(__file__).resolve().parent / "heldout_losses_heatmap_v4.png"
REVIEW_DPI       = 200                       # dpi of the PNG for checking by eye
PAPER_DPI        = 500                       # every paper figure at 500 dpi
PGF_SETTINGS     = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,            # as fig_heldout_losses_cfit_paper_pgf.py
                    "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}
# rows, top to bottom: row id, form key, row label (no trial ids), marginalized set R, folder of its losses, file with
# its per-fold evidence
ROWS = [{"row": "rank1_M1", "key": "T64",   "label": r"Rank 1, $M=1$",        "marginalized": ["k1"],
         "losses": ANALYSIS_OUT_DIR, "evidence": CONVERGED_DIR / "T64.json"},
        {"row": "rank1_M2", "key": "T64",   "label": r"Rank 1, $M=2$",        "marginalized": ["k1", "E"],
         "losses": ANALYSIS_OUT_DIR, "evidence": CONVERGED_DIR / "T64.json"},
        {"row": "rank1_M3", "key": "T64",   "label": r"Rank 1, $M=3$",        "marginalized": ["k1", "E", "A"],
         "losses": M3_OUT_DIR,      "evidence": M3_EVIDENCE_FILE if M3_EVIDENCE == "v4" else None},
        {"row": "seed",     "key": "S3",    "label": "Best seed form",        "marginalized": ["k0", "A"],
         "losses": ANALYSIS_OUT_DIR, "evidence": CONVERGED_DIR / "S3.json"},
        {"row": "pysr",     "key": "C_c10", "label": "Halo model + SR",       "marginalized": ["b2"],
         "losses": ANALYSIS_OUT_DIR, "evidence": CONVERGED_DIR / "C_c10.json"},
        {"row": "vd",       "key": "VD",    "label": "van Daalen+20 (refit)", "marginalized": ["b"],
         "losses": ANALYSIS_OUT_DIR, "evidence": CONVERGED_DIR / "VD.json"}]
FOREST_ROW     = {"row": "forest", "label": "Random forest"}
FOREST_LOSSES  = Path(__file__).resolve().parent / "out" / "random_forest_zero_shot.npz"   # suite, L_zero per box
MISSING_LABEL  = "--"                    # cell text of a quantity the row does not have
MISSING_COLOUR = "#f2f2f2"               # light gray cell behind MISSING_LABEL
ROW_HEIGHT     = 2.5 / 6                 # figure height per row, inches (the v3 figure: 2.5 in for six rows)
# Wong (2011) colours, one per row; the heatmap itself does not use them (the v3 script needs a palette)
ROW_COLOURS = {"rank1_M1": "#56B4E9", "rank1_M2": "#0072B2", "rank1_M3": "#009E73", "seed": "#CC79A7",
               "pysr": "#D55E00", "vd": "#E69F00", "forest": "#999999"}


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


def load_v3_figure_module():
    '''
    Import the v3 heatmap script as a module and give it the v4 rows.

    The v3 script keys everything by its MODEL_LABELS (row id -> label); use_palette() then fills its MODELS dict
    (row id -> (label, colour)), whose order sets the row order of the heatmap.

    Returns
    -------
    module          :   module
                         cfit_engine/figs/loss_dotplot/fig_heldout_losses_cfit.py with v4 rows
    '''
    specification = importlib.util.spec_from_file_location("fig_heldout_losses_cfit", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)

    # replace the v3 rows with the v4 rows (the random forest last), then fill MODELS from them
    module.MODEL_LABELS = {row["row"]: row["label"] for row in ROWS}
    module.MODEL_LABELS[FOREST_ROW["row"]] = FOREST_ROW["label"]
    module.PALETTES     = {"wong": ROW_COLOURS}
    module.use_palette("wong")
    return module


def box_loss_file(row):
    '''
    The per-box loss arrays of one row.

    Parameters
    ----------
    row             ::   dict
                         entry of ROWS

    Returns
    -------
    path            :   pathlib.Path
                         box_losses/<key>__gaussian__<R>.npz (suite, L_zero, L_map, each of shape (3726,))
    '''
    return row["losses"] / "box_losses" / f"{row['key']}__gaussian__{set_name(row['marginalized'])}.npz"


def load_losses(suites, pooled_label):
    '''
    Per-suite and pooled zero-shot and adapted losses of every row.

    The per-suite values are the suite means stored in the loss summary JSON; the pooled value is the mean over all
    3726 held-out boxes of the per-box arrays, so larger suites weigh more in it.

    Parameters
    ----------
    suites          ::   tuple
                         held-out suite names, in the column order
    pooled_label    ::   str
                         name of the pooled column

    Returns
    -------
    losses          :   dict
                         row id -> {"L_zero": {suite or pooled_label: float}, "L_map": {...}}
    '''
    losses = {}
    for row in ROWS:
        # the summary of this form at its marginalized set R under the Gaussian prior, and its per-box arrays
        file_stem  = f"{row['key']}__gaussian__{set_name(row['marginalized'])}"
        summary    = json.loads((row["losses"] / "losses" / f"{file_stem}.json").read_text())
        box_losses = np.load(box_loss_file(row))

        row_losses = {"L_zero": {}, "L_map": {}}
        for loss_name in row_losses:
            for suite in suites:
                row_losses[loss_name][suite] = summary["suites"][suite][loss_name]
            row_losses[loss_name][pooled_label] = float(np.mean(box_losses[loss_name]))
        losses[row["row"]] = row_losses

    # Random forest: zero-shot loss only (suite means and pooled mean of its per-box losses); no adapted fit (NaN).
    forest       = np.load(FOREST_LOSSES)
    forest_zero  = {suite: float(np.mean(forest["L_zero"][forest["suite"] == suite])) for suite in suites}
    forest_zero[pooled_label] = float(np.mean(forest["L_zero"]))
    losses[FOREST_ROW["row"]] = {"L_zero": forest_zero,
                                 "L_map":  {group: np.nan for group in list(suites) + [pooled_label]}}
    return losses


def load_evidence(suites, pooled_label):
    '''
    Log evidence per held-out box of every row: each fold's log Z over the suite's boxes, and pooled.

    The evidence record stores, for each marginalized set, the per-fold log Z (summed over the held-out boxes of that
    fold) and the total over all folds; dividing by the number of boxes gives nats per box.

    Parameters
    ----------
    suites          ::   tuple
                         held-out suite names, in the column order
    pooled_label    ::   str
                         name of the pooled column

    Returns
    -------
    evidence        :   dict
                         row id -> {suite or pooled_label: log Z per box, nats}
    '''
    evidence = {}
    for row in ROWS:
        if row["evidence"] is None:                                              # no converged evidence: a dash
            evidence[row["row"]] = {group: np.nan for group in list(suites) + [pooled_label]}
            continue
        record       = json.loads(row["evidence"].read_text())
        selected_set = record["sets"]["+".join(row["marginalized"])]
        suite_of_box = np.load(box_loss_file(row))["suite"]                     # (3726,)

        # per-suite log Z per box, then the pooled total per box
        evidence[row["row"]] = {}
        for suite in suites:
            number_of_boxes = int(np.sum(suite_of_box == suite))
            evidence[row["row"]][suite] = selected_set["per_fold"][suite] / number_of_boxes
        evidence[row["row"]][pooled_label] = selected_set["total"] / suite_of_box.size
    evidence[FOREST_ROW["row"]] = {group: np.nan for group in list(suites) + [pooled_label]}
    return evidence


def write_cell(axis, figure_module, column, row, label, text_colour, groups):
    '''
    Write the text of one heatmap cell in the style of the v3 figure.

    Parameters
    ----------
    axis            ::   matplotlib.axes.Axes
                         panel
    figure_module   ::   module
                         the v3 figure script
    column, row     ::   int
                         cell position (imshow data coordinates: column = x, row = y)
    label           ::   str
                         cell text
    text_colour     ::   str
                         colour of the text
    groups          ::   list
                         column names (held-out suites, then the pooled column); not used in the body
    '''
    axis.text(column, row, label, ha="center", va="center", fontsize=figure_module.panel_style.FS - 1.5,
              color=text_colour, fontweight="normal")


def draw_heatmap(figure_module, losses, evidence):
    '''
    The v3 heatmap (figure_module.draw_heatmap) with cells that a row does not have (NaN) drawn in light gray with a
    dash: the random forest has a zero-shot loss only. The column's best log Z ignores missing cells.

    Parameters
    ----------
    figure_module   ::   module
                         the v3 figure script, with the v4 rows installed
    losses          ::   dict
                         output of load_losses()
    evidence        ::   dict
                         output of load_evidence()

    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         one row of three panels: log Z per box, L_0, L_MAP
    '''
    import matplotlib.colors as colour_tools

    # Layout: columns = the four held-out suites then the pooled column; rows = the models in MODELS order.
    # Masked (NaN) cells take the colour map's "bad" colour, MISSING_COLOUR.
    groups      = list(figure_module.config.SUITES) + [figure_module.MEAN_LABEL]
    model_keys  = list(figure_module.MODELS)
    figure_size = (3.0 * 3 + 1.2, ROW_HEIGHT * len(model_keys))
    figure, axes = plt.subplots(1, 3, figsize=figure_size, sharey=True)
    colour_map  = plt.get_cmap(figure_module.HEATMAP_CMAP).with_extremes(bad=MISSING_COLOUR)

    # evidence panel: shading = deficit below the best row of the column (log scale)
    # The deficit (nats per box) is clipped to EVIDENCE_LIMITS, so the best row (deficit 0) takes the lightest
    # colour; the cell text is the log Z per box itself.
    evidence_norm = colour_tools.LogNorm(*figure_module.EVIDENCE_LIMITS)
    values  = np.array([[evidence[key][group] for group in groups] for key in model_keys])    # (rows, columns)
    deficit = np.nanmax(values, axis=0, keepdims=True) - values
    shown   = np.clip(deficit, *figure_module.EVIDENCE_LIMITS)                   # NaN stays NaN
    axes[0].imshow(np.ma.masked_invalid(shown), cmap=colour_map, norm=evidence_norm, aspect="auto")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if np.isnan(values[row, column]):
                write_cell(axes[0], figure_module, column, row, MISSING_LABEL, "black", groups)
                continue
            # white text on the darker cells (upper 38% of the normalized colour range)
            text_colour = "white" if evidence_norm(shown[row, column]) > 0.62 else "black"
            write_cell(axes[0], figure_module, column, row, figure_module.evidence_label(values[row, column]),
                       text_colour, groups)
    axes[0].set_title(r"log evidence $\log Z$ per box", fontsize=figure_module.panel_style.FS)

    # loss panels: shared log scale, darker = larger loss
    loss_norm    = colour_tools.LogNorm(*figure_module.LOSS_LIMITS)
    panel_titles = {"L_zero": r"zero-shot loss $L_0$", "L_map": r"adapted loss $L_\mathrm{MAP}$"}
    for axis, loss_name in zip(axes[1:], ("L_zero", "L_map")):
        grid = np.array([[losses[key][loss_name][group] for group in groups] for key in model_keys])  # (rows, cols)
        axis.imshow(np.ma.masked_invalid(grid), cmap=colour_map, norm=loss_norm, aspect="auto")
        for row in range(grid.shape[0]):
            for column in range(grid.shape[1]):
                value = grid[row, column]
                if np.isnan(value):
                    write_cell(axis, figure_module, column, row, MISSING_LABEL, "black", groups)
                    continue
                # one decimal below 100, none above
                text_colour = "white" if loss_norm(value) > 0.62 else "black"
                label = f"{value:.1f}" if value < 100 else f"{value:.0f}"
                write_cell(axis, figure_module, column, row, label, text_colour, groups)
        axis.set_title(panel_titles[loss_name], fontsize=figure_module.panel_style.FS)

    # White separator lines, suite tick labels in the paper's TeX names, and the row labels on the first panel.
    for axis in axes:
        axis.axvline(len(figure_module.config.SUITES) - 0.5, color="white", lw=2.0)   # suites | pooled column
        axis.axhline(len(model_keys) - 1.5, color="white", lw=2.0)                    # equations | random forest
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels([figure_module.panel_style.SUITE_TEX.get(group, group) for group in groups],
                             rotation=30, ha="right")
        axis.tick_params(length=0)
        axis.minorticks_off()
    axes[0].set_yticks(range(len(model_keys)))
    axes[0].set_yticklabels(figure_module.model_labels())
    figure.subplots_adjust(wspace=0.05)
    return figure


def main():
    '''
    Draw the heatmap with the v3 script, save the review PNG and, with --paper, the PDF.

    Command-line option: --paper <pdf> also saves the figure as a PDF at PAPER_DPI through pgf.
    '''
    # Load the v3 module with the v4 rows and apply the paper's panel style.
    figure_module = load_v3_figure_module()
    figure_module.panel_style.style()
    suites       = tuple(figure_module.config.SUITES)
    pooled_label = figure_module.MEAN_LABEL

    # Draw and save the review PNG.
    figure = draw_heatmap(figure_module, load_losses(suites, pooled_label), load_evidence(suites, pooled_label))
    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    print(OUTPUT_PNG)

    # Paper version through pgf (pdflatex), which keeps proper minus signs.
    if "--paper" in sys.argv:
        paper_path = Path(sys.argv[sys.argv.index("--paper") + 1])
        with mpl.rc_context(PGF_SETTINGS):
            figure.savefig(paper_path, backend="pgf", dpi=PAPER_DPI, bbox_inches="tight")
        print(paper_path)
    plt.close(figure)


if __name__ == "__main__":
    main()
