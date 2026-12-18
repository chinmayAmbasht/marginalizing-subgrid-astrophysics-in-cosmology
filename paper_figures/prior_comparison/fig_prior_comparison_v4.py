"""PRX appendix figure (app:dependence_prior): how the per-box evidence of the
v4 loop depends on the fold prior. The main text uses the Gaussian fold prior; the v4 run also scored every form with a
flat prior over the fold range of each coefficient.

Panels:
    left     log Z_cross per held-out box under the flat prior against the Gaussian prior, for every form the v4 run scored
             (65 loop equations, 5 seeds, the 60 seed-grammar forms, 19 constrained and 2 unconstrained PySR equations
             and the van Daalen+20 refit), with the 1:1 line
    right    the loop forms of either top five, one row each (ordered by the Gaussian score, labelled "Gaussian rank /
             flat rank"): log Z_cross per box under the Gaussian prior (filled circle) and the flat prior (open
             square), each with +-sigma_fold per box

Printed: the numbers the appendix paragraph quotes (Spearman correlation over the loop and seed forms, the two top fives,
the rank of each rank-1 form under the other prior, the mean shift).
Output: paper_figures/prior_comparison/prior_comparison_v4.png (review); with --paper <pdf path> also the
        PDF through pdflatex (pgf backend) at 500 dpi.
Run (from the repository root):  python paper_figures/prior_comparison/fig_prior_comparison_v4.py [--paper <pdf>]

Definitions (README.md and the paper):
    log Z_cross   the per-box evidence score of a form at its selected set R: the log evidence of every held-out box,
                  with its coefficients in R marginalized under the fold prior, summed over the four leave-one-suite-out
                  folds; here divided by the number of held-out boxes (3726), in nats per box
    sigma_fold    the scatter of that score between folds, also divided by the number of boxes (nats per box)
    flat prior    in the scoring code (agentic_loop/flat_per_box.py, vsurvey/flat_prior_map.py) the flat bounds of each
                  coefficient are the 1st and 99th percentiles of per-box fits to the boxes of the three training
                  suites of the fold
    "loop forms"  in the code below means the 65 loop trials (T##) and the 5 seed forms (S#), 70 forms

Input files: agentic_loop/analysis/forms_v4.txt (the 152 forms the v4 run scored, one key per line) and
agentic_loop/analysis/out/per_box_gaussian/<key>.json and per_box_flat/<key>.json, one per scored form, with the keys
n_boxes, selected_R, score_per_box and sets -> {"<R joined by +>": {sigma_fold, ...}}.
load_scores() reads the forms listed in forms_v4.txt. In this release the two folders also hold the 21 unconstrained
PySR equations rescored after the v4 run (agentic_loop/analysis/extra_forms_unconstrained.txt); they are not in
forms_v4.txt, so the left panel draws the 152 forms listed above. The printed numbers use only the loop and seed forms.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]       # repository root (for core.figures)
sys.path.insert(0, str(REPOSITORY_ROOT))

import core.figures.panelspec as panel_style

#####################################################################
# Settings
#####################################################################
ANALYSIS_OUT_DIR  = (REPOSITORY_ROOT / "agentic_loop" / "analysis" / "out")   # per_box_gaussian/ and per_box_flat/
FORMS_FILE       = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "forms_v4.txt"   # the 152 forms of the v4 run
OUTPUT_PNG       = Path(__file__).resolve().parent / "prior_comparison_v4.png"
REVIEW_DPI       = 200
PAPER_DPI        = 500                       # every paper figure at 500 dpi
PGF_SETTINGS     = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,            # as the other v4 paper figures
                    "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}\usepackage{amssymb}"}
FIGURE_SIZE      = (6.8, 3.3)                # inches, full text width
TOP_FIVE         = 5
PRIOR_STYLES     = {"gaussian": ("Gaussian prior", "#0072B2", "o", "#0072B2"),   # label, colour, marker, face
                    "flat":     ("flat prior",     "#D55E00", "s", "white")}
ROW_OFFSET       = 0.15                      # vertical offset of the two priors' markers within a row
# form groups: key prefix -> (legend label, colour, marker, zorder); Okabe-Ito (Wong 2011) colours, as the money plot
GROUPS = {"T":   ("Agent loop",                "#0072B2", "o", 4),
          "S":   ("Seed forms",                "#CC79A7", "s", 3),
          "G":   ("Seed-grammar enumeration",  "#009E73", "^", 2),
          "C_":  ("Constrained SR",            "#56B4E9", "D", 2),
          "U_":  ("Unconstrained SR",          "#555555", "v", 2),
          "VD":  ("van Daalen+20 refit",       "#E69F00", "P", 2)}


def group_of_key(key):
    '''
    The group prefix of a form key.

    Parameters
    ----------
    key             ::   str
                         e.g. "T64", "S3", "G064", "C_c10", "U_c11", "VD"

    Returns
    -------
    prefix          :   str
                         key of GROUPS
    '''
    # the two-letter prefixes are tested first, so that no key is caught by a one-letter prefix by mistake
    for prefix in ("C_", "U_", "VD", "T", "S", "G"):
        if key.startswith(prefix):
            return prefix
    raise ValueError(f"unknown form {key}")


def form_keys():
    '''
    The keys of the 152 forms the v4 run scored, in sorted order.

    forms_v4.txt has one form per line (the key is the first word); lines starting with '#' are comments.

    Returns
    -------
    keys            :   list
                         form keys, sorted
    '''
    keys = []
    for line in FORMS_FILE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        keys.append(line.split()[0])
    return sorted(keys)


def load_scores():
    '''
    Per-box evidence and per-box sigma_fold of every form of forms_v4.txt under both priors, at each prior's selected
    set.

    Each prior has its own ladder, so the selected set R can differ between the two priors (for rank 1: {k1, E} under
    the Gaussian prior, {k1, k0} under the flat prior).

    Returns
    -------
    scores          :   dict
                         key -> {"gaussian": (log Z_cross, sigma_fold), "flat": (log Z_cross, sigma_fold)}, nats per box
    '''
    scores = {}
    for key in form_keys():
        scores[key] = {}
        for prior in ("gaussian", "flat"):
            record       = json.loads((ANALYSIS_OUT_DIR / f"per_box_{prior}" / f"{key}.json").read_text())

            # the stored sigma_fold is for the total over all boxes; divide by the number of boxes for nats per box
            selected_set = record["sets"]["+".join(record["selected_R"])]
            sigma_box    = selected_set["sigma_fold"] / record["n_boxes"]
            scores[key][prior] = (record["score_per_box"], sigma_box)
    return scores


def ranked(keys, scores, prior):
    '''
    Keys ordered by per-box evidence under one prior, best first.

    Parameters
    ----------
    keys            ::   list
                         form keys
    scores          ::   dict
                         output of load_scores()
    prior           ::   str
                         "gaussian" or "flat"

    Returns
    -------
    ordered         :   list
                         keys, best first
    '''
    return sorted(keys, key=lambda key: scores[key][prior][0], reverse=True)


def print_appendix_numbers(scores):
    '''
    Print the numbers the appendix paragraph quotes, over the 70 loop and seed forms.

    Parameters
    ----------
    scores          ::   dict
                         output of load_scores()

    Returns
    -------
    labelled        :   list
                         loop and seed forms of either top five (labelled in the right panel)
    '''
    # the loop trials (T##) and the seed forms (S#), ranked under each prior
    loop_keys      = [key for key in scores if group_of_key(key) in ("T", "S")]
    gaussian_order = ranked(loop_keys, scores, "gaussian")
    flat_order     = ranked(loop_keys, scores, "flat")

    # rank correlation of the two scores, and the change of score from the Gaussian to the flat prior (nats per box)
    gaussian_score = np.array([scores[key]["gaussian"][0] for key in loop_keys])
    flat_score     = np.array([scores[key]["flat"][0] for key in loop_keys])
    correlation    = spearmanr(gaussian_score, flat_score).correlation
    shift          = flat_score - gaussian_score

    print(f"loop and seed forms: {len(loop_keys)}, Spearman {correlation:.3f}")
    print("top five, Gaussian:", gaussian_order[:TOP_FIVE])
    print("top five, flat:    ", flat_order[:TOP_FIVE])
    print(f"Gaussian rank 1 {gaussian_order[0]} is flat rank {flat_order.index(gaussian_order[0]) + 1}; "
          f"flat rank 1 {flat_order[0]} is Gaussian rank {gaussian_order.index(flat_order[0]) + 1}")

    # score gap between the two rank-1 forms under each prior, to compare with sigma_fold
    gap_flat = scores[flat_order[0]]["flat"][0] - scores[gaussian_order[0]]["flat"][0]
    gap_gaussian = scores[gaussian_order[0]]["gaussian"][0] - scores[flat_order[0]]["gaussian"][0]
    print(f"gap between the two rank-1 forms: flat {gap_flat:.3f}, Gaussian {gap_gaussian:.3f} nats/box; "
          f"sigma_fold Gaussian {scores[gaussian_order[0]]['gaussian'][1]:.3f}, flat {scores[flat_order[0]]['flat'][1]:.3f}")
    print(f"flat minus Gaussian: median {np.median(shift):.3f}, range {shift.min():.2f} to {shift.max():.2f} nats/box")

    # union of the two top fives, without duplicates, in first-seen order (dict keys keep insertion order)
    labelled = list(dict.fromkeys(gaussian_order[:TOP_FIVE] + flat_order[:TOP_FIVE]))
    return labelled


def draw_scatter(axis, scores, keys):
    '''
    Flat against Gaussian log Z_cross per box, one marker per form, by group.

    Parameters
    ----------
    axis            ::   matplotlib.axes.Axes
                         panel to draw on
    scores          ::   dict
                         output of load_scores()
    keys            ::   list
                         forms to draw

    Returns
    -------
    handles         :   list
                         one marker handle per group, for the legend
    '''
    handles = []
    for prefix, (label, colour, marker, zorder) in GROUPS.items():
        group_keys = [key for key in keys if group_of_key(key) == prefix]
        if not group_keys:
            continue
        # x: Gaussian-prior score, y: flat-prior score, both nats per box
        gaussian_values = np.array([scores[key]["gaussian"][0] for key in group_keys])
        flat_values     = np.array([scores[key]["flat"][0] for key in group_keys])
        handle = axis.scatter(gaussian_values, flat_values, s=14, marker=marker, color=colour, edgecolor="white",
                              linewidth=0.3, zorder=zorder, label=label)
        handles.append(handle)
    return handles


def draw_top_rows(axis, scores, labelled):
    '''
    One row per labelled form: log Z_cross per box under each prior with +-sigma_fold per box. Rows are labelled by
    the form's rank among the loop and seed forms under the Gaussian and the flat prior, not by trial id.

    Parameters
    ----------
    axis            ::   matplotlib.axes.Axes
                         panel to draw on
    scores          ::   dict
                         output of load_scores()
    labelled        ::   list
                         forms of either top five

    Returns
    -------
    handles         :   list
                         one handle per prior, for the legend
    '''
    # rows ordered by the Gaussian score; row i sits at y = i (the y axis is inverted below)
    rows    = ranked(labelled, scores, "gaussian")
    handles = []
    for prior_index, (prior, (label, colour, marker, face)) in enumerate(PRIOR_STYLES.items()):
        # the Gaussian markers sit a little above the row centre, the flat ones a little below (after the inversion)
        offset   = -ROW_OFFSET if prior_index == 0 else ROW_OFFSET
        values   = np.array([scores[key][prior][0] for key in rows])
        sigmas   = np.array([scores[key][prior][1] for key in rows])
        y_values = np.arange(len(rows)) + offset
        handle   = axis.errorbar(values, y_values, xerr=sigmas, fmt=marker, ms=4.5, color=colour,
                                 markerfacecolor=face, elinewidth=0.9, capsize=0, label=label)
        handles.append(handle)

    # row labels "Gaussian rank / flat rank", ranks counted among the 70 loop and seed forms
    loop_keys      = [key for key in scores if group_of_key(key) in ("T", "S")]
    gaussian_order = ranked(loop_keys, scores, "gaussian")
    flat_order     = ranked(loop_keys, scores, "flat")
    row_labels     = []
    for key in rows:
        gaussian_rank = gaussian_order.index(key) + 1
        flat_rank     = flat_order.index(key) + 1
        row_labels.append(f"{gaussian_rank} / {flat_rank}")
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels(row_labels)
    axis.set_ylabel("rank, Gaussian / flat prior")
    axis.invert_yaxis()                                   # Gaussian rank 1 on top
    axis.tick_params(axis="y", length=0)
    return handles


def draw_figure(scores, labelled):
    '''
    The two panels: all forms (flat against Gaussian), and the forms of either top five under both priors.

    Parameters
    ----------
    scores          ::   dict
                         output of load_scores()
    labelled        ::   list
                         forms of either top five

    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    panel_style.style()
    figure, (all_axis, top_axis) = plt.subplots(1, 2, figsize=FIGURE_SIZE, gridspec_kw={"width_ratios": [1, 1.05]})

    # left panel: every scored form, with the 1:1 line on square axes
    all_keys      = list(scores)
    group_handles = draw_scatter(all_axis, scores, all_keys)
    # axis range: from 2 nats/box below the lowest score of any form under either prior up to a fixed 46 nats/box
    lower         = min(min(values[0] for values in scores[key].values()) for key in all_keys) - 2
    upper         = 46
    all_axis.plot([lower, upper], [lower, upper], color="0.5", lw=0.8, ls="--", zorder=1)
    all_axis.set_xlim(lower, upper)
    all_axis.set_ylim(lower, upper)
    all_axis.set_aspect("equal")
    all_axis.set_xlabel(r"$\log Z_\mathrm{cross}$ per box, Gaussian prior")
    all_axis.set_ylabel(r"$\log Z_\mathrm{cross}$ per box, flat prior")

    # right panel: the forms of either top five, with the prior legend above it
    prior_handles = draw_top_rows(top_axis, scores, labelled)
    top_axis.set_xlabel(r"$\log Z_\mathrm{cross}$ per box")
    top_axis.legend(handles=prior_handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                    fontsize=panel_style.FS - 1, frameon=False)

    # the group legend of the left panel, below both panels
    figure.legend(handles=group_handles, loc="lower center", ncol=3, fontsize=panel_style.FS - 1, frameon=False,
                  bbox_to_anchor=(0.5, -0.12), handletextpad=0.2, columnspacing=1.2)
    figure.subplots_adjust(wspace=0.35)
    return figure


def main():
    '''
    Print the appendix numbers, draw the figure, save the review PNG and, with --paper, the PDF.
    '''
    scores   = load_scores()
    labelled = print_appendix_numbers(scores)
    figure   = draw_figure(scores, labelled)
    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    print(OUTPUT_PNG)
    if "--paper" in sys.argv:
        # the PDF goes through pdflatex (pgf backend), which keeps the LaTeX minus signs in the labels
        paper_path = Path(sys.argv[sys.argv.index("--paper") + 1])
        with mpl.rc_context(PGF_SETTINGS):
            figure.savefig(paper_path, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
        print(paper_path)
    plt.close(figure)


if __name__ == "__main__":
    main()
