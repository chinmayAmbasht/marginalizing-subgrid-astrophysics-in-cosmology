"""Held-out fits figures of the v4 per-box analysis. Working figures, PNG only.

The layout is the held-out fits figure of the paper (cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py,
drawn through its draw_figure, unchanged): columns = held-out suite; in each panel three representative held-out boxes
(10th, 50th and 90th percentile of S at k = 9.92 h/Mpc) with the per-box MAP (solid) and the zero-shot prediction at the
fold mean (dashed); the suite's mean L_MAP and L_0 in the corner. The rows depend on the figure:

  heldout_fits_<prior>_best_per_M_score.png   per M = 0, 1, 2: the ladder-path set with the largest per-box score
  heldout_fits_<prior>_best_per_M_Lmap.png    per M = 0, 1, 2: the ladder-path set with the smallest L_MAP
  heldout_fits_<prior>_top_forms.png          the TOP_FORMS forms with the largest per-box score at their selected R
  heldout_fits_<prior>_keys.png               only with --keys: the given forms at their selected R

for <prior> = gaussian (fold prior N(mu, Sigma)) and flat (training-box bounds, others at mu_O). At M = 0 both priors
predict at the fold mean, so the flat figures use the Gaussian R = {} files there.

Reads (written by analyse_form.py): analysis/out/per_box_<prior>/<key>.json (ladder: path, sets, selected_R),
analysis/out/losses/<key>__<prior>__<set>.json and analysis/out/heldout_fits/<key>__<prior>__<set>.npz.
Writes only under analysis/figs/: the PNGs, and per figure a folder staged/<figure>/ with the rows' files as the
drawing code reads them (<row>.npz copied, <row>.json with the row name).
LaTeX: used if a `latex` executable is on PATH, else matplotlib's mathtext (same labels, plainer font).
Run (from the repository root, after every shard is done):
    python agentic_loop/analysis/plot_heldout_fits_v4.py [--keys T03,S2,C_c14] [--priors gaussian,flat]

Notation: M = |R| is the number of coefficients each held-out box fits for itself; the per-box score is log Z_box of
the set divided by the number of held-out boxes (nats per box); L_MAP and L_0 are the held-out losses of the per-box
MAP and of the zero-shot prediction (box_predictions.loss_summary).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent         # agentic_loop/analysis/
TRACK_DIR    = ANALYSIS_DIR.parent                     # agentic_loop/
REPOSITORY_ROOT  = TRACK_DIR.parent                        # the repository root
DRAWING_DIR  = REPOSITORY_ROOT / "cfit_engine" / "figs" / "heldout_fits"      # the paper's held-out fits figure
# The repository root (for core.figures) and the drawing folder (for colors and fig_heldout_fits_cfit) must import.
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(DRAWING_DIR))

import matplotlib

matplotlib.use("Agg")                            # draw to files only; no display is needed on a compute node
import matplotlib.pyplot as plt

import colors as heldout_colors                  # noqa: E402  the colour schemes (ACTIVE_SCHEME)
import fig_heldout_fits_cfit as heldout_figure   # noqa: E402  draw_figure, unchanged
import core.data.camels_inputs as camels_inputs  # noqa: E402

#####################################################################
# Settings
#####################################################################
ANALYSIS_OUTPUT  = Path(os.environ.get("V4_ANALYSIS_OUTPUT", ANALYSIS_DIR / "out"))     # as analyse_form.py
FIGURE_DIR       = ANALYSIS_DIR / "figs"
STAGED_DIR       = FIGURE_DIR / "staged"
PRIORS           = ("gaussian", "flat")
LADDER_SIZES     = (0, 1, 2)                     # the analysis walks the ladder path to |R| = 2
TOP_FORMS        = 6                             # rows of the top-forms figure
SET_SEPARATOR    = "+"                           # per_box_ladder.set_name
EMPTY_SET_STEM   = "none"                        # analyse_form.write_predictions: the file name of R = {}
FIGURE_DPI       = 200                           # working figure, as the v3 figure's PNG
SINGLE_ROW_LEGEND_DROP_IN = 0.30                 # inches: a one-row figure's legend moves this far down, below the
                                                 # k labels (draw_figure's margin is sized for two rows or more)
CRITERIA         = {                             # criterion -> (row name text, entry field, largest is best)
    "score": (r"best $\log Z_\mathrm{box}$", "score_per_box", True),
    "Lmap":  (r"best $L_\mathrm{MAP}$",      "L_map",         False),
}
# Coefficient name -> its symbol in the row labels (math mode); names not listed are printed as they are.
SYMBOL_OF_NAME   = {"k0": "k_0", "k1": "k_1", "k2": "k_2", "b1": "b_1", "b2": "b_2",
                    "A0": "A_0", "A1": "A_1", "A2": "A_2"}


def latex_available():
    '''
    Whether matplotlib can typeset with LaTeX here.

    Parameters:
        none

    Returns:
        available :: bool -- True if a latex executable is on PATH
    '''
    return shutil.which("latex") is not None


def use_mathtext_if_no_latex():
    '''
    Make the drawing code's style fall back to mathtext when LaTeX is missing (compute nodes may have none).
    The style function of the shared panel spec is wrapped, not edited: it still sets every other setting.

    Parameters:
        none

    Returns:
        None :: NoneType -- replaces heldout_figure.panel_style.style when no latex is found
    '''
    if latex_available():
        return
    original_style = heldout_figure.panel_style.style

    def style_without_latex():
        '''
        The original style, then LaTeX switched off and Computer Modern math symbols switched on.

        Parameters:
            none

        Returns:
            None :: NoneType -- changes matplotlib's rcParams
        '''
        original_style()
        plt.rcParams["text.usetex"] = False
        plt.rcParams["mathtext.fontset"] = "cm"      # Computer Modern symbols, close to the LaTeX figure
    # draw_figure calls panel_style.style() through the module attribute, so it picks up the wrapper.
    heldout_figure.panel_style.style = style_without_latex
    print("no latex on PATH: drawing with mathtext")


def tex_key(key):
    '''
    A model key safe for the labels: underscores escaped under LaTeX, kept under mathtext.

    Parameters:
        key :: str -- model key, e.g. C_c14

    Returns:
        text :: str -- the key as it should appear in a label (C\\_c14 under LaTeX, C_c14 under mathtext)
    '''
    if latex_available():
        return key.replace("_", r"\_")
    return key


def set_stem(prior, marginalized):
    '''
    The (prior, set) part of the prediction file names of analyse_form.write_predictions.

    Parameters:
        prior        :: str  -- "gaussian" or "flat"
        marginalized :: list -- the set R

    Returns:
        stem :: str -- <prior>__<set>; R = {} is always the Gaussian file (both priors predict at mu)
    '''
    if not marginalized:
        return f"gaussian__{EMPTY_SET_STEM}"
    return f"{prior}__{SET_SEPARATOR.join(marginalized)}"


def ladder_entries(prior):
    '''
    Every predicted ladder-path set of every analysed form under one prior.

    Parameters:
        prior :: str -- "gaussian" or "flat"

    Returns:
        entries :: list of dict -- key, M, R, selected, score_per_box (nats per box), L_map, stem (file stem in
                                   losses/ and heldout_fits/)
    '''
    entries = []
    ladder_dir = ANALYSIS_OUTPUT / f"per_box_{prior}"
    for ladder_file in sorted(ladder_dir.glob("*.json")):
        ladder       = json.loads(ladder_file.read_text())
        key          = ladder["key"]
        selected_set = list(ladder["selected_R"])

        # One entry per set on the walked path (the best set of each size M), if its predictions exist.
        for marginalized in ladder["path"]:
            stem      = f"{key}__{set_stem(prior, marginalized)}"
            loss_file = ANALYSIS_OUTPUT / "losses" / f"{stem}.json"
            fits_file = ANALYSIS_OUTPUT / "heldout_fits" / f"{stem}.npz"
            if not (loss_file.exists() and fits_file.exists()):
                print(f"  skipped {stem}: predictions not written yet")
                continue
            # The set's log Z_box (nats) under this prior, from the ladder file; the loss from the predictions.
            set_total = ladder["sets"][SET_SEPARATOR.join(marginalized)]["total"]
            losses    = json.loads(loss_file.read_text())
            entries.append({"key": key, "M": len(marginalized), "R": list(marginalized),
                            "selected": list(marginalized) == selected_set,
                            "score_per_box": set_total / ladder["n_boxes"],
                            "L_map": losses["L_map"], "stem": stem})
    return entries


def best_per_M_rows(entries, criterion):
    '''
    Per ladder size M, the set that is best by one criterion.

    Parameters:
        entries   :: list of dict -- from ladder_entries()
        criterion :: str          -- key of CRITERIA: "score" or "Lmap"

    Returns:
        rows :: list of dict -- one entry per M (sizes without entries are left out), with the row name added
    '''
    row_text, field, largest_is_best = CRITERIA[criterion]
    rows = []
    for M in LADDER_SIZES:
        candidates = [entry for entry in entries if entry["M"] == M]
        if not candidates:
            continue
        # Sort so that the best entry comes first: descending for the score, ascending for L_MAP.
        ordered = sorted(candidates, key=lambda entry: entry[field], reverse=largest_is_best)
        best    = ordered[0]
        rows.append(dict(best, name=rf"$M={M}$, {row_text}: {tex_key(best['key'])}"))
    return rows


def selected_rows(entries, keys=None):
    '''
    The forms at their selected R: the TOP_FORMS best by per-box score, or the given keys in their order.

    Parameters:
        entries :: list of dict        -- from ladder_entries()
        keys    :: list of str or None -- forms to draw; None picks the TOP_FORMS best

    Returns:
        rows :: list of dict -- one entry per form, with the row name ("#1: <key>", ...) added
    '''
    # Each form has at most one selected set under a prior.
    selected = {entry["key"]: entry for entry in entries if entry["selected"]}
    if keys is None:
        ordered = sorted(selected.values(), key=lambda entry: entry["score_per_box"], reverse=True)
        chosen  = ordered[:TOP_FORMS]
    else:
        missing = [key for key in keys if key not in selected]
        if missing:
            print(f"  not analysed (or not predicted) under this prior: {missing}")
        chosen = [selected[key] for key in keys if key in selected]

    rows = []
    for position, entry in enumerate(chosen, start=1):
        # "#" is a special character in LaTeX and must be escaped there.
        label = f"\\#{position}" if latex_available() else f"#{position}"
        rows.append(dict(entry, name=rf"{label}: {tex_key(entry['key'])}"))
    return rows


def stage_rows(rows, staged_dir):
    '''
    Copy each row's held-out examples into staged_dir as row<i>, with a json in the format draw_figure reads.

    draw_figure reads <key>.npz and <key>.json from its FITS_DIR; staging the rows under the names row0, row1, ...
    lets one form appear in several rows (e.g. best at two sizes M).

    Parameters:
        rows       :: list of dict  -- from best_per_M_rows() or selected_rows()
        staged_dir :: pathlib.Path  -- folder the drawing code reads (FITS_DIR)

    Returns:
        row_keys :: list of str -- file stems row<i>, in row order (one form may fill two rows)
    '''
    if staged_dir.exists():
        shutil.rmtree(staged_dir)                           # only ever this script's own staging folder
    staged_dir.mkdir(parents=True)
    row_keys = []
    for row_index, row in enumerate(rows):
        # The json in the format draw_figure reads: it labels the row with "name" (since "rank" is None), lists the
        # symbols of "marginalized", and prints the per-suite losses of "suites" in the panel corners.
        losses  = json.loads((ANALYSIS_OUTPUT / "losses" / f"{row['stem']}.json").read_text())
        summary = {"key": tex_key(row["key"]), "rank": None, "name": row["name"],
                   "n_coeff": losses["n_coeff"], "marginalized": row["R"], "suites": losses["suites"]}
        row_key = f"row{row_index}"
        shutil.copyfile(ANALYSIS_OUTPUT / "heldout_fits" / f"{row['stem']}.npz", staged_dir / f"{row_key}.npz")
        (staged_dir / f"{row_key}.json").write_text(json.dumps(summary, indent=1))
        row_keys.append(row_key)
        print(f"  {row['name']:44s} R = {row['R']}  score/box {row['score_per_box']:.3f}  L_MAP {row['L_map']:.2f}")
    return row_keys


def move_legend_down(figure):
    '''
    Move the legend of a one-row figure below the k-axis labels, which it overlaps otherwise.

    Parameters:
        figure :: matplotlib.figure.Figure -- figure from draw_figure, with its one legend

    Returns:
        None :: NoneType -- the legend is moved in place
    '''
    legend            = figure.legends[0]
    figure_height_in  = figure.get_size_inches()[1]
    anchor_x, anchor_y = 0.56, -0.005                # draw_figure's bbox_to_anchor
    # The anchor is in figure coordinates (0 to 1 over the height), so the drop in inches is divided by the height.
    drop_fraction     = SINGLE_ROW_LEGEND_DROP_IN / figure_height_in
    legend.set_bbox_to_anchor((anchor_x, anchor_y - drop_fraction), transform=figure.transFigure)


def save_figure(rows, figure_name):
    '''
    Stage the rows, draw them with the paper's held-out fits figure and save the PNG.

    Parameters:
        rows        :: list of dict -- rows to draw
        figure_name :: str          -- output name without suffix

    Returns:
        None :: NoneType -- writes FIGURE_DIR/<figure_name>.png (nothing if there are no rows)
    '''
    if not rows:
        print(f"  {figure_name}: no rows, nothing drawn")
        return
    staged_dir = STAGED_DIR / figure_name
    row_keys   = stage_rows(rows, staged_dir)

    # Point the drawing module at the staged files, then draw with the active colour scheme (scheme(None)).
    heldout_figure.FITS_DIR = staged_dir
    figure      = heldout_figure.draw_figure(row_keys, heldout_colors.scheme(None))
    if len(row_keys) == 1:
        move_legend_down(figure)
    output_file = FIGURE_DIR / f"{figure_name}.png"
    figure.savefig(output_file, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"  {output_file}")


def main():
    '''
    Draw the best-per-M, top-forms and (with --keys) chosen-forms figures for each prior.

    Parameters:
        none (command-line options --keys and --priors, see the module docstring)

    Returns:
        None :: NoneType -- writes the PNGs under analysis/figs/
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keys", default=None, help="comma-separated forms to draw at their selected R")
    parser.add_argument("--priors", default=",".join(PRIORS), help="comma-separated: gaussian, flat")
    arguments = parser.parse_args()

    use_mathtext_if_no_latex()
    # The drawing module's own symbol table lacks some coefficient names of the v4 forms; replace it.
    heldout_figure.SYMBOL_OF_NAME = SYMBOL_OF_NAME
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for prior in arguments.priors.split(","):
        print(f"== {prior} prior")
        entries = ladder_entries(prior)
        print(f"  {len({entry['key'] for entry in entries})} forms, {len(entries)} predicted sets")
        for criterion in CRITERIA:
            save_figure(best_per_M_rows(entries, criterion), f"heldout_fits_{prior}_best_per_M_{criterion}")
        save_figure(selected_rows(entries), f"heldout_fits_{prior}_top_forms")
        if arguments.keys:
            save_figure(selected_rows(entries, arguments.keys.split(",")), f"heldout_fits_{prior}_keys")


if __name__ == "__main__":
    main()
