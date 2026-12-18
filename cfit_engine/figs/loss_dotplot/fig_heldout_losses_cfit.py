"""Held-out losses and evidence per held-out suite, for the forms of the C_fit run that have held-out fits.

What the figure shows
---------------------
The main results table lists, for each form, the suite-mean zero-shot loss L_0 (at the fold prior mean) and adapted
loss L_MAP (at the per-box MAP: fold prior times the box's C_fit likelihood). This figure splits them by held-out
suite of the leave-one-suite-out folds. The models are rank 1 (T59), T23, the best seed (S2), halo-model constrained
symbolic regression (C_c14) and the van Daalen+20 refit (VD). The loss of one box is r^T [C_fit,b^(-j)]^-1 r with
r = Delta S = S_model - S_b, the whitened squared residual over the 16 k bins; each suite column averages it over every
complete box of that held-out suite. The "Pooled" column is the mean over all held-out boxes of the four folds
together, so every box weighs the same (not the mean over the four suites).
This is the C_fit-run version; the paper's heatmap comes from paper_figures/heatmap/fig_heldout_losses_heatmap_v4.py.

Styles, chosen on the command line (default "heatmap"):
    dumbbell   x = held-out suite (and the pooled column), models side by side; open marker L_0, filled marker L_MAP,
               joined by a line, so the drop from zero-shot to adapted is the length of the line
    rows       one row per model (as the rows of the results table), x = loss; two panels (L_0 | L_MAP), one marker
               shape per held-out suite and a bar for the pooled value
    evidence   heatmap of the held-out evidence log Z per box (nats), each cell shaded by its deficit below the best
               model of its column; file heldout_evidence_heatmap_v01.png
    heatmap    three panels side by side: the evidence panel first, then models x (suites, pooled) grids of L_0 and
               L_MAP on a shared log colour scale, each cell annotated with its value
    slopegraph one small panel per held-out suite (and the pooled column); each model is a line from L_0 (left) to
               L_MAP (right)
    arrows     one small panel per held-out suite (and the pooled column), rows = models; an arrow from L_0 to L_MAP on
               a log axis
    radar      two polar panels (L_0 | L_MAP), one spoke per held-out suite, log radius; each model a closed polygon
    parallel   parallel coordinates: one vertical axis per held-out suite (and the pooled column), each model a line,
               two panels
    violin     per-box distributions: one panel per held-out suite, split violins (left zero-shot, right adapted) per
               model
    box        per-box distributions as box plots (median, quartiles, 5-95% whiskers), paired zero-shot/adapted boxes
    ecdf       cumulative fraction of held-out boxes with loss below L, one panel per suite, solid adapted, dashed
               zero-shot
    ridgeline  stacked per-box adapted-loss densities, one ridge per model, one panel per held-out suite
The four per-box styles (violin, box, ecdf, ridgeline) use the <suite>__L_zero_boxes / <suite>__L_map_boxes arrays.

Inputs (paths relative to cfit_engine/)
---------------------------------------
    out/heldout_fits/<key>.json and <key>.npz        per-suite mean losses and per-box losses of each model (written
                                                     by cfit_engine/heldout_fits_cfit.py)
    out/model_comparison/<key>.json                  per-fold log Z of T59, C_c14 and VD (model_comparison_cfit.py)
    harness/trial_state.yaml                         per-fold log Z of the loop trial T23
    stage0/shard_0/trial_state.yaml                  per-fold log Z of the seed S2 (stage-0 trial T02)
The evidence and heatmap styles need all four; the other styles need out/heldout_fits only. All four ship with this
release (the records of the C_fit loop run, whose T## are not the trials of the per-box loop in agentic_loop/); the
scripts named above recompute the out/ files.

Outputs (in this folder)
------------------------
    heldout_losses_<style>[_<palette>]_v01.png      PNG only, 200 dpi; the palette tag is omitted for "wong"
    heldout_evidence_heatmap_v01.png                the "evidence" style
    paper_outputs/Figures/heldout_losses_heatmap.pdf  (with the "paper" argument; at the repository root, 500 dpi)

Run (from the repository root):
    python cfit_engine/figs/loss_dotplot/fig_heldout_losses_cfit.py [style ... | all] [palette=wong|ibm]
    python cfit_engine/figs/loss_dotplot/fig_heldout_losses_cfit.py paper
"""
import json
import sys
from pathlib import Path

import numpy as np

FIGURE_DIR  = Path(__file__).resolve().parent                # cfit_engine/figs/loss_dotplot/
RUN_DIR     = FIGURE_DIR.parents[1]                          # cfit_engine/
REPOSITORY_ROOT = RUN_DIR.parent                                 # repository root
sys.path.insert(0, str(REPOSITORY_ROOT))                         # so that core.* imports without PYTHONPATH

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import core.common.config as config
import core.data.camels_inputs as camels_inputs
import core.figures.panelspec as panel_style

#####################################################################
# Settings
#####################################################################
FITS_DIR   = RUN_DIR / "out" / "heldout_fits"                # <key>.json and <key>.npz of heldout_fits_cfit.py
STYLES     = ("dumbbell", "rows", "heatmap", "slopegraph", "arrows", "radar", "parallel", "violin", "box",
              "ecdf", "ridgeline", "evidence")
PER_BOX_STYLES = ("violin", "box", "ecdf", "ridgeline")      # styles that need the loss of every box
# model key -> legend label
MODEL_LABELS = {"T59": "Rank 1 (T59)", "T23": "Rank 37 (T23)", "S2": "Best seed (S2)", "C_c14": "Constrained SR",
                "VD": "van Daalen+20 (refit)"}
# palette name -> model key -> colour (choose with palette=<name> on the command line)
PALETTES = {
    # Wong (2011), as the money plot: agent loop blue, van Daalen orange, constrained PySR sky blue
    "wong": {"T59": "#0072B2", "T23": "#009E73", "S2": "#CC79A7", "C_c14": "#56B4E9", "VD": "#E69F00"},
    # IBM Design Library colour-blind-safe palette: its five colours, one per model
    "ibm":  {"T59": "#648FFF", "T23": "#785EF0", "S2": "#DC267F", "C_c14": "#FFB000", "VD": "#FE6100"},
}
DEFAULT_PALETTE = "wong"
EVIDENCE_SOURCES = {              # model key -> where its per-fold log Z (held-out evidence of each fold) is stored
    "T59":   ("comparison", "T59"),            # out/model_comparison/<key>.json, per_fold_logZ
    "T23":   ("loop", "T23"),                  # harness/trial_state.yaml, logZ_pred_per_fold
    "S2":    ("stage0", "T02"),                # stage0/shard_0/trial_state.yaml (seed S2 = stage-0 trial T02)
    "C_c14": ("comparison", "C_c14"),
    "VD":    ("comparison", "VD"),
}
EVIDENCE_LIMITS = (0.001, 100.0) # colour range of the deficit below the column's best log Z (nats per box), log
                                 # scale; smaller deficits (the best equation itself) take the lightest colour
PAPER_PDF       = REPOSITORY_ROOT / "paper_outputs" / "Figures" / "heldout_losses_heatmap.pdf"   # "paper" argument
PAPER_DPI       = 500            # every paper figure at 500 dpi (the heatmap cells are raster)
MODELS = {}                       # model key -> (legend label, colour), filled by use_palette()
SUITE_MARKERS = {"IllustrisTNG": "o", "SIMBA": "s", "Astrid": "D", "Swift-EAGLE": "^"}   # rows style only
MEAN_LABEL    = "Pooled"         # column of the mean over all held-out boxes (not the mean over suites)
LOSS_LIMITS   = (0.5, 600.0)      # common log range of L_0 and L_MAP (dimensionless chi^2-like loss per box)
MODEL_SPREAD  = 0.66              # dumbbell style: width of one suite's group of models, in x units
HEATMAP_CMAP  = "YlOrBr"          # heatmap style: sequential, light = low loss
BOX_LIMITS    = (0.08, 3000.0)    # per-box styles: log range of single-box losses
WHISKER_PERCENTILES = (5, 95)     # box style
DENSITY_POINTS      = 200         # violin and ridgeline styles: log-loss grid of the density estimate


def use_palette(palette_name):
    '''
    Fill MODELS with the legend labels and the colours of one palette. MODELS is a module-level dict read by every
    drawing function; its order (that of MODEL_LABELS) is the row and legend order of the figures.

    Parameters
    ----------

    palette_name    ::   str
                         key of PALETTES


    Returns
    -------
    None
    '''
    assert palette_name in PALETTES, f"palette must be one of {sorted(PALETTES)}"
    MODELS.clear()
    for key, label in MODEL_LABELS.items():
        MODELS[key] = (label, PALETTES[palette_name][key])


def load_losses():
    '''
    Per-suite and pooled zero-shot and adapted losses of every model: the pooled value is the mean over all held-out
    boxes of the four folds together (not the mean over suites).

    Returns
    -------
    losses          :   dict
                         model key -> {"L_zero": {suite or MEAN_LABEL: float}, "L_map": {...}}
    '''
    losses = {}
    for key in MODELS:
        # per-suite means, as stored by heldout_fits_cfit.py
        summary = json.loads((FITS_DIR / f"{key}.json").read_text())
        model_losses = {"L_zero": {}, "L_map": {}}
        for loss_name in model_losses:
            for suite in config.SUITES:
                model_losses[loss_name][suite] = summary["suites"][suite][loss_name]
        # pooled value: concatenate the per-box losses of the four suites and average them
        fits = np.load(FITS_DIR / f"{key}.npz")
        for loss_name in model_losses:
            pooled_boxes = np.concatenate([fits[f"{suite}__{loss_name}_boxes"] for suite in config.SUITES])
            model_losses[loss_name][MEAN_LABEL] = float(np.mean(pooled_boxes))    # every held-out box weighs the same
        losses[key] = model_losses
    return losses


def drawing_order(key):
    '''
    Matplotlib zorder of a model's line: rank 1 on top, then the order of MODELS (T23 nearly coincides with rank 1).

    Parameters
    ----------

    key             ::   str
                         model key of MODELS


    Returns
    -------
    zorder          :   int
                         larger draws later
    '''
    return 10 + len(MODELS) - list(MODELS).index(key)          # first model of MODELS gets the largest zorder


def draw_dumbbell(losses):
    '''
    One group per held-out suite (and the pooled column); each model is a vertical line from L_0 (open) to L_MAP
    (filled), on a log loss axis.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    groups = list(config.SUITES) + [MEAN_LABEL]
    figure, axis = plt.subplots(figsize=(6.8, 3.2))
    number_of_models = len(MODELS)
    # x offsets of the models within one group, centred on the group's integer position
    offsets = np.linspace(-MODEL_SPREAD / 2, MODEL_SPREAD / 2, number_of_models)

    for group_index, group in enumerate(groups):
        for model_index, (key, (label, colour)) in enumerate(MODELS.items()):
            x_position = group_index + offsets[model_index]
            zero_shot  = losses[key]["L_zero"][group]
            adapted    = losses[key]["L_map"][group]
            axis.plot([x_position, x_position], [zero_shot, adapted], color=colour, lw=1.2, zorder=2)
            axis.plot(x_position, zero_shot, marker="o", ms=5, mfc="white", mec=colour, mew=1.2, zorder=3)
            axis.plot(x_position, adapted, marker="o", ms=5, color=colour, zorder=3)

    axis.axvline(len(config.SUITES) - 0.5, color="0.6", lw=0.6)          # separates the suites from their mean
    axis.set_yscale("log")
    axis.set_ylim(*LOSS_LIMITS)
    axis.set_xlim(-0.5, len(groups) - 0.5)
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels([panel_style.SUITE_TEX.get(group, group) for group in groups])
    axis.set_xlabel("held-out suite")
    axis.set_ylabel(r"loss per box, $r^\top C_{\mathrm{fit}}^{-1} r$")
    axis.grid(axis="y", which="major", color="0.88", lw=0.5)
    axis.minorticks_off()

    # legend: one entry per model colour, plus the open/filled marker meaning
    model_handles = [Line2D([], [], color=colour, lw=1.2, marker="o", ms=5) for _, colour in MODELS.values()]
    type_handles  = [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="0.3", mew=1.2),
                     Line2D([], [], ls="", marker="o", ms=5, color="0.3")]
    axis.legend(model_handles + type_handles,
                [label for label, _ in MODELS.values()] + [r"zero-shot $L_0$", r"adapted $L_\mathrm{MAP}$"],
                loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=panel_style.FS - 1)
    return figure


def draw_rows(losses):
    '''
    One row per model, two panels (L_0 and L_MAP); a marker per held-out suite and a short bar for the pooled value.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True, sharex=True)
    row_of_key = {key: row for row, key in enumerate(MODELS)}
    panel_titles = {"L_zero": r"zero-shot $L_0$", "L_map": r"adapted $L_\mathrm{MAP}$"}

    for axis, loss_name in zip(axes, ("L_zero", "L_map")):
        for key, (label, colour) in MODELS.items():
            row = row_of_key[key]
            # a faint line spanning the four suites' values, then the suite markers and the pooled bar on top
            suite_values = [losses[key][loss_name][suite] for suite in config.SUITES]
            axis.plot([min(suite_values), max(suite_values)], [row, row], color=colour, lw=0.8, alpha=0.6, zorder=1)
            for suite in config.SUITES:
                axis.plot(losses[key][loss_name][suite], row, marker=SUITE_MARKERS[suite], ms=4.5, ls="",
                          mfc="white", mec=colour, mew=1.1, zorder=3)
            axis.plot(losses[key][loss_name][MEAN_LABEL], row, marker="|", ms=12, mew=2.0, color=colour, zorder=4)
        axis.set_xscale("log")
        axis.set_xlim(*LOSS_LIMITS)
        axis.set_title(panel_titles[loss_name], fontsize=panel_style.FS)
        axis.set_xlabel(r"loss per box, $r^\top C_{\mathrm{fit}}^{-1} r$")
        axis.grid(axis="x", which="major", color="0.88", lw=0.5)
        axis.minorticks_off()

    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([label for label, _ in MODELS.values()])
    axes[0].set_ylim(len(MODELS) - 0.5, -0.5)                              # rank 1 on top, as in Table III

    suite_handles = [Line2D([], [], ls="", marker=marker, ms=4.5, mfc="white", mec="0.3", mew=1.1)
                     for marker in SUITE_MARKERS.values()]
    mean_handle   = Line2D([], [], ls="", marker="|", ms=10, mew=2.0, color="0.3")
    figure.legend(suite_handles + [mean_handle], [panel_style.SUITE_TEX[suite] for suite in SUITE_MARKERS] +
                  ["pooled over all held-out boxes"], loc="lower center", ncol=5, frameon=False,
                  bbox_to_anchor=(0.55, -0.2), fontsize=panel_style.FS - 1, handletextpad=0.3, columnspacing=1.2)
    figure.subplots_adjust(wspace=0.06)
    return figure


def model_labels():
    '''
    Legend labels of the models, in the order of MODELS.

    Returns
    -------
    labels          :   list of str
                         one label per model
    '''
    return [label for label, _ in MODELS.values()]


def draw_heatmap(losses, evidence=None):
    '''
    Models x (held-out suites, pooled) grids with the value written in each cell and no colour bar:
    the held-out evidence log Z per box (if given; shaded by the deficit below the best model of the column, darker =
    larger deficit), then the zero-shot and adapted losses (shared log colour scale, darker = larger loss).

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()

    evidence        ::   dict or None
                         output of load_evidence(); None draws the two loss panels only


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    import matplotlib.colors as colour_tools

    groups = list(config.SUITES) + [MEAN_LABEL]
    number_of_panels = 2 if evidence is None else 3
    figure, axes = plt.subplots(1, number_of_panels, figsize=(3.0 * number_of_panels + 1.2, 2.5), sharey=True)
    loss_axes = axes if evidence is None else axes[1:]

    if evidence is not None:
        draw_evidence_panel(axes[0], evidence, groups)

    # one logarithmic colour scale for both loss panels, so equal colours mean equal losses
    loss_norm    = colour_tools.LogNorm(*LOSS_LIMITS)
    panel_titles = {"L_zero": r"zero-shot loss $L_0$", "L_map": r"adapted loss $L_\mathrm{MAP}$"}
    for axis, loss_name in zip(loss_axes, ("L_zero", "L_map")):
        grid = np.array([[losses[key][loss_name][group] for group in groups] for key in MODELS])   # (models, 5)
        axis.imshow(grid, cmap=HEATMAP_CMAP, norm=loss_norm, aspect="auto")
        for row in range(grid.shape[0]):
            for column in range(grid.shape[1]):
                value = grid[row, column]
                # white text on dark cells (above 62% of the colour scale), black on light ones
                text_colour = "white" if loss_norm(value) > 0.62 else "black"
                axis.text(column, row, f"{value:.1f}" if value < 100 else f"{value:.0f}", ha="center", va="center",
                          fontsize=panel_style.FS - 1.5, color=text_colour,
                          fontweight="bold" if group_is_mean(groups[column]) else "normal")
        axis.set_title(panel_titles[loss_name], fontsize=panel_style.FS)

    # shared x labels; y labels (model names) on the first panel only, since the panels share the y axis
    for axis in axes:
        axis.axvline(len(config.SUITES) - 0.5, color="white", lw=2.0)    # separates the suites from the pooled column
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels([panel_style.SUITE_TEX.get(group, group) for group in groups], rotation=30, ha="right")
        axis.tick_params(length=0)
        axis.minorticks_off()
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels(model_labels())
    figure.subplots_adjust(wspace=0.05)
    return figure


def draw_evidence_panel(axis, evidence, groups):
    '''
    One heatmap panel of log Z per held-out box,
    values written in the cells; the shading is the deficit below the best equation of the same column (log scale, the
    best equation lightest), so a darker cell is further below the best fit of that held-out suite.

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         panel to draw on

    evidence        ::   dict
                         output of load_evidence()

    groups          ::   list of str
                         columns: held-out suites, then MEAN_LABEL


    Returns
    -------
    None
    '''
    import matplotlib.colors as colour_tools

    colour_norm = colour_tools.LogNorm(*EVIDENCE_LIMITS)
    values  = np.array([[evidence[key][group] for group in groups] for key in MODELS])   # (models, 5), nats per box
    deficit = values.max(axis=0, keepdims=True) - values          # below the best equation of the column, >= 0
    shown   = np.clip(deficit, EVIDENCE_LIMITS[0], EVIDENCE_LIMITS[1])                       # log scale needs > 0
    axis.imshow(shown, cmap=HEATMAP_CMAP, norm=colour_norm, aspect="auto")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            label = evidence_label(values[row, column])
            text_colour = "white" if colour_norm(shown[row, column]) > 0.62 else "black"
            axis.text(column, row, label, ha="center", va="center", fontsize=panel_style.FS - 1.5, color=text_colour,
                      fontweight="bold" if group_is_mean(groups[column]) else "normal")
    axis.set_title(r"log evidence $\log Z$ per box", fontsize=panel_style.FS)


def group_is_mean(group):
    '''
    Whether a column is the pooled column (MEAN_LABEL), which the figures set in bold.

    Parameters
    ----------

    group           ::   str
                         suite name or MEAN_LABEL


    Returns
    -------
    is_mean         :   bool
                         True for the pooled column
    '''
    return group == MEAN_LABEL


def draw_slopegraph(losses):
    '''
    One panel per held-out suite (and the pooled column); each model is a line from L_0 at the left to L_MAP at the
    right, on a log loss axis.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    groups = list(config.SUITES) + [MEAN_LABEL]
    figure, axes = plt.subplots(1, len(groups), figsize=(6.8, 2.8), sharey=True)

    for axis, group in zip(axes, groups):
        for key, (label, colour) in MODELS.items():
            zero_shot = losses[key]["L_zero"][group]
            adapted   = losses[key]["L_map"][group]
            axis.plot([0, 1], [zero_shot, adapted], color=colour, lw=1.3, marker="o", ms=3.5, zorder=drawing_order(key))
        axis.set_yscale("log")
        axis.set_ylim(*LOSS_LIMITS)
        axis.set_xlim(-0.25, 1.25)
        axis.set_xticks([0, 1])
        axis.set_xticklabels([r"$L_0$", r"$L_\mathrm{MAP}$"])
        axis.set_title(panel_style.SUITE_TEX.get(group, group), fontsize=panel_style.FS,
                       fontweight="bold" if group_is_mean(group) else "normal")
        axis.grid(axis="y", which="major", color="0.88", lw=0.5)
        axis.minorticks_off()
    axes[0].set_ylabel(r"loss per box, $r^\top C_{\mathrm{fit}}^{-1} r$")

    model_handles = [Line2D([], [], color=colour, lw=1.3, marker="o", ms=3.5) for _, colour in MODELS.values()]
    figure.legend(model_handles, model_labels(), loc="lower center", ncol=5, frameon=False,
                  bbox_to_anchor=(0.5, -0.08), fontsize=panel_style.FS - 1, columnspacing=1.0, handlelength=1.6)
    figure.subplots_adjust(wspace=0.08)
    return figure


def draw_arrows(losses):
    '''
    One panel per held-out suite (and the pooled column), rows = models; an arrow from L_0 to L_MAP on a log axis.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    groups = list(config.SUITES) + [MEAN_LABEL]
    figure, axes = plt.subplots(1, len(groups), figsize=(6.8, 2.4), sharey=True, sharex=True)

    for axis, group in zip(axes, groups):
        for row, (key, (label, colour)) in enumerate(MODELS.items()):
            zero_shot = losses[key]["L_zero"][group]
            adapted   = losses[key]["L_map"][group]
            # an empty annotation draws only the arrow, from xytext (zero-shot) to xy (adapted)
            axis.annotate("", xy=(adapted, row), xytext=(zero_shot, row),
                          arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.3, shrinkA=0, shrinkB=0,
                                          mutation_scale=8))
            axis.plot(zero_shot, row, marker="o", ms=3.5, mfc="white", mec=colour, mew=1.0, zorder=3)
        axis.set_xscale("log")
        axis.set_xlim(*LOSS_LIMITS)
        axis.set_xticks([1, 10, 100])
        axis.set_title(panel_style.SUITE_TEX.get(group, group), fontsize=panel_style.FS,
                       fontweight="bold" if group_is_mean(group) else "normal")
        axis.grid(axis="x", which="major", color="0.88", lw=0.5)
        axis.minorticks_off()
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels(model_labels())
    axes[0].set_ylim(len(MODELS) - 0.5, -0.5)                              # rank 1 on top, as in Table III
    figure.supxlabel(r"loss per box, $r^\top C_{\mathrm{fit}}^{-1} r$ \quad (open circle: zero-shot $L_0$; "
                     r"arrow head: adapted $L_\mathrm{MAP}$)", fontsize=panel_style.FS, y=-0.06)
    figure.subplots_adjust(wspace=0.08)
    return figure


def load_box_losses():
    '''
    Per-box zero-shot and adapted losses of every model and held-out suite (one value per complete held-out box).

    Returns
    -------
    box_losses      :   dict
                         model key -> {"L_zero": {suite: 1d numpy.ndarray}, "L_map": {suite: 1d numpy.ndarray}}
    '''
    box_losses = {}
    for key in MODELS:
        fits = np.load(FITS_DIR / f"{key}.npz")
        box_losses[key] = {"L_zero": {}, "L_map": {}}
        for suite in config.SUITES:
            box_losses[key]["L_zero"][suite] = fits[f"{suite}__L_zero_boxes"]
            box_losses[key]["L_map"][suite]  = fits[f"{suite}__L_map_boxes"]
    return box_losses


def log_density(values, grid):
    '''
    Gaussian kernel density of log10(values) on a log10 grid, normalized to a peak of 1. The density is taken in
    log10 loss because the per-box losses span several decades; scipy's default (Scott's rule) bandwidth is used.

    Parameters
    ----------

    values          ::   numpy.ndarray
                         1d array of positive losses

    grid            ::   numpy.ndarray
                         1d array of log10 loss values


    Returns
    -------
    density         :   numpy.ndarray
                         1d array of the same shape as grid, peak 1
    '''
    from scipy.stats import gaussian_kde

    estimator = gaussian_kde(np.log10(values))
    density   = estimator(grid)
    return density / density.max()


def suite_legend(figure, line_handles, labels, anchor_y):
    '''
    One model legend below a figure.

    Parameters
    ----------

    figure          ::   matplotlib.figure.Figure
                         the figure

    line_handles    ::   list of matplotlib artists
                         legend handles

    labels          ::   list of str
                         legend labels

    anchor_y        ::   float
                         vertical position of the legend, figure fraction


    Returns
    -------
    None
    '''
    figure.legend(line_handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
                  bbox_to_anchor=(0.5, anchor_y), fontsize=panel_style.FS - 1, columnspacing=1.0, handlelength=1.8)


def draw_radar(losses):
    '''
    Two polar panels (L_0 and L_MAP), one spoke per held-out suite on a log radius; each model is a closed polygon.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    # one spoke per suite; the first point is repeated at the end so each polygon closes
    suites = list(config.SUITES)
    angles = np.linspace(0, 2 * np.pi, len(suites), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    # radius = log10(loss) - log10(LOSS_LIMITS[0]), so the lower loss limit sits at the centre
    log_minimum, log_maximum = np.log10(LOSS_LIMITS)
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 3.4), subplot_kw={"projection": "polar"})
    panel_titles = {"L_zero": r"zero-shot $L_0$", "L_map": r"adapted $L_\mathrm{MAP}$"}

    for axis, loss_name in zip(axes, ("L_zero", "L_map")):
        for key, (label, colour) in MODELS.items():
            radii = np.log10([losses[key][loss_name][suite] for suite in suites]) - log_minimum   # log radius
            closed_radii = np.append(radii, radii[0])
            axis.plot(closed_angles, closed_radii, color=colour, lw=1.4, zorder=drawing_order(key))
            axis.fill(closed_angles, closed_radii, color=colour, alpha=0.08)
        # radial ticks placed at losses 1, 10, 100 and labelled as powers of ten
        radial_ticks = [1, 10, 100]
        axis.set_rticks(np.log10(radial_ticks) - log_minimum)
        axis.set_yticklabels([rf"$10^{{{int(np.log10(tick))}}}$" for tick in radial_ticks], fontsize=panel_style.FS - 2)
        axis.set_ylim(0, log_maximum - log_minimum)
        axis.set_xticks(angles)
        axis.set_xticklabels([panel_style.SUITE_TEX[suite] for suite in suites], fontsize=panel_style.FS - 1)
        axis.set_title(panel_titles[loss_name], fontsize=panel_style.FS, pad=14)
        axis.grid(color="0.85", lw=0.5)
    figure.subplots_adjust(wspace=0.55)
    suite_legend(figure, [Line2D([], [], color=colour, lw=1.4) for _, colour in MODELS.values()], model_labels(), -0.04)
    return figure


def draw_parallel(losses):
    '''
    Parallel coordinates: one vertical log axis per held-out suite (and the pooled column), each model a line; L_0 and
    L_MAP panels.

    Parameters
    ----------

    losses          ::   dict
                         output of load_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    groups = list(config.SUITES) + [MEAN_LABEL]
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    panel_titles = {"L_zero": r"zero-shot $L_0$", "L_map": r"adapted $L_\mathrm{MAP}$"}

    for axis, loss_name in zip(axes, ("L_zero", "L_map")):
        # the vertical axes: grey for the suites, darker for the pooled column
        for column in range(len(groups)):
            axis.axvline(column, color="0.55" if not group_is_mean(groups[column]) else "0.2", lw=0.7, zorder=1)
        for key, (label, colour) in MODELS.items():
            axis.plot(range(len(groups)), [losses[key][loss_name][group] for group in groups], color=colour, lw=1.5,
                      zorder=drawing_order(key))
        axis.set_yscale("log")
        axis.set_ylim(*LOSS_LIMITS)
        axis.set_xlim(0, len(groups) - 1)
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels([panel_style.SUITE_TEX.get(group, group) for group in groups], rotation=30, ha="right")
        axis.set_title(panel_titles[loss_name], fontsize=panel_style.FS)
        axis.tick_params(axis="x", length=0)
        axis.minorticks_off()
        for side in ("top", "bottom", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel(r"loss per box, $r^\top C_{\mathrm{fit}}^{-1} r$")
    figure.subplots_adjust(wspace=0.08)
    suite_legend(figure, [Line2D([], [], color=colour, lw=1.5) for _, colour in MODELS.values()], model_labels(), -0.2)
    return figure


def draw_violin(box_losses):
    '''
    Split violins of the per-box losses: one panel per held-out suite; per model, zero-shot on the left half (light) and
    adapted on the right half (solid), each with a tick at its median.

    Parameters
    ----------

    box_losses      ::   dict
                         output of load_box_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    grid = np.linspace(*np.log10(BOX_LIMITS), DENSITY_POINTS)          # log10 loss grid of the densities
    half_width = 0.42                                                   # widest half-violin, in x units
    figure, axes = plt.subplots(1, len(config.SUITES), figsize=(6.8, 3.0), sharey=True)

    for axis, suite in zip(axes, config.SUITES):
        for position, (key, (label, colour)) in enumerate(MODELS.items()):
            # side = -1 draws the half-violin to the left of the model's x position, +1 to the right
            for loss_name, side in (("L_zero", -1), ("L_map", +1)):
                values  = box_losses[key][loss_name][suite]
                density = log_density(values, grid) * half_width
                axis.fill_betweenx(10 ** grid, position, position + side * density, color=colour,
                                   alpha=0.3 if loss_name == "L_zero" else 0.9, lw=0)
                median = np.median(values)
                # median tick across 80% of the half-violin's maximum width
                axis.plot([position, position + side * half_width * 0.8], [median, median], color="0.1", lw=0.8)
        axis.set_yscale("log")
        axis.set_ylim(*BOX_LIMITS)
        axis.set_xticks([])
        axis.set_xlim(-0.6, len(MODELS) - 0.4)
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        axis.grid(axis="y", which="major", color="0.9", lw=0.5)
        axis.minorticks_off()
    axes[0].set_ylabel(r"loss of one held-out box, $r^\top C_{\mathrm{fit}}^{-1} r$")
    figure.subplots_adjust(wspace=0.06)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for _, colour in MODELS.values()]
    handles += [plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=0.3), plt.Rectangle((0, 0), 1, 1, color="0.4")]
    labels   = model_labels() + [r"left: zero-shot $L_0$", r"right: adapted $L_\mathrm{MAP}$"]
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1),
                  fontsize=panel_style.FS - 1, columnspacing=1.0, handlelength=1.2)
    return figure


def draw_box(box_losses):
    '''
    Box plots of the per-box losses: one panel per held-out suite; per model, a light zero-shot box and a solid adapted box
    (median, quartiles, whiskers at WHISKER_PERCENTILES, no outlier points).

    Parameters
    ----------

    box_losses      ::   dict
                         output of load_box_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    figure, axes = plt.subplots(1, len(config.SUITES), figsize=(6.8, 3.0), sharey=True)
    pair_offset = 0.2                                                   # x offset of each box from the model position

    for axis, suite in zip(axes, config.SUITES):
        for position, (key, (label, colour)) in enumerate(MODELS.items()):
            for loss_name, offset, fill_alpha in (("L_zero", -pair_offset, 0.25), ("L_map", +pair_offset, 0.9)):
                # whis given as percentiles puts the whiskers at the 5th and 95th percentiles of the boxes
                drawn = axis.boxplot(box_losses[key][loss_name][suite], positions=[position + offset], widths=0.34,
                                     whis=WHISKER_PERCENTILES, showfliers=False, patch_artist=True)
                drawn["boxes"][0].set(facecolor=colour, alpha=fill_alpha, edgecolor=colour, lw=0.8)
                for part in ("whiskers", "caps"):
                    for line in drawn[part]:
                        line.set(color=colour, lw=0.8)
                drawn["medians"][0].set(color="0.1", lw=1.0)
        axis.set_yscale("log")
        axis.set_ylim(*BOX_LIMITS)
        axis.set_xticks([])
        axis.set_xlim(-0.6, len(MODELS) - 0.4)
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        axis.grid(axis="y", which="major", color="0.9", lw=0.5)
        axis.minorticks_off()
    axes[0].set_ylabel(r"loss of one held-out box, $r^\top C_{\mathrm{fit}}^{-1} r$")
    figure.subplots_adjust(wspace=0.06)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for _, colour in MODELS.values()]
    handles += [plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=0.25), plt.Rectangle((0, 0), 1, 1, color="0.4")]
    labels   = model_labels() + [r"left: zero-shot $L_0$", r"right: adapted $L_\mathrm{MAP}$"]
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1),
                  fontsize=panel_style.FS - 1, columnspacing=1.0, handlelength=1.2)
    return figure


def draw_ecdf(box_losses):
    '''
    Empirical cumulative distribution of the per-box losses: fraction of held-out boxes with loss below L, one panel per
    suite; adapted solid, zero-shot dashed.

    Parameters
    ----------

    box_losses      ::   dict
                         output of load_box_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    figure, axes = plt.subplots(1, len(config.SUITES), figsize=(6.8, 2.6), sharey=True, sharex=True)

    for axis, suite in zip(axes, config.SUITES):
        for key, (label, colour) in MODELS.items():
            for loss_name, line_style, line_width in (("L_map", "-", 1.4), ("L_zero", "--", 1.0)):
                # empirical CDF: the i-th smallest loss has a fraction i / N of the boxes at or below it
                sorted_values = np.sort(box_losses[key][loss_name][suite])
                fractions     = np.arange(1, sorted_values.size + 1) / sorted_values.size
                axis.step(sorted_values, fractions, where="post", color=colour, ls=line_style, lw=line_width)
        axis.set_xscale("log")
        axis.set_xlim(*BOX_LIMITS)
        axis.set_ylim(0, 1.02)
        axis.set_xticks([1, 100])                                         # two ticks: no clash between panels
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        axis.grid(color="0.9", lw=0.5)
        axis.minorticks_off()
    axes[0].set_ylabel("fraction of held-out boxes")
    figure.supxlabel(r"loss of one held-out box, $r^\top C_{\mathrm{fit}}^{-1} r$", fontsize=panel_style.FS, y=-0.04)
    figure.subplots_adjust(wspace=0.08)
    handles = [Line2D([], [], color=colour, lw=1.4) for _, colour in MODELS.values()]
    handles += [Line2D([], [], color="0.3", lw=1.4), Line2D([], [], color="0.3", lw=1.0, ls="--")]
    suite_legend(figure, handles, model_labels() + [r"adapted $L_\mathrm{MAP}$", r"zero-shot $L_0$"], -0.2)
    return figure


def draw_ridgeline(box_losses):
    '''
    Ridgeline plot: per held-out suite, one ridge per model showing the density of the adapted per-box loss (solid
    fill) over the zero-shot density (outline), stacked with rank 1 on top.

    Parameters
    ----------

    box_losses      ::   dict
                         output of load_box_losses()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    grid = np.linspace(*np.log10(BOX_LIMITS), DENSITY_POINTS)
    ridge_height = 1.6                 # peak height of a ridge, in units of the spacing between ridges
    figure, axes = plt.subplots(1, len(config.SUITES), figsize=(6.8, 3.0), sharey=True, sharex=True)

    for axis, suite in zip(axes, config.SUITES):
        for row, (key, (label, colour)) in enumerate(MODELS.items()):
            # the first model of MODELS gets the top baseline; each density (peak 1) is scaled to ~1 ridge spacing
            baseline = len(MODELS) - 1 - row
            adapted_density   = log_density(box_losses[key]["L_map"][suite], grid) * ridge_height * 0.6
            zero_shot_density = log_density(box_losses[key]["L_zero"][suite], grid) * ridge_height * 0.6
            axis.fill_between(10 ** grid, baseline, baseline + adapted_density, color=colour, alpha=0.85, lw=0,
                              zorder=10 - row)
            axis.plot(10 ** grid, baseline + zero_shot_density, color=colour, lw=0.9, ls="--", zorder=10 - row)
            axis.axhline(baseline, color="0.75", lw=0.4, zorder=1)
        axis.set_xscale("log")
        axis.set_xlim(*BOX_LIMITS)
        axis.set_xticks([0.1, 10, 1000])
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        axis.minorticks_off()
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks([len(MODELS) - 1 - row for row in range(len(MODELS))])
    axes[0].set_yticklabels(model_labels())
    axes[0].set_ylim(-0.1, len(MODELS) - 1 + ridge_height * 0.65)
    figure.supxlabel(r"loss of one held-out box, $r^\top C_{\mathrm{fit}}^{-1} r$ \quad (fill: adapted "
                     r"$L_\mathrm{MAP}$; dashed: zero-shot $L_0$)", fontsize=panel_style.FS, y=-0.04)
    figure.subplots_adjust(wspace=0.06)
    return figure


def load_evidence():
    '''
    Held-out evidence per box of every model: log Z of each fold divided by the number of complete boxes of the
    held-out suite, and pooled (sum over folds divided by all held-out boxes, the log Z_cross per box of the results
    table). The number of boxes per suite is read from the T59 held-out fits (complete boxes depend on the data
    only, so they are the same for every model).

    Returns
    -------
    evidence        :   dict
                         model key -> {suite or MEAN_LABEL: log Z per box, nats}
    '''
    import yaml

    # trial records of the loop and of stage 0, keyed by trial id
    loop_records   = {trial["trial"]: trial for trial in
                      yaml.safe_load((RUN_DIR / "harness" / "trial_state.yaml").read_text())["trials"]}
    stage0_records = {trial["trial"]: trial for trial in
                      yaml.safe_load((RUN_DIR / "stage0" / "shard_0" / "trial_state.yaml").read_text())["trials"]}

    # per-fold log Z (total nats over the held-out suite's boxes) of every model, from the source named in
    # EVIDENCE_SOURCES; per_fold[key] maps suite -> log Z of the fold that holds that suite out
    per_fold = {}
    for key, (source, record_key) in EVIDENCE_SOURCES.items():
        if source == "comparison":
            per_fold[key] = json.loads((RUN_DIR / "out" / "model_comparison" / f"{record_key}.json").read_text())["per_fold_logZ"]
        elif source == "loop":
            per_fold[key] = loop_records[record_key]["logZ_pred_per_fold"]
        else:
            per_fold[key] = stage0_records[record_key]["logZ_pred_per_fold"]

    # number of complete held-out boxes per suite, from the per-box losses of rank 1
    reference_fits = np.load(FITS_DIR / "T59.npz")
    boxes_of_suite = {suite: reference_fits[f"{suite}__L_map_boxes"].size for suite in config.SUITES}
    total_boxes    = sum(boxes_of_suite.values())

    evidence = {}
    for key in MODELS:
        evidence[key] = {}
        for suite in config.SUITES:
            evidence[key][suite] = per_fold[key][suite] / boxes_of_suite[suite]
        evidence[key][MEAN_LABEL] = sum(per_fold[key][suite] for suite in config.SUITES) / total_boxes   # log Z_cross / box
    return evidence


def evidence_label(value):
    '''
    Cell text of a log Z per box: three decimals below 0.1 in absolute value, two below 10, one above.

    Parameters
    ----------

    value           ::   float
                         log Z per box, nats


    Returns
    -------
    label           :   str
                         LaTeX minus sign for negative values
    '''
    if abs(value) < 0.1:
        text = f"{value:.3f}"
    elif abs(value) < 10:
        text = f"{value:.2f}"
    else:
        text = f"{value:.1f}"
    return f"${text}$"


def draw_evidence_heatmap(evidence):
    '''
    The evidence panel alone (log Z per box, shaded by the deficit below the best model of each column), as a figure.

    Parameters
    ----------

    evidence        ::   dict
                         output of load_evidence()


    Returns
    -------
    figure          :   matplotlib.figure.Figure
                         the figure
    '''
    groups = list(config.SUITES) + [MEAN_LABEL]
    figure, axis = plt.subplots(figsize=(4.3, 2.5))
    draw_evidence_panel(axis, evidence, groups)
    axis.axvline(len(config.SUITES) - 0.5, color="white", lw=2.0)
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels([panel_style.SUITE_TEX.get(group, group) for group in groups], rotation=30, ha="right")
    axis.set_yticks(range(len(MODELS)))
    axis.set_yticklabels(model_labels())
    axis.tick_params(length=0)
    axis.minorticks_off()
    return figure

def main(style, palette_name=DEFAULT_PALETTE):
    '''
    Draw the chosen style in the chosen palette and save it as PNG in FIGURE_DIR.

    Parameters
    ----------

    style           ::   str
                         one of STYLES

    palette_name    ::   str
                         key of PALETTES; files of a palette other than DEFAULT_PALETTE carry its name


    Returns
    -------
    None
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    assert style in STYLES, f"style must be one of {STYLES}"
    use_palette(palette_name)
    panel_style.style()
    drawer_of_style = {"dumbbell": draw_dumbbell, "rows": draw_rows, "heatmap": draw_heatmap,
                       "slopegraph": draw_slopegraph, "arrows": draw_arrows, "radar": draw_radar,
                       "parallel": draw_parallel, "violin": draw_violin, "box": draw_box, "ecdf": draw_ecdf,
                       "ridgeline": draw_ridgeline, "evidence": draw_evidence_heatmap}
    # the evidence style reads the per-fold log Z; the loss styles read the suite means or the per-box losses, and the
    # heatmap adds the evidence panel
    if style == "evidence":
        figure = draw_evidence_heatmap(load_evidence())
        output_path = FIGURE_DIR / "heldout_evidence_heatmap_v01"
    else:
        losses = load_box_losses() if style in PER_BOX_STYLES else load_losses()
        if style == "heatmap":
            figure = draw_heatmap(losses, load_evidence())
        else:
            figure = drawer_of_style[style](losses)
        palette_tag = "" if palette_name == DEFAULT_PALETTE else f"_{palette_name}"
        output_path = FIGURE_DIR / f"heldout_losses_{style}{palette_tag}_v01"
    figure.savefig(output_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(output_path.with_suffix(".png"))


def save_paper_pdf():
    '''
    Write the heatmap (evidence, L_0 and L_MAP panels; default palette) as a PDF at PAPER_DPI to PAPER_PDF.

    Returns
    -------
    None
    '''
    use_palette(DEFAULT_PALETTE)
    panel_style.style()
    figure = draw_heatmap(load_losses(), load_evidence())
    figure.savefig(PAPER_PDF, dpi=PAPER_DPI, bbox_inches="tight")
    plt.close(figure)
    print(PAPER_PDF)


# Command line: "paper" writes the PDF and stops; otherwise every argument is a style ("all" for every style) or
# palette=<name>; with no style argument the heatmap is drawn
if __name__ == "__main__":
    if "paper" in sys.argv[1:]:
        save_paper_pdf()
        sys.exit()
    palette_arguments = [argument for argument in sys.argv[1:] if argument.startswith("palette=")]
    chosen_palette    = palette_arguments[-1].split("=", 1)[1] if palette_arguments else DEFAULT_PALETTE
    requested_styles  = [argument for argument in sys.argv[1:] if not argument.startswith("palette=")] or ["heatmap"]   # heatmap chosen
    for requested_style in (STYLES if requested_styles == ["all"] else requested_styles):
        main(requested_style, chosen_palette)
