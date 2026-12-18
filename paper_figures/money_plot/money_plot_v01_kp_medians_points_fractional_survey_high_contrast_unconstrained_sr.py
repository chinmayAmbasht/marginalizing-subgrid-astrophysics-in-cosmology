"""PRX money plot for the v4 per-box loop. The figure is drawn by the v3 script cfit_engine/figs/fig_money_plot_cfit.py, imported, not edited,
in the paper's style (lower panel "medians_points", top panel "kp", units "fractional", palette PALETTE_NAME = Paul Tol
"high contrast"; see FIGURE_ARGUMENTS). This wrapper swaps its inputs:

    models     rank 1 of the v4 loop (T64, k_1 and E marginalized per box), the van Daalen+20 refit (b) and the
               constrained PySR equation with the highest per-box log Z_box (C_c10, b_2), each at the set R its
               Gaussian-prior ladder selected
    box        SIMBA box 835 (the v3 box: the held-out box with the median S at k = 9.92 h/Mpc); the box order of the
               v4 predictions is that of v3, which this script checks
    bands      v4 money_plot_bands/<key>__gaussian__<R>.npz (per-box MAP and zero-shot residuals of all 918
               SIMBA boxes); the random forest's residuals are those of ctol (no covariance, same boxes)

    band       the yellow LSST band of the lower panel is
               +-sqrt(diag C_survey) / B_fid, with C_survey = V_bcemu_flat (vbcemu/out/v_bcemu.npz), the
               survey term of C_fit in every v4 fit, as a fraction of P (B_fid the fiducial BCemu boost). It replaces
               the v3 coherent tolerance of ctol (an error coherent over one e-fold in k, cosmology fixed).
    C_fv       a light grey band behind the LSST band at +-sqrt(diag C_fv,SIMBA / h) / (1 + mean S of the
               SIMBA CV boxes), smoothed through the 16 bin values by the v3 script's smooth_curve (PCHIP in log k)
               (finite_volume_loss/sigma_k_hartlap.json; the 10% shrinkage toward the diagonal leaves the diagonal unchanged).
               It is drawn in FV_BAND_COLOR (a light blue) in the current palette.

How the wrapper changes the v3 figure without editing it: it sets module globals of the imported v3 script (inputs,
labels, limits, palette), replaces some of its functions (draw_point_bars, draw_zoom_insets, plt.subplots), and wraps
the matplotlib methods Axes.text, Axes.legend, Axes.plot, Axes.fill_between and Figure.legend for the rest of the
process, so that calls with the v3 script's literal labels, positions and styles come out restyled.

Notation: S(k) = P_hydro/P_DMO - 1; the lower panel shows the fractional error P_model/P_hydro - 1 = (S_model - S_b) /
(1 + S_b) in per cent; C_fit = C_fv/h + C_survey is the likelihood covariance (h the Hartlap factor).

Inputs are written in the v3 format to paper_figures/money_plot/inputs/ (money_plot_predictions.{npz,json}
and bands/<key>.npz). The figure goes to paper_figures/money_plot/money_plot_vNN_<style>.{png,py}; the
PDF the v3 script draws (pdflatex, 500 dpi) is moved to <pdf path> with --paper, and removed otherwise (PNG only).
The .py of a rendition is a copy of this wrapper (the v3 script copies its module __file__, which load_v3_figure_module
points here); fig_money_plot_v4_unconstrained.py runs this wrapper with a fourth model and renames its rendition with
the suffix _unconstrained_sr.
Run (from the repository root):
    PYTHONPATH=.:base_engine/figs:cfit_engine/figs python paper_figures/money_plot/fig_money_plot_v4.py [--paper <pdf>]
"""
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib.axes
import matplotlib.figure
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
# ---- input and output paths ----
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                                   # the repository root
ANALYSIS_OUT_DIR  = (REPOSITORY_ROOT / "agentic_loop" / "analysis" / "out")      # holds predictions/, money_plot_bands/
V3_FIGURE_SCRIPT = REPOSITORY_ROOT / "cfit_engine" / "figs" / "fig_money_plot_cfit.py"
V3_SUMMARY_FILE  = REPOSITORY_ROOT / "cfit_engine" / "out" / "money_plot_predictions.json"   # box of the v3 figure
V3_ARRAYS_FILE   = REPOSITORY_ROOT / "cfit_engine" / "out" / "money_plot_predictions.npz"
FOREST_SOURCE    = REPOSITORY_ROOT / "ctol" / "out" / "money_plot_bands" / "RF.npz"          # random forest residuals
FIGURE_DIR       = Path(__file__).resolve().parent
INPUT_DIR        = FIGURE_DIR / "inputs"
BANDS_DIR        = INPUT_DIR / "bands"
PREDICTION_FILE  = INPUT_DIR / "money_plot_predictions.npz"
SUMMARY_FILE     = INPUT_DIR / "money_plot_predictions.json"
SURVEY_COVARIANCE_FILE = REPOSITORY_ROOT / "vbcemu" / "out" / "v_bcemu.npz"   # C_survey of the v4 fits
SURVEY_BAND_FILE       = INPUT_DIR / "c_survey_band.npz"        # in the v3 tolerance format: k, sigma_tol (fraction)

# ---- text of the lower panel: v3 literals and their replacements ----
OLD_SURVEY_BAND_TEXT   = r"LSST Y10 $\pm1\sigma$ ($\Delta\ln k = 1$)"            # the v3 script's in-panel label
SURVEY_BAND_TEXT       = r"LSST Y10 $\pm1\sigma$ ($C_\mathrm{survey}$)"   # in-panel label of the LSST band
# the v3 script's lower-panel note, relabelled
# ("all 918 SIMBA boxes ..." becomes "SIMBA test set ..."; \1 is the suite name caught by the pattern)
OLD_SAMPLE_PATTERN     = re.compile(r"^all \d+ (\S+) boxes")
NEW_SAMPLE_TEXT        = r"\1 test set"

# ---- markers, bars and curves ----
# every model keeps its 16-84% bars (BARS_ONLY_FOR_AGENT_LOOP off), and the zero-shot curves
# of the analytic models are limited to ZERO_SHOT_CURVES (v3 labels; the random forest is always drawn)
BARS_ONLY_FOR_AGENT_LOOP = False
# open markers (white face,
# edge in the curve's colour) on the curves and in the legend, larger than v3's
HOLLOW_POINTS            = True
HOLLOW_POINT_SIZE        = 9.0        # points (v3 POINT_MARKER_SIZE: 5.0)
HOLLOW_FACE_COLOR        = "white"
# held-out box curve: Tol muted green, chosen over Tol bright green #228833, which deuteranopes confuse
# with the van Daalen rose (CIEDE2000 colour difference 11.6 instead of 9.6)
V3_HELD_OUT_STYLE        = {"color": "black", "lw": 1.4, "zorder": 5}   # the v3 data_style (a local literal)
HELD_OUT_COLOR           = "#117733"
HELD_OUT_LINE_WIDTH      = 2.0        # points (v3: 1.4)
# no-feedback curve: black and dash-dot (the random forest is dashed and grey). Black stays distinct from every
# top-panel line for colour-blind readers (CIEDE2000 >= 27.8), where Tol purple read as the agent loop's navy for
# protanopes (CIEDE2000 6.1)
V3_NO_FEEDBACK_STYLE     = {"color": "0.45", "ls": "--", "lw": 1.4, "zorder": 1}   # the v3 dmo_style
NO_FEEDBACK_COLOR        = "#000000"
NO_FEEDBACK_LINE_STYLE   = "-."
ZERO_SHOT_CURVES         = ()                                                       # no analytic zero-shot curves
OLD_BAR_NOTE             = r"median (lines), 16--84\% (bars)"                       # the v3 lower-panel note
NEW_BAR_NOTE             = r"median (lines), 16--84\% of the agent loop (bars)"

# ---- axes ranges and panel sizes ----
# enlarge the lower panel so the LSST band shows at low k (v3: height ratios [1.3, 1], figsize (9, 10))
# lower-panel range, +-10% (v3: (-18, 18), ticks every 5)
LOWER_LIMITS           = (-10.0, 10.0)
LOWER_TICKS            = [-10, -5, 0, 5]       # no +10 label: it would touch the upper panel
# k range of both panels (v3: (0.30, 11.8)): from the smallest k-bin of the inputs minus K_LOWER_MARGIN, to K_UPPER
K_LOWER_MARGIN         = 0.001         # h/Mpc
K_UPPER                = 10.0          # h/Mpc
# the v3 LSST-band label sits at k = 0.36, on the new left edge: moved right, as the C_fv label (FV_TEXT_POSITION)
SURVEY_LABEL_KP        = (0.36, -2.8)  # v3 position (k [h/Mpc], error [%])
SURVEY_LABEL_POSITION  = (0.375, -3.1)  # clear of the lowest-k error bar of halo model + SR
LOWER_PANEL_HEIGHT     = 1.7          # relative to the upper panel's 1.3; the figure grows so the upper panel keeps its size

# ---- the C_fv band of the lower panel ----
FV_SIGMA_FILE          = REPOSITORY_ROOT / "finite_volume_loss" / "sigma_k_hartlap.json"   # per-suite sqrt(diag C_fv,j / h) of S
FV_SUITE               = "SIMBA"                                                  # the held-out suite of the figure
# C_fv band colour: UIUC Industrial Blue #1D58A7 at 20% on white, opaque; the same colour marks the held-out box's
# +-1 sigma band in the top panel (HELD_OUT_BAND_COLOR). Tints of Illini Blue #13294B read as slate grey.
ILLINI_BLUE            = "#13294B"                                                # UIUC brand colours
ILLINI_ORANGE          = "#FF5F05"
INDUSTRIAL_BLUE        = "#1D58A7"                                                # UIUC secondary colour
FV_BAND_COLOR          = "#D2DEED"
# the top panel's +-1 sigma
# cosmic-variance band of the held-out box (replaces v3's DATA_BAND_GREY, grey "0.86")
HELD_OUT_BAND_COLOR    = FV_BAND_COLOR
FV_BAND_ZORDER         = -1                                                       # behind the LSST band (zorder 0)
FV_TEXT_COLOR          = ILLINI_BLUE
# "CAMELS-SIMBA ($C_\mathrm{fv}$)", with "+-1 sigma" as the LSST label: the top panel's legend entry for the same band (CV_BAND_LEGEND_LABEL)
FV_TEXT                = r"CAMELS-SIMBA $\pm1\sigma$ ($C_\mathrm{fv}$)"
FV_TEXT_IN_PANEL       = FV_TEXT.replace(" $", "\n$", 1)       # two lines: one line reaches the k = 1.35 error bar
FV_TEXT_POSITION       = (0.375, -5.6)                                            # k [h/Mpc], error [%]: top left

# ---- colour schemes ----
# colour schemes of the wrapper, each a v3 palette (lines and bands) plus the LSST band's label colour and opacity
PALETTE_CHOICES = {
    # IBM Design Library colour-blind-safe palette, as fig:heldout_median
    "ibm":           {"palette": {"agent_loop": "#648FFF", "van_daalen": "#FE6100", "pysr": "#DC267F",
                                  "lh_spread": "#785EF0", "survey_band": "#FFB000"},
                      "survey_text": "#9A6A00", "survey_alpha": 0.40},
    # Paul Tol "high-contrast" (blue, red, yellow) for the three models, and Tol purple for the LH spread.
    # For red-green colour blindness the purple and the blue C_fv band inside it are close (CIEDE2000 3.4).
    "high_contrast": {"palette": {"agent_loop": "#004488", "van_daalen": "#BB5566", "pysr": "#DDAA33",
                                  "lh_spread": "#6F4C9B", "survey_band": "#FFDCC8"},
                      # LSST band (see FV_BAND_COLOR): Illini Orange #FF5F05 at
                      # 22% on white, opaque, so the blue C_fv band beneath it does not tint it; label darker orange
                      "survey_text": "#B84300", "survey_alpha": 1.0},
}
# in-panel labels too faint: v3 label colour -> darker shade of the same hue
DARKER_TEXT_COLORS = {"#6699CC": "#2B5C8F",     # SIMBA LH spread label (Tol light blue)
                      "0.35":    "#000000"}     # "no feedback" label: the colour of its curve (NO_FEEDBACK_COLOR)
PALETTE_NAME     = "high_contrast"

# ---- top panel ----
# top panel: k P(k) (the paper layout); the wrapper also supports the v3 styles "pk_insets" (P(k), log axis) and
# "delta2" (Delta^2, log axis). It turns the P(k) style's zoom insets off (no_zoom_insets) and
# moves the two in-panel labels that the v3 script places in k P(k) data coordinates: "no feedback" to the same place
# relative to the curves, the LH-spread label below the band, where the steep curves leave room
TOP_STYLE           = "kp"
# per top style: v3 position (k [h/Mpc], k P [h^-2 Mpc^2]) -> new position (k [h/Mpc], top-panel quantity)
NO_FEEDBACK_KP      = (4.6, 98.0)
SPREAD_LABEL_KP     = (0.40, 64.0)
TOP_LABEL_POSITIONS = {
    # "no feedback" just above its dashed curve, the LH-spread
    # label just below the band's dip at k ~ 1, above the in-panel legend
    "kp":        {NO_FEEDBACK_KP:  (5.0, 93.0),
                  SPREAD_LABEL_KP: (0.75, 64.0)},
    "pk_insets": {NO_FEEDBACK_KP:  (4.6, 98.0 / 4.6),                          # P = k P / k, h^-3 Mpc^3
                  SPREAD_LABEL_KP: (0.75, 30.0)},
    "delta2":    {SPREAD_LABEL_KP: (1.3, 3.0)},
}
# Delta^2 rises from lower left to upper right, through the v3 in-panel legend and the "no feedback" label: the legend
# moves to the empty upper left and takes a "No feedback" line entry instead of the label
LEGEND_IN_UPPER_LEFT_STYLES = {"delta2"}
IN_PANEL_LEGEND_FIRST_LABEL = "Held-out box"                  # first entry of the v3 in-panel legend
# (v3: "$\pm1\sigma$ cosmic variance ($25\,h^{-1}\,\mathrm{Mpc}$ box)"),
# the band being the lower panel's CAMELS-SIMBA C_fv band, in the same colour (HELD_OUT_BAND_COLOR)
CV_BAND_LEGEND_LABEL        = FV_TEXT
NO_FEEDBACK_TEXT            = "no feedback"                   # the v3 in-panel label of the no-feedback curve
NO_FEEDBACK_LEGEND_LABEL    = "No feedback"
NO_FEEDBACK_STYLE           = {"color": "#000000", "ls": "-.", "lw": 1.4}   # the v3 dmo_style, recoloured and restyled

# ---- models and legend ----
# the four command-line arguments of the v3 script: lower-panel style, top-panel style, lower-panel units, palette
FIGURE_ARGUMENTS   = ["medians_points", TOP_STYLE, "fractional", PALETTE_NAME]   # the paper's style
# key, label of the v3 script (selects colour and marker), marginalized set R the Gaussian ladder selected
MODELS = [{"key": "T64",   "label": "Rank 1",              "marginalized": ["k1", "E"]},
          {"key": "VD",    "label": "van Daalen+20 (fit)", "marginalized": ["b"]},
          {"key": "C_c10", "label": "PySR (constrained)",  "marginalized": ["b2"]}]
# legend names: the
# coefficients marginalized per box only
DISPLAY_NAME = {"Rank 1":              r"Agentic loop ($k_1$, $E$ marg.)",
                "Best seed":           "Best seed form",
                "van Daalen+20 (fit)": r"van Daalen+20 refit ($b$ marg.)",
                "PySR (constrained)":  r"Halo model + SR ($b_2$ marg.)"}  # (the template follows from the halo model)
LEGEND_TITLE_PATTERN = re.compile(r"\n\(\$p\$ coefficients; marginalized ones\)$")   # second line of the v3 title
# adapted fits in the left column, zero-shot and random
# forest in the right one (matplotlib fills ncol=2 column by column, in the v3 script's handle order)
LEGEND_COLUMNS        = 2
LEGEND_COLUMN_SPACING = 0.8           # in font-size units
LEGEND_HANDLE_LENGTH  = 2.0           # in font-size units (v3: 2.4)
LEGEND_FONT           = 14            # points (v3: 17 in one column); two columns must fit the panel width
FOREST_DISPLAY_NAME    = "Random forest"             # without "(not applicable)"
ZERO_SHOT_DISPLAY_NAME = {"Rank 1":             r"Agentic loop (none marg.)",
                          "PySR (constrained)": r"Halo model + SR (none marg.)"}


def analysis_file_name(model):
    '''
    The v4 file name of a model at its selected set, e.g. "T64__gaussian__k1+E.npz".

    The pattern is <key>__<prior>__<R>: the form key, the prior of the per-box evidence (Gaussian), and the
    marginalized coefficients joined by "+" ("none" for the empty set).

    Parameters
    ----------
    model           ::   dict
                         entry of MODELS

    Returns
    -------
    name            :   str
                         file name
    '''
    set_name = "+".join(model["marginalized"]) if model["marginalized"] else "none"
    return f"{model['key']}__gaussian__{set_name}.npz"


def write_inputs():
    '''
    Write the v4 inputs in the format of the v3 money-plot inputs, after checking the box order against v3.

    Writes PREDICTION_FILE (npz: k, truth, and model_map__<key> / model_zs__<key> = per-box MAP and zero-shot S of
    the figure's box), SUMMARY_FILE (json: suite, box row, box choice, models) and copies every model's band file,
    and the random forest's, to BANDS_DIR/<key>.npz.
    '''
    # The box of the v3 figure: its suite (SIMBA) and its row in the engine's suite block.
    v3_summary = json.loads(V3_SUMMARY_FILE.read_text())
    v3_arrays  = np.load(V3_ARRAYS_FILE)
    suite      = v3_summary["suite"]
    box_row    = v3_summary["box_row"]

    BANDS_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {"k": v3_arrays["k"], "truth": v3_arrays["truth"]}                # h/Mpc (16,); S of the box (16,)
    for model in MODELS:
        # per-box predictions (all held-out boxes of all suites) and the money-plot bands (SIMBA boxes only)
        predictions = np.load(ANALYSIS_OUT_DIR / "predictions" / analysis_file_name(model))
        bands       = np.load(ANALYSIS_OUT_DIR / "money_plot_bands" / analysis_file_name(model))

        # position of the figure's box among the SIMBA boxes; the bands must list the boxes in the same order as v3
        suite_rows  = np.where(predictions["suite"] == suite)[0]               # (918,) for SIMBA
        box_index   = int(np.where(predictions["box_row"][suite_rows] == box_row)[0][0])
        assert np.array_equal(bands["truth"][box_index], v3_arrays["truth"]), "box order differs from v3"

        arrays[f"model_map__{model['key']}"] = predictions["map"][suite_rows[box_index]]          # S, (16,)
        arrays[f"model_zs__{model['key']}"]  = predictions["zero_shot"][suite_rows[box_index]]    # S, (16,)
        shutil.copy(ANALYSIS_OUT_DIR / "money_plot_bands" / analysis_file_name(model), BANDS_DIR / f"{model['key']}.npz")
    shutil.copy(FOREST_SOURCE, BANDS_DIR / "RF.npz")
    np.savez(PREDICTION_FILE, **arrays)

    # every model is drawn adapted (at its per-box MAP)
    summary = {"suite": suite, "box_row": box_row, "box_choice": v3_summary["box_choice"],
               "models": [dict(model, adapted=True) for model in MODELS]}
    SUMMARY_FILE.write_text(json.dumps(summary, indent=1))


def load_v3_figure_module():
    '''
    Import the v3 money-plot script as a module and point it at the v4 inputs and output folder.

    Only module globals are set here; the function and method replacements are installed by the other functions
    of this wrapper (see main).

    Returns
    -------
    module          :   module
                         cfit_engine/figs/fig_money_plot_cfit.py with v4 settings
    '''
    specification = importlib.util.spec_from_file_location("fig_money_plot_cfit", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)

    # inputs and output folder
    module.PREDICTION_FILE        = PREDICTION_FILE
    module.SUMMARY_FILE           = SUMMARY_FILE
    module.BANDS_DIR              = BANDS_DIR
    module.RANK_ONE_KEY           = MODELS[0]["key"]
    module.RENDITION_DIR          = FIGURE_DIR

    # legend names and the LSST band (read from SURVEY_BAND_FILE in place of the v3 coherent tolerance)
    module.DISPLAY_NAME           = DISPLAY_NAME
    module.ZERO_SHOT_DISPLAY_NAME = ZERO_SHOT_DISPLAY_NAME
    module.FOREST_DISPLAY_NAME    = FOREST_DISPLAY_NAME
    module.SINGLE_COLUMN_LEGEND_FONT = LEGEND_FONT
    module.TOLERANCE_FILE         = SURVEY_BAND_FILE
    module.SURVEY_BAND_LABEL      = SURVEY_BAND_TEXT

    # axis ranges: lower panel in per cent, k from just below the first bin to K_UPPER
    module.MEDIANS_POINTS_LIMITS  = LOWER_LIMITS
    module.MEDIANS_POINTS_TICKS   = LOWER_TICKS
    smallest_k                    = float(np.load(PREDICTION_FILE)["k"][0])        # h/Mpc, 0.356
    module.K_LIMITS               = (smallest_k - K_LOWER_MARGIN, K_UPPER)
    module.ZERO_SHOT_LABELS       = ZERO_SHOT_CURVES

    # colours
    for name, choice in PALETTE_CHOICES.items():
        module.PALETTES[name]     = choice["palette"]
    module.SURVEY_TEXT_COLOR      = PALETTE_CHOICES[PALETTE_NAME]["survey_text"]
    module.SURVEY_BAND_ALPHA      = PALETTE_CHOICES[PALETTE_NAME]["survey_alpha"]
    module.DATA_BAND_GREY         = HELD_OUT_BAND_COLOR
    module.__file__               = __file__          # the rendition's .py copy is this wrapper
    return module


def write_survey_band():
    '''
    Write the band of the lower panel in the format the v3 script reads for its tolerance: the fractional 1 sigma on P
    from C_survey, sqrt(diag C_survey) / B_fid at the 16 k nodes (S is absolute, P = P_DMO B, so sigma_P / P =
    sigma_S / B).

    Writes SURVEY_BAND_FILE (npz: k in h/Mpc, sigma_tol as a fraction of P) and prints the band in per cent.
    '''
    # v_bcemu.npz holds V_bcemu_flat (16, 16), the fiducial BCemu boost B_fid = 1 + S_fid (16,) and k (16,)
    covariances  = np.load(SURVEY_COVARIANCE_FILE)
    sigma_s      = np.sqrt(np.diag(covariances["V_bcemu_flat"]))   # absolute S
    sigma_p_frac = sigma_s / covariances["boost_fid"]               # fraction of P
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(SURVEY_BAND_FILE, k=covariances["k"], sigma_tol=sigma_p_frac)
    print("C_survey band, sigma_P / P [%]:", np.round(100 * sigma_p_frac, 2))


def relabel_survey_band():
    '''
    Make Axes.text write SURVEY_BAND_TEXT where the v3 script writes its tolerance label (a literal in the v3 script,
    which is not edited).

    The same wrapper of Axes.text also relabels the lower-panel sample note (OLD_SAMPLE_PATTERN), moves labels found
    at known v3 positions (SURVEY_LABEL_KP, TOP_LABEL_POSITIONS), darkens faint label colours (DARKER_TEXT_COLORS)
    and, for the top styles in LEGEND_IN_UPPER_LEFT_STYLES, hides the "no feedback" label.
    '''
    original_text = matplotlib.axes.Axes.text

    def text_with_new_label(axis, x, y, string, *arguments, **keyword_arguments):
        # replace v3 label strings
        if string == OLD_SURVEY_BAND_TEXT:
            string = SURVEY_BAND_TEXT
        string = OLD_SAMPLE_PATTERN.sub(NEW_SAMPLE_TEXT, string)
        if BARS_ONLY_FOR_AGENT_LOOP:
            string = string.replace(OLD_BAR_NOTE, NEW_BAR_NOTE)

        # move labels that the v3 script places at fixed data coordinates (exact tuple match)
        if (x, y) == SURVEY_LABEL_KP:
            x, y = SURVEY_LABEL_POSITION
        label_positions = TOP_LABEL_POSITIONS.get(TOP_STYLE, {})
        if (x, y) in label_positions:
            x, y = label_positions[(x, y)]

        # darker colour for labels that are too faint
        original_color = keyword_arguments.get("color")
        if isinstance(original_color, str) and original_color in DARKER_TEXT_COLORS:
            keyword_arguments["color"] = DARKER_TEXT_COLORS[original_color]
        text_artist = original_text(axis, x, y, string, *arguments, **keyword_arguments)
        if TOP_STYLE in LEGEND_IN_UPPER_LEFT_STYLES and string == NO_FEEDBACK_TEXT:
            text_artist.set_visible(False)              # the in-panel legend names the curve instead
        return text_artist

    matplotlib.axes.Axes.text = text_with_new_label


def in_panel_legend_upper_left():
    '''
    Make Axes.legend label the v3 in-panel legend's cosmic-variance band CV_BAND_LEGEND_LABEL and, for the top styles
    in LEGEND_IN_UPPER_LEFT_STYLES, draw the legend in the upper left with a "No feedback" entry for the no-feedback
    curve.
    '''
    original_legend = matplotlib.axes.Axes.legend

    def legend_upper_left(axis, *arguments, **keyword_arguments):
        # the in-panel legend is called as legend(handles, labels) with "Held-out box" as its first label; its second
        # label is the cosmic-variance band, renamed here
        is_in_panel_legend = len(arguments) == 2 and arguments[1][0] == IN_PANEL_LEGEND_FIRST_LABEL
        if is_in_panel_legend:
            labels    = [arguments[1][0], CV_BAND_LEGEND_LABEL] + list(arguments[1][2:])
            arguments = (arguments[0], labels)
        if TOP_STYLE in LEGEND_IN_UPPER_LEFT_STYLES and is_in_panel_legend:
            handles = list(arguments[0]) + [Line2D([], [], **NO_FEEDBACK_STYLE)]
            labels  = list(arguments[1]) + [NO_FEEDBACK_LEGEND_LABEL]
            arguments = (handles, labels)
            keyword_arguments["loc"] = "upper left"
        return original_legend(axis, *arguments, **keyword_arguments)

    matplotlib.axes.Axes.legend = legend_upper_left


def bars_for_agent_loop_only(figure_module):
    '''
    Make the v3 script's draw_point_bars draw the 16-84% bar only for the agent loop (its palette colour); every
    other curve gets its marker alone, at the same staggered k on its median curve.

    Not used in the paper layout (BARS_ONLY_FOR_AGENT_LOOP is False).

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script
    '''
    original_draw_point_bars = figure_module.draw_point_bars
    agent_loop_color         = PALETTE_CHOICES[PALETTE_NAME]["palette"]["agent_loop"]

    def draw_bar_or_marker(axis, k_values, errors, point_bins, stagger_dex, color, marker, filled, zorder):
        # the agent loop (recognised by its colour) keeps the v3 marker and bar
        if color == agent_loop_color:
            return original_draw_point_bars(axis, k_values, errors, point_bins, stagger_dex, color, marker, filled,
                                            zorder)
        # other models: a marker on the median curve at the staggered k (stagger_dex = shift in log10 k), no bar
        k_shown       = k_values[point_bins] * 10 ** stagger_dex                     # h/Mpc, (points,)
        median_curve  = PchipInterpolator(np.log10(k_values), np.median(errors, axis=0))   # per cent, as v3
        marker_height = median_curve(np.log10(k_shown))
        face_color    = color if filled else "white"
        axis.plot(k_shown, marker_height, marker, color=color, markerfacecolor=face_color, markeredgewidth=1.2,
                  ms=figure_module.POINT_MARKER_SIZE, ls="none",
                  zorder=figure_module.POINT_ZORDER + zorder / 10)

    figure_module.draw_point_bars = draw_bar_or_marker


def hollow_points(figure_module):
    '''
    Make the v3 script draw every median point as an open marker of size HOLLOW_POINT_SIZE, and the legend lines'
    markers open as well (the legend proxies take matplotlib's default marker face colour).

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script
    '''
    original_draw_point_bars = figure_module.draw_point_bars

    # same call, with filled forced to False
    def draw_open_point_bars(axis, k_values, errors, point_bins, stagger_dex, color, marker, filled, zorder):
        return original_draw_point_bars(axis, k_values, errors, point_bins, stagger_dex, color, marker, False,
                                        zorder)

    figure_module.draw_point_bars   = draw_open_point_bars
    figure_module.POINT_MARKER_SIZE = HOLLOW_POINT_SIZE
    matplotlib.rcParams["lines.markerfacecolor"] = HOLLOW_FACE_COLOR      # legend proxies (no face colour given)


def recolor_data_curves():
    '''
    Make Axes.plot draw the held-out box's curve (the v3 data_style, a local literal of the v3 script) in
    HELD_OUT_COLOR at HELD_OUT_LINE_WIDTH, and the no-feedback curve (the v3 dmo_style) in NO_FEEDBACK_COLOR;
    the in-panel legend takes the curves themselves as its handles.
    '''
    original_plot = matplotlib.axes.Axes.plot

    def has_style(keyword_arguments, style):
        '''
        Whether a plot call's keyword arguments contain every key of style with the same value.

        Parameters
        ----------
        keyword_arguments   ::   dict
                                 keyword arguments of the Axes.plot call
        style               ::   dict
                                 the v3 style to recognise

        Returns
        -------
        matches             :   bool
        '''
        return {key: keyword_arguments.get(key) for key in style} == style

    def plot_with_new_data_colors(axis, *arguments, **keyword_arguments):
        if has_style(keyword_arguments, V3_HELD_OUT_STYLE):
            keyword_arguments["color"] = HELD_OUT_COLOR
            keyword_arguments["lw"]    = HELD_OUT_LINE_WIDTH
        elif has_style(keyword_arguments, V3_NO_FEEDBACK_STYLE):
            keyword_arguments["color"] = NO_FEEDBACK_COLOR
            keyword_arguments["ls"]    = NO_FEEDBACK_LINE_STYLE
        return original_plot(axis, *arguments, **keyword_arguments)

    matplotlib.axes.Axes.plot = plot_with_new_data_colors


def no_zoom_insets(figure_module):
    '''
    Make the v3 script's "pk_insets" style draw no zoom insets, so the top panel is P(k) alone.

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script
    '''
    def draw_nothing(*arguments, **keyword_arguments):
        '''
        Accept any arguments and draw nothing.

        Returns
        -------
        nothing         :   None
        '''
        return None

    figure_module.draw_zoom_insets = draw_nothing


def finite_volume_percent(figure_module):
    '''
    The extent of C_fv,SIMBA / h at each k-bin, as a fraction of P in per cent.

    sigma_S is absolute in S; dividing by 1 + mean S of the SIMBA CV boxes turns it into a fraction of P_hydro,
    since P_hydro = (1 + S) P_DMO.

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script, for cosmic_variance_mean

    Returns
    -------
    k_nodes         :   numpy.ndarray
                         (16,) k in h/Mpc
    sigma_percent   :   numpy.ndarray
                         (16,) sqrt(diag C_fv,SIMBA / h) / (1 + mean S of the SIMBA CV boxes), in per cent
    '''
    stored        = json.loads(FV_SIGMA_FILE.read_text())
    k_nodes       = np.asarray(stored["k"])
    sigma_s       = np.asarray(stored["per_suite"][FV_SUITE])               # absolute S
    mean_s        = figure_module.cosmic_variance_mean(FV_SUITE)            # (16,)
    sigma_percent = 100 * sigma_s / (1 + mean_s)
    print("C_fv,SIMBA / h band, sigma_P / P [%]:", np.round(sigma_percent, 2))
    return k_nodes, sigma_percent


def overplot_finite_volume(figure_module):
    '''
    Make Axes.fill_between draw the C_fv / h lines and their label whenever the v3 script draws the LSST band of the
    lower panel (the band is the only fill in SURVEY_BAND_COLOR), so they land on that axis before the figure is saved.

    The C_fv band is drawn as a filled band at +-sigma (FV_BAND_COLOR, behind the LSST band) through the v3 script's
    PCHIP smoothing, with its two-line label at FV_TEXT_POSITION.

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script
    '''
    k_nodes, sigma_percent = finite_volume_percent(figure_module)
    original_fill_between  = matplotlib.axes.Axes.fill_between

    def fill_between_with_finite_volume(axis, *arguments, **keyword_arguments):
        result = original_fill_between(axis, *arguments, **keyword_arguments)
        # SURVEY_BAND_COLOR is read at call time: apply_palette in the v3 script sets it from the palette
        if keyword_arguments.get("color") == figure_module.SURVEY_BAND_COLOR:
            fine_k, fine_sigma = figure_module.smooth_curve(k_nodes, sigma_percent)
            original_fill_between(axis, fine_k, -fine_sigma, fine_sigma, color=FV_BAND_COLOR, lw=0,
                                  zorder=FV_BAND_ZORDER)
            axis.text(*FV_TEXT_POSITION, FV_TEXT_IN_PANEL, fontsize=15, color=FV_TEXT_COLOR, ha="left", va="top")
        return result

    matplotlib.axes.Axes.fill_between = fill_between_with_finite_volume


def taller_lower_panel(figure_module):
    '''
    Make the v3 script's two-panel subplots call give the lower panel LOWER_PANEL_HEIGHT (v3: 1) and grow the figure
    height by the same amount, so the upper panel keeps its size.

    The figure height is scaled by (1.3 + LOWER_PANEL_HEIGHT) / (1.3 + 1), the ratio of the summed height ratios.

    Parameters
    ----------
    figure_module   ::   module
                         the v3 money-plot script
    '''
    original_subplots = figure_module.plt.subplots

    def subplots_with_taller_lower_panel(*arguments, **keyword_arguments):
        # recognise the v3 two-panel call by its height ratios [1.3, 1]
        grid = keyword_arguments.get("gridspec_kw", {})
        if grid.get("height_ratios") == [1.3, 1]:
            grid["height_ratios"] = [1.3, LOWER_PANEL_HEIGHT]
            width, height = keyword_arguments.get("figsize", (9, 10))
            keyword_arguments["figsize"] = (width, height * (1.3 + LOWER_PANEL_HEIGHT) / 2.3)
        return original_subplots(*arguments, **keyword_arguments)

    figure_module.plt.subplots = subplots_with_taller_lower_panel


def two_column_figure_legend():
    '''
    Make Figure.legend draw the v3 script's single-column model legend in LEGEND_COLUMNS columns. The v3 script
    passes ncol=1 explicitly and is not edited, so the wrapper changes that one argument on the way in.

    It also drops the second line of the legend title (LEGEND_TITLE_PATTERN).
    '''
    original_legend = matplotlib.figure.Figure.legend

    def legend_in_columns(figure, *arguments, **keyword_arguments):
        if keyword_arguments.get("ncol") == 1:
            keyword_arguments["ncol"]          = LEGEND_COLUMNS
            keyword_arguments["columnspacing"] = LEGEND_COLUMN_SPACING
            keyword_arguments["handlelength"]  = LEGEND_HANDLE_LENGTH
            if "title" in keyword_arguments:
                keyword_arguments["title"] = LEGEND_TITLE_PATTERN.sub("", keyword_arguments["title"])
        return original_legend(figure, *arguments, **keyword_arguments)

    matplotlib.figure.Figure.legend = legend_in_columns


def main():
    '''
    Write the inputs, draw the figure with the v3 script and, with --paper, copy the PDF to the given path.

    Command-line option: --paper <pdf> moves the PDF the v3 script writes to <pdf>; without it the PDF is deleted.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Stage the inputs, import the v3 script and install every change to it and to matplotlib.
    write_inputs()
    write_survey_band()
    figure_module = load_v3_figure_module()
    two_column_figure_legend()
    taller_lower_panel(figure_module)
    relabel_survey_band()
    overplot_finite_volume(figure_module)
    no_zoom_insets(figure_module)
    in_panel_legend_upper_left()
    if BARS_ONLY_FOR_AGENT_LOOP:
        bars_for_agent_loop_only(figure_module)
    if HOLLOW_POINTS:
        hollow_points(figure_module)
    recolor_data_curves()

    # The v3 main() reads its four style arguments from sys.argv: put FIGURE_ARGUMENTS first, take the --paper path
    # off the original arguments, then keep only the program name and the four style arguments.
    sys.argv = [sys.argv[0]] + FIGURE_ARGUMENTS + sys.argv[1:]
    paper_path = None
    if "--paper" in sys.argv:
        paper_path = Path(sys.argv[sys.argv.index("--paper") + 1])
    sys.argv = sys.argv[:1 + len(FIGURE_ARGUMENTS)]
    figure_module.main()

    # working figures are PNG only: the PDF the v3 script writes goes to the paper path, or is removed
    newest_pdf = max(FIGURE_DIR.glob("money_plot_v*.pdf"), key=lambda path: path.stat().st_mtime)
    if paper_path is not None:
        shutil.move(newest_pdf, paper_path)
        print("moved", newest_pdf.name, "to", paper_path)
    else:
        newest_pdf.unlink()


if __name__ == "__main__":
    main()
