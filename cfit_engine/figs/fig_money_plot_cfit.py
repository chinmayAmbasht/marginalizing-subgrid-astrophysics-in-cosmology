"""Money plot of the C_fit run: one representative held-out simulation box and every analytic model of the benchmark.

What the figure shows
---------------------
The representative box is the complete held-out box, among all four suites, with the median S at k = 9.92 h/Mpc
(the last k bin). It is a SIMBA box, so the figure shows the SIMBA fold: the fold prior mu, Sigma comes from the three
other suites, and the lower panel's statistics run over every complete SIMBA box. The models are rank 1 of the C_fit
loop (T59), the van Daalen+20 refit (VD) and the best halo-model constrained PySR equation by log Z_cross (C_c14).
Each analytic model is drawn at its per-box MAP: the fold prior times the box's C_fit likelihood, with only the
coefficients the ladder marginalizes refitted and the others at their conditional prior mean. The random forest
(trained on the three training suites) takes no data of the target box, so it is drawn zero-shot only. The published
van Daalen+20 fit and the best seed form are not drawn.

Top panel (second command-line argument, default "suppression"); each model is drawn as reference_DMO (1 + S_model):
    suppression  S(k) = P_hydro / P_DMO - 1 of the box (black line) with a +-1 sigma_CV band (grey), the 16-84%
                 spread of the held-out suite's LH boxes (green) and each model's S
    delta2       Delta^2(k) = k^3 P(k) / (2 pi^2), log axis
    kp           k P(k), linear axis (the paper layout)
    kp_insets    k P(k) with two zoom insets at INSET_K_RANGES
    pk_insets    P(k), log axis, with the same two insets
    three_panel  P(k) of the data and P_DMO only (for scale), then S with the models, then the error panel
sigma_CV is the scatter (standard deviation, ddof = 1) of S among the 27 CV boxes of the held-out suite: boxes of
the same cosmology and astrophysics that differ only in their initial conditions. Curves are drawn through the 16
bin values with a PCHIP interpolation in log k (display only).

Lower panel, style (first command-line argument, default "points"):
    points          at the four k bins nearest K_POINTS (as Fig. 7 of Pandey et al. 2023, arXiv:2301.02186): marker =
                    median and bar = 16-84% over every complete held-out box of the suite; models staggered in k
    bands           line = median, light band with thin edges = 16-84% over the same boxes, at all 16 bins
    one_box         one curve per model for the box of the top panel only
    medians         smooth median curves over the same boxes: per-box MAP (solid) of every model, zero-shot at the
                    fold prior mean (dashed) for the models in ZERO_SHOT_LABELS, and the random forest (zero-shot)
    median_bands    the same, each curve with its 16-84% band over the boxes (light fill, thin edges in the curve's
                    line style)
    medians_points  the "medians" curves plus, at the four POINT_K_VALUES bins, a marker on each curve with its 16-84%
                    bar over the boxes, staggered in k (the paper layout)

Lower panel, units (third command-line argument, default "fractional"):
    fractional         P_model / P_hydro - 1 = Delta S / (1 + S_b) in per cent, the residual that the C_fit loss
                       scores. Yellow band: the LSST Y10 +-1 sigma tolerance for a model error that is coherent over
                       one e-fold in k around k, other scales fixed (Gaussian + super-sample covariance). It does not
                       depend on the k binning.
    fractional_symlog  the same on a symlog axis (linear within +-SYMLOG_LINEAR_PERCENT), so the whole band shows
    sigma_cv           (S_model - S_b) / sigma_CV, as Pandey+23 Fig. 7; grey band: +-1
    sigma_fv           (S_model - S_b) / sigma_fv, sigma_fv = sqrt(diag) of the mean C_fv / h of the three training
                       suites, Hartlap factor h included as in C_fit; grey band: +-1

Palette (fourth command-line argument, default "wong"): "wong" (Wong 2011) or "tol" (Paul Tol "bright").

Inputs (paths relative to the repository root)
----------------------------------------------
    cfit_engine/out/money_plot_predictions.npz    the representative box: k (h/Mpc), truth (its S) and, per model key,
                                                  model_map__<key> (per-box MAP S) and model_zs__<key> (zero-shot S)
    cfit_engine/out/money_plot_predictions.json   suite and box row of that box, and the models (key, label, adapted,
                                                  marginalized, logZ_cross), rank 1 first
    cfit_engine/out/money_plot_bands/<key>.npz    residual and residual_zero_shot (P_model / P_hydro - 1) and truth (S)
                                                  of every complete held-out box, shape (boxes, 16), written by
                                                  cfit_engine/model_comparison_cfit.py <key> --losses (T59, VD and C_c14
                                                  ship); RF.npz holds the zero-shot residuals of the random forest
                                                  trained on the three other suites (a copy also ships as
                                                  ctol/out/money_plot_bands/RF.npz)
    artifacts/data/pk_suppression_z000_allk.h5    S of the CV boxes on the native k grid (sigma_CV)
    pspace/data/pk_z000_16bins.h5                 P_DMO and P_hydro of the LH boxes (through pspace/pk_data.py)
    finite_volume_loss/sigma_k_hartlap.json             per-suite sqrt(diag C_fv,j / h) (sigma_fv)
    cfit_engine/out/coherent_tolerance.npz        the binning-free LSST Y10 tolerance curve (fractional units): k (h/Mpc)
                                                  and sigma_tol; a copy of the curve written by ctol's
                                                  coherent_tolerance.py (that script is not part of this release)
All of these files ship with the release; model_comparison_cfit.py recomputes the per-model band files.

Output
------
    cfit_engine/figs/money_plot/money_plot_vNN_<style tag>.{pdf,png,py}; the .py is a copy of this script as it drew
    that rendition. With NEW_RENDITION = False a run overwrites the latest number NN; True adds the next number.
    The PDF is compiled by pdflatex through the pgf backend: with the usetex backend, matplotlib's Type-1 font
    subsetting maps character code 0 to .notdef, and code 0 of the cmsy10 font is the minus sign, so every $-$ would
    vanish from the PDF. The PNG is drawn by Agg, which is not affected.

Run (from the repository root; the paper layout is "medians_points kp fractional wong"):
    PYTHONPATH=.:base_engine/figs python cfit_engine/figs/fig_money_plot_cfit.py
        [points|bands|one_box|medians|median_bands|medians_points]
        [suppression|delta2|kp|kp_insets|pk_insets|three_panel]
        [fractional|fractional_symlog|sigma_cv|sigma_fv] [wong|tol]
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
from scipy.interpolate import PchipInterpolator

import pspace.pk_data as pk_data
import core.common.config as config
import core.data.camels_inputs as camels_inputs
from fig_chi2_screen import dmo_power_of_boxes

#####################################################################
# Settings: input and output files
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]       # repository root
RUN_DIR          = REPOSITORY_ROOT / "cfit_engine"
PREDICTION_FILE  = RUN_DIR / "out" / "money_plot_predictions.npz"    # S of the representative box and of each model
SUMMARY_FILE     = RUN_DIR / "out" / "money_plot_predictions.json"   # suite of that box and the list of models
CV_FILE          = REPOSITORY_ROOT / "artifacts" / "data" / "pk_suppression_z000_allk.h5"   # S of the 27 CV boxes per suite
TOLERANCE_FILE   = RUN_DIR / "out" / "coherent_tolerance.npz"    # binning-free LSST Y10 tolerance (a copy of the
                                                                 # curve that ctol's coherent_tolerance.py wrote)
WRITE_PDF        = True                                   # paper figure: PDF through the pgf backend
SAVE_DPI         = 500                                    # paper figures are saved at 500 dpi
POINT_ZORDER     = 10                                     # error-bar points drawn above every curve and band
PGF_SETTINGS     = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False}  # PDF through pdflatex, see the docstring
RENDITION_DIR    = RUN_DIR / "figs" / "money_plot"         # numbered renditions
NEW_RENDITION    = False                                  # False overwrites the latest number, True adds one

#####################################################################
# Settings: lower-panel styles, limits and markers (per cent unless stated otherwise)
#####################################################################
LOWER_STYLES     = ("points", "bands", "one_box", "medians", "median_bands", "medians_points")   # lower-panel styles, see the docstring
ZERO_SHOT_STYLE  = {"ls": (0, (4, 2)), "lw": 1.8}          # zero-shot medians: dashed, in the model's colour
FOREST_STYLE     = {"color": "0.25", "ls": ZERO_SHOT_STYLE["ls"], "lw": ZERO_SHOT_STYLE["lw"]}   # random forest, zero-shot
                                                           # only: same dashes as the other zero-shots
FOREST_KEY       = "RF"                                    # file name of the random forest in BANDS_DIR
MEDIANS_LIMITS   = (-7.5, 10.5)                            # per cent, lower panel of "medians" (legend in the top legend)
MEDIANS_TICKS    = [-10, -5, 0, 5, 10]
MEDIAN_STYLES    = ("medians", "median_bands", "medians_points")   # styles drawn with median curves
MEDIANS_POINTS_LIMITS = (-18.0, 18.0)                      # per cent, lower panel of "medians_points"
MEDIANS_POINTS_TICKS  = [-15, -10, -5, 0, 5, 10, 15]
SINGLE_COLUMN         = True                               # the legend goes
                                                           # below the panels instead of to their right
SINGLE_COLUMN_LEGEND_FONT = 17                             # points, legend below the panels in the single-column layout
POINT_STAGGER_DEX     = 0.022                              # offset between the five curves' bars, dex in k
                                                           # (a factor 10**0.022 = 1.05 in k)
POINT_MARKER_SIZE     = 5.0                                # points (font units)
POINT_BAR_WIDTH       = 1.2                                # points (font units)
POINT_K_VALUES        = [0.6, 1.4, 3.4, 7.7]               # h/Mpc, interior bins so the staggered bars stay in the panel
CV_BAND_COLOR         = "0.86"                             # as the top panel's cosmic-variance band (DATA_BAND_GREY)

# Lower-panel CV band rescaled to an LSST-size survey: sigma_CV sqrt(V_box / V_survey), with V_survey the comoving
# volume of the LSST Y10 footprint (DESC Science Requirements Document) out to z = 1.5. The variance of a power
# spectrum estimate scales as 1 / volume, hence the square root of the volume ratio.
CAMELS_BOX_SIDE       = 25.0                               # Mpc/h
SURVEY_AREA_DEG2      = 14300.0                            # LSST Y10 (DESC SRD)
FULL_SKY_DEG2         = 41252.96                           # 4 pi sr in square degrees
SURVEY_Z_MAX          = 1.5                                # bulk of the shear lensing kernel
SURVEY_OMEGA_MATTER   = 0.30                               # flat LCDM
HUBBLE_DISTANCE       = 2997.92458                         # c / H0, Mpc/h
DRAW_SURVEY_CV_BAND   = False                              # not drawn (<0.005%, invisible); the value
                                                           # goes in the caption and is still printed on every run
ZERO_SHOT_POINTS      = False                              # no error-bar points on the zero-shot curves;
                                                           # their dashed medians stay
ZERO_SHOT_MARKER_OF_LABEL = {"Rank 1": "o", "PySR (constrained)": "D"}   # zero-shot: open marker in the model's colour
FOREST_MARKER         = "s"
MEDIAN_BANDS_LIMITS = (-22.0, 30.0)                        # per cent, lower panel of "median_bands"; legend on top
MEDIAN_BANDS_TICKS  = [-20, -10, 0, 10, 20]
SPREAD_ALPHA     = 0.10                                   # fill of each 16-84% band (style "median_bands")
ZERO_SHOT_LABELS = ("Rank 1", "PySR (constrained)")       # models with a zero-shot median

#####################################################################
# Settings: top-panel styles
#####################################################################
TOP_STYLES       = ("suppression", "delta2", "kp", "kp_insets", "pk_insets", "three_panel")   # see the docstring
TOP_Y_SCALE      = {"delta2": "log", "kp": "linear", "kp_insets": "linear", "pk_insets": "log"}
TOP_Y_LABEL      = {"delta2":    r"$\Delta^2(k) = k^3 P(k) / 2\pi^2$",
                    "kp":        r"$k\,P(k)\ [h^{-2}\,\mathrm{Mpc}^2]$",
                    "kp_insets": r"$k\,P(k)\ [h^{-2}\,\mathrm{Mpc}^2]$",
                    "pk_insets": r"$P(k)\ [h^{-3}\,\mathrm{Mpc}^3]$"}
INSET_K_RANGES   = [(0.45, 0.85), (2.6, 6.0)]             # h/Mpc, where the models separate
INSET_BOUNDS     = [[0.07, 0.07, 0.36, 0.36], [0.58, 0.58, 0.38, 0.38]]   # axes fractions: lower left, upper right
BAND_ALPHA       = 0.15                                   # fill of each model's 16-84% band (style "bands")
DMO_LABEL        = {"suppression": "no feedback", "three_panel": "no feedback", "delta2": r"$\Delta^2_\mathrm{DMO}$",
                    "kp": r"$k\,P_\mathrm{DMO}$", "kp_insets": r"$k\,P_\mathrm{DMO}$", "pk_insets": r"$P_\mathrm{DMO}$"}
SUITE_TEX        = {"IllustrisTNG": "IllustrisTNG", "SIMBA": "SIMBA", "Astrid": "Astrid", "Swift-EAGLE": "Swift-EAGLE"}

#####################################################################
# Settings: colours, line styles and legend names of the models
#####################################################################
# Wong (2011) colour-blind-safe five-colour palette, for curves and bands alike; black and greys stay neutral:
#   blue #0072B2 agent loop, orange #E69F00 van Daalen+20, sky blue #56B4E9 PySR, bluish green #009E73 LH spread,
#   yellow #F0E442 LSST band
# The "label" of each model in money_plot_predictions.json ("Rank 1", "van Daalen+20 (fit)", "PySR (constrained)")
# is the key of the dictionaries below. Loop ranks take RANK_COLORS, the other models STYLE_OF_LABEL.
RANK_COLORS      = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]     # rank 1: Wong blue
STYLE_OF_LABEL   = {"Best seed":             {"color": "0.45",    "ls": (0, (5, 2)),   "lw": 2.0},
                    "van Daalen+20 (fit)":   {"color": "#E69F00", "ls": "-",           "lw": 2.0},
                    "PySR (constrained)":    {"color": "#56B4E9", "ls": "-",           "lw": 2.0},
                    "Random forest":         {"color": "0.25",    "ls": "--",          "lw": 1.6},
                    "van Daalen+20 (publ.)": {"color": "0.25",    "ls": ":",           "lw": 2.0}}
# Legend names, matching the comparison table of the paper. Each gives the number p of free coefficients of the form
# (PySR's two frozen constants not counted) and lists the coefficients the ladder marginalizes per box; the others sit
# at the fold prior mean. In the C_fit run rank 1 = T59 marginalizes A, the best constrained SR is C_c14 (p = 2, b_1
# marginalized) and the van Daalen+20 refit marginalizes a (the "marginalized" entries of money_plot_predictions.json).
DISPLAY_NAME     = {"Rank 1":              r"Agent loop ($p = 6$; $A$)",
                    "Best seed":           "Best seed form",
                    "van Daalen+20 (fit)": r"van Daalen+20 refit ($p = 5$; $a$)",
                    "PySR (constrained)":  r"Constrained SR ($p = 2$; $b_1$)"}
RANK_ONE_WIDTH   = 2.8                                  # line width of rank 1, points
HELD_OUT_SPREAD_COLOR = "#009E73"                       # green, so the band is not mistaken for van Daalen (orange)
HELD_OUT_SPREAD_ALPHA = 0.30                            # at 0.10 the band read as mint, not the palette green
SUITE_COLOR      = {"IllustrisTNG": "#2a78d6", "SIMBA": "#eb6834", "Astrid": "#1baf7a", "Swift-EAGLE": "#4a3aa7"}   # as Fig. 1
SPREAD_PERCENTILES = (16, 84)                           # spread of the held-out suite's LH boxes
NUMBER_OF_RANKS_SHOWN = 1                               # loop ranks drawn (only rank 1)
RANK_WIDTH       = 1.6                                  # line width of the other loop ranks, points

#####################################################################
# Settings: lower-panel units (see the docstring)
#####################################################################
LOWER_UNITS      = ("fractional", "fractional_symlog", "sigma_cv", "sigma_fv")   # lower-panel units, see the docstring
SIGMA_UNITS      = ("sigma_cv", "sigma_fv")                # lower-panel units in which the error is divided by a sigma
FV_SIGMA_FILE    = REPOSITORY_ROOT / "finite_volume_loss" / "sigma_k_hartlap.json"   # per-suite sqrt(diag C_fv,j / h)
ALL_SUITES       = ("IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE")
SIGMA_FV_LIMITS  = (-5.0, 5.0)                           # lower panel in units of sigma_fv
SIGMA_FV_TICKS   = [-4, -2, 0, 2, 4]
SYMLOG_LINEAR_PERCENT = 2.0                               # linear part of the symlog axis, per cent
ERROR_LIMITS     = {"sigma_cv":          (-3.7, 3.7),     # error in units of sigma_CV, as Pandey+23 Fig. 7
                    "sigma_fv":          SIGMA_FV_LIMITS,
                    "fractional":        (-23.0, 23.0),   # P_model / P_hydro - 1, per cent
                    "fractional_symlog": (-400.0, 400.0)}
ERROR_TICKS      = {"sigma_cv":          [-3, -2, -1, 0, 1, 2, 3],
                    "sigma_fv":          SIGMA_FV_TICKS,
                    "fractional":        [-20, -10, 0, 10, 20],
                    "fractional_symlog": [-100, -10, -1, 0, 1, 10, 100]}
ERROR_LABEL      = {"sigma_cv":          r"Error $[\sigma_\mathrm{CV}]$",
                    "sigma_fv":          r"$\Delta\mathcal{S}/\sigma_\mathrm{fv}$",
                    "fractional":        r"$P_\mathrm{model}/P_\mathrm{hydro} - 1\ [\%]$",
                    "fractional_symlog": r"$P_\mathrm{model}/P_\mathrm{hydro} - 1\ [\%]$"}
SURVEY_BAND_LABEL = r"LSST Y10 $\pm1\sigma$ ($\Delta\ln k = 1$), lower panel"   # error coherent over one e-fold in k
K_POINTS         = [0.35, 1.0, 5.0, 10.0]                 # h/Mpc, as Pandey+23 Fig. 7; the nearest bins are shown
STAGGER_DEX      = 0.04                                   # horizontal offset between models, dex in k
MARKER_OF_LABEL  = {"Rank 1": "o", "van Daalen+20 (fit)": "^", "PySR (constrained)": "D"}
# legend names of the zero-shot curves: the agent loop's form keeps its p = 6 coefficients, none
# marginalized; the random forest has no analytic coefficients, so the bracket does not apply
ZERO_SHOT_DISPLAY_NAME = {"Rank 1":             r"Agent loop, zero-shot ($p = 6$; none)",
                          "PySR (constrained)": r"Constrained SR, zero-shot ($p = 2$; none)"}
FOREST_DISPLAY_NAME    = "Random forest (not applicable)"
SUPPRESSION_LIMITS = (-0.46, 0.03)                       # Delta P / P_DMO range of the top panel
NUMBER_OF_FINE_K = 300                                   # points of the smoothed (display) curves
HIDDEN_LABELS    = ("Best seed",)                        # models present in the inputs but not drawn
# key of rank 1 (first entry of the models list); its band file gives the number of held-out boxes in the panel note
RANK_ONE_KEY     = json.loads((RUN_DIR / "out" / "money_plot_predictions.json").read_text())["models"][0]["key"]
BANDS_DIR        = RUN_DIR / "out" / "money_plot_bands"   # residuals of every held-out box (model_comparison_cfit.py)
BAND_PERCENTILES = (16, 50, 84)                           # lower edge, median, upper edge of the spread over boxes
K_LIMITS         = (0.30, 11.8)                           # h/Mpc
K_TICKS          = [0.5, 1, 2, 5, 10]                     # h/Mpc, labelled as plain numbers
SURVEY_TEXT_COLOR = "#8A6D00"                            # darker yellow, for the in-place label of the band
SPREAD_TEXT_COLOR = "#009E73"                            # Wong bluish green, as the LH spread band
SURVEY_BAND_COLOR = "#F0E442"                            # palette yellow, drawn at SURVEY_BAND_ALPHA

# colour palettes (fourth command-line argument, default "wong").
# Roles: agent loop, van Daalen+20, PySR, LH spread band, LSST band. Black and greys stay neutral in both.
PALETTES = {"wong": {"agent_loop": "#0072B2", "van_daalen": "#E69F00", "pysr": "#56B4E9",
                     "lh_spread": "#009E73", "survey_band": "#F0E442"},       # Wong (2011)
            "tol":  {"agent_loop": "#4477AA", "van_daalen": "#EE6677", "pysr": "#66CCEE",
                     "lh_spread": "#228833", "survey_band": "#CCBB44"}}       # Paul Tol "bright" (colour-blind safe)
SURVEY_BAND_ALPHA = 0.65                                 # opacity of the LSST band
DATA_BAND_GREY   = "0.86"                                 # opaque, so it does not mix with the suite band beneath


def paper_style():
    '''
    Set the matplotlib rcParams of the paper figures: serif LaTeX text (text.usetex, so a LaTeX installation is
    needed), large axis and tick labels (font points), inward ticks on all four sides, and SAVE_DPI.

    Returns
    -------
    None
    '''
    # lines and screen resolution
    mpl.rcParams['figure.dpi'] = 200
    mpl.rcParams['lines.linewidth'] = 1.5
    mpl.rcParams['lines.antialiased'] = True

    # text: serif fonts rendered by LaTeX
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = 'DejaVu Serif'
    mpl.rcParams['text.usetex'] = True

    # axes frame and axis labels
    mpl.rcParams['axes.linewidth'] = 1.0
    mpl.rcParams['axes.labelsize'] = 25
    mpl.rcParams['axes.labelpad'] = 9.0

    # ticks: inward, on all four sides, with minor ticks
    mpl.rcParams['xtick.top'] = True
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['xtick.major.size'] = 5
    mpl.rcParams['xtick.minor.size'] = 2.5
    mpl.rcParams['xtick.major.pad'] = 8
    mpl.rcParams['xtick.labelsize'] = 22
    mpl.rcParams['xtick.minor.visible'] = True
    mpl.rcParams['ytick.right'] = True
    mpl.rcParams['ytick.direction'] = 'in'
    mpl.rcParams['ytick.major.size'] = 5
    mpl.rcParams['ytick.minor.size'] = 2.5
    mpl.rcParams['ytick.major.pad'] = 8
    mpl.rcParams['ytick.labelsize'] = 22
    mpl.rcParams['ytick.minor.visible'] = True

    # saved files: cropped to the drawn content, at the paper resolution
    mpl.rcParams['savefig.bbox'] = 'tight'
    mpl.rcParams['savefig.pad_inches'] = 0.1
    mpl.rcParams['savefig.dpi'] = SAVE_DPI


def apply_palette(palette_name):
    '''
    Set the module colour constants (rank-1 colour, van Daalen+20, PySR, LH spread and its label, LSST band) to one
    palette of PALETTES, before anything is drawn. The constants are module globals (and mutable dicts/lists), so
    every later function sees the chosen palette.

    Parameters
    ----------

    palette_name    ::   str
                         a key of PALETTES


    Returns
    -------
    None
    '''
    # rebinding these three names needs "global"; the list and dict entries below are changed in place
    global HELD_OUT_SPREAD_COLOR, SPREAD_TEXT_COLOR, SURVEY_BAND_COLOR
    palette = PALETTES[palette_name]
    RANK_COLORS[0]                                 = palette["agent_loop"]
    STYLE_OF_LABEL["van Daalen+20 (fit)"]["color"] = palette["van_daalen"]
    STYLE_OF_LABEL["PySR (constrained)"]["color"]  = palette["pysr"]
    HELD_OUT_SPREAD_COLOR                          = palette["lh_spread"]
    SPREAD_TEXT_COLOR                              = palette["lh_spread"]
    SURVEY_BAND_COLOR                              = palette["survey_band"]


def line_style(model, rank_index):
    '''
    Colour, line style and width of one model: loop ranks take RANK_COLORS (rank 1 drawn thicker), every other model
    the style of its label in STYLE_OF_LABEL.

    Parameters
    ----------

    model           ::   dict
                         entry of the "models" list of money_plot_predictions.json ("key", "label", "adapted",
                         "marginalized", "logZ_cross")

    rank_index      ::   int or None
                         0 .. 4 for the top-5 loop forms (0 = rank 1), None for the comparison models


    Returns
    -------
    style           :   dict
                         matplotlib keyword arguments (color, ls, lw)
    '''
    if rank_index is None:
        return dict(STYLE_OF_LABEL[model["label"]])          # a copy, so callers may add keys
    width = RANK_ONE_WIDTH if rank_index == 0 else RANK_WIDTH
    return {"color": RANK_COLORS[rank_index], "ls": "-", "lw": width}


def cosmic_variance_sigma(suite):
    '''
    Scatter of S among the 27 CV boxes of one suite, at the 16 analysis bins: sigma_CV, the cosmic variance of S in one
    (25 Mpc/h)^3 CAMELS box. The CV boxes share cosmology and astrophysics and differ only in their initial
    conditions.

    Parameters
    ----------

    suite           ::   str
                         CAMELS suite


    Returns
    -------
    sigma_s         :   numpy.ndarray
                         1d array of shape (16,), standard deviation of S (ddof = 1)
    '''
    with h5py.File(CV_FILE) as data:
        native_k     = data["k_hmpc"][:]                                  # native k grid, h/Mpc
        cv_boxes     = data[f"{suite}/CV/delta"][:]                       # (27, native bins)
    # the native bin nearest each of the 16 analysis bins (config.K_GRID, h/Mpc)
    bin_index = [int(np.argmin(np.abs(native_k - k_value))) for k_value in config.K_GRID]
    sigma_s   = np.std(cv_boxes[:, bin_index], axis=0, ddof=1)        # sample standard deviation over the 27 boxes
    return sigma_s


def finite_volume_sigma(held_out_suite):
    '''
    sigma_fv of S for one held-out suite: sqrt(diag) of C_fv^(-j) / h, the mean finite-volume covariance of the three
    training suites over the Hartlap factor, as it enters C_fit = C_fv/h + C_survey. The Hartlap factor h < 1
    corrects the bias of the inverse of a covariance estimated from a finite number of boxes, so C_fv / h is slightly
    larger than C_fv.

    Parameters
    ----------

    held_out_suite  ::   str
                         CAMELS suite that is held out


    Returns
    -------
    sigma_fv        :   numpy.ndarray
                         1d array of shape (16,), standard deviation of S at CAMELS volume
    '''
    # the stored sigmas must sit on the same 16 k bins as the engine
    stored          = json.loads(FV_SIGMA_FILE.read_text())
    assert np.allclose(stored["k"], config.K_GRID, rtol=1e-6), "sigma file is on another k grid"
    training_suites = [suite for suite in ALL_SUITES if suite != held_out_suite]

    # average the variances (not the sigmas) of the three training suites, as the covariances are averaged in C_fit
    variances = []
    for suite in training_suites:
        sigma_with_hartlap = np.asarray(stored["per_suite"][suite])         # sqrt(diag C_fv,j / h), (16,)
        variances.append(sigma_with_hartlap ** 2)                           # diag C_fv,j / h, (16,)
    sigma_fv = np.sqrt(np.mean(variances, axis=0))
    return sigma_fv


def lower_panel_error(residuals, truths, lower_units, sigma_cv, sigma_fv):
    '''
    The lower-panel error of a set of boxes in the chosen units. The stored residual is fractional in P,
    P_model / P_hydro - 1 = Delta S / (1 + S_b), because P_model / P_hydro = (1 + S_model) / (1 + S_b); multiplying it
    by (1 + S_b) gives Delta S = S_model - S_b back.

    Parameters
    ----------

    residuals       ::   numpy.ndarray
                         array of shape (boxes, 16), P_model / P_hydro - 1

    truths          ::   numpy.ndarray
                         array of shape (boxes, 16), S of each box

    lower_units     ::   str
                         one of LOWER_UNITS

    sigma_cv        ::   numpy.ndarray
                         1d array of shape (16,), scatter of S among the held-out suite's CV boxes

    sigma_fv        ::   numpy.ndarray
                         1d array of shape (16,), finite-volume sigma of S of the training suites (with h)


    Returns
    -------
    error           :   numpy.ndarray
                         array of shape (boxes, 16): per cent, or Delta S in units of sigma_CV or sigma_fv
    '''
    delta_s = residuals * (1 + truths)                                       # S_model - S_b, (boxes, 16)
    # sigma arrays are (16,); [None, :] broadcasts them over the boxes
    if lower_units == "sigma_cv":
        return delta_s / sigma_cv[None, :]
    if lower_units == "sigma_fv":
        return delta_s / sigma_fv[None, :]
    return 100 * residuals                                                   # fractional units, in per cent


def cosmic_variance_mean(suite):
    '''
    Mean S over the 27 CV boxes of one suite, at the 16 analysis bins (used to turn sigma_CV of S into a fraction of
    P_hydro, sigma_CV / (1 + mean S)).

    Parameters
    ----------

    suite           ::   str
                         CAMELS suite


    Returns
    -------
    mean_s          :   numpy.ndarray
                         1d array of shape (16,)
    '''
    with h5py.File(CV_FILE) as data:
        native_k     = data["k_hmpc"][:]
        cv_boxes     = data[f"{suite}/CV/delta"][:]                       # (27, native bins)
    # the native bin nearest each of the 16 analysis bins, as in cosmic_variance_sigma
    bin_index = [int(np.argmin(np.abs(native_k - k_value))) for k_value in config.K_GRID]
    mean_s    = np.mean(cv_boxes[:, bin_index], axis=0)
    return mean_s


def survey_volume_ratio():
    '''
    Volume of one CAMELS box over the comoving volume of the LSST Y10 footprint out to SURVEY_Z_MAX (flat LCDM).

    The comoving distance is chi(z) = (c / H0) integral_0^z dz' / E(z'), E(z) = sqrt(Omega_m (1 + z)^3 + 1 - Omega_m),
    and the survey volume is the sky fraction times the volume of a sphere of radius chi(SURVEY_Z_MAX).

    Returns
    -------
    volume_ratio    :   float
                         V_box / V_survey
    '''
    redshifts         = np.linspace(0.0, SURVEY_Z_MAX, 2001)                               # integration grid
    inverse_hubble    = 1 / np.sqrt(SURVEY_OMEGA_MATTER * (1 + redshifts) ** 3 + 1 - SURVEY_OMEGA_MATTER)   # 1 / E(z)
    comoving_distance = HUBBLE_DISTANCE * np.trapezoid(inverse_hubble, redshifts)          # Mpc/h
    sky_fraction      = SURVEY_AREA_DEG2 / FULL_SKY_DEG2
    survey_volume     = sky_fraction * 4 * np.pi / 3 * comoving_distance ** 3               # (Mpc/h)^3
    box_volume        = CAMELS_BOX_SIDE ** 3                                                # (Mpc/h)^3
    volume_ratio      = box_volume / survey_volume
    return volume_ratio


def suite_spread(suite):
    '''
    16th and 84th percentiles of S over the LH (Latin-hypercube) boxes of one suite. Only the boxes the engine uses
    are included: those with a valid baryon deficit D (D_valid in artifacts/data, see core/data/observables.py).

    Parameters
    ----------

    suite           ::   str
                         CAMELS suite


    Returns
    -------
    lower, upper    :   numpy.ndarray
                         1d arrays of shape (16,)
    '''
    _, _, suppression = pk_data.lh_spectra(suite)                         # (boxes, 16)
    # nanpercentile ignores any missing bin values
    lower = np.nanpercentile(suppression, SPREAD_PERCENTILES[0], axis=0)
    upper = np.nanpercentile(suppression, SPREAD_PERCENTILES[1], axis=0)
    return lower, upper


def smooth_curve(k_values, values):
    '''
    Piecewise cubic Hermite (PCHIP) interpolation in log k, for display only: the curve passes through the 16 bin
    values, has no kinks between them, and does not overshoot where the data are monotone.

    Parameters
    ----------

    k_values        ::   numpy.ndarray
                         1d array of shape (16,), bin centres in h/Mpc

    values          ::   numpy.ndarray
                         1d array of shape (16,), the quantity at the bins


    Returns
    -------
    fine_k          :   numpy.ndarray
                         1d array of shape (NUMBER_OF_FINE_K,), h/Mpc

    fine_values     :   numpy.ndarray
                         1d array of shape (NUMBER_OF_FINE_K,)
    '''
    # an evenly spaced grid in log10 k between the first and last bin centres
    log_k       = np.log10(k_values)
    fine_log_k  = np.linspace(log_k[0], log_k[-1], NUMBER_OF_FINE_K)
    fine_values = PchipInterpolator(log_k, values)(fine_log_k)
    fine_k      = 10 ** fine_log_k
    return fine_k, fine_values


def label_curves_in_place(power_axis, ratio_axis, spread_label, lower_style, data_handle, lower_units):
    '''
    Label the data, the LH spread, the DMO curve and the survey band next to where they are drawn, in place of legend
    entries (the median layouts with the kP top panel; the text positions are data coordinates of that layout: k in
    h/Mpc and k P(k) in (Mpc/h)^2 on the top panel, per cent on the lower panel, so they need adjusting for any other
    layout).

    Parameters
    ----------

    power_axis          ::   matplotlib.axes.Axes
                             top panel, k P(k)

    ratio_axis          ::   matplotlib.axes.Axes
                             lower panel, P_model / P_hydro - 1 in per cent

    spread_label        ::   str
                             label of the held-out suite's LH spread

    lower_style         ::   str
                             one of MEDIAN_STYLES; "medians_points" also has the cosmic-variance band below

    data_handle         ::   tuple
                             (band, line) of the held-out box: its +-1 sigma cosmic-variance fill and its curve

    lower_units         ::   str
                             one of LOWER_UNITS; sigma_fv labels the grey +-1 sigma_fv band instead of the survey band


    Returns
    -------
    None
    '''
    # top panel: the DMO curve and the LH spread are labelled in their own colours
    power_axis.text(4.6, 98.0, "no feedback", fontsize=15, color="0.35", ha="left", va="bottom")
    power_axis.text(0.40, 64.0, spread_label, fontsize=15, color=SPREAD_TEXT_COLOR, ha="left")
    # the held-out box and its cosmic-variance band get a legend in the panel; the band is the scatter among the 27 CV
    # boxes of 25 Mpc/h side
    data_band, data_line = data_handle
    power_axis.legend([data_line, data_band],
                      ["Held-out box", r"$\pm1\sigma$ cosmic variance ($25\,h^{-1}\,\mathrm{Mpc}$ box)"],
                      loc="lower left", frameon=False, fontsize=15, handlelength=2.2)
    if lower_units == "sigma_fv":
        ratio_axis.text(0.36, -2.8, r"grey: $\pm1\sigma_\mathrm{fv}$, CAMELS finite-volume error (training suites)",
                        fontsize=13, color="0.35", ha="left")
        return
    # lower panel in per cent: label the yellow LSST Y10 tolerance band
    if lower_style == "medians_points":
        # just beneath the band at low k
        ratio_axis.text(0.36, -2.8, r"LSST Y10 $\pm1\sigma$ ($\Delta\ln k = 1$)", fontsize=15,
                        color=SURVEY_TEXT_COLOR, ha="left", va="top")
        if DRAW_SURVEY_CV_BAND:
            ratio_axis.text(0.36, -17.0, r"grey: $\pm1\sigma$ cosmic var., LSST Y10 volume ($<0.01\%$)",
                            fontsize=15, color="0.35", ha="left")
        return
    ratio_axis.text(1.45, -3.6, r"LSST Y10 $\pm1\sigma$ ($\Delta\ln k = 1$)", fontsize=15, color=SURVEY_TEXT_COLOR,
                    ha="left")


def draw_spread_band(axis, k_values, errors, color, line_style, zorder):
    '''
    The 16-84% band of one curve over the boxes: a light fill with thin edges in the curve's line style, smoothed like
    the curves.

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         the lower panel

    k_values        ::   numpy.ndarray
                         1d array of shape (16,), bin centres in h/Mpc

    errors          ::   numpy.ndarray
                         array of shape (boxes, 16), the error of every box in the lower-panel units
                         (lower_panel_error: per cent, or Delta S / sigma_fv)

    color           ::   str
                         colour of the curve

    line_style      ::   str or tuple
                         matplotlib line style of the curve

    zorder          ::   float
                         drawing order of the band


    Returns
    -------
    None
    '''
    # percentiles over the boxes in each k bin, then smoothed like the median curves
    lower, upper    = np.percentile(errors, SPREAD_PERCENTILES, axis=0)       # each (16,)
    fine_k, fine_lower = smooth_curve(k_values, lower)
    _, fine_upper      = smooth_curve(k_values, upper)
    # light fill, plus thin edges in the curve's line style so overlapping bands stay distinguishable
    axis.fill_between(fine_k, fine_lower, fine_upper, color=color, alpha=SPREAD_ALPHA, lw=0, zorder=zorder)
    axis.plot(fine_k, fine_lower, color=color, ls=line_style, lw=0.9, alpha=0.7, zorder=zorder)
    axis.plot(fine_k, fine_upper, color=color, ls=line_style, lw=0.9, alpha=0.7, zorder=zorder)


def draw_point_bars(axis, k_values, errors, point_bins, stagger_dex, color, marker, filled, zorder):
    '''
    Median and 16-84% bar over the boxes at the representative bins, staggered in k so the curves' bars do not overlap.

    Parameters
    ----------

    axis            ::   matplotlib.axes.Axes
                         the lower panel

    k_values        ::   numpy.ndarray
                         1d array of shape (16,), bin centres in h/Mpc

    errors          ::   numpy.ndarray
                         array of shape (boxes, 16), the error of every box in the lower-panel units
                         (lower_panel_error: per cent, or Delta S / sigma_fv)

    point_bins      ::   list
                         indices of the representative k bins (nearest to POINT_K_VALUES in main)

    stagger_dex     ::   float
                         horizontal offset of this curve, dex in k (k is multiplied by 10**stagger_dex)

    color           ::   str
                         colour of the curve

    marker          ::   str
                         matplotlib marker

    filled          ::   bool
                         filled marker (per-box MAP) or open marker (zero-shot)

    zorder          ::   float
                         drawing order of the curve; the points go above every curve at POINT_ZORDER + zorder / 10


    Returns
    -------
    None
    '''
    # 16th, 50th and 84th percentiles over the boxes at the chosen bins, and the shifted k of this curve's points
    lower, median, upper = np.percentile(errors[:, point_bins], BAND_PERCENTILES, axis=0)   # each (points,)
    k_shown    = k_values[point_bins] * 10 ** stagger_dex

    # the marker sits on the drawn (PCHIP-smoothed) median curve at its shifted k, and the bar moves with it, keeping
    # the 16-84% lengths of the bin (markers on their own curve)
    all_medians   = np.median(errors, axis=0)                                            # (16,)
    median_curve  = PchipInterpolator(np.log10(k_values), all_medians)
    marker_height = median_curve(np.log10(k_shown))                                     # (points,)
    face_color = color if filled else "white"
    # asymmetric bar: down by (median - lower), up by (upper - median), around the marker
    axis.errorbar(k_shown, marker_height, yerr=[median - lower, upper - median], fmt=marker, color=color,
                  markerfacecolor=face_color, markeredgewidth=1.2, ms=POINT_MARKER_SIZE, elinewidth=POINT_BAR_WIDTH,
                  capsize=1.5, zorder=POINT_ZORDER + zorder / 10)          # curve order kept among the points


def top_panel_quantity(fine_suppression, fine_reference, top_style):
    '''
    What the top (model) panel draws for a suppression curve: S itself, or reference_DMO (1 + S), where the reference is
    Delta^2_DMO, k P_DMO or P_DMO depending on the style.

    Parameters
    ----------

    fine_suppression ::   numpy.ndarray
                          1d array of shape (NUMBER_OF_FINE_K,), S on the fine k grid

    fine_reference   ::   numpy.ndarray
                          1d array of shape (NUMBER_OF_FINE_K,), the DMO curve of the style on the fine k grid

    top_style        ::   str
                          one of TOP_STYLES


    Returns
    -------
    values           :   numpy.ndarray
                          1d array of shape (NUMBER_OF_FINE_K,)
    '''
    if top_style in ("suppression", "three_panel"):
        return fine_suppression
    # P_hydro = P_DMO (1 + S), and likewise for Delta^2 and k P, which differ from P by a factor that depends on k only
    return fine_reference * (1 + fine_suppression)


def draw_zoom_insets(power_axis, inset_bands, inset_lines, fine_k):
    '''
    Two zoomed copies of the top panel, at the k ranges INSET_K_RANGES, with the zoom marked on the main panel. Every
    band and line of the top panel is drawn again in each inset; the inset's y range is fitted to the lines inside its
    k window.

    Parameters
    ----------

    power_axis      ::   matplotlib.axes.Axes
                         the top panel

    inset_bands     ::   list
                         (lower, upper, keyword arguments) of every band drawn in the top panel

    inset_lines     ::   list
                         (values, keyword arguments) of every line drawn in the top panel

    fine_k          ::   numpy.ndarray
                         1d array of shape (NUMBER_OF_FINE_K,), h/Mpc


    Returns
    -------
    None
    '''
    for (k_low, k_high), bounds in zip(INSET_K_RANGES, INSET_BOUNDS):
        inset_axis = power_axis.inset_axes(bounds)                       # bounds in axes fractions
        in_window  = (fine_k >= k_low) & (fine_k <= k_high)              # boolean mask on the fine k grid

        # redraw the bands and lines, collecting the line values inside the window for the y range
        window_values = []
        for lower, upper, keywords in inset_bands:
            inset_axis.fill_between(fine_k, lower, upper, **keywords)
        for values, keywords in inset_lines:
            inset_axis.plot(fine_k, values, **keywords)
            window_values.append(values[in_window])
        window_values = np.concatenate(window_values)

        # y range: the lines' extent in the window plus 15% padding on both sides; tick labels are hidden
        value_low  = np.min(window_values)
        value_high = np.max(window_values)
        padding    = 0.15 * (value_high - value_low)
        inset_axis.set_xscale(power_axis.get_xscale())
        inset_axis.set_yscale(power_axis.get_yscale())
        inset_axis.set_xlim(k_low, k_high)
        inset_axis.set_ylim(value_low - padding, value_high + padding)
        inset_axis.tick_params(labelsize=11, which="both", top=False, right=False)
        inset_axis.xaxis.set_major_formatter(FixedFormatter([]))
        inset_axis.xaxis.set_minor_formatter(NullFormatter())
        inset_axis.yaxis.set_major_formatter(FixedFormatter([]))
        inset_axis.yaxis.set_minor_formatter(NullFormatter())
        inset_axis.text(0.04, 0.88, rf"${k_low:g} < k < {k_high:g}$", transform=inset_axis.transAxes, fontsize=11)
        power_axis.indicate_inset_zoom(inset_axis, edgecolor="0.4")


def main():
    '''
    Draw the panels and save the figure as a numbered rendition (see the module docstring for the command-line
    arguments and the output files).

    Returns
    -------
    None
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    #####################################################################
    # Command-line choices (positional; any omitted argument takes its default) and plotting setup
    #####################################################################
    lower_style = sys.argv[1] if len(sys.argv) > 1 else "points"
    top_style   = sys.argv[2] if len(sys.argv) > 2 else "suppression"
    lower_units = sys.argv[3] if len(sys.argv) > 3 else "fractional"
    palette_name = sys.argv[4] if len(sys.argv) > 4 else "wong"
    assert palette_name in PALETTES, f"palette must be one of {tuple(PALETTES)}"
    apply_palette(palette_name)
    assert lower_units in LOWER_UNITS, f"lower-panel units must be one of {LOWER_UNITS}"
    assert top_style in TOP_STYLES, f"top-panel style must be one of {TOP_STYLES}"
    assert lower_style in LOWER_STYLES, f"lower-panel style must be one of {LOWER_STYLES}"
    plt.switch_backend("Agg")                     # files only, no window
    paper_style()

    #####################################################################
    # Inputs: the representative box and its power spectra, the two sigmas of S, the LH spread of its suite
    #####################################################################
    arrays  = np.load(PREDICTION_FILE)
    summary = json.loads(SUMMARY_FILE.read_text())
    k_values = arrays["k"]                                          # h/Mpc, (16,)
    truth    = arrays["truth"]                                      # S of the box, (16,)

    # the box is found among the LH boxes of its suite by its S (an exact match), which gives its P_DMO and P_hydro;
    # P_DMO is the reference of the P-like top panels
    p_dmo, p_hydro = dmo_power_of_boxes(summary["suite"], truth[None, :])
    p_dmo   = p_dmo[0]                                              # (Mpc/h)^3, (16,)
    p_hydro = p_hydro[0]

    sigma_s  = cosmic_variance_sigma(summary["suite"])                  # sigma_CV of S, (16,)
    sigma_fv = finite_volume_sigma(summary["suite"])                    # sigma_fv of S, training suites, (16,)

    spread_lower, spread_upper = suite_spread(summary["suite"])         # 16th and 84th percentiles of S, each (16,)

    # two stacked panels sharing the k axis with no gap (three for "three_panel", whose first panel is P(k))
    if top_style == "three_panel":
        figure, (pk_axis, power_axis, ratio_axis) = plt.subplots(3, 1, figsize=(9, 13), sharex=True,
                                                                 gridspec_kw={"height_ratios": [0.9, 1.3, 1],
                                                                              "hspace": 0.0})
    else:
        figure, (power_axis, ratio_axis) = plt.subplots(2, 1, figsize=(9, 10), sharex=True,
                                                        gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.0})

    #####################################################################
    # Smoothed curves and the DMO reference of the top panel
    #####################################################################
    fine_k, fine_spread_lower = smooth_curve(k_values, spread_lower)
    _, fine_spread_upper      = smooth_curve(k_values, spread_upper)
    _, fine_truth             = smooth_curve(k_values, truth)
    _, fine_sigma_s           = smooth_curve(k_values, sigma_s)
    _, fine_log_p_dmo         = smooth_curve(k_values, np.log10(p_dmo))           # interpolate in log, smoother
    fine_p_dmo                = 10 ** fine_log_p_dmo                              # (Mpc/h)^3

    # the DMO curve each top style multiplies by (1 + S); zeros for the styles that draw S itself
    reference_of_style = {"delta2":      fine_k ** 3 * fine_p_dmo / (2 * np.pi ** 2),   # Delta^2_DMO, dimensionless
                          "kp":          fine_k * fine_p_dmo,                           # k P_DMO, (Mpc/h)^2
                          "kp_insets":   fine_k * fine_p_dmo,
                          "pk_insets":   fine_p_dmo,
                          "suppression": np.zeros_like(fine_k),
                          "three_panel": np.zeros_like(fine_k)}
    fine_reference = reference_of_style[top_style]

    #####################################################################
    # Data: the suite's LH spread, the DMO curve, and the held-out box with its +-1 sigma cosmic-variance band.
    # In the P-like styles every S curve is drawn as the box's DMO reference times (1 + S), so the LH spread shows the
    # spread of S, not of P_DMO. Everything drawn here is also recorded in inset_bands / inset_lines for the insets.
    #####################################################################
    suite_color  = HELD_OUT_SPREAD_COLOR
    spread_style = {"color": suite_color, "alpha": HELD_OUT_SPREAD_ALPHA, "lw": 0, "zorder": 0}
    band_style   = {"color": DATA_BAND_GREY, "lw": 0, "zorder": 1.5}
    data_style   = {"color": "black", "lw": 1.4, "zorder": 5}
    dmo_style    = {"color": "0.45", "ls": "--", "lw": 1.4, "zorder": 1}
    inset_bands  = []
    inset_lines  = []

    spread_lower_top = top_panel_quantity(fine_spread_lower, fine_reference, top_style)
    spread_upper_top = top_panel_quantity(fine_spread_upper, fine_reference, top_style)
    spread_handle    = power_axis.fill_between(fine_k, spread_lower_top, spread_upper_top, **spread_style)
    inset_bands.append((spread_lower_top, spread_upper_top, spread_style))

    if top_style in ("suppression", "three_panel"):
        dmo_handle = power_axis.axhline(0, **dmo_style)                           # P_hydro = P_DMO
    else:
        dmo_handle, = power_axis.plot(fine_k, fine_reference, **dmo_style)
        inset_lines.append((fine_reference, dmo_style))

    # the box's S with its +-1 sigma_CV band
    data_lower_top = top_panel_quantity(fine_truth - fine_sigma_s, fine_reference, top_style)
    data_upper_top = top_panel_quantity(fine_truth + fine_sigma_s, fine_reference, top_style)
    data_top       = top_panel_quantity(fine_truth, fine_reference, top_style)
    data_band  = power_axis.fill_between(fine_k, data_lower_top, data_upper_top, **band_style)
    data_line, = power_axis.plot(fine_k, data_top, **data_style)
    inset_bands.append((data_lower_top, data_upper_top, band_style))
    inset_lines.append((data_top, data_style))
    data_handle = (data_band, data_line)

    if top_style == "three_panel":
        # P(k) for scale only: data, its cosmic-variance band, P_DMO and the suite spread; no models
        pk_axis.fill_between(fine_k, fine_p_dmo * (1 + fine_spread_lower), fine_p_dmo * (1 + fine_spread_upper),
                             **spread_style)
        pk_axis.fill_between(fine_k, fine_p_dmo * (1 + fine_truth - fine_sigma_s),
                             fine_p_dmo * (1 + fine_truth + fine_sigma_s), **band_style)
        pk_axis.plot(fine_k, fine_p_dmo * (1 + fine_truth), **data_style)
        pk_dmo_line, = pk_axis.plot(fine_k, fine_p_dmo, **dmo_style)
        pk_axis.set_yscale("log")
        pk_axis.set_ylabel(r"$P(k)\ [h^{-3}\,\mathrm{Mpc}^3]$")
        pk_axis.legend([data_handle, pk_dmo_line], [r"$P_\mathrm{hydro}$, held-out box", r"$P_\mathrm{DMO}$"],
                       loc="upper right", frameon=False, fontsize=15, handlelength=2.2)

    #####################################################################
    # Lower-panel reference band: +-1 in sigma units, otherwise the LSST Y10 tolerance in per cent
    #####################################################################
    if lower_units in SIGMA_UNITS:
        ratio_axis.axhspan(-1, 1, color=DATA_BAND_GREY, lw=0, zorder=0)        # +-1 sigma_CV or sigma_fv
    else:
        tolerance          = np.load(TOLERANCE_FILE)
        tolerance_k        = tolerance["k"]                                 # h/Mpc, fine grid of window centres
        tolerance_sigma    = tolerance["sigma_tol"]                         # fractional, binning-free
        # linear interpolation of log sigma in log k (a power law between the stored points)
        fine_log_sigma     = np.interp(np.log(fine_k), np.log(tolerance_k), np.log10(tolerance_sigma))
        fine_sigma_percent = 100 * 10 ** fine_log_sigma                     # per cent, on the display grid
        survey_band = ratio_axis.fill_between(fine_k, -fine_sigma_percent, fine_sigma_percent, color=SURVEY_BAND_COLOR,
                                              alpha=SURVEY_BAND_ALPHA, lw=0, zorder=0)
        if lower_style == "medians_points":
            # +-1 sigma cosmic variance of P_hydro / P_DMO, as a fraction of P_hydro: scatter of S among the CV boxes
            # over 1 + their mean S, scaled from one CAMELS box to the LSST Y10 volume (variance ~ 1 / volume)
            cv_mean_suppression = cosmic_variance_mean(summary["suite"])                 # (16,)
            volume_scaling      = np.sqrt(survey_volume_ratio())                         # sqrt(V_box / V_survey)
            cv_percent          = 100 * volume_scaling * sigma_s / (1 + cv_mean_suppression)   # per cent, (16,)
            print(f"CV band at LSST volume: factor {volume_scaling:.2e}, max {cv_percent.max():.4f}%")
            _, fine_cv_percent  = smooth_curve(k_values, cv_percent)
            if DRAW_SURVEY_CV_BAND:
                ratio_axis.fill_between(fine_k, -fine_cv_percent, fine_cv_percent, color=CV_BAND_COLOR, lw=0,
                                        zorder=-0.5)
        if lower_style not in ("medians", "medians_points"):                                        # "medians" has a combined legend below
            ratio_axis.legend([survey_band], [SURVEY_BAND_LABEL], loc="upper left", frameon=False, fontsize=14,
                              handlelength=2.0)
    ratio_axis.axhline(0, color="black", lw=1.0, ls="--", zorder=1)              # zero error

    #####################################################################
    # Models: per-box MAP of every analytic form, rank 1 last (on top). The random forest and the published van Daalen+20
    # take no target data (zero-shot only), so they are not drawn.
    #####################################################################
    # "adapted" models have a per-box MAP prediction; loop forms carry labels "Rank <n>", mapped here to index n - 1
    models     = [model for model in summary["models"] if model["adapted"]]
    rank_order = {}
    for model in models:
        if model["label"].startswith("Rank "):
            rank_order[model["key"]] = int(model["label"].split()[1]) - 1

    # drop the hidden labels and the loop ranks beyond NUMBER_OF_RANKS_SHOWN (non-loop models count as rank index 0,
    # so they are always kept)
    shown_models = []
    for model in models:
        if model["label"] in HIDDEN_LABELS:
            continue
        if rank_order.get(model["key"], 0) < NUMBER_OF_RANKS_SHOWN:
            shown_models.append(model)

    # draw the comparison models first (rank index 99) and the loop ranks from the last to rank 1, so rank 1 is on top
    line_of_label = {}                                            # model label -> its top-panel line, for the legend
    zero_shot_color_of_label = {}                                 # colour of each drawn zero-shot curve, for the legend
    drawing_order = sorted(shown_models, key=lambda model: -rank_order.get(model["key"], 99))
    # k bins and horizontal offsets of the error-bar points: "points" staggers the shown models symmetrically around
    # each bin; "medians_points" staggers every curve with points (MAP curves, zero-shot curves if any, the forest)
    point_bins      = [int(np.argmin(np.abs(k_values - k_point))) for k_point in K_POINTS]
    number_of_shown = len(drawing_order)
    stagger_dex     = (np.arange(number_of_shown) - (number_of_shown - 1) / 2) * STAGGER_DEX    # (models,)
    number_of_zero_shot_points = len(ZERO_SHOT_LABELS) if ZERO_SHOT_POINTS else 0
    number_of_point_curves = number_of_shown + number_of_zero_shot_points + 1      # MAP curves, zero-shot, forest
    point_stagger   = (np.arange(number_of_point_curves) - (number_of_point_curves - 1) / 2) * POINT_STAGGER_DEX
    point_curve_index = 0                                         # next free offset in point_stagger
    if lower_style == "medians_points":
        point_bins = [int(np.argmin(np.abs(k_values - k_point))) for k_point in POINT_K_VALUES]
    for model in drawing_order:
        rank_index     = rank_order.get(model["key"])
        style          = line_style(model, rank_index)
        map_prediction = arrays[f"model_map__{model['key']}"]          # S at the per-box MAP of the shown box, (16,)
        zorder         = 4 if rank_index == 0 else 3
        # top panel: the model's S (or reference (1 + S)) for the representative box
        _, fine_prediction = smooth_curve(k_values, map_prediction)
        prediction_top = top_panel_quantity(fine_prediction, fine_reference, top_style)
        line, = power_axis.plot(fine_k, prediction_top, zorder=zorder, **style)
        inset_lines.append((prediction_top, dict(style, zorder=zorder)))

        # lower panel: the error of every complete held-out box of the suite, in the chosen units
        band_file     = np.load(BANDS_DIR / f"{model['key']}.npz")
        all_residuals = band_file["residual"]                                   # P_model / P_hydro - 1, (boxes, 16)
        all_truths    = band_file["truth"]                                      # S of each box, (boxes, 16)
        lower_error   = lower_panel_error(all_residuals, all_truths, lower_units, sigma_s, sigma_fv)   # (boxes, 16)

        # "points": median and 16-84% bar at the four K_POINTS bins, models side by side
        if lower_style == "points":
            lower, median, upper = np.percentile(lower_error[:, point_bins], BAND_PERCENTILES, axis=0)   # each (4,)
            model_index = len(line_of_label)
            k_shown     = k_values[point_bins] * 10 ** stagger_dex[model_index]           # staggered for clarity
            ratio_axis.errorbar(k_shown, median, yerr=[median - lower, upper - median],
                                fmt=MARKER_OF_LABEL[model["label"]], color=style["color"], ms=9, elinewidth=2.2,
                                capsize=0, zorder=zorder)

        # "bands": smoothed median line with a 16-84% band at all 16 bins
        if lower_style == "bands":
            lower, median, upper = np.percentile(lower_error, BAND_PERCENTILES, axis=0)    # each (16,)
            _, fine_lower  = smooth_curve(k_values, lower)
            _, fine_median = smooth_curve(k_values, median)
            _, fine_upper  = smooth_curve(k_values, upper)
            edge_style = {"color": style["color"], "lw": 1.0, "ls": "-", "alpha": 0.8, "zorder": zorder}
            ratio_axis.fill_between(fine_k, fine_lower, fine_upper, color=style["color"], alpha=BAND_ALPHA, lw=0,
                                    zorder=zorder - 1)
            ratio_axis.plot(fine_k, fine_lower, **edge_style)
            ratio_axis.plot(fine_k, fine_upper, **edge_style)
            ratio_axis.plot(fine_k, fine_median, zorder=zorder + 0.5, **style)

        # "one_box": the error of the representative box only (sigma_CV or sigma_fv units, otherwise per cent)
        if lower_style == "one_box":
            if lower_units == "sigma_cv":
                box_error = (map_prediction - truth) / sigma_s                  # (S_model - S_b) / sigma_CV, (16,)
            elif lower_units == "sigma_fv":
                box_error = (map_prediction - truth) / sigma_fv                 # (S_model - S_b) / sigma_fv, (16,)
            else:
                box_error = 100 * (map_prediction - truth) / (1 + truth)        # P_model / P_hydro - 1, per cent, (16,)
            _, fine_box_error = smooth_curve(k_values, box_error)
            ratio_axis.plot(fine_k, fine_box_error, zorder=zorder, **style)

        # median styles: median over the boxes of the per-box MAP error (solid) and, for ZERO_SHOT_LABELS, of the
        # zero-shot error at the fold prior mean (dashed)
        if lower_style in MEDIAN_STYLES:
            assert lower_units != "sigma_cv", "medians are drawn in per cent or in sigma_fv only"
            zero_shot_error = lower_panel_error(band_file["residual_zero_shot"], all_truths, lower_units,
                                                sigma_s, sigma_fv)                  # (boxes, 16)
            map_median       = np.median(lower_error, axis=0)                       # (16,)
            zero_shot_median = np.median(zero_shot_error, axis=0)                   # (16,)
            _, fine_map_median       = smooth_curve(k_values, map_median)
            _, fine_zero_shot_median = smooth_curve(k_values, zero_shot_median)
            ratio_axis.plot(fine_k, fine_map_median, zorder=zorder, **style)
            show_zero_shot = model["label"] in ZERO_SHOT_LABELS
            if show_zero_shot:
                zero_shot_color_of_label[model["label"]] = style["color"]
                ratio_axis.plot(fine_k, fine_zero_shot_median, color=style["color"], zorder=zorder, **ZERO_SHOT_STYLE)

            # "medians_points": error-bar points on the MAP curve (and on the zero-shot curve if ZERO_SHOT_POINTS),
            # each curve taking the next offset of point_stagger
            if lower_style == "medians_points":
                draw_point_bars(ratio_axis, k_values, lower_error, point_bins, point_stagger[point_curve_index],
                                style["color"], MARKER_OF_LABEL[model["label"]], True, zorder)
                point_curve_index += 1
                if show_zero_shot and ZERO_SHOT_POINTS:
                    draw_point_bars(ratio_axis, k_values, zero_shot_error, point_bins,
                                    point_stagger[point_curve_index], style["color"],
                                    ZERO_SHOT_MARKER_OF_LABEL[model["label"]], False, zorder)
                    point_curve_index += 1

            # "median_bands": 16-84% band around each median, beneath the curves
            if lower_style == "median_bands":
                draw_spread_band(ratio_axis, k_values, lower_error, style["color"], "-", zorder - 1)
                if show_zero_shot:
                    draw_spread_band(ratio_axis, k_values, zero_shot_error, style["color"], ZERO_SHOT_STYLE["ls"],
                                     zorder - 1)

            # a zero-shot median that leaves the panel gets a note at the k where it first leaves (on the smoothed
            # curve), giving its largest-magnitude bin value and that bin's k (h/Mpc)
            limits_of_style       = {"medians": MEDIANS_LIMITS, "median_bands": MEDIAN_BANDS_LIMITS,
                                     "medians_points": MEDIANS_POINTS_LIMITS}
            error_low, error_high = limits_of_style[lower_style]
            if lower_units == "sigma_fv":
                error_low, error_high = SIGMA_FV_LIMITS
            outside = (fine_zero_shot_median < error_low) | (fine_zero_shot_median > error_high)
            if show_zero_shot and np.any(outside):
                exit_index   = int(np.argmax(outside))                      # first True of the boolean mask
                exit_k       = fine_k[exit_index]
                extreme      = zero_shot_median[np.argmax(np.abs(zero_shot_median))]
                extreme_k    = k_values[np.argmax(np.abs(zero_shot_median))]
                note_height  = error_low if extreme < 0 else error_high     # at the panel edge it leaves through
                note_text    = rf"to ${extreme:.0f}\%$ at $k = {extreme_k:.0f}$"
                if lower_units == "sigma_fv":
                    note_text = rf"to ${extreme:.0f}\sigma$ at $k = {extreme_k:.2f}$"
                ratio_axis.annotate(note_text, xy=(exit_k, note_height),
                                    xytext=(exit_k * 1.08, 0.82 * note_height), color=style["color"], fontsize=13,
                                    va="center")
        line_of_label[model["label"]] = line

    #####################################################################
    # Random forest (trained on the other three suites): zero-shot only, lower panel of the median styles only
    #####################################################################
    if lower_style in MEDIAN_STYLES:
        forest_file   = np.load(BANDS_DIR / f"{FOREST_KEY}.npz", allow_pickle=True)   # residual_zero_shot, truth
        forest_error  = lower_panel_error(forest_file["residual_zero_shot"], forest_file["truth"], lower_units,
                                          sigma_s, sigma_fv)                                  # (boxes, 16)
        forest_median = np.median(forest_error, axis=0)                                       # (16,)
        _, fine_forest_median = smooth_curve(k_values, forest_median)
        forest_line, = ratio_axis.plot(fine_k, fine_forest_median, zorder=2.5, **FOREST_STYLE)
        if lower_style == "median_bands":
            draw_spread_band(ratio_axis, k_values, forest_error, FOREST_STYLE["color"], FOREST_STYLE["ls"], 1.5)

        if lower_style == "medians_points":
            # the forest takes the last offset of point_stagger
            draw_point_bars(ratio_axis, k_values, forest_error, point_bins, point_stagger[point_curve_index],
                            FOREST_STYLE["color"], FOREST_MARKER, True, 2.5)

        # legend entries of the zero-shot curves and the forest: empty proxy lines carrying the curve's style, added
        # to the figure legend below (lower_handles, lower_names)
        zero_shot_handles = []
        zero_shot_names   = []
        for label in ZERO_SHOT_LABELS:
            if label not in zero_shot_color_of_label:
                continue
            zero_shot_proxy, = ratio_axis.plot([], [], color=zero_shot_color_of_label[label], **ZERO_SHOT_STYLE)
            if lower_style == "medians_points" and ZERO_SHOT_POINTS:   # legend lines carry the curve's marker
                zero_shot_proxy.set_marker(ZERO_SHOT_MARKER_OF_LABEL[label])
                zero_shot_proxy.set_markerfacecolor("white")
                zero_shot_proxy.set_markersize(8)
                zero_shot_proxy.set_markeredgewidth(1.6)
            zero_shot_handles.append(zero_shot_proxy)
            zero_shot_names.append(ZERO_SHOT_DISPLAY_NAME[label])
        forest_proxy = forest_line
        if lower_style == "medians_points":
            forest_proxy, = ratio_axis.plot([], [], marker=FOREST_MARKER, ms=8, **FOREST_STYLE)
        lower_handles = zero_shot_handles + [forest_proxy]
        lower_names   = zero_shot_names + [FOREST_DISPLAY_NAME]

    #####################################################################
    # Axes: log k, top-panel and lower-panel ranges, ticks and labels
    #####################################################################
    power_axis.set_xscale("log")
    power_axis.set_xlim(*K_LIMITS)
    if top_style in ("suppression", "three_panel"):
        power_axis.set_ylim(*SUPPRESSION_LIMITS)
        power_axis.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0])
        power_axis.set_ylabel(r"$P_\mathrm{hydro}/P_\mathrm{DMO} - 1$")
    else:
        power_axis.set_yscale(TOP_Y_SCALE[top_style])
        power_axis.set_ylabel(TOP_Y_LABEL[top_style])
    ratio_axis.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ratio_axis.set_ylabel(ERROR_LABEL[lower_units])
    if lower_units == "fractional_symlog":
        ratio_axis.set_yscale("symlog", linthresh=SYMLOG_LINEAR_PERCENT)
    # default range of the units, then the range of the median styles where they set their own; those ranges are in
    # per cent, so in sigma_fv units the default range (SIGMA_FV_LIMITS) stays
    ratio_axis.set_ylim(*ERROR_LIMITS[lower_units])
    ratio_axis.set_yticks(ERROR_TICKS[lower_units])
    if lower_style == "medians" and lower_units != "sigma_fv":
        ratio_axis.set_yticks(MEDIANS_TICKS)
        ratio_axis.set_ylim(*MEDIANS_LIMITS)                         # after the ticks, which would widen the range
    if lower_style == "median_bands" and lower_units != "sigma_fv":
        ratio_axis.set_yticks(MEDIAN_BANDS_TICKS)
        ratio_axis.set_ylim(*MEDIAN_BANDS_LIMITS)
    if lower_style == "medians_points" and lower_units != "sigma_fv":
        ratio_axis.set_yticks(MEDIANS_POINTS_TICKS)
        ratio_axis.set_ylim(*MEDIANS_POINTS_LIMITS)
    if lower_units == "fractional_symlog":
        # plain numbers at the fixed ticks instead of matplotlib's powers of ten
        ratio_axis.yaxis.set_major_formatter(FixedFormatter([f"${tick:g}$" for tick in ERROR_TICKS[lower_units]]))
        ratio_axis.yaxis.set_minor_formatter(NullFormatter())
    # a note in the lower panel saying which boxes it summarizes (the number of complete held-out boxes of the suite)
    number_of_band_boxes = len(np.load(BANDS_DIR / f"{RANK_ONE_KEY}.npz")["residual"])
    lower_panel_note = rf"all {number_of_band_boxes} {SUITE_TEX[summary['suite']]} boxes: median, 16--84\%"
    if lower_style == "one_box":
        lower_panel_note = "box of the top panel"
    if lower_style == "medians":
        lower_panel_note = rf"median over all {number_of_band_boxes} {SUITE_TEX[summary['suite']]} boxes"
    if lower_style == "median_bands":
        lower_panel_note = rf"all {number_of_band_boxes} {SUITE_TEX[summary['suite']]} boxes: median, 16--84\%"
    if lower_style == "medians_points":
        lower_panel_note = (rf"all {number_of_band_boxes} {SUITE_TEX[summary['suite']]} boxes: "
                            r"median (lines), 16--84\% (bars)")
    ratio_axis.text(0.03, 0.06, lower_panel_note, transform=ratio_axis.transAxes, fontsize=15)
    # k ticks as plain numbers (1, 2, 5, ...) rather than powers of ten
    ratio_axis.xaxis.set_major_locator(FixedLocator(K_TICKS))
    ratio_axis.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in K_TICKS]))
    ratio_axis.xaxis.set_minor_formatter(NullFormatter())

    #####################################################################
    # Legends: inside the top panel for the suppression layouts. For the P-like layouts, whose panel is filled by the
    # curves (and insets), a figure legend: below (or right of) the panels for the median styles, above otherwise
    #####################################################################
    data_label   = r"Held-out box, $\pm1\sigma$ cosmic var."
    spread_label = rf"{SUITE_TEX[summary['suite']]} LH, {SPREAD_PERCENTILES[0]}--{SPREAD_PERCENTILES[1]}\%"
    # legend order: loop ranks, then van Daalen+20, then constrained PySR
    model_labels = sorted([label for label in line_of_label if label.startswith("Rank")])
    model_labels += [label for label in ("van Daalen+20 (fit)", "PySR (constrained)") if label in line_of_label]
    model_handles = [line_of_label[label] for label in model_labels]
    if lower_style == "medians_points":                           # legend lines carry the curve's marker
        marked_handles = []
        for label, handle in zip(model_labels, model_handles):
            proxy, = ratio_axis.plot([], [], color=handle.get_color(), ls=handle.get_linestyle(),
                                     lw=handle.get_linewidth(), marker=MARKER_OF_LABEL[label], ms=8)
            marked_handles.append(proxy)
        model_handles = marked_handles
    model_names   = [DISPLAY_NAME.get(label, label) for label in model_labels]
    model_title   = rf"{SUITE_TEX[summary['suite']]} (held out), per-box MAP"

    if top_style in ("suppression", "three_panel"):
        data_legend = power_axis.legend([data_handle, spread_handle, dmo_handle],
                                        [data_label, spread_label, DMO_LABEL[top_style]],
                                        loc="lower left", frameon=False, fontsize=15, handlelength=2.2)
        power_axis.add_artist(data_legend)                           # keep it when the model legend is added
        power_axis.legend(model_handles, model_names, loc="lower right", frameon=False, fontsize=15, handlelength=2.6,
                          title=model_title, title_fontsize=15, alignment="left")
    else:
        all_handles = [data_handle, spread_handle, dmo_handle] + model_handles
        all_names   = [data_label, spread_label, DMO_LABEL[top_style]] + model_names
        if lower_style in MEDIAN_STYLES:
            # one-column legend: the per-box MAP models (solid; p and the marginalized coefficients in brackets),
            # then the zero-shot curves and the random forest. The data, the LH spread, the DMO curve and the survey
            # band are labelled in place instead. SINGLE_COLUMN puts the legend below the panels, otherwise to their
            # right.
            all_handles = model_handles + lower_handles
            all_names   = model_names + lower_names
            model_title = rf"{SUITE_TEX[summary['suite']]} held out" + "\n" + r"($p$ coefficients; marginalized ones)"
            label_curves_in_place(power_axis, ratio_axis, spread_label, lower_style, data_handle, lower_units)
            if SINGLE_COLUMN:
                figure.legend(all_handles, all_names, loc="upper center", bbox_to_anchor=(0.52, 0.03), ncol=1,
                              frameon=False, fontsize=SINGLE_COLUMN_LEGEND_FONT, handlelength=2.4, title=model_title,
                              title_fontsize=SINGLE_COLUMN_LEGEND_FONT, alignment="left", labelspacing=0.5)
            else:
                figure.legend(all_handles, all_names, loc="center left", bbox_to_anchor=(0.92, 0.5), ncol=1,
                              frameon=False, fontsize=15, handlelength=2.4, title=model_title, title_fontsize=15,
                              alignment="left", labelspacing=0.7)
        else:
            figure.legend(all_handles, all_names, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=2, frameon=False,
                          fontsize=15, handlelength=2.4, title=model_title, title_fontsize=15)

    if top_style in ("kp_insets", "pk_insets"):
        draw_zoom_insets(power_axis, inset_bands, inset_lines, fine_k)

    #####################################################################
    # Save: rendition number NN (the latest, or the next one with NEW_RENDITION) and a tag naming the chosen styles
    #####################################################################
    RENDITION_DIR.mkdir(parents=True, exist_ok=True)
    existing_numbers = []
    for png_file in RENDITION_DIR.glob("money_plot_v*.png"):
        number_text = png_file.stem[len("money_plot_v"):].split("_")[0]            # money_plot_v07_bands -> "07"
        existing_numbers.append(int(number_text))
    rendition_number = max(existing_numbers, default=0)
    if NEW_RENDITION or rendition_number == 0:
        rendition_number += 1
    # e.g. "kp_medians_points_fractional_survey" for the paper layout
    style_tag        = lower_style if top_style == "suppression" else f"{top_style}_{lower_style}"
    if lower_units not in SIGMA_UNITS:
        style_tag = f"{style_tag}_{lower_units}_survey"
    if lower_units == "sigma_fv":
        style_tag = f"{style_tag}_sigma_fv"
    if palette_name != "wong":
        style_tag = f"{style_tag}_{palette_name}"
    output_file      = RENDITION_DIR / f"money_plot_v{rendition_number:02d}_{style_tag}"
    if WRITE_PDF:
        with mpl.rc_context(PGF_SETTINGS):
            figure.savefig(f"{output_file}.pdf", backend="pgf")   # pdflatex keeps the minus signs
    figure.savefig(f"{output_file}.png")
    shutil.copy(Path(__file__), f"{output_file}.py")              # the script that drew this rendition
    plt.close(figure)
    print(output_file)


if __name__ == "__main__":
    main()
