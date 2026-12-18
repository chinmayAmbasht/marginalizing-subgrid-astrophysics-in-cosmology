"""PRX Fig. 1(a): the CAMELS CV suppression S(k) of figure_style/fig1_oldstyle.py, plus the observational points of
Pandey et al. 2023 (arXiv:2301.02186, Fig. 10): the DESxACT measurement (black diamonds) and the DESIxS4 forecast (blue
stars), both from their random forest applied to Y_500c / Y^SS.

What is drawn: for each of the four suites, the median and the 16-84 % band of S(k) = P_hydro/P_DMO - 1 over its 27
CV boxes (fiducial astrophysics and cosmology, different initial conditions), up to k = config.KMAX = 10 h/Mpc.
With SHOW_DESXACT = False (the setting of the paper figure) only the forecast points are drawn, labelled
DESIxASO (FORECAST_LABEL); set it to True to add the DESxACT measurement.

The points were read off the vector paths of 2301.02186v1.pdf (page 13), calibrated with the axis ticks (k = 0.4 ... 5 and
Delta P / P_DMO = -0.40, -0.35, 0.00; every tick recovered to 3 decimals). The DESxACT error bars are asymmetric. The DESIxS4
bars are centred on their star; as in 2301.02186, they are drawn at 1.03 k so they do not hide the black bars.

The earlier workshop paper uses figure_style/out/pk_suppression_cv.pdf (without the observational points); this
panel is a separate file for the PRX paper.

Input:  artifacts/data/pk_suppression_z000_allk.h5 (k_hmpc, and <suite>/CV/delta = S per CV box and k)
Output: paper_outputs/Figures/pk_suppression_cv_obs.{pdf,png}
Run (from the repository root):  python ctol/figs/fig_pk_suppression_obs.py [original|wong|ibm|tol] [paper]
A second argument paper writes the chosen palette as PDF + PNG to the PRX Figures/ file the paper includes.
The optional palette argument defaults to original (the fig1_oldstyle COL colours), which also writes the PRX
Figures/ file. Any other palette (wong = Wong 2011, ibm, tol) without paper writes a numbered PNG rendition, with a
copy of this script, to ctol/figs/fig1/; the PRX Figures/ folder is then left alone.
"""
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

# the repository root goes on sys.path before the project imports below
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

import figure_style.fig1_oldstyle as fig1_oldstyle
import core.common.config as config
import core.data.camels_inputs as camels_inputs

#####################################################################
# Settings
#####################################################################
DATA_FILE      = REPOSITORY_ROOT / "artifacts" / "data" / "pk_suppression_z000_allk.h5"
OUTPUT_DIR     = REPOSITORY_ROOT / "paper_outputs" / "Figures"
OUTPUT_NAME    = "pk_suppression_cv_obs"
K_MIN_PLOT     = 0.35            # h/Mpc, so the first DESxACT point (k = 0.38) is inside the panel
K_MAX_PLOT     = 10.05           # h/Mpc, as fig1_oldstyle
FORECAST_SHIFT = 1.03            # DESIxS4 points drawn at 1.03 k, as in 2301.02186 Fig. 10 (used only with SHOW_DESXACT)
SHOW_DESXACT   = False           # False: forecast points only (the paper figure)
FORECAST_LABEL = r"DESI$\times$ASO; forecast"   # DESIxS4 -> DESIxASO (Advanced Simons Observatory)
Y_LIMITS       = (-0.44, 0.02)   # room below the data for the two one-row legends
# PDF through pdflatex: matplotlib's usetex Type-1 subsetting drops the cmsy10 minus sign (code 0) from the PDF
# type1cm: scalable Computer Modern, as matplotlib's usetex loads, so odd sizes (10.5, 11 pt) are not rounded up
PGF_SETTINGS   = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                  "pgf.preamble": r"\usepackage{type1cm}\usepackage{amsmath}"}
RENDITION_DIR  = Path(__file__).resolve().parent / "fig1"   # numbered PRX Fig. 1 renditions

# suite colours and DESIxS4-star colour of each palette; wong = the money-plot palette (Wong 2011), SIMBA green
# as the SIMBA band of the money plot, the forecast stars in Wong reddish purple so they are not read as IllustrisTNG
# band_alpha is the opacity of the 16-84 % bands; band_alpha_of_suite overrides it for single suites
PALETTES = {
    "original": {"suites": fig1_oldstyle.COL, "forecast": "blue", "band_alpha": 0.2},
    "wong":     {"suites": {"IllustrisTNG": "#0072b2", "SIMBA": "#009e73", "Astrid": "#e69f00",
                            "Swift-EAGLE": "#f0e442"},           # Wong yellow
                 "forecast": "#cc79a7", "band_alpha": 0.2,   # forecast: Wong reddish purple
                 "band_alpha_of_suite": {"Swift-EAGLE": 0.4}},   # pale yellow band needs more opacity
    # IBM Design colour-blind-safe palette: blue, gold, purple; forecast stars in IBM
    # magenta
    # SIMBA keeps its fig1_oldstyle orange; bands a little more opaque
    "ibm":      {"suites": {"IllustrisTNG": "#648fff", "SIMBA": fig1_oldstyle.COL["SIMBA"], "Astrid": "#785ef0",
                            "Swift-EAGLE": "#ffb000"},           # gold next to TNG blue, the curves overlap
                 "forecast": "#dc267f", "band_alpha": 0.3},
    # Paul Tol "bright", laid out as the ibm version: SIMBA green as in the Tol money plot,
    # Swift-EAGLE yellow next to TNG blue (the curves overlap), forecast stars Tol red/pink
    "tol":      {"suites": {"IllustrisTNG": "#4477aa", "SIMBA": "#228833", "Astrid": "#aa3377",
                            "Swift-EAGLE": "#ccbb44"},
                 "forecast": "#ee6677", "band_alpha": 0.3},
}

#####################################################################
# From Pandey et al. 2023 (arXiv:2301.02186), Fig. 10
#####################################################################
K_OBS_PANDEY23     = np.array([0.38, 0.60, 1.00, 2.00, 5.00])          # h/Mpc
DESXACT_PANDEY23   = np.array([-0.0467, -0.1032, -0.1661, -0.2086, -0.2591])   # Delta P / P_DMO, data
DESXACT_LOW         = np.array([-0.0705, -0.1572, -0.2478, -0.3020, -0.3498])   # lower end of the error bar
DESXACT_HIGH        = np.array([-0.0058, -0.0153, -0.0330, -0.0648, -0.1458])   # upper end of the error bar
DESIXS4_PANDEY23   = np.array([-0.0316, -0.0598, -0.0958, -0.1471, -0.2173])   # Delta P / P_DMO, forecast
DESIXS4_HALF_WIDTH  = np.array([0.0005, 0.0012, 0.0028, 0.0083, 0.0316])        # half length of the error bar


def next_rendition_path(stem):
    '''
    Path (without suffix) of the next numbered rendition in RENDITION_DIR.

    Parameters
    ----------
    stem          ::   str
                       name after the version tag, e.g. "fig1a_wong"

    Returns
    -------
    output_path   ::   pathlib.Path
                       RENDITION_DIR / f"v{NN}_{stem}", NN one above the highest existing number for this stem
    '''
    RENDITION_DIR.mkdir(parents=True, exist_ok=True)
    existing_numbers = []
    for png_file in RENDITION_DIR.glob(f"v*_{stem}.png"):
        number_text = png_file.stem[1:].split("_")[0]                    # v03_fig1a_wong -> "03"
        existing_numbers.append(int(number_text))
    rendition_number = max(existing_numbers, default=0) + 1
    return RENDITION_DIR / f"v{rendition_number:02d}_{stem}"


def main():
    '''
    Draw the CV medians and 16-84% bands of the four suites, then the DESxACT and DESIxS4 points.
    The palette and the paper switch come from the command line (see the module docstring).
    '''
    camels_inputs.require_files([DATA_FILE])      # stops with a message if ./reproduce.sh build has not been run
    # command-line options and figure setup (6.8 x 5.2 inches)
    palette_name = sys.argv[1] if len(sys.argv) > 1 else "original"
    palette      = PALETTES[palette_name]
    for_paper    = len(sys.argv) > 2 and sys.argv[2] == "paper"     # write to the PRX Figures/ file
    fig1_oldstyle.style()
    figure, axis = plt.subplots(figsize=(6.8, 5.2))

    # each suite: median and 16-84 % band over its 27 CV boxes, k <= KMAX (the 1e-9 guards against round-off)
    with h5py.File(DATA_FILE) as data:
        k_values  = data["k_hmpc"][:]                                    # h/Mpc
        in_range  = k_values <= config.KMAX + 1e-9
        for suite in config.SUITES:
            suppression = data[f"{suite}/CV/delta"][:]                          # (27 boxes, k)
            lower       = np.percentile(suppression, 16, axis=0)
            median      = np.percentile(suppression, 50, axis=0)
            upper       = np.percentile(suppression, 84, axis=0)
            color       = palette["suites"][suite]
            band_alpha  = palette.get("band_alpha_of_suite", {}).get(suite, palette["band_alpha"])   # per-suite override
            axis.fill_between(k_values[in_range], lower[in_range], upper[in_range], color=color,
                              alpha=band_alpha, lw=0)
            axis.plot(k_values[in_range], median[in_range], color=color, lw=2.2, label=suite)

    # observational points of Pandey et al. 2023: DESxACT data (optional) and the forecast
    forecast_k = K_OBS_PANDEY23                                          # h/Mpc
    if SHOW_DESXACT:
        # errorbar wants the distances below and above each point, row 0 below and row 1 above
        desxact_errors = np.vstack([DESXACT_PANDEY23 - DESXACT_LOW, DESXACT_HIGH - DESXACT_PANDEY23])   # (2, 5)
        axis.errorbar(K_OBS_PANDEY23, DESXACT_PANDEY23, yerr=desxact_errors, fmt="D", color="black", ms=6,
                      elinewidth=1.8, capsize=3, label=r"DES$\times$ACT; data")
        forecast_k = K_OBS_PANDEY23 * FORECAST_SHIFT                     # shifted so the stars do not hide the black bars
    axis.errorbar(forecast_k, DESIXS4_PANDEY23, yerr=DESIXS4_HALF_WIDTH, fmt="*", color=palette["forecast"],
                  ms=8, elinewidth=1.8, capsize=3, label=FORECAST_LABEL)

    # axes: S = 0 reference line, log k axis without minor-tick labels
    axis.axhline(0, color="0.5", lw=0.9, ls="--")
    axis.set_xscale("log")
    axis.set_xlim(K_MIN_PLOT, K_MAX_PLOT)
    axis.set_ylim(*Y_LIMITS)
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    axis.set_ylabel(r"$\mathcal{S}(k) = P_\mathrm{hydro}/P_\mathrm{DMO} - 1$")   # DMO as in Eq. 1 of the paper
    # two frameless one-row legends: simulations along the bottom, data just above them
    handles, labels = axis.get_legend_handles_labels()
    suite_count     = len(config.SUITES)                                 # the first handles are the suite medians
    simulation_legend = axis.legend(handles[:suite_count], labels[:suite_count], loc="lower left",
                                    ncol=suite_count, fontsize=11, frameon=False, handlelength=1.5,
                                    columnspacing=1.0, borderaxespad=0.3)
    axis.add_artist(simulation_legend)                                   # keep it when the second legend is drawn
    axis.legend(handles[suite_count:], labels[suite_count:], loc="lower left", bbox_to_anchor=(0.0, 0.065),
                ncol=2, fontsize=11, frameon=False, handlelength=1.5, columnspacing=1.0, borderaxespad=0.3)

    # where to write: the paper file for the original palette or with "paper", else the next numbered rendition
    if palette_name == "original" or for_paper:
        output_path = OUTPUT_DIR / OUTPUT_NAME
    else:
        output_path = next_rendition_path(f"fig1a_{palette_name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # the paper file gets a PDF (through pgf, which keeps the minus signs) at 500 dpi; renditions are PNG only
    if palette_name == "original" or for_paper:
        with mpl.rc_context(PGF_SETTINGS):
            figure.savefig(f"{output_path}.pdf", bbox_inches="tight", backend="pgf", dpi=500)
    figure.savefig(f"{output_path}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    if palette_name != "original" and not for_paper:
        shutil.copy(Path(__file__), f"{output_path}.py")              # the script that drew this rendition
    print(f"{output_path}.png")


if __name__ == "__main__":
    main()
