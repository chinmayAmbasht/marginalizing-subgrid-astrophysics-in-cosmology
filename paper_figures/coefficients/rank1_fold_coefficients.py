"""
Fold-mean coefficients of the rank-1 equation of the v4 per-box loop, and the radii they imply.

The analysis run (agentic_loop/analysis) did not save the fitted coefficients, so this script refits the
four leave-one-suite-out folds of rank 1 with the unchanged v4 engine (about a minute) and prints, for each fold,
the Stage-2 population mean of every coefficient in native units. From the means of k0 and k1 it computes the
radii that Sec. V A of the paper quotes, for a typical box and for the median box of each suite.

Rank 1 is trial T64 of the loop (submission file R22_A_combo_k0_Gret.json). Its equation, Eq. (rank1) of the paper,
written out term by term in paper_figures/toy_model/rank1_form.py, is

    S(k) = -D W_4(u) [A + 1.15 V_1(u)] + (E omega_b - C D^3 / omega_b^2) x^2 / (1 + x^6)^(1/3)
           - 0.72 D q^(1/2) V_1[(k / 5 h/Mpc)^4],
    u = k (D / f_b)^(1/2) / k0,   x = k (D / 0.05)^(3/4) / k1,   q = f_b / omega_b,

with S(k) = P_hydro / P_DMO - 1, f_b the mean baryon fraction of the halos of a box, omega_b = Omega_b / Omega_m
the cosmic baryon fraction and D = omega_b - f_b the baryon deficit of the halos. A, C, E are dimensionless linear
amplitudes; k0 and k1 are scales in h/Mpc.

Pipeline position
-----------------
Inputs  : agentic_loop/submissions/R22_A_combo_k0_Gret.json (the rank-1 equation) and the processed CAMELS data
          that the engine loads (artifacts/data/, pspace/data/).
Engine  : agentic_loop/v4_engine.py (Stage 1 fit per training suite, the polished Stage-2 fit of the population
          mean mu and between-suite covariance Sigma of each fold, C_fit = C_fv/h + V_bcemu). The engine writes
          its cache to $RANK1_CACHE_DIR (default: cache/ next to this file).
Output  : paper_figures/coefficients/rank1_fold_coefficients.json (also printed), the numbers of Sec. V A.

Run from the repository root:
    python3 paper_figures/coefficients/rank1_fold_coefficients.py
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
# The engine modules read PK_NS_DIR (their cache folder) and PK_FROZEN (the freeze file of registered candidates)
# when they are imported, so both must be set before `import v4_engine` below.
COEFFICIENTS_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT      = COEFFICIENTS_DIR.parents[1]                                 # the repository root
ENGINE_DIR       = REPOSITORY_ROOT / "agentic_loop"                                # holds v4_engine.py
RESULTS_DIR      = (REPOSITORY_ROOT / "agentic_loop")
SUBMISSION_FILE  = RESULTS_DIR / "submissions" / "R22_A_combo_k0_Gret.json"   # rank 1, as the loop submitted it
CACHE_DIR        = Path(os.environ.get("RANK1_CACHE_DIR", COEFFICIENTS_DIR / "cache"))
OUTPUT_FILE      = COEFFICIENTS_DIR / "rank1_fold_coefficients.json"

os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")               # engine cache folder
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")     # freeze file of this run, kept apart from the loop's
os.environ.setdefault("PK_NPAR", "4")                         # fit the four folds in parallel worker processes
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np                       # noqa: E402

import v4_engine                         # noqa: E402  installs the engine

# model_comparison_cfit: builds an engine Form from a submission JSON
comparison = v4_engine.comparison

#####################################################################
# Settings
#####################################################################
MODEL_KEY          = "T64"               # key of rank 1 in the loop records
TYPICAL_DEFICIT    = 0.05                # D of a typical box, as in Sec. V A
TYPICAL_RETENTION  = 0.69                # q = f_b / omega_b of a typical box, as in Sec. V A
DEFICIT_PIVOT      = 0.05                # D-tilde = D / 0.05 in the rank-1 form
RMS_RADIUS_FACTOR  = np.sqrt(6.0)        # <r^2> = 6 R^2 for the profile of Eq. (normalized_profile)


def fold_means(form, folds):
    '''
    Stage-2 population mean of every coefficient in each fold, in native units.

    The Stage-2 fit works in "coordinates": linear amplitudes are used as they are, and every nonlinear scale with
    log spacing (k0 and k1 here) is stored as log10 of its value. The fold mean mu is therefore converted back with
    the form's NLSpec.from_coord (10**mu for a log-spaced scale), so the native mean of a scale is a geometric mean.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the rank-1 form

    folds           ::   dict
                         held-out suite -> FoldFit


    Returns
    -------
    means_by_fold   :   dict
                         held-out suite -> {coefficient name -> native value}
    '''
    means_by_fold = {}
    for held_out_suite, fold in folds.items():
        native_means = {}

        # fold.coeff_order names the entries of the Stage-2 mean vector fold.s2.mu (linear amplitudes first)
        for name, coordinate_value in zip(fold.coeff_order, fold.s2.mu):
            if name in form.nl:
                # nonlinear scale: map the log10 coordinate back to h/Mpc
                native_means[name] = float(form.nl[name].from_coord(coordinate_value))
            else:
                # linear amplitude: the coordinate is the native value
                native_means[name] = float(coordinate_value)
        means_by_fold[held_out_suite] = native_means
    return means_by_fold


def fold_ranges(form, folds):
    '''
    The 16-84% range of every coefficient across boxes in each fold: Stage-2 mean +- one population standard
    deviation (sqrt of the diagonal of Sigma), mapped to native units.

    Sigma is the between-suite covariance of the fold, which is also the width of the fold prior on the
    coefficients of a held-out box. The +- one sigma interval is taken in the Stage-2 coordinate (log10 for k0 and
    k1) and then mapped, so for a scale the range is [10**(mu - sigma), 10**(mu + sigma)], not symmetric about the
    native mean.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the rank-1 form

    folds           ::   dict
                         held-out suite -> FoldFit


    Returns
    -------
    ranges_by_fold  :   dict
                         held-out suite -> {coefficient name -> [low, high] native values}
    '''
    ranges_by_fold = {}
    for held_out_suite, fold in folds.items():
        # marginal standard deviation of each coefficient under the fold prior, in Stage-2 coordinates
        standard_deviations = np.sqrt(np.diag(fold.s2.Sigma))
        native_ranges       = {}
        for name, mean, standard_deviation in zip(fold.coeff_order, fold.s2.mu, standard_deviations):
            # interval edges in the Stage-2 coordinate
            low_coordinate  = mean - standard_deviation
            high_coordinate = mean + standard_deviation

            # map both edges to native units (h/Mpc for scales, dimensionless for amplitudes)
            if name in form.nl:
                native_ranges[name] = [float(form.nl[name].from_coord(low_coordinate)),
                                       float(form.nl[name].from_coord(high_coordinate))]
            else:
                native_ranges[name] = [float(low_coordinate), float(high_coordinate)]
        ranges_by_fold[held_out_suite] = native_ranges
    return ranges_by_fold


def radii_of_box(deficit, retention, k0, k1):
    '''
    Radii of the rank-1 windows for one box: the ejection radius of W_4(u) and the core radius of the x window.

    The rank-1 arguments are u = k (D / f_b)^(1/2) / k0 and x = k (D / 0.05)^(3/4) / k1. Writing u = k R_ej and
    x = k R_core defines the two radii

        R_ej   = (D / f_b)^(1/2) / k0,
        R_core = (D / 0.05)^(3/4) / k1.

    With D = omega_b - f_b and q = f_b / omega_b, the ratio D / f_b = (1 - q) / q depends on q alone. The rms radius
    of the matching real-space profile is sqrt(6) R (Eq. (normalized_profile) of the paper).

    Parameters
    ----------

    deficit         ::   float
                         baryon deficit D

    retention       ::   float
                         retained share q = f_b / omega_b

    k0              ::   float
                         scale of u, h/Mpc

    k1              ::   float
                         scale of x, h/Mpc


    Returns
    -------
    radii           :   dict
                         R_ej and R_core (h^-1 Mpc) and their rms radii sqrt(6) R
    '''
    deficit_over_halo_baryons = (1.0 - retention) / retention          # D / f_b
    ejection_radius           = np.sqrt(deficit_over_halo_baryons) / k0  # u = k R_ej
    core_radius               = (deficit / DEFICIT_PIVOT) ** 0.75 / k1   # x = k R_core

    radii = {"R_ej":       float(ejection_radius),
             "R_ej_rms":   float(RMS_RADIUS_FACTOR * ejection_radius),
             "R_core":     float(core_radius),
             "R_core_rms": float(RMS_RADIUS_FACTOR * core_radius)}
    return radii


def median_box_of_suite(block):
    '''
    Median deficit and retained share over the boxes of one suite.

    The two medians are taken separately, so together they describe a "median box" that need not be one real box.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         one suite


    Returns
    -------
    deficit         :   float
                         median D

    retention       :   float
                         median q = f_b / omega_b
    '''
    # per-box observables of the suite; N = number of boxes in the block
    halo_baryon_fraction   = np.asarray(block.obs["f_b"])                     # (N,)
    cosmic_baryon_fraction = np.asarray(block.obs["Omega_b_over_Omega_m"])    # (N,)
    deficit_per_box        = np.asarray(block.obs["D"])                       # (N,)

    deficit   = float(np.median(deficit_per_box))
    retention = float(np.median(halo_baryon_fraction / cosmic_baryon_fraction))
    return deficit, retention


def main():
    '''
    Refit the rank-1 folds and print and save the fold means and radii.

    Writes OUTPUT_FILE (JSON): the fold means, the 16-84% ranges, the mean over the four folds, the radii of the
    typical box of Sec. V A and the radii of the median box of each suite.
    '''
    # Build the rank-1 form from its submission and fit the four leave-one-suite-out folds
    # (Stage 1 per training suite, then the Stage-2 mean mu and covariance Sigma of each fold).
    v4_engine.check_engine()
    form          = comparison.form_from_submission(MODEL_KEY, SUBMISSION_FILE)
    blocks, folds = v4_engine.fit_form(form)
    means_by_fold  = fold_means(form, folds)
    ranges_by_fold = fold_ranges(form, folds)

    # Average each native coefficient over the four folds (arithmetic mean of the four native fold means).
    coefficient_names = list(next(iter(means_by_fold.values())).keys())
    mean_over_folds   = {}
    for name in coefficient_names:
        mean_over_folds[name] = float(np.mean([means[name] for means in means_by_fold.values()]))

    # Radii of the typical box quoted in Sec. V A, from the fold-averaged k0 and k1.
    typical_radii = radii_of_box(TYPICAL_DEFICIT, TYPICAL_RETENTION, mean_over_folds["k0"], mean_over_folds["k1"])

    # Radii of the median box of each suite, once with the fold-averaged scales and once with the scales of the
    # fold that holds that suite out (the fold whose prior predicts it).
    median_boxes = {}
    for suite, block in blocks.items():
        deficit, retention = median_box_of_suite(block)
        fold               = means_by_fold[suite] if suite in means_by_fold else mean_over_folds
        median_boxes[suite] = {"D": deficit, "q": retention,
                               "radii_fold_mean": radii_of_box(deficit, retention,
                                                               mean_over_folds["k0"], mean_over_folds["k1"]),
                               "radii_own_fold": radii_of_box(deficit, retention, fold["k0"], fold["k1"])}

    # Save and print everything as one JSON summary.
    summary = {"model": MODEL_KEY,
               "means_by_fold": means_by_fold,
               "ranges_by_fold_16_84": ranges_by_fold,
               "mean_over_folds": mean_over_folds,
               "typical_box": {"D": TYPICAL_DEFICIT, "q": TYPICAL_RETENTION, "radii": typical_radii},
               "median_box_of_suite": median_boxes}
    OUTPUT_FILE.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
