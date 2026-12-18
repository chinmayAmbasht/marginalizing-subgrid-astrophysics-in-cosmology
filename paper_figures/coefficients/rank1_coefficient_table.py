"""
Coefficient table of the rank-1 equation for the PRX paper: the values of A, C, E, k0, k1 and of mu and Sigma_suite,
which the paper's equations do not print.

The script refits rank 1 with the unchanged v4 engine (Stage 1 and the polished Stage 2, as the loop) and writes:

    per suite       the Stage-1 posterior mean c_hat_s and the standard deviation sqrt(diag W_s) of every coefficient
    all four suites the Stage-2 population mean mu and between-suite standard deviation sqrt(diag Sigma_suite),
                    fitted on all four suites (the prior a reader would use on new data), and its correlation matrix
    per fold        the Stage-2 mean and standard deviation of each leave-one-suite-out fold (as the paper scores)

Conventions: A, C, E are dimensionless amplitudes; k0 and k1 are in h Mpc^-1 and the engine works in log10 k
("spacing": "log" in the rank-1 submission), so the standard deviations of k0 and k1 are given in dex.

Rank 1 is trial T64 (submission R22_A_combo_k0_Gret.json); its equation is written out term by term in
paper_figures/toy_model/rank1_form.py. Stage 1 fits one coefficient vector per suite, jointly over the boxes of that
suite, on a grid of nodes in (k0, k1) with the linear amplitudes integrated analytically; Stage 2 fits the
hierarchical model c_hat_s ~ N(mu, Sigma_suite + W_s) over the suites (core/engine/stage1.py, core/engine/stage2.py,
stage2_polish/stage2_polish.py).

Input : agentic_loop/submissions/R22_A_combo_k0_Gret.json and the processed CAMELS data the engine loads.
Output: coefficients/rank1_coefficient_table.json (under paper_figures/), plus a summary table printed to stdout.
Run from the repository root:  python3 paper_figures/coefficients/rank1_coefficient_table.py
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
# The engine modules read PK_NS_DIR (cache folder) and PK_FROZEN (freeze file) at import time.
COEFFICIENTS_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT      = COEFFICIENTS_DIR.parents[1]                                 # the repository root
ENGINE_DIR       = REPOSITORY_ROOT / "agentic_loop"                                # holds v4_engine.py
RESULTS_DIR      = (REPOSITORY_ROOT / "agentic_loop")
SUBMISSION_FILE  = RESULTS_DIR / "submissions" / "R22_A_combo_k0_Gret.json"   # rank 1, as the loop submitted it
CACHE_DIR        = COEFFICIENTS_DIR / "cache" / "coefficient_table"
OUTPUT_FILE      = COEFFICIENTS_DIR / "rank1_coefficient_table.json"

os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")               # engine cache folder of this script
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")     # freeze file of this script, kept apart from the loop's
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np                       # noqa: E402

import v4_engine                         # noqa: E402  installs the engine

#####################################################################
# Settings
#####################################################################
SUITES        = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]    # the four CAMELS suites, in table order
LOG10_SCALES  = ("k0", "k1")             # Stage-2 coordinate of a scale is log10 of its value in h Mpc^-1


def coordinate_summary(order, means, covariance):
    '''
    Mean and standard deviation of every coefficient, in Stage-2 coordinates and with the scales also in h Mpc^-1.

    Parameters
    ----------

    order           ::   list of str
                         coefficient names in the order of means and covariance

    means           ::   numpy.ndarray
                         1d array, Stage-2 coordinates (log10 k for k0 and k1)

    covariance      ::   numpy.ndarray
                         2d array, Stage-2 coordinates


    Returns
    -------
    summary         :   dict
                         name -> {"mean", "std", and for scales "value_h_per_Mpc" = 10**mean, "std_dex" = std}
    '''
    # marginal standard deviations, sqrt of the diagonal of the covariance
    standard_deviations = np.sqrt(np.diag(covariance))
    summary = {}
    for name, mean, standard_deviation in zip(order, means, standard_deviations):
        entry = {"mean": float(mean), "std": float(standard_deviation)}

        # a log-spaced scale: also give its value in h/Mpc; its std in log10 units is a width in dex
        if name in LOG10_SCALES:
            entry["value_h_per_Mpc"] = float(10.0 ** mean)
            entry["std_dex"] = float(standard_deviation)
        summary[name] = entry
    return summary


def correlation_matrix(covariance):
    '''
    Correlation matrix of a covariance matrix: rho_ij = C_ij / (sigma_i sigma_j).

    Parameters
    ----------

    covariance      ::   numpy.ndarray
                         2d array


    Returns
    -------
    correlation     :   list of list of float
                         the correlation matrix as nested lists (JSON-ready)
    '''
    standard_deviations = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(standard_deviations, standard_deviations)
    return correlation.tolist()


def main():
    '''
    Fit rank 1 on all four suites and on the four folds, and write the coefficient summaries.

    Writes OUTPUT_FILE (JSON) and prints one line per coefficient: the Stage-1 mean +- std of each suite and the
    all-suite population mean +- sigma_suite, in Stage-2 coordinates.
    '''
    # Fit the four leave-one-suite-out folds (as scored in the paper), and once more with all four suites as
    # training suites (held_out=None): the prior one would use on new data.
    form   = v4_engine.comparison.form_from_submission("T64", SUBMISSION_FILE)
    blocks, folds = v4_engine.fit_form(form)
    all_suites_fit = v4_engine.evidence.fit_training(form, blocks, SUITES, v4_engine.config.REDSHIFTS, held_out=None)
    order = list(all_suites_fit.coeff_order)

    # Stage-1 summaries per suite. The engine adds the grid quantization variance du^2/12 of each nonlinear
    # coordinate (du = log10 node spacing of k0 or k1; zero for the linear amplitudes) to the Stage-1 covariance,
    # because a discrete node grid cannot resolve a scale finer than its spacing. This is the W_s that enters Stage 2.
    quantization_variance = v4_engine.evidence.S2.quantization_var(form, len(form.lin))
    stage_one = {}
    for suite in SUITES:
        suite_fit = all_suites_fit.s1[suite]
        grid_corrected_covariance = suite_fit.W + np.diag(quantization_variance)   # W_s of Eq. (grid_correction)
        stage_one[suite] = coordinate_summary(order, np.asarray(suite_fit.c_hat), grid_corrected_covariance)

    # Stage-2 summaries: all four suites, its correlation matrix, and each fold.
    population_covariance = np.asarray(all_suites_fit.s2.Sigma)
    summary = {
        "model": "T64 (rank 1)",
        "order": order,
        "conventions": "A, C, E dimensionless; k0, k1 in h/Mpc, Stage-2 coordinate log10 k (std in dex)",
        "stage_one_by_suite": stage_one,
        "population_all_suites": coordinate_summary(order, np.asarray(all_suites_fit.s2.mu), population_covariance),
        "population_all_suites_correlation": correlation_matrix(population_covariance),
        "population_by_fold": {suite: coordinate_summary(order, np.asarray(fold.s2.mu), np.asarray(fold.s2.Sigma))
                               for suite, fold in folds.items()},
    }
    OUTPUT_FILE.write_text(json.dumps(summary, indent=1))

    # Print a compact table: one row per coefficient, one column per suite, then the all-suite population.
    print("coefficient   " + "  ".join(f"{suite:>14s}" for suite in SUITES) + "   all four (mu +- sigma_suite)")
    for name in order:
        suite_cells = [f"{stage_one[suite][name]['mean']:+.3f}+-{stage_one[suite][name]['std']:.3f}" for suite in SUITES]
        population  = summary["population_all_suites"][name]
        print(f"{name:12s}  " + "  ".join(f"{cell:>14s}" for cell in suite_cells)
              + f"   {population['mean']:+.3f}+-{population['std']:.3f}")
    print("written", OUTPUT_FILE)


if __name__ == "__main__":
    main()
