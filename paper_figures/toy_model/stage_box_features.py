"""
Stage the per-box inputs of the toy-model comparison.

For each of the 3726 held-out boxes this script saves the box features that rank 1 and the toy model use (D, f_b,
omega_b = Omega_b / Omega_m), the rank-1 curves of the per-box run (zero-shot at the fold means, and the per-box fit
with k1 and E marginalized) and the measured suppression S. It checks the box matching by evaluating the rank-1 formula
of Eq. (rank1) at the fold means and comparing with the stored zero-shot predictions.

A "held-out box" is one Latin-hypercube (LH) simulation of a suite, scored in the leave-one-suite-out fold that holds
its suite out; "zero-shot" means the prediction at the fold prior mean mu, without any per-box refit.

Where it sits in the pipeline:
    reads   the engine's suite blocks (agentic_loop/v4_engine.py; only the features, no fit is run),
            agentic_loop/analysis/out/predictions/T64__gaussian__k1+E.npz (rank 1's stored per-box predictions),
            paper_figures/coefficients/rank1_fold_coefficients.json (written by rank1_fold_coefficients.py),
            agentic_loop/scratch/round3/bcemu_comparison/box_data.npz (truth S, same box order)
    writes  paper_figures/toy_model/box_features.npz
    read by fit_toy_model.py, fig_toy_terms_by_suite.py and toy_v2_term_test.py

Output file (NumPy .npz), N = 3726 boxes in the order of the predictions file:
    k                (16,)     the k nodes [h/Mpc]
    suite            (N,)      suite of each box
    box_row          (N,)      row of the box in its suite's engine block
    D, f_b, omega_b  (N,)      the box features at z = 0 (dimensionless baryon fractions)
    rank1_zero_shot  (N, 16)   rank 1 at its fold prior mean
    rank1_map        (N, 16)   rank 1 at the per-box MAP with R = {k1, E} refitted
    truth            (N, 16)   the measured S(k) = P_hydro/P_DMO - 1

Run from the repository root:
    python paper_figures/toy_model/stage_box_features.py
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
TOY_MODEL_DIR    = Path(__file__).resolve().parent
REPOSITORY_ROOT      = TOY_MODEL_DIR.parents[1]                                            # the repository root
ENGINE_DIR       = REPOSITORY_ROOT / "agentic_loop"
RESULTS_DIR      = (REPOSITORY_ROOT / "agentic_loop")
SUBMISSION_FILE  = RESULTS_DIR / "submissions" / "R22_A_combo_k0_Gret.json"            # rank 1 as submitted
# rank 1 (trial T64) under the Gaussian fold prior with R = {k1, E}: keys suite, box_row, zero_shot, map
PREDICTION_FILE  = RESULTS_DIR / "analysis" / "out" / "predictions" / "T64__gaussian__k1+E.npz"
BOX_DATA_FILE    = RESULTS_DIR / "scratch" / "round3" / "bcemu_comparison" / "box_data.npz"
COEFFICIENT_FILE = TOY_MODEL_DIR.parent / "coefficients" / "rank1_fold_coefficients.json"
# the engine's scratch folder (its registry, scores and logs); the TOY_MODEL_CACHE_DIR environment variable can move it
CACHE_DIR        = Path(os.environ.get("TOY_MODEL_CACHE_DIR", TOY_MODEL_DIR / "cache"))
OUTPUT_FILE      = TOY_MODEL_DIR / "box_features.npz"

# The engine reads these two environment variables at import, so they must be set before "import v4_engine":
# PK_NS_DIR is where it writes its registry, scores and logs, PK_FROZEN its record of frozen forms (JSON lines)
os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")
sys.path.insert(0, str(ENGINE_DIR))
sys.path.insert(0, str(TOY_MODEL_DIR))

import numpy as np                       # noqa: E402

import v4_engine                         # noqa: E402  installs the engine
from rank1_form import rank_one_terms   # noqa: E402
import core.data.camels_inputs as camels_inputs     # noqa: E402

#####################################################################
# Settings
#####################################################################
MODEL_KEY            = "T64"             # rank 1 is loop trial T64
SUITES               = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
MATCH_TOLERANCE      = 1e-6              # largest allowed |S_formula - S_v4| for the box matching
REDSHIFT_COLUMN      = 0                 # observables are stored as (boxes, redshifts); column 0 is z = 0


def at_redshift_zero(values):
    '''
    One feature of every box at z = 0. Redshift-dependent features are stored as (boxes, redshifts), cosmological ones
    as (boxes,).

    Parameters
    ----------
    values          ::   array-like
                         (N,) or (N, n_z)

    Returns
    -------
    values_z0       :   numpy.ndarray
                         (N,)
    '''
    values = np.asarray(values)
    if values.ndim == 2:
        return values[:, REDSHIFT_COLUMN]
    return values


def main():
    '''
    Load the blocks, match the boxes of the stored predictions, check the matching with the rank-1 formula, save.

    The check is strict: the rank-1 formula evaluated here at each suite's fold means must reproduce the engine's
    zero-shot predictions to MATCH_TOLERANCE in every box, which proves that the features were taken from the right
    boxes.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Build rank 1's form and the suite blocks (features and truth of every LH box); no fit is run
    form      = v4_engine.comparison.form_from_submission(MODEL_KEY, SUBMISSION_FILE)
    blocks, _, _ = v4_engine.score_forms.build_blocks(form, v4_engine.config.REDSHIFTS)
    predictions  = np.load(PREDICTION_FILE, allow_pickle=True)
    box_data     = np.load(BOX_DATA_FILE, allow_pickle=True)
    # fold means: held-out suite -> {A, C, E, k0, k1} in native units (the mean mu of that fold's prior)
    fold_means   = json.loads(COEFFICIENT_FILE.read_text())["means_by_fold"]
    k_values     = np.asarray(box_data["k"])                                     # (16,) h/Mpc

    # The predictions file and box_data.npz must list the boxes in the same order
    assert np.array_equal(predictions["suite"], box_data["suite"]), "box order differs from box_data"
    assert np.array_equal(predictions["box_row"], box_data["box_row"]), "box order differs from box_data"

    # Gather the three features of each box from its suite's block, in the order of the predictions file
    deficit         = np.zeros(len(predictions["suite"]))
    halo_fraction   = np.zeros_like(deficit)
    cosmic_fraction = np.zeros_like(deficit)
    for suite in SUITES:
        positions = np.where(predictions["suite"] == suite)[0]      # where this suite's boxes sit in the file
        rows      = predictions["box_row"][positions]               # their rows in the suite block
        observables = blocks[suite].obs
        deficit[positions]         = at_redshift_zero(observables["D"])[rows]
        halo_fraction[positions]   = at_redshift_zero(observables["f_b"])[rows]
        cosmic_fraction[positions] = at_redshift_zero(observables["Omega_b_over_Omega_m"])[rows]

    # Check the matching: rank 1 at the fold means of the held-out suite must equal the stored zero-shot curves
    largest_difference = 0.0
    for suite in SUITES:
        positions = np.where(predictions["suite"] == suite)[0]
        terms     = rank_one_terms(k_values, deficit[positions], halo_fraction[positions],
                                   cosmic_fraction[positions], fold_means[suite])
        formula   = terms["u"] + terms["x"] + terms["high_k"]                    # (boxes of the suite, 16)
        difference = float(np.max(np.abs(formula - predictions["zero_shot"][positions])))
        print(f"{suite}: max |rank-1 formula - v4 zero-shot| = {difference:.2e}")
        largest_difference = max(largest_difference, difference)
    assert largest_difference < MATCH_TOLERANCE, "the box features do not reproduce the v4 predictions"

    # Save the staged inputs (see the module docstring for the keys)
    np.savez(OUTPUT_FILE, k=k_values, suite=predictions["suite"], box_row=predictions["box_row"], D=deficit,
             f_b=halo_fraction, omega_b=cosmic_fraction, rank1_zero_shot=predictions["zero_shot"],
             rank1_map=predictions["map"], truth=box_data["truth"])
    print("saved", OUTPUT_FILE)


if __name__ == "__main__":
    main()
