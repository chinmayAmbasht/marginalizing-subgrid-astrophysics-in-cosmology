"""
Gaussian-prior predictions of rank 1 (T64) at the shared boxes of the held-out fits figures, for the sets whose all-box predictions the v4 run did not keep:
M = 1 ({k1}) and M = 3 ({k1, E, A}). M = 2 ({k1, E}) is computed too, as the check against the v4 run's predictions.

The shared boxes are those of the literature-comparison figure (shared_boxes.py): three per suite, at the 10th, 50th
and 90th percentiles of S at k = 9.92 h/Mpc among the boxes inside BCemu's domain.
Each box's zero-shot and per-box MAP predictions use model_comparison_cfit.predictions_of_box (the restricted per-box
MAP of p_engine_cfit, as the v4 run's box_predictions.py) on the local v4 engine.

Notation (as in the paper and README.md):
    S(k)         = P_hydro/P_DMO - 1 at z = 0, on 16 k nodes [h/Mpc]
    R            the set of coefficients marginalized (refitted) per held-out box; M = |R|
    zero-shot    S of the equation with every coefficient at the fold prior mean mu (no information from the box)
    per-box MAP  S with the coefficients in R refitted to the box under the fold prior (mu, Sigma); the other
                 coefficients sit at their conditional prior mean given those in R

Pipeline position:
    reads    agentic_loop/submissions/R22_A_combo_k0_Gret.json (rank 1 as submitted in the loop), the processed CAMELS
             data through the engine, bcemu_comparison/inputs/rank1_3free.npz (the shared boxes, via shared_boxes.py),
             and for the checks agentic_loop/analysis/out/{heldout_fits,predictions}/ and
             agentic_loop/scratch/round2/out_sets/T64_M3_A/heldout_fits/
    writes   the files below, which paper_figures/heldout_fits/fig_heldout_fits_v4.py (stage_inputs) turned into figure
             inputs (paper_figures/multistart/regenerate_inputs.py later rewrote the figure inputs with the
             multistart MAP fits; the files below stay the single-start predictions of this script)

Checks (printed, and asserted below CHECK_TOLERANCE):
  M = 2 at the shared boxes against the v4 run's predictions/T64__gaussian__k1+E.npz
  M = 1 and M = 3 at the v4 run's example boxes against its heldout_fits/ arrays (the old boxes of the figure)
  (the code runs the example-box check for all three sets, M = 2 included)

Output: paper_figures/heldout_fits/shared_box_predictions/T64__gaussian__<R>.npz, with the keys of the v4 run's
        predictions files: suite, box_row, zero_shot, map (the engine cache goes to cache/shared_box_predictions/,
        git-ignored). A run reproduces the shipped files to about 1e-7 in S (they store the same fits; the fold fits
        differ by float rounding).
Run (from the repository root):  python paper_figures/heldout_fits/predict_shared_boxes.py     (a few minutes)
"""
import os
import sys
import time
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
FIGURE_DIR      = Path(__file__).resolve().parent              # paper_figures/heldout_fits/
FIGURES_DIR     = FIGURE_DIR.parent                            # paper_figures/
REPOSITORY_ROOT     = FIGURES_DIR.parent                           # repository root
ENGINE_DIR      = REPOSITORY_ROOT / "agentic_loop"                 # holds v4_engine.py
LOOP_DIR  = (REPOSITORY_ROOT / "agentic_loop")
ANALYSIS_OUT_DIR = LOOP_DIR / "analysis" / "out"          # the v4 run's scores, losses and predictions
# the v4 run's outputs of rank 1 with R = {k1, E, A}
M3_OUT_DIR      = LOOP_DIR / "scratch" / "round2" / "out_sets" / "T64_M3_A"
CACHE_DIR       = REPOSITORY_ROOT / "cache" / "shared_box_predictions"   # engine cache (git-ignored cache/ folder)
OUTPUT_DIR      = FIGURE_DIR / "shared_box_predictions"

# The engine modules read these variables when they are imported (see agentic_loop/v4_engine.py), so they must be set
# before "import v4_engine" below:
#   PK_NS_DIR   folder where the engine caches its intermediate results
#   PK_FROZEN   the engine's freeze file (JSON lines of the forms it has compiled)
#   PK_NPAR     number of worker processes; 4 fits the four leave-one-suite-out folds in parallel
os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")
os.environ.setdefault("PK_NPAR", "4")
sys.path.insert(0, str(ENGINE_DIR))                            # for v4_engine
sys.path.insert(0, str(FIGURES_DIR))                           # for shared_boxes

import numpy as np                       # noqa: E402

import shared_boxes                      # noqa: E402
import v4_engine                         # noqa: E402  installs the engine
import core.data.camels_inputs as camels_inputs     # noqa: E402

#####################################################################
# Settings
#####################################################################
RANK1_KEY        = "T64"
RANK1_SUBMISSION = LOOP_DIR / "submissions" / "R22_A_combo_k0_Gret.json"     # as submitted in the loop
# set R -> folder of the v4 run's example arrays at the old boxes (the check of the new sets)
SETS             = {("k1",):           ANALYSIS_OUT_DIR,
                    ("k1", "E"):       ANALYSIS_OUT_DIR,
                    ("k1", "E", "A"):  M3_OUT_DIR}
CHECK_TOLERANCE  = 1e-5                  # largest |difference| in S allowed against the v4 run (it stores float32)


def file_stem(marginalized):
    '''
    The v4 run's file stem of rank 1 under the Gaussian prior at one set.

    Parameters
    ----------
    marginalized    ::   tuple of str
                         the set R

    Returns
    -------
    stem            :   str
                         e.g. "T64__gaussian__k1+E"
    '''
    return f"{RANK1_KEY}__gaussian__{'+'.join(marginalized)}"


def predict_boxes(form, blocks, folds, marginalized, rows_of_suite):
    '''
    Zero-shot and per-box MAP predictions of rank 1 at given boxes of every held-out suite.

    Each box is predicted with the fold that holds its suite out, so its prior (mu, Sigma) comes from the three other
    suites only.

    Parameters
    ----------
    form            ::   core.engine.forms.Form
                         rank 1

    blocks          ::   dict
                         suite -> SuiteBlock (the boxes, S and covariances of one suite)

    folds           ::   dict
                         held-out suite -> FoldFit (the fold prior mu, Sigma fitted to the other three suites)

    marginalized    ::   tuple of str
                         the set R refitted per box

    rows_of_suite   ::   dict
                         suite -> 1d array of block rows

    Returns
    -------
    arrays          :   dict
                         suite (n,), box_row (n,), zero_shot (n, 16), map (n, 16), suites in SUITE_ORDER
    '''
    suites, box_rows, zero_shots, map_predictions = [], [], [], []
    for suite in shared_boxes.SUITE_ORDER:
        for box_row in rows_of_suite[suite]:
            # zero_shot: S at the fold prior mean; map_prediction: S at the restricted per-box MAP over R
            zero_shot, map_prediction = v4_engine.comparison.predictions_of_box(form, folds[suite], blocks[suite],
                                                                                int(box_row), list(marginalized))
            suites.append(suite)
            box_rows.append(int(box_row))
            zero_shots.append(zero_shot)
            map_predictions.append(map_prediction)
    return {"suite": np.array(suites), "box_row": np.array(box_rows), "zero_shot": np.array(zero_shots),
            "map": np.array(map_predictions)}


def largest_difference(arrays, reference_rows, reference_map_of_suite):
    '''
    Largest |difference| between new MAP predictions and reference ones at the same boxes.

    Parameters
    ----------
    arrays                  ::   dict
                                 output of predict_boxes

    reference_rows          ::   dict
                                 suite -> 1d array of block rows of the reference

    reference_map_of_suite  ::   dict
                                 suite -> (n, 16) reference MAP predictions, in the order of reference_rows

    Returns
    -------
    difference              :   float
                                 max over boxes and k of |S_new - S_reference|
    '''
    difference = 0.0
    for suite in shared_boxes.SUITE_ORDER:
        for position, box_row in enumerate(reference_rows[suite]):
            # find the same (suite, box_row) in the new arrays and compare its MAP curve over all 16 k nodes
            index      = np.where((arrays["suite"] == suite) & (arrays["box_row"] == box_row))[0][0]
            difference = max(difference, float(np.max(np.abs(arrays["map"][index]
                                                              - reference_map_of_suite[suite][position]))))
    return difference


def main():
    '''
    Fit rank 1's folds, predict each set at the shared boxes, check against the v4 run and save.

    Steps: build rank 1 from its submission, fit its four leave-one-suite-out folds once, then for each set R
    (1) reproduce the v4 run's stored MAP curves at its old example boxes, (2) predict the shared boxes, (3) where the
    v4 run kept the predictions of all boxes for this set, compare the shared boxes with them, and (4) save.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    start_time = time.time()

    # the engine must carry the polished Stage 2 and the C_fit = C_fv/h + V_bcemu covariance of the v4 run
    v4_engine.check_engine()

    # rank 1 as the loop scored it (None: the loop's default number of nonlinear grid nodes), and its four folds
    form          = v4_engine.comparison.form_from_submission(RANK1_KEY, RANK1_SUBMISSION, None)
    blocks, folds = v4_engine.fit_form(form)
    print(f"folds fitted ({time.time() - start_time:.0f} s)", flush=True)

    shared_rows = shared_boxes.shared_box_rows()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for marginalized, example_dir in SETS.items():
        stem = file_stem(marginalized)

        # check 1: the old boxes, against the v4 run's example arrays of this set
        examples   = np.load(example_dir / "heldout_fits" / f"{stem}.npz")
        old_rows   = {suite: examples[f"{suite}__rows"] for suite in shared_boxes.SUITE_ORDER}
        old_maps   = {suite: examples[f"{suite}__map"] for suite in shared_boxes.SUITE_ORDER}
        old_arrays = predict_boxes(form, blocks, folds, marginalized, old_rows)
        old_difference = largest_difference(old_arrays, old_rows, old_maps)
        print(f"{stem}: old boxes, max |local - v4| = {old_difference:.2e}", flush=True)
        assert old_difference < CHECK_TOLERANCE, f"{stem}: local fits do not reproduce the v4 run"

        # the shared boxes
        arrays = predict_boxes(form, blocks, folds, marginalized, shared_rows)
        stored = ANALYSIS_OUT_DIR / "predictions" / f"{stem}.npz"
        if stored.exists():                       # check 2: the v4 run kept all boxes of this set
            predictions = np.load(stored)
            stored_maps = {}
            for suite in shared_boxes.SUITE_ORDER:
                positions = shared_boxes.positions_of_rows(predictions, suite, shared_rows[suite])
                stored_maps[suite] = predictions["map"][positions]
            shared_difference = largest_difference(arrays, shared_rows, stored_maps)
            print(f"{stem}: shared boxes, max |local - v4| = {shared_difference:.2e}", flush=True)
            assert shared_difference < CHECK_TOLERANCE, f"{stem}: local fits do not reproduce the v4 run"

        # save in the format of the v4 run's predictions files, so shared_boxes.figure_arrays can read it
        np.savez(OUTPUT_DIR / f"{stem}.npz", **arrays)
        print(f"{stem}: saved ({time.time() - start_time:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
