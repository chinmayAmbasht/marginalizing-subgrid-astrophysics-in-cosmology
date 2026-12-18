"""Comparators and money-plot inputs on the C_fit engine.

A port of ctol/model_comparison_survey.py, money_plot_predictions.py and money_plot_bands.py to p_engine_cfit.py,
so every curve and every table row uses the same covariance as the loop: Stage 1 with C_fit,s, every held-out quantity
with C_fit,b^(-j) = C_fv^(-j) / h + diag(1 + S_b) C_survey diag(1 + S_b). (The ctol functions cannot be imported:
their modules install the C_survey engine at import. Those ctol scripts are not part of this release.)

For one model (key -> submission, below):
  ladder   log Z_cross with the forward promotion ladder, sigma_fold, per-fold log Z, marginalized coefficients
           -> out/model_comparison/<key>.json
  losses   (with --losses) per-box L_zero (fold prior mean) and L_map (per-box MAP under the fold prior times the box's
           C_fit likelihood), r^T [C_fit,b^(-j)]^-1 r with r = Delta S, over every complete held-out box of the four folds
           -> out/model_comparison/<key>.npz, and the means in <key>.json;
           for the money plot's held-out suite: the residual P_model / P_hydro - 1 = Delta S / (1 + S_b) of every box at
           the MAP and at the prior mean -> out/money_plot_bands/<key>.npz, and the two predictions at the money-plot box
           (median S at k = 9.92 h/Mpc of all complete boxes) -> out/money_plot_predictions/<key>.npz
Node count as Loop/evaluate.py: 41 nonlinear nodes for 1-2 nonlinear coefficients, 21 for more; van Daalen+20: 11.
(A node count is the number of grid points per nonlinear coefficient in the Stage-1 fit, which integrates the linear
coefficients analytically at every node of that grid. "Loop/evaluate.py" is the evaluation harness of the loop run
this script was written for; it is not part of this release.)

Keys: T59 (and any T##: a trial of the C_fit loop run this script was written for, from harness/trial_state.yaml and
its submission in submissions/; these T## are not the trials of the per-box loop in agentic_loop/), S# (the seeds,
Base/sub), VD (van Daalen+20 refit, Base/sub/R32_vanDaalen.json), C_c## (constrained PySR, ablation/A1/subs at the
repository root). The C_fit loop's records (harness/trial_state.yaml, submissions/), the seed and van Daalen+20
submissions (Base/sub/) ship in this folder. The helper functions (form_from_submission, predictions_of_box, box_loss,
...) are imported by restricted_rescore_cfit.py, heldout_fits_cfit.py, perbox_evidence/ and other scripts of the
release.

Outputs (all under cfit_engine/out/):
  model_comparison/<key>.json      the ladder summary, plus L_zero, L_map and n_boxes with --losses
  model_comparison/<key>.npz       suite, L_zero, L_map: 1d arrays over the complete held-out boxes of the four folds
  money_plot_bands/<key>.npz       residual, residual_zero_shot, truth: arrays (boxes, 16) of the money-plot suite
  money_plot_predictions/<key>.npz truth, zero_shot, map: arrays (16,) at the money-plot box

Run (from the repository root), one process per model:
    PK_NPAR=1 PYTHONPATH=.:base_engine python cfit_engine/model_comparison_cfit.py <key> [--losses]
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Settings (set before the engine is imported: it reads them at import)
#####################################################################
RUN_DIR     = Path(__file__).resolve().parent                 # cfit_engine/
REPOSITORY_ROOT = RUN_DIR.parent                                  # the repository root
MODEL_KEY   = sys.argv[1]                                     # e.g. T59, S2, VD, C_c14
WITH_LOSSES = "--losses" in sys.argv[2:]
# engine scratch folder of this model, under the repository's git-ignored cache/ folder
CACHE_DIR   = REPOSITORY_ROOT / "cache" / "cfit_comparison" / MODEL_KEY
# PK_NS_DIR: the engine's folder for its registry, scores and logs; PK_FROZEN: the engine's freeze file (one row per
# form, written before any score). core.common.config and core.engine.registry read both at import. Set either in the
# environment to put it elsewhere; the defaults below sit in CACHE_DIR.
os.environ.setdefault("PK_NS_DIR", str(CACHE_DIR / "ns"))
os.environ.setdefault("PK_FROZEN", str(CACHE_DIR / "frozen.jsonl"))
# PK_NPAR: worker processes of the engine's parallel map over folds and suites (1 = serial)
os.environ.setdefault("PK_NPAR", "1")
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")     # fork-Pool deadlock on macOS otherwise
# the repository root (core/, pspace/), base_engine (p_engine/) and this folder (p_engine_cfit) must be importable
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "base_engine"))
sys.path.insert(0, str(RUN_DIR))

import numpy as np
import yaml

import p_engine_cfit                    # installs the C_fit engine; must come before the engine modules below
import core.common.config as config
import core.engine.evidence as evidence
import core.engine.scoring as scoring
import core.run.score_forms as score_forms
from p_engine import patch as pspace_run_patch
from core.engine.forms import Form

#####################################################################
# Settings
#####################################################################
TRIAL_STATE_FILE  = RUN_DIR / "harness" / "trial_state.yaml"      # loop records (expression, ladder, scores per trial)
SUBMISSIONS_DIR   = RUN_DIR / "submissions"                       # the submission json of every loop trial
SEED_DIR          = RUN_DIR / "Base" / "sub"                      # the seed forms S#
VAN_DAALEN_SUB    = SEED_DIR / "R32_vanDaalen.json"               # van Daalen+20 (2020), refit with the engine
PYSR_DIR          = REPOSITORY_ROOT / "ablation" / "A1" / "subs"      # symbolic-regression equations C_c## and U_c##
COMPARISON_DIR    = RUN_DIR / "out" / "model_comparison"
BANDS_DIR         = RUN_DIR / "out" / "money_plot_bands"
PREDICTIONS_DIR   = RUN_DIR / "out" / "money_plot_predictions"
MONEY_PLOT_SUITE  = "SIMBA"                # held-out suite of the money plot (the median-S box is a SIMBA box)
LOOP_NODES_SMALL  = config.LOOP_NL_NODES   # 41 nodes for 1-2 nonlinear coefficients
LOOP_NODES_LARGE  = 21                     # 3+ nonlinear coefficients, as Loop/evaluate.py
VAN_DAALEN_NODES  = 11                     # 4 nonlinear coefficients: 11^4 nodes, as in the earlier van Daalen pipeline
LAST_BIN          = -1                     # k = 9.92 h/Mpc, the bin whose S picks the money-plot box


def submission_path_of_key(key):
    '''
    The submission json of one model key.

    Parameters
    ----------

    key             ::   str
                         T## (loop trial), S# (seed), VD or C_c## (constrained PySR)


    Returns
    -------
    path            :   pathlib.Path
                         the submission (expr, lin, nl, roles, features)
    '''
    # comparators and seeds: the file name is the key
    if key == "VD":
        return VAN_DAALEN_SUB
    if key.startswith("C_"):
        return PYSR_DIR / f"{key}.json"
    if key.startswith("S"):
        return SEED_DIR / f"{key}.json"

    # a loop trial: its submission is the file whose expression matches the trial's recorded expression
    # (submission files are named by round and proposal, not by trial id)
    trials     = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
    expression = next(trial["expr"] for trial in trials if trial["trial"] == key)
    for path in sorted(SUBMISSIONS_DIR.glob("*.json")):
        if json.loads(path.read_text())["expr"] == expression:
            return path
    raise FileNotFoundError(f"no submission with the expression of {key}")


def form_from_submission(label, submission_path, number_of_nodes=None):
    '''
    The engine form of one submission, with the node count of Loop/evaluate.py unless given.

    A submission json holds the equation as a Python expression of k and the halo features ("expr"), the names of its
    linear coefficients ("lin"), the range and grid spacing of each nonlinear coefficient ("nl": lo, hi, spacing
    "log" or "lin"), a physical role for every coefficient ("roles") and the features it uses ("features").

    Parameters
    ----------

    label           ::   str
                         form label

    submission_path ::   pathlib.Path
                         submission json (expr, lin, nl, roles, features)

    number_of_nodes ::   int or None
                         nonlinear grid nodes; None: the rule of Loop/evaluate.py


    Returns
    -------
    form            :   core.engine.forms.Form
                         the form
    '''
    submission = json.loads(Path(submission_path).read_text())
    # grid nodes per nonlinear coefficient; fewer per axis for 3+ nonlinear coefficients keeps the product grid small
    # (21^3 = 9261 nodes instead of 41^3 = 68921)
    if number_of_nodes is None and len(submission["nl"]) <= 2:
        number_of_nodes = LOOP_NODES_SMALL
    elif number_of_nodes is None:
        number_of_nodes = LOOP_NODES_LARGE

    # every nonlinear coefficient gets the same node count; its range and spacing come from the submission
    nonlinear_ranges = {}
    for name, value_range in submission["nl"].items():
        nonlinear_ranges[name] = {"lo": float(value_range["lo"]), "hi": float(value_range["hi"]),
                                  "spacing": value_range["spacing"], "n_nodes": number_of_nodes}
    form = Form(label, submission["expr"], list(submission["lin"]), nonlinear_ranges, dict(submission["roles"]),
                list(submission["features"]))
    return form


def box_loss(whitener, prediction, truth):
    '''
    r^T [C_fit,b^(-j)]^-1 r of one prediction at one box, r = S_model - S_b.

    Parameters
    ----------

    whitener        ::   p_engine_cfit whitener of one box
                         block.final_whitener.for_box(box)

    prediction      ::   numpy.ndarray
                         1d array of shape (16,), S predicted

    truth           ::   numpy.ndarray
                         1d array of shape (16,), S of the box


    Returns
    -------
    loss            :   float
                         whitened residual squared, summed over the 16 bins
    '''
    # [None, :] adds the box axis the whitener expects: (16,) -> (1, 16)
    residual = whitener.w(prediction[None, :]) - whitener.w(truth[None, :])
    loss     = float(np.sum(residual ** 2))
    return loss


def predictions_of_box(form, fold, block, box, free_names):
    '''
    Zero-shot and per-box MAP predictions of S for one held-out box. The MAP refits only the marginalized coefficients
    free_names; the others sit at their conditional prior mean given them, as in log Z_cross.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    fold            ::   core.engine.evidence.FoldFit
                         fold fit whose held-out suite holds the box

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of the held-out suite

    box             ::   int
                         row of the box in the block

    free_names      ::   list
                         the form's marginalized coefficients R (its ladder's selection)


    Returns
    -------
    zero_shot       :   numpy.ndarray
                         1d array of shape (16,), S at the fold prior mean

    map_prediction  :   numpy.ndarray
                         1d array of shape (16,), S at the restricted per-box MAP (unwidened fold prior)
    '''
    assert pspace_run_patch.MAP_PRIOR_WIDENING == 1.0, "the restricted MAP uses the unwidened fold prior"
    # the fold prior mean mu (Stage-2 coordinates) and the box's inputs; [box] keeps a box axis of length 1
    prior_mean      = fold.s2.mu
    observables     = {name: values[[box]] for name, values in block.obs.items()}
    truth           = block.y[[box]]
    whitener        = block.final_whitener.for_box(box)

    # zero-shot: every coefficient at mu, no data of the held-out box used; MAP: c_R fitted to the box
    zero_shot      = form.predict(observables, config.REDSHIFTS, evidence.to_native(form, fold.coeff_order, prior_mean))
    map_prediction = p_engine_cfit.restricted_box_map(form, observables, truth, whitener, prior_mean, fold.s2.Sigma,
                                                      fold.coeff_order, free_names, config.REDSHIFTS)
    # [0] drops the box axis: (1, 16) -> (16,)
    return zero_shot[0], map_prediction[0]


def median_suppression_box(blocks):
    '''
    The complete box (any suite) whose S at k = 9.92 h/Mpc is the median of all complete boxes (data only, so the same
    box for every model).

    Parameters
    ----------

    blocks          ::   dict
                         suite -> SuiteBlock


    Returns
    -------
    suite           :   str
                         suite of the box

    box             :   int
                         row of the box in that suite's block
    '''
    # (suite, row, S at the last k bin) of every complete box of the four suites
    candidates = []
    for suite, block in blocks.items():
        complete = p_engine_cfit.complete_boxes(block)
        for box in np.where(complete)[0]:
            candidates.append((suite, int(box), float(block.y[box, LAST_BIN])))

    # the box closest to the median value (argmin takes the first box in case of a tie)
    last_bin_values = np.array([value for _, _, value in candidates])
    median_value    = float(np.median(last_bin_values))
    chosen          = int(np.argmin(np.abs(last_bin_values - median_value)))
    suite, box, _   = candidates[chosen]
    return suite, box


def ladder_summary(form, blocks, folds):
    '''
    log Z_cross of one form with the forward promotion ladder, as Loop/evaluate.py.

    The ladder starts from R = {} and adds, one at a time, the coefficient that raises log Z_cross most; a step is
    promoted only if its gain exceeds sigma_fold of the simpler set (core.engine.scoring.ladder). log Z_cross is the
    sum over the four folds of the held-out evidence, in nats; sigma_fold is the standard deviation (ddof = 1) of the
    four fold totals.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    blocks          ::   dict
                         suite -> SuiteBlock

    folds           ::   dict
                         held-out suite -> FoldFit


    Returns
    -------
    summary         :   dict
                         logZ_cross, sigma_fold, per_fold_logZ, marginalized, ladder steps
    '''
    # the ladder, then log Z_cross recomputed at the selected set R for its per-fold values
    ladder = scoring.ladder(form, folds, blocks, config.REDSHIFTS)
    best   = scoring.logZ_cross(form, folds, blocks, ladder["selected_R"], config.REDSHIFTS)
    # every tried step, including the last one, which was not promoted
    steps  = [{"R": list(step["R"]), "logZ_cross": float(step["logZ_cross"])} for step in ladder.get("steps", [])]
    summary = {"key": MODEL_KEY, "logZ_cross": float(best["logZ_cross"]), "sigma_fold": float(best["sigma_fold"]),
               "per_fold_logZ": {suite: float(best["per_fold"][suite]["logZ"]) for suite in folds},
               "marginalized": list(ladder["selected_R"]), "ladder": steps}
    print(f"{MODEL_KEY}: log Z_cross {summary['logZ_cross']:.1f}, sigma_fold {summary['sigma_fold']:.1f}, "
          f"marginalized {summary['marginalized']}", flush=True)
    return summary


def losses_and_money_plot(form, blocks, folds, free_names):
    '''
    Per-box L_zero and L_map over every complete held-out box, plus the money-plot residuals and box predictions.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    blocks          ::   dict
                         suite -> SuiteBlock

    folds           ::   dict
                         held-out suite -> FoldFit

    free_names      ::   list
                         the form's marginalized coefficients R


    Returns
    -------
    loss_arrays     :   dict
                         suite (str per box), L_zero, L_map: 1d arrays over the complete held-out boxes

    band_arrays     :   dict
                         residual, residual_zero_shot, truth: arrays of shape (boxes, 16) of the money-plot suite; k

    box_arrays      :   dict
                         truth, zero_shot, map (each (16,)), k, suite, box_row of the money-plot box
    '''
    # the money-plot box is chosen from the data alone, before any model is evaluated
    box_suite, box_row = median_suppression_box(blocks)
    assert box_suite == MONEY_PLOT_SUITE, f"the median-S box is in {box_suite}, not {MONEY_PLOT_SUITE}"

    # per-box accumulators, in the order fold by fold, then box row
    suite_of_box = []
    zero_losses  = []
    map_losses   = []
    map_residuals, zero_residuals, true_values = [], [], []
    box_arrays = {}
    for suite, fold in folds.items():
        # the fold keyed by this suite holds it out: its boxes are predicted with the prior of the other three
        block    = blocks[suite]
        complete = p_engine_cfit.complete_boxes(block)
        for box in np.where(complete)[0]:
            whitener = block.final_whitener.for_box(box)
            truth    = block.y[box]
            zero_shot, map_prediction = predictions_of_box(form, fold, block, box, free_names)
            suite_of_box.append(suite)
            zero_losses.append(box_loss(whitener, zero_shot, truth))
            map_losses.append(box_loss(whitener, map_prediction, truth))
            # residual in P: P_model / P_hydro - 1 = (1 + S_model) / (1 + S_b) - 1 = (S_model - S_b) / (1 + S_b)
            if suite == MONEY_PLOT_SUITE:
                map_residuals.append((map_prediction - truth) / (1 + truth))     # P_model / P_hydro - 1, (16,)
                zero_residuals.append((zero_shot - truth) / (1 + truth))         # P_model / P_hydro - 1, (16,)
                true_values.append(truth)
            if suite == box_suite and box == box_row:
                box_arrays = {"truth": truth, "zero_shot": zero_shot, "map": map_prediction,
                              "k": np.asarray(config.K_GRID), "suite": suite, "box_row": int(box)}
        # progress line: the last number_of_boxes entries of the lists are this suite's boxes
        number_of_boxes = int(complete.sum())
        print(f"  {suite}: {number_of_boxes} boxes, mean L_zero {np.mean(zero_losses[-number_of_boxes:]):.2f}, "
              f"mean L_map {np.mean(map_losses[-number_of_boxes:]):.3f}", flush=True)

    # k (h/Mpc) is stored with the arrays so that the figure scripts need not import the engine config
    loss_arrays = {"suite": np.array(suite_of_box), "L_zero": np.array(zero_losses), "L_map": np.array(map_losses)}
    band_arrays = {"residual": np.array(map_residuals), "residual_zero_shot": np.array(zero_residuals),
                   "truth": np.array(true_values), "k": np.asarray(config.K_GRID), "suite": MONEY_PLOT_SUITE}
    return loss_arrays, band_arrays, box_arrays


def main():
    '''
    Score one model on the C_fit engine and write its comparison summary (and, with --losses, the money-plot inputs).

    Returns
    -------
    None
    '''
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for directory in (COMPARISON_DIR, BANDS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    # the form, its suite blocks (with the C_fit covariances attached) and the four leave-one-suite-out fold fits
    number_of_nodes = VAN_DAALEN_NODES if MODEL_KEY == "VD" else None
    form            = form_from_submission(MODEL_KEY, submission_path_of_key(MODEL_KEY), number_of_nodes)
    blocks, _, _    = score_forms.build_blocks(form, config.REDSHIFTS)
    folds           = scoring.cross_suite_folds(form, blocks, config.REDSHIFTS)

    # evidence and ladder; p = number of linear plus nonlinear coefficients
    summary = ladder_summary(form, blocks, folds)
    summary["n_coeff"] = len(form.lin) + len(form.nl) if hasattr(form, "nl") else None
    # losses and money-plot inputs at the ladder's selected set R
    if WITH_LOSSES:
        loss_arrays, band_arrays, box_arrays = losses_and_money_plot(form, blocks, folds, summary["marginalized"])
        summary["L_zero"]  = float(np.mean(loss_arrays["L_zero"]))     # mean over all held-out boxes (not per suite)
        summary["L_map"]   = float(np.mean(loss_arrays["L_map"]))
        summary["n_boxes"] = int(len(loss_arrays["L_map"]))
        np.savez(COMPARISON_DIR / f"{MODEL_KEY}.npz", **loss_arrays)
        np.savez(BANDS_DIR / f"{MODEL_KEY}.npz", **band_arrays)
        np.savez(PREDICTIONS_DIR / f"{MODEL_KEY}.npz", **box_arrays)
        print(f"{MODEL_KEY}: L_zero {summary['L_zero']:.2f}, L_map {summary['L_map']:.3f} over {summary['n_boxes']} boxes",
              flush=True)
    (COMPARISON_DIR / f"{MODEL_KEY}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
