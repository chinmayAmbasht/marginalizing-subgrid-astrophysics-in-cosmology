"""Restricted per-box MAP losses for every equation in the PRX tables.

The engine's L_MAP and chi^2_nu (p_engine_cfit.final_map_loss, chi2_one_suite) refit all p coefficients of every
held-out box (p_engine_cfit.box_map). The paper
marginalizes only the set R chosen by the ladder, with the other coefficients at their conditional prior mean given c_R
(Eq. eq:conditional_mean, as in log Z_cross). For one equation and each leave-one-suite-out fold, per complete held-out box:
    zero-shot      S at the fold prior mean                                   -> L_0,b   (unchanged; regression check)
    restricted MAP c_R refitted under N(mu_R, Sigma_RR) x the box's C_fit likelihood, the others at their conditional
                   mean (p_engine_cfit.restricted_box_map)                    -> L_MAP,b = r^T [C_fit,b^(-j)]^-1 r
    chi^2_b        the same whitened sum at the restricted MAP, nu_b = 16 - M degrees of freedom (M = |R|)
Per suite: mean L_0, mean L_MAP, chi^2_nu = sum chi^2_b / sum nu_b. Pooled: the mean over the four suites (as the tables).

Keys:  T## (loop trial), S# (seed), VD, C_c##, U_c## (PySR, ablation/A1/subs), G### (seed grammar, ablation_cfit/A3/subs).
R:     the trial's ladder selection (trial_state.yaml), the seed's (stage0), or the comparison / ablation summary.
Output: cfit_engine/out/restricted_rescore/<key>.json
Ladder step (optional second argument M, T## and S# only): R is the set of size M on the form's promotion ladder instead of its selected set,
written to out/restricted_rescore_M<M>/<key>.json. The ladders stop at M = 2.
Run (from the repository root):  PK_NPAR=1 PYTHONPATH=.:base_engine python cfit_engine/restricted_rescore_cfit.py T59 [2]

Inputs, read from this folder and shipped with it: the records of the C_fit loop run this script was written for
(harness/trial_state.yaml and submissions/; its T## are not the trials of the per-box loop in agentic_loop/), the
Stage 0 records of the seeds (stage0/), the comparator summaries (out/model_comparison/), the ablation summary
(out/ablation_cfit.json) and the seed and seed-grammar submissions (Base/sub/, ablation_cfit/A3/subs/). The PySR
equations are read from ablation/A1/subs/ at the repository root.
perbox_evidence/per_box_evidence.py imports stored_record, ladder_set and submission_path from this module.

Output json keys: key, marginalized (R), M, n_coeff (p), dof_per_box (16 - M), suites (per suite: n_boxes, L_zero,
L_map, chi2_nu), the pooled L_zero, L_map and chi2_nu, stored_L_zero, ladder_logZ_cross, L_zero_check, seconds.
"""
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

#####################################################################
# Settings (set before the engine is imported: it reads them at import)
#####################################################################
RUN_DIR     = Path(__file__).resolve().parent                     # cfit_engine/
MODEL_KEY   = sys.argv[1]                                         # e.g. T59
LADDER_M    = int(sys.argv[2]) if len(sys.argv) > 2 else None   # size of the ladder set to score; None: selected set
# engine scratch folder, under the repository's git-ignored cache/ folder; the fold fits do not depend on R
CACHE_DIR   = RUN_DIR.parent / "cache" / "cfit_rescore" / MODEL_KEY
# engine registry folder and freeze file (see model_comparison_cfit.py); set here first, so the defaults that
# model_comparison_cfit sets with setdefault at its import do not apply; set PK_NS_DIR or PK_FROZEN in the environment
# to put them elsewhere
os.environ.setdefault("PK_NS_DIR", str(CACHE_DIR / "ns"))
os.environ.setdefault("PK_FROZEN", str(CACHE_DIR / "frozen.jsonl"))
os.environ.setdefault("PK_NPAR", "1")
sys.path.insert(0, str(RUN_DIR))

import numpy as np
import yaml

import model_comparison_cfit as comparison   # installs the C_fit engine
import p_engine_cfit
import core.common.config as config
import core.engine.scoring as scoring
import core.run.score_forms as score_forms

#####################################################################
# Settings
#####################################################################
OUTPUT_DIR        = RUN_DIR / "out" / ("restricted_rescore" if LADDER_M is None else f"restricted_rescore_M{LADDER_M}")
TRIAL_STATE_FILE  = RUN_DIR / "harness" / "trial_state.yaml"
STAGE0_FILE       = RUN_DIR / "stage0" / "stage0_evidence.json"
STAGE0_SHARDS     = ("shard_0", "shard_1", "shard_2")   # stage-0 runs that hold the seeds' ladders
ABLATION_FILE     = RUN_DIR / "out" / "ablation_cfit.json"
GRAMMAR_SUB_DIR   = RUN_DIR / "ablation_cfit" / "A3" / "subs"
NUMBER_OF_WORKERS = int(os.environ.get("RESCORE_WORKERS", "4"))   # processes, one task per held-out suite
L_ZERO_TOLERANCE  = 1e-3          # relative agreement of the recomputed L_0 with the stored value (regression check)

# filled in main() before the workers fork, so they inherit the fitted folds
# (forms hold compiled sympy functions, which cannot be pickled and sent to a worker)
FORM         = None
FOLDS        = None
BLOCKS       = None
MARGINALIZED = None


def stored_record(key):
    '''
    The stored loop, seed, comparison or ablation record of one key: its marginalized set and its stored L_0.
    The sources are tried in this order: loop trials, seeds (Stage 0), model_comparison_cfit.py summaries, ablation
    summary.

    Parameters
    ----------

    key             ::   str
                         T##, S#, VD, C_c##, U_c## or G###


    Returns
    -------
    marginalized    :   list of str
                         names of the marginalized coefficients R

    stored_L_zero   :   float or None
                         L_0 averaged over the suites, as stored (None if not stored)
    '''
    # a loop trial
    trials = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
    for trial in trials:
        if trial["trial"] == key:
            return trial["marginalized"], trial["L_zero_shot"]

    # a seed: stage0_evidence.json maps the seed key to its Stage 0 candidate
    stage0 = json.loads(STAGE0_FILE.read_text())
    if key in stage0["seeds"]:
        candidate_key = stage0["seeds"][key]
        candidate     = next(row for row in stage0["candidates"] if row["key"] == candidate_key)
        return candidate["marginalized"], candidate["L_zero"]

    # a comparator scored by model_comparison_cfit.py (VD, C_c##, ...)
    comparison_file = comparison.COMPARISON_DIR / f"{key}.json"
    if comparison_file.exists():
        summary = json.loads(comparison_file.read_text())
        return summary["marginalized"], summary.get("L_zero")

    # an ablation arm's best equation (U_c##, G###): no stored L_0
    ablation_rows = json.loads(ABLATION_FILE.read_text())["rows"]
    for row in ablation_rows:
        if row["best"] == key:
            return row["marginalized"], None
    raise KeyError(f"no stored record for {key}")


def ladder_set(key, number_marginalized):
    '''
    The marginalized set of one size on the promotion ladder of a loop trial or a seed, and its log Z_cross.
    The step is taken from the recorded ladder whether or not it was promoted.

    Parameters
    ----------

    key                 ::   str
                             T## or S#

    number_marginalized ::   int
                             size M of the set


    Returns
    -------
    marginalized        :   list of str
                             names of the M marginalized coefficients on the ladder

    logZ_cross          :   float
                             log Z_cross of that ladder step (nats, all held-out boxes)
    '''
    # a loop trial: its ladder is in the loop records
    ladder = None
    trials = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
    for trial in trials:
        if trial["trial"] == key:
            ladder = trial["ladder"]

    # a seed: its ladder is in the trial records of the Stage 0 shard that scored its candidate
    # (key_of_trial.json maps each shard's trial ids to candidate keys)
    stage0 = json.loads(STAGE0_FILE.read_text())
    if key in stage0["seeds"]:
        stage0_key = stage0["seeds"][key]
        for shard in STAGE0_SHARDS:
            key_of_trial = json.loads((STAGE0_FILE.parent / shard / "key_of_trial.json").read_text())
            shard_trials = yaml.safe_load((STAGE0_FILE.parent / shard / "trial_state.yaml").read_text())["trials"]
            for trial in shard_trials:
                if key_of_trial[trial["trial"]] == stage0_key:
                    ladder = trial["ladder"]

    # the first ladder step whose set has M coefficients
    if ladder is None:
        raise KeyError(f"no ladder for {key}")
    for step in ladder:
        if len(step["R"]) == number_marginalized:
            return step["R"], step["logZ_cross"]
    raise KeyError(f"the ladder of {key} has no step with M = {number_marginalized}")


def submission_path(key):
    '''
    The submission json of one key (extends model_comparison_cfit.submission_path_of_key with U_c## and G###).

    Parameters
    ----------

    key             ::   str
                         model key


    Returns
    -------
    path            :   pathlib.Path
                         submission json (expr, lin, nl, roles, features)
    '''
    if key.startswith("U_"):
        return comparison.PYSR_DIR / f"{key}.json"
    if key.startswith("G"):
        return GRAMMAR_SUB_DIR / f"{key}.json"
    return comparison.submission_path_of_key(key)


def suite_task(suite):
    '''
    Zero-shot and restricted-MAP losses over the complete boxes of one held-out suite (a worker task).
    Reads the module globals FORM, FOLDS, BLOCKS and MARGINALIZED, which main() sets before the workers fork.

    Parameters
    ----------

    suite           ::   str
                         held-out suite


    Returns
    -------
    result          :   tuple
                         (suite, L_0 per box, L_MAP per box), each a list over the complete boxes
    '''
    fold  = FOLDS[suite]
    block = BLOCKS[suite]
    zero_losses = []
    map_losses  = []
    for box in np.where(p_engine_cfit.complete_boxes(block))[0]:
        whitener = block.final_whitener.for_box(box)
        truth    = block.y[box]
        zero_shot, map_prediction = comparison.predictions_of_box(FORM, fold, block, box, MARGINALIZED)
        # both losses are r^T [C_fit,b^(-j)]^-1 r, summed over the 16 k bins of the box
        zero_losses.append(comparison.box_loss(whitener, zero_shot, truth))
        map_losses.append(comparison.box_loss(whitener, map_prediction, truth))
    return suite, zero_losses, map_losses


def main():
    '''
    Fit the four folds of one equation, then its restricted per-box MAP losses and chi^2_nu, per suite and pooled.

    Returns
    -------
    None
    '''
    global FORM, FOLDS, BLOCKS, MARGINALIZED
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # R: the stored selected set, or the ladder step of size M when M is given
    MARGINALIZED, stored_L_zero = stored_record(MODEL_KEY)
    ladder_logZ = None
    if LADDER_M is not None:
        MARGINALIZED, ladder_logZ = ladder_set(MODEL_KEY, LADDER_M)
    # the form, its blocks with the C_fit covariances and the four fold fits (Stage 1 and the Stage-2 prior)
    number_of_nodes = comparison.VAN_DAALEN_NODES if MODEL_KEY == "VD" else None
    FORM         = comparison.form_from_submission(MODEL_KEY, submission_path(MODEL_KEY), number_of_nodes)
    BLOCKS, _, _ = score_forms.build_blocks(FORM, config.REDSHIFTS)
    FOLDS        = scoring.cross_suite_folds(FORM, BLOCKS, config.REDSHIFTS)
    number_free  = len(MARGINALIZED)
    dof_per_box  = config.N_K * len(config.REDSHIFTS) - number_free        # nu_b = 16 - M
    print(f"{MODEL_KEY}: folds fitted in {time.time() - start:.0f} s; R = {MARGINALIZED}", flush=True)

    # one worker per held-out suite; "fork" so the workers inherit the globals set above
    with multiprocessing.get_context("fork").Pool(min(NUMBER_OF_WORKERS, len(FOLDS))) as pool:
        results = pool.map(suite_task, list(FOLDS))

    #####################################################################
    # Per suite, then the mean over suites (as the tables)
    #####################################################################
    summary = {"key": MODEL_KEY, "marginalized": MARGINALIZED, "M": number_free, "n_coeff": FORM.n_coeff,
               "dof_per_box": dof_per_box, "suites": {}}
    for suite, zero_losses, map_losses in results:
        number_of_boxes = len(map_losses)
        chi2_nu         = float(np.sum(map_losses)) / (dof_per_box * number_of_boxes)   # chi^2_b = L_MAP,b
        summary["suites"][suite] = {"n_boxes": number_of_boxes, "L_zero": float(np.mean(zero_losses)),
                                    "L_map": float(np.mean(map_losses)), "chi2_nu": chi2_nu}

    # pooled values: an unweighted mean of the four suite values (each suite weighs the same)
    suite_values = summary["suites"].values()
    summary["L_zero"]  = float(np.mean([values["L_zero"] for values in suite_values]))
    summary["L_map"]   = float(np.mean([values["L_map"] for values in suite_values]))
    summary["chi2_nu"] = float(np.mean([values["chi2_nu"] for values in suite_values]))
    summary["stored_L_zero"] = stored_L_zero
    summary["ladder_logZ_cross"] = ladder_logZ          # None unless a ladder step was scored
    # regression check: L_0 does not depend on R, so it must match the stored value
    if stored_L_zero is not None:
        relative_difference = abs(summary["L_zero"] / stored_L_zero - 1.0)
        summary["L_zero_check"] = relative_difference < L_ZERO_TOLERANCE
        print(f"{MODEL_KEY}: L_0 {summary['L_zero']:.3f} vs stored {stored_L_zero:.3f} "
              f"({'ok' if summary['L_zero_check'] else 'MISMATCH'})", flush=True)
    summary["seconds"] = round(time.time() - start)

    (OUTPUT_DIR / f"{MODEL_KEY}.json").write_text(json.dumps(summary, indent=1))
    print(f"{MODEL_KEY}: restricted L_MAP {summary['L_map']:.3f}, chi2_nu {summary['chi2_nu']:.3f} "
          f"(nu = {dof_per_box}), {summary['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
