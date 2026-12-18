"""Held-out fits for the PRX appendix on the C_fit engine (rows = the forms of Table III: T59, T23, S2, C_c14, VD).

A port of ctol/heldout_fits_survey.py (not part of this release) to p_engine_cfit.py through model_comparison_cfit.py.
For one model and each
of the four leave-one-suite-out folds:
    representative boxes   three complete held-out boxes at the 10th, 50th and 90th percentiles of S(k = 9.92 h/Mpc)
                           (as ML4PS), with S, the zero-shot prediction at the Stage-2 fold prior mean and the per-box
                           MAP (fold prior times the box's C_fit likelihood)
    suite losses           L_zero and L_map = r^T [C_fit,b^(-j)]^-1 r, r = Delta S, averaged over every complete box of
                           the held-out suite
The per-box MAP refits only the form's marginalized coefficients R (model_comparison_cfit.predictions_of_box).

Output: cfit_engine/out/heldout_fits/<key>.npz (k; per suite: box rows, S, zero-shot, MAP of the three boxes, and
L_zero and L_map of every complete box) and
<key>.json (rank or comparator name, p, marginalized coefficients, per-suite mean L_zero and L_map, box rows).
figs/heldout_fits/fig_heldout_fits_cfit.py draws the appendix figure from these two files; the paper's version of the
figure (paper_figures/heldout_fits/fig_heldout_fits_v4.py) draws from staged files in the same format.
The loop and Stage 0 records this script reads (harness/trial_state.yaml, stage0/stage0_evidence.json) are those of the
C_fit loop run it was written for (its T## are not the trials of the per-box loop in agentic_loop/); they ship in this
folder, as do the outputs of the six models of the figure (out/heldout_fits/).
Run (from the repository root), one process per model:
    PK_NPAR=1 PYTHONPATH=.:base_engine python cfit_engine/heldout_fits_cfit.py T59
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Settings (set before the engine is imported: it reads them at import)
#####################################################################
RUN_DIR     = Path(__file__).resolve().parent                     # cfit_engine/
REPOSITORY_ROOT = RUN_DIR.parent                                      # the repository root
MODEL_KEY   = sys.argv[1]                                         # e.g. T59
CACHE_DIR   = REPOSITORY_ROOT / "cache" / "cfit_heldout" / MODEL_KEY   # engine scratch folder (git-ignored cache/)
# engine registry folder and freeze file (see model_comparison_cfit.py); set before its import, so they win; set
# PK_NS_DIR or PK_FROZEN in the environment to put them elsewhere
os.environ.setdefault("PK_NS_DIR", str(CACHE_DIR / "ns"))
os.environ.setdefault("PK_FROZEN", str(CACHE_DIR / "frozen.jsonl"))
os.environ.setdefault("PK_NPAR", "1")
sys.path.insert(0, str(RUN_DIR))

import numpy as np
import yaml

import model_comparison_cfit as comparison   # installs the C_fit engine; reads MODEL_KEY from sys.argv[1] as well
import p_engine_cfit
import core.common.config as config
import core.engine.scoring as scoring
import core.run.score_forms as score_forms

#####################################################################
# Settings
#####################################################################
TRIAL_STATE_FILE = RUN_DIR / "harness" / "trial_state.yaml"
STAGE0_FILE      = RUN_DIR / "stage0" / "stage0_evidence.json"
OUTPUT_DIR       = RUN_DIR / "out" / "heldout_fits"
PERCENTILES      = (10, 50, 90)          # of S at the last bin: strongly, moderately and weakly suppressed boxes
LAST_BIN         = -1                    # k = 9.92 h/Mpc
COMPARATOR_NAMES = {"VD": "van Daalen+20 (refit)", "C_c14": "Constrained SR"}   # row names of the non-loop rows


def rank_and_marginalized(key):
    '''
    Rank among the 65 forms of the loop (by log Z_cross) and the marginalized coefficients, from the loop records for a
    trial or seed and from model_comparison_cfit.py for a comparator.
    The ranked forms are the loop trials plus the seed forms.

    Parameters
    ----------

    key             ::   str
                         T##, S#, VD or C_c##


    Returns
    -------
    rank            :   int or None
                         1 = best; None for a comparator

    marginalized    :   list of str
                         names of the marginalized coefficients
    '''
    # one record (with logZ_cross and marginalized) per loop trial and per seed
    record_of_label = {trial["trial"]: trial for trial in yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]}
    stage0 = json.loads(STAGE0_FILE.read_text())
    candidate_of_key = {candidate["key"]: candidate for candidate in stage0["candidates"]}
    for seed, candidate_key in stage0["seeds"].items():
        record_of_label[seed] = candidate_of_key[candidate_key]
    # a comparator has no rank; its R comes from its model_comparison_cfit.py summary
    if key not in record_of_label:
        marginalized = json.loads((comparison.COMPARISON_DIR / f"{key}.json").read_text())["marginalized"]
        return None, marginalized
    # rank 1 = the highest log Z_cross
    ranked = sorted(record_of_label, key=lambda label: record_of_label[label]["logZ_cross"], reverse=True)
    return ranked.index(key) + 1, record_of_label[key]["marginalized"]


def representative_boxes(block):
    '''
    The complete boxes closest to the 10th, 50th and 90th percentiles of S at the last k bin.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of one held-out suite


    Returns
    -------
    rows            :   list of int
                         block rows of the three boxes, strongest suppression first
    '''
    # S < 0 is suppression, so the 10th percentile of S is the strongly suppressed box
    complete_rows   = np.where(p_engine_cfit.complete_boxes(block))[0]
    last_bin_values = block.y[complete_rows, LAST_BIN]

    # np.percentile interpolates between boxes, so take the box whose S is closest to each target value
    rows = []
    for percentile in PERCENTILES:
        target  = np.percentile(last_bin_values, percentile)
        closest = int(np.argmin(np.abs(last_bin_values - target)))
        rows.append(int(complete_rows[closest]))
    return rows


def suite_mean_losses(form, fold, block, free_names):
    '''
    Mean zero-shot and per-box MAP losses r^T [C_fit,b^(-j)]^-1 r over every complete box of one held-out suite.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    fold            ::   core.engine.evidence.FoldFit
                         fold fit of this held-out suite

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of the held-out suite

    free_names      ::   list
                         the form's marginalized coefficients R (only these are refitted per box)


    Returns
    -------
    zero_losses     :   numpy.ndarray
                         1d array, L_zero of every complete box (its mean is the suite's L_zero)

    map_losses      :   numpy.ndarray
                         1d array, L_map of every complete box
    '''
    zero_losses = []
    map_losses  = []
    for box in np.where(p_engine_cfit.complete_boxes(block))[0]:
        whitener = block.final_whitener.for_box(box)
        zero_shot, map_prediction = comparison.predictions_of_box(form, fold, block, box, free_names)
        zero_losses.append(comparison.box_loss(whitener, zero_shot, block.y[box]))
        map_losses.append(comparison.box_loss(whitener, map_prediction, block.y[box]))
    return np.array(zero_losses), np.array(map_losses)


def main():
    '''
    Fit the four folds of one model, then store the representative boxes and the per-suite mean losses.

    Returns
    -------
    None
    '''
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # the form, its blocks with the C_fit covariances, the four fold fits, and its rank and R from the records
    number_of_nodes = comparison.VAN_DAALEN_NODES if MODEL_KEY == "VD" else None
    form            = comparison.form_from_submission(MODEL_KEY, comparison.submission_path_of_key(MODEL_KEY), number_of_nodes)
    blocks, _, _    = score_forms.build_blocks(form, config.REDSHIFTS)
    folds           = scoring.cross_suite_folds(form, blocks, config.REDSHIFTS)
    rank, marginalized = rank_and_marginalized(MODEL_KEY)

    # npz arrays are keyed "<suite>__<quantity>"; k is in h/Mpc
    arrays  = {"k": np.asarray(config.K_GRID)}
    summary = {"key": MODEL_KEY, "rank": rank, "name": COMPARATOR_NAMES.get(MODEL_KEY),
               "n_coeff": len(form.lin) + len(form.nl), "marginalized": marginalized,
               "percentiles": list(PERCENTILES), "suites": {}}
    for suite, fold in folds.items():
        # the fold keyed by this suite holds it out
        block = blocks[suite]
        rows  = representative_boxes(block)

        # S, zero-shot and restricted-MAP prediction at the three representative boxes
        truths, zero_shots, map_predictions = [], [], []
        for box in rows:
            zero_shot, map_prediction = comparison.predictions_of_box(form, fold, block, box, marginalized)
            truths.append(block.y[box])
            zero_shots.append(zero_shot)
            map_predictions.append(map_prediction)

        # losses over every complete box of the suite (not only the three shown)
        zero_losses, map_losses = suite_mean_losses(form, fold, block, marginalized)
        mean_zero_loss = float(np.mean(zero_losses))
        mean_map_loss  = float(np.mean(map_losses))
        arrays[f"{suite}__rows"]  = np.array(rows)
        arrays[f"{suite}__truth"] = np.array(truths)              # (3, 16)
        arrays[f"{suite}__zs"]    = np.array(zero_shots)          # (3, 16)
        arrays[f"{suite}__map"]   = np.array(map_predictions)     # (3, 16)
        arrays[f"{suite}__L_zero_boxes"] = zero_losses            # (complete boxes,), per-box losses
        arrays[f"{suite}__L_map_boxes"]  = map_losses
        summary["suites"][suite] = {"rows": rows, "S_last_bin": [float(truth[LAST_BIN]) for truth in truths],
                                    "L_zero": mean_zero_loss, "L_map": mean_map_loss}
        print(f"{MODEL_KEY} {suite}: L_zero {mean_zero_loss:.1f}, L_map {mean_map_loss:.2f}", flush=True)

    np.savez(OUTPUT_DIR / f"{MODEL_KEY}.npz", **arrays)
    (OUTPUT_DIR / f"{MODEL_KEY}.json").write_text(json.dumps(summary, indent=1))
    print(OUTPUT_DIR / f"{MODEL_KEY}.npz")


if __name__ == "__main__":
    main()
