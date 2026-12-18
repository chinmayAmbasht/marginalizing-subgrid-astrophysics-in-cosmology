"""Post-loop analysis of one form on a compute node: every number the tables and figures need, for both priors.

Steps (each skipped if its output exists; the fold fits are cached per key, so a rerun is cheap):
  gaussian     per-box ladder under the fold prior N(mu, Sigma), walking the full path to |R| = 2 (the best set of each
               size M = 0, 1, 2 is scored; the selected R follows the promotion rule)    -> out/per_box_gaussian/<key>
  logz_cross   log Z_cross with its forward ladder (model_comparison_cfit.ladder_summary), a hidden diagnostic
                                                                                          -> out/logz_cross/<key>.json
  flat         per-box ladder under the flat prior (flat_per_box.py): bounds from the training boxes, the other
               coefficients at mu_O, the same rules and path                              -> out/per_box_flat/<key>
  predictions  zero-shot and per-box MAP predictions of every held-out box (box_predictions.py) at
                 Gaussian: the per-box R, each path set M = 1, 2, and the log Z_cross R;
                 flat:     the flat R and each path set M = 1, 2 (M = 0 is the Gaussian one: both predict at mu);
               per set: losses (L_0, L_MAP, chi^2_nu, fractional error) -> out/losses/<key>__<prior>__<set>.json, per-box
               arrays -> out/box_losses/, representative examples -> out/heldout_fits/; for the selected sets also the
               money-plot bands -> out/money_plot_bands/ and the full predictions -> out/predictions/ (float32).
Checks written into the outputs: sum_b log Z_b({}) against log Z_cross({}) of the same folds; flat({}) = Gaussian({}).
Keys: T## (this loop: harness/trial_state.yaml), S#, VD, C_c##, U_c##, G### (the v3 resolver, restricted_rescore_cfit).
Environment (optional): V4_ANALYSIS_OUTPUT (default <track>/analysis/out), V4_CACHE_ROOT (default <track>/cache),
V4_WORKERS (default 8), PK_NPAR (default 4), V4_TEST_BOXES_PER_SUITE (reduced test runs only, see below).
Run (from the repository root):  python agentic_loop/analysis/analyse_form.py <key> [--steps gaussian,flat,...]

All steps of one form take about 30 minutes on 8 cores (./reproduce.sh score <key> runs the gaussian and flat steps
into rescored/). To check that the script runs, write to a folder of your own, with one worker and every step after
the fold fits restricted to the first 20 complete boxes of each suite (10-20 minutes on one core):
    export PYTHONPATH=.:base_engine
    V4_ANALYSIS_OUTPUT=cache/test_analysis V4_CACHE_ROOT=cache/test_cache V4_WORKERS=1 PK_NPAR=1 \
    V4_TEST_BOXES_PER_SUITE=20 python agentic_loop/analysis/analyse_form.py S1
The outputs of such a run carry "test_boxes_per_suite" and cannot be compared with the shipped ones.

Where it sits: run_analysis_node.sh runs this script once per key of analysis/forms_v4.txt (written by
make_forms_list.py). Its outputs in analysis/out/ are read by check_analysis.py, plot_heldout_fits_v4.py and the table
and figure scripts of paper_figures/.

Notation: "hidden" above means that log Z_cross was not shown to the agents during the loop. Each <key>.json written
last marks its step as done, so an interrupted run resumes at the first missing step. In file names a set R is written
as its coefficient names joined by "+", and R = {} as "none".
"""
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
ANALYSIS_DIR = Path(__file__).resolve().parent         # agentic_loop/analysis/
TRACK_DIR    = ANALYSIS_DIR.parent                     # agentic_loop/
REPOSITORY_ROOT  = TRACK_DIR.parent                        # the repository root
MODEL_KEY    = sys.argv[1]                             # the form to analyse, e.g. T64, S3, VD, U_c18
ALL_STEPS    = ("gaussian", "logz_cross", "flat", "predictions")
# --steps a,b,... runs only the named steps (in the fixed order of main()); by default all of them.
STEPS        = sys.argv[sys.argv.index("--steps") + 1].split(",") if "--steps" in sys.argv else list(ALL_STEPS)
OUTPUT_ROOT  = Path(os.environ.get("V4_ANALYSIS_OUTPUT", ANALYSIS_DIR / "out"))
CACHE_ROOT   = Path(os.environ.get("V4_CACHE_ROOT", TRACK_DIR / "cache"))
CACHE_DIR    = CACHE_ROOT / "analysis" / MODEL_KEY      # one engine cache per key, so parallel forms never share files
# The engine reads these two variables at import (see v4_engine.py): its cache folder and its freeze file.
os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")
os.environ.setdefault("PK_NPAR", "4")                  # the four folds fitted in parallel
sys.path.insert(0, str(TRACK_DIR))                     # so that v4_engine and the other loop modules import

import numpy as np                       # noqa: E402
import yaml                              # noqa: E402

import v4_engine                         # noqa: E402  installs the engine
import per_box_ladder                    # noqa: E402
import flat_per_box                      # noqa: E402
import box_predictions                   # noqa: E402

config        = v4_engine.config
evidence      = v4_engine.evidence
comparison    = v4_engine.comparison

#####################################################################
# Settings
#####################################################################
NUMBER_OF_WORKERS   = int(os.environ.get("V4_WORKERS", "8"))      # per-box worker processes
TRIAL_STATE_FILE    = Path(os.environ.get("V4_HARNESS_DIR", TRACK_DIR / "harness")) / "trial_state.yaml"
TEST_FORMS_DIR      = TRACK_DIR / "stage0" / "test_forms"            # forms of the first test run (closed to agents)
EMPTY_SET_TOLERANCE = 0.06               # nats, as per_box_evidence.py
# Reduced test runs only: every step after the fold fits uses only the first TEST_BOXES_PER_SUITE complete boxes of each
# suite (v4_engine.restrict_per_box_steps_to_first_boxes). 0, the default, uses every complete box.
TEST_BOXES_PER_SUITE = int(os.environ.get("V4_TEST_BOXES_PER_SUITE", "0"))
# Output folder (under OUTPUT_ROOT) of each step that writes a <key>.json.
FOLDER_OF_STEP      = {"gaussian": "per_box_gaussian", "flat": "per_box_flat", "logz_cross": "logz_cross"}


def submission_of_key(key):
    '''
    The submission json of one key: a trial of this loop from its record, any other key from the v3 resolver.

    Parameters:
        key :: str -- T## (this loop), S#, VD, C_c##, U_c## or G###; a form in stage0/test_forms/ first

    Returns:
        path :: pathlib.Path -- submission (expr, lin, nl, roles, features)
    '''
    # A form of the first test run, which ran before the comparison inputs existed, takes precedence.
    test_form = TEST_FORMS_DIR / f"{key}.json"
    if test_form.exists():
        return test_form
    # A trial of this loop: its record in trial_state.yaml names its submission file (relative to the repository).
    if key.startswith("T"):
        trials = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
        record = next(trial for trial in trials if trial["trial"] == key)
        return REPOSITORY_ROOT / record["submission"]
    # Seeds, van Daalen+20, symbolic-regression and seed-grammar forms: the resolver of cfit_engine.
    return v4_engine.restricted_rescore.submission_path(key)


def output_path(step):
    '''
    The json output that marks one step of this key as done.

    Parameters:
        step :: str -- gaussian, logz_cross or flat

    Returns:
        path :: pathlib.Path -- OUTPUT_ROOT/<step folder>/<key>.json
    '''
    return OUTPUT_ROOT / FOLDER_OF_STEP[step] / f"{MODEL_KEY}.json"


def write_ladder(step, ladder, form, names, extra):
    '''
    Write one per-box ladder in the format of per_box_evidence.py (json summary + npz of log Z_b per box and set).

    Parameters:
        step   :: str                    -- gaussian or flat
        ladder :: dict                   -- output of per_box_ladder.forward_ladder
        form   :: core.engine.forms.Form -- the form
        names  :: list                   -- its coefficients in Stage-2 order
        extra  :: dict                   -- further fields (checks, timing)

    Returns:
        None :: NoneType -- writes <key>.npz and <key>.json to OUTPUT_ROOT/<step folder>/
    '''
    folder = OUTPUT_ROOT / FOLDER_OF_STEP[step]
    folder.mkdir(parents=True, exist_ok=True)
    scores   = ladder["scores"]
    selected = tuple(ladder["selected_R"])
    # Number of complete held-out boxes over the four folds (3726 for every form); used for the per-box score.
    number_of_boxes = sum(len(values) for values in scores[()]["boxes"].values())

    # The score of the form is the total log Z_box of its selected set, in nats; score_per_box divides by the boxes.
    summary = {"key": MODEL_KEY, "prior": step, "coefficients": names,
               "n_coeff": form.n_coeff, "n_boxes": number_of_boxes, "selected_R": list(selected),
               "score": scores[selected]["total"], "score_per_box": scores[selected]["total"] / number_of_boxes,
               "path": ladder["path"], "ladder": ladder["steps"], "sets": per_box_ladder.sets_summary(scores), **extra}
    # a reduced test run is marked, so that its scores are never mistaken for full ones
    if TEST_BOXES_PER_SUITE > 0:
        summary["test_boxes_per_suite"] = TEST_BOXES_PER_SUITE
    np.savez(folder / f"{MODEL_KEY}.npz", **per_box_ladder.box_arrays(scores))
    # default=float turns numpy scalars into json numbers.
    (folder / f"{MODEL_KEY}.json").write_text(json.dumps(summary, indent=1, default=float))       # written last: done
    print(f"{MODEL_KEY} {step}: selected {list(selected)}, score {summary['score']:.1f} "
          f"({summary['score_per_box']:.3f}/box)", flush=True)


def empty_set_log_z_cross(form, folds, blocks):
    '''
    log Z_cross({}) of the same folds, which sum_b log Z_b({}) must reproduce.

    With no coefficient marginalized, every held-out box is predicted at the fold mean mu and the box likelihoods are
    independent, so the sum of the per-box evidences equals the engine's held-out evidence of the whole suite.

    Parameters:
        form   :: core.engine.forms.Form -- the form
        folds  :: dict                   -- held-out suite -> FoldFit
        blocks :: dict                   -- suite -> SuiteBlock

    Returns:
        log_z :: float -- log Z_cross({}) summed over the four folds, nats
    '''
    log_z = 0.0
    for suite, fold in folds.items():
        # [] is R = {}; check_conv=False skips the quadrature convergence check, which R = {} does not need.
        log_z += evidence.logZ_pred(form, fold, blocks[suite], [], config.REDSHIFTS, check_conv=False)["logZ"]
    return float(log_z)


def prediction_sets():
    '''
    The (prior, R, selected) triples to predict at, from the ladders and the log Z_cross record written before.

    Parameters:
        none

    Returns:
        sets :: list -- (prior, R as a tuple, whether it is a selected set), without duplicates
    '''
    gaussian   = json.loads(output_path("gaussian").read_text())
    flat       = json.loads(output_path("flat").read_text())
    logz_cross = json.loads(output_path("logz_cross").read_text())

    # Selected sets (per-box Gaussian, log Z_cross, per-box flat) and every set on the walked paths.
    sets = [("gaussian", tuple(gaussian["selected_R"]), True), ("gaussian", tuple(logz_cross["marginalized"]), True)]
    sets += [("gaussian", tuple(marginalized), False) for marginalized in gaussian["path"]]
    sets += [("flat", tuple(flat["selected_R"]), True)]
    sets += [("flat", tuple(marginalized), False) for marginalized in flat["path"] if marginalized]

    # Remove duplicates; a set that appears both as a path set and as a selected set counts as selected.
    unique = {}
    for prior, marginalized, selected in sets:
        if prior == "flat" and not marginalized:
            prior = "gaussian"                         # both priors predict R = {} at the fold mean
        unique[(prior, marginalized)] = unique.get((prior, marginalized), False) or selected
    return [(prior, marginalized, selected) for (prior, marginalized), selected in unique.items()]


def stored_flat_bounds(marginalized):
    '''
    The flat-prior bounds of one set as the flat step stored them (out/per_box_flat/<key>.json), so that the
    predictions use exactly the bounds of the evidence.

    Parameters:
        marginalized :: tuple -- the set R (scored by the flat ladder)

    Returns:
        bounds :: dict -- (held-out suite, R) -> (lower, upper), 1d arrays over R, in the units of the coefficients
    '''
    stored = json.loads(output_path("flat").read_text())["sets"][per_box_ladder.set_name(marginalized)]["bounds"]
    bounds = {}
    for suite, values in stored.items():
        bounds[(suite, marginalized)] = (np.array(values["lower"]), np.array(values["upper"]))
    return bounds


def write_predictions(pool, form, prior, marginalized, selected, bounds_store):
    '''
    Predictions, losses and figure arrays of one set under one prior.

    Parameters:
        pool         :: multiprocessing.Pool   -- workers
        form         :: core.engine.forms.Form -- the form
        prior        :: str                    -- gaussian or flat
        marginalized :: tuple                  -- the set R
        selected     :: bool                   -- also write the money-plot bands and the full predictions
        bounds_store :: dict                   -- (held-out suite, R) -> (lower, upper) of the flat prior

    Returns:
        None :: NoneType -- writes the files listed in the module docstring; returns at once if the loss file exists
    '''
    # The loss file is written last, so its presence means this set is done.
    stem      = f"{MODEL_KEY}__{prior}__{per_box_ladder.set_name(marginalized) or 'none'}"
    loss_file = OUTPUT_ROOT / "losses" / f"{stem}.json"
    if loss_file.exists():
        return
    for folder in ("losses", "box_losses", "heldout_fits", "money_plot_bands", "predictions"):
        (OUTPUT_ROOT / folder).mkdir(parents=True, exist_ok=True)

    # Predict every complete held-out box: zero-shot (coefficients at the fold mean) and per-box MAP over c_R.
    # arrays holds per-box rows: truth, zero_shot and map of shape (n_boxes, 16), and L_zero, L_map, at_bound, ...
    start  = time.time()
    arrays = box_predictions.predict_all_boxes(pool, list(marginalized), prior, bounds_store)
    summary = box_predictions.loss_summary(MODEL_KEY, form, list(marginalized), prior, arrays)
    band_arrays, example_arrays = box_predictions.figure_arrays(arrays)

    # Fractional error of the MAP prediction of each box: (S_map - S_true) / (1 + S_true) = P_model/P_hydro - 1,
    # root mean square over the 16 k nodes. Shape (n_boxes,).
    fractional_map = np.sqrt(np.mean(((arrays["map"] - arrays["truth"]) / (1 + arrays["truth"])) ** 2, axis=1))

    # Per-box losses, and the representative example boxes of each suite.
    np.savez(OUTPUT_ROOT / "box_losses" / f"{stem}.npz", suite=arrays["suite"], box_row=arrays["box_row"],
             L_zero=arrays["L_zero"], L_map=arrays["L_map"], fractional_rms=fractional_map,
             at_bound=arrays["at_bound"])
    np.savez(OUTPUT_ROOT / "heldout_fits" / f"{stem}.npz", **example_arrays)

    # Selected sets only: the money-plot bands and the full predictions (float32 to halve the file size).
    if selected:
        np.savez(OUTPUT_ROOT / "money_plot_bands" / f"{stem}.npz", **band_arrays)
        np.savez_compressed(OUTPUT_ROOT / "predictions" / f"{stem}.npz", suite=arrays["suite"],
                            box_row=arrays["box_row"], zero_shot=arrays["zero_shot"].astype(np.float32),
                            map=arrays["map"].astype(np.float32))
    summary["seconds"] = round(time.time() - start)
    loss_file.write_text(json.dumps(summary, indent=1))                                          # written last: done
    print(f"{MODEL_KEY} {prior} R {list(marginalized)}: L_MAP {summary['L_map']:.3f}, chi2_nu {summary['chi2_nu']:.3f}, "
          f"fractional rms {100 * summary['fractional_rms_median']:.2f} % ({summary['seconds']} s)", flush=True)


def main():
    '''
    Fit the folds of one form and run the analysis steps that are not done yet.

    Parameters:
        none (the key and the steps come from the command line, see the module docstring)

    Returns:
        None :: NoneType
    '''
    #####################################################################
    # Fit the four leave-one-suite-out folds of the form
    #####################################################################
    start = time.time()
    v4_engine.check_engine()
    # van Daalen+20 is evaluated on its own k nodes; every other form uses the default nodes (None).
    number_of_nodes = v4_engine.VAN_DAALEN_NODES if MODEL_KEY == "VD" else None
    form            = comparison.form_from_submission(MODEL_KEY, submission_of_key(MODEL_KEY), number_of_nodes)
    blocks, folds   = v4_engine.fit_form(form)
    names           = list(next(iter(folds.values())).coeff_order)        # the same order in every fold
    print(f"{MODEL_KEY}: folds fitted ({time.time() - start:.0f} s); coefficients {names}", flush=True)

    # Reduced test runs only: restrict every later step to the first boxes of each suite.
    if TEST_BOXES_PER_SUITE > 0:
        v4_engine.restrict_per_box_steps_to_first_boxes(TEST_BOXES_PER_SUITE)
        print(f"{MODEL_KEY}: TEST RUN, every step on the first {TEST_BOXES_PER_SUITE} complete boxes of each suite",
              flush=True)

    # Hand the fitted folds to the per-box modules, then fork the workers so that they inherit them.
    v4_engine.install_fitted(form, folds, blocks)
    bounds_store = {}           # (held-out suite, R) -> (lower, upper) flat-prior bounds, filled by the flat scorer
    with multiprocessing.get_context("fork").Pool(NUMBER_OF_WORKERS) as pool:
        #####################################################################
        # Step gaussian: per-box ladder under the fold prior, full path
        #####################################################################
        gaussian_scores = None
        if "gaussian" in STEPS and not output_path("gaussian").exists():
            step_start = time.time()
            ladder     = per_box_ladder.forward_ladder(per_box_ladder.gaussian_scorer(pool), names, walk_full_path=True,
                                                       log_prefix=f"{MODEL_KEY} gaussian: ")
            # Check: sum_b log Z_b({}) must reproduce log Z_cross({}) of the same folds.
            empty_log_z_cross = empty_set_log_z_cross(form, folds, blocks)
            gaussian_scores   = ladder["scores"]
            write_ladder("gaussian", ladder, form, names,
                         {"logZ_cross_empty": empty_log_z_cross,
                          "empty_set_check": bool(abs(gaussian_scores[()]["total"] - empty_log_z_cross)
                                                  < EMPTY_SET_TOLERANCE),
                          "seconds": round(time.time() - step_start)})

        #####################################################################
        # Step logz_cross: the shared-coefficient evidence and its ladder (diagnostic)
        #####################################################################
        if "logz_cross" in STEPS and not output_path("logz_cross").exists():
            step_start = time.time()
            summary    = comparison.ladder_summary(form, blocks, folds)
            summary.update({"key": MODEL_KEY, "n_coeff": form.n_coeff, "engine": "vsurvey_polished",
                            "seconds": round(time.time() - step_start)})
            output_path("logz_cross").parent.mkdir(parents=True, exist_ok=True)
            output_path("logz_cross").write_text(json.dumps(summary, indent=1))

        #####################################################################
        # Step flat: per-box ladder under the flat prior, full path
        #####################################################################
        if "flat" in STEPS and not output_path("flat").exists():
            step_start = time.time()
            ladder     = per_box_ladder.forward_ladder(flat_per_box.flat_scorer(pool, bounds_store), names,
                                                       walk_full_path=True, log_prefix=f"{MODEL_KEY} flat: ")
            # Check: for R = {} both priors put every coefficient at the fold mean, so the totals must agree
            # (reads the Gaussian step's output, so that step must have run before).
            gaussian_empty = json.loads(output_path("gaussian").read_text())["sets"][""]["total"]
            write_ladder("flat", ladder, form, names,
                         {"gaussian_empty": gaussian_empty,
                          "flat_equals_gaussian_empty": bool(abs(ladder["scores"][()]["total"] - gaussian_empty)
                                                             < 1e-6),
                          "seconds": round(time.time() - step_start)})

        #####################################################################
        # Step predictions: losses and figure arrays of every selected and path set
        #####################################################################
        if "predictions" in STEPS:
            for prior, marginalized, selected in prediction_sets():
                # In a fresh run (flat step skipped) the bounds are read back from the flat step's json; the check uses
                # the first fold only, since the bounds of a set are stored for every fold together.
                if prior == "flat" and marginalized and (next(iter(folds)), marginalized) not in bounds_store:
                    bounds_store.update(stored_flat_bounds(marginalized))
                write_predictions(pool, form, prior, marginalized, selected, bounds_store)
    print(f"{MODEL_KEY}: analysis done ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
