"""
The harness of the agentic loop: score one submitted equation (a "form") and record it as the next trial.

Every trial of the search was submitted to this script by an agent. It scores the equation with the per-box engine and
appends one record to harness/trial_state.yaml, which the agents read back. It reuses the bookkeeping of the earlier
loop harness module Loop.evaluate (Loop/evaluate.py: trial records, the lock that makes trials run one at a time, form
limits, residual tables); only the engine and the score differ from that earlier harness.

Engine (v4_engine.py): the likelihood covariance is C_fit = C_fv/h + V_bcemu in Stage 1 (fold fits) and for the
held-out boxes; Stage 2 is the converged ("polished") fit; there is no C_disc term.

Score: the per-box evidence
    S = sum over folds j and complete held-out boxes b of log Z_b(R),
where each held-out box marginalizes its own coefficients c_R under the fold prior N(mu_R, Sigma_RR) and keeps the other
coefficients at their conditional mean given c_R. The set R comes from the forward ladder (|R| <= 2): a step is
promoted only if its gain in S exceeds sigma_fold, the scatter of the four fold totals (per_box_ladder.py). All scores
are in nats; higher is better.

Each trial runs in two steps:
  1. cheap pass:  form limits -> freeze -> Gate 0 (G0_1-3) -> leave-one-suite-out folds -> G0_U -> per-suite chi^2_nu
                  at the per-box MAP (residual table) -> L_zero -> per-box score of R = {} and of every R = {c}
  2. ladder:      only if logZ_box_single_best (the best R = {c}) >= best so far (seeds and earlier trials)
                  - gate_margin (harness/gate.json, written by setup_loop_v4.py): the rest of the per-box ladder.
A trial that fails the gate is "screened" and uses budget. REJECTED and GATE 0 FAIL trials are recorded but do not use
budget (the budget TRIAL_BUDGET counts successful trials; at most MAX_RECORDS records in all). log Z_cross and the
restricted losses are not computed here: the post-loop analysis computes them for every trial
(analysis/analyse_form.py), and the agents never see them.
With --stage0 (used by stage0_v4.py to score the Stage 0 candidates): no gate, no budget limit, every trial gets the
full ladder.

Inputs:
    agentic_loop/submissions/<name>.json  -- the submission: expr, lin, nl (lo, hi, spacing), roles, features,
                                             hypothesis, predicted_logZ_box, predicted_chi2_mean
    harness/gate.json                      -- the cheap gate (setup_loop_v4.py); not read with --stage0
Outputs (in the harness folder, default agentic_loop/harness/):
    trial_state.yaml          -- one record per trial (append_record)
    candidates_frozen.jsonl   -- the frozen equation of every trial, written before any number exists
    residuals/T##.md          -- the per-suite residual table the agents read
    presentable.jsonl         -- the trials that also pass G0_U
and in the cache folder: <cache>/<harness folder name>/per_box/T##.{npz,json} (per-box log Z_b, for checks only).

Environment (optional): V4_HARNESS_DIR (default <track>/harness), V4_CACHE_ROOT (default <track>/cache),
V4_WORKERS (per-box worker processes; default the available cores - V4_RESERVED_CORES), V4_RESERVED_CORES (16: agent
probes and the shell), PK_NPAR (4: fold fits), V4_TEST_BOXES_PER_SUITE (reduced test runs only, see below).
Usage (from the repository root):  python agentic_loop/evaluate_v4.py agentic_loop/submissions/<name>.json [--stage0]

A trial of the loop took 2-6 minutes on a cluster node with tens of worker processes; on one core it takes about an
hour. To check that the harness runs, score one seed form into an empty scratch harness folder, with one worker and
the per-box steps restricted to the first 20 complete boxes of each held-out suite (the fold fits still use every
box; 10-15 minutes on one core):
    export PYTHONPATH=.:base_engine
    V4_HARNESS_DIR=cache/test_harness V4_CACHE_ROOT=cache/test_cache V4_WORKERS=1 PK_NPAR=1 \
    V4_TEST_BOXES_PER_SUITE=20 python agentic_loop/evaluate_v4.py agentic_loop/Base/sub/S1.json --stage0
The record of such a run carries "test_boxes_per_suite"; its per-box scores are sums over the restricted boxes and
cannot be compared with the loop's. Without --stage0 the harness folder also needs a gate.json (copy
agentic_loop/harness/gate.json).
"""
import json
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path

#####################################################################
# Where this harness writes (set before any engine import reads them)
#####################################################################
# <track> is the agentic_loop/ folder; REPOSITORY_ROOT is the repository root (paths in the records are stored relative
# to it).
TRACK_DIR      = Path(__file__).resolve().parent
REPOSITORY_ROOT    = TRACK_DIR.parent
STAGE0_MODE    = "--stage0" in sys.argv
HARNESS_DIR    = Path(os.environ.get("V4_HARNESS_DIR", TRACK_DIR / "harness"))
CACHE_ROOT     = Path(os.environ.get("V4_CACHE_ROOT", TRACK_DIR / "cache"))
CACHE_DIR      = CACHE_ROOT / HARNESS_DIR.name                     # registry rows and per-form score files
# Trial budget of the loop: 65 successful trials (the run was not extended): 60 full-ladder trials, 4 screened trials
# and T19, a repeat of T18; T63 was reported as the same equation as T56. Stage 0 scores 15 candidates, so its budget
# of 1000 is never reached.
TRIAL_BUDGET   = "1000" if STAGE0_MODE else "65"
# The engine and Loop.evaluate read these variables when they are imported, so they are set first:
#   PK_ML4PS_LOOP_DIR  the harness folder of Loop.evaluate (trial_state.yaml, residuals/, presentable.jsonl, lock)
#   PK_NS_DIR          the engine's cache namespace (config.NS)
#   PK_FROZEN          the freeze file of core/engine/registry.py
#   PK_ML4PS_BUDGET    the trial budget (Loop.evaluate.BUDGET)
#   PK_NPAR            processes for the four leave-one-suite-out fold fits
os.environ["PK_ML4PS_LOOP_DIR"] = str(HARNESS_DIR)
os.environ["PK_NS_DIR"]         = str(CACHE_DIR / "ns")
os.environ["PK_FROZEN"]         = str(HARNESS_DIR / "candidates_frozen.jsonl")
os.environ["PK_ML4PS_BUDGET"]   = TRIAL_BUDGET
os.environ.setdefault("PK_NPAR", "4")
sys.path.insert(0, str(TRACK_DIR))

# Importing v4_engine installs the engine (C_fit with V_bcemu, the converged Stage 2, the per-box modules) by replacing
# module attributes in memory; it must come before Loop.evaluate, which binds the engine functions when imported.
import v4_engine                                   # noqa: E402  installs the engine (before Loop.evaluate binds it)
import Loop.evaluate as loop_evaluate              # noqa: E402

import numpy as np                                 # noqa: E402
import yaml                                        # noqa: E402

import per_box_ladder                              # noqa: E402

# Engine modules, as installed by v4_engine
config        = v4_engine.config
evidence      = v4_engine.evidence
registry      = v4_engine.registry
scoring       = v4_engine.scoring
score_forms   = v4_engine.score_forms
import core.engine.chi2 as chi2                 # noqa: E402  per-suite chi^2_nu at the per-box MAP, residual table
import core.engine.g0u_z0 as g0u_z0             # noqa: E402  G0_U: end-slope check at the fitted coefficients
import core.engine.gate0 as gate0               # noqa: E402  G0_1-3: physical checks before any fitting
from core.engine.forms import Form              # noqa: E402

#####################################################################
# Settings
#####################################################################
GATE_FILE           = HARNESS_DIR / "gate.json"
GATE_QUANTITY       = "logZ_box_single_best"        # highest S over the single-coefficient sets R = {c}, nats
MAX_RECORDS         = 120                           # safety cap on all records (60 successful + failures)
NODES_FOR_MANY_NL   = 21                            # grid nodes for 3+ nonlinear coefficients (as Loop/evaluate.py)
LOCK_WAIT_SECONDS   = 4 * 3600                      # trials run one at a time; 3 lanes can queue
COUNTED_STATUSES    = ("presentable", "scored", "screened")   # the statuses that use budget
RESERVED_CORES      = int(os.environ.get("V4_RESERVED_CORES", "16"))
NUMBER_OF_WORKERS   = int(os.environ.get("V4_WORKERS", max(1, v4_engine.available_cores() - RESERVED_CORES)))
EMPTY_SET_TOLERANCE = 0.06                          # nats: sum_b log Z_b({}) against log Z_cross({}) of the same folds
PROPOSER            = "pspace-v4-perbox-loop-agent"  # proposer name stored with each frozen form
# Reduced test runs only: the per-box steps score only the first TEST_BOXES_PER_SUITE complete boxes of each held-out
# suite. 0 (the default, and the setting of the loop) scores every complete box.
TEST_BOXES_PER_SUITE = int(os.environ.get("V4_TEST_BOXES_PER_SUITE", "0"))
# Loop.evaluate writes the residual table with a header naming an older covariance; this harness replaces that header
# text with a description of the covariance it actually uses.
RESIDUAL_HEADER_OLD = "C_fv diagonal sigma"
RESIDUAL_HEADER_NEW = ("sqrt(diag C_fit^(-j)) of the held-out suite (C_fit^(-j) = C_fv^(-j)/h of the three training "
                       "suites + V_bcemu, the LSST Y10 shear covariance of Delta S in the BCemu family; no C_disc)")

loop_evaluate.LOCK_WAIT = LOCK_WAIT_SECONDS         # read by Loop.evaluate._acquire at call time


def number_of_successful_trials(trials):
    '''
    How many recorded trials use budget: those that were scored (presentable, scored or screened).

    Parameters
    ----------

    trials          ::   list
                         trial records (dicts) from trial_state.yaml


    Returns
    -------
    number_counted  :   int
                         trials whose status is in COUNTED_STATUSES
    '''
    number_counted = 0
    for trial in trials:
        if trial.get("status") in COUNTED_STATUSES:
            number_counted += 1
    return number_counted


def append_record(record):
    '''
    Append one record to trial_state.yaml (in place of Loop.evaluate._append): n_used counts successful trials only,
    n_records every record; the residual path points to this harness.

    The file is rewritten whole: the new state goes to a temporary file that then replaces trial_state.yaml, so an
    agent reading the file never sees a half-written state.

    Parameters
    ----------

    record          ::   dict
                         the trial record (trial id, equation, status, scores)
    '''
    # A record that has a "residuals" field gets the path of this trial's residual table, relative to the repository
    # root where possible.
    if "residuals" in record:
        residual_path = HARNESS_DIR / "residuals" / f"{record['trial']}.md"
        if residual_path.is_relative_to(REPOSITORY_ROOT):
            residual_path = residual_path.relative_to(REPOSITORY_ROOT)
        record["residuals"] = str(residual_path)

    # The full state: budget, successful trials, number of records, and every trial record so far plus the new one
    trials         = loop_evaluate._trials() + [record]
    state_contents = {"budget": loop_evaluate.BUDGET, "n_used": number_of_successful_trials(trials),
                      "n_records": len(trials), "counted_statuses": list(COUNTED_STATUSES),
                      "score": "logZ_box (per-box evidence, higher is better)", "trials": trials}

    # Atomic write: temporary file, then os.replace
    temporary_file = loop_evaluate.STATE.with_suffix(".tmp")
    temporary_file.write_text(yaml.safe_dump(state_contents, sort_keys=False, width=120))
    os.replace(temporary_file, loop_evaluate.STATE)


def write_residual_table(trial_id, expression, chi2_result):
    '''
    Write Loop.evaluate's residual table (residuals/<trial_id>.md), with its header naming this run's covariance.

    The table lists, per held-out suite and k bin, the mean signed and mean squared residual (data minus the per-box
    MAP prediction) in units of sqrt(diag C_fit^(-j)). It is the feedback the agents read; it is never a score.

    Parameters
    ----------

    trial_id        ::   str
                         e.g. "T07"

    expression      ::   str
                         the form's expression

    chi2_result     ::   dict
                         output of core.engine.chi2.per_suite
    '''
    loop_evaluate._residual_md(trial_id, expression, chi2_result)
    table_path = loop_evaluate.RESID / f"{trial_id}.md"
    table_path.write_text(table_path.read_text().replace(RESIDUAL_HEADER_OLD, RESIDUAL_HEADER_NEW))


def build_form(trial_id, submission):
    '''
    The engine Form of a submission, as Loop/evaluate.py builds it (41 nodes per nonlinear coefficient, 21 for 3+).

    Each nonlinear coefficient is integrated on a grid of nodes between "lo" and "hi" (linear or log spacing). The
    grid holds nodes ** (number of nonlinear coefficients) points, so forms with 3+ nonlinear coefficients get fewer
    nodes per coefficient.

    Parameters
    ----------

    trial_id        ::   str
                         e.g. "T07"

    submission      ::   dict
                         submission JSON (expr, lin, nl, roles, features)


    Returns
    -------
    form            :   core.engine.forms.Form
                         the compiled form

    nodes           :   int
                         grid nodes per nonlinear coefficient
    '''
    nodes     = config.LOOP_NL_NODES if len(submission["nl"]) <= 2 else NODES_FOR_MANY_NL

    # Nonlinear coefficient name -> its range, grid spacing and node count
    nonlinear = {name: {"lo": float(value["lo"]), "hi": float(value["hi"]), "spacing": value["spacing"],
                        "n_nodes": nodes}
                 for name, value in submission["nl"].items()}
    form = Form(trial_id, submission["expr"], list(submission["lin"]), nonlinear, dict(submission["roles"]),
                list(submission["features"]))
    return form, nodes


def rounded_per_suite(values, digits):
    '''
    Round a {suite: value} dict for the trial-state YAML.

    Parameters
    ----------

    values          ::   dict
                         suite -> float

    digits          ::   int
                         decimals to keep


    Returns
    -------
    rounded         :   dict
                         suite -> rounded float
    '''
    rounded = {}
    for suite, value in values.items():
        rounded[suite] = round(float(value), digits)
    return rounded


def release_orphaned_freeze(trial_id):
    '''
    After a harness error the trial is not recorded, but its id may already be frozen; remove that freeze row so the
    next submission can take the id (as in the earlier harness).

    The freeze file (candidates_frozen.jsonl) holds one JSON row per frozen form, with the trial id in
    row["record"]["form_id"]. Rows of recorded trials are never removed.

    Parameters
    ----------

    trial_id        ::   str or None
                         the id of the failed trial (None if the error came before an id was assigned)
    '''
    frozen_file = Path(os.environ["PK_FROZEN"])
    recorded    = [trial["trial"] for trial in loop_evaluate._trials()]
    if trial_id is None or trial_id in recorded or not frozen_file.exists():
        return

    # Keep every row except the one of the unrecorded trial id
    kept_lines = []
    for line in frozen_file.read_text().splitlines(True):
        if json.loads(line)["record"]["form_id"] != trial_id:
            kept_lines.append(line)
    frozen_file.write_text("".join(kept_lines))
    print(f"released frozen id {trial_id}")


def best_gate_value_so_far(gate_settings):
    '''
    The highest logZ_box_single_best among the seeds and every trial already recorded in this harness.

    Parameters
    ----------

    gate_settings   ::   dict
                         contents of harness/gate.json ("best_seed_value", "gate_margin")


    Returns
    -------
    best_value      :   float
                         nats
    '''
    best_value = float(gate_settings["best_seed_value"])
    for trial in loop_evaluate._trials():
        # rejected and Gate 0 failed trials have no gate value
        if trial.get(GATE_QUANTITY) is not None:
            best_value = max(best_value, float(trial[GATE_QUANTITY]))
    return best_value


def empty_set_log_z_cross(form, folds, blocks):
    '''
    log Z_cross({}) of the same folds (all boxes of a suite at the fold mean): the per-box R = {} total must equal it.

    With R = {} no coefficient is refitted per box, so the sum of the per-box log Z_b({}) must reproduce the engine's
    suite-level evidence; the difference is a consistency check of the per-box route (EMPTY_SET_TOLERANCE).

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    folds, blocks   ::   dict
                         held-out suite -> FoldFit, suite -> SuiteBlock


    Returns
    -------
    log_z           :   float
                         nats, summed over the four folds
    '''
    log_z = 0.0
    for suite, fold in folds.items():
        # the empty list: no marginalized coefficients
        log_z += evidence.logZ_pred(form, fold, blocks[suite], [], config.REDSHIFTS, check_conv=False)["logZ"]
    return float(log_z)


def ladder_record(ladder, number_of_boxes):
    '''
    The per-box fields of a trial record that got the full ladder.

    Parameters
    ----------

    ladder          ::   dict
                         output of per_box_ladder.forward_ladder

    number_of_boxes ::   int
                         complete held-out boxes (summed over the four folds)


    Returns
    -------
    fields          :   dict
                         logZ_box, logZ_box_per_box, marginalized, sigma_fold, ladder, logZ_box_per_fold and the
                         quadrature diagnostics of the selected set
    '''
    # The score entry of the selected set R (the last promoted step)
    selected = tuple(ladder["selected_R"])
    entry    = ladder["scores"][selected]

    # One row per ladder step; the first step (R = {}) has no gain or threshold
    steps    = []
    for step in ladder["steps"]:
        row = {"R": step["R"], "logZ_box": round(step["total"], 1), "promoted": step["promoted"]}
        if "gain" in step:
            row["gain"]      = round(step["gain"], 1)
            row["threshold"] = round(step["threshold"], 1)                     # sigma_fold of the simpler set
        steps.append(row)

    # Quadrature diagnostics of the per-box integration over c_R, as returned by per_box_evidence.score_sets
    fields = {"logZ_box": round(entry["total"], 1),
              "logZ_box_per_box": round(entry["total"] / number_of_boxes, 4),
              "marginalized": list(selected), "sigma_fold": round(entry["sigma_fold"], 1), "ladder": steps,
              "logZ_box_per_fold": rounded_per_suite(entry["per_fold"], 1),
              "quadrature": {"conv_max": round(entry["conv"], 4), "tail_max": round(entry["tail"], 4),
                             "not_pd": entry["not_pd"], "n_dense_grid": entry["dense_grid"]}}
    return fields


def store_per_box_values(trial_id, ladder):
    '''
    The per-box log Z_b of every scored set and the ladder, in the formats of per_box_evidence.py, under
    <cache>/per_box/ (the analysis reuses nothing from it; for checks only; agents do not read the cache).
    setup_loop_v4.py reads the JSON files of the seeds for its regression check.

    Files written:
        <trial_id>.npz   -- one 1d array of log Z_b (nats) per (set, held-out suite), keyed "<set or none>__<suite>"
        <trial_id>.json  -- key, selected_R, steps and the per-set totals and diagnostics

    Parameters
    ----------

    trial_id        ::   str
                         e.g. "T07"

    ladder          ::   dict
                         output of per_box_ladder.forward_ladder (or a dict with "scores" only)
    '''
    output_dir = CACHE_DIR / "per_box"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{trial_id}.npz", **per_box_ladder.box_arrays(ladder["scores"]))
    # a screened trial has no ladder: its selected_R and steps are None
    summary = {"key": trial_id, "selected_R": ladder.get("selected_R"), "steps": ladder.get("steps"),
               "sets": per_box_ladder.sets_summary(ladder["scores"])}
    (output_dir / f"{trial_id}.json").write_text(json.dumps(summary, indent=1, default=float))


def run(submission_path):
    '''
    Score one submission with the gate (or without it, --stage0) and append it to harness/trial_state.yaml.

    The harness lock (Loop.evaluate._acquire) is held for the whole trial, so submissions from several agents are
    scored one at a time; it is released in the finally clause. Outcomes (the record's "status"):
        rejected     the submission breaks the form limits or does not compile (no budget used)
        gate0_fail   a G0_1-3 physical check fails (no budget used)
        screened     the best single-coefficient score fails the cheap gate (budget used, no full ladder)
        presentable  full ladder, and G0_U passes
        scored       full ladder, G0_U fails
    A harness error (an exception in this code or the engine) records nothing, releases the frozen id and exits
    with status 2.

    Parameters
    ----------

    submission_path ::   str
                         path of the submission JSON
    '''
    # The gate settings are needed in the loop, not in Stage 0
    gate_settings = None
    if not STAGE0_MODE:
        if not GATE_FILE.exists():
            sys.exit(f"HARNESS ERROR: {GATE_FILE} missing (written by setup_loop_v4.py before the loop starts)")
        gate_settings = json.loads(GATE_FILE.read_text())

    trial_id = None
    loop_evaluate._acquire()
    try:
        v4_engine.check_engine()

        #####################################################################
        # budget check and the next trial id (T01, T02, ... numbered over every record)
        #####################################################################
        recorded_trials  = loop_evaluate._trials()
        number_of_trials = len(recorded_trials)                                # every record, failed included
        number_counted   = number_of_successful_trials(recorded_trials)        # only these use budget
        if number_counted >= loop_evaluate.BUDGET:
            sys.exit(f"budget exhausted ({number_counted}/{loop_evaluate.BUDGET} successful trials)")
        if number_of_trials >= MAX_RECORDS and not STAGE0_MODE:
            sys.exit(f"budget exhausted (record cap: {number_of_trials} records, {number_counted} successful)")
        trial_id   = f"T{number_of_trials + 1:02d}"
        # we hold the lock, so an unrecorded freeze of this id is left over from a killed run
        release_orphaned_freeze(trial_id)

        # The base record: the submission as the agent wrote it (equation, hypothesis, predicted scores), its path
        # relative to the repository root, and the submission time
        submission = json.loads(Path(submission_path).read_text())
        start_time = time.time()
        submission_file = Path(submission_path).resolve()
        if submission_file.is_relative_to(REPOSITORY_ROOT):
            submission_file = submission_file.relative_to(REPOSITORY_ROOT)
        record = {"trial": trial_id, "expr": submission.get("expr"), "lin": submission.get("lin"),
                  "nl": submission.get("nl"), "features": submission.get("features"),
                  "hypothesis": submission.get("hypothesis", ""),
                  "predicted_logZ_box": submission.get("predicted_logZ_box"),
                  "predicted_chi2_mean": submission.get("predicted_chi2_mean"),
                  "submission": str(submission_file), "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}

        #####################################################################
        # form limits and compilation (a rejection is recorded, uses no budget)
        #####################################################################
        # Loop.evaluate._check returns an error message for a submission that breaks the form limits, else nothing
        error = loop_evaluate._check(submission)
        if not error:
            try:
                form, nodes = build_form(trial_id, submission)
            except Exception as exception:        # noqa: BLE001 -- does not compile: recorded
                error = f"does not compile: {type(exception).__name__}: {exception}"
        if error:
            append_record({**record, "status": "rejected", "reason": error, "seconds": round(time.time() - start_time)})
            print(f"{trial_id}: REJECTED {error}")
            return

        #####################################################################
        # freeze before any number exists, then the symbolic gates
        #####################################################################
        # Freezing writes the equation to candidates_frozen.jsonl before it is fitted, so it cannot be changed once its
        # scores are known. Gate 0 (core/engine/gate0.py): G0_1 S -> 0 as k -> 0, G0_2 leading low-k term ~ k^2,
        # G0_3 S bounded as k -> infinity.
        registry.freeze(form, proposer=PROPOSER, batch="pspace-v4-perbox-loop")
        gate = gate0.check(form, redshifts=config.REDSHIFTS)
        if not (gate["G0_1"] and gate["G0_2"] and gate["G0_3"]):
            failed = {name: gate[name] for name in ("G0_1", "G0_2", "G0_3")}
            append_record({**record, "status": "gate0_fail", "gate0": failed, "seconds": round(time.time() - start_time)})
            print(f"{trial_id}: GATE 0 FAIL {failed}")
            return

        #####################################################################
        # step 1: cheap pass (as in the earlier harness), then the per-box score of R = {} and every R = {c}
        #####################################################################
        # blocks: suite -> SuiteBlock (S(k), observables and covariances of its boxes); folds: held-out suite ->
        # FoldFit (Stage 1 fits of the three training suites and the Stage 2 fold prior mu, Sigma)
        blocks, folds    = v4_engine.fit_form(form)
        fold_parameters  = chi2.fold_params(folds)                              # the folds as plain dicts
        # G0_U (core/engine/g0u_z0.py): the fitted end step S(9.92) - S(8.67) must lie in the range of the data
        upturn           = g0u_z0.upturn_z0(form, fold_parameters, blocks, config.REDSHIFTS)
        # chi^2_nu per held-out suite at the per-box MAP, and the residuals of the residual table
        chi2_result      = chi2.per_suite(form, fold_parameters, blocks, config.REDSHIFTS)
        # L_zero: each held-out suite predicted at its fold's population mean mu, no held-out data used
        zero_shot        = scoring.L_zero_shot(form, folds, blocks, config.REDSHIFTS)
        write_residual_table(trial_id, form.expr, chi2_result)
        names            = list(next(iter(folds.values())).coeff_order)        # coefficient names, Stage-2 order

        # Reduced test runs only: restrict the per-box steps to the first boxes of each held-out suite, and mark the
        # record so that its scores are never mistaken for full ones
        if TEST_BOXES_PER_SUITE > 0:
            v4_engine.restrict_per_box_steps_to_first_boxes(TEST_BOXES_PER_SUITE)
            record["test_boxes_per_suite"] = TEST_BOXES_PER_SUITE
            print(f"{trial_id}: TEST RUN, per-box steps on the first {TEST_BOXES_PER_SUITE} complete boxes of each "
                  f"held-out suite", flush=True)

        # The worker processes read the fitted form from module globals, so it is installed before the pool forks
        v4_engine.install_fitted(form, folds, blocks)
        with multiprocessing.get_context("fork").Pool(NUMBER_OF_WORKERS) as pool:
            # Score R = {} and every single-coefficient set R = {c}: the ladder's first step and the gate quantity.
            # scores: R (tuple of names) -> entry with total, per_fold, sigma_fold, boxes and quadrature diagnostics
            score_sets = per_box_ladder.gaussian_scorer(pool)
            scores     = score_sets([()] + [(name,) for name in names])
            single_best, single_name = per_box_ladder.best_single_coefficient(scores, names)
            number_of_boxes = sum(len(values) for values in scores[()]["boxes"].values())

            # Consistency check: the per-box R = {} total against the engine's log Z_cross({}) of the same folds
            empty_log_z_cross = empty_set_log_z_cross(form, folds, blocks)
            empty_set_check   = bool(abs(scores[()]["total"] - empty_log_z_cross) < EMPTY_SET_TOLERANCE)

            # The cheap-pass fields of the record (Gate 0 passed if we got here)
            record.update({"gate0": {"G0_1": True, "G0_2": True, "G0_3": True, "G0_U": bool(upturn["G0_U"]),
                                     "G0_U_min_frac_pass": round(upturn["min_frac_pass"], 3)},
                           GATE_QUANTITY: round(single_best, 1), "single_best_coefficient": single_name,
                           "logZ_box_empty": round(scores[()]["total"], 1),
                           "chi2_per_suite": rounded_per_suite(chi2_result["per_suite"], 3),
                           "chi2_mean": round(chi2_result["mean"], 3), "chi2_std": round(chi2_result["std"], 3),
                           "L_zero_shot": round(zero_shot["L_zero_shot"], 3),
                           "L_zero_shot_per_fold": rounded_per_suite(zero_shot["per_fold"], 3),
                           "fold_mu": {suite: dict(zip(fold["order"], np.round(fold["mu"], 4).tolist()))
                                       for suite, fold in fold_parameters.items()},
                           "residuals": "residuals", "n_coeff": form.n_coeff, "nl_nodes": nodes,
                           "n_boxes": number_of_boxes, "empty_set_check": empty_set_check})
            if not empty_set_check:
                print(f"{trial_id}: WARNING sum_b log Z_b({{}}) {scores[()]['total']:.2f} != log Z_cross({{}}) "
                      f"{empty_log_z_cross:.2f}", flush=True)

            #####################################################################
            # the cheap gate: threshold = best gate value so far - gate_margin (nats)
            #####################################################################
            # The stored harness/gate.json holds gate_margin = 1e12, which lets every trial pass; the four screened
            # trials (T01, T02, T05, T06) ran with gate_margin = 17454.9 nats, as their "cheap_gate" entries in
            # trial_state.yaml record.
            passes_gate = True
            if not STAGE0_MODE:
                best_value_before = best_gate_value_so_far(gate_settings)
                gate_threshold    = best_value_before - float(gate_settings["gate_margin"])
                passes_gate       = single_best >= gate_threshold
                record["cheap_gate"] = {"quantity": GATE_QUANTITY, "value": round(single_best, 1),
                                        "threshold": round(gate_threshold, 1),
                                        "best_before": round(best_value_before, 1),
                                        "gate_margin": float(gate_settings["gate_margin"]),
                                        "passed": bool(passes_gate)}
            if not passes_gate:
                # Screened: recorded with its cheap-pass scores; uses budget; no full ladder
                record.update({"status": "screened", "seconds": round(time.time() - start_time)})
                append_record(record)
                store_per_box_values(trial_id, {"scores": scores})
                print(f"{trial_id}: SCREENED (no full ladder) logZ_box_single_best {single_best:.1f} ({single_name}) "
                      f"fails gate {gate_threshold:.1f}; logZ_box({{}}) {scores[()]['total']:.1f}; "
                      f"chi2 mean {chi2_result['mean']:.2f} std {chi2_result['std']:.2f} "
                      f"L_zero {zero_shot['L_zero_shot']:.0f} per suite {record['chi2_per_suite']} "
                      f"G0_U {upturn['G0_U']} ({record['seconds']}s)")
                return

            #####################################################################
            # step 2: the rest of the per-box ladder
            #####################################################################
            # The sets already scored (R = {} and every R = {c}) are reused; the ladder scores only the pairs it needs
            ladder = per_box_ladder.forward_ladder(score_sets, names, scores=scores, log_prefix=f"{trial_id}: ")

        #####################################################################
        # record the trial; a trial that passes G0_U is also appended to presentable.jsonl
        #####################################################################
        status = "presentable" if upturn["G0_U"] else "scored"
        record.update({"status": status, **ladder_record(ladder, number_of_boxes),
                       "seconds": round(time.time() - start_time)})
        append_record(record)
        store_per_box_values(trial_id, ladder)
        if status == "presentable":
            frozen_row = next(row for row in registry.frozen_rows() if row["form_id"] == trial_id)
            with open(loop_evaluate.PRES, "a") as presentable_file:
                presentable_file.write(json.dumps({"form_id": trial_id, "frozen": frozen_row,
                                                   "chi2_mean": chi2_result["mean"],
                                                   "chi2_std": chi2_result["std"]}) + "\n")
        print(f"{trial_id}: {status.upper()} logZ_box {record['logZ_box']:.1f} ({record['logZ_box_per_box']:.3f}/box) "
              f"marg {record['marginalized']} chi2 mean {chi2_result['mean']:.2f} std {chi2_result['std']:.2f} "
              f"L_zero {zero_shot['L_zero_shot']:.0f} per suite {record['chi2_per_suite']} "
              f"G0_U {upturn['G0_U']} ({record['seconds']}s)")
    except SystemExit:
        # budget exhausted: exit with its message, nothing recorded
        raise
    except Exception:                              # noqa: BLE001 -- harness error: recorded nowhere, not counted
        print("HARNESS ERROR (trial not counted):\n" + traceback.format_exc())
        release_orphaned_freeze(trial_id)
        sys.exit(2)
    finally:
        # release the harness lock so the next queued submission can start
        loop_evaluate.LOCK.unlink()


if __name__ == "__main__":
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    run(sys.argv[1])
