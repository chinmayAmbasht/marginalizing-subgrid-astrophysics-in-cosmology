"""bcemu_fair, Part A (FAIR BCemu TEST), our side: per-box fits of one of our forms, treated as
BCemu is treated in fit_bcemu_fair.py.

What this is for
----------------
A side test comparing one of our equations with the BCemu emulator on equal grounds: both get the same boxes, the same
whitened loss and the same rule for the values of the coefficients that are not fitted. This script is our side; the
BCemu side ships as paper_figures/bcemu_comparison/fit_bcemu_fair.py. The paper's literature comparison
(paper_figures/bcemu_comparison/fit_engine_form_in_domain.py) imports this file as a module and reuses its functions
(load_boxes, fit_box, all_free_task, prediction, at_bound) and module globals unchanged.

Inputs
    scratch/round3/bcemu_comparison/box_data.npz   per-box arrays of all 3726 complete boxes: k (16,), suite,
                                                   box_row (row in its suite block), truth S (16,), fb (cosmic baryon
                                                   fraction Omega_b/Omega_m) and inverse_cholesky L^-1 (16, 16)
    scratch/round3/bcemu_comparison/T64_kEA.npz    reference losses of the check (not included in this release)
    the form of <key> and its four folds, through analysis/analyse_form.py (imported, which installs the engine)
Outputs
    scratch/bcemu_fair/fair_out/ours_<label>.npz   per-box fits, losses, predictions and at-bound flags
    scratch/bcemu_fair/fair_out/ours_<label>.json  fold statistics and the share of fits at a bound
Notation: S(k) = P_hydro / P_DMO - 1 on 16 k bins at z = 0; "Stage-2 coordinates" are log10 of a log-spaced nonlinear
coefficient and the native value otherwise; a fold is named by its held-out suite, its training suites are the other
three.

Every box is fitted under the whitened loss |L^-1 (S_model - S_b)|^2 of round 3 (box_data.npz; one whitening per box,
its own suite's, which flat_prior_map.training_box_bounds also uses for training boxes, so one fit per box serves both
as a training fit and as a held-out fit).

Fit routine (exact in the linear coefficients): a form is S = h0(eta) + X(eta) c (Form.design). For the free nonlinear
coefficients eta (Stage-2 coordinates, declared range): a grid (81 points for one, 41 x 41 for two), the free linear
coefficients solved by least squares at every grid point (bounded: scipy lsq_linear), then Nelder-Mead over eta from
the 3 best grid points with the linear coefficients profiled. Coefficients not free sit at given values.

Steps:
  1. all free, linear unbounded, every box                  -> per fold (training suites = the other three):
     simple mean (Stage-2 coordinates; the rule BCemu gets), median, [min, max] and [1 %, 99 %] of each coefficient;
     the linear bounds of A2 are [min, max]
  2. per held-out box of fold j, linear coefficients inside fold j's bounds, nonlinear in their declared range:
       A4   all free;
       A3   every 3-subset free, the others at fold j's simple mean (A1 is the subset {k1, E, A})
  check: the subset {k1, E, A} with the others at the engine's fold mean fold.s2.mu and the linear coefficients
         unbounded must not lose to round 3's Nelder-Mead fit (round3/bcemu_comparison/T64_kEA.npz) on any box.
Output: scratch/bcemu_fair/fair_out/ours_<label>.npz and ours_<label>.json
Run (from the repository root, PYTHONPATH=".:base_engine", V4_WORKERS set):
    python agentic_loop/scratch/bcemu_fair/fit_ours_fair.py <label> <harness: loop | dir under round3> <key> [check]
The check needs T64_kEA.npz, which is not included, so only the two steps run from this repository. They take many
core-hours for all 3726 boxes. A reduced test keeps every 50th box (75 boxes, every suite) with one worker:
    FAIR_TEST_BOX_STRIDE=50 V4_WORKERS=1 PK_NPAR=1 \
    python agentic_loop/scratch/bcemu_fair/fit_ours_fair.py test loop T64
Its outputs (ours_test.*) describe only those boxes. The engine cache goes to cache/bcemu_fair/<label>/ (git-ignored).
"""
import importlib.util
import itertools
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize

sys.path.append(str(Path(__file__).resolve().parents[3]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
FAIR_DIR          = Path(__file__).resolve().parent
TRACK_DIR         = FAIR_DIR.parent.parent                                 # agentic_loop/
ROUND3_DIR        = TRACK_DIR / "scratch" / "round3"
ANALYSE_SCRIPT    = TRACK_DIR / "analysis" / "analyse_form.py"
BOX_DATA          = ROUND3_DIR / "bcemu_comparison" / "box_data.npz"       # read only
CHECK_REFERENCE   = ROUND3_DIR / "bcemu_comparison" / "T64_kEA.npz"       # read only
OUTPUT_DIR        = FAIR_DIR / "fair_out"
# Command line: output label, harness ("loop" = agentic_loop/harness, else a folder under scratch/round3), form key.
LABEL, HARNESS_NAME, MODEL_KEY = sys.argv[1:4]
CHECK_ONLY        = len(sys.argv) > 4 and sys.argv[4] == "check"
HARNESS_DIR       = TRACK_DIR / "harness" if HARNESS_NAME == "loop" else ROUND3_DIR / HARNESS_NAME
GRID_POINTS       = {0: 1, 1: 81, 2: 41}         # grid points per nonlinear axis, by number of free nonlinear coefficients
POLISH_STARTS     = 3                            # Nelder-Mead starts from the best grid points
POLISH_OPTIONS    = {"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}     # the engine's MAP_OPTIONS
AT_BOUND_FRACTION = 1e-3                         # a value within this fraction of the range width of a bound is at it
A1_SET            = ("k1", "E", "A")             # the M = 3 set of rank 1 (T64): coefficient names of that form
FAILED_LOSS       = 1e30                         # loss returned where the prediction is undefined (overflow, nan)
# Reduced test runs only: keep every BOX_STRIDE-th box of box_data.npz. 1, the default, keeps every box.
BOX_STRIDE        = int(os.environ.get("FAIR_TEST_BOX_STRIDE", "1"))
CACHE_DIR         = TRACK_DIR.parent / "cache" / "bcemu_fair"              # engine caches, one folder per label

# Module globals, filled by main() (or by a script that imports this file) before any worker pool forks; the worker
# tasks below read them.
ANALYSIS = None          # the imported analyse_form module (gives the engine: config, comparison, v4_engine)
FORM     = None          # core.engine.forms.Form of MODEL_KEY
ORDER    = None          # coefficient names, Stage-2 order
SUITES   = None          # held-out suite order (folds)
BOXES    = None          # dict of per-box arrays (box_data.npz) + observables
FOLD     = {}            # held-out suite -> {"mean", "lin_lower", "lin_upper", "engine_mu"}
NL_LOW   = None          # declared range, Stage-2 coordinates, over ORDER (nan for linear)
NL_HIGH  = None


def import_analyse_form(key):
    '''
    Import analysis/analyse_form.py as a module for one key (it installs the engine on import).

    analyse_form.py reads its key from sys.argv[1] and its folders from environment variables at import, so both are
    set first; its own output folder is pointed at an unused place, and its engine cache goes to
    cache/bcemu_fair/<label> under the repository root.

    Parameters
    ----------
    key             ::   str
                         form key (T## loop trial, S#, VD, C_c##, U_c## or G###)

    Returns
    -------
    module          :   module
                         the executed analyse_form module
    '''
    os.environ["V4_HARNESS_DIR"]     = str(HARNESS_DIR)
    os.environ["V4_ANALYSIS_OUTPUT"] = str(OUTPUT_DIR / "unused_output")
    os.environ["V4_CACHE_ROOT"]      = str(CACHE_DIR / LABEL)
    sys.argv = [str(ANALYSE_SCRIPT), key]
    specification = importlib.util.spec_from_file_location("analyse_form", ANALYSE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def native_eta(vector):
    '''
    The nonlinear coefficients in native units.

    Parameters
    ----------
    vector          ::   ndarray (len(ORDER),)
                         Stage-2 coordinates

    Returns
    -------
    eta             :   dict
                         nonlinear coefficient name -> native value (10**u for log-spaced coefficients)
    '''
    return {name: FORM.nl[name].from_coord(vector[ORDER.index(name)]) for name in FORM.nl}


def profiled_loss(vector, box, free_lin, lin_bounds):
    '''
    Loss of one box at the nonlinear values of vector, the free linear coefficients solved by least squares.

    With the nonlinear coefficients fixed, the prediction S = h0 + X c is linear in c, so the whitened loss
    |L^-1 (S - S_b)|^2 is minimized over the free linear coefficients exactly (linear least squares); the fixed ones
    are moved to the target.

    Parameters
    ----------
    vector          ::   ndarray (len(ORDER),)
                         every coefficient, Stage-2 coordinates (free linear entries are overwritten)
    box             ::   int
                         index into BOXES
    free_lin        ::   list of str
                         names of the linear coefficients to solve for
    lin_bounds      ::   tuple or None
                         (lower, upper) over free_lin; None for unbounded least squares

    Returns
    -------
    loss            :   float
                         whitened chi^2 of the box (FAILED_LOSS where the prediction is undefined)
    vector          :   ndarray
                         with the solved linear coefficients
    '''
    # Design of the form at these nonlinear values: h0 (n_boxes, 16) and X (n_boxes, 16, n_linear), one box here.
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            h0, design = FORM.design(BOXES["observables"][box], ANALYSIS.config.REDSHIFTS, native_eta(vector))
    except (OverflowError, ZeroDivisionError):
        return FAILED_LOSS, vector
    h0, design   = h0[0], design[0]                                 # (16,) and (16, n_linear)
    whitening    = BOXES["inverse_cholesky"][box]                   # L^-1, (16, 16)
    # Split the linear coefficients into fixed (kept at vector's values) and free (solved for); indices are columns
    # of the design matrix, in FORM.lin order.
    fixed_lin    = [name for name in FORM.lin if name not in free_lin]
    fixed_index  = [FORM.lin.index(name) for name in fixed_lin]
    free_index   = [FORM.lin.index(name) for name in free_lin]
    fixed_values = np.array([vector[ORDER.index(name)] for name in fixed_lin])
    # Whitened target: L^-1 (S_b - h0 - X_fixed c_fixed), what the free linear part must reproduce.
    target       = whitening @ (BOXES["truth"][box] - h0 - design[:, fixed_index] @ fixed_values)
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(design)):
        return FAILED_LOSS, vector
    vector = vector.copy()
    if free_lin:
        # Minimize |L^-1 X_free c_free - target|^2; bounded-variable least squares when bounds are given.
        matrix = whitening @ design[:, free_index]
        if lin_bounds is None:
            solution = np.linalg.lstsq(matrix, target, rcond=None)[0]
        else:
            solution = lsq_linear(matrix, target, bounds=lin_bounds, method="bvls").x
        for name, value in zip(free_lin, solution):
            vector[ORDER.index(name)] = value
        residual = matrix @ solution - target                       # = L^-1 (S_model - S_b)
    else:
        residual = -target
    return float(residual @ residual), vector


def fit_box(box, free_names, fixed_vector, lin_bounds_by_name):
    '''
    Best fit of the coefficients free_names for one box, the others at fixed_vector.

    The free nonlinear coefficients are searched on a grid over their declared range, then polished by Nelder-Mead
    from the POLISH_STARTS best grid points; at every trial point the free linear coefficients are profiled out
    (profiled_loss).

    Parameters
    ----------
    box                 ::   int
                             index into BOXES
    free_names          ::   tuple of str
                             names of the fitted coefficients (nonlinear and linear)
    fixed_vector        ::   ndarray (len(ORDER),)
                             Stage-2 coordinates; values of the coefficients not free (and the grid fallback)
    lin_bounds_by_name  ::   dict or None
                             linear name -> (lower, upper); None for unbounded linear coefficients

    Returns
    -------
    vector              :   ndarray (len(ORDER),)
                             every coefficient at the fit, Stage-2 coordinates
    loss                :   float
                             whitened chi^2 of the box at the fit
    '''
    # Split the free set into nonlinear (grid + Nelder-Mead) and linear (profiled) coefficients.
    free_nl  = [name for name in free_names if name in FORM.nl]
    free_lin = [name for name in free_names if name in FORM.lin]
    bounds   = None
    if lin_bounds_by_name is not None and free_lin:
        bounds = (np.array([lin_bounds_by_name[name][0] for name in free_lin]),
                  np.array([lin_bounds_by_name[name][1] for name in free_lin]))
    # Declared range of the free nonlinear coefficients, Stage-2 coordinates.
    nl_index = [ORDER.index(name) for name in free_nl]
    low      = NL_LOW[nl_index]
    high     = NL_HIGH[nl_index]

    def at(point):
        # Profiled loss at one point of the free nonlinear coefficients.
        vector           = fixed_vector.copy()
        vector[nl_index] = point
        return profiled_loss(vector, box, free_lin, bounds)

    # Only linear coefficients free: the least-squares solution is the fit.
    if not free_nl:
        loss, vector = at(np.zeros(0))
        return vector, loss
    # Regular grid over the declared range: (GRID_POINTS ** n_free_nl, n_free_nl) points.
    axes   = [np.linspace(lo, hi, GRID_POINTS[len(free_nl)]) for lo, hi in zip(low, high)]
    grid   = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(free_nl))
    losses = np.array([at(point)[0] for point in grid])
    # Nelder-Mead (bounded to the declared range) from the best grid points; keep the lowest loss.
    best   = (np.inf, None)
    for start in grid[np.argsort(losses)[:POLISH_STARTS]]:
        result = minimize(lambda point: at(point)[0], start, method="Nelder-Mead", bounds=list(zip(low, high)),
                          options=POLISH_OPTIONS)
        if result.fun < best[0]:
            best = (float(result.fun), result.x)
    # Re-evaluate at the best point to get the full vector with its profiled linear coefficients.
    loss, vector = at(best[1])
    return vector, loss


def prediction(vector, box):
    '''
    S of one box at a coefficient vector.

    Parameters
    ----------
    vector          ::   ndarray (len(ORDER),)
                         every coefficient, Stage-2 coordinates
    box             ::   int
                         index into BOXES

    Returns
    -------
    S               :   ndarray (16,)
                         predicted S(k) on the 16 k bins of box_data.npz
    '''
    import core.engine.evidence as evidence                  # after analyse_form has bound the engine cache
    coefficients = evidence.to_native(FORM, ORDER, vector)
    return FORM.predict(BOXES["observables"][box], ANALYSIS.config.REDSHIFTS, coefficients)[0]


def all_free_task(box):
    '''
    Step 1 for one box: all coefficients free, linear unbounded, nonlinear in their declared range.

    Parameters
    ----------
    box             ::   int
                         index into BOXES

    Returns
    -------
    vector, loss    :   ndarray, float
                         as fit_box
    '''
    # With every coefficient free, fit_box overwrites every entry of this vector (nonlinear ones by the grid and
    # Nelder-Mead, linear ones by least squares), so the engine's fold mean here only fills the array.
    start = FOLD[BOXES["suite"][box]]["engine_mu"].copy()
    return fit_box(box, tuple(ORDER), start, None)


def held_out_task(box):
    '''
    Step 2 for one held-out box: A4 and every 3-subset (A3), inside its fold's bounds.

    The box's fold is the one that holds its suite out, so the fold mean and bounds come from the other three suites.

    Parameters
    ----------
    box             ::   int
                         index into BOXES

    Returns
    -------
    result          :   dict
                         "A4": (vector, loss); subset name -> (vector, loss)
    '''
    fold       = FOLD[BOXES["suite"][box]]
    lin_bounds = {name: (fold["lin_lower"][name], fold["lin_upper"][name]) for name in FORM.lin}
    result     = {"A4": fit_box(box, tuple(ORDER), fold["mean"], lin_bounds)}
    # Subset names are the coefficient names joined by commas, e.g. "k1,E,A".
    for subset in itertools.combinations(ORDER, 3):
        result[",".join(subset)] = fit_box(box, subset, fold["mean"], lin_bounds)
    return result


def check_task(box):
    '''
    The check fit for one box: {k1, E, A} free, linear unbounded, the others at the engine's fold mean.

    Parameters
    ----------
    box             ::   int
                         index into BOXES

    Returns
    -------
    loss            :   float
                         whitened chi^2 of the box at the fit
    '''
    return fit_box(box, A1_SET, FOLD[BOXES["suite"][box]]["engine_mu"], None)[1]


def at_bound(values, lower, upper):
    '''
    Whether values sit at a bound (within AT_BOUND_FRACTION of the range width).

    Parameters
    ----------
    values, lower, upper    ::   ndarray (n,) or float
                                 fitted values and their bounds (broadcast together)

    Returns
    -------
    flags                   :   ndarray of bool
                                 True where a value is within AT_BOUND_FRACTION (upper - lower) of either bound
    '''
    tolerance = AT_BOUND_FRACTION * (upper - lower)
    return (values <= lower + tolerance) | (values >= upper - tolerance)


def load_boxes(blocks):
    '''
    The per-box arrays of box_data.npz with each box's observables, in its order.

    Parameters
    ----------
    blocks          ::   dict
                         suite -> SuiteBlock

    Returns
    -------
    boxes           :   dict
                         k (16,), suite (n_boxes,), box_row (n_boxes,), truth (n_boxes, 16), fb (n_boxes,),
                         inverse_cholesky (n_boxes, 16, 16), and observables: list over boxes of dicts
                         feature name -> one-box array (first dimension 1)
    '''
    data  = np.load(BOX_DATA)
    boxes = {"k": data["k"]}                                   # the 16 k nodes, h/Mpc (not a per-box array)
    # Per-box arrays; every BOX_STRIDE-th box (all of them unless a reduced test run asks for fewer)
    for name in ["suite", "box_row", "truth", "fb", "inverse_cholesky"]:
        boxes[name] = data[name][::BOX_STRIDE]
    # Each box's observables, sliced from its suite block at its row (first dimension kept, length 1).
    boxes["observables"] = [{name: values[[row]] for name, values in blocks[suite].obs.items()}
                            for suite, row in zip(boxes["suite"], boxes["box_row"])]
    # Spot check that box_data.npz matches the engine's data: S of every 397th box.
    for index in range(0, len(boxes["suite"]), 397):
        assert np.allclose(blocks[boxes["suite"][index]].y[boxes["box_row"][index]], boxes["truth"][index])
    return boxes


def fold_statistics(free_vectors):
    '''
    Per fold: simple mean, median, [min, max] and [1 %, 99 %] of the all-free fits over the training boxes.

    Parameters
    ----------
    free_vectors    ::   ndarray (boxes, len(ORDER))
                         step-1 fits of every box, Stage-2 coordinates

    Returns
    -------
    statistics      :   dict
                         held-out suite -> name -> {mean, median, min, max, p01, p99, trimmed_mean}
                         (trimmed_mean: mean of the values between the 1st and 99th percentiles)
    '''
    statistics = {}
    for suite in SUITES:
        # Training boxes of this fold: every box not in the held-out suite.
        training = free_vectors[BOXES["suite"] != suite]
        statistics[suite] = {}
        for position, name in enumerate(ORDER):
            values = training[:, position]
            low, high = np.percentile(values, [1, 99])
            inside = values[(values >= low) & (values <= high)]
            statistics[suite][name] = {"mean": float(values.mean()), "median": float(np.median(values)),
                                       "min": float(values.min()), "max": float(values.max()),
                                       "p01": float(low), "p99": float(high), "trimmed_mean": float(inside.mean())}
    return statistics


def main():
    '''
    Run steps 1 and 2 (or the check) and write the outputs.

    Returns
    -------
    None
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    #####################################################################
    # Engine, form, folds and boxes
    #####################################################################
    global ANALYSIS, FORM, ORDER, SUITES, BOXES, NL_LOW, NL_HIGH
    ANALYSIS = import_analyse_form(MODEL_KEY)
    ANALYSIS.v4_engine.check_engine()
    FORM          = ANALYSIS.comparison.form_from_submission(MODEL_KEY, ANALYSIS.submission_of_key(MODEL_KEY))
    blocks, folds = ANALYSIS.v4_engine.fit_form(form=FORM)        # Stage 1 + Stage 2 of the four folds
    SUITES        = list(folds)
    ORDER         = list(folds[SUITES[0]].coeff_order)
    assert all(list(fold.coeff_order) == ORDER for fold in folds.values())
    NL_LOW  = np.array([FORM.nl[name].to_coord(FORM.nl[name].lo) if name in FORM.nl else np.nan for name in ORDER])
    NL_HIGH = np.array([FORM.nl[name].to_coord(FORM.nl[name].hi) if name in FORM.nl else np.nan for name in ORDER])
    BOXES   = load_boxes(blocks)
    for suite in SUITES:
        FOLD[suite] = {"engine_mu": np.asarray(folds[suite].s2.mu, float)}      # Stage-2 fold mean mu
    print(f"{LABEL}: key {MODEL_KEY}, coefficients {ORDER} (linear {FORM.lin}), {len(BOXES['suite'])} boxes", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = ANALYSIS.NUMBER_OF_WORKERS
    boxes   = list(range(len(BOXES["suite"])))
    # fork: the workers inherit the module globals filled above.
    context = multiprocessing.get_context("fork")

    #####################################################################
    # Check only: {k1, E, A} against the reference fits of round 3
    #####################################################################
    if CHECK_ONLY:
        if not CHECK_REFERENCE.exists():
            sys.exit(f"{CHECK_REFERENCE} is not included in this release: the check cannot run; run the two steps "
                     f"(no 'check' argument)")
        reference = np.load(CHECK_REFERENCE)
        assert np.array_equal(reference["box_row"], BOXES["box_row"])
        with context.Pool(workers) as pool:
            losses = np.array(pool.map(check_task, boxes, chunksize=4))
        # Positive difference: our fit is worse than the reference on that box.
        difference = losses - reference["loss_no_prior"]
        print(f"check {A1_SET} vs round 3 Nelder-Mead: worse on {int(np.sum(difference > 1e-6))} boxes,"
              f" largest worse {difference.max():.3g}, better on {int(np.sum(difference < -1e-6))} boxes,"
              f" median change {np.median(difference):.3g}", flush=True)
        return

    #####################################################################
    # Step 1: all-free fits of every box, then the fold statistics
    #####################################################################
    with context.Pool(workers) as pool:
        step1 = pool.map(all_free_task, boxes, chunksize=4)
    free_vectors = np.array([vector for vector, _ in step1])           # (n_boxes, len(ORDER))
    free_losses  = np.array([loss for _, loss in step1])               # (n_boxes,)
    statistics   = fold_statistics(free_vectors)
    # Fold rule for step 2: the simple mean of the training fits; linear bounds [min, max] of the training fits.
    for suite in SUITES:
        FOLD[suite]["mean"]      = np.array([statistics[suite][name]["mean"] for name in ORDER])
        FOLD[suite]["lin_lower"] = {name: statistics[suite][name]["min"] for name in FORM.lin}
        FOLD[suite]["lin_upper"] = {name: statistics[suite][name]["max"] for name in FORM.lin}
        line = "  ".join(f"{name} {statistics[suite][name]['mean']:.4g} (med {statistics[suite][name]['median']:.4g},"
                         f" [{statistics[suite][name]['min']:.4g}, {statistics[suite][name]['max']:.4g}],"
                         f" 1-99% [{statistics[suite][name]['p01']:.4g}, {statistics[suite][name]['p99']:.4g}])"
                         for name in ORDER)
        print(f"fold {suite}: {line}", flush=True)

    #####################################################################
    # Step 2: held-out fits (A4 and every 3-subset) inside each fold's bounds
    #####################################################################
    # The pool is forked again so that the workers see the fold means and bounds just stored in FOLD.
    with context.Pool(workers) as pool:
        step2 = pool.map(held_out_task, boxes, chunksize=2)
    fit_names = ["A4"] + [",".join(subset) for subset in itertools.combinations(ORDER, 3)]
    arrays    = {"k": BOXES["k"], "suite": BOXES["suite"], "box_row": BOXES["box_row"], "truth": BOXES["truth"],
                 "fb": BOXES["fb"], "order": np.array(ORDER), "fit_names": np.array(fit_names),
                 "free_vectors": free_vectors, "free_losses": free_losses,
                 "free_prediction": np.array([prediction(vector, box) for box, vector in enumerate(free_vectors)])}
    # Bounds of every coefficient for each box, (n_boxes, len(ORDER)): the fold's linear bounds, or the declared
    # range for nonlinear coefficients; used for the at-bound flags.
    lin_lower = np.array([[FOLD[suite]["lin_lower"].get(name, NL_LOW[i]) for i, name in enumerate(ORDER)]
                          for suite in BOXES["suite"]])
    lin_upper = np.array([[FOLD[suite]["lin_upper"].get(name, NL_HIGH[i]) for i, name in enumerate(ORDER)]
                          for suite in BOXES["suite"]])
    summary = {"label": LABEL, "key": MODEL_KEY, "order": ORDER, "linear": list(FORM.lin), "fold_statistics": statistics,
               "fold_rule": "simple mean of the all-free per-box fits of the training boxes, Stage-2 coordinates",
               "at_bound_share": {}}
    # One set of npz arrays per fit, numbered in fit_names order: vector_<i> (n_boxes, len(ORDER)), loss_<i>
    # (n_boxes,), prediction_<i> (n_boxes, 16), at_bound_<i> (n_boxes, n_free).
    for index, name in enumerate(fit_names):
        vectors = np.array([result[name][0] for result in step2])
        free    = ORDER if name == "A4" else name.split(",")
        columns = [ORDER.index(coefficient) for coefficient in free]
        flags   = at_bound(vectors[:, columns], lin_lower[:, columns], lin_upper[:, columns])
        arrays[f"vector_{index}"]     = vectors
        arrays[f"loss_{index}"]       = np.array([result[name][1] for result in step2])
        arrays[f"prediction_{index}"] = np.array([prediction(vector, box) for box, vector in enumerate(vectors)])
        arrays[f"at_bound_{index}"]   = flags
        # Share of boxes with any free coefficient at a bound, and the share per coefficient.
        summary["at_bound_share"][name] = {"any": float(np.mean(flags.any(axis=1))),
                                           **{coefficient: float(np.mean(flags[:, j])) for j, coefficient in enumerate(free)}}
    # A reduced test run says so in its summary (a full run writes no such key)
    if BOX_STRIDE > 1:
        summary["test_box_stride"] = BOX_STRIDE
    np.savez_compressed(OUTPUT_DIR / f"ours_{LABEL}.npz", **arrays)
    (OUTPUT_DIR / f"ours_{LABEL}.json").write_text(json.dumps(summary, indent=1))
    print(f"== {LABEL} done: median all-free loss {np.median(free_losses):.3f}", flush=True)


if __name__ == "__main__":
    main()
