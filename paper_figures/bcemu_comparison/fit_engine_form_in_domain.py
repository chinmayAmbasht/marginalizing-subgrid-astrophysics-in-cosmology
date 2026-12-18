"""
Engine-form side of the literature comparison (rank 1 against BCemu on equal grounds, plus van Daalen+20): rank 1
(T64), the van Daalen+20 refit (VD) or the toy model v2 (TOYV2), treated exactly as fit_bcemu_in_domain.py treats
BCemu.

The form is fitted per box by the unchanged functions of the fair BCemu test
(agentic_loop/scratch/bcemu_fair/fit_ours_fair.py, imported, not edited) on the local v4 engine:
  boxes       only boxes with Omega_b/Omega_m inside BCemu's domain [0.10, 0.25], in every suite; the fold values come
              from these boxes only
  fold rule   the median of the all-free fits of the training boxes (Stage-2 coordinates), as for BCemu
  free set    3 coefficients per box, the others at the fold median:
                T64  {k1, E, A}: the M = 3 set of rank 1's evidence ladder
                VD   {b, C, A}: van Daalen's evidence-ladder path {b} -> {b, C}, with its amplitude A (as rank 1's A)
  bounds      nonlinear coefficients in their declared range; linear ones within [min, max] of the training fits
Steps:
  1. all coefficients free for every in-domain box (linear unbounded; step 1 of the fair test). VD has 4 nonlinear
     coefficients, beyond the fair test's grids (1 or 2): its step-1 grid is 11 per axis, the node count of the
     paper's van Daalen refit (model_comparison_cfit.VAN_DAALEN_NODES)
  2. per held-out box: the 3 free (grid + Nelder-Mead, linear coefficients profiled), and the zero-shot prediction
     at the fold median
Check (T64 only): the step-1 losses are compared with those of the original fair-test run
(reference_fits/ours_T64.npz, its step-1 output, shipped next to this script).

The loss of every fit is the whitened chi^2 |L^-1 (S_model - S_b)|^2 of one box, with L the Cholesky factor of the
box's likelihood covariance (the per-box whitening stored in agentic_loop/scratch/round3/bcemu_comparison/
box_data.npz). "Stage-2 coordinates" means linear amplitudes as they are and log-spaced scales as log10 of h/Mpc.

Pipeline position
-----------------
Inputs : the model's submission JSON (see MODEL_SETTINGS), box_data.npz (read by the fair-test module), the
         processed CAMELS data that the v4 engine loads, and for the T64 check reference_fits/ours_T64.npz.
Output : bcemu_comparison/out/rank1_in_domain.npz (T64), vandaalen_in_domain.npz (VD) or toy_v2_in_domain.npz
         (TOYV2). compare_literature.py (the literature appendix figure) and
         coefficients/far_ejection_reach_by_suite.py read them.
         Arrays in the npz (B = number of in-domain boxes, P = number of coefficients, 16 k bins):
           k (16,) h/Mpc; suite (B,); box_row (B,) row in the engine's suite block; box_index (B,) row in
           box_data.npz; truth (B, 16) measured S; fb (B,) Omega_b/Omega_m; parameter_names (P,);
           free_set (3,); suite_order (4,); fold_vectors (4, P) fold medians; free_vectors (B, P) and
           free_losses (B,) of step 1; vector (B, P) and loss (B,) of step 2; prediction (B, 16) of step 2;
           zero_shot (B, 16) and zero_shot_loss (B,) at the fold median; at_bound (B, 3) bool per free coefficient.
Environment variables (optional):
    COMPARISON_CACHE_DIR   the engine's cache folder (default: cache/ next to this script, git-ignored)
    PK_NPAR                processes of the engine's fold fits (default 4)
    COMPARISON_WORKERS     worker processes of each fork pool of the per-box fits (default 7)
    COMPARISON_MAX_BOXES   reduced test run: only the first N in-domain boxes of each suite are fitted, and the output
                           name gets the suffix _first<N>boxes, so the full output is never replaced (default: all)
The full run fits 2939 boxes twice and takes hours on 7 cores.
Run (from the repository root):  python paper_figures/bcemu_comparison/fit_engine_form_in_domain.py T64|VD|TOYV2
Reduced test run:  PK_NPAR=1 COMPARISON_WORKERS=1 COMPARISON_MAX_BOXES=2 \
                       python paper_figures/bcemu_comparison/fit_engine_form_in_domain.py T64
"""
import importlib.util
import multiprocessing
import os
import sys
import time
import types
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
# The engine modules read PK_NS_DIR (cache folder) and PK_FROZEN (freeze file) when imported.
COMPARISON_DIR       = Path(__file__).resolve().parent
REPOSITORY_ROOT      = COMPARISON_DIR.parents[1]                                         # the repository root
ENGINE_DIR           = REPOSITORY_ROOT / "agentic_loop"                                  # holds v4_engine.py
LOOP_DIR             = REPOSITORY_ROOT / "agentic_loop"                                  # the agentic_loop folder
FAIR_DIR             = LOOP_DIR / "scratch" / "bcemu_fair"
FAIR_OURS_SCRIPT     = FAIR_DIR / "fit_ours_fair.py"                                     # read only
REFERENCE_RANK1_FITS = COMPARISON_DIR / "reference_fits" / "ours_T64.npz"                # read only, for the T64 check
MODEL_KEYS           = ("T64", "VD", "TOYV2")                                            # the models this script fits
if len(sys.argv) < 2 or sys.argv[1] not in MODEL_KEYS:
    sys.exit("usage: python paper_figures/bcemu_comparison/fit_engine_form_in_domain.py T64|VD|TOYV2")
MODEL_KEY            = sys.argv[1]                                                       # T64, VD or TOYV2
CACHE_DIR            = Path(os.environ.get("COMPARISON_CACHE_DIR", COMPARISON_DIR / "cache")) / MODEL_KEY

os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")               # engine cache folder, one per model
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")     # freeze file, one per model
os.environ.setdefault("PK_NPAR", "4")                         # the four folds in parallel
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np                       # noqa: E402

import v4_engine                         # noqa: E402  installs the engine
import core.data.camels_inputs as camels_inputs     # noqa: E402

#####################################################################
# Settings
#####################################################################
# per model: submission, nonlinear grid nodes of the engine form (None: the loop's rule), free set, output file
MODEL_SETTINGS = {"T64": {"submission": LOOP_DIR / "submissions" / "R22_A_combo_k0_Gret.json",   # as submitted
                          "nodes": None, "free": ("k1", "E", "A"), "output": "rank1_in_domain.npz"},
                  "VD":  {"submission": None,                       # the v3 resolver's van Daalen+20 refit
                          "nodes": v4_engine.VAN_DAALEN_NODES, "free": ("b", "C", "A"),
                          "output": "vandaalen_in_domain.npz"},
                  # toy model v2 (no condensation term) of Sec. V B, freed as rank 1 is
                  "TOYV2": {"submission": (REPOSITORY_ROOT / "paper_figures" / "toy_model" / "loop_matched"
                                           / "toy_v2_nocond_submission.json"),
                            "nodes": None, "free": ("k1", "E", "A"), "output": "toy_v2_in_domain.npz"}}
SETTINGS          = MODEL_SETTINGS[MODEL_KEY]
FREE_SET          = SETTINGS["free"]
FOUR_AXIS_GRID    = 11                    # grid points per axis with 4 free nonlinear coefficients (VD step 1)
BCEMU_FB_RANGE    = (0.10, 0.25)          # BCemu2021 domain of Omega_b/Omega_m
NUMBER_OF_WORKERS = int(os.environ.get("COMPARISON_WORKERS", "7"))     # processes of each fork pool
# reduced test run (COMPARISON_MAX_BOXES): the first N in-domain boxes of each suite; None (the default) fits them all
MAX_BOXES         = int(os.environ["COMPARISON_MAX_BOXES"]) if "COMPARISON_MAX_BOXES" in os.environ else None
REDUCED_SUFFIX    = f"_first{MAX_BOXES}boxes" if MAX_BOXES is not None else ""
OUTPUT_FILE       = COMPARISON_DIR / "out" / SETTINGS["output"].replace(".npz", f"{REDUCED_SUFFIX}.npz")


def load_fair_module():
    '''
    Import the fair BCemu test's script for our forms as a module. It reads (label, harness, key) from sys.argv at
    import; only the label is used here, for nothing that is written.

    sys.argv is swapped for the import and restored afterwards. The module is registered in sys.modules so that
    forked worker processes can resolve its functions. Its GRID_POINTS table (grid points per nonlinear axis, keyed
    by the number of free nonlinear coefficients) only covers 0, 1 and 2, so an entry for 4 is added for VD.

    Returns
    -------
    module          :   module
                         fit_ours_fair.py, with a grid for 4 free nonlinear coefficients added
    '''
    saved_arguments = sys.argv
    sys.argv        = [str(FAIR_OURS_SCRIPT), MODEL_KEY, "loop", MODEL_KEY]
    specification   = importlib.util.spec_from_file_location("fit_ours_fair", FAIR_OURS_SCRIPT)
    module          = importlib.util.module_from_spec(specification)
    sys.modules["fit_ours_fair"] = module
    specification.loader.exec_module(module)
    sys.argv = saved_arguments
    module.GRID_POINTS[4] = FOUR_AXIS_GRID
    return module


def submission_file():
    '''
    The submission json of the model: rank 1's loop submission, the toy v2 submission, or the van Daalen+20 refit
    from the v3 resolver.

    Returns
    -------
    path            :   pathlib.Path
                         submission (expr, lin, nl, roles, features)
    '''
    if SETTINGS["submission"] is not None:
        return SETTINGS["submission"]
    # VD has no loop submission: the engine's resolver gives the path of its van Daalen+20 refit
    return v4_engine.restricted_rescore.submission_path(MODEL_KEY)


# The fair-test module, imported once at module level (worker processes inherit it through fork).
FAIR = load_fair_module()


def install_form(form, blocks, folds):
    '''
    Set the module globals the fair-test functions read: the form, coefficient order, folds, boxes and ranges.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the model's engine form (rank 1, van Daalen+20 or toy v2)

    blocks          ::   dict
                         suite -> SuiteBlock

    folds           ::   dict
                         held-out suite -> FoldFit
    '''
    # the fair-test module only uses ANALYSIS.config (for the redshift list), so a namespace stands in for it
    FAIR.ANALYSIS = types.SimpleNamespace(config=v4_engine.config)
    FAIR.FORM     = form
    FAIR.SUITES   = list(folds)                                     # held-out suite order of the folds
    FAIR.ORDER    = list(folds[FAIR.SUITES[0]].coeff_order)         # coefficient order of every vector (Stage-2)

    # declared range of each nonlinear coefficient in Stage-2 coordinates (NaN for linear amplitudes)
    FAIR.NL_LOW   = np.array([form.nl[name].to_coord(form.nl[name].lo) if name in form.nl else np.nan
                              for name in FAIR.ORDER])
    FAIR.NL_HIGH  = np.array([form.nl[name].to_coord(form.nl[name].hi) if name in form.nl else np.nan
                              for name in FAIR.ORDER])
    FAIR.BOXES    = FAIR.load_boxes(blocks)          # asserts that box_data.npz matches the local data

    # the engine's Stage-2 fold mean mu: the starting point of the step-1 fits (only its linear entries are
    # overwritten there)
    for suite in FAIR.SUITES:
        FAIR.FOLD[suite] = {"engine_mu": np.asarray(folds[suite].s2.mu, float)}


def first_boxes_of_each_suite(keep, suite_of_box, max_boxes):
    '''
    Reduce a box selection to its first max_boxes boxes in each suite (for a reduced test run).

    Parameters
    ----------

    keep            ::   numpy.ndarray
                         1d array of bool, the selected boxes (one entry per box of box_data.npz)

    suite_of_box    ::   numpy.ndarray
                         1d array of str, the suite of every box

    max_boxes       ::   int
                         number of selected boxes to keep in each suite, in the order of box_data.npz


    Returns
    -------
    reduced_keep    :   numpy.ndarray
                         1d array of bool, the first max_boxes selected boxes of each suite
    '''
    reduced_keep = np.zeros_like(keep)
    for suite in dict.fromkeys(suite_of_box):
        selected_in_suite = np.where(keep & (suite_of_box == suite))[0]
        reduced_keep[selected_in_suite[:max_boxes]] = True
    return reduced_keep


def held_out_task(task):
    '''
    The 3-free fit of one held-out box, the other coefficients at its fold's median.

    Parameters
    ----------

    task            ::   tuple
                         (box index, fold vector (5,), linear bounds dict name -> (lower, upper))


    Returns
    -------
    vector          :   numpy.ndarray
                         1d array (5,), Stage-2 coordinates over FAIR.ORDER

    loss            :   float
                         whitened loss of the fit
    '''
    box, fold_vector, linear_bounds = task
    return FAIR.fit_box(box, FREE_SET, fold_vector, linear_bounds)


def whitened_loss(prediction, box):
    '''
    The whitened loss |L^-1 (S_model - S_b)|^2 of one prediction, as the fits minimise it.

    Parameters
    ----------

    prediction      ::   numpy.ndarray
                         1d array (16,), S_model of the box on the 16 k bins

    box             ::   int
                         index into FAIR.BOXES


    Returns
    -------
    loss            :   float
                         whitened loss (a chi^2, dimensionless)
    '''
    # L^-1 is the stored inverse Cholesky factor of the box's covariance, so |L^-1 r|^2 = r^T C^-1 r
    residual = FAIR.BOXES["inverse_cholesky"][box] @ (prediction - FAIR.BOXES["truth"][box])
    return float(residual @ residual)


def main():
    '''
    Fit every in-domain box (step 1), form the fold medians, fit the held-out boxes (step 2) and save.

    Writes OUTPUT_FILE (npz, arrays listed in the module docstring) and prints progress and summary lines.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Build the model's engine form and fit its four folds; the folds only supply the coefficient order and the
    # starting point of step 1 here, not the fold values (those are the medians formed below).
    start_time = time.time()
    v4_engine.check_engine()
    form          = v4_engine.comparison.form_from_submission(MODEL_KEY, submission_file(), SETTINGS["nodes"])
    blocks, folds = v4_engine.fit_form(form)
    install_form(form, blocks, folds)
    order = FAIR.ORDER

    # Keep only the boxes whose cosmic baryon fraction lies inside BCemu's domain, in every suite.
    cosmic_fraction = FAIR.BOXES["fb"]                                  # Omega_b/Omega_m per box
    keep            = (cosmic_fraction >= BCEMU_FB_RANGE[0]) & (cosmic_fraction <= BCEMU_FB_RANGE[1])
    if MAX_BOXES is not None:
        keep = first_boxes_of_each_suite(keep, FAIR.BOXES["suite"], MAX_BOXES)    # reduced test run
    box_indices     = np.where(keep)[0]                                 # positions in box_data.npz
    suites          = FAIR.BOXES["suite"][keep]
    print(f"{MODEL_KEY}: coefficients {order}; {len(box_indices)} of {len(keep)} boxes inside Omega_b/Omega_m"
          f" {BCEMU_FB_RANGE} ({time.time() - start_time:.0f} s)", flush=True)

    # Step 1: all coefficients free for every in-domain box (linear unbounded, nonlinear in their declared range).
    context = multiprocessing.get_context("fork")
    with context.Pool(NUMBER_OF_WORKERS) as pool:
        step1 = pool.map(FAIR.all_free_task, list(box_indices), chunksize=4)
    free_vectors = np.array([vector for vector, _ in step1])           # (boxes, 5), Stage-2 coordinates
    free_losses  = np.array([loss for _, loss in step1])
    print(f"step 1 done ({time.time() - start_time:.0f} s); median all-free loss {np.median(free_losses):.3f}", flush=True)

    # Check (rank 1 only): step 1 should reproduce the original fair-test run box by box.
    if MODEL_KEY == "T64":
        reference_fits        = np.load(REFERENCE_RANK1_FITS)
        reference_losses = reference_fits["free_losses"][box_indices]
        print(f"check against the reference fits: median |loss change| {np.median(np.abs(free_losses - reference_losses)):.2e},"
              f" local lower on {int(np.sum(free_losses < reference_losses - 1e-6))} boxes,"
              f" higher on {int(np.sum(free_losses > reference_losses + 1e-6))}", flush=True)

    # Fold values: for each held-out suite, the median of the step-1 fits over the boxes of the other three suites
    # (Stage-2 coordinates), and the [min, max] of each linear coefficient over those boxes as its step-2 bounds.
    fold_vectors  = {}
    linear_bounds = {}
    for suite in FAIR.SUITES:
        training             = free_vectors[suites != suite]
        fold_vectors[suite]  = np.median(training, axis=0)
        linear_bounds[suite] = {name: (float(training[:, order.index(name)].min()),
                                       float(training[:, order.index(name)].max())) for name in form.lin}
        values = "  ".join(f"{name} {value:.4g}" for name, value in zip(order, fold_vectors[suite]))
        print(f"fold {suite} (Stage-2 coordinates): {values}", flush=True)

    # Step 2: per held-out box, fit the 3 free coefficients with the others at its fold median.
    tasks = [(int(box), fold_vectors[suite], linear_bounds[suite]) for box, suite in zip(box_indices, suites)]
    with context.Pool(NUMBER_OF_WORKERS) as pool:
        step2 = pool.map(held_out_task, tasks, chunksize=4)
    vectors = np.array([vector for vector, _ in step2])                # (boxes, 5)
    losses  = np.array([loss for _, loss in step2])

    # Predictions of the step-2 fits, and the zero-shot prediction (all coefficients at the fold median) with its
    # whitened loss.
    predictions      = []
    zero_shots       = []
    zero_shot_losses = []
    for box, suite, vector in zip(box_indices, suites, vectors):
        zero_shot = FAIR.prediction(fold_vectors[suite], int(box))
        predictions.append(FAIR.prediction(vector, int(box)))
        zero_shots.append(zero_shot)
        zero_shot_losses.append(whitened_loss(zero_shot, int(box)))

    # Flag the free coefficients that ended at a bound: the fold's linear [min, max], or the declared range of a
    # nonlinear coefficient (box by box, since the linear bounds depend on the box's fold).
    free_index = [order.index(name) for name in FREE_SET]
    lower      = np.array([[linear_bounds[suite][name][0] if name in form.lin else FAIR.NL_LOW[order.index(name)]
                            for name in FREE_SET] for suite in suites])                          # (boxes, 3)
    upper      = np.array([[linear_bounds[suite][name][1] if name in form.lin else FAIR.NL_HIGH[order.index(name)]
                            for name in FREE_SET] for suite in suites])                          # (boxes, 3)
    at_bound   = FAIR.at_bound(vectors[:, free_index], lower, upper)

    # Save everything the figure scripts read.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_FILE, k=FAIR.BOXES["k"], suite=suites, box_row=FAIR.BOXES["box_row"][keep],
                        box_index=box_indices, truth=FAIR.BOXES["truth"][keep], fb=cosmic_fraction[keep],
                        parameter_names=np.array(order), free_set=np.array(FREE_SET),
                        suite_order=np.array(FAIR.SUITES),
                        fold_vectors=np.array([fold_vectors[suite] for suite in FAIR.SUITES]),
                        free_vectors=free_vectors, free_losses=free_losses,
                        vector=vectors, loss=losses, prediction=np.array(predictions),
                        zero_shot=np.array(zero_shots), zero_shot_loss=np.array(zero_shot_losses),
                        at_bound=at_bound)
    print(f"== {MODEL_KEY} done ({time.time() - start_time:.0f} s): median held-out loss {np.median(losses):.3f};"
          f" at a bound {np.mean(at_bound.any(axis=1)):.0%}; {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
