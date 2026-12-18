"""
BCemu side of the rank-1 vs BCemu comparison.

BCemu2021's BCM_7param is fitted per box by the unchanged functions of the fair BCemu test
(paper_figures/bcemu_comparison/fit_bcemu_fair.py, next to this script, imported, not edited). Differences from that
run:
  boxes       only boxes with Omega_b/Omega_m inside BCemu's domain [0.10, 0.25], in every suite (no clipping); the
              fold values come from these boxes only
  fold rule   the median (not the simple mean) of the 7-free fits of the training boxes, as for rank 1
  free set    BCemu's own 3-parameter model, log10Mc, thej, deta, the other four at the fold median
Steps:
  1. all 7 free for every in-domain box (Sobol 2048 + defaults, L-BFGS-B from the 4 best; step 1 of the fair test)
  2. per held-out box: the 3 free (grid 9 x 9 x 6 + the fold point + the box's step-1 fit, L-BFGS-B from each),
     and the zero-shot prediction at the fold median
Check: the step-1 losses are compared with those of the original fair-test run (same seeds, same algorithm), if its
output reference_fits/bcemu.npz is present; that file (20 MB) is not included in this release, so by default the check
is skipped with a message.

The seven BCemu baryonification parameters, in the order of FAIR.NAMES, are log10Mc, mu, thej, gamma, delta, eta and
deta (BCM_7param); the three-parameter model frees log10Mc, thej and deta. The loss of every fit is the whitened chi^2
|L^-1 (S_model - S_b)|^2 of one box, with the per-box inverse Cholesky factor L^-1 stored in box_data.npz, the same
whitening fit_engine_form_in_domain.py uses for our forms.

Pipeline position
-----------------
Inputs : agentic_loop/scratch/round3/bcemu_comparison/box_data.npz (per box: k (16,) in h/Mpc, suite, box_row,
         truth = measured S (16,), fb = Omega_b/Omega_m, inverse_cholesky (16, 16)), the fair-test module
         fit_bcemu_fair.py, and (optional, for the check) the fair test's step-1 output reference_fits/bcemu.npz.
Output : bcemu_comparison/out/bcemu_in_domain.npz, with the same arrays as the outputs of
         fit_engine_form_in_domain.py (parameter_names has 7 entries here); compare_literature.py reads it.
Environment variables (optional):
    COMPARISON_WORKERS     worker processes of each fork pool (default 7)
    COMPARISON_MAX_BOXES   reduced test run: only the first N in-domain boxes of each suite are fitted, and the output
                           is bcemu_in_domain_first<N>boxes.npz, so the full output is never replaced (default: all)
Needs an environment with BCemu installed (pip install BCemu; BCemu is not in requirements.txt). The full run fits
2939 boxes twice and takes hours on 7 cores.
Run (from the repository root):  python paper_figures/bcemu_comparison/fit_bcemu_in_domain.py
Reduced test run:  COMPARISON_WORKERS=1 COMPARISON_MAX_BOXES=2 python paper_figures/bcemu_comparison/fit_bcemu_in_domain.py
"""
import importlib.util
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Paths and settings
#####################################################################
COMPARISON_DIR       = Path(__file__).resolve().parent
REPOSITORY_ROOT      = COMPARISON_DIR.parents[1]                                         # the repository root
LOOP_DIR             = REPOSITORY_ROOT / "agentic_loop"                                  # the agentic_loop folder
FAIR_BCEMU_SCRIPT    = COMPARISON_DIR / "fit_bcemu_fair.py"                              # read only
REFERENCE_BCEMU_FITS = COMPARISON_DIR / "reference_fits" / "bcemu.npz"   # optional, for the check (not included)
BOX_DATA             = LOOP_DIR / "scratch" / "round3" / "bcemu_comparison" / "box_data.npz"   # read only

FREE_SET          = ("log10Mc", "thej", "deta")      # BCemu's 3-parameter model (BCM_3param)
BCEMU_FB_RANGE    = (0.10, 0.25)                     # BCemu2021 domain of Omega_b/Omega_m
NUMBER_OF_WORKERS = int(os.environ.get("COMPARISON_WORKERS", "7"))                       # processes of each fork pool
# reduced test run (COMPARISON_MAX_BOXES): the first N in-domain boxes of each suite; None (the default) fits them all
MAX_BOXES         = int(os.environ["COMPARISON_MAX_BOXES"]) if "COMPARISON_MAX_BOXES" in os.environ else None
REDUCED_SUFFIX    = f"_first{MAX_BOXES}boxes" if MAX_BOXES is not None else ""
OUTPUT_FILE       = COMPARISON_DIR / "out" / f"bcemu_in_domain{REDUCED_SUFFIX}.npz"


def load_fair_module():
    '''
    Import the fair BCemu test's script as a module (registered in sys.modules, so that worker processes can
    find its functions).

    Returns
    -------
    module          :   module
                         fit_bcemu_fair.py
    '''
    specification = importlib.util.spec_from_file_location("fit_bcemu_fair", FAIR_BCEMU_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    sys.modules["fit_bcemu_fair"] = module
    try:
        specification.loader.exec_module(module)
    except ModuleNotFoundError as error:
        if error.name != "BCemu":
            raise
        sys.exit("This script needs the BCemu emulator, which is not in requirements.txt: install it with"
                 " 'pip install BCemu' (the paper used BCemu 2.0.6) and run it again.")
    return module


# The fair-test module, imported once at module level (worker processes inherit it through fork).
FAIR = load_fair_module()


def in_domain_mask(cosmic_baryon_fraction):
    '''
    Boxes whose Omega_b/Omega_m lies inside BCemu's domain.

    Parameters
    ----------

    cosmic_baryon_fraction  ::   numpy.ndarray
                                 1d array of Omega_b/Omega_m per box


    Returns
    -------
    mask                    :   numpy.ndarray
                                 1d array of bool
    '''
    lower = BCEMU_FB_RANGE[0]
    upper = BCEMU_FB_RANGE[1]
    return (cosmic_baryon_fraction >= lower) & (cosmic_baryon_fraction <= upper)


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


def check_against_reference(free_losses, box_indices):
    '''
    Compare the step-1 losses with those of the original fair-test run, box by box, if its output is present.

    Parameters
    ----------

    free_losses     ::   numpy.ndarray
                         1d array, the step-1 (7-free) whitened loss of every fitted box

    box_indices     ::   numpy.ndarray
                         1d array of int, the positions of those boxes in box_data.npz
    '''
    if not REFERENCE_BCEMU_FITS.exists():
        print(f"check skipped: the original fair-test fits ({REFERENCE_BCEMU_FITS.name}, 20 MB) are not included in"
              f" this release", flush=True)
        return
    reference_fits   = np.load(REFERENCE_BCEMU_FITS)
    reference_losses = reference_fits["free_losses"][box_indices]
    print(f"check against the reference fits: median |loss change| {np.median(np.abs(free_losses - reference_losses)):.2e},"
          f" local lower on {int(np.sum(free_losses < reference_losses - 1e-6))} boxes,"
          f" higher on {int(np.sum(free_losses > reference_losses + 1e-6))}", flush=True)


def held_out_task(task):
    '''
    The 3-free fit of one held-out box, the other parameters at its fold's median.

    Besides the fair test's grid over the free parameters, two extra starting points are tried: the fold median and
    the box's own step-1 fit, each restricted to the free parameters.

    Parameters
    ----------

    task            ::   tuple
                         (box dict, fold vector (7,), step-1 vector (7,))


    Returns
    -------
    vector          :   numpy.ndarray
                         1d array (7,), the fitted parameters over FAIR.NAMES

    loss            :   float
                         whitened loss of the fit
    '''
    box, fold_vector, step1_vector = task
    free_index   = [FAIR.NAMES.index(name) for name in FREE_SET]
    extra_starts = [fold_vector[free_index], step1_vector[free_index]]
    return FAIR.fit_subset(box, FREE_SET, fold_vector, FAIR.subset_grid(FREE_SET), extra_starts)


def main():
    '''
    Fit every in-domain box (step 1), form the fold medians, fit the held-out boxes (step 2) and save.

    Writes OUTPUT_FILE (npz) and prints progress and summary lines.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Load the per-box data and initialise the fair-test module with its k grid in this process (the worker pools
    # below run the same initialiser), then run the module's own checks.
    start_time = time.time()
    data       = np.load(BOX_DATA)
    FAIR.initialise_worker(data["k"])
    FAIR.check_spline()
    assert tuple(FAIR.FB_RANGE) == BCEMU_FB_RANGE, f"BCemu domain {FAIR.FB_RANGE}"

    # Keep only the in-domain boxes; each box is handed to the workers as a small dict. Its position in
    # box_data.npz doubles as its random seed, so the fits match the fair-test run.
    keep          = in_domain_mask(data["fb"])
    if MAX_BOXES is not None:
        keep = first_boxes_of_each_suite(keep, data["suite"], MAX_BOXES)      # reduced test run
    box_indices   = np.where(keep)[0]                    # positions in box_data.npz
    suites        = data["suite"][keep]
    boxes         = []
    for index in box_indices:
        boxes.append({"truth": data["truth"][index], "fb": float(data["fb"][index]),
                      "inverse_cholesky": data["inverse_cholesky"][index], "seed": int(index)})
    print(f"{len(boxes)} of {len(data['fb'])} boxes inside Omega_b/Omega_m {BCEMU_FB_RANGE}", flush=True)

    # Step 1: all seven parameters free for every in-domain box.
    context = multiprocessing.get_context("fork")
    with context.Pool(NUMBER_OF_WORKERS, initializer=FAIR.initialise_worker, initargs=(data["k"],)) as pool:
        step1 = pool.map(FAIR.step1_task, boxes, chunksize=4)
    free_vectors = np.array([vector for vector, _ in step1])           # (boxes, 7)
    free_losses  = np.array([loss for _, loss in step1])
    print(f"step 1 done ({time.time() - start_time:.0f} s); median 7-free loss {np.median(free_losses):.3f}", flush=True)

    # Check: step 1 should reproduce the original fair-test run box by box.
    check_against_reference(free_losses, box_indices)

    # Fold values: for each held-out suite, the median of the step-1 fits over the boxes of the other three suites.
    # dict.fromkeys keeps the suites in their order of first appearance in box_data.npz.
    suite_order  = list(dict.fromkeys(data["suite"]))
    fold_vectors = {}
    for suite in suite_order:
        training            = free_vectors[suites != suite]
        fold_vectors[suite] = np.median(training, axis=0)
        values = "  ".join(f"{name} {value:.3f}" for name, value in zip(FAIR.NAMES, fold_vectors[suite]))
        print(f"fold {suite}: {values}", flush=True)

    # Step 2: per held-out box, fit log10Mc, thej and deta with the other four parameters at its fold median.
    tasks = [(box, fold_vectors[suite], vector) for box, suite, vector in zip(boxes, suites, free_vectors)]
    with context.Pool(NUMBER_OF_WORKERS, initializer=FAIR.initialise_worker, initargs=(data["k"],)) as pool:
        step2 = pool.map(held_out_task, tasks, chunksize=4)
    vectors = np.array([vector for vector, _ in step2])                # (boxes, 7)
    losses  = np.array([loss for _, loss in step2])

    # Predicted S of the step-2 fits, and the zero-shot prediction at the fold median with its whitened loss.
    # FAIR.suppression and FAIR.losses take a stack of parameter vectors, hence the [None, :] and the [0].
    predictions      = []
    zero_shots       = []
    zero_shot_losses = []
    for box, suite, vector in zip(boxes, suites, vectors):
        fold_vector = fold_vectors[suite]
        predictions.append(FAIR.suppression(vector[None, :], box["fb"])[0])
        zero_shots.append(FAIR.suppression(fold_vector[None, :], box["fb"])[0])
        zero_shot_losses.append(float(FAIR.losses(fold_vector[None, :], box)[0]))

    # Flag free parameters that ended at a bound of their range, then save the arrays compare_literature.py reads.
    free_index = [FAIR.NAMES.index(name) for name in FREE_SET]
    at_bound   = FAIR.at_bound(vectors[:, free_index], free_index)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_FILE, k=data["k"], suite=suites, box_row=data["box_row"][keep],
                        box_index=box_indices, truth=data["truth"][keep], fb=data["fb"][keep],
                        parameter_names=np.array(FAIR.NAMES), free_set=np.array(FREE_SET),
                        suite_order=np.array(suite_order),
                        fold_vectors=np.array([fold_vectors[suite] for suite in suite_order]),
                        free_vectors=free_vectors, free_losses=free_losses,
                        vector=vectors, loss=losses, prediction=np.array(predictions),
                        zero_shot=np.array(zero_shots), zero_shot_loss=np.array(zero_shot_losses),
                        at_bound=at_bound)
    print(f"== BCemu done ({time.time() - start_time:.0f} s): median held-out loss {np.median(losses):.3f};"
          f" at a bound {np.mean(at_bound.any(axis=1)):.0%}; {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
