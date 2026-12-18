"""Recompute the per-box losses of the multistart MAP fits and compare them with the stored ones.

results/multistart_per_box_losses/<key>__<prior>__<R>.npz holds, for each fit that regenerate_inputs.py uses, one
entry per held-out box (3726 boxes): the zero-shot loss L_0 ("L0"), the multistart per-box MAP loss L_MAP ("L_new"),
and search diagnostics (the single-start loss "L_old", the objectives "Q_old" and "Q_new", the number of minima
"n_min", "certified" and "at_bound"). regenerate_inputs.py reads only "suite", "L0" and "L_new" and writes their
per-suite means into the staged json files. This script recomputes those two columns with the same engine
(local_engine.py) and the same per-box function (regenerate_inputs.predict_task) and compares them, box by box, with
the stored files. It writes its own files to the git-ignored cache/ folder and never touches results/.

Notation (README): L_0 = r^T [C_fit,b^(-j)]^-1 r with r = S_model - S_b, all coefficients at the fold prior mean mu;
L_MAP the same loss at the per-box MAP, the coefficients R refitted under the fold prior (Gaussian) or inside the
flat-prior bounds of agentic_loop/analysis/out/per_box_flat/<key>.json (flat).

Expected agreement: about 1e-7 of each loss, relative (1e-4 absolute at most for the SIMBA losses of a few hundred);
the fold fits differ from the stored ones by float rounding.

Run (from the repository root):
    python paper_figures/multistart/per_box_losses.py [workers] [--fits T64__gaussian__k1+E,...] [--max-boxes N]
  workers       worker processes (default 9)
  --fits        fits to recompute, named as the stored files (default: all seven)
  --max-boxes   only the first N complete boxes of each held-out suite (a quick check; the default is every box,
                about 25 minutes per fit with one worker after its fold fit)
Output: cache/multistart/per_box_losses/<fit>.npz with suite, box, L0, L_new; a table of the per-suite means and of
the largest per-box differences from the stored files is printed.
"""
import json
import multiprocessing
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regenerate_inputs as regenerate   # noqa: E402  imports local_engine first (BLAS threads, engine install)
import numpy as np                       # noqa: E402


#####################################################################
# Settings
#####################################################################
STORED_DIR      = regenerate.RESULTS_DIR                           # results/multistart_per_box_losses/
OUTPUT_DIR      = regenerate.engine.CACHE_ROOT / "per_box_losses"  # recomputed files (git-ignored cache/ folder)
SUITES          = regenerate.SUITES
DEFAULT_WORKERS = 9
# the fits of regenerate_inputs.py, named as the stored files: key, prior and the set R
ALL_FITS        = ["T64__gaussian__k1", "T64__gaussian__k1+E", "T64__gaussian__k1+E+A", "T64__flat__k1+k0",
                   "S3__gaussian__k0+A", "C_c10__gaussian__b2", "VD__gaussian__b"]


def parse_command_line(arguments):
    '''
    The worker count, the fits and the box limit, from the command line.

    Parameters
    ----------

    arguments       ::   list
                         sys.argv[1:]


    Returns
    -------
    workers         :   int
                         worker processes

    fit_names       :   list
                         fits to recompute (names of ALL_FITS)

    max_boxes       :   int or None
                         boxes per suite, None for all
    '''
    workers   = DEFAULT_WORKERS
    fit_names = list(ALL_FITS)
    max_boxes = None
    position  = 0
    while position < len(arguments):
        argument = arguments[position]
        if argument == "--fits":
            fit_names = arguments[position + 1].split(",")
            position += 2
            continue
        if argument == "--max-boxes":
            max_boxes = int(arguments[position + 1])
            position += 2
            continue
        workers   = int(argument)
        position += 1

    unknown_fits = [name for name in fit_names if name not in ALL_FITS]
    assert not unknown_fits, f"unknown fits {unknown_fits}; choose from {ALL_FITS}"
    return workers, fit_names, max_boxes


def flat_bounds(key, marginalized):
    '''
    The flat-prior bounds of one form and set R, per held-out suite, as regenerate_inputs.main reads them.

    Parameters
    ----------

    key             ::   str
                         model key

    marginalized    ::   list
                         the set R


    Returns
    -------
    bounds          :   dict
                         suite -> (lower, upper), 1d arrays over R (Stage-2 coordinates)
    '''
    stored_sets = json.loads((regenerate.FLAT_DIR / f"{key}.json").read_text())["sets"]
    stored      = stored_sets["+".join(marginalized)]["bounds"]
    bounds = {}
    for suite, values in stored.items():
        bounds[suite] = (np.array(values["lower"]), np.array(values["upper"]))
    return bounds


def compare_with_stored(fit_name, suites, boxes, zero_losses, map_losses):
    '''
    Print the per-suite means of the recomputed losses next to the stored ones (over the same boxes) and the largest
    per-box differences.

    Parameters
    ----------

    fit_name        ::   str
                         name of the fit, e.g. "T64__gaussian__k1+E"

    suites          ::   numpy.ndarray
                         1d array of suite names, one per box

    boxes           ::   numpy.ndarray
                         1d array of block rows, one per box

    zero_losses     ::   numpy.ndarray
                         1d array of the recomputed L_0

    map_losses      ::   numpy.ndarray
                         1d array of the recomputed multistart L_MAP


    Returns
    -------
    None            :   prints one line per suite
    '''
    stored = np.load(STORED_DIR / f"{fit_name}.npz")

    # position of each recomputed box in the stored arrays (a box is unique as the pair suite, block row)
    positions = []
    for suite, box in zip(suites, boxes):
        matches = np.where((stored["suite"] == suite) & (stored["box"] == box))[0]
        assert matches.size == 1, f"{fit_name}: {suite} box {box} found {matches.size} times in the stored file"
        positions.append(int(matches[0]))
    stored_zero = stored["L0"][positions]
    stored_map  = stored["L_new"][positions]

    for suite in SUITES:
        in_suite = suites == suite
        if not np.any(in_suite):
            continue
        zero_difference = np.max(np.abs(zero_losses[in_suite] - stored_zero[in_suite]))
        map_difference  = np.max(np.abs(map_losses[in_suite] - stored_map[in_suite]))
        print(f"  {suite:12s} {int(np.sum(in_suite)):4d} boxes  "
              f"mean L_0 {zero_losses[in_suite].mean():10.4f} (stored {stored_zero[in_suite].mean():10.4f})  "
              f"mean L_MAP {map_losses[in_suite].mean():9.4f} (stored {stored_map[in_suite].mean():9.4f})  "
              f"max |difference| L_0 {zero_difference:.1e}, L_MAP {map_difference:.1e}", flush=True)


def main():
    '''
    Recompute L_0 and the multistart L_MAP of every requested fit at the complete held-out boxes, save them and
    compare them with the stored files.

    Returns
    -------
    None            :   writes OUTPUT_DIR/<fit>.npz and prints the comparison
    '''
    start = time.time()
    workers, fit_names, max_boxes = parse_command_line(sys.argv[1:])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for fit_name in fit_names:
        key, prior, set_name = fit_name.split("__")
        marginalized = set_name.split("+")

        # the form's folds (fitted, or loaded from regenerate_inputs' cache) and, for the flat prior, its bounds
        regenerate.install(key)
        regenerate.BOUNDS = flat_bounds(key, marginalized) if prior == "flat" else None

        # the complete boxes of every held-out suite, in block order (the first max_boxes of each with --max-boxes)
        rows_by_suite = {}
        for suite in SUITES:
            rows = [int(row) for row in regenerate.engine.complete_box_rows(regenerate.BLOCKS[suite])]
            if max_boxes is not None:
                rows = rows[:max_boxes]
            rows_by_suite[suite] = rows

        # fork after install() and after BOUNDS is set, so the workers see this fit's globals
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = regenerate.predict(pool, prior, marginalized, rows_by_suite)

        # one flat table over the four suites, as the stored files
        suites      = np.concatenate([[suite] * len(results[suite]["rows"]) for suite in SUITES])
        boxes       = np.concatenate([results[suite]["rows"] for suite in SUITES])
        zero_losses = np.concatenate([results[suite]["L_zero"] for suite in SUITES])
        map_losses  = np.concatenate([results[suite]["L_map"] for suite in SUITES])
        np.savez(OUTPUT_DIR / f"{fit_name}.npz", suite=suites, box=boxes, L0=zero_losses, L_new=map_losses)

        print(f"{fit_name}: {len(boxes)} boxes ({time.time() - start:.0f} s), wrote {OUTPUT_DIR / fit_name}.npz",
              flush=True)
        compare_with_stored(fit_name, suites, boxes, zero_losses, map_losses)


if __name__ == "__main__":
    main()
