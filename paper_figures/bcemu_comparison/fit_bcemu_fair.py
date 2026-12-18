"""
BCemu side of the fair BCemu test: BCemu2021 fitted per box exactly as our equations are fitted in
agentic_loop/scratch/bcemu_fair/fit_ours_fair.py.

What this is for
----------------
A side test comparing our equations with the BCemu emulator on equal grounds: both get the same boxes, the same
whitened loss and the same rule for the values of the parameters that are not fitted. The paper's literature
comparison (paper_figures/bcemu_comparison/fit_bcemu_in_domain.py) imports this file as a module and reuses its
functions (initialise_worker, check_spline, step1_task, fit_subset, subset_grid, suppression, losses, at_bound) and
module globals unchanged; running this file as a script repeats the full fair test.

Model: BCemu2021's BCM_7param (pip package BCemu 2.0.6) with the seven baryonification parameters log10Mc, mu, thej,
gamma, delta, eta and deta, plus f_b = the box's Omega_b/Omega_m (the cosmic baryon fraction) clipped into the
emulator's domain [0.10, 0.25] (flagged fb_clipped in the output). The parameter domain is read from the package
(check_range sets .mins/.maxs). The emulated ratio P_hydro/P_DMO is taken to the 16 k nodes with BCemu's own cubic
spline (splrep/splev, as in get_boost), written here as the equivalent fixed linear map (checked against splrep/splev
by check_spline).
Loss per box: |L^-1 (S_BCemu - S_b)|^2, a whitened chi^2, with the per-box inverse Cholesky factor L^-1 of
box_data.npz (one whitening per box, from its own suite, used for both training and held-out fits, as on our side).
S(k) = P_hydro/P_DMO - 1 throughout.

Steps:
  1. all 7 free in the domain, every box: 2048 Sobol points over the domain plus the BCM_3param defaults, L-BFGS-B
     from the 4 best                                              -> per fold (training suites = the other three):
     simple mean of each parameter (the same rule as our forms get, since the fold prior mean mu cannot be computed
     for BCemu), median, [min, max], [1 %, 99 %]
  2. per held-out box of fold j:
       A1   log10Mc, thej, deta free, mu, gamma, delta, eta at fold j's simple means: grid 9 x 9 x 6 plus the
            fold-mean point and the box's step-1 fit, L-BFGS-B from the 3 best grid points and from both points;
       A3   every 3-subset of the 7 free the same way (grid 8 x 8 x 8);
       A4   = the box's step-1 fit.

Pipeline position
-----------------
Inputs : agentic_loop/scratch/round3/bcemu_comparison/box_data.npz (per box: k (16,) in h/Mpc, suite, box_row,
         truth = measured S (16,), fb = Omega_b/Omega_m, inverse_cholesky (16, 16))
Output : (as a script) paper_figures/bcemu_comparison/fair_out/bcemu.npz and bcemu.json: per-box fits, losses,
         predictions and at-bound flags of every fit, and the fold statistics. The original run's bcemu.npz (20 MB) is
         not included in this release.
Needs an environment with BCemu installed (pip install BCemu; BCemu is not in requirements.txt).
Run (from the repository root):  python paper_figures/bcemu_comparison/fit_bcemu_fair.py [workers]   (default 32)
Reduced test run (first N boxes of each suite; outputs fair_out/bcemu_first<N>boxes.{npz,json}):
    COMPARISON_MAX_BOXES=2 python paper_figures/bcemu_comparison/fit_bcemu_fair.py 1
"""
import itertools
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splrep
from scipy.optimize import minimize
from scipy.stats import qmc

import BCemu
from BCemu import baryonic_emulator_2021 as bcemu2021

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
FAIR_DIR          = Path(__file__).resolve().parent                                      # paper_figures/bcemu_comparison
REPOSITORY_ROOT   = FAIR_DIR.parents[1]                                                   # the repository root
BOX_DATA          = (REPOSITORY_ROOT / "agentic_loop" / "scratch" / "round3" / "bcemu_comparison"
                     / "box_data.npz")                                                    # read only
OUTPUT_DIR        = FAIR_DIR / "fair_out"                                                 # written by main() only
# reduced test run of main() (environment variable COMPARISON_MAX_BOXES): only the first N boxes of each suite, and the
# outputs are named bcemu_first<N>boxes.{npz,json}; None (the default) runs the full test on every box
MAX_BOXES         = int(os.environ["COMPARISON_MAX_BOXES"]) if "COMPARISON_MAX_BOXES" in os.environ else None
OUTPUT_NAME       = f"bcemu_first{MAX_BOXES}boxes" if MAX_BOXES is not None else "bcemu"
NAMES             = ["log10Mc", "mu", "thej", "gamma", "delta", "eta", "deta"]          # BCM_7param, in this order
# the package's default parameter values (BCM_3param keeps mu, gamma, delta, eta at these); log10Mc in log10(Msun/h)
DEFAULTS          = {"log10Mc": 13.0, "mu": 1.0, "thej": 5.0, "gamma": 2.5, "delta": 7.0, "eta": 0.2, "deta": 0.2}
A1_SET            = ("log10Mc", "thej", "deta")                # BCemu's own 3-parameter model (BCM_3param)
A1_GRID           = {"log10Mc": 9, "thej": 9, "deta": 6}      # grid points per axis for A1_SET
SUBSET_GRID       = 8                                          # grid points per axis for the other subsets
SOBOL_POINTS      = 2048                                       # step 1, per box
STEP1_STARTS      = 4                                          # L-BFGS-B starts of step 1 (best Sobol points)
GRID_STARTS       = 3                                          # L-BFGS-B starts from the best grid points (step 2)
AT_BOUND_FRACTION = 1e-3                                       # within this fraction of the range width: at a bound

# Module globals, filled by initialise_worker in every process before any fit
EMULATOR = None          # BCemu's z = 0 emulator
K_NODES  = None          # (16,) k nodes, h/Mpc
SPLINE   = None          # (16, len(ks_emulated)): ratio on the emulator's k -> ratio at the nodes
LOWER    = None          # (7,) lower ends of the parameter domain, over NAMES
UPPER    = None          # (7,) upper ends of the parameter domain, over NAMES
FB_RANGE = None          # (lower, upper) domain of Omega_b/Omega_m


def package_domain():
    '''
    BCemu2021's parameter domain, as the package sets it in check_range.

    Returns
    -------
    lower, upper    :   ndarray (7,)
                         over NAMES
    fb_range        :   tuple
    '''
    model = bcemu2021.BCM_7param(verbose=False)
    for name, value in DEFAULTS.items():
        setattr(model, name, value)
    model.fb = 0.16
    model.check_range()
    order = ["log10Mc", "mu", "thej", "gamma", "delta", "eta", "deta", "fb"]
    lower = np.array([model.mins[order.index(name)] for name in NAMES], float)
    upper = np.array([model.maxs[order.index(name)] for name in NAMES], float)
    return lower, upper, (float(model.mins[7]), float(model.maxs[7]))


def spline_matrix(k_nodes):
    '''
    The cubic interpolating spline of get_boost (splrep k=3, s=0; splev ext=0) as a linear map.

    Parameters
    ----------
    k_nodes         ::   ndarray (16,)
                         h/Mpc

    Returns
    -------
    matrix          :   ndarray (16, len(ks_emulated))
    '''
    knots  = bcemu2021.ks_emulated
    matrix = np.empty((len(k_nodes), len(knots)))
    for column in range(len(knots)):
        unit           = np.zeros(len(knots))
        unit[column]   = 1.0
        matrix[:, column] = splev(k_nodes, splrep(knots, unit, k=3), ext=0)
    return matrix


def suppression(parameters, fb):
    '''
    BCemu's S = P_hydro/P_DMO - 1 at the 16 nodes.

    Parameters
    ----------
    parameters      ::   ndarray (n, 7)
                         over NAMES
    fb              ::   float

    Returns
    -------
    S               :   ndarray (n, 16)
    '''
    theta  = np.column_stack([parameters, np.full(len(parameters), fb)])
    ratios = np.atleast_2d(EMULATOR.predict_values(theta))
    return ratios @ SPLINE.T - 1


def losses(parameters, box):
    '''
    Whitened losses of several parameter vectors at one box.

    Parameters
    ----------
    parameters      ::   ndarray (n, 7)
    box             ::   dict
                         truth (16,), fb, inverse_cholesky (16, 16)

    Returns
    -------
    loss            :   ndarray (n,)
    '''
    residual = (suppression(parameters, box["fb"]) - box["truth"]) @ box["inverse_cholesky"].T
    return np.sum(residual ** 2, axis=1)


def fit_subset(box, free, fixed_vector, candidates, extra_starts):
    '''
    Best fit of the parameters free for one box, the others at fixed_vector.

    Parameters
    ----------
    box             ::   dict
    free            ::   tuple of str
    fixed_vector    ::   ndarray (7,)
    candidates      ::   ndarray (m, len(free))
                         grid points of the free parameters
    extra_starts    ::   list of ndarray (len(free),)

    Returns
    -------
    vector          :   ndarray (7,)
    loss            :   float
    '''
    index = [NAMES.index(name) for name in free]

    def full(points):
        points = np.atleast_2d(points)
        vectors = np.repeat(fixed_vector[None, :], len(points), axis=0)
        vectors[:, index] = points
        return vectors

    candidate_losses = losses(full(candidates), box)
    starts = list(candidates[np.argsort(candidate_losses)[:GRID_STARTS]]) + list(extra_starts)
    best   = (np.inf, None)
    for start in starts:
        start  = np.clip(start, LOWER[index], UPPER[index])
        result = minimize(lambda point: float(losses(full(point), box)[0]), start, method="L-BFGS-B",
                          bounds=list(zip(LOWER[index], UPPER[index])))
        if result.fun < best[0]:
            best = (float(result.fun), result.x)
    return full(best[1])[0], best[0]


def subset_grid(free):
    '''
    The grid over the free parameters of one subset (round 3's for A1).

    Parameters
    ----------
    free            ::   tuple of str

    Returns
    -------
    grid            :   ndarray (m, len(free))
    '''
    points = [A1_GRID[name] if tuple(free) == A1_SET else SUBSET_GRID for name in free]
    axes   = [np.linspace(LOWER[NAMES.index(name)], UPPER[NAMES.index(name)], count) for name, count in zip(free, points)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(free))


def step1_task(box):
    '''
    All 7 free for one box.

    Parameters
    ----------
    box             ::   dict

    Returns
    -------
    vector, loss    :   ndarray (7,), float
    '''
    sobol      = qmc.Sobol(len(NAMES), scramble=True, seed=box["seed"]).random(SOBOL_POINTS)
    candidates = np.vstack([LOWER + sobol * (UPPER - LOWER), [DEFAULTS[name] for name in NAMES]])
    return _step1(box, candidates)


def _step1(box, candidates):
    '''
    L-BFGS-B over all 7 from the best candidates (step1_task's body).

    Parameters
    ----------
    box             ::   dict
    candidates      ::   ndarray (m, 7)

    Returns
    -------
    vector, loss    :   ndarray (7,), float
    '''
    candidate_losses = losses(candidates, box)
    best = (np.inf, None)
    for start in candidates[np.argsort(candidate_losses)[:STEP1_STARTS]]:
        result = minimize(lambda point: float(losses(point[None, :], box)[0]), start, method="L-BFGS-B",
                          bounds=list(zip(LOWER, UPPER)))
        if result.fun < best[0]:
            best = (float(result.fun), result.x)
    return best[1], best[0]


def step2_task(task):
    '''
    A1 and every 3-subset (A3) for one held-out box.

    Parameters
    ----------
    task            ::   tuple
                         (box dict, fold mean (7,), step-1 fit (7,))

    Returns
    -------
    result          :   dict
                         subset name -> (vector (7,), loss)
    '''
    box, fold_mean, step1_vector = task
    result = {}
    for free in itertools.combinations(NAMES, 3):
        index = [NAMES.index(name) for name in free]
        result[",".join(free)] = fit_subset(box, free, fold_mean, subset_grid(free),
                                            [fold_mean[index], step1_vector[index]])
    return result


def initialise_worker(k_nodes):
    '''
    Load the z = 0 emulator, the spline map and the domain in each worker.

    Parameters
    ----------
    k_nodes         ::   ndarray (16,)
    '''
    global EMULATOR, K_NODES, SPLINE, LOWER, UPPER, FB_RANGE
    model    = bcemu2021.BCM_7param(verbose=False)
    EMULATOR = model.emulators[model.emul_zs == 0][0]
    K_NODES  = k_nodes
    SPLINE   = spline_matrix(k_nodes)
    LOWER, UPPER, FB_RANGE = package_domain()


def check_spline():
    '''
    The linear spline map against BCemu's own splrep/splev on a few random parameter vectors.
    '''
    generator = np.random.default_rng(1)
    for _ in range(5):
        parameters = LOWER + generator.random(7) * (UPPER - LOWER)
        fb         = 0.1 + 0.15 * generator.random()
        ratio      = EMULATOR.predict_values(np.append(parameters, fb)[None, :])[0]
        direct     = splev(K_NODES, splrep(bcemu2021.ks_emulated, ratio, k=3), ext=0) - 1
        assert np.allclose(suppression(parameters[None, :], fb)[0], direct, rtol=0, atol=1e-12)
    print("spline map check passed", flush=True)


def at_bound(values, index):
    '''
    Whether values sit at a domain bound (within AT_BOUND_FRACTION of the width).

    Parameters
    ----------
    values          ::   ndarray (n, len(index))
    index           ::   list of int

    Returns
    -------
    flags           :   ndarray (n, len(index)) of bool
    '''
    tolerance = AT_BOUND_FRACTION * (UPPER[index] - LOWER[index])
    return (values <= LOWER[index] + tolerance) | (values >= UPPER[index] - tolerance)


def first_boxes_of_each_suite(data, max_boxes):
    '''
    Keep only the first max_boxes boxes of each suite in the per-box arrays of box_data.npz (a reduced test run).

    The random seed of a box is its position in the arrays, so a reduced run does not reproduce the full run's fits
    box by box; it only tests that the steps run.

    Parameters
    ----------
    data            ::   numpy.lib.npyio.NpzFile
                         box_data.npz
    max_boxes       ::   int
                         boxes kept per suite

    Returns
    -------
    reduced         :   dict
                         name -> array, the per-box arrays (first axis = boxes) reduced, k unchanged
    '''
    number_of_boxes = len(data["suite"])
    selected        = []
    for suite in dict.fromkeys(data["suite"]):
        selected.extend(np.where(data["suite"] == suite)[0][:max_boxes])
    selected = np.sort(np.array(selected))
    reduced  = {}
    for name in data.files:
        values        = data[name]
        is_per_box    = name != "k" and len(values) == number_of_boxes
        reduced[name] = values[selected] if is_per_box else values
    return reduced


def main():
    '''
    Run steps 1 and 2 and write the outputs.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    data    = np.load(BOX_DATA)
    if MAX_BOXES is not None:
        data = first_boxes_of_each_suite(data, MAX_BOXES)       # reduced test run (COMPARISON_MAX_BOXES)
    initialise_worker(data["k"])
    check_spline()
    print(f"BCemu {BCemu.__version__} BCM_7param; domain {dict(zip(NAMES, zip(LOWER, UPPER)))}, f_b {FB_RANGE}", flush=True)
    fb_used = np.clip(data["fb"], *FB_RANGE)
    boxes   = [{"truth": truth, "fb": float(fb), "inverse_cholesky": whitening, "seed": index}
               for index, (truth, fb, whitening) in enumerate(zip(data["truth"], fb_used, data["inverse_cholesky"]))]
    suites  = list(dict.fromkeys(data["suite"]))
    context = multiprocessing.get_context("fork")
    with context.Pool(workers, initializer=initialise_worker, initargs=(data["k"],)) as pool:
        step1 = pool.map(step1_task, boxes, chunksize=2)
    free_vectors = np.array([vector for vector, _ in step1])
    free_losses  = np.array([loss for _, loss in step1])

    statistics, fold_mean = {}, {}
    for suite in suites:
        training = free_vectors[data["suite"] != suite]
        statistics[suite] = {}
        for position, name in enumerate(NAMES):
            values = training[:, position]
            low, high = np.percentile(values, [1, 99])
            inside = values[(values >= low) & (values <= high)]
            statistics[suite][name] = {"mean": float(values.mean()), "median": float(np.median(values)),
                                       "min": float(values.min()), "max": float(values.max()), "p01": float(low),
                                       "p99": float(high), "trimmed_mean": float(inside.mean()),
                                       "at_bound_share": float(np.mean(at_bound(values[:, None], [position])))}
        fold_mean[suite] = np.array([statistics[suite][name]["mean"] for name in NAMES])
        print(f"fold {suite}: " + "  ".join(f"{name} {statistics[suite][name]['mean']:.3f}"
                                            f" (med {statistics[suite][name]['median']:.3f})" for name in NAMES), flush=True)

    tasks = [(box, fold_mean[suite], vector) for box, suite, vector in zip(boxes, data["suite"], free_vectors)]
    with context.Pool(workers, initializer=initialise_worker, initargs=(data["k"],)) as pool:
        step2 = pool.map(step2_task, tasks, chunksize=2)

    subsets   = [",".join(free) for free in itertools.combinations(NAMES, 3)]
    fit_names = ["A4"] + subsets
    arrays    = {"k": data["k"], "suite": data["suite"], "box_row": data["box_row"], "truth": data["truth"],
                 "fb": data["fb"], "fb_clipped": fb_used != data["fb"], "order": np.array(NAMES),
                 "fit_names": np.array(fit_names), "free_vectors": free_vectors, "free_losses": free_losses}
    summary   = {"model": "BCemu2021 BCM_7param", "version": BCemu.__version__, "order": NAMES,
                 "domain": {name: [float(LOWER[i]), float(UPPER[i])] for i, name in enumerate(NAMES)},
                 "fb_range": FB_RANGE, "defaults": DEFAULTS, "fold_statistics": statistics,
                 "fold_rule": "simple mean of the 7-free per-box fits of the training boxes", "at_bound_share": {}}
    for index, name in enumerate(fit_names):
        if name == "A4":
            vectors, fit_losses, free = free_vectors, free_losses, NAMES
        else:
            vectors    = np.array([result[name][0] for result in step2])
            fit_losses = np.array([result[name][1] for result in step2])
            free       = name.split(",")
        columns = [NAMES.index(parameter) for parameter in free]
        flags   = at_bound(vectors[:, columns], columns)
        arrays[f"vector_{index}"]     = vectors
        arrays[f"loss_{index}"]       = fit_losses
        arrays[f"prediction_{index}"] = np.array([suppression(vector[None, :], box["fb"])[0]
                                                  for vector, box in zip(vectors, boxes)])
        arrays[f"at_bound_{index}"]   = flags
        summary["at_bound_share"][name] = {"any": float(np.mean(flags.any(axis=1))),
                                           **{parameter: float(np.mean(flags[:, j])) for j, parameter in enumerate(free)}}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / f"{OUTPUT_NAME}.npz", **arrays)
    (OUTPUT_DIR / f"{OUTPUT_NAME}.json").write_text(json.dumps(summary, indent=1))
    print(f"== BCemu done: median 7-free loss {np.median(free_losses):.3f}", flush=True)


if __name__ == "__main__":
    main()
