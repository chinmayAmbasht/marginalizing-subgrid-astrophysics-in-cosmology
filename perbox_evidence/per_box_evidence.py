"""Per-box predictive evidence of one equation.

For each leave-one-suite-out fold j, with the Stage-2 prior N(mu, Sigma) of the three training suites, and each
complete held-out box b of suite j:
    log Z_b(R)   = log int N(c_R | mu_R, Sigma_RR) L_b(c_R, c_-R(c_R); C_fit,b^(-j)) dc_R
    log Z_box(R) = sum over folds j and boxes b of log Z_b(R)
c_-R(c_R) is the conditional prior mean and L_b the box's Gaussian likelihood with the per-box C_fit,b^(-j), both exactly
as in log Z_cross; only the box product moves outside the integral. For R = {} each log Z_b is the engine's own
evidence.logZ_pred on a one-box block, so log Z_box equals log Z_cross (checked). For a non-empty R the engine's adaptive
Gauss-Hermite route is made mode-aware (robust_box_log_evidence): single-box posteriors can have a second mode that a
Laplace centre started at mu_R misses (diagnose_quadrature.py: -0.2 nats/box on average for T59 {B, A}).
Ladder:  forward promotion from R = {}; a step is promoted if its gain exceeds sigma_fold (std over the four fold
         totals) of the simpler set, the registered rule of core/engine/scoring.ladder; capped at |R| = MAX_SET_SIZE.
Keys:    as cfit_engine/restricted_rescore_cfit.py (T##, S#, VD, C_c##, U_c##, G###), whose helpers it imports;
         the fold fits are cached under that script's cache folder.
Writes:  perbox_evidence/out/<key>.json (ladder, fold totals, checks) and out/<key>.npz (log Z_b per box and set)
Run (from the repository root):
    PK_NPAR=1 PYTHONPATH=.:base_engine python perbox_evidence/per_box_evidence.py T59
Environment (optional): PERBOX_WORKERS (processes, default 8), PERBOX_OUTPUT_DIR (default perbox_evidence/out),
PERBOX_MAX_SET_SIZE (|R| cap, default 2; 0 scores R = {} only, a quick test of about a minute with one worker).

Notation
    S(k) = P_hydro / P_DMO - 1 in 16 k bins; fold j holds suite j out and fits the fold prior N(mu, Sigma) of all
    coefficients to the other three suites (Stage 2, in Stage-2 coordinates: log10 of log-spaced nonlinear
    coefficients). R is the set of marginalized coefficients, mu_R and Sigma_RR the prior restricted to them, and u the
    whitened prior coordinates c_R = mu_R + L u (L L^T = Sigma_RR), in which +-8 means +-8 prior sigma. log values are
    natural logs, in nats.

Where it sits in the pipeline
    agentic_loop/v4_engine.py imports this module for its functions (one_box_block, box_log_integrand, score_sets,
    robust_box_log_evidence, scan_local_maxima, the scan settings) and sets FORM, FOLDS and BLOCKS itself; the loop's
    per-box ladder (agentic_loop/per_box_ladder.py) calls score_sets. robust_fits.py and
    evidence_convergence/converged_evidence.py replace robust_box_log_evidence at run time. Run as a script, main()
    also reads the stored log Z_cross of the earlier C_fit loop (cfit_engine/harness/trial_state.yaml, stage0/,
    out/model_comparison/), which ship in cfit_engine/, for its R = {} check.
"""
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

#####################################################################
# Paths (set before the engine is imported: restricted_rescore_cfit installs it and reads sys.argv[1] as the key)
#####################################################################
TRACK_DIR = Path(__file__).resolve().parent                         # perbox_evidence/
RUN_DIR   = TRACK_DIR.parent / "cfit_engine"                         # the C_fit engine and its key helpers
sys.path.insert(0, str(RUN_DIR))

import numpy as np
import yaml
from scipy.ndimage import maximum_filter
from scipy.special import logsumexp

import restricted_rescore_cfit as restricted_rescore     # installs the C_fit engine; holds the key helpers
import model_comparison_cfit as comparison
import p_engine_cfit
import core.common.config as config
import core.engine.evidence as evidence
import core.engine.scoring as scoring
import core.run.score_forms as score_forms

#####################################################################
# Settings
#####################################################################
MODEL_KEY          = sys.argv[1]
OUTPUT_DIR         = Path(os.environ.get("PERBOX_OUTPUT_DIR", TRACK_DIR / "out"))   # cluster jobs set their own
TRIAL_STATE_FILE   = RUN_DIR / "harness" / "trial_state.yaml"
MAX_SET_SIZE       = int(os.environ.get("PERBOX_MAX_SET_SIZE", "2"))   # |R| cap (3-D costs ~8x more); 0: R = {} smoke test
CONV_CHECK_STRIDE  = 25             # every 25th box also gets the +4-node convergence check
NUMBER_OF_WORKERS  = int(os.environ.get("PERBOX_WORKERS", "8"))   # processes
BOXES_PER_TASK     = 50             # boxes per worker task: ~19 chunks per suite, enough tasks for a 128-core node
EMPTY_SET_TOLERANCE = 0.06         # nats: sum_b log Z_b({}) vs the stored log Z_cross({}), stored rounded to 0.1

# mode-aware integration of one box (robust_box_log_evidence)
SCAN_HALF_WIDTH    = 8.0            # coarse scan over +-8 prior sigma around mu_R
SCAN_POINTS        = {1: 41, 2: 21} # scan points per axis for |R| = 1, 2 (steps 0.4 and 0.8 prior sigma)
MODE_WINDOW        = 15.0           # nats: a scan maximum this close to the best counts as a competing mode
MODE_SEPARATION    = 4.0            # Laplace sigma: a competing maximum farther than this from the centre is another mode
                                    # (Mahalanobis distance with the Laplace covariance)
TAIL_LIMIT         = 0.01           # outer-node weight above which the Gaussian proposal is not trusted
DENSE_HALF_WIDTH   = 8.0            # dense fallback grid over +-8 prior sigma around the Laplace centre
DENSE_POINTS       = {1: 401, 2: 81}    # steps 0.04 and 0.2 prior sigma (trapezoid error ~ exp(-2 pi^2 s^2/h^2))

# filled in main() before the workers fork, so they inherit the fitted folds
FORM   = None
FOLDS  = None
BLOCKS = None


def one_box_block(block, box):
    '''
    A held-out suite block that holds a single box, with that box's C_fit,b^(-j) whitening attached.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         the held-out suite, built by the C_fit engine (has final_whitener)

    box             ::   int
                         row of the box in the block


    Returns
    -------
    single          :   core.engine.evidence.SuiteBlock
                         the same fields for one box (arrays of first dimension 1)
    '''
    # [[box]] (a list index) keeps the first axis, so every array has shape (1, ...) as a one-box block needs
    observables = {name: values[[box]] for name, values in block.obs.items()}
    single      = evidence.SuiteBlock(block.name, observables, block.y[[box]], block.mask[[box]], block.cfv)
    # the held-out likelihood reads the per-box whitening L_b^-1 (C_fit,b^(-j) = L_b L_b^T) from final_whitener
    single.final_whitener = block.final_whitener.for_box(box)
    return single


def box_log_integrand(form, fold, single, marginalized):
    '''
    log of prior times likelihood of one box as a function of c_R, exactly as inside evidence.logZ_pred.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form being scored

    fold            ::   core.engine.evidence.FoldFit
                         fold whose held-out suite holds the box

    single          ::   core.engine.evidence.SuiteBlock
                         one-box block (one_box_block)

    marginalized    ::   tuple
                         names of the marginalized coefficients R (non-empty)


    Returns
    -------
    log_integrand   :   function
                         c_R (1d array, Stage-2 coordinates) -> float (-inf where the prediction is undefined)

    free_mean       :   numpy.ndarray
                         1d array mu_R

    free_covariance :   numpy.ndarray
                         2d array Sigma_RR
    '''
    # fold prior on R (mu_R, Sigma_RR) and the map c_R -> full vector with c_-R at its conditional prior mean
    order          = fold.coeff_order
    free_index     = [order.index(name) for name in marginalized]
    free_mean, free_covariance, full_vector = evidence.conditional(fold.s2.mu, fold.s2.Sigma, free_index)
    # the box's Gaussian log-likelihood with its C_fit,b^(-j) (the C_fit engine's make_loglik; fold.cdisc is zero)
    log_likelihood = evidence.make_loglik(form, single, single.cfv + fold.cdisc, config.REDSHIFTS)

    def log_integrand(free_values):
        '''
        log N(c_R | mu_R, Sigma_RR) + log L_b at c_R (1d array, Stage-2 coordinates), in nats; -inf where undefined.
        '''
        value = evidence._log_gauss(free_values, free_mean, free_covariance)
        value = value + log_likelihood(evidence.to_native(form, order, full_vector(free_values)))
        return value if np.isfinite(value) else -np.inf

    return log_integrand, free_mean, free_covariance


def regular_grid(dimension, half_width, points_per_axis):
    '''
    A regular grid in whitened coordinates u and its log trapezoid weights.

    Parameters
    ----------

    dimension       ::   int
                         |R|

    half_width      ::   float
                         the grid spans [-half_width, +half_width] on every axis

    points_per_axis ::   int
                         grid points per axis


    Returns
    -------
    grid_u          :   numpy.ndarray
                         array of shape (points_per_axis^dimension, dimension)

    log_weights     :   numpy.ndarray
                         1d array, log trapezoid weight of every grid point (without the step)

    log_step        :   float
                         log of the grid step
    '''
    # one axis and its trapezoid weights (1/2 at the two ends, 1 inside)
    axis_points      = np.linspace(-half_width, half_width, points_per_axis)
    trapezoid_weight = np.ones(points_per_axis)
    trapezoid_weight[[0, -1]] = 0.5

    # the d-dimensional grid (C order, last axis fastest) and its weights: the product of the per-axis weights, kept
    # as the sum of their logs
    mesh        = np.meshgrid(*([axis_points] * dimension), indexing="ij")
    weight_mesh = np.meshgrid(*([trapezoid_weight] * dimension), indexing="ij")
    grid_u      = np.stack([axis.ravel() for axis in mesh], axis=1)
    log_weights = np.sum(np.log(np.stack([weight.ravel() for weight in weight_mesh], axis=1)), axis=1)
    log_step    = float(np.log(axis_points[1] - axis_points[0]))
    return grid_u, log_weights, log_step


def grid_log_integral(log_integrand, centre, scale_cholesky, half_width, points_per_axis):
    '''
    log of the integral of exp(log_integrand) by the trapezoid rule on the grid c = centre + L u.

    Parameters
    ----------

    log_integrand   ::   function
                         c_R -> float

    centre          ::   numpy.ndarray
                         1d array, grid centre in Stage-2 coordinates

    scale_cholesky  ::   numpy.ndarray
                         2d array L, the grid axes (lower-triangular)

    half_width      ::   float
                         half-width of the grid in u

    points_per_axis ::   int
                         grid points per axis


    Returns
    -------
    log_integral    :   float
                         log of the integral (nats)

    edge_fraction   :   float
                         share of the integral on the outermost grid ring (coverage check)

    grid_c          :   numpy.ndarray
                         array of shape (n_points, dimension), the grid points in Stage-2 coordinates

    values          :   numpy.ndarray
                         1d array, log_integrand at every grid point
    '''
    # the grid in u, mapped to c = centre + L u, and the integrand at every point
    dimension = len(centre)
    grid_u, log_weights, log_step = regular_grid(dimension, half_width, points_per_axis)
    grid_c    = centre[None, :] + grid_u @ scale_cholesky.T                                 # (n_points, d)
    values    = np.array([log_integrand(point) for point in grid_c])

    # integral over c = |det L| * step^d * sum of weight * exp(value), in log space (log-sum-exp); |det L| is the
    # product of the diagonal of the triangular L
    terms        = log_weights + values
    log_jacobian = dimension * log_step + np.sum(np.log(np.abs(np.diag(scale_cholesky))))
    log_integral = float(logsumexp(terms) + log_jacobian)

    # share of the integral on the outermost ring of the grid: a large value means the grid cuts off the integrand
    on_edge       = np.any(np.abs(grid_u) >= half_width - 1e-12, axis=1)
    edge_fraction = float(np.exp(logsumexp(terms[on_edge]) - logsumexp(terms)))
    return log_integral, edge_fraction, grid_c, values


def scan_local_maxima(values, dimension, points_per_axis):
    '''
    Indices of the local maxima of a scan on a regular grid (each point compared with its 3^d - 1 neighbours).

    Parameters
    ----------

    values          ::   numpy.ndarray
                         1d array, log integrand at the grid points (C order of regular_grid)

    dimension       ::   int
                         |R|

    points_per_axis ::   int
                         grid points per axis


    Returns
    -------
    maxima          :   numpy.ndarray
                         1d array of flat grid indices of the local maxima, highest first
    '''
    # a point is a local maximum if it is at least the maximum of its 3^d neighbourhood (itself included); outside the
    # grid counts as -inf, so edge points can be maxima; a plateau gives several equal maxima
    shaped      = values.reshape((points_per_axis,) * dimension)
    neighbour   = maximum_filter(shaped, size=3, mode="constant", cval=-np.inf)
    is_maximum  = np.isfinite(shaped) & (shaped >= neighbour)
    maxima      = np.flatnonzero(is_maximum.ravel())
    maxima      = maxima[np.argsort(-values[maxima])]
    return maxima


def robust_box_log_evidence(form, fold, single, marginalized, check_convergence):
    '''
    log Z_b(R) of one box with a mode-aware route: single-box posteriors
    can have a second mode that the engine's Laplace centre, started at mu_R, never sees.
      1. scan the integrand on a coarse grid of +-SCAN_HALF_WIDTH prior sigma around mu_R;
      2. Laplace centre (evidence._adaptive_center) started at the scan maximum, then the engine's Gauss-Hermite
         quadrature (evidence.gh_integrate, QUAD_NODES nodes);
      3. if the scan shows another local maximum within MODE_WINDOW nats of the best that lies more than
         MODE_SEPARATION Laplace sigma from the centre, or the outer-node weight exceeds TAIL_LIMIT, the box is
         integrated instead on the dense prior-scaled grid (DENSE_POINTS per axis over +-DENSE_HALF_WIDTH prior sigma).

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    fold                ::   core.engine.evidence.FoldFit
                             fold whose held-out suite holds the box

    single              ::   core.engine.evidence.SuiteBlock
                             one-box block

    marginalized        ::   tuple
                             names of R (non-empty)

    check_convergence   ::   bool
                             also integrate with +4 Gauss-Hermite nodes (when the quadrature route is used)


    Returns
    -------
    result              :   dict
                             logZ, route ("quadrature" or "dense_grid"), tail_mass, conv_delta, hessian_pd,
                             edge_fraction (dense grid only)
    '''
    dimension = len(marginalized)
    log_integrand, free_mean, free_covariance = box_log_integrand(form, fold, single, marginalized)
    prior_cholesky = np.linalg.cholesky(free_covariance)               # grid axes: c = mu_R + L u
    prior_scale    = np.sqrt(np.diag(free_covariance))                 # prior sigma of each coefficient

    #####################################################################
    # 1-2. coarse scan, Laplace centre from its maximum, Gauss-Hermite
    #####################################################################
    # the scan reuses grid_log_integral for its grid points and values (its integral is not used)
    scan_points = SCAN_POINTS[dimension]
    _, _, scan_c, scan_values = grid_log_integral(log_integrand, free_mean, prior_cholesky, SCAN_HALF_WIDTH, scan_points)
    scan_best   = int(np.argmax(scan_values))
    # start the Laplace centring at the scan's best point if it beats the prior mean, else at the prior mean
    start_point = scan_c[scan_best] if scan_values[scan_best] > log_integrand(free_mean) else free_mean.copy()

    # BFGS to the mode, finite-difference Hessian there -> Gaussian proposal N(centre, Laplace covariance); then
    # Gauss-Hermite quadrature on that Gaussian
    centre, laplace_covariance, hessian_pd = evidence._adaptive_center(log_integrand, start_point, prior_scale)
    number_of_nodes = evidence.QUAD_NODES[dimension]
    log_z, tail_mass = evidence.gh_integrate(log_integrand, centre, laplace_covariance, number_of_nodes)
    result = {"logZ": log_z, "route": "quadrature", "tail_mass": tail_mass, "hessian_pd": bool(hessian_pd),
              "conv_delta": 0.0, "edge_fraction": None}

    #####################################################################
    # 3. second mode or heavy tails: dense grid instead
    #####################################################################
    # walk the scan's local maxima from the highest down to MODE_WINDOW nats below the best; the first one more than
    # MODE_SEPARATION Laplace sigma from the centre is a competing mode that Gauss-Hermite would miss
    laplace_precision = np.linalg.inv(laplace_covariance)
    far_mode_gap      = None            # nats below the best scan value of the highest far local maximum
    for index in scan_local_maxima(scan_values, dimension, scan_points):
        if scan_values[index] < scan_values[scan_best] - MODE_WINDOW:
            break
        offset = scan_c[index] - centre
        if float(offset @ laplace_precision @ offset) > MODE_SEPARATION ** 2:
            far_mode_gap = float(scan_values[scan_best] - scan_values[index])
            break
    result["gauss_hermite"] = log_z
    result["far_mode_gap"]  = far_mode_gap

    # a far mode or heavy tails: integrate on the dense prior-scaled grid around the Laplace centre instead;
    # otherwise, on every CONV_CHECK_STRIDE-th box, check Gauss-Hermite with 4 more nodes
    if far_mode_gap is not None or tail_mass > TAIL_LIMIT:
        dense_log_z, edge_fraction, _, _ = grid_log_integral(log_integrand, centre, prior_cholesky,
                                                             DENSE_HALF_WIDTH, DENSE_POINTS[dimension])
        result["logZ"]          = max(dense_log_z, log_z)   # GH misses far modes, the grid narrow ones: keep the larger
        result["route"]         = "dense_grid"
        result["edge_fraction"] = edge_fraction
    elif check_convergence:
        log_z_more_nodes, _  = evidence.gh_integrate(log_integrand, centre, laplace_covariance, number_of_nodes + 4)
        result["conv_delta"] = abs(log_z_more_nodes - log_z)
    return result


def suite_set_task(task):
    '''
    log Z_b(R) of one chunk of the complete boxes of one held-out suite for one marginalized set (a worker task).
    R = {} uses the engine's evidence.logZ_pred (exact, no integral); a non-empty R uses robust_box_log_evidence.

    Parameters
    ----------

    task            ::   tuple
                         (suite, R, first, stop): R a tuple of coefficient names; the chunk is positions
                         first .. stop - 1 of the suite's complete boxes


    Returns
    -------
    result          :   tuple
                         (suite, R, first, per-box log Z_b of the chunk as a list, largest convergence change in nats over the checked
                         boxes, largest outer-node weight, number of boxes with a non-positive-definite Hessian,
                         number of boxes on the dense-grid route)
    '''
    suite, marginalized, first, stop = task
    fold  = FOLDS[suite]                 # the fold in which `suite` is held out
    block = BLOCKS[suite]                # all boxes of the held-out suite

    box_log_evidences   = []
    largest_conv_change = 0.0
    largest_tail_mass   = 0.0
    number_not_pd       = 0
    number_dense_grid   = 0
    # positions count complete boxes only (boxes with every k bin valid); complete_rows maps them to block rows
    complete_rows       = np.where(p_engine_cfit.complete_boxes(block))[0]
    for position in range(first, stop):
        box    = complete_rows[position]
        single = one_box_block(block, box)
        # R = {}: no integral, log Z_b is the box's likelihood at the fold mean
        if len(marginalized) == 0:
            result = evidence.logZ_pred(FORM, fold, single, [], config.REDSHIFTS, check_conv=False)
        else:
            check_convergence = position % CONV_CHECK_STRIDE == 0
            result = robust_box_log_evidence(FORM, fold, single, marginalized, check_convergence)
            if result["route"] == "dense_grid":
                number_dense_grid += 1
        box_log_evidences.append(result["logZ"])
        largest_conv_change = max(largest_conv_change, result.get("conv_delta", 0.0))
        largest_tail_mass   = max(largest_tail_mass, result["tail_mass"])
        if not result["hessian_pd"]:
            number_not_pd += 1
    return (suite, marginalized, first, box_log_evidences, largest_conv_change, largest_tail_mass, number_not_pd,
            number_dense_grid)


def score_sets(pool, candidate_sets):
    '''
    Per-box evidence of several marginalized sets over all four folds.

    Parameters
    ----------

    pool            ::   multiprocessing.Pool
                         worker pool (forked after the folds were fitted)

    candidate_sets  ::   list
                         tuples of coefficient names


    Returns
    -------
    scores          :   dict
                         R -> {"total", "per_fold", "sigma_fold", "boxes" (suite -> list), "conv", "tail", "not_pd"}
    '''
    # one task per (set R, held-out suite, chunk of BOXES_PER_TASK boxes); the pool spreads them over the workers
    tasks = []
    for marginalized in candidate_sets:
        for suite in FOLDS:
            number_complete = int(np.sum(p_engine_cfit.complete_boxes(BLOCKS[suite])))
            for first in range(0, number_complete, BOXES_PER_TASK):
                tasks.append((suite, marginalized, first, min(first + BOXES_PER_TASK, number_complete)))
    results = pool.map(suite_set_task, tasks)
    results = sorted(results, key=lambda result: (result[1], result[0], result[2]))   # chunks back in box order

    # gather the chunks per set R: the per-box log Z_b of each suite in box order, and the worst diagnostics
    scores = {}
    for marginalized in candidate_sets:
        scores[marginalized] = {"per_fold": {}, "boxes": {}, "conv": 0.0, "tail": 0.0, "not_pd": 0,
                                "dense_grid": 0}
    for suite, marginalized, _, box_log_evidences, conv_change, tail_mass, number_not_pd, number_dense in results:
        entry = scores[marginalized]
        entry["boxes"].setdefault(suite, []).extend(box_log_evidences)
        entry["conv"]            = max(entry["conv"], conv_change)
        entry["tail"]            = max(entry["tail"], tail_mass)
        entry["not_pd"]         += number_not_pd
        entry["dense_grid"]     += number_dense

    # fold totals (sum of log Z_b over the held-out boxes of each fold), the score log Z (sum over folds) and
    # sigma_fold, the standard deviation of the four fold totals (ddof = 1) used by the promotion rule
    for marginalized, entry in scores.items():
        for suite in FOLDS:
            entry["per_fold"][suite] = float(np.sum(entry["boxes"][suite]))
        fold_totals         = [entry["per_fold"][suite] for suite in FOLDS]
        entry["total"]      = float(np.sum(fold_totals))
        entry["sigma_fold"] = scoring.sigma_fold(fold_totals)
    return scores


def stored_log_z_cross(key):
    '''
    The stored log Z_cross of the empty set and of the selected set, for a loop trial or a seed.

    Parameters
    ----------

    key             ::   str
                         model key


    Returns
    -------
    empty_set       :   float or None
                         stored log Z_cross({}) (None if the key has no stored ladder)

    selected_set    :   float or None
                         stored log Z_cross of the key's selected R
    '''
    empty_set    = None
    selected_set = None
    # log Z_cross({}): step M = 0 of the stored ladder (loop trials and seeds only)
    try:
        _, empty_set = restricted_rescore.ladder_set(key, 0)
    except KeyError:
        pass
    # log Z_cross of the selected set: from the loop records, the Stage 0 seeds, or the comparison equations
    trials = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
    for trial in trials:
        if trial["trial"] == key:
            selected_set = trial["logZ_cross"]
    stage0 = json.loads(restricted_rescore.STAGE0_FILE.read_text())
    if key in stage0["seeds"]:
        candidate    = next(row for row in stage0["candidates"] if row["key"] == stage0["seeds"][key])
        selected_set = candidate["logZ_cross"]
    comparison_file = comparison.COMPARISON_DIR / f"{key}.json"
    if selected_set is None and comparison_file.exists():
        selected_set = json.loads(comparison_file.read_text()).get("logZ_cross")
    return empty_set, selected_set


def main():
    '''
    Fit the four folds of one equation, then run the per-box evidence ladder and write its summary and per-box values.
    '''
    global FORM, FOLDS, BLOCKS
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()

    #####################################################################
    # Form, blocks and folds (as restricted_rescore_cfit)
    #####################################################################
    stored_marginalized, _ = restricted_rescore.stored_record(MODEL_KEY)
    # van Daalen+20 has 4 nonlinear coefficients and gets its own node count; every other form the default
    number_of_nodes = comparison.VAN_DAALEN_NODES if MODEL_KEY == "VD" else None
    FORM         = comparison.form_from_submission(MODEL_KEY, restricted_rescore.submission_path(MODEL_KEY),
                                                   number_of_nodes)
    BLOCKS, _, _ = score_forms.build_blocks(FORM, config.REDSHIFTS)
    FOLDS        = scoring.cross_suite_folds(FORM, BLOCKS, config.REDSHIFTS)
    names        = list(next(iter(FOLDS.values())).coeff_order)
    print(f"{MODEL_KEY}: folds fitted in {time.time() - start:.0f} s; coefficients {names}", flush=True)

    #####################################################################
    # Forward ladder on the per-box score
    #####################################################################
    # forward ladder: start from R = {}; at each step score every set with one more coefficient, take the best, and
    # promote it only if its gain over the current set exceeds sigma_fold of the current set; stop otherwise or at
    # |R| = MAX_SET_SIZE. "fork" workers inherit FORM, FOLDS and BLOCKS (sympy forms cannot be pickled).
    all_scores = {}
    steps      = []
    with multiprocessing.get_context("fork").Pool(NUMBER_OF_WORKERS) as pool:
        all_scores.update(score_sets(pool, [()]))
        current = ()
        steps.append({"R": [], "total": all_scores[()]["total"], "sigma_fold": all_scores[()]["sigma_fold"],
                      "promoted": True})

        while len(current) < min(MAX_SET_SIZE, len(names)):
            candidates = [current + (name,) for name in names if name not in current]
            all_scores.update(score_sets(pool, candidates))
            best      = max(candidates, key=lambda marginalized: all_scores[marginalized]["total"])
            gain      = all_scores[best]["total"] - all_scores[current]["total"]
            threshold = all_scores[current]["sigma_fold"]
            promoted  = bool(gain > threshold)
            steps.append({"R": list(best), "total": all_scores[best]["total"],
                          "sigma_fold": all_scores[best]["sigma_fold"], "gain": gain, "threshold": threshold,
                          "promoted": promoted,
                          "candidates": {"+".join(c): all_scores[c]["total"] for c in candidates}})
            print(f"{MODEL_KEY}: best {list(best)} total {all_scores[best]['total']:.1f}, gain {gain:.1f} vs "
                  f"sigma_fold {threshold:.1f} -> {'promoted' if promoted else 'stop'} "
                  f"({time.time() - start:.0f} s)", flush=True)
            if not promoted:
                break
            current = best

    #####################################################################
    # Checks and summary
    #####################################################################
    # check: for R = {} the box product factorizes, so sum_b log Z_b({}) must equal the stored log Z_cross({})
    number_of_boxes          = sum(len(values) for values in all_scores[()]["boxes"].values())
    stored_empty, stored_sel = stored_log_z_cross(MODEL_KEY)
    empty_set_check          = None
    if stored_empty is not None:
        empty_set_check = abs(all_scores[()]["total"] - stored_empty) < EMPTY_SET_TOLERANCE
        print(f"{MODEL_KEY}: sum_b log Z_b({{}}) {all_scores[()]['total']:.2f} vs stored log Z_cross({{}}) "
              f"{stored_empty:.2f} ({'ok' if empty_set_check else 'MISMATCH'})", flush=True)

    summary = {"key": MODEL_KEY, "coefficients": names, "n_boxes": number_of_boxes,
               "selected_R": list(current), "score": all_scores[current]["total"],
               "score_per_box": all_scores[current]["total"] / number_of_boxes,
               "ladder": steps,
               "stored_marginalized": stored_marginalized, "stored_logZ_cross": stored_sel,
               "stored_logZ_cross_empty": stored_empty, "empty_set_check": empty_set_check,
               "sets": {"+".join(marginalized): {"total": entry["total"], "per_fold": entry["per_fold"],
                                                 "sigma_fold": entry["sigma_fold"], "conv_max": entry["conv"],
                                                 "tail_max": entry["tail"], "not_pd": entry["not_pd"],
                                                 "n_dense_grid": entry["dense_grid"]}
                        for marginalized, entry in all_scores.items()},
               "seconds": round(time.time() - start)}
    (OUTPUT_DIR / f"{MODEL_KEY}.json").write_text(json.dumps(summary, indent=1))

    # per-box log Z_b (nats), one array per set and suite in box order;
    # keys "<R joined by +>__<suite>", with "none" for R = {}
    box_arrays = {}
    for marginalized, entry in all_scores.items():
        for suite, values in entry["boxes"].items():
            box_arrays[f"{'+'.join(marginalized) or 'none'}__{suite}"] = np.array(values)
    np.savez(OUTPUT_DIR / f"{MODEL_KEY}.npz", **box_arrays)
    print(f"{MODEL_KEY}: selected {list(current)}, score {summary['score']:.1f} "
          f"({summary['score_per_box']:.3f} nats/box), {summary['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
