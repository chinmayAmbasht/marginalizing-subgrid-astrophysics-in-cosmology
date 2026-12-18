"""Per-box evidence under the flat prior.

Where this file sits in the pipeline
------------------------------------
The paper scores every equation by its per-box evidence log Z: for each leave-one-suite-out fold j, every complete
box b of the held-out suite marginalizes its own coefficients c_R, and log Z sums log Z_b over boxes and folds. The
main route uses the Gaussian fold prior N(mu, Sigma) (perbox_evidence/per_box_evidence.py). This module is the
alternative route with a flat (uniform) prior on c_R, reported in the paper's appendix on the two priors.

    inputs   FORM, FOLDS, BLOCKS (module globals): the equation being scored, its four fitted folds and the per-suite
             data blocks, set by v4_engine.install_fitted before a worker pool forks
    caller   analysis/analyse_form.py, step "flat": per_box_ladder.forward_ladder(flat_scorer(pool, bounds_store), ...)
    outputs  nothing is written here; analyse_form.py writes the ladder to analysis/out/per_box_flat/<key>.json (+ npz)

Notation (as in the README): S(k) = P_hydro / P_DMO - 1 on 16 k bins at z = 0; R the marginalized coefficients, O the
others; mu the fold mean of Stage 2 (mu_O its entries on O); C_fit^(-j) = C_fv^(-j)/h + V_bcemu the held-out
covariance of one box. "Stage-2 coordinates": log10 of a nonlinear coefficient declared with log spacing, the native
value otherwise (core.engine.forms.NLSpec.to_coord). Evidences are natural logs (nats).

Prior, per fold j and marginalized set R:
    c_R ~ uniform on the box [lower_R, upper_R], the 1st and 99th percentiles, coefficient by coefficient, of the fits of
    R to every complete box of the three training suites (each box under its own suite's held-out whitening, the other
    coefficients at the fold mean mu_O; flat_prior_map.training_box_bounds, run here in parallel). Each fit keeps the
    nonlinear coefficients inside the range declared in the submission (lo, hi; the range of Stage 1's node grid);
    linear coefficients are unbounded (unbounded fits ran onto likelihood plateaus, e.g. G029
    k1 -> 1e9, where the 99th percentile depended on round-off: 172 nats between two machines);
    every other coefficient fixed at the fold mean mu_O.
Evidence of one held-out box:
    log Z_b(R) = log int_box L_b(c_R, mu_O) dc_R - log V_R,    V_R = prod (upper - lower),
with L_b the box's Gaussian likelihood under C_fit^(-j), exactly as in the Gaussian route (evidence.make_loglik). For
R = {} this is L_b(mu), identical to the Gaussian R = {} (checked).
Integration (integrate_over_bounds), mode-aware as per_box_evidence.robust_box_log_evidence; for a pair with a linear
coefficient that coefficient is integrated in closed form first (flat_box_log_evidence):
  1. scan the integrand on a coarse grid over the bounds;
  2. Laplace centre from the scan maximum, then the engine's Gauss-Hermite quadrature;
  3. if the Laplace ellipse (INTERIOR_SIGMAS) is not inside the bounds, the Hessian is not positive definite, the
     outer-node weight exceeds TAIL_LIMIT, or the scan shows a competing far maximum: the grid route.
     - The window is the support of the integrand: the box around every point within SUPPORT_NATS of the maximum,
       one grid step wider on each side. It starts from the scan and is refined on the fine grid until it stops
       shrinking. (A Laplace window failed: for a mode on a wall of the prior the finite-difference Hessian sees the
       wall and the window became far narrower than the peak; S1 {k0, k1}, SIMBA, -1.9 nats per box.)
     - The fine grid over the window is doubled in resolution until two levels agree within RESOLUTION_TOLERANCE
       (at most MAX_DOUBLINGS times; per dimension); a box still above it is counted as unresolved.
     - A coarse grid over the whole bounds adds the mass outside the window (far modes).
Worker tasks read FORM, FOLDS, BLOCKS, set by v4_engine.install_fitted before the pool forks.
"""
import warnings

import numpy as np
from scipy.special import log_ndtr, logsumexp

import v4_engine

# Engine modules, taken from v4_engine so that this module sees the same installed engine (C_fit covariances,
# polished Stage 2, V_bcemu) as every other part of the loop.
config           = v4_engine.config
evidence         = v4_engine.evidence
scoring          = v4_engine.scoring
flat_prior_map   = v4_engine.flat_prior_map
per_box_evidence = v4_engine.per_box_evidence

#####################################################################
# Settings
#####################################################################
# Dictionaries keyed by 1 or 2 are per dimension |R| (the ladder stops at |R| = 2).
BOXES_PER_TASK     = 50                        # boxes per worker task, as per_box_evidence.py
CONV_CHECK_STRIDE  = 25                        # every 25th box also gets the +4-node convergence check
SCAN_POINTS        = {1: 41, 2: 21}            # scan points per axis over the bounds
WINDOW_POINTS      = {1: 201, 2: 61}           # first fine grid over the window, per axis (odd)
OUTSIDE_POINTS     = {1: 201, 2: 41}           # coarser grid over the whole bounds, for mass outside the window
SUPPORT_NATS       = 30.0                      # points within this of the maximum make the support (e^-30 ~ 1e-13)
MAX_REFINEMENTS    = 4                         # support-window refinements on the fine grid
SHRINK_RATIO       = 0.5                       # refine again only if the window shrank below this share on an axis
RESOLUTION_TOLERANCE = {1: 0.005, 2: 0.01}     # nats: two resolution levels must agree within this (2-D: 0.01 kept
                                               # S1 {k0, k1} SIMBA within 0.008 of nested quad at ~11 s per box)
MAX_DOUBLINGS      = {1: 4, 2: 3}              # resolution doublings: 201 -> 3201 points (1-D), 61 -> 481 per axis (2-D)
INTERIOR_SIGMAS    = 5.0                       # quadrature only if centre +- this many Laplace sigma is inside the bounds
MODE_WINDOW        = per_box_evidence.MODE_WINDOW         # 15 nats: a scan maximum this close counts as a mode
MODE_SEPARATION    = per_box_evidence.MODE_SEPARATION     # 4 Laplace sigma: farther than this is another mode
TAIL_LIMIT         = per_box_evidence.TAIL_LIMIT          # outer-node weight above which quadrature is not trusted
FLAT_CURVATURE     = 1e-8                     # nats over a segment: below this f is treated as linear

# filled by v4_engine.install_fitted before the workers fork
FORM   = None              # core.engine.forms.Form, the equation being scored
FOLDS  = None              # dict: held-out suite -> core.engine.evidence.FoldFit (Stage 1 + Stage 2 of that fold)
BLOCKS = None              # dict: suite -> core.engine.evidence.SuiteBlock (S, observables, covariances per box)


def flat_log_integrand(form, fold, single, marginalized, lower, upper):
    '''
    log L_b of one held-out box as a function of c_R, the other coefficients at the fold mean, -inf outside the bounds.

    Under the flat prior the integrand of the evidence is the likelihood itself (the constant prior density 1/V_R is
    applied later, in flat_box_log_evidence). Unlike the Gaussian route, the coefficients outside R stay at mu_O and do
    not follow c_R through the conditional mean.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    fold            ::   core.engine.evidence.FoldFit
                         fold whose held-out suite holds the box

    single          ::   core.engine.evidence.SuiteBlock
                         one-box block (per_box_evidence.one_box_block)

    marginalized    ::   tuple
                         names of R (non-empty)

    lower, upper    ::   numpy.ndarray
                         1d arrays over R, the flat-prior bounds (Stage-2 coordinates)


    Returns
    -------
    log_integrand   :   function
                         c_R (1d array, Stage-2 coordinates) -> float, log L_b in nats (-inf outside the bounds or
                         where the prediction is undefined)
    '''
    # Positions of R inside the full coefficient vector (Stage-2 order of this fold).
    order          = fold.coeff_order
    free_index     = [order.index(name) for name in marginalized]
    fold_mean      = fold.s2.mu
    # The installed C_fit engine replaces evidence.make_loglik by a likelihood that whitens each box with its own
    # C_fit,b^(-j) (cfit_engine/p_engine_cfit.held_out_log_likelihood); the covariance passed here is only checked
    # there (C_disc must be zero).
    log_likelihood = evidence.make_loglik(form, single, single.cfv + fold.cdisc, config.REDSHIFTS)

    def log_integrand(free_values):
        # Outside the prior box the flat prior density is zero.
        if np.any(free_values < lower) or np.any(free_values > upper):
            return -np.inf
        vector             = fold_mean.copy()               # unmarginalized coefficients at mu_O
        vector[free_index] = free_values
        # to_native undoes the Stage-2 coordinate (10**u for log-spaced nonlinear coefficients).
        value = log_likelihood(evidence.to_native(form, order, vector))
        return value if np.isfinite(value) else -np.inf

    return log_integrand


def box_grid(log_integrand, lower, upper, points_per_axis):
    '''
    A regular grid over an axis-aligned box, the integrand on it and the log trapezoid weights.

    The grid is built on [-1, 1]^d (per_box_evidence.regular_grid) and mapped linearly onto the box, so the
    trapezoid weights pick up the Jacobian prod(half_width). The integral over the box is logsumexp(log_terms).

    Parameters
    ----------

    log_integrand   ::   function
                         c_R -> float

    lower, upper    ::   numpy.ndarray
                         1d arrays, the box corners

    points_per_axis ::   int
                         grid points per axis


    Returns
    -------
    grid_c          :   numpy.ndarray
                         array of shape (n_points, dimension), the points

    log_terms       :   numpy.ndarray
                         1d array, log weight + log integrand per point (the integral is logsumexp of it)

    values          :   numpy.ndarray
                         1d array, log integrand per point
    '''
    # Map the unit grid u in [-1, 1]^d onto the box: c = centre + u * half_width (axis by axis).
    dimension   = len(lower)
    half_width  = 0.5 * (upper - lower)
    centre      = 0.5 * (upper + lower)
    grid_u, log_weights, log_step = per_box_evidence.regular_grid(dimension, 1.0, points_per_axis)
    grid_c      = centre[None, :] + grid_u * half_width[None, :]                         # (n_points, d)
    grid_c      = np.clip(grid_c, lower[None, :], upper[None, :])     # centre +- half_width can miss a wall by one ulp,
                                                                      # and the integrand is -inf outside the bounds
    values      = np.array([log_integrand(point) for point in grid_c])

    # Trapezoid rule in log space: log(weight) + log(step^d) + log|dc/du| + log f. The step is that of the unit grid,
    # and the Jacobian of c = centre + u * half_width is prod(half_width).
    log_jacobian = dimension * log_step + float(np.sum(np.log(half_width)))
    log_terms    = log_weights + values + log_jacobian
    return grid_c, log_terms, values


def usable_covariance(covariance):
    '''
    Whether a Laplace covariance can serve as a Gauss-Hermite proposal: finite, and its Cholesky factor exists.

    Parameters
    ----------

    covariance      ::   numpy.ndarray
                         2d array of shape (|R|, |R|), the Laplace covariance (inverse Hessian of -log f)


    Returns
    -------
    usable          :   bool
                         True if the covariance is finite, has a Cholesky factor and a finite inverse
    '''
    if not np.all(np.isfinite(covariance)):
        return False
    try:
        # gh_integrate needs the Cholesky factor to place its nodes.
        np.linalg.cholesky(covariance)
        # A Hessian contaminated by a wall of the prior (one eigenvalue ~1e300) can pass Cholesky by round-off and
        # still be singular to inv (used for the far-mode test); treat it as unusable, like any other wall case.
        if not np.all(np.isfinite(np.linalg.inv(covariance))):
            return False
    except np.linalg.LinAlgError:
        return False
    return True


def integrate_over_bounds(log_integrand, lower, upper, check_convergence):
    '''
    log of the integral of exp(log_integrand) over an axis-aligned box (see the module notes for the route).

    Two routes: Gauss-Hermite quadrature around the Laplace centre when the peak is a single, well-measured Gaussian
    bump inside the bounds; otherwise a trapezoid grid over the support of the integrand plus a coarse grid for the
    rest of the bounds.

    Parameters
    ----------

    log_integrand       ::   function
                             c (1d array) -> float, -inf outside the box

    lower, upper        ::   numpy.ndarray
                             1d arrays, the box

    check_convergence   ::   bool
                             also integrate with +4 Gauss-Hermite nodes (quadrature route)


    Returns
    -------
    result              :   dict
                             logZ (the log integral, not divided by the volume), route ("quadrature", "grid" or
                             "undefined"), tail_mass, conv_delta, hessian_pd, outside_fraction (grid route: share of
                             the integral outside the window), resolution_delta (grid route: change of the window
                             integral at the last resolution doubling, nats) and resolved (it is below
                             RESOLUTION_TOLERANCE)
    '''
    # Default result: "undefined" means the prediction is undefined (-inf) everywhere on the scan.
    dimension     = len(lower)
    result        = {"logZ": -np.inf, "route": "undefined", "tail_mass": 0.0, "conv_delta": 0.0, "hessian_pd": True,
                     "outside_fraction": 0.0, "resolution_delta": 0.0, "resolved": True}

    #####################################################################
    # 1-2. scan over the bounds, Laplace centre from its maximum, Gauss-Hermite
    #####################################################################
    scan_c, scan_terms, scan_values = box_grid(log_integrand, lower, upper, SCAN_POINTS[dimension])
    if not np.any(np.isfinite(scan_values)):
        return result                               # the prediction is undefined over the whole prior
    scan_best = int(np.argmax(scan_values))
    half_width = 0.5 * (upper - lower)

    # BFGS from the best scan point to the maximum of the integrand, then a finite-difference Hessian there: the
    # Laplace approximation N(centre, laplace_covariance), used only as the Gauss-Hermite proposal. half_width sets
    # the finite-difference step (1e-4 of it).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # BFGS line search across the prior's walls (1e300): harmless
        centre, laplace_covariance, hessian_pd = evidence._adaptive_center(log_integrand, scan_c[scan_best].copy(),
                                                                           half_width)
    number_of_nodes = evidence.QUAD_NODES[dimension]        # 17 nodes per axis for |R| = 1 or 2
    if not usable_covariance(laplace_covariance):
        # centre on a wall of the prior: the finite-difference Hessian saw the 1e300 wall; no Laplace proposal
        hessian_pd         = False
        laplace_covariance = np.diag(half_width ** 2)
    laplace_sigma    = np.sqrt(np.clip(np.diag(laplace_covariance), 0.0, None))
    # Gauss-Hermite estimate of log int f; tail_mass is the share of the sum on the outermost nodes (coverage check).
    log_z, tail_mass = evidence.gh_integrate(log_integrand, centre, laplace_covariance, number_of_nodes)

    # The Laplace ellipse, INTERIOR_SIGMAS wide on every axis, must sit strictly inside the bounds: otherwise the
    # flat prior's wall truncates the peak and a Gaussian proposal misrepresents it.
    inside_bounds = bool(np.all(np.isfinite(laplace_sigma))
                         and np.all(centre - INTERIOR_SIGMAS * laplace_sigma > lower)
                         and np.all(centre + INTERIOR_SIGMAS * laplace_sigma < upper))

    #####################################################################
    # competing far maximum on the scan (as per_box_evidence.robust_box_log_evidence)
    #####################################################################
    # Walk the local maxima of the scan from the highest down; any maximum within MODE_WINDOW nats of the best and more
    # than MODE_SEPARATION Laplace sigma (Mahalanobis distance) from the centre is a second mode the quadrature misses.
    far_mode = False
    if hessian_pd:
        laplace_precision = np.linalg.inv(laplace_covariance)
        for index in per_box_evidence.scan_local_maxima(scan_values, dimension, SCAN_POINTS[dimension]):
            if scan_values[index] < scan_values[scan_best] - MODE_WINDOW:
                break                                       # maxima come highest first: the rest are lower still
            offset = scan_c[index] - centre
            if float(offset @ laplace_precision @ offset) > MODE_SEPARATION ** 2:
                far_mode = True
                break

    # Quadrature route: accepted only if every test passes.
    result.update({"tail_mass": tail_mass, "hessian_pd": bool(hessian_pd)})
    if inside_bounds and hessian_pd and tail_mass <= TAIL_LIMIT and not far_mode:
        result.update({"logZ": log_z, "route": "quadrature"})
        if check_convergence:
            log_z_more_nodes, _  = evidence.gh_integrate(log_integrand, centre, laplace_covariance, number_of_nodes + 4)
            result["conv_delta"] = abs(log_z_more_nodes - log_z)        # nats
        return result

    #####################################################################
    # 3. grid route: support window, resolution doubling, coarse grid for the rest of the bounds
    #####################################################################
    # 3a. Support window: start from the scan (keeping the refined maximum inside), then shrink it on the fine grid
    # while any axis still shrinks below SHRINK_RATIO of its previous width.
    window_lower, window_upper = support_window(scan_c, scan_values, lower, upper, SCAN_POINTS[dimension],
                                                centre if np.all(np.isfinite(centre)) else None)
    points_per_axis = WINDOW_POINTS[dimension]
    for _ in range(MAX_REFINEMENTS):
        window_c, window_terms, window_values = box_grid(log_integrand, window_lower, window_upper, points_per_axis)
        refined_lower, refined_upper = support_window(window_c, window_values, window_lower, window_upper,
                                                      points_per_axis, None)
        shrink = (refined_upper - refined_lower) / (window_upper - window_lower)       # per axis, in (0, 1]
        if not np.any(shrink < SHRINK_RATIO):
            break
        window_lower, window_upper = refined_lower, refined_upper

    # 3b. Resolution doubling on the window: 2n - 1 points per axis keeps every old point and adds the midpoints;
    # stop when two successive levels agree within RESOLUTION_TOLERANCE (nats).
    log_window       = float(logsumexp(window_terms))
    resolution_delta = np.inf
    for _ in range(MAX_DOUBLINGS[dimension]):
        points_per_axis       = 2 * points_per_axis - 1
        _, window_terms, _    = box_grid(log_integrand, window_lower, window_upper, points_per_axis)
        log_window_finer      = float(logsumexp(window_terms))
        resolution_delta      = abs(log_window_finer - log_window) if np.isfinite(log_window_finer) else 0.0
        log_window            = log_window_finer
        if resolution_delta < RESOLUTION_TOLERANCE[dimension]:
            break

    # 3c. Mass outside the window (far modes, tails): trapezoid terms of a coarse grid over the whole bounds, keeping
    # only the points outside the window, added to the window integral with logaddexp.
    outside_c, outside_terms, _ = box_grid(log_integrand, lower, upper, OUTSIDE_POINTS[dimension])
    in_window   = np.all((outside_c >= window_lower) & (outside_c <= window_upper), axis=1)
    log_outside = float(logsumexp(outside_terms[~in_window])) if np.any(~in_window) else -np.inf
    log_total   = float(np.logaddexp(log_window, log_outside))

    result.update({"logZ": log_total, "route": "grid",
                   "outside_fraction": float(np.exp(log_outside - log_total)) if np.isfinite(log_total) else 0.0,
                   "resolution_delta": float(resolution_delta), "resolved": bool(resolution_delta < RESOLUTION_TOLERANCE[dimension])})
    return result


def support_window(grid_c, values, lower, upper, points_per_axis, extra_point):
    '''
    The box around the support of the integrand on a regular grid: every point within SUPPORT_NATS of the maximum,
    widened by one grid step on each side and clipped to the grid's own box.

    Parameters
    ----------

    grid_c          ::   numpy.ndarray
                         array of shape (n_points, dimension), the grid points (box_grid)

    values          ::   numpy.ndarray
                         1d array, log integrand at the points

    lower, upper    ::   numpy.ndarray
                         1d arrays, the grid's box

    points_per_axis ::   int
                         grid points per axis

    extra_point     ::   numpy.ndarray or None
                         a point to keep inside the window (the refined maximum), or None


    Returns
    -------
    window_lower    :   numpy.ndarray
                         1d array, lower corner of the window

    window_upper    :   numpy.ndarray
                         1d array, upper corner of the window
    '''
    step       = (upper - lower) / (points_per_axis - 1)            # grid spacing per axis
    finite     = np.isfinite(values)
    if not np.any(finite):
        return lower.copy(), upper.copy()                           # nothing to localize: keep the whole box
    # Points whose integrand is within SUPPORT_NATS of the maximum carry all but ~e^-30 of the mass.
    supported  = grid_c[finite & (values >= np.max(values[finite]) - SUPPORT_NATS)]
    if extra_point is not None:
        supported = np.vstack([supported, extra_point[None, :]])
    window_lower = np.maximum(lower, supported.min(axis=0) - step)
    window_upper = np.minimum(upper, supported.max(axis=0) + step)
    return window_lower, window_upper


def log_gaussian_segment_integral(log_values, points, lower, upper):
    '''
    log of the integral over [lower, upper] of exp(f), f exactly quadratic (or linear), read from three values.

    The second difference gives f'' and the central difference f'(a); for f'' < 0, exp(f) is a Gaussian of mean
    a - f'(a)/f'' and sigma 1/sqrt(-f''), and the integral is its peak height times sigma sqrt(2 pi) times the normal
    probability of [lower, upper]. A (numerically) flat curvature uses the exact integral of an exponential instead.

    Parameters
    ----------

    log_values      ::   numpy.ndarray
                         f at the three points

    points          ::   numpy.ndarray
                         three equally spaced points a - h, a, a + h

    lower, upper    ::   float
                         the segment


    Returns
    -------
    log_integral    :   float
                         log of the integral, nats
    '''
    step      = points[1] - points[0]
    curvature = (log_values[2] - 2 * log_values[1] + log_values[0]) / step ** 2         # f''
    slope     = (log_values[2] - log_values[0]) / (2 * step)                            # f'(a)
    if -curvature * (upper - lower) ** 2 < FLAT_CURVATURE:
        # f is (numerically) linear over the segment: int exp(f) = exp(f(a)) (e^{s(u-a)} - e^{s(l-a)}) / s
        if abs(slope) * (upper - lower) < FLAT_CURVATURE:
            return float(log_values[1] + np.log(upper - lower))         # f constant: exp(f(a)) times the length
        # log(e^larger - e^smaller) = larger + log1p(-e^(smaller - larger)), stable for any sign of the slope
        high_end = slope * (upper - points[1])
        low_end  = slope * (lower - points[1])
        larger   = max(high_end, low_end)
        smaller  = min(high_end, low_end)
        return float(log_values[1] + larger + np.log1p(-np.exp(smaller - larger)) - np.log(abs(slope)))
    # Completing the square: f(c) = peak - (c - mean)^2 / (2 sigma^2).
    precision = -curvature
    mean      = points[1] + slope / precision
    peak      = log_values[1] + 0.5 * slope ** 2 / precision
    sigma     = 1.0 / np.sqrt(precision)
    upper_z   = (upper - mean) / sigma
    lower_z   = (lower - mean) / sigma
    # log of Phi(upper_z) - Phi(lower_z) with log_ndtr = log Phi. Far in the upper tail Phi is ~1 and the difference
    # cancels, so there the equal difference of survival functions Phi(-lower_z) - Phi(-upper_z) is used.
    if lower_z > 0:                                          # whole segment above the mean: survival functions
        log_mass = log_ndtr(-lower_z) + np.log1p(-np.exp(log_ndtr(-upper_z) - log_ndtr(-lower_z)))
    else:
        log_mass = log_ndtr(upper_z) + np.log1p(-np.exp(log_ndtr(lower_z) - log_ndtr(upper_z)))
    # int exp(f) = e^peak sigma sqrt(2 pi) [Phi(upper_z) - Phi(lower_z)]
    return float(peak + np.log(sigma) + 0.5 * np.log(2 * np.pi) + log_mass)


def linear_coefficient_integral(log_likelihood_at, lower, upper):
    '''
    log of the integral over [lower, upper] of the likelihood as a function of one linear coefficient, others fixed:
    the likelihood is exactly Gaussian in it, so three values give the integral in closed form. The three points are
    placed twice: first across the segment, then around the conditional maximum (for round-off).

    The prediction S = h0 + X c is linear in a linear coefficient c, so the Gaussian log likelihood is exactly
    quadratic in c; its three values fix the quadratic (log_gaussian_segment_integral).

    Parameters
    ----------

    log_likelihood_at   ::   function
                             value of the linear coefficient -> log likelihood (unbounded)

    lower, upper        ::   float
                             the bounds of the linear coefficient


    Returns
    -------
    log_integral        :   float
                             -inf if the prediction is undefined
    '''
    # First placement: the two ends and the middle of the segment.
    points     = np.array([lower, 0.5 * (lower + upper), upper])
    log_values = np.array([log_likelihood_at(point) for point in points])
    if not np.all(np.isfinite(log_values)):
        return -np.inf
    step      = points[1] - points[0]
    curvature = (log_values[2] - 2 * log_values[1] + log_values[0]) / step ** 2
    # Second placement: over bounds of ~1e7 the peak can be far narrower than the segment, and differences of huge
    # log values lose digits; re-reading the quadratic at mean and mean +- sigma keeps the numbers of order one.
    if curvature < 0:                                        # re-centre on the maximum, one sigma apart
        slope  = (log_values[2] - log_values[0]) / (2 * step)
        mean   = points[1] - slope / curvature
        sigma  = 1.0 / np.sqrt(-curvature)
        points = np.array([mean - sigma, mean, mean + sigma])
        log_values = np.array([log_likelihood_at(point) for point in points])
        if not np.all(np.isfinite(log_values)):
            return -np.inf
    return log_gaussian_segment_integral(log_values, points, lower, upper)


def flat_box_log_evidence(form, fold, single, marginalized, lower, upper, check_convergence):
    '''
    log Z_b(R) of one held-out box under the flat prior: the integral of L_b over the bounds divided by their volume.
      |R| = 1: integrate_over_bounds on the integrand;
      a pair of two nonlinear coefficients: integrate_over_bounds in 2-D (the grid route refines its window on the
      support and doubles its resolution until converged);
      a pair with a linear coefficient: that coefficient is integrated in closed form (the likelihood is exactly
      Gaussian in it; a tensor grid cannot follow the thin ridges along which a degenerate linear coefficient runs over
      bounds of ~1e7, checked on G029), and the other coefficient by integrate_over_bounds.

    Parameters
    ----------

    form, fold, single, marginalized, lower, upper  ::   as flat_log_integrand

    check_convergence   ::   bool
                             also integrate with +4 Gauss-Hermite nodes (quadrature route)


    Returns
    -------
    result              :   dict
                             as integrate_over_bounds, logZ divided by the volume; route "linear_exact+<route>" for
                             the closed-form pairs
    '''
    # log V_R, the volume of the prior box in Stage-2 coordinates (the flat prior density is 1/V_R).
    log_volume = float(np.sum(np.log(upper - lower)))
    # Positions within R of its linear coefficients (names not in form.nl are linear).
    linear_in  = [position for position, name in enumerate(marginalized) if name not in form.nl]
    if len(marginalized) == 2 and linear_in:
        # Nested integral: the inner, linear coefficient in closed form; the outer one numerically.
        linear_position = linear_in[-1]
        outer_position  = 1 - linear_position
        # Integrand without bounds: the inner integral applies the linear coefficient's bounds itself.
        unbounded       = flat_log_integrand(form, fold, single, marginalized, np.full(2, -np.inf), np.full(2, np.inf))

        def outer_log_integrand(outer_values):
            # outer_values is a 1-element array (the outer coefficient); returns log int L_b d(linear coefficient).
            if outer_values[0] < lower[outer_position] or outer_values[0] > upper[outer_position]:
                return -np.inf

            def log_likelihood_at(linear_value):
                point = np.zeros(2)
                point[outer_position]  = outer_values[0]
                point[linear_position] = linear_value
                return unbounded(point)

            return linear_coefficient_integral(log_likelihood_at, lower[linear_position], upper[linear_position])

        result = integrate_over_bounds(outer_log_integrand, lower[[outer_position]], upper[[outer_position]],
                                       check_convergence)
        result["route"] = f"linear_exact+{result['route']}"
    else:
        # |R| = 1, or two nonlinear coefficients: integrate the likelihood over the prior box directly.
        log_integrand = flat_log_integrand(form, fold, single, marginalized, lower, upper)
        result        = integrate_over_bounds(log_integrand, lower, upper, check_convergence)
    # Divide by V_R: log Z_b(R) = log int L_b dc_R - log V_R.
    result["logZ"] = result["logZ"] - log_volume
    return result


def declared_range(form, marginalized):
    '''
    The range of the fits behind the flat-prior bounds: the declared range of every nonlinear coefficient (Stage-2
    coordinates), unbounded for the linear ones.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    marginalized    ::   tuple
                         names of R


    Returns
    -------
    lower, upper    :   numpy.ndarray
                         1d arrays over R (+-inf for linear coefficients)
    '''
    lower = np.full(len(marginalized), -np.inf)
    upper = np.full(len(marginalized), np.inf)
    for position, name in enumerate(marginalized):
        if name in form.nl:
            # NLSpec: lo and hi in native units, converted to Stage-2 coordinates (log10 for log spacing).
            specification   = form.nl[name]
            lower[position] = specification.to_coord(specification.lo)
            upper[position] = specification.to_coord(specification.hi)
    return lower, upper


def bounds_task(task):
    '''
    Fits of R to one chunk of the complete boxes of one training suite of one fold (a worker task), the nonlinear
    coefficients inside their declared range (declared_range).

    Each box is fitted by maximum likelihood under its own suite's held-out whitening C_fit,b, the other coefficients
    at the fold mean mu_O (flat_prior_map.best_free_values).

    Parameters
    ----------

    task            ::   tuple
                         (held-out suite of the fold, R, training suite, first, stop): positions first .. stop - 1 of
                         the training suite's complete boxes


    Returns
    -------
    result          :   tuple
                         (held-out suite, R, training suite, first, array of shape (stop - first, |R|) of fits)
    '''
    held_out_suite, marginalized, training_suite, first, stop = task
    fold  = FOLDS[held_out_suite]                   # the fold supplies mu and the coefficient order
    block = BLOCKS[training_suite]                  # the training suite supplies the boxes
    rows  = v4_engine.complete_box_rows(block)      # rows of boxes with every k bin valid

    fit_range = declared_range(FORM, marginalized)
    fits = []
    for position in range(first, stop):
        box         = rows[position]
        # One-box slices (first dimension 1) of the observables and of S.
        observables = {name: values[[box]] for name, values in block.obs.items()}
        free_values, _ = flat_prior_map.best_free_values(FORM, observables, block.y[[box]],
                                                         block.final_whitener.for_box(box), fold.s2.mu,
                                                         fold.coeff_order, list(marginalized), config.REDSHIFTS,
                                                         fit_range)
        fits.append(free_values)
    return held_out_suite, marginalized, training_suite, first, np.array(fits)


def training_bounds(pool, candidate_sets):
    '''
    Flat-prior bounds of several sets in every fold: the BOUND_PERCENTILES of flat_prior_map over the training-box fits
    (the parallel form of flat_prior_map.training_box_bounds).

    Parameters
    ----------

    pool            ::   multiprocessing.Pool
                         workers forked after v4_engine.install_fitted

    candidate_sets  ::   list
                         non-empty tuples of coefficient names


    Returns
    -------
    bounds          :   dict
                         (held-out suite, R) -> (lower, upper), 1d arrays over R (Stage-2 coordinates)
    '''
    # One task per (set, fold, training suite, chunk of BOXES_PER_TASK boxes).
    tasks = []
    for marginalized in candidate_sets:
        for held_out_suite, fold in FOLDS.items():
            for training_suite in fold.training:
                number_complete = len(v4_engine.complete_box_rows(BLOCKS[training_suite]))
                for first in range(0, number_complete, BOXES_PER_TASK):
                    tasks.append((held_out_suite, marginalized, training_suite, first,
                                  min(first + BOXES_PER_TASK, number_complete)))
    results = pool.map(bounds_task, tasks)

    # Gather the chunks of the three training suites of each (fold, set).
    fits_of_fold = {}
    for held_out_suite, marginalized, _, _, fits in results:
        fits_of_fold.setdefault((held_out_suite, marginalized), []).append(fits)

    # Bounds: the 1st and 99th percentiles of the pooled training fits, coefficient by coefficient.
    bounds = {}
    for fold_and_set, chunks in fits_of_fold.items():
        training_fits = np.concatenate(chunks, axis=0)                     # (training boxes, |R|)
        lower = np.percentile(training_fits, flat_prior_map.BOUND_PERCENTILES[0], axis=0)
        upper = np.percentile(training_fits, flat_prior_map.BOUND_PERCENTILES[1], axis=0)
        bounds[fold_and_set] = (lower, upper)
    return bounds


def flat_suite_set_task(task):
    '''
    Flat-prior log Z_b(R) of one chunk of the complete boxes of one held-out suite (a worker task).

    Parameters
    ----------

    task            ::   tuple
                         (suite, R, first, stop, lower, upper); lower and upper are None for R = {}


    Returns
    -------
    result          :   tuple
                         (suite, R, first, list of log Z_b, diagnostics dict of the chunk)
    '''
    suite, marginalized, first, stop, lower, upper = task
    fold  = FOLDS[suite]                            # the fold that holds this suite out
    block = BLOCKS[suite]
    rows  = v4_engine.complete_box_rows(block)

    # Diagnostics of the chunk: maxima ("conv", "tail", "*_max") and counts of boxes ("not_pd", "dense_grid",
    # "n_undefined", "n_unresolved"); dense_grid counts boxes that took the grid route.
    box_log_evidences = []
    diagnostics = {"conv": 0.0, "tail": 0.0, "not_pd": 0, "dense_grid": 0, "n_undefined": 0, "n_unresolved": 0,
                   "outside_fraction_max": 0.0, "resolution_max": 0.0}
    for position in range(first, stop):
        single = per_box_evidence.one_box_block(block, rows[position])
        if len(marginalized) == 0:
            # R = {}: nothing to integrate, log Z_b = log L_b(mu), the same as the Gaussian route.
            result = evidence.logZ_pred(FORM, fold, single, [], config.REDSHIFTS, check_conv=False)
            result["route"] = "exact"
        else:
            check_convergence = position % CONV_CHECK_STRIDE == 0
            result = flat_box_log_evidence(FORM, fold, single, marginalized, lower, upper, check_convergence)
        box_log_evidences.append(result["logZ"])
        diagnostics["conv"] = max(diagnostics["conv"], result.get("conv_delta", 0.0))
        diagnostics["tail"] = max(diagnostics["tail"], result.get("tail_mass", 0.0))
        diagnostics["not_pd"]     += 0 if result.get("hessian_pd", True) else 1
        diagnostics["dense_grid"] += 1 if result["route"].endswith("grid") else 0
        diagnostics["n_undefined"] += 1 if result["route"] == "undefined" else 0
        diagnostics["outside_fraction_max"] = max(diagnostics["outside_fraction_max"],
                                                  result.get("outside_fraction", 0.0))
        diagnostics["resolution_max"] = max(diagnostics["resolution_max"], result.get("resolution_delta", 0.0))
        diagnostics["n_unresolved"]  += 0 if result.get("resolved", True) else 1
    return suite, marginalized, first, box_log_evidences, diagnostics


def flat_scorer(pool, bounds_store):
    '''
    The per-box scorer under the flat prior, for per_box_ladder.forward_ladder. Bounds of new sets are computed first
    (training-box fits) and kept in bounds_store.

    Parameters
    ----------

    pool            ::   multiprocessing.Pool
                         workers forked after v4_engine.install_fitted

    bounds_store    ::   dict
                         (held-out suite, R) -> (lower, upper); filled in place


    Returns
    -------
    score_sets      :   function
                         list of tuples -> dict R -> entry (as per_box_evidence.score_sets, plus "bounds")
    '''
    def score_sets(candidate_sets):
        '''
        Score several marginalized sets: per-box log Z_b, their sums per fold, the total log Z and sigma_fold.

        Parameters
        ----------

        candidate_sets  ::   list
                             tuples of coefficient names (the empty tuple is R = {})


        Returns
        -------
        scores          :   dict
                             R -> entry with per_fold (suite -> sum of log Z_b, nats), boxes (suite -> list of log
                             Z_b), total (sum over folds), sigma_fold (sample standard deviation of the fold totals),
                             the integration diagnostics, and bounds (suite -> lower, upper) for non-empty R
        '''
        # Bounds of every fold are computed together, so checking the first fold is enough.
        new_sets = [marginalized for marginalized in candidate_sets
                    if marginalized and (next(iter(FOLDS)), marginalized) not in bounds_store]
        if new_sets:
            bounds_store.update(training_bounds(pool, new_sets))

        # One task per (set, held-out suite, chunk of BOXES_PER_TASK boxes).
        tasks = []
        for marginalized in candidate_sets:
            for suite in FOLDS:
                lower, upper    = bounds_store[(suite, marginalized)] if marginalized else (None, None)
                number_complete = len(v4_engine.complete_box_rows(BLOCKS[suite]))
                for first in range(0, number_complete, BOXES_PER_TASK):
                    tasks.append((suite, marginalized, first, min(first + BOXES_PER_TASK, number_complete),
                                  lower, upper))
        results = pool.map(flat_suite_set_task, tasks)
        results = sorted(results, key=lambda result: (result[1], result[0], result[2]))   # chunks back in box order

        # Merge the chunks: per-box values in box order, diagnostics as maxima or sums.
        scores = {}
        for marginalized in candidate_sets:
            scores[marginalized] = {"per_fold": {}, "boxes": {}, "conv": 0.0, "tail": 0.0, "not_pd": 0,
                                    "dense_grid": 0, "n_undefined": 0, "n_unresolved": 0,
                                    "outside_fraction_max": 0.0, "resolution_max": 0.0}
        for suite, marginalized, _, box_log_evidences, diagnostics in results:
            entry = scores[marginalized]
            entry["boxes"].setdefault(suite, []).extend(box_log_evidences)
            for name in ("conv", "tail", "outside_fraction_max", "resolution_max"):
                entry[name] = max(entry[name], diagnostics[name])
            for name in ("not_pd", "dense_grid", "n_undefined", "n_unresolved"):
                entry[name] += diagnostics[name]

        # Score of each set: log Z = sum over folds of sum over held-out boxes of log Z_b; sigma_fold is the scatter
        # of the four fold totals, the promotion threshold of the ladder.
        for marginalized, entry in scores.items():
            for suite in FOLDS:
                entry["per_fold"][suite] = float(np.sum(entry["boxes"][suite]))
            fold_totals         = [entry["per_fold"][suite] for suite in FOLDS]
            entry["total"]      = float(np.sum(fold_totals))
            entry["sigma_fold"] = scoring.sigma_fold(fold_totals)
            if marginalized:
                entry["bounds"] = {suite: {"lower": bounds_store[(suite, marginalized)][0].tolist(),
                                           "upper": bounds_store[(suite, marginalized)][1].tolist()}
                                   for suite in FOLDS}
        return scores

    return score_sets
