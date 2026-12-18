"""Multistart minimizer for the per-box MAP fits (replaces the single Nelder-Mead from the prior mean).

The per-box objective is a sum of squares, Q(x) = |r(x)|^2: the box's whitened residuals and, under a Gaussian prior,
the whitened prior offset u = chol(Sigma_RR)^(-1) (x - mu_R). A single local search from the prior mean stops in the
first basin it meets; for boxes far from the training suites (SIMBA) a deeper basin lies several prior sigma away.

  1. Global stage: Q at a scrambled Sobol design (fixed seed, 2^(11 + max(0, M - 2)) points), in whitened coordinates
     for a Gaussian prior or in the bounds rectangle for a flat prior, plus the prior mean and any extra starts.
  2. Starts by basin: a design point starts a local fit only if no lower design point lies within the linkage radius
     (multi-level single linkage); at most MAX_STARTS of them, all within Q_WINDOW of the best design value.
  3. Local stage: scipy.optimize.least_squares (trust-region reflective; bounded for a flat prior), Nelder-Mead where
     the least-squares fit fails; the lowest Q over all starts is kept.
  4. Gaussian prior only: Q(x) >= |u|^2, so every minimizer satisfies |u*| <= sqrt(Q_best). If that radius exceeds the
     sampled half-width, the design is redrawn over a wider cube (up to MAX_HALF_WIDTH) and step 2-3 repeated, so the
     search region provably contains the global minimizer whenever the returned `region_contains_optimum` is True.

The result also reports the number of distinct minima found and the Q gap between the best two, for diagnostics.
Choose the design size with the doubling test (convergence_check in the analysis scripts), not by assumption: rerun
with power_offset=1 (twice the design) and check that the minimum does not change. (The convergence_check script is
not part of this release.)

Where it sits in the pipeline: p_engine_cfit.restricted_box_map_point (Gaussian prior, held-out box) calls
gaussian_map, and flat_prior_map.best_free_values (flat prior) calls flat_map; both pass a residuals(x) function that
returns the box's whitened S residuals [C_fit,b^(-j)]^(-1/2) (S_b - S_model(x)) at the 16 k bins. This module knows
nothing about the physics: it minimizes a sum of squares over a few (M <= 3) coefficients. It reads and writes no
files.

Search coordinates. Under a Gaussian prior the search runs in whitened coordinates u, with x = mu_R + chol(Sigma_RR) u,
so the prior term is |u|^2 and one unit of u is one prior sigma along each principal direction. Under a flat prior it
runs in the unit rectangle, x = lower + (upper - lower) * t with t in [0, 1]^M. In both cases the design, the linkage
radius and SAME_MINIMUM are measured in these coordinates.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import qmc

#####################################################################
# Settings
#####################################################################
SOBOL_BASE_POWER   = 11            # 2^11 = 2048 design points for M <= 2, doubled per extra free coefficient
SOBOL_SEED         = 20261214      # scrambled Sobol, fixed seed: the same design for every box (reproducible)
INITIAL_HALF_WIDTH = 8.0           # Gaussian prior: first design over +-8 prior sigma in whitened coordinates
MAX_HALF_WIDTH     = 64.0          # Gaussian prior: widest design if sqrt(Q_best) keeps exceeding the half-width
Q_WINDOW           = 30.0          # only design points within this of the best design Q start a local fit
MAX_STARTS         = 20            # at most this many basin starts per design
LINKAGE_FACTOR     = 1.0           # linkage radius = this x the mean design spacing (side / N^(1/M))
SAME_MINIMUM       = 1e-3          # two local fits ending this close (whitened / unit-rectangle units) are one minimum
FAILED_RESIDUAL    = 1e8           # residual entries where the prediction fails (Q ~ 1e16 x length)
LEAST_SQUARES_OPTIONS = {"method": "trf", "xtol": 1e-12, "ftol": 1e-12, "gtol": 1e-12, "max_nfev": 2000}
NELDER_MEAD_OPTIONS   = {"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000}


def design_size(dimension, power_offset=0):
    '''
    Number of Sobol design points for a given number of free coefficients.

    Parameters
    ----------

    dimension       ::   int
                         number of free coefficients M

    power_offset    ::   int
                         added to the power of two (1 doubles the design; used by the convergence test)


    Returns
    -------
    size            :   int
                         2^(SOBOL_BASE_POWER + max(0, M - 2) + power_offset)
    '''
    return 2 ** (SOBOL_BASE_POWER + max(0, dimension - 2) + power_offset)


def unit_design(dimension, power_offset=0):
    '''
    Scrambled Sobol points in the unit cube [0, 1)^M (fixed seed).

    Parameters
    ----------

    dimension       ::   int
                         number of free coefficients M

    power_offset    ::   int
                         as design_size


    Returns
    -------
    points          :   numpy.ndarray
                         array of shape (design_size, M)
    '''
    # random_base2(m) draws 2^m points, the balanced Sobol sizes; m is recovered from the design size
    sampler = qmc.Sobol(d=dimension, scramble=True, seed=SOBOL_SEED)
    return sampler.random_base2(m=int(np.log2(design_size(dimension, power_offset))))


def basin_starts(points, values, linkage_radius):
    '''
    Design points that start a local fit: within Q_WINDOW of the best, and with no lower design point closer than
    the linkage radius (multi-level single linkage); at most MAX_STARTS, lowest first.

    Parameters
    ----------

    points          ::   numpy.ndarray
                         array of shape (N, M), design points in the search coordinates

    values          ::   numpy.ndarray
                         1d array of length N, Q at the design points (inf where the prediction fails)

    linkage_radius  ::   float
                         radius in the search coordinates


    Returns
    -------
    indices         :   list
                         indices into points
    '''
    # design points sorted by Q, lowest first; points where the prediction failed (Q = inf) are dropped
    order = np.argsort(values)
    order = order[np.isfinite(values[order])]
    if len(order) == 0:
        return []
    best_value = values[order[0]]

    # Multi-level single linkage: walking up in Q, a point starts a local fit only if no lower point lies within the
    # linkage radius. A point with a lower neighbour would most likely descend into that neighbour's basin, so this
    # keeps about one start per basin. The walk stops at the Q window or after MAX_STARTS starts.
    starts     = []
    for position, index in enumerate(order):
        if values[index] > best_value + Q_WINDOW or len(starts) >= MAX_STARTS:
            break
        lower = order[:position]                          # every design point with a lower Q
        if position == 0 or np.min(np.linalg.norm(points[lower] - points[index], axis=1)) > linkage_radius:
            starts.append(int(index))
    return starts


def local_fit(residual_vector, start, bounds):
    '''
    Least-squares fit of the residual vector from one start (Nelder-Mead fallback where it fails).

    Parameters
    ----------

    residual_vector ::   callable
                         search coordinates (1d array) -> residual vector whose squared norm is Q

    start           ::   numpy.ndarray
                         1d array, the start in the search coordinates

    bounds          ::   tuple or None
                         (lower, upper) in the search coordinates, or None


    Returns
    -------
    point, value    :   numpy.ndarray, float
                         the end point and its Q
    '''
    # bounded trust-region fit for a flat prior (the start must lie inside the bounds), unbounded otherwise
    keyword = {} if bounds is None else {"bounds": bounds}
    if bounds is not None:
        start = np.clip(start, bounds[0], bounds[1])

    # least_squares minimizes 0.5 |r|^2, so Q is recomputed as |r|^2 from the residuals at the end point;
    # a numerical failure inside the prediction marks this start as failed (Q = inf)
    try:
        fit = least_squares(residual_vector, start, **keyword, **LEAST_SQUARES_OPTIONS)
        point, value = fit.x, float(np.sum(fit.fun ** 2))
    except (ValueError, FloatingPointError, OverflowError):
        point, value = start, np.inf

    # Fallback: if the fit failed or ended where the prediction fails (residuals of FAILED_RESIDUAL give Q far above
    # this threshold), try a derivative-free Nelder-Mead from the same start and keep it if it is lower
    if not np.isfinite(value) or value >= FAILED_RESIDUAL:
        fallback = minimize(lambda x: float(np.sum(residual_vector(x) ** 2)), start, method="Nelder-Mead",
                            bounds=None if bounds is None else list(zip(*bounds)), options=NELDER_MEAD_OPTIONS)
        if fallback.fun < value:
            point, value = fallback.x, float(fallback.fun)
    return point, value


def search(residual_vector, dimension, scale_points, bounds, extra_starts, power_offset=0):
    '''
    One global stage (Sobol design) plus local fits from the basin starts and the extra starts.

    Parameters
    ----------

    residual_vector ::   callable
                         search coordinates -> residual vector

    dimension       ::   int
                         number of free coefficients M

    scale_points    ::   callable
                         unit-cube points (N, M) -> search coordinates (N, M)

    bounds          ::   tuple or None
                         (lower, upper) in the search coordinates for the local fits

    extra_starts    ::   list
                         1d arrays in the search coordinates, always started

    power_offset    ::   int
                         as design_size


    Returns
    -------
    minima          :   list
                         (point, Q) of every local fit

    side            :   float
                         side of the design cube in the search coordinates (for the linkage radius)
    '''
    # global stage: Q = |r|^2 at every design point (N points, N = design_size)
    unit   = unit_design(dimension, power_offset)                # (N, M) in [0, 1)^M
    points = scale_points(unit)                                  # (N, M) in the search coordinates
    values = np.array([float(np.sum(residual_vector(point) ** 2)) for point in points])
    values[~np.isfinite(values)] = np.inf

    # linkage radius: LINKAGE_FACTOR times the mean spacing of N points in a cube of this side, side / N^(1/M)
    side   = float(np.max(np.ptp(points, axis=0)))
    radius = LINKAGE_FACTOR * side / len(points) ** (1.0 / dimension)

    # local stage: one fit per basin start, plus the extra starts that are always run
    starts = [points[index] for index in basin_starts(points, values, radius)] + list(extra_starts)
    return [local_fit(residual_vector, np.array(start, float), bounds) for start in starts]


def summarize(minima):
    '''
    Best point, its Q, the number of distinct minima and the gap between the best two.

    Parameters
    ----------

    minima          ::   list
                         (point, Q) pairs in the search coordinates


    Returns
    -------
    best_point      :   numpy.ndarray
                         1d array in the search coordinates

    info            :   dict
                         Q, n_minima, second_gap (inf with one minimum)
    '''
    # sort the local fits by Q; walking up, a fit is a new minimum unless it ended within SAME_MINIMUM of one
    # already kept (failed fits, Q = inf, are never counted)
    minima   = sorted(minima, key=lambda pair: pair[1])
    distinct = []
    for point, value in minima:
        if np.isfinite(value) and all(np.linalg.norm(point - other) > SAME_MINIMUM for other, _ in distinct):
            distinct.append((point, value))
    best_point, best_value = minima[0]
    second_gap = distinct[1][1] - distinct[0][1] if len(distinct) > 1 else np.inf
    return best_point, {"Q": float(best_value), "n_minima": len(distinct), "second_gap": float(second_gap)}


def gaussian_map(residuals, prior_mean, prior_covariance, extra_starts=(), power_offset=0):
    '''
    Global MAP under a Gaussian prior: minimize |residuals(x)|^2 + (x - mu)^T Sigma^(-1) (x - mu).

    Parameters
    ----------

    residuals       ::   callable
                         coefficient vector x (1d, length M) -> 1d array of whitened data residuals, or None where
                         the prediction fails

    prior_mean      ::   numpy.ndarray
                         1d array mu_R

    prior_covariance::   numpy.ndarray
                         2d array Sigma_RR

    extra_starts    ::   sequence
                         coefficient vectors that are always started (e.g. the old single-start answer)

    power_offset    ::   int
                         as design_size (1 for the doubling test)


    Returns
    -------
    best            :   numpy.ndarray
                         1d array, the MAP coefficients

    info            :   dict
                         Q (= L + |u|^2), L, prior_penalty, n_minima, second_gap, half_width,
                         region_contains_optimum (sqrt(Q) <= half_width), rounds
    '''
    # whitened coordinates: x = mu_R + L u with Sigma_RR = L L^T, so (x - mu_R)^T Sigma_RR^(-1) (x - mu_R) = |u|^2
    dimension = len(prior_mean)
    cholesky  = np.linalg.cholesky(prior_covariance)            # L, lower triangular (M, M)
    inverse   = np.linalg.inv(cholesky)                         # L^(-1), maps x - mu_R to u
    length    = [None]                                          # number of data residuals, learned at the first success

    def residual_vector(whitened):
        '''
        The stacked residual vector [data residuals, u] at one point in whitened coordinates; its squared norm is
        Q = L + |u|^2, twice the negative log posterior up to a constant.

        Parameters
        ----------

        whitened        ::   numpy.ndarray
                             1d array u of length M

        Returns
        -------
        vector          :   numpy.ndarray
                             1d array of length (number of data residuals + M); every entry FAILED_RESIDUAL where the
                             prediction fails (the length must stay fixed for least_squares, 16 data bins if no
                             prediction has succeeded yet)
        '''
        data = residuals(prior_mean + cholesky @ whitened)
        if data is None or not np.all(np.isfinite(data)):
            size = length[0] if length[0] is not None else 16
            return np.full(size + dimension, FAILED_RESIDUAL)
        length[0] = len(data)
        return np.concatenate([data, whitened])

    # always-run starts: the prior mean (u = 0) and the extra starts mapped to u = L^(-1) (x - mu_R)
    starts = [np.zeros(dimension)] + [inverse @ (np.asarray(start, float) - prior_mean) for start in extra_starts]

    # Rounds over growing design cubes [-h, h]^M. Every minimizer has |u*|^2 <= Q(u*) <= Q_best, so all of them lie in
    # the ball of radius sqrt(Q_best); once that radius fits inside the cube the search region contains the global
    # minimizer. Otherwise widen the cube (at least doubled, up to MAX_HALF_WIDTH) and search again from the best
    # point so far; the local minima of all rounds are pooled.
    half_width, minima, rounds = INITIAL_HALF_WIDTH, [], 0
    while True:
        rounds += 1
        minima += search(residual_vector, dimension, lambda unit, h=half_width: (2.0 * unit - 1.0) * h, None, starts,
                         power_offset)
        best_whitened, info = summarize(minima)
        radius = np.sqrt(info["Q"])
        if radius <= half_width or half_width >= MAX_HALF_WIDTH:
            break
        half_width = min(MAX_HALF_WIDTH, max(2.0 * half_width, radius))
        starts     = [best_whitened]

    # split Q at the best point into the data part L = |r|^2 (first entries) and the prior penalty |u|^2 (last M)
    final = residual_vector(best_whitened)
    info.update({"L": float(np.sum(final[:-dimension] ** 2)), "prior_penalty": float(np.sum(best_whitened ** 2)),
                 "half_width": float(half_width), "region_contains_optimum": bool(np.sqrt(info["Q"]) <= half_width),
                 "rounds": rounds})
    return prior_mean + cholesky @ best_whitened, info


def flat_map(residuals, lower, upper, start, extra_starts=(), power_offset=0):
    '''
    Global minimum of |residuals(x)|^2 inside the rectangle [lower, upper] (MAP under a flat prior).

    Parameters
    ----------

    residuals       ::   callable
                         as gaussian_map

    lower, upper    ::   numpy.ndarray
                         1d arrays, the bounds

    start           ::   numpy.ndarray
                         1d array, always started (the old code's start, clipped)

    extra_starts    ::   sequence
                         further coefficient vectors that are always started

    power_offset    ::   int
                         as design_size


    Returns
    -------
    best            :   numpy.ndarray
                         1d array, the bounded maximum-likelihood coefficients

    info            :   dict
                         Q (= L), n_minima, second_gap
    '''
    # unit-rectangle coordinates t: x = lower + width * t; a degenerate bound (upper <= lower) gets width 1 so the
    # mapping stays invertible
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    width        = np.where(upper > lower, upper - lower, 1.0)
    dimension    = len(lower)
    length       = [None]                                   # number of data residuals, learned at the first success

    def residual_vector(unit_point):                       # search in the unit rectangle
        '''
        The whitened data residuals at one point of the unit rectangle (no prior term: the prior is flat).

        Parameters
        ----------

        unit_point      ::   numpy.ndarray
                             1d array t of length M, in [0, 1]^M

        Returns
        -------
        vector          :   numpy.ndarray
                             1d array of data residuals; every entry FAILED_RESIDUAL where the prediction fails
        '''
        data = residuals(lower + width * unit_point)
        if data is None or not np.all(np.isfinite(data)):
            return np.full(length[0] if length[0] is not None else 16, FAILED_RESIDUAL)
        length[0] = len(data)
        return data

    # the given starts, clipped into the rectangle and mapped to t; one design over the whole rectangle, bounded fits
    starts = [(np.clip(np.asarray(point, float), lower, upper) - lower) / width for point in [start, *extra_starts]]
    minima = search(residual_vector, dimension, lambda unit: unit, (np.zeros(dimension), np.ones(dimension)), starts,
                    power_offset)
    best_unit, info = summarize(minima)
    info["L"] = info["Q"]
    return lower + width * best_unit, info
