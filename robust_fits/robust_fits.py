"""Multistart per-box MAP fits and converged per-box evidence for the v4 analysis.

install() replaces three functions of the v4 engine at run time; nothing in the v4 folders is edited.

  Gaussian MAP   p_engine_cfit.restricted_box_map. v4 ran one Nelder-Mead from mu_R and missed better posterior modes
                 (611 of the 3,726 boxes of rank 1). Now the v4 run is repeated as it was and Nelder-Mead is also run in
                 whitened prior coordinates u (c_R = mu_R + L u, L L^T = Sigma_RR) from the lowest local minima of a scan
                 of the objective; the lowest objective wins, so no fit is worse than in v4.
  flat MAP       flat_prior_map.flat_box_map, the held-out boxes only: the same multistart inside the flat-prior
                 rectangle. The training-box fits that set the rectangle (flat_prior_map.best_free_values) are not
                 changed, so the flat prior is the v4 one.
  evidence       per_box_evidence.robust_box_log_evidence. On its fallback v4 kept the larger of a Gauss-Hermite and a
                 coarse-grid estimate. Now every box either passes a Gauss-Hermite check (one posterior mode, a
                 positive-definite Hessian, small outer-node weight, +4 nodes within GH_TOLERANCE, no high scan point
                 outside the mode's window) or is integrated by the trapezoid rule on a grid around each posterior mode,
                 halving the step until the log integral changes by less than GRID_TOLERANCE.

All three work in the coordinates of the v4 code they replace (Stage-2 coordinates, whitened prior coordinates inside),
with the v4 objective: Q / 2 = r^T C^-1 r / 2 + |u|^2 / 2 for the Gaussian MAP, r^T C^-1 r / 2 for the flat MAP.

Notation (as in the paper)
    S(k)          P_hydro / P_DMO - 1 in 16 k bins; a box's truth is its S, a form's prediction its S at coefficients c
    fold j        leave-one-suite-out fold: the fold prior N(mu, Sigma) of all coefficients is fitted to the three
                  training suites (Stage 2), suite j is held out
    R             the marginalized coefficients of a held-out box (|R| <= 2); c_R their values, mu_R and Sigma_RR the
                  fold prior restricted to them, c_-R(c_R) the other coefficients at their conditional prior mean
    C             the box's covariance C_fit,b^(-j) = C_fv^(-j) / h + the survey covariance; r = S_truth - S_predicted,
                  and r^T C^-1 r is evaluated as |w(S_truth) - w(S_predicted)|^2 with the box's whitener w
    u             whitened prior coordinates: c_R = mu_R + L u with L L^T = Sigma_RR (Cholesky), so the prior is N(0, I)
                  in u, |u|^2 = (c_R - mu_R)^T Sigma_RR^-1 (c_R - mu_R), and +-8 in u is +-8 prior sigma
    t             window coordinates of the evidence grid: u = centre + A t, A the Cholesky factor of the Laplace
                  covariance of a posterior mode, so a step of 1 in t is one Laplace sigma
    log Z_b(R)    per-box evidence, log int N(c_R | mu_R, Sigma_RR) L_b(c_R) dc_R (nats); summed over the held-out boxes
                  of all four folds it is the paper's score log Z

Stage-2 coordinates are those in which the fold prior is Gaussian: linear coefficients as they are, log-spaced nonlinear
coefficients as log10 of their value (core/engine/forms.py, NLSpec.to_coord).

Where it sits in the pipeline
    installed by robust_fits/analyse_form_robust.py (the multistart run, started per form by run_robust_node.sh) and,
    through converged_evidence.install, by evidence_convergence/analyse_form_converged.py; the paper's losses come from
    the multistart run (results/multistart_fits/), its Gaussian scores from the converged-evidence run.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

#####################################################################
# Settings
#####################################################################
# MAP multistart
SCAN_HALF_WIDTH      = 8.0                               # scan of the Gaussian objective over +-8 prior sigma in u
SCAN_POINTS          = {1: 41, 2: 21, 3: 9, 4: 7, 5: 5}  # scan points per axis by |R| (2-D: step 0.8 prior sigma)
NUMBER_OF_STARTS     = 4                                 # lowest local minima of the scan used as starts
OPTIMIZER_OPTIONS    = {"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}   # Nelder-Mead in u (v4: 1e-6, 1e-8 in c)
POLISH_RESTARTS      = 3                                 # Nelder-Mead restarts from the best point (simplex collapse)
POLISH_IMPROVEMENT   = 1e-9                              # stop restarting below this objective change
FAILED_FIT_PENALTY   = 1e30                              # objective of an undefined prediction, as v4

# evidence
MODE_SEARCH_WINDOW   = 40.0       # nats: scan maxima this close to the best start a mode search
MODE_KEEP_WINDOW     = 30.0       # nats: polished modes this close to the best enter the integral
UNCOVERED_WINDOW     = 20.0       # nats: a scan point this close to the best must lie inside a mode window
WINDOW_HALF_WIDTH    = 8.0        # Laplace sigma: half-width of a mode window
INITIAL_STEP         = 0.5        # Laplace sigma: first grid step (33 points per axis over +-8 sigma)
GRID_TOLERANCE       = 1e-3       # nats: change of the log integral at which the step halving stops
GH_TOLERANCE         = 1e-3       # nats: Gauss-Hermite with +4 nodes must agree to this
TAIL_LIMIT           = 0.01       # outer-node weight above which Gauss-Hermite is not trusted (as v4)
EDGE_LIMIT           = 1e-6       # share of a window integral on its edge above which the window is widened
MAX_EXPANSIONS       = 3          # widenings of one window
MAX_GRID_POINTS      = {1: 2 ** 16 + 1, 2: 513 ** 2}     # points of one window grid; the halving stops here
HESSIAN_STEP         = 1e-3       # first finite-difference step in u (made smaller for narrow modes)
MERGE_DISTANCE       = 1.0        # Laplace sigma: polished modes closer than this are the same mode

# set by install(): the v4 modules
P_ENGINE_CFIT     = None           # cfit_engine/p_engine_cfit.py (restricted_box_map, MAP_OPTIONS, ...)
FLAT_PRIOR_MAP    = None           # vsurvey/flat_prior_map.py (flat_box_map, best_free_values, AT_BOUND_FRACTION)
PER_BOX_EVIDENCE  = None           # perbox_evidence/per_box_evidence.py (box_log_integrand, scan_local_maxima, ...)
EVIDENCE          = None           # core/engine/evidence.py (conditional, to_native, gh_integrate, QUAD_NODES, ...)
ORIGINAL_FUNCTIONS = {}            # name -> the engine function before it was replaced


#####################################################################
# Shared helpers
#####################################################################
def regular_points(lower, upper, points_per_axis):
    '''
    The points of a regular grid over an axis-aligned box, in C order.

    Parameters
    ----------

    lower               ::   numpy.ndarray
                             1d array, lower edge on every axis

    upper               ::   numpy.ndarray
                             1d array, upper edge on every axis

    points_per_axis     ::   int
                             grid points per axis


    Returns
    -------
    points              :   numpy.ndarray
                             array of shape (points_per_axis^d, d)
    '''
    # one 1d axis per dimension, their Cartesian product with "ij" indexing, flattened in C order (last axis fastest):
    # the flat index of a point is the same as in values.reshape((points_per_axis,) * d)
    axes   = [np.linspace(low, high, points_per_axis) for low, high in zip(lower, upper)]
    mesh   = np.meshgrid(*axes, indexing="ij")
    points = np.stack([axis.ravel() for axis in mesh], axis=1)
    return points


def lowest_local_minima(values, dimension, points_per_axis, number_of_minima):
    '''
    Flat indices of the lowest local minima of a scan on a regular grid (each point compared with its neighbours).

    Parameters
    ----------

    values              ::   numpy.ndarray
                             1d array, objective at the grid points (C order of regular_points)

    dimension           ::   int
                             number of grid axes

    points_per_axis     ::   int
                             grid points per axis

    number_of_minima    ::   int
                             how many to return


    Returns
    -------
    minima              :   list
                             flat grid indices, lowest objective first
    '''
    # a minimum of the objective is a maximum of its negative; undefined points (nan) become +inf, i.e. never minima
    finite_values = np.where(np.isfinite(values), values, np.inf)
    minima        = PER_BOX_EVIDENCE.scan_local_maxima(-finite_values, dimension, points_per_axis)
    return [int(index) for index in minima[:number_of_minima]]


def polished_minimum(objective, start, bounds=None):
    '''
    Nelder-Mead from one start, restarted from its own result until the objective stops improving.

    Parameters
    ----------

    objective           ::   function
                             1d array -> float

    start               ::   numpy.ndarray
                             1d array, first point

    bounds              ::   list or None
                             (lower, upper) pairs per coordinate, or None


    Returns
    -------
    point               :   numpy.ndarray
                             1d array, best point found

    value               :   float
                             objective there
    '''
    # A Nelder-Mead simplex can collapse before it reaches the minimum; restarting from the result builds a fresh
    # simplex there. Restart at most POLISH_RESTARTS times, and stop once a restart gains less than POLISH_IMPROVEMENT.
    result = minimize(objective, start, method="Nelder-Mead", bounds=bounds, options=OPTIMIZER_OPTIONS)
    point  = result.x
    value  = float(result.fun)
    for _ in range(POLISH_RESTARTS):
        result = minimize(objective, point, method="Nelder-Mead", bounds=bounds, options=OPTIMIZER_OPTIONS)
        if value - float(result.fun) < POLISH_IMPROVEMENT:
            break
        point = result.x
        value = float(result.fun)
    return point, value


def multistart_minimum(objective, scan_lower, scan_upper, first_starts, bounds=None):
    '''
    Lowest objective over Nelder-Mead runs from given starts and from the lowest local minima of a grid scan.

    Parameters
    ----------

    objective           ::   function
                             1d array -> float

    scan_lower          ::   numpy.ndarray
                             1d array, lower edge of the scan

    scan_upper          ::   numpy.ndarray
                             1d array, upper edge of the scan

    first_starts        ::   list
                             1d arrays started from in any case (e.g. the v4 start)

    bounds              ::   list or None
                             (lower, upper) pairs for a bounded fit, or None


    Returns
    -------
    point               :   numpy.ndarray
                             1d array, best point

    value               :   float
                             objective there

    number_of_starts    :   int
                             starts tried
    '''
    # scan the objective on a regular grid over the scan box (SCAN_POINTS[d] points per axis)
    dimension       = len(scan_lower)
    points_per_axis = SCAN_POINTS[dimension]
    scan            = regular_points(scan_lower, scan_upper, points_per_axis)        # (n_scan, d)
    scan_values     = np.array([objective(point) for point in scan])                 # (n_scan,)

    # starts: the given ones, then the NUMBER_OF_STARTS lowest local minima of the scan; keep the lowest polished fit
    starts  = list(first_starts)
    starts += [scan[index] for index in lowest_local_minima(scan_values, dimension, points_per_axis,
                                                            NUMBER_OF_STARTS)]
    best_point = None
    best_value = np.inf
    for start in starts:
        point, value = polished_minimum(objective, start, bounds)
        if value < best_value:
            best_point = point
            best_value = value
    return best_point, best_value, len(starts)


#####################################################################
# 1a. Gaussian MAP
#####################################################################
def robust_restricted_box_map(form, observables, truth, whitener, prior_mean, prior_covariance, coefficient_order,
                              free_names, redshifts):
    '''
    Per-box MAP of the coefficients free_names under their fold prior N(mu_R, Sigma_RR) times the box's C_fit
    likelihood, the others at their conditional prior mean (as p_engine_cfit.restricted_box_map, same arguments and
    output), found by multistart: the v4 run from mu_R, and Nelder-Mead in whitened prior coordinates from the lowest
    minima of a scan over +-SCAN_HALF_WIDTH prior sigma.

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    observables         ::   dict
                             feature name -> array of shape (1, ...), the box's features

    truth               ::   numpy.ndarray
                             array of shape (1, 16), the box's S

    whitener            ::   PerBoxCovarianceWhitener
                             the box's held-out whitening

    prior_mean          ::   numpy.ndarray
                             1d array, fold prior mean mu (Stage-2 coordinates)

    prior_covariance    ::   numpy.ndarray
                             2d array, fold prior covariance Sigma

    coefficient_order   ::   list
                             coefficient names in Stage-2 order

    free_names          ::   list
                             names of the marginalized coefficients R; empty for none

    redshifts           ::   tuple
                             (0.0,)


    Returns
    -------
    map_prediction      :   numpy.ndarray
                             array of shape (1, 16), S predicted at the restricted MAP
    '''
    # c_R at the multistart MAP (Stage-2 coordinates)
    free_values = robust_gaussian_free_values(form, observables, truth, whitener, prior_mean, prior_covariance,
                                              coefficient_order, free_names, redshifts)["free_values"]

    # the full coefficient vector: c_R at the MAP, c_-R at its conditional prior mean given c_R; then native units
    # (10^x for log-spaced coefficients) and the prediction
    free_index  = [coefficient_order.index(name) for name in free_names]
    _, _, full_vector = EVIDENCE.conditional(prior_mean, prior_covariance, free_index)
    coefficients      = EVIDENCE.to_native(form, coefficient_order, full_vector(free_values))
    return form.predict(observables, redshifts, coefficients)


def robust_gaussian_free_values(form, observables, truth, whitener, prior_mean, prior_covariance, coefficient_order,
                                free_names, redshifts):
    '''
    The multistart Gaussian MAP of one box with its diagnostics (robust_restricted_box_map returns only the prediction).

    Parameters
    ----------

    form, observables, truth, whitener, prior_mean, prior_covariance, coefficient_order, free_names, redshifts
                        ::   as robust_restricted_box_map


    Returns
    -------
    fit                 :   dict
                             free_values (1d array, Stage-2 coordinates; mu_R for an empty R), objective (Q / 2 at the
                             fit), v4_objective (Q / 2 at the v4 fit), number_of_starts
    '''
    # fold prior on R: mu_R, Sigma_RR, and c_R -> full vector with c_-R at its conditional prior mean
    free_index = [coefficient_order.index(name) for name in free_names]
    free_mean, free_covariance, full_vector = EVIDENCE.conditional(prior_mean, prior_covariance, free_index)
    if len(free_index) == 0:
        # R = {}: nothing to fit, the zero-shot prediction at the fold mean
        return {"free_values": free_mean, "objective": 0.0, "v4_objective": 0.0, "number_of_starts": 0}

    prior_cholesky = np.linalg.cholesky(free_covariance)                 # c_R = mu_R + L u
    free_precision = np.linalg.inv(free_covariance)                      # Sigma_RR^-1
    whitened_truth = whitener.w(truth)                                   # (1, 16), computed once

    def residual_term(free_values):
        '''
        The likelihood part of the objective, r^T C^-1 r / 2, at c_R (the others at their conditional prior mean).

        Parameters
        ----------

        free_values     ::   numpy.ndarray
                             1d array c_R, Stage-2 coordinates


        Returns
        -------
        value           :   float or None
                             half the squared whitened residual; None where the prediction is undefined
        '''
        coefficients = EVIDENCE.to_native(form, coefficient_order, full_vector(free_values))
        try:
            prediction = form.predict(observables, redshifts, coefficients)
        except OverflowError:
            return None
        if not np.all(np.isfinite(prediction)):
            return None
        residual = whitened_truth - whitener.w(prediction)
        return 0.5 * float(np.sum(residual ** 2))

    def objective_in_c(free_values):                                    # the v4 objective, Stage-2 coordinates
        '''
        Q / 2 = r^T C^-1 r / 2 + (c_R - mu_R)^T Sigma_RR^-1 (c_R - mu_R) / 2 at c_R (Stage-2 coordinates); the negative
        log posterior up to a constant. FAILED_FIT_PENALTY where the prediction is undefined.
        '''
        residual = residual_term(free_values)
        if residual is None:
            return FAILED_FIT_PENALTY
        offset = free_values - free_mean
        return residual + 0.5 * float(offset @ free_precision @ offset)

    def objective_in_u(whitened_values):                                # the same objective, whitened coordinates
        '''
        The same Q / 2 at u, where c_R = mu_R + L u: the prior term becomes |u|^2 / 2. In u every direction has unit
        prior width, so the scan and the Nelder-Mead simplex are equally fine in every direction.
        '''
        residual = residual_term(free_mean + prior_cholesky @ whitened_values)
        if residual is None:
            return FAILED_FIT_PENALTY
        return residual + 0.5 * float(whitened_values @ whitened_values)

    #####################################################################
    # the v4 fit, unchanged
    #####################################################################
    v4_fit = minimize(objective_in_c, free_mean.copy(), method="Nelder-Mead", options=P_ENGINE_CFIT.MAP_OPTIONS)

    #####################################################################
    # multistart in u
    #####################################################################
    # starts in u: the prior mean (u = 0), the v4 fit mapped into u (u = L^-1 (c_R - mu_R)), and the lowest minima of
    # a scan over +-SCAN_HALF_WIDTH prior sigma
    dimension  = len(free_index)
    v4_start_u = np.linalg.solve(prior_cholesky, v4_fit.x - free_mean)
    scan_edge  = np.full(dimension, SCAN_HALF_WIDTH)
    best_u, best_value, number_of_starts = multistart_minimum(objective_in_u, -scan_edge, scan_edge,
                                                              [np.zeros(dimension), v4_start_u])

    # keep the v4 fit unless the multistart found a lower objective, so no fit is worse than in v4; the v4 fit
    # counts as one more start
    if float(v4_fit.fun) <= best_value:
        free_values = v4_fit.x
        best_value  = float(v4_fit.fun)
    else:
        free_values = free_mean + prior_cholesky @ best_u               # back to Stage-2 coordinates
    return {"free_values": free_values, "objective": best_value, "v4_objective": float(v4_fit.fun),
            "number_of_starts": number_of_starts + 1}


#####################################################################
# 1b. flat MAP
#####################################################################
def robust_flat_box_map(form, observables, truth, whitener, prior_mean, coefficient_order, free_names, redshifts,
                        bounds):
    '''
    S at the per-box MAP under the flat prior between bounds on the coefficients free_names, the others at mu_O (as
    flat_prior_map.flat_box_map, same arguments and outputs), found by multistart inside the bounds.

    Parameters
    ----------

    form, observables, truth, whitener, prior_mean, coefficient_order, redshifts
                        ::   as robust_restricted_box_map

    free_names          ::   list
                             names of the fitted coefficients; empty for none

    bounds              ::   tuple or None
                             (lower, upper) 1d arrays over free_names; None when free_names is empty


    Returns
    -------
    map_prediction      :   numpy.ndarray
                             array of shape (1, 16), S predicted at the bounded MAP

    at_bound            :   bool
                             whether any fitted coefficient ended at a bound of the flat prior
    '''
    # no fitted coefficient: the zero-shot prediction at the fold mean, which is never at a bound
    if len(free_names) == 0:
        zero_shot = form.predict(observables, redshifts, EVIDENCE.to_native(form, coefficient_order, prior_mean))
        return zero_shot, False

    # the multistart fit of c_R inside the bounds, then the prediction with the others at the fold mean mu_O (not at
    # their conditional mean: the flat prior has no correlations)
    fit = robust_flat_free_values(form, observables, truth, whitener, prior_mean, coefficient_order, free_names,
                                  redshifts, bounds)
    free_values = fit["free_values"]
    free_index  = [coefficient_order.index(name) for name in free_names]
    vector             = prior_mean.copy()                    # unmarginalized coefficients at the fold mean mu_O
    vector[free_index] = free_values
    map_prediction     = form.predict(observables, redshifts, EVIDENCE.to_native(form, coefficient_order, vector))

    # at a bound: within AT_BOUND_FRACTION of the bound width of either edge, for any fitted coefficient
    lower, upper = bounds
    tolerance    = FLAT_PRIOR_MAP.AT_BOUND_FRACTION * (upper - lower)
    at_bound     = bool(np.any((free_values - lower < tolerance) | (upper - free_values < tolerance)))
    return map_prediction, at_bound


def robust_flat_free_values(form, observables, truth, whitener, prior_mean, coefficient_order, free_names, redshifts,
                            bounds):
    '''
    The multistart flat-prior MAP of one box with its diagnostics: the v4 fit (flat_prior_map.best_free_values from the
    clipped mu_R) and Nelder-Mead inside the bounds from the lowest minima of a scan of the rectangle.

    Parameters
    ----------

    form, observables, truth, whitener, prior_mean, coefficient_order, free_names, redshifts, bounds
                        ::   as robust_flat_box_map (free_names non-empty)


    Returns
    -------
    fit                 :   dict
                             free_values (1d array, Stage-2 coordinates), objective (r^T C^-1 r / 2 at the fit),
                             v4_objective (the same at the v4 fit), number_of_starts
    '''
    free_index     = [coefficient_order.index(name) for name in free_names]
    whitened_truth = whitener.w(truth)
    lower, upper   = bounds

    def objective(free_values):
        '''
        r^T C^-1 r / 2 at c_R (Stage-2 coordinates), the other coefficients at the fold mean mu_O: the negative log
        likelihood up to a constant (the flat prior adds nothing inside the bounds). FAILED_FIT_PENALTY where the
        prediction is undefined.
        '''
        vector             = prior_mean.copy()
        vector[free_index] = free_values
        coefficients       = EVIDENCE.to_native(form, coefficient_order, vector)
        try:
            prediction = form.predict(observables, redshifts, coefficients)
        except OverflowError:
            return FAILED_FIT_PENALTY
        if not np.all(np.isfinite(prediction)):
            return FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)
        return 0.5 * float(np.sum(residual ** 2))

    # the v4 fit: one bounded Nelder-Mead from the clipped mu_R (the engine's own function, not replaced)
    v4_values, _ = ORIGINAL_FUNCTIONS["best_free_values"](form, observables, truth, whitener, prior_mean,
                                                          coefficient_order, free_names, redshifts, bounds)
    v4_value     = objective(v4_values)

    # multistart: bounded Nelder-Mead from the v4 fit and from the lowest minima of a scan of the whole rectangle (in
    # Stage-2 coordinates: the flat prior has no Gaussian width to whiten by); keep the v4 fit unless beaten
    bound_pairs = list(zip(lower, upper))
    best_values, best_value, number_of_starts = multistart_minimum(objective, lower, upper, [v4_values], bound_pairs)
    if v4_value <= best_value:
        best_values = v4_values
        best_value  = v4_value
    # clipped into the bounds, so the stored values always lie inside the flat prior
    return {"free_values": np.clip(best_values, lower, upper), "objective": best_value, "v4_objective": v4_value,
            "number_of_starts": number_of_starts + 1}


#####################################################################
# 2. converged per-box evidence
#####################################################################
def laplace_covariance(log_density, mode):
    '''
    Covariance of the Laplace approximation at a mode, from a central finite-difference Hessian of -log_density whose
    step shrinks for a narrow mode.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float

    mode                ::   numpy.ndarray
                             1d array, the mode


    Returns
    -------
    covariance          :   numpy.ndarray
                             2d array, inverse Hessian (a guarded inverse if the Hessian is not positive definite)

    positive_definite   :   bool
                             whether the Hessian is positive definite
    '''
    dimension = len(mode)

    def negative(point):
        '''-log_density at a point; an undefined point gets 1e300, a wall the derivative never steps into.'''
        value = log_density(point)
        return -value if np.isfinite(value) else 1e300

    # central finite differences of -log_density with the same step on every axis (u is whitened, so one step suits
    # all axes); at most 3 passes: if the mode's narrowest width is not more than 10 steps, the step is shrunk to a
    # tenth of that width and the Hessian is computed again
    step = HESSIAN_STEP
    for _ in range(3):
        hessian = np.zeros((dimension, dimension))
        for first in range(dimension):
            for second in range(first, dimension):
                shift_first          = np.zeros(dimension)
                shift_second         = np.zeros(dimension)
                shift_first[first]   = step
                shift_second[second] = step
                hessian[first, second] = (negative(mode + shift_first + shift_second)
                                          - negative(mode + shift_first - shift_second)
                                          - negative(mode - shift_first + shift_second)
                                          + negative(mode - shift_first - shift_second)) / (4.0 * step ** 2)
                hessian[second, first] = hessian[first, second]                 # symmetric
        # eigenvalues are inverse variances along the principal axes; the largest gives the narrowest width
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        positive_definite         = bool(np.all(eigenvalues > 0))
        narrowest_width           = 1.0 / np.sqrt(np.max(np.abs(eigenvalues))) if np.any(eigenvalues) else 1.0
        if narrowest_width > 10.0 * step:
            break
        step = narrowest_width / 10.0                                   # the mode is narrow: a smaller step

    # inverse of the Hessian through its eigen-decomposition, V diag(1 / lambda) V^T, with every non-positive
    # eigenvalue replaced by 1 (unit width, i.e. one prior sigma in u) so the covariance stays positive definite
    guarded    = np.where(eigenvalues > 0, eigenvalues, 1.0)            # a non-positive direction gets unit width
    covariance = eigenvectors @ np.diag(1.0 / guarded) @ eigenvectors.T
    return covariance, positive_definite


def posterior_modes(log_density, scan_points, scan_values, dimension, points_per_axis):
    '''
    The modes of a box's integrand: Nelder-Mead on -log_density from the prior mean and from the highest local maxima
    of the scan, merged when they are closer than MERGE_DISTANCE Laplace sigma, kept when within MODE_KEEP_WINDOW nats
    of the highest.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float (log integrand in whitened prior coordinates)

    scan_points         ::   numpy.ndarray
                             array of shape (n_scan, d), scan points in u

    scan_values         ::   numpy.ndarray
                             1d array, log_density at the scan points

    dimension           ::   int
                             |R|

    points_per_axis     ::   int
                             scan points per axis


    Returns
    -------
    modes               :   list
                             dicts with mode (1d array), value (log density), covariance (Laplace, 2d array),
                             positive_definite (bool); highest first
    '''
    def negative(point):
        '''-log_density at a point, FAILED_FIT_PENALTY where it is undefined (the minimizer's objective).'''
        value = log_density(point)
        return -value if np.isfinite(value) else FAILED_FIT_PENALTY

    # starts: the prior mean (u = 0) and the NUMBER_OF_STARTS highest local maxima of the scan that lie within
    # MODE_SEARCH_WINDOW nats of the scan's best value
    best_scan = float(np.max(scan_values))
    starts    = [np.zeros(dimension)]
    for index in PER_BOX_EVIDENCE.scan_local_maxima(scan_values, dimension, points_per_axis)[:NUMBER_OF_STARTS]:
        if scan_values[index] >= best_scan - MODE_SEARCH_WINDOW:
            starts.append(scan_points[index])

    # polish every start into a local maximum (Nelder-Mead on -log_density), highest first
    candidates = []
    for start in starts:
        point, negative_value = polished_minimum(negative, start)
        candidates.append((point, -negative_value))                   # (mode in u, log density there)
    candidates.sort(key=lambda candidate: -candidate[1])

    # keep the candidates within MODE_KEEP_WINDOW nats of the highest; a candidate within MERGE_DISTANCE Laplace sigma
    # (Mahalanobis distance with a kept mode's Laplace covariance) of a kept mode is the same mode
    modes = []
    for point, value in candidates:
        if value < candidates[0][1] - MODE_KEEP_WINDOW:
            break
        is_new = True
        for kept in modes:
            offset    = point - kept["mode"]
            precision = np.linalg.inv(kept["covariance"])
            if float(offset @ precision @ offset) < MERGE_DISTANCE ** 2:
                is_new = False
                break
        if is_new:
            covariance, positive_definite = laplace_covariance(log_density, point)
            modes.append({"mode": point, "value": value, "covariance": covariance,
                          "positive_definite": positive_definite})
    return modes


def mode_window(mode):
    '''
    The grid window of one mode: t-coordinates u = centre + A t, A the Cholesky factor of the Laplace covariance, over
    +-WINDOW_HALF_WIDTH on every t axis.

    Parameters
    ----------

    mode                ::   dict
                             a mode of posterior_modes


    Returns
    -------
    window              :   dict
                             centre (1d array), axes (2d array A), lower and upper (1d arrays in t)
    '''
    # +-WINDOW_HALF_WIDTH Laplace sigma along the Cholesky axes of the mode: for a Gaussian mode, everything outside
    # is below exp(-WINDOW_HALF_WIDTH^2 / 2) of the peak
    dimension = len(mode["mode"])
    window = {"centre": mode["mode"].copy(), "axes": np.linalg.cholesky(mode["covariance"]),
              "lower": np.full(dimension, -WINDOW_HALF_WIDTH), "upper": np.full(dimension, WINDOW_HALF_WIDTH)}
    return window


def window_coordinates(window, points):
    '''
    t-coordinates of points in u.

    Parameters
    ----------

    window              ::   dict
                             a window of mode_window

    points              ::   numpy.ndarray
                             array of shape (n, d) in u


    Returns
    -------
    t_points            :   numpy.ndarray
                             array of shape (n, d)
    '''
    # invert u = centre + A t for every point at once: t = A^-1 (u - centre), points along the rows
    return np.linalg.solve(window["axes"], (points - window["centre"]).T).T


def window_corners(window):
    '''
    The 2^d corners of a window, in u.

    Parameters
    ----------

    window              ::   dict
                             a window of mode_window


    Returns
    -------
    corners             :   numpy.ndarray
                             array of shape (2^d, d)
    '''
    # a grid of 2 points per axis is the set of corners; map them from t to u
    dimension = len(window["centre"])
    t_corners = regular_points(window["lower"], window["upper"], 2)                 # (2^d, d)
    corners   = window["centre"][None, :] + t_corners @ window["axes"].T
    assert t_corners.shape == (2 ** dimension, dimension)
    return corners


def extend_window(window, points):
    '''
    Widen a window in t so that it holds the given points (in u).

    Parameters
    ----------

    window              ::   dict
                             a window of mode_window (changed in place)

    points              ::   numpy.ndarray
                             array of shape (n, d) in u
    '''
    # the window is a box in t: widen each t-range to include the points' t-coordinates
    t_points = window_coordinates(window, points)
    window["lower"] = np.minimum(window["lower"], t_points.min(axis=0))
    window["upper"] = np.maximum(window["upper"], t_points.max(axis=0))


def bounding_boxes_overlap(first_window, second_window):
    '''
    Whether the axis-aligned bounding boxes (in u) of two windows overlap: then the windows are merged, so that no
    region is counted twice.

    Parameters
    ----------

    first_window, second_window     ::   dict
                                         windows of mode_window


    Returns
    -------
    overlap             :   bool
    '''
    # two axis-aligned boxes are separated if, on some axis, one ends before the other begins
    first_corners  = window_corners(first_window)
    second_corners = window_corners(second_window)
    separated = (np.any(first_corners.max(axis=0) < second_corners.min(axis=0))
                 or np.any(second_corners.max(axis=0) < first_corners.min(axis=0)))
    return not separated


def integration_windows(modes, scan_points, scan_values, scan_step):
    '''
    Windows that hold every mode and every high scan point, without overlap: one window per mode; a scan point within
    UNCOVERED_WINDOW nats of the best that no window holds widens the window of the nearest mode; overlapping windows
    are merged into the frame of the broader one (the larger |det A|), so that the merged window stays short in t and
    the step halving resolves the narrower mode.

    Parameters
    ----------

    modes               ::   list
                             output of posterior_modes

    scan_points         ::   numpy.ndarray
                             array of shape (n_scan, d) in u

    scan_values         ::   numpy.ndarray
                             1d array, log density at the scan points

    scan_step           ::   float
                             scan step in u (margin added around an uncovered scan point)


    Returns
    -------
    windows             :   list
                             windows of mode_window

    number_uncovered    :   int
                             high scan points that no mode window held at first
    '''
    windows = [mode_window(mode) for mode in modes]

    # every scan point within UNCOVERED_WINDOW nats of the best value must lie in some window; one that does not
    # widens the window whose centre is nearest (Euclidean distance in u) to hold it, plus one scan step around it
    best_value       = max(modes[0]["value"], float(np.max(scan_values)))
    high_points      = scan_points[scan_values >= best_value - UNCOVERED_WINDOW]
    number_uncovered = 0
    for point in high_points:
        inside = False
        for window in windows:
            t_point = window_coordinates(window, point[None, :])[0]
            if np.all(t_point >= window["lower"]) and np.all(t_point <= window["upper"]):
                inside = True
                break
        if not inside:
            number_uncovered += 1
            distances = [np.linalg.norm(point - window["centre"]) for window in windows]
            nearest   = windows[int(np.argmin(distances))]
            margin    = scan_step * np.eye(len(point))                   # +-1 scan step along each u axis
            extend_window(nearest, np.vstack([point[None, :] + margin, point[None, :] - margin]))

    # merge overlapping windows, one pair at a time, until no two overlap (each merge restarts the search)
    merged = True
    while merged and len(windows) > 1:
        merged = False
        for first in range(len(windows)):
            for second in range(first + 1, len(windows)):
                if bounding_boxes_overlap(windows[first], windows[second]):
                    broader, narrower = sorted((windows[first], windows[second]),
                                               key=lambda window: -abs(np.linalg.det(window["axes"])))
                    extend_window(broader, window_corners(narrower))     # the broader frame: short t-ranges;
                    windows = [window for window in windows if window is not narrower]   # halving resolves the
                    merged = True                                        # narrow mode
                    break
            if merged:
                break
    return windows, number_uncovered


def trapezoid_log_integral(log_density, window, points_per_axis, cached_values):
    '''
    log of the integral of exp(log_density) over a window by the trapezoid rule, reusing the values of the grid with
    half as many intervals.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float

    window              ::   dict
                             a window of mode_window

    points_per_axis     ::   int
                             grid points per axis (odd)

    cached_values       ::   numpy.ndarray or None
                             values on the grid of (points_per_axis + 1) / 2 points per axis, or None


    Returns
    -------
    log_integral        :   float
                             log of the integral (nats)

    edge_fraction       :   float
                             share of the integral on the outermost grid points

    values              :   numpy.ndarray
                             array of shape (points_per_axis,) * d, log_density on the grid
    '''
    #####################################################################
    # the grid in t (regular) and in u (u = centre + A t)
    #####################################################################
    dimension = len(window["centre"])
    shape     = (points_per_axis,) * dimension
    t_points  = regular_points(window["lower"], window["upper"], points_per_axis)          # (n, d)
    u_points  = window["centre"][None, :] + t_points @ window["axes"].T                  # (n, d)

    #####################################################################
    # log_density on the grid: with p = 2q - 1 points per axis, every second point (0, 2, 4, ...) is a point of the
    # previous grid of q points, so only the new points are evaluated; nan marks a point still to evaluate
    #####################################################################
    values = np.full(shape, np.nan)
    if cached_values is not None:
        values[(slice(None, None, 2),) * dimension] = cached_values                     # the coarser grid's points
    flat_values = values.ravel()
    for index in np.flatnonzero(np.isnan(flat_values)):
        value              = log_density(u_points[index])
        flat_values[index] = value if np.isfinite(value) else -np.inf
    values = flat_values.reshape(shape)

    #####################################################################
    # trapezoid weights: 1/2 at the two ends of each axis, 1 inside; the d-dimensional weight is their product, so its
    # log is the sum of the per-axis logs (broadcast along each axis in turn)
    #####################################################################
    axis_weights = np.ones(points_per_axis)
    axis_weights[[0, -1]] = 0.5
    log_weights  = np.zeros(shape)
    for axis in range(dimension):
        weight_shape       = [1] * dimension
        weight_shape[axis] = points_per_axis
        log_weights        = log_weights + np.log(axis_weights).reshape(weight_shape)

    #####################################################################
    # integral = |det A| * prod(steps in t) * sum of weight * exp(value), summed in log space (log-sum-exp)
    #####################################################################
    steps        = (window["upper"] - window["lower"]) / (points_per_axis - 1)           # (d,) in t
    log_jacobian = float(np.sum(np.log(steps)) + np.log(abs(np.linalg.det(window["axes"]))))
    terms        = (log_weights + values).ravel()
    log_integral = float(logsumexp(terms) + log_jacobian)

    # share of the integral on the outermost grid points (any t on a window edge); 1 if the integrand is zero
    # everywhere, so that such a window is widened
    on_edge       = np.any((t_points <= window["lower"] + 1e-12) | (t_points >= window["upper"] - 1e-12), axis=1)
    edge_fraction = float(np.exp(logsumexp(terms[on_edge]) - logsumexp(terms))) if np.any(np.isfinite(terms)) else 1.0
    return log_integral, edge_fraction, values


def converged_window_integral(log_density, window):
    '''
    The integral over one window: trapezoid rule with the step halved until the log integral changes by less than
    GRID_TOLERANCE (or the grid reaches MAX_GRID_POINTS), the window widened when its edge holds more than EDGE_LIMIT.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float

    window              ::   dict
                             a window of mode_window (widened in place when needed)


    Returns
    -------
    result              :   dict
                             log_integral, conv_delta (last change, nats), converged, edge_fraction, grid_points
    '''
    dimension = len(window["centre"])
    # each pass integrates the window to convergence; a pass that leaves more than EDGE_LIMIT of the integral on the
    # window edge widens the window by 50% on each side and starts again (at most MAX_EXPANSIONS widenings)
    for _ in range(MAX_EXPANSIONS + 1):
        # first grid: step INITIAL_STEP in t (Laplace sigma) along the widest axis, at most the cap's points per axis
        widest_extent   = float(np.max(window["upper"] - window["lower"]))
        points_per_axis = int(np.ceil(widest_extent / INITIAL_STEP)) + 1
        largest_axis    = int(np.floor(MAX_GRID_POINTS[dimension] ** (1.0 / dimension)))
        points_per_axis = min(points_per_axis, largest_axis)                             # a very long window: capped
        points_per_axis = points_per_axis - (points_per_axis + 1) % 2                    # odd, for nested halving
        log_integral, edge_fraction, values = trapezoid_log_integral(log_density, window, points_per_axis, None)

        # halve the step (p -> 2p - 1 points per axis, reusing the old values) until the log integral changes by less
        # than GRID_TOLERANCE nats or the next grid would pass MAX_GRID_POINTS; conv_delta stays inf if never halved
        # (a window that starts at the cap is never halved and its estimate is kept with converged = False;
        # converged_evidence.fixed_window_integral starts such a window coarser)
        conv_delta = np.inf
        converged  = False
        while (2 * points_per_axis - 1) ** dimension <= MAX_GRID_POINTS[dimension]:
            points_per_axis = 2 * points_per_axis - 1
            finer_integral, edge_fraction, values = trapezoid_log_integral(log_density, window, points_per_axis,
                                                                           values)
            conv_delta   = abs(finer_integral - log_integral)
            log_integral = finer_integral
            if conv_delta < GRID_TOLERANCE:
                converged = True
                break

        if edge_fraction <= EDGE_LIMIT:
            break
        half_extent     = 0.5 * (window["upper"] - window["lower"])
        window["lower"] = window["lower"] - half_extent                                 # widen by 50% on each side
        window["upper"] = window["upper"] + half_extent
    return {"log_integral": log_integral, "conv_delta": float(conv_delta), "converged": converged,
            "edge_fraction": edge_fraction, "grid_points": points_per_axis ** dimension}


def converged_box_log_evidence(form, fold, single, marginalized, check_convergence):
    '''
    log Z_b(R) of one box (replaces per_box_evidence.robust_box_log_evidence, same arguments, same result keys plus
    diagnostics). In whitened prior coordinates u (c_R = mu_R + L u):
      1. scan the integrand over +-SCAN_HALF_WIDTH prior sigma (the v4 scan);
      2. find its modes (posterior_modes);
      3. Gauss-Hermite at the mode if there is one mode, its Hessian is positive definite, the outer-node weight is
         below TAIL_LIMIT, +4 nodes agree within GH_TOLERANCE and every high scan point lies in the mode's window;
      4. otherwise the converged trapezoid rule over non-overlapping windows around the modes.

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    fold                ::   core.engine.evidence.FoldFit
                             fold whose held-out suite holds the box

    single              ::   core.engine.evidence.SuiteBlock
                             one-box block (per_box_evidence.one_box_block)

    marginalized        ::   tuple
                             names of R (non-empty, at most 2)

    check_convergence   ::   bool
                             unused: every box is checked


    Returns
    -------
    result              :   dict
                             logZ, route ("quadrature" or "dense_grid"), tail_mass, conv_delta (the last change of
                             the accepted estimate, nats), hessian_pd, edge_fraction, gauss_hermite, far_mode_gap,
                             number_of_modes, number_uncovered, converged, grid_points
    '''
    dimension = len(marginalized)
    assert dimension in MAX_GRID_POINTS, f"|R| = {dimension}: the grid route covers |R| <= 2 (the v4 ladder cap)"

    # the engine's integrand of this box in c_R: log N(c_R | mu_R, Sigma_RR) + log L_b(c_R, c_-R(c_R))
    log_integrand, free_mean, free_covariance = PER_BOX_EVIDENCE.box_log_integrand(form, fold, single, marginalized)

    # change of variables c_R = mu_R + L u: dc_R = |det L| du, log |det L| = sum of log diag(L) (Cholesky factor)
    prior_cholesky = np.linalg.cholesky(free_covariance)
    log_jacobian   = float(np.sum(np.log(np.diag(prior_cholesky))))

    def log_density(whitened_values):                    # the integrand in u: int exp(log_density) du = Z_b
        '''
        log integrand of the box at u (1d array of length |R|), Jacobian included; -inf where undefined.
        '''
        return log_integrand(free_mean + prior_cholesky @ whitened_values) + log_jacobian

    #####################################################################
    # 1-2. scan and modes
    #####################################################################
    # the v4 scan: 41 points (|R| = 1) or 21 x 21 points (|R| = 2) over +-8 prior sigma in u
    points_per_axis = PER_BOX_EVIDENCE.SCAN_POINTS[dimension]
    scan_edge       = np.full(dimension, PER_BOX_EVIDENCE.SCAN_HALF_WIDTH)
    scan_points     = regular_points(-scan_edge, scan_edge, points_per_axis)                 # (n_scan, d)
    scan_values     = np.array([log_density(point) for point in scan_points])                # (n_scan,), nats
    scan_values     = np.where(np.isfinite(scan_values), scan_values, -np.inf)               # undefined -> zero density
    scan_step       = 2.0 * PER_BOX_EVIDENCE.SCAN_HALF_WIDTH / (points_per_axis - 1)         # prior sigma

    # polished modes (highest first, each with its Laplace covariance), and the non-overlapping windows around them
    modes           = posterior_modes(log_density, scan_points, scan_values, dimension, points_per_axis)
    windows, number_uncovered = integration_windows(modes, scan_points, scan_values, scan_step)

    #####################################################################
    # 3. Gauss-Hermite at a single, Gaussian-looking mode
    #####################################################################
    # Gauss-Hermite on N(mode, Laplace covariance) with the engine's nodes (17 per axis for |R| = 1, 2) and with 4
    # more: their difference measures convergence; tail_mass is the share of the estimate on the outermost nodes
    best_mode       = modes[0]
    number_of_nodes = EVIDENCE.QUAD_NODES[dimension]
    gh_log_z, tail_mass   = EVIDENCE.gh_integrate(log_density, best_mode["mode"], best_mode["covariance"],
                                                  number_of_nodes)
    gh_more_nodes, _      = EVIDENCE.gh_integrate(log_density, best_mode["mode"], best_mode["covariance"],
                                                  number_of_nodes + 4)
    gh_delta              = abs(gh_more_nodes - gh_log_z)
    result = {"logZ": gh_log_z, "route": "quadrature", "tail_mass": tail_mass, "conv_delta": gh_delta,
              "hessian_pd": best_mode["positive_definite"], "edge_fraction": None, "gauss_hermite": gh_log_z,
              "far_mode_gap": (best_mode["value"] - modes[1]["value"]) if len(modes) > 1 else None,
              "number_of_modes": len(modes), "number_uncovered": number_uncovered, "converged": True,
              "grid_points": 0}
    # accept Gauss-Hermite only if every check passes
    gaussian_enough = (len(modes) == 1 and best_mode["positive_definite"] and tail_mass <= TAIL_LIMIT
                       and gh_delta < GH_TOLERANCE and number_uncovered == 0)
    if gaussian_enough:
        return result

    #####################################################################
    # 4. converged trapezoid rule over the windows
    #####################################################################
    # the windows do not overlap, so Z_b is the sum of the window integrals (a log-sum-exp of their logs); the box
    # counts as converged only if every window converged
    window_results = [converged_window_integral(log_density, window) for window in windows]
    result.update({"logZ": float(logsumexp([window["log_integral"] for window in window_results])),
                   "route": "dense_grid",
                   "conv_delta": max(window["conv_delta"] for window in window_results),
                   "edge_fraction": max(window["edge_fraction"] for window in window_results),
                   "converged": all(window["converged"] for window in window_results),
                   "grid_points": int(sum(window["grid_points"] for window in window_results))})
    return result


#####################################################################
# Installation
#####################################################################
def install(v4_engine):
    '''
    Replace the v4 Gaussian MAP, flat MAP and per-box evidence by the versions above. Call it after importing
    v4_engine and before any worker pool forks.

    Parameters
    ----------

    v4_engine           ::   module
                             the imported agentic_loop/v4_engine.py
    '''
    global P_ENGINE_CFIT, FLAT_PRIOR_MAP, PER_BOX_EVIDENCE, EVIDENCE
    # the engine modules, as the v4 engine imported them (the functions above reach them through these globals)
    P_ENGINE_CFIT    = v4_engine.p_engine_cfit
    FLAT_PRIOR_MAP   = v4_engine.flat_prior_map
    PER_BOX_EVIDENCE = v4_engine.per_box_evidence
    EVIDENCE         = v4_engine.evidence

    # keep the engine's functions (best_free_values is called by robust_flat_free_values); on a second call this is
    # skipped, so the stored originals are never overwritten by the replacements
    if ORIGINAL_FUNCTIONS:
        return                                                   # installed already
    ORIGINAL_FUNCTIONS["restricted_box_map"]       = P_ENGINE_CFIT.restricted_box_map
    ORIGINAL_FUNCTIONS["flat_box_map"]             = FLAT_PRIOR_MAP.flat_box_map
    ORIGINAL_FUNCTIONS["best_free_values"]         = FLAT_PRIOR_MAP.best_free_values
    ORIGINAL_FUNCTIONS["robust_box_log_evidence"]  = PER_BOX_EVIDENCE.robust_box_log_evidence

    # the replacements: callers look these functions up through the module attribute at call time, so the new
    # versions are used everywhere from now on (in forked workers too, if installed before the fork)
    P_ENGINE_CFIT.restricted_box_map          = robust_restricted_box_map
    FLAT_PRIOR_MAP.flat_box_map               = robust_flat_box_map
    PER_BOX_EVIDENCE.robust_box_log_evidence  = converged_box_log_evidence
    assert P_ENGINE_CFIT.FAILED_FIT_PENALTY == FAILED_FIT_PENALTY


def check_installed(v4_engine):
    '''
    Assert that install() replaced the three functions (for the analysis to record before it starts).

    Parameters
    ----------

    v4_engine           ::   module
                             the imported v4_engine
    '''
    assert v4_engine.p_engine_cfit.restricted_box_map is robust_restricted_box_map, "Gaussian MAP not replaced"
    assert v4_engine.flat_prior_map.flat_box_map is robust_flat_box_map, "flat MAP not replaced"
    assert v4_engine.per_box_evidence.robust_box_log_evidence is converged_box_log_evidence, "evidence not replaced"
