"""Per-box MAP with a flat prior on the marginalized coefficients.

The coefficients in free_names are fitted to the box under its held-out whitening with a uniform prior between bounds
set by the other simulations: per fold, R is fitted the same way (no bounds) to every complete box of the three
training suites, and the bounds are the 1st and 99th percentiles of those per-box fits, coefficient by coefficient,
in Stage-2 coordinates (mu_R +- 3 sqrt(diag Sigma_RR) put 49-99% of the boxes at a bound, because
Sigma is the spread of only three suite-level fits). Every other coefficient is fixed at the fold mean mu_O (not the
conditional mean of the Gaussian MAP). With no free coefficient this is the zero-shot prediction.
Nelder-Mead from mu_R, with the engine's tolerances.

Notation: R is the set of per-box coefficients (free_names), O the other coefficients of the equation, and (mu, Sigma)
the fold prior from Stage 2. "Stage-2 coordinates" are the coordinates in which mu and Sigma are defined: linear
coefficients as they are, and coefficients on a log-spaced grid as log10 of their value (core/engine/forms.py,
to_coord / from_coord); evidence.to_native converts back.

Where this sits: this is the flat-prior appendix variant of the per-box fits. agentic_loop/flat_per_box.py (bounds and
scores for all equations, in parallel) and agentic_loop/box_predictions.py (flat_box_map) import it through
agentic_loop/v4_engine.py, which installs the engine (C_fit with V_bcemu) first.
Input and output: none on disk; the functions take engine objects and return arrays.
"""
import numpy as np
from scipy.optimize import minimize

import p_engine_cfit
import core.engine.evidence as evidence

#####################################################################
# Settings
#####################################################################
BOUND_PERCENTILES = (1.0, 99.0)        # per-coefficient percentiles of the training-box fits that bound the prior
AT_BOUND_FRACTION = 1e-3               # a coefficient within this fraction of the bound width of a bound is at it


def best_free_values(form, observables, truth, whitener, prior_mean, coefficient_order, free_names, redshifts,
                     bounds=None):
    '''
    Maximum-likelihood values of the coefficients free_names for one box, the others fixed at the fold mean.
    Inside the bounds the flat prior is constant, so this is also the MAP under the flat prior. The objective is
    0.5 chi^2 = 0.5 |w(truth) - w(prediction)|^2, with w the box's whitening by its C_fit^(-j).

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    observables         ::   dict
                             feature name -> array of shape (1, ...), the box's features

    truth               ::   numpy.ndarray
                             array of shape (1, 16), the box's S

    whitener            ::   PerBoxCovarianceWhitener
                             the box's whitening

    prior_mean          ::   numpy.ndarray
                             1d array, fold mean mu (Stage-2 coordinates)

    coefficient_order   ::   list
                             coefficient names in Stage-2 order

    free_names          ::   list
                             names of the fitted coefficients (at least one)

    redshifts           ::   tuple
                             (0.0,)

    bounds              ::   tuple or None
                             (lower, upper) 1d arrays over free_names, or None for no bounds


    Returns
    -------
    free_values         :   numpy.ndarray
                             1d array over free_names, Stage-2 coordinates

    coefficients        :   dict
                             native coefficients of the whole form at the fit
    '''
    free_index     = [coefficient_order.index(name) for name in free_names]   # positions of R in the Stage-2 vector
    whitened_truth = whitener.w(truth)                                       # (1, 16), computed once

    def full_vector(free_values):
        '''
        The whole coefficient vector: mu with the entries of free_names replaced.

        Parameters
        ----------

        free_values         ::   numpy.ndarray
                                 1d array over free_names, Stage-2 coordinates


        Returns
        -------
        vector              :   numpy.ndarray
                                 1d array over coefficient_order, Stage-2 coordinates
        '''
        vector             = prior_mean.copy()          # unmarginalized coefficients at the fold mean mu_O
        vector[free_index] = free_values
        return vector

    def negative_log_likelihood(free_values):
        '''
        Half the whitened chi^2 of the box (the Gaussian negative log-likelihood without its constant).

        Parameters
        ----------

        free_values         ::   numpy.ndarray
                                 1d array over free_names, Stage-2 coordinates


        Returns
        -------
        value               :   float
                                 0.5 chi^2, or FAILED_FIT_PENALTY when the prediction overflows or is not finite
        '''
        coefficients = evidence.to_native(form, coefficient_order, full_vector(free_values))
        try:
            prediction = form.predict(observables, redshifts, coefficients)
        except OverflowError:                                # an unbounded fit ran to 10^u beyond float range
            return p_engine_cfit.FAILED_FIT_PENALTY
        if not np.all(np.isfinite(prediction)):
            return p_engine_cfit.FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)   # whitened residual, unit covariance under the model
        return 0.5 * float(np.sum(residual ** 2))

    # Nelder-Mead from mu_R (moved inside the box if mu_R lies outside it); scipy's Nelder-Mead accepts bounds
    bound_pairs  = None if bounds is None else list(zip(bounds[0], bounds[1]))   # [(lower_i, upper_i), ...]
    start        = prior_mean[free_index].copy()
    if bounds is not None:
        start = np.clip(start, bounds[0], bounds[1])
    best         = minimize(negative_log_likelihood, start, method="Nelder-Mead", bounds=bound_pairs,
                            options=p_engine_cfit.MAP_OPTIONS)
    coefficients = evidence.to_native(form, coefficient_order, full_vector(best.x))
    return best.x, coefficients


def training_box_bounds(form, fold, blocks, free_names, redshifts):
    '''
    Flat-prior bounds for one fold: percentiles of the per-box fits of free_names over every complete box of the
    fold's training suites (each box under its own suite's held-out whitening, the others at this fold's mu_O).
    Only training suites enter, so the bounds never use the held-out suite.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form

    fold            ::   core.engine.evidence.FoldFit
                         fold fit (its training suites and mu)

    blocks          ::   dict
                         suite -> SuiteBlock

    free_names      ::   list
                         names of the fitted coefficients (at least one)

    redshifts       ::   tuple
                         (0.0,)


    Returns
    -------
    lower, upper    :   numpy.ndarray
                         1d arrays over free_names, Stage-2 coordinates
    '''
    # one unbounded fit per complete training box
    training_fits = []
    for suite in fold.training:
        block = blocks[suite]
        for box in np.where(p_engine_cfit.complete_boxes(block))[0]:
            observables = {name: values[[box]] for name, values in block.obs.items()}   # [[box]] keeps a length-1 axis
            free_values, _ = best_free_values(form, observables, block.y[[box]], block.final_whitener.for_box(box),
                                              fold.s2.mu, fold.coeff_order, free_names, redshifts)
            training_fits.append(free_values)
    training_fits = np.array(training_fits)                        # (training boxes, len(free_names))

    # 1st and 99th percentiles, coefficient by coefficient
    lower = np.percentile(training_fits, BOUND_PERCENTILES[0], axis=0)
    upper = np.percentile(training_fits, BOUND_PERCENTILES[1], axis=0)
    return lower, upper


def flat_box_map(form, observables, truth, whitener, prior_mean, coefficient_order, free_names, redshifts, bounds):
    '''
    S at the per-box MAP under the flat prior between bounds on the coefficients free_names, the others at mu_O.

    Parameters
    ----------

    form, observables, truth, whitener, prior_mean, coefficient_order, redshifts  ::   as best_free_values

    free_names          ::   list
                             names of the fitted coefficients; empty for none

    bounds              ::   tuple or None
                             (lower, upper) from training_box_bounds; None when free_names is empty


    Returns
    -------
    map_prediction      :   numpy.ndarray
                             array of shape (1, 16), S predicted at the bounded MAP

    at_bound            :   bool
                             whether any fitted coefficient ended at a bound of the flat prior
    '''
    # no free coefficient: every coefficient at the fold mean mu, the zero-shot prediction
    if len(free_names) == 0:
        zero_shot = form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, prior_mean))
        return zero_shot, False

    free_values, coefficients = best_free_values(form, observables, truth, whitener, prior_mean, coefficient_order,
                                                 free_names, redshifts, bounds)
    map_prediction = form.predict(observables, redshifts, coefficients)

    # flag fits that ended within AT_BOUND_FRACTION of the bound width from either bound
    lower, upper = bounds
    tolerance    = AT_BOUND_FRACTION * (upper - lower)
    at_bound     = bool(np.any((free_values - lower < tolerance) | (upper - free_values < tolerance)))
    return map_prediction, at_bound
