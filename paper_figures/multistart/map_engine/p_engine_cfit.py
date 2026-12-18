"""cfit_engine/p_engine_cfit.py with the multistart per-box MAP (MAP_SEARCH; used by paper_figures/multistart/):
the PRX formalism's C_fit everywhere,
C_fit = C_fv + C_disc + C_obs with C_disc = 0 and C_obs = the LSST Y10 survey covariance C_survey
(ctol/survey_covariance.py, ctol/out/c_survey.npz; 100% prior on each band amplitude).

Difference from cfit_engine/p_engine_cfit.py: restricted_box_map (the per-box MAP of the held-out losses and figures)
now calls restricted_box_map_point, which runs multistart_map.gaussian_map (a global search over the coefficients R)
unless the environment variable PK_MAP_SEARCH is "single". Everything else is the same code.

Covariances in the paper's runs: paper_figures/multistart/local_engine.py imports this module through
vsurvey/vsurvey_engine.py, which wraps build_blocks once more and overwrites internal_covariance, final_whitener and
cfv with C_fit,s = C_fv,s / h + V and C_fit^(-j) = C_fv^(-j) / h + V (V = V_bcemu_flat, the same for every box), so
the per-box diag(1 + S_b) C_survey diag(1 + S_b) term below is replaced there. The functions here only read those
three block attributes, so they work unchanged with either covariance.

held-out covariance C_fit^(-j). Two forms of it:

  Stage 1 (each training suite s, hence the Stage-2 prior N(mu, Sigma) of every fold), unchanged from ctol:
      C_fit,s = C_fv,s / h + diag(1 + S_bar_s) C_survey diag(1 + S_bar_s)
      C_fv,s = the engine's C_fv of suite s (CV covariance of S at CAMELS volume, shrunk 10% to its diagonal),
      h = Hartlap factor 9/26; S_bar_s = mean S of suite s's boxes (Stage 1 takes one covariance per suite).

  held-out suite j (log Z_pred -> log Z_cross, the ladder and the ranking; chi^2; L_zero; L_map; residual tables),
  exact for every box b of suite j:
      C_fit,b^(-j) = C_fv^(-j) / h + diag(1 + S_b) C_survey diag(1 + S_b)
      C_fv^(-j) = mean of C_fv,s over the three training suites s != j, so the held-out suite's own cosmic variance is
      never used ("C_fit^(-j) is built without S_j", PRX eq. 15). C_survey is a covariance of P / P_hydro - 1 and
      P / P_hydro,b - 1 = (S_model - S_b) / (1 + S_b), so diag(1 + S_b) C_survey diag(1 + S_b) is its exact
      S-space form; the S-space likelihood below is therefore exactly the P-space likelihood.

What is replaced in memory (nothing in core/, loop/, pspace/, base_engine/ or ctol/ is edited):
  score_forms.build_blocks             blocks carry C_fit,s (block.internal_covariance) and the per-box C_fit,b^(-j)
                                       whitening (block.final_whitener); block.cfv = suite-mean C_fit^(-j), for
                                       anything else
  evidence.fit_training                Stage 1 runs on copies of the training blocks with cfv = C_fit,s
  evidence.make_loglik                 held-out likelihood with the per-box C_fit,b^(-j)
  chi2._suite                          per-box MAP and chi^2 with the per-box C_fit,b^(-j)
  scoring.L_metric                     L_zero = mean over boxes of the whitened residual squared
  scoring.map_diagnostic_widened_prior L_map, the same at the per-box MAP
and everything else as base_engine (p_engine/patch.py): C_disc = 0, one Stage-1 fit, MAP prior x1.0, G0_U status.

Regression switch: PK_CFIT_DROP_FV=1 sets C_fv^(-j) to zero in the held-out step, which must reproduce the ctol
(C_survey) engine; it is for checks_cfit.py only (not part of this release) and is never set in the loop.

Coordinates and units: coefficient vectors are in Stage-2 coordinates (log10 for log-spaced coefficients,
core/engine/forms.py) and evidence.to_native converts them to native units; S is dimensionless at the 16 CAMELS k bins
at z = 0; losses and chi^2 are sums of squared whitened residuals; log-likelihoods are in nats.

Importing this module installs the engine (apply() runs at the bottom), so it must be imported before loop.evaluate.
It needs the repository root, base_engine and this folder on sys.path (local_engine.py puts them there).
"""
import dataclasses
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

import pspace.LP as p_space_loss
import core.common.config as config
import core.engine.chi2 as chi2
import core.engine.evidence as evidence
import core.engine.scoring as scoring
import core.run.score_forms as score_forms
from p_engine import patch as pspace_run_patch
import multistart_map

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT          = Path(__file__).resolve().parents[3]      # the repository root
SURVEY_FILE          = REPOSITORY_ROOT / "ctol" / "out" / "c_survey.npz"
HARTLAP              = p_space_loss.HARTLAP       # (27 - 16 - 2) / (27 - 1) = 9/26, applied to C_fv only
LOG_2_PI             = np.log(2.0 * np.pi)
MAP_OPTIONS          = {"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}   # Nelder-Mead, as the engine
FAILED_FIT_PENALTY   = 1e30                       # objective for a non-finite prediction, as the engine
MAP_SEARCH           = os.environ.get("PK_MAP_SEARCH", "multistart")   # per-box MAP: "multistart" (multistart_map.py)
                                                  # or "single" (one Nelder-Mead from the prior mean,
                                                  # as the v4 loop ran; reproduces the stored v4 losses)
CDISC_ZERO_TOLERANCE = 1e-12                      # the discrepancy term must be zero in this engine
NUMBER_OF_TRAINING_SUITES = 3                     # leave-one-suite-out over the four suites
DROP_FV_IN_HELD_OUT  = os.environ.get("PK_CFIT_DROP_FV", "0") == "1"   # regression check only (see module docstring)


@lru_cache(maxsize=None)
def survey_covariance():
    '''
    C_survey per native CAMELS bin, a covariance of P / P_hydro - 1 (ctol/survey_covariance.py).

    Returns
    -------
    covariance      :   numpy.ndarray
                         array of shape (16, 16)
    '''
    stored     = np.load(SURVEY_FILE)
    covariance = np.array(stored["survey_covariance"])
    return covariance


class PerBoxCovarianceWhitener:
    '''
    Whitening of S residuals when every box b has its own S covariance C_b: w_b(values) = L_b^-1 values_b, with
    C_b = L_b L_b^T (Cholesky). Then the residual whitened(truth) - whitened(prediction) has unit covariance.
    '''

    def __init__(self, covariances):
        '''
        Parameters
        ----------

        covariances     ::   numpy.ndarray
                             array of shape (n_boxes, 16, 16), the S covariance of every box
        '''
        # Cholesky factor L_b of every box covariance (batched over the first axis)
        self.covariances      = covariances
        cholesky_factors      = np.linalg.cholesky(covariances)                          # (n_boxes, 16, 16)
        identity              = np.eye(covariances.shape[-1])

        # L_b^-1 by a triangular solve L_b X = I, computed once so that whitening is a matrix product
        self.inverse_cholesky = np.empty_like(cholesky_factors)                          # (n_boxes, 16, 16)
        for box, cholesky_factor in enumerate(cholesky_factors):
            self.inverse_cholesky[box] = solve_triangular(cholesky_factor, identity, lower=True)

        # log det C_b = 2 sum_i log (L_b)_ii, for the Gaussian normalization of the likelihood;
        # sqrt(diag C_b), the per-bin sigma used to scale the residual tables
        diagonal_of_cholesky = np.diagonal(cholesky_factors, axis1=1, axis2=2)           # (n_boxes, 16)
        self.logdet_boxes    = 2.0 * np.sum(np.log(diagonal_of_cholesky), axis=1)        # (n_boxes,)
        self.diagonal_sigma  = np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))       # (n_boxes, 16)

    def w(self, values):
        '''
        Whitened S values (apply to both the truth and the prediction, then subtract).

        Parameters
        ----------

        values          ::   numpy.ndarray
                             array of shape (n_boxes, 16), S values of the same boxes, in the same order


        Returns
        -------
        whitened        :   numpy.ndarray
                             array of shape (n_boxes, 16)
        '''
        # box by box: whitened[b] = L_b^-1 values[b]
        whitened = np.einsum("bij,bj->bi", self.inverse_cholesky, values)
        return whitened

    def subset(self, boxes):
        '''
        The whitener of some boxes only.

        Parameters
        ----------

        boxes           ::   numpy.ndarray
                             1d boolean mask of shape (n_boxes,) or 1d array of box indices


        Returns
        -------
        whitener        :   PerBoxCovarianceWhitener
                             for those boxes, in the same order
        '''
        # bypass __init__ (no new Cholesky): copy the precomputed per-box arrays of the chosen boxes
        chosen                  = object.__new__(PerBoxCovarianceWhitener)
        chosen.covariances      = self.covariances[boxes]
        chosen.inverse_cholesky = self.inverse_cholesky[boxes]
        chosen.logdet_boxes     = self.logdet_boxes[boxes]
        chosen.diagonal_sigma   = self.diagonal_sigma[boxes]
        return chosen

    def for_box(self, box):
        '''
        The whitener of one box only.

        Parameters
        ----------

        box             ::   int
                             box index in the block


        Returns
        -------
        whitener        :   PerBoxCovarianceWhitener
                             for that single box (inputs of shape (1, 16))
        '''
        return self.subset(np.array([box]))


def complete_boxes(block):
    '''
    Boxes with every k bin valid. At z = 0 each box is all-or-nothing; this is checked.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of one suite


    Returns
    -------
    complete        :   numpy.ndarray
                         1d boolean array of shape (n_boxes,)
    '''
    # block.mask: (n_boxes, 16) booleans, True where S of that box and k bin is valid
    complete   = block.mask.all(axis=1)
    incomplete = ~block.mask.any(axis=1)
    assert np.all(complete | incomplete), f"{block.name}: a box is only partly valid"
    return complete


def held_out_finite_volume(finite_volume_of_suite, held_out_suite):
    '''
    C_fv^(-j) / h: the mean finite-volume covariance of the three training suites, divided by the Hartlap factor.

    Parameters
    ----------

    finite_volume_of_suite  ::   dict
                                 suite -> array of shape (16, 16), the engine's C_fv of that suite (no Hartlap)

    held_out_suite          ::   str
                                 the suite j that is held out


    Returns
    -------
    covariance              :   numpy.ndarray
                                 array of shape (16, 16); zero if PK_CFIT_DROP_FV=1 (regression check)
    '''
    training_covariances = [covariance for suite, covariance in finite_volume_of_suite.items() if suite != held_out_suite]
    assert len(training_covariances) == NUMBER_OF_TRAINING_SUITES, f"{held_out_suite}: expected 3 training suites"

    mean_covariance = np.mean(training_covariances, axis=0)                              # (16, 16)
    covariance      = mean_covariance / HARTLAP
    if DROP_FV_IN_HELD_OUT:
        covariance = np.zeros_like(covariance)
    return covariance


def build_blocks_with_fit_covariances(original_build_blocks):
    '''
    Wrap score_forms.build_blocks so that every suite block carries its Stage-1 C_fit,s and the per-box held-out
    C_fit,b^(-j) whitening (see the module docstring).

    Parameters
    ----------

    original_build_blocks   ::   function
                                 core.run.score_forms.build_blocks (unpatched: block.cfv is the engine's C_fv)


    Returns
    -------
    build_blocks            :   function
                                 same signature and outputs; each block gets internal_covariance, final_whitener,
                                 finite_volume_covariance and held_out_finite_volume
    '''
    def build_blocks(form, redshifts):
        '''
        score_forms.build_blocks with the C_fit covariances attached to every suite block.

        Parameters
        ----------

        form            ::   core.engine.forms.Form
                             the form being scored

        redshifts       ::   tuple
                             (0.0,)


        Returns
        -------
        blocks, number_scored, number_excluded  :   dict, int, int
                             as the original build_blocks; the blocks carry the new attributes
        '''
        # the engine's blocks, whose cfv is still the finite-volume covariance C_fv,s of each suite
        blocks, number_scored, number_excluded = original_build_blocks(form, redshifts)
        finite_volume_of_suite = {suite: np.array(block.cfv) for suite, block in blocks.items()}   # no Hartlap

        for suite, block in blocks.items():
            complete   = complete_boxes(block)
            one_plus_s = 1.0 + block.y                                  # (n_boxes, 16); incomplete boxes are never used
            one_plus_s[~complete] = 1.0

            # Stage 1: one covariance per suite, C_survey mapped to S with the suite mean
            mean_one_plus_s  = np.mean(one_plus_s[complete], axis=0)                       # (16,)
            survey_mean_in_s = np.outer(mean_one_plus_s, mean_one_plus_s) * survey_covariance()
            stage1_covariance = finite_volume_of_suite[suite] / HARTLAP + survey_mean_in_s

            # held-out step: C_fv^(-j) / h + diag(1 + S_b) C_survey diag(1 + S_b), per box
            held_out_fv    = held_out_finite_volume(finite_volume_of_suite, suite)          # (16, 16)
            survey_per_box = one_plus_s[:, :, None] * one_plus_s[:, None, :] * survey_covariance()   # (n_boxes, 16, 16)
            box_covariances = held_out_fv[None, :, :] + survey_per_box

            block.finite_volume_covariance = finite_volume_of_suite[suite]
            block.held_out_finite_volume   = held_out_fv
            block.internal_covariance      = stage1_covariance
            block.final_whitener           = PerBoxCovarianceWhitener(box_covariances)
            # suite-mean C_fit^(-j), for code paths not replaced
            block.cfv                      = held_out_fv + survey_mean_in_s
        return blocks, number_scored, number_excluded

    return build_blocks


def fit_training_with_internal_covariance(original_fit_training):
    '''
    Wrap evidence.fit_training so that Stage 1 (and so the Stage-2 prior) uses C_fit,s of every training suite.

    Parameters
    ----------

    original_fit_training   ::   function
                                 core.engine.evidence.fit_training


    Returns
    -------
    fit_training            :   function
                                 same signature and output (FoldFit)
    '''
    def fit_training(form, blocks, training, redshifts, held_out=None):
        '''
        evidence.fit_training on copies of the blocks whose cfv is C_fit,s (the originals are not changed).

        Parameters
        ----------

        form, blocks, training, redshifts, held_out  ::   as core.engine.evidence.fit_training


        Returns
        -------
        fold            :   core.engine.evidence.FoldFit
                             the fold fit, with its Stage-2 prior N(mu, Sigma)
        '''
        # dataclasses.replace makes a shallow copy with only cfv changed
        internal_blocks = {}
        for suite, block in blocks.items():
            internal_block = dataclasses.replace(block, cfv=block.internal_covariance)
            internal_blocks[suite] = internal_block
        return original_fit_training(form, internal_blocks, training, redshifts, held_out=held_out)

    return fit_training


def held_out_log_likelihood(form, block, covariance_passed, redshifts):
    '''
    Replacement for evidence.make_loglik: the held-out suite's Gaussian log-likelihood with C_fit,b^(-j) per box.
    The engine passes block.cfv + C_disc; C_disc is zero here, which is checked.

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    block               ::   core.engine.evidence.SuiteBlock
                             the held-out suite, built by build_blocks_with_fit_covariances

    covariance_passed   ::   numpy.ndarray
                             array of shape (16, 16), block.cfv + C_disc from the engine (used only for the check)

    redshifts           ::   tuple
                             (0.0,) in this repository


    Returns
    -------
    log_likelihood      :   function
                             coefficient dict (native units) -> float
    '''
    discrepancy = covariance_passed - block.cfv
    assert np.max(np.abs(discrepancy)) <= CDISC_ZERO_TOLERANCE * np.max(np.abs(block.cfv)), "C_disc must be zero"

    # everything that does not depend on the coefficients, computed once: the complete boxes, their whitened truth and
    # the Gaussian normalization -0.5 [N log(2 pi) + sum_b log det C_fit,b^(-j)], N = n_boxes x 16 values
    complete         = complete_boxes(block)
    whitener         = block.final_whitener.subset(complete)
    observables      = {name: values[complete] for name, values in block.obs.items()}
    whitened_truth   = whitener.w(block.y[complete])
    number_of_values = whitened_truth.size
    constant         = -0.5 * number_of_values * LOG_2_PI - 0.5 * np.sum(whitener.logdet_boxes)

    def log_likelihood(coefficients):
        '''
        log of the product over the complete held-out boxes of N(S_b; S_model,b, C_fit,b^(-j)), in nats.

        Parameters
        ----------

        coefficients    ::   dict
                             coefficient name -> value (native units)


        Returns
        -------
        log_likelihood  :   float
                             -inf where the prediction is undefined
        '''
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                prediction = form.predict(observables, redshifts, coefficients)
        except (OverflowError, ZeroDivisionError):
            return -np.inf                         # undefined prediction: excluded, never repaired (as the engine)
        if not np.all(np.isfinite(prediction)):
            return -np.inf
        residual = whitened_truth - whitener.w(prediction)
        return constant - 0.5 * float(np.sum(residual ** 2))

    return log_likelihood


def box_map(form, observables, truth, whitener, prior_mean, prior_precision, coefficient_order, redshifts):
    '''
    MAP coefficients of one box under the fold prior N(mu, Sigma) times the box's C_fit likelihood (Nelder-Mead from
    mu). All p coefficients are refitted; used only by chi2_one_suite and final_map_loss (the loop's records).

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
                             1d array, fold prior mean (Stage-2 coordinates)

    prior_precision     ::   numpy.ndarray
                             2d array, inverse fold prior covariance

    coefficient_order   ::   list
                             coefficient names in Stage-2 order

    redshifts           ::   tuple
                             (0.0,)


    Returns
    -------
    map_prediction      :   numpy.ndarray
                             array of shape (1, 16), S predicted at the MAP
    '''
    whitened_truth = whitener.w(truth)

    def negative_log_posterior(vector):
        '''
        0.5 chi^2 of the box plus 0.5 (x - mu)^T Sigma^-1 (x - mu), the negative log posterior up to a constant.

        Parameters
        ----------

        vector          ::   numpy.ndarray
                             1d array over coefficient_order, Stage-2 coordinates


        Returns
        -------
        value           :   float
                             FAILED_FIT_PENALTY where the prediction is not finite
        '''
        prediction = form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, vector))
        if not np.all(np.isfinite(prediction)):
            return FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)
        offset   = vector - prior_mean
        return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ prior_precision @ offset)

    best           = minimize(negative_log_posterior, prior_mean.copy(), method="Nelder-Mead", options=MAP_OPTIONS)
    map_prediction = form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, best.x))
    return map_prediction


def restricted_box_map(form, observables, truth, whitener, prior_mean, prior_covariance, coefficient_order, free_names,
                       redshifts):
    '''
    Per-box MAP with only the marginalized coefficients refitted: the coefficients in
    free_names are fitted under their fold prior N(mu_R, Sigma_RR) times the box's C_fit likelihood, and every other
    coefficient sits at its conditional prior mean given them, exactly as in log Z_cross (evidence.conditional,
    Eq. eq:conditional_mean). With no free coefficient this is the zero-shot prediction at the fold prior mean.
    box_map above refits all p coefficients; it is kept only for the loop's own records.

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
                             2d array, fold prior covariance Sigma_suite (unwidened)

    coefficient_order   ::   list
                             coefficient names in Stage-2 order

    free_names          ::   list
                             names of the marginalized coefficients R, e.g. ["A"]; empty for none

    redshifts           ::   tuple
                             (0.0,)


    Returns
    -------
    map_prediction      :   numpy.ndarray
                             array of shape (1, 16), S predicted at the restricted MAP
    '''
    # marginal prior of R, N(mu_R, Sigma_RR), and the map c_R -> full vector with c_O at
    # mu_O + Sigma_OR Sigma_RR^-1 (c_R - mu_R), the conditional prior mean
    free_index = [coefficient_order.index(name) for name in free_names]
    free_mean, free_covariance, full_vector = evidence.conditional(prior_mean, prior_covariance, free_index)

    # no free coefficient: the zero-shot prediction at the fold prior mean
    if len(free_index) == 0:
        return form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, full_vector(free_mean)))

    free_values, _ = restricted_box_map_point(form, observables, truth, whitener, free_mean, free_covariance,
                                              full_vector, coefficient_order, redshifts)
    coefficients   = evidence.to_native(form, coefficient_order, full_vector(free_values))
    map_prediction = form.predict(observables, redshifts, coefficients)
    return map_prediction


def restricted_box_map_point(form, observables, truth, whitener, free_mean, free_covariance, full_vector,
                             coefficient_order, redshifts, power_offset=0):
    '''
    The free coefficients at the restricted per-box MAP, and the search diagnostics (restricted_box_map's minimizer).

    Parameters
    ----------

    form, observables, truth, whitener, coefficient_order, redshifts  ::   as restricted_box_map

    free_mean, free_covariance, full_vector  ::   evidence.conditional of the fold prior for the free coefficients

    power_offset        ::   int
                             multistart_map.design_size offset (1 doubles the Sobol design; convergence test)


    Returns
    -------
    free_values         :   numpy.ndarray
                             1d array over the free coefficients, Stage-2 coordinates

    info                :   dict
                             Q = L + prior penalty (twice the negative log posterior), L, prior_penalty, and with
                             MAP_SEARCH "multistart" also n_minima, second_gap, half_width, region_contains_optimum
    '''
    free_precision = np.linalg.inv(free_covariance)               # Sigma_RR^-1
    whitened_truth = whitener.w(truth)                            # (1, 16)

    def residuals(free_values):
        '''
        Whitened residuals of the box at the free values, w(truth) - w(prediction) (the data part of Q).

        Parameters
        ----------

        free_values     ::   numpy.ndarray
                             1d array over the free coefficients, Stage-2 coordinates


        Returns
        -------
        residual        :   numpy.ndarray or None
                             1d array of length 16; None where the prediction fails or is not finite
        '''
        coefficients = evidence.to_native(form, coefficient_order, full_vector(free_values))
        try:
            prediction = form.predict(observables, redshifts, coefficients)
        except (OverflowError, FloatingPointError):
            return None
        if not np.all(np.isfinite(prediction)):
            return None
        return np.ravel(whitened_truth - whitener.w(prediction))

    def negative_log_posterior(free_values):
        '''
        0.5 |residuals|^2 + 0.5 (c_R - mu_R)^T Sigma_RR^-1 (c_R - mu_R), i.e. Q / 2.

        Parameters
        ----------

        free_values     ::   numpy.ndarray
                             1d array over the free coefficients, Stage-2 coordinates


        Returns
        -------
        value           :   float
                             FAILED_FIT_PENALTY where the prediction fails
        '''
        residual = residuals(free_values)
        if residual is None:
            return FAILED_FIT_PENALTY
        offset = free_values - free_mean
        return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ free_precision @ offset)

    # the single Nelder-Mead from mu_R that the v4 loop ran; with MAP_SEARCH "single" it is the answer, and its
    # minimum 0.5 Q is split into L (the box loss) and the prior penalty
    single = minimize(negative_log_posterior, free_mean.copy(), method="Nelder-Mead", options=MAP_OPTIONS)
    if MAP_SEARCH == "single":
        offset = single.x - free_mean
        penalty = float(offset @ free_precision @ offset)
        return single.x, {"Q": 2.0 * float(single.fun), "L": 2.0 * float(single.fun) - penalty,
                          "prior_penalty": penalty}
    # the single start is always among the starts, so the multistart answer is never worse than the stored one
    return multistart_map.gaussian_map(residuals, free_mean, free_covariance, extra_starts=[single.x],
                                       power_offset=power_offset)


def chi2_one_suite(arguments):
    '''
    Replacement for chi2._suite: per-box MAP under the fold prior (x PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC = 1.0) and
    chi^2_nu of the C_fit,b^(-j)-whitened residuals; also the diagonal-whitened residual table, in units of
    sqrt(diag C_fit,b^(-j)) of each box.

    Parameters
    ----------

    arguments       ::   tuple
                         (form, stored fold dict {"mu", "Sigma", "order", "cdisc_diag"}, block, redshifts)


    Returns
    -------
    result          :   dict
                         the keys chi2.per_suite reads: chi2_nu_Cfv, chi2_nu_Cfv_Cdisc (equal here: C_disc = 0), nu,
                         n_box, resid_mean_signed, resid_mean_sq
    '''
    form, fold, block, redshifts = arguments
    assert np.max(np.abs(fold["cdisc_diag"])) == 0.0, "C_disc must be zero"

    # fold prior (widened by the configured factor, 1.0 here) and the accumulators over the complete boxes
    prior_widening  = config.PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC
    prior_mean      = np.asarray(fold["mu"], float)
    prior_precision = np.linalg.inv(prior_widening * np.asarray(fold["Sigma"], float))
    number_of_k     = config.N_K
    number_of_z     = len(redshifts)

    chi2_sum         = 0.0
    degrees_freedom  = 0
    signed_sum       = np.zeros((number_of_z, number_of_k))
    squared_sum      = np.zeros((number_of_z, number_of_k))
    count            = np.zeros((number_of_z, number_of_k))

    complete = complete_boxes(block)
    for box in range(len(block.y)):
        if not complete[box]:
            continue
        observables = {name: values[[box]] for name, values in block.obs.items()}
        truth       = block.y[[box]]
        whitener    = block.final_whitener.for_box(box)

        # chi^2 at the all-coefficient MAP; each box contributes 16 values minus the p fitted coefficients
        map_prediction = box_map(form, observables, truth, whitener, prior_mean, prior_precision, fold["order"], redshifts)
        residual       = whitener.w(truth) - whitener.w(map_prediction)
        chi2_sum        += float(np.sum(residual ** 2))
        degrees_freedom += number_of_k * number_of_z - form.n_coeff

        # residual table for the loop agent (feedback, never a score): S residual / sqrt(diag C_fit,b^(-j))
        diagonal_residual = ((truth[0] - map_prediction[0]) / whitener.diagonal_sigma[0]).reshape(number_of_z, number_of_k)
        signed_sum  += diagonal_residual
        squared_sum += diagonal_residual ** 2
        count       += 1

    chi2_nu = chi2_sum / degrees_freedom
    return {"chi2_nu_Cfv": chi2_nu, "chi2_nu_Cfv_Cdisc": chi2_nu, "nu": degrees_freedom, "n_box": len(block.y),
            "resid_mean_signed": (signed_sum / count).tolist(), "resid_mean_sq": (squared_sum / count).tolist()}


def final_loss(form, block, redshifts, coefficients):
    '''
    Replacement for scoring.L_metric (L_zero): mean over complete boxes of r_b^T [C_fit,b^(-j)]^-1 r_b, with
    r_b = S_model - S_b.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form being scored

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of one suite

    redshifts       ::   tuple
                         (0.0,)

    coefficients    ::   dict
                         coefficient name -> value (native units)


    Returns
    -------
    mean_loss       :   float
                         mean over boxes

    per_redshift    :   list
                         [mean_loss], one entry per redshift
    '''
    # one prediction for all complete boxes at once, (n_complete, 16)
    complete    = complete_boxes(block)
    whitener    = block.final_whitener.subset(complete)
    observables = {name: values[complete] for name, values in block.obs.items()}
    prediction  = form.predict(observables, redshifts, coefficients)

    # whitened residual per box; its squared norm is r_b^T [C_fit,b^(-j)]^-1 r_b
    residual     = whitener.w(prediction) - whitener.w(block.y[complete])
    loss_per_box = np.sum(residual ** 2, axis=1)                                  # (n_complete,)
    mean_loss    = float(np.mean(loss_per_box))
    return mean_loss, [mean_loss]


def final_map_loss(form, folds, blocks, redshifts, widen=None):
    '''
    Replacement for scoring.map_diagnostic_widened_prior (L_map): for each held-out box, the MAP under the unwidened
    fold prior times the box's C_fit likelihood, then r^T [C_fit,b^(-j)]^-1 r there. Reporting only.

    Parameters
    ----------

    form        ::   core.engine.forms.Form
                     the form being scored

    folds       ::   dict
                     held-out suite -> FoldFit

    blocks      ::   dict
                     suite -> SuiteBlock

    redshifts   ::   tuple
                     (0.0,)

    widen       ::   any
                     unused; kept for the signature of scoring.map_diagnostic_widened_prior (the widening is
                     base_engine's MAP_PRIOR_WIDENING = 1.0)


    Returns
    -------
    result      :   dict
                     the keys loop.evaluate reads: L_map_diagnostic_widened_prior, per_fold, per_fold_per_z,
                     prior_widening, label
    '''
    loss_per_suite = {}
    for suite, fold in folds.items():
        block           = blocks[suite]
        prior_mean      = fold.s2.mu
        prior_precision = np.linalg.inv(pspace_run_patch.MAP_PRIOR_WIDENING * fold.s2.Sigma)
        complete        = complete_boxes(block)

        loss_per_box = []
        for box in range(len(block.y)):
            if not complete[box]:
                continue
            observables = {name: values[[box]] for name, values in block.obs.items()}
            truth       = block.y[[box]]
            whitener    = block.final_whitener.for_box(box)

            map_prediction = box_map(form, observables, truth, whitener, prior_mean, prior_precision,
                                     fold.coeff_order, redshifts)
            residual = whitener.w(map_prediction) - whitener.w(truth)
            loss_per_box.append(float(np.sum(residual ** 2)))

        loss_per_suite[suite] = float(np.mean(loss_per_box))

    # L_map: mean over the four held-out suites of the per-suite mean box loss
    mean_over_suites = float(np.mean(list(loss_per_suite.values())))
    return {"L_map_diagnostic_widened_prior": mean_over_suites, "per_fold": loss_per_suite, "per_fold_per_z": {},
            "prior_widening": pspace_run_patch.MAP_PRIOR_WIDENING,
            "label": "r^T C_fit,b^(-j)^-1 r per box (r = dS) at the per-box MAP under the unwidened fold prior"}


def apply():
    '''
    Install the C_fit engine in memory. Call before importing loop.evaluate.

    Returns
    -------
    None
    '''
    # 1. blocks carry C_fit,s and the per-box C_fit,b^(-j); flagged so base_engine's apply() leaves them alone
    if not getattr(score_forms.build_blocks, "is_p_space", False):
        score_forms.build_blocks = build_blocks_with_fit_covariances(score_forms.build_blocks)
        score_forms.build_blocks.is_p_space = True

    # 2. as base_engine: C_disc = 0, one Stage-1 fit, MAP prior x1.0, chi^2 not a gate (G0_U sets the status)
    pspace_run_patch.apply()

    # 3. Stage 1 with C_fit,s; every held-out quantity with C_fit,b^(-j)
    if not getattr(evidence.fit_training, "is_cfit", False):
        evidence.fit_training = fit_training_with_internal_covariance(evidence.fit_training)
        evidence.fit_training.is_cfit = True
    evidence.make_loglik                 = held_out_log_likelihood
    chi2._suite                          = chi2_one_suite
    scoring.L_metric                     = final_loss
    scoring.map_diagnostic_widened_prior = final_map_loss


apply()
