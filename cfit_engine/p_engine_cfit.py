"""Engine for cfit_engine: the PRX formalism's C_fit everywhere,
C_fit = C_fv + C_disc + C_obs with C_disc = 0 and C_obs = the LSST Y10 survey covariance C_survey
(ctol/out/c_survey.npz, written by ctol/survey_covariance.py, which is not part of this release; 100% prior on each
band amplitude).

What this module does
---------------------
The scoring engine in core/ fits every equation (a "form") with one covariance per suite, the finite-volume covariance
C_fv. This module replaces, in memory, the parts of the engine that use a covariance, so that every fit, evidence and
loss uses the likelihood covariance of the paper, C_fit = C_fv / h + C_survey (README, "Likelihood"). The scripts of
this folder (model_comparison_cfit.py, restricted_rescore_cfit.py, heldout_fits_cfit.py), perbox_evidence/,
vsurvey/vsurvey_engine.py and, through vsurvey, agentic_loop/v4_engine.py all build on it.

Notation (as in the README and the paper):
    S(k)        = P_hydro / P_DMO - 1, the baryonic suppression, on 16 k bins at z = 0 (k in h/Mpc)
    suite j     one of the four CAMELS suites; in a leave-one-suite-out fold j is held out and the other three train
    C_fv,s      the finite-volume (cosmic-variance) covariance of S of suite s at the CAMELS volume, (25 Mpc/h)^3
    h           the Hartlap factor (27 - 16 - 2) / (27 - 1) = 9/26 for 27 CV boxes and 16 bins; dividing a sample
                covariance by h < 1 corrects the bias of its inverse
    C_survey    the LSST Y10 cosmic-shear covariance, a covariance of P / P_hydro - 1 (a fractional P residual)
    N(mu, Sigma) the fold prior on the coefficients (Stage 2), fitted to the three training suites
    R           the marginalized coefficients of a form (chosen by the ladder); c_-R are the other coefficients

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
      P / P_hydro,b - 1 = (S_model - S_b) / (1 + S_b), so diag(1 + S_b) C_survey diag(1 + S_b) is its exact S-space form;
      the S-space likelihood below is therefore exactly the P-space likelihood.

What is replaced in memory (nothing in core/, Loop/, pspace/, base_engine/ or ctol/ is edited):
  score_forms.build_blocks             blocks carry C_fit,s (block.internal_covariance) and the per-box C_fit,b^(-j)
                                       whitening (block.final_whitener); block.cfv = suite-mean C_fit^(-j), for anything else
  evidence.fit_training                Stage 1 runs on copies of the training blocks with cfv = C_fit,s
  evidence.make_loglik                 held-out likelihood with the per-box C_fit,b^(-j)
  chi2._suite                          per-box MAP and chi^2 with the per-box C_fit,b^(-j)
  scoring.L_metric                     L_zero = mean over boxes of the whitened residual squared
  scoring.map_diagnostic_widened_prior L_map, the same at the per-box MAP
and everything else as base_engine (p_engine/patch.py): C_disc = 0, one Stage-1 fit, MAP prior x1.0, G0_U status.
("Loop" and "Loop.evaluate" name the evaluation harness of the loop that first used this engine, included in Loop/;
agentic_loop/evaluate_v4.py is the harness of the loop in the paper.)

Regression switch: PK_CFIT_DROP_FV=1 sets C_fv^(-j) to zero in the held-out step, which must reproduce the ctol
(C_survey) engine; it is for checks_cfit.py only (a regression script not part of this release) and is never set in
the loop.

Importing this module installs the engine (apply() runs at the bottom), so it must be imported before Loop.evaluate.
It needs the repository root and base_engine on PYTHONPATH.

Conventions used throughout:
    - a "block" (core.engine.evidence.SuiteBlock) holds the boxes of one suite: block.y is S of every box, shape
      (n_boxes, 16); block.obs maps a feature name (f_b, D, ...) to its per-box values; block.mask, shape
      (n_boxes, 16), is True where a k bin is valid. At z = 0 a box is either complete or entirely invalid.
    - coefficient vectors are in Stage-2 coordinates (log10 of a log-spaced nonlinear coefficient, the value itself
      otherwise), in the order fold.coeff_order; evidence.to_native turns such a vector into a dict in native units.
    - "whitening" multiplies a residual by L^-1, where C = L L^T is the Cholesky factorisation of its covariance; the
      sum of squares of a whitened residual r is then r^T C^-1 r, a chi^2.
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

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT          = Path(__file__).resolve().parents[1]                 # the repository root
SURVEY_FILE          = REPOSITORY_ROOT / "ctol" / "out" / "c_survey.npz"        # holds C_survey on the 16 native k bins
HARTLAP              = p_space_loss.HARTLAP       # (27 - 16 - 2) / (27 - 1) = 9/26, applied to C_fv only
LOG_2_PI             = np.log(2.0 * np.pi)        # for the normalisation of the Gaussian likelihood
MAP_OPTIONS          = {"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}   # Nelder-Mead, as the engine
FAILED_FIT_PENALTY   = 1e30                       # objective for a non-finite prediction, as the engine
CDISC_ZERO_TOLERANCE = 1e-12                      # the discrepancy term must be zero in this engine
NUMBER_OF_TRAINING_SUITES = 3                     # leave-one-suite-out over the four suites
DROP_FV_IN_HELD_OUT  = os.environ.get("PK_CFIT_DROP_FV", "0") == "1"   # regression check only (see module docstring)


@lru_cache(maxsize=None)
def survey_covariance():
    '''
    C_survey per native CAMELS bin, a covariance of P / P_hydro - 1 (ctol/survey_covariance.py, not included).
    The file is read once; later calls return the cached array.

    Returns
    -------
    covariance      :   numpy.ndarray
                         array of shape (16, 16), dimensionless (a covariance of a fractional P residual),
                         rows and columns ordered as the k bins of config.K_GRID
    '''
    stored     = np.load(SURVEY_FILE)
    covariance = np.array(stored["survey_covariance"])
    return covariance


class PerBoxCovarianceWhitener:
    '''
    Whitening of S residuals when every box b has its own S covariance C_b: w_b(values) = L_b^-1 values_b, with
    C_b = L_b L_b^T (Cholesky). Then the residual whitened(truth) - whitened(prediction) has unit covariance.

    The engine's own whitener (core.engine.stage1.Whitener) holds one covariance for all boxes. The held-out
    covariance C_fit,b^(-j) depends on the box through diag(1 + S_b), so this class keeps one Cholesky factor per box.
    Its attribute and method names (w, logdet_boxes) mirror the engine's whitener so the replacement functions below
    read like the engine's.

    Attributes
    ----------
    covariances         :   numpy.ndarray
                             array of shape (n_boxes, 16, 16), C_b of every box
    inverse_cholesky    :   numpy.ndarray
                             array of shape (n_boxes, 16, 16), L_b^-1 of every box
    logdet_boxes        :   numpy.ndarray
                             1d array of shape (n_boxes,), log det C_b of every box
    diagonal_sigma      :   numpy.ndarray
                             array of shape (n_boxes, 16), sqrt(diag C_b): the 1-sigma error of S per box and k bin
    '''

    def __init__(self, covariances):
        '''
        Factorise every box covariance once and store what the likelihood needs.

        Parameters
        ----------

        covariances     ::   numpy.ndarray
                             array of shape (n_boxes, 16, 16), the S covariance of every box
        '''
        # C_b = L_b L_b^T for every box at once (numpy factorises the stack along the first axis)
        self.covariances      = covariances
        cholesky_factors      = np.linalg.cholesky(covariances)                          # (n_boxes, 16, 16)
        identity              = np.eye(covariances.shape[-1])

        # L_b^-1 by a triangular solve L_b X = I, which is cheaper and more stable than a general inverse
        self.inverse_cholesky = np.empty_like(cholesky_factors)                          # (n_boxes, 16, 16)
        for box, cholesky_factor in enumerate(cholesky_factors):
            self.inverse_cholesky[box] = solve_triangular(cholesky_factor, identity, lower=True)

        # log det C_b = 2 sum_i log (L_b)_ii, the normalisation of each box's Gaussian likelihood
        diagonal_of_cholesky = np.diagonal(cholesky_factors, axis1=1, axis2=2)           # (n_boxes, 16)
        self.logdet_boxes    = 2.0 * np.sum(np.log(diagonal_of_cholesky), axis=1)        # (n_boxes,)
        # 1-sigma error of S per box and bin, used only to scale the agents' residual tables
        self.diagonal_sigma  = np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))       # (n_boxes, 16)

    def w(self, values):
        '''
        Whitened S values (apply to both the truth and the prediction, then subtract).
        Whitening is linear, so w(truth) - w(prediction) = L_b^-1 (truth - prediction) for every box b.

        Parameters
        ----------

        values          ::   numpy.ndarray
                             array of shape (n_boxes, 16), S values of the same boxes, in the same order


        Returns
        -------
        whitened        :   numpy.ndarray
                             array of shape (n_boxes, 16)
        '''
        # for every box b: whitened[b] = inverse_cholesky[b] @ values[b]
        whitened = np.einsum("bij,bj->bi", self.inverse_cholesky, values)
        return whitened

    def subset(self, boxes):
        '''
        The whitener of some boxes only (the stored factors are sliced; nothing is refactorised).

        Parameters
        ----------

        boxes           ::   numpy.ndarray
                             1d boolean mask of shape (n_boxes,) or 1d array of box indices


        Returns
        -------
        whitener        :   PerBoxCovarianceWhitener
                             for those boxes, in the same order
        '''
        # object.__new__ skips __init__, so the Cholesky factorisation is not repeated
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
    # block.mask has shape (n_boxes, 16): True where the k bin of that box is valid
    complete   = block.mask.all(axis=1)
    incomplete = ~block.mask.any(axis=1)
    assert np.all(complete | incomplete), f"{block.name}: a box is only partly valid"
    return complete


def held_out_finite_volume(finite_volume_of_suite, held_out_suite):
    '''
    C_fv^(-j) / h: the mean finite-volume covariance of the three training suites, divided by the Hartlap factor.
    Averaging over the training suites keeps the held-out suite's own CAMELS scatter out of its likelihood.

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

    # plain mean of the three training-suite covariances, then the Hartlap correction (h = 9/26 < 1 inflates C_fv)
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
        Build the suite blocks with the engine, then attach the C_fit covariances to each block.

        Parameters
        ----------

        form            ::   core.engine.forms.Form
                             the form being scored

        redshifts       ::   tuple
                             (0.0,) in this release


        Returns
        -------
        blocks          :   dict
                             suite -> SuiteBlock, with the attributes listed in the outer docstring

        number_scored   :   dict
                             suite -> number of LH boxes scored, as returned by the engine's build_blocks

        number_excluded :   dict
                             suite -> number of LH boxes excluded, as returned by the engine's build_blocks
        '''
        blocks, number_scored, number_excluded = original_build_blocks(form, redshifts)
        # keep a copy of every suite's engine C_fv before block.cfv is overwritten below
        finite_volume_of_suite = {suite: np.array(block.cfv) for suite, block in blocks.items()}   # no Hartlap

        for suite, block in blocks.items():
            # 1 + S_b per box and bin: maps C_survey (a covariance of P / P_hydro - 1) to a covariance of S.
            # Incomplete boxes get 1 as a placeholder so that their covariance is still positive definite
            # for the Cholesky factorisation below.
            complete   = complete_boxes(block)
            one_plus_s = 1.0 + block.y                                  # (n_boxes, 16); incomplete boxes are never used
            one_plus_s[~complete] = 1.0

            # Stage 1: one covariance per suite, C_survey mapped to S with the suite mean
            # (outer(a, a) * C is the element-wise form of diag(a) C diag(a))
            mean_one_plus_s  = np.mean(one_plus_s[complete], axis=0)                       # (16,)
            survey_mean_in_s = np.outer(mean_one_plus_s, mean_one_plus_s) * survey_covariance()
            stage1_covariance = finite_volume_of_suite[suite] / HARTLAP + survey_mean_in_s

            # held-out step: C_fv^(-j) / h + diag(1 + S_b) C_survey diag(1 + S_b), per box
            # (this suite plays j here: the covariance is used only when this suite is the held-out one)
            held_out_fv    = held_out_finite_volume(finite_volume_of_suite, suite)          # (16, 16)
            survey_per_box = one_plus_s[:, :, None] * one_plus_s[:, None, :] * survey_covariance()   # (n_boxes, 16, 16)
            box_covariances = held_out_fv[None, :, :] + survey_per_box

            # attach everything to the block; the replacement functions below read these attributes
            block.finite_volume_covariance = finite_volume_of_suite[suite]
            block.held_out_finite_volume   = held_out_fv
            block.internal_covariance      = stage1_covariance
            block.final_whitener           = PerBoxCovarianceWhitener(box_covariances)
            block.cfv                      = held_out_fv + survey_mean_in_s   # suite-mean C_fit^(-j), for code paths not replaced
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
        Fit one fold's training suites with C_fit,s: the engine's fit_training on block copies whose cfv is C_fit,s.

        Parameters
        ----------

        form            ::   core.engine.forms.Form
                             the form being scored

        blocks          ::   dict
                             suite -> SuiteBlock, built by build_blocks_with_fit_covariances

        training        ::   list
                             the three training suites of the fold

        redshifts       ::   tuple
                             (0.0,)

        held_out        ::   str or None
                             the held-out suite j of the fold


        Returns
        -------
        fold            :   core.engine.evidence.FoldFit
                             Stage-1 fits of the training suites and the Stage-2 fold prior N(mu, Sigma)
        '''
        # dataclasses.replace makes a shallow copy, so the caller's blocks keep their held-out cfv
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

    For coefficients c, the log-likelihood of the complete boxes b of the held-out suite is
        log L(c) = sum_b [ -1/2 r_b^T C_b^-1 r_b - 1/2 log det C_b - 8 log(2 pi) ],   r_b = S_b - S_model,b(c),
    with C_b = C_fit,b^(-j) (16 bins per box, hence 16/2 = 8 factors of log 2 pi). The engine's evidence
    (evidence.logZ_pred) integrates exp(log L) over the marginalized coefficients under the fold prior.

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
                             coefficient dict (native units) -> float (nats)
    '''
    # the engine adds C_disc to block.cfv; any difference from block.cfv would be a non-zero C_disc
    discrepancy = covariance_passed - block.cfv
    assert np.max(np.abs(discrepancy)) <= CDISC_ZERO_TOLERANCE * np.max(np.abs(block.cfv)), "C_disc must be zero"

    # everything that does not depend on the coefficients is computed once, outside the likelihood
    complete         = complete_boxes(block)
    whitener         = block.final_whitener.subset(complete)
    observables      = {name: values[complete] for name, values in block.obs.items()}
    whitened_truth   = whitener.w(block.y[complete])
    number_of_values = whitened_truth.size                     # complete boxes x 16 bins
    constant         = -0.5 * number_of_values * LOG_2_PI - 0.5 * np.sum(whitener.logdet_boxes)

    def log_likelihood(coefficients):
        '''
        Gaussian log-likelihood of the held-out suite's complete boxes at one coefficient point.

        Parameters
        ----------

        coefficients    ::   dict
                             coefficient name -> value (native units)


        Returns
        -------
        log_likelihood  :   float
                             log L in nats; -inf where the form's prediction is undefined
        '''
        # numpy warnings are silenced: overflow or division by zero shows up as a non-finite prediction instead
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
    MAP coefficients of one box under the fold prior N(mu, Sigma) times the box's C_fit likelihood (Nelder-Mead from mu).
    All p coefficients are refitted.

    Minimised objective (the negative log posterior up to a constant):
        1/2 r^T C_b^-1 r + 1/2 (c - mu)^T Sigma^-1 (c - mu),   r = S_b - S_model(c)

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
        Negative log posterior of the box, up to a constant.

        Parameters
        ----------

        vector          ::   numpy.ndarray
                             1d array of shape (p,), all coefficients in Stage-2 coordinates


        Returns
        -------
        value           :   float
                             1/2 chi^2 + 1/2 prior term; FAILED_FIT_PENALTY where the prediction is not finite
        '''
        prediction = form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, vector))
        if not np.all(np.isfinite(prediction)):
            return FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)
        offset   = vector - prior_mean
        return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ prior_precision @ offset)

    # one Nelder-Mead run started at the prior mean (derivative-free: forms need not be differentiable)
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

    The conditional prior mean of the other coefficients is the Gaussian one,
        c_-R(c_R) = mu_-R + Sigma_-R,R Sigma_RR^-1 (c_R - mu_R),
    so moving c_R also moves c_-R along the prior correlations.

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
    # mu_R, Sigma_RR and full_vector: c_R -> the full p-vector with c_-R at its conditional prior mean
    free_index = [coefficient_order.index(name) for name in free_names]
    free_mean, free_covariance, full_vector = evidence.conditional(prior_mean, prior_covariance, free_index)

    # R = {}: nothing to fit, the prediction at the fold prior mean (the zero-shot prediction)
    if len(free_index) == 0:
        return form.predict(observables, redshifts, evidence.to_native(form, coefficient_order, full_vector(free_mean)))

    free_precision = np.linalg.inv(free_covariance)            # Sigma_RR^-1, |R| x |R|
    whitened_truth = whitener.w(truth)

    def negative_log_posterior(free_values):
        '''
        Negative log posterior of the box as a function of c_R only, up to a constant.

        Parameters
        ----------

        free_values     ::   numpy.ndarray
                             1d array of shape (|R|,), c_R in Stage-2 coordinates


        Returns
        -------
        value           :   float
                             1/2 chi^2 + 1/2 (c_R - mu_R)^T Sigma_RR^-1 (c_R - mu_R); FAILED_FIT_PENALTY where the
                             prediction is not finite
        '''
        coefficients = evidence.to_native(form, coefficient_order, full_vector(free_values))
        prediction   = form.predict(observables, redshifts, coefficients)
        if not np.all(np.isfinite(prediction)):
            return FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)
        offset   = free_values - free_mean
        return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ free_precision @ offset)

    # one Nelder-Mead run started at mu_R; the prediction is evaluated at the full vector built from the best c_R
    best           = minimize(negative_log_posterior, free_mean.copy(), method="Nelder-Mead", options=MAP_OPTIONS)
    coefficients   = evidence.to_native(form, coefficient_order, full_vector(best.x))
    map_prediction = form.predict(observables, redshifts, coefficients)
    return map_prediction


def chi2_one_suite(arguments):
    '''
    Replacement for chi2._suite: per-box MAP under the fold prior (x PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC = 1.0) and
    chi^2_nu of the C_fit,b^(-j)-whitened residuals; also the diagonal-whitened residual table, in units of
    sqrt(diag C_fit,b^(-j)) of each box.

    chi^2_nu = sum_b r_b^T C_b^-1 r_b / sum_b (16 - p), with r_b the residual at the box's MAP (all p coefficients
    refitted, box_map) and the sums over the complete boxes of the held-out suite.

    Parameters
    ----------

    arguments       ::   tuple
                         (form, stored fold dict {"mu", "Sigma", "order", "cdisc_diag"}, block, redshifts);
                         the fold dict is what core.engine.chi2.fold_params writes; one tuple so that the engine can
                         map this function over the suites in parallel


    Returns
    -------
    result          :   dict
                         the keys chi2.per_suite reads: chi2_nu_Cfv, chi2_nu_Cfv_Cdisc (equal here: C_disc = 0), nu,
                         n_box, resid_mean_signed, resid_mean_sq
    '''
    form, fold, block, redshifts = arguments
    assert np.max(np.abs(fold["cdisc_diag"])) == 0.0, "C_disc must be zero"

    # fold prior; base_engine's apply() sets the widening factor to 1.0, so the prior is N(mu, Sigma) as fitted
    prior_widening  = config.PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC
    prior_mean      = np.asarray(fold["mu"], float)
    prior_precision = np.linalg.inv(prior_widening * np.asarray(fold["Sigma"], float))
    number_of_k     = config.N_K
    number_of_z     = len(redshifts)

    # accumulators: chi^2 and degrees of freedom over boxes, and per-(z, k) sums for the residual table
    chi2_sum         = 0.0
    degrees_freedom  = 0
    signed_sum       = np.zeros((number_of_z, number_of_k))
    squared_sum      = np.zeros((number_of_z, number_of_k))
    count            = np.zeros((number_of_z, number_of_k))

    complete = complete_boxes(block)
    for box in range(len(block.y)):
        if not complete[box]:
            continue
        # one box: its features, S and whitener ([box] keeps a leading axis of length 1)
        observables = {name: values[[box]] for name, values in block.obs.items()}
        truth       = block.y[[box]]
        whitener    = block.final_whitener.for_box(box)

        # chi^2 of the box at its MAP; each box has 16 bins and p fitted coefficients
        map_prediction = box_map(form, observables, truth, whitener, prior_mean, prior_precision, fold["order"], redshifts)
        residual       = whitener.w(truth) - whitener.w(map_prediction)
        chi2_sum        += float(np.sum(residual ** 2))
        degrees_freedom += number_of_k * number_of_z - form.n_coeff

        # residual table for the loop agent (feedback, never a score): S residual / sqrt(diag C_fit,b^(-j))
        diagonal_residual = ((truth[0] - map_prediction[0]) / whitener.diagonal_sigma[0]).reshape(number_of_z, number_of_k)
        signed_sum  += diagonal_residual
        squared_sum += diagonal_residual ** 2
        count       += 1

    # chi2_nu_Cfv and chi2_nu_Cfv_Cdisc keep the engine's key names; both are the C_fit chi^2_nu here
    chi2_nu = chi2_sum / degrees_freedom
    return {"chi2_nu_Cfv": chi2_nu, "chi2_nu_Cfv_Cdisc": chi2_nu, "nu": degrees_freedom, "n_box": len(block.y),
            "resid_mean_signed": (signed_sum / count).tolist(), "resid_mean_sq": (squared_sum / count).tolist()}


def final_loss(form, block, redshifts, coefficients):
    '''
    Replacement for scoring.L_metric (L_zero): mean over complete boxes of r_b^T [C_fit,b^(-j)]^-1 r_b, with
    r_b = S_model - S_b. The engine calls it (scoring.L_zero_shot) with the coefficients at the fold prior mean, so
    the result is the zero-shot loss L_0 of the held-out suite.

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
    # one prediction for all complete boxes at the same coefficients
    complete    = complete_boxes(block)
    whitener    = block.final_whitener.subset(complete)
    observables = {name: values[complete] for name, values in block.obs.items()}
    prediction  = form.predict(observables, redshifts, coefficients)

    # whitened residual squared, summed over the 16 bins of each box, then averaged over boxes
    residual     = whitener.w(prediction) - whitener.w(block.y[complete])
    loss_per_box = np.sum(residual ** 2, axis=1)                             # (complete boxes,)
    mean_loss    = float(np.mean(loss_per_box))
    return mean_loss, [mean_loss]


def final_map_loss(form, folds, blocks, redshifts, widen=None):
    '''
    Replacement for scoring.map_diagnostic_widened_prior (L_map): for each held-out box, the MAP under the unwidened
    fold prior times the box's C_fit likelihood, then r^T [C_fit,b^(-j)]^-1 r there. Reporting only.
    All p coefficients are refitted per box (box_map); restricted_rescore_cfit.py refits only R (restricted_box_map).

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

    widen       ::   float or None
                     unused; kept for the signature of the engine function it replaces


    Returns
    -------
    result      :   dict
                     the keys Loop.evaluate reads: L_map_diagnostic_widened_prior, per_fold, per_fold_per_z,
                     prior_widening, label
    '''
    loss_per_suite = {}
    for suite, fold in folds.items():
        # fold prior of this held-out suite (MAP_PRIOR_WIDENING = 1.0: unwidened)
        block           = blocks[suite]
        prior_mean      = fold.s2.mu
        prior_precision = np.linalg.inv(pspace_run_patch.MAP_PRIOR_WIDENING * fold.s2.Sigma)
        complete        = complete_boxes(block)

        # loss of every complete held-out box at its own MAP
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

    # the reported L_map is the mean of the four suite means (each suite weighs the same, whatever its box count)
    mean_over_suites = float(np.mean(list(loss_per_suite.values())))
    return {"L_map_diagnostic_widened_prior": mean_over_suites, "per_fold": loss_per_suite, "per_fold_per_z": {},
            "prior_widening": pspace_run_patch.MAP_PRIOR_WIDENING,
            "label": "r^T C_fit,b^(-j)^-1 r per box (r = dS) at the per-box MAP under the unwidened fold prior"}


def apply():
    '''
    Install the cfit_engine engine in memory. Call before importing Loop.evaluate.
    Safe to call more than once: the wrappers are flagged (is_p_space, is_cfit) and never applied twice.

    Returns
    -------
    None
    '''
    # 1. blocks carry C_fit,s and the per-box C_fit,b^(-j); flagged so base_engine's apply() leaves them alone
    #    (without the flag, base_engine would wrap build_blocks again and overwrite block.cfv with its C_pred)
    if not getattr(score_forms.build_blocks, "is_p_space", False):
        score_forms.build_blocks = build_blocks_with_fit_covariances(score_forms.build_blocks)
        score_forms.build_blocks.is_p_space = True

    # 2. as base_engine: C_disc = 0, one Stage-1 fit, MAP prior x1.0, chi^2 not a gate (G0_U sets the status)
    pspace_run_patch.apply()

    # 3. Stage 1 with C_fit,s; every held-out quantity with C_fit,b^(-j)
    #    (these assignments come after step 2, so they replace base_engine's own L_metric and MAP loss)
    if not getattr(evidence.fit_training, "is_cfit", False):
        evidence.fit_training = fit_training_with_internal_covariance(evidence.fit_training)
        evidence.fit_training.is_cfit = True
    evidence.make_loglik                 = held_out_log_likelihood
    chi2._suite                          = chi2_one_suite
    scoring.L_metric                     = final_loss
    scoring.map_diagnostic_widened_prior = final_map_loss


# installing the engine is the purpose of importing this module
apply()
