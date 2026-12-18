"""P-space engine for base_engine.

The model is P_hydro,b(k) = (1 + S(k)) * P_DMO,b(k), with P_DMO,b each box's own CAMELS spectrum; the forms model S(k).
Because dP_b = P_DMO,b * dS_b, the P-space likelihood with C_P,b = diag(P_DMO,b) C_frac diag(P_DMO,b) is exactly the
S-space likelihood with covariance C_frac. So the engine is run unchanged, with three swaps:

  1. C_pred = C_frac,j * (V_CAMELS / V_survey) / h           (finite volume only; V_survey = (1000 Mpc/h)^3, h = 9/26)
     C_frac,j is the shrunk covariance of P_hydro / <P_hydro> over suite j's 27 CV boxes (pspace/LP.py).
     It replaces C_fv in every SuiteBlock, so it reaches Stage 1, log Z_pred, the ladder, chi^2 and the MAP.
  2. No model-discrepancy term: C_disc is identically zero and the Stage-1 / C_disc alternation is skipped.
  3. The benchmark losses L_zero and L_map are L_P = dS^T C_pred^-1 dS (averaged over boxes), and the MAP prior is not
     widened (factor 1.0). The chi^2 bar is reported but is not a gate: "presentable" means G0_U passes.
     (G0_U is the engine's physical check at high k: the step S(9.92) - S(8.67) between the last two bins must lie
     inside the range seen in the data, for enough boxes; core/engine/g0u_z0.py.)

Nothing in core/, Loop/ or pspace/ is edited: apply() replaces module attributes in memory, before Loop.evaluate runs.
(Loop.evaluate is the trial harness of an earlier loop; in this release the harness is agentic_loop/evaluate_v4.py.)

Where it is used in the paper's pipeline:
  cfit_engine/p_engine_cfit.py imports this module (as `pspace_run_patch`) and calls apply() from its own apply().
  It installs its own suite blocks first (C_fit,s for Stage 1 and the per-box C_fit,b^(-j) = C_fv^(-j)/h + C_survey
  for the held-out step) and flags them with is_p_space, so swap 1 above is skipped there; it also replaces the two
  losses of swap 3 afterwards. What it keeps from this module is: C_disc = 0, a single Stage-1 fit, the unwidened MAP
  prior (MAP_PRIOR_WIDENING) and the chi^2 bar as a report only. apply() also sets PSPACE_SURVEY_SIDE = 1000, so
  pspace/LP.py's C_frac is at the survey volume in that process.
  This module is found as `p_engine.patch` because base_engine/ is on PYTHONPATH (see reproduce.sh).
"""
import os
import sys
from pathlib import Path

# The repository root (two levels above base_engine/p_engine/), put first on the import path so `core` and `pspace`
# can be imported.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

#####################################################################
# Registered settings
#####################################################################
SURVEY_BOX_SIDE_MPC_H = 1000          # survey volume V = (1000 Mpc/h)^3 for the finite-volume covariance
MAP_PRIOR_WIDENING    = 1.0           # the per-box MAP uses the fold prior N(mu, Sigma) as it is
N_STAGE1_ALTERNATIONS = 0             # no C_disc, so Stage 1 is fitted once


def predictive_covariance(suite):
    '''
    The predictive covariance C_pred of one suite: the P-space finite-volume covariance at the survey volume,
    divided by the Hartlap factor. No discrepancy term.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name (e.g. "IllustrisTNG")


    Returns
    -------
    covariance  :   numpy.ndarray
                     array of shape (16, 16): C_frac,j * (V_CAMELS / V_survey) / h
    '''
    import pspace.LP as p_space_loss

    # pspace.LP caches C_frac with the volume factor of the first call, so the survey side must already be set.
    assert p_space_loss.survey_box_side() == SURVEY_BOX_SIDE_MPC_H, "PSPACE_SURVEY_SIDE must be set by apply()"

    fractional_covariance = p_space_loss.fractional_covariance(suite)       # already times V_CAMELS / V_survey
    covariance            = fractional_covariance / p_space_loss.HARTLAP    # / h, h = 9/26 (inflates C by 26/9)
    return covariance


def build_blocks_with_predictive_covariance(original_build_blocks):
    '''
    Wrap score_forms.build_blocks so that every suite block carries C_pred in place of the S-space C_fv.

    Parameters
    ----------

    original_build_blocks   ::   function
                                 core.run.score_forms.build_blocks


    Returns
    -------
    build_blocks            :   function
                                 same signature and outputs, with blocks[suite].cfv = C_pred of that suite
    '''
    def build_blocks(form, redshifts):
        # The original builds one SuiteBlock per suite (observables, S, mask and C_fv of the 27 CV boxes);
        # only the covariance attribute is replaced. The engine reads block.cfv everywhere it needs a covariance.
        blocks, number_scored, number_excluded = original_build_blocks(form, redshifts)
        for suite, block in blocks.items():
            block.cfv = predictive_covariance(suite)
        return blocks, number_scored, number_excluded

    return build_blocks


def zero_discrepancy(residuals, cfv_diagonals, training_suites, held_out=None):
    '''
    Replacement for cov.c_disc: the discrepancy covariance is identically zero.

    With N_ALTERNATIONS = 0 (set in apply()), evidence.fit_training stops after its first Stage-1 fit and never reaches
    its c_disc call; this replacement makes C_disc = 0 hold even where c_disc is called.

    Parameters
    ----------

    residuals        ::   dict
                          suite -> Stage-1 residuals, array of shape (n_boxes, 16)

    cfv_diagonals    ::   dict
                          unused (kept for the signature)

    training_suites  ::   list
                          unused (kept for the signature)

    held_out         ::   str or None
                          unused (kept for the signature)


    Returns
    -------
    zero_matrix      :   numpy.ndarray
                          array of shape (16, 16) of zeros
    '''
    import numpy as np

    # The number of bins (16 at z = 0) is read from the residuals of any one suite.
    number_of_bins = next(iter(residuals.values())).shape[1]
    zero_matrix    = np.zeros((number_of_bins, number_of_bins))
    return zero_matrix


def loss_in_p_space(form, block, redshifts, coefficients):
    '''
    Replacement for scoring.L_metric: L_P = dS^T C_pred^-1 dS per box, averaged over the boxes of one suite.
    With block.cfv = C_pred this equals pspace.LP.L at the survey volume.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form being scored

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of one suite, with cfv = C_pred

    redshifts       ::   tuple
                         (0.0,) in this analysis (z = 0 only)

    coefficients    ::   dict
                         coefficient name -> value (native units)


    Returns
    -------
    mean_loss       :   float
                         mean over boxes of dS^T C_pred^-1 dS

    per_redshift    :   list
                         [mean_loss], one entry per redshift (a single z here)
    '''
    import numpy as np
    import core.engine.stage1 as stage1

    prediction = form.predict(block.obs, redshifts, coefficients)         # (n_boxes, 16)
    complete   = block.mask.all(axis=1)                                    # z = 0: each box is all-or-nothing

    # Whitener: Cholesky factor L of C_pred (C_pred = L L^T); w(d) solves L x = d, so |w(d)|^2 = d^T C_pred^-1 d.
    whitener          = stage1.Whitener(block.cfv)
    whitened_residual = whitener.w(prediction[complete] - block.y[complete])
    loss_per_box      = np.sum(whitened_residual ** 2, axis=1)

    mean_loss = float(np.mean(loss_per_box))
    return mean_loss, [mean_loss]


def map_loss_in_p_space(form, folds, blocks, redshifts, widen=None):
    '''
    Replacement for scoring.map_diagnostic_widened_prior: for each held-out box, the MAP of all coefficients under
    the fold prior N(mu, Sigma) times that box's likelihood with C_pred, then L_P at that point. Reporting only.

    Parameters
    ----------

    form        ::   core.engine.forms.Form
                     the form being scored

    folds       ::   dict
                     held-out suite -> FoldFit (scoring.cross_suite_folds)

    blocks      ::   dict
                     suite -> SuiteBlock, with cfv = C_pred

    redshifts   ::   tuple
                     (0.0,) in this analysis (z = 0 only)

    widen       ::   float or None
                     ignored (kept for the signature of the function it replaces); MAP_PRIOR_WIDENING is used


    Returns
    -------
    result      :   dict
                     {"L_map_diagnostic_widened_prior": mean over suites, "per_fold": {suite: L_P},
                      "prior_widening": 1.0, "label": ...}  (key names as Loop.evaluate expects)
    '''
    import numpy as np
    from scipy.optimize import minimize

    import core.engine.evidence as evidence
    import core.engine.stage1 as stage1

    loss_per_suite = {}
    for suite, fold in folds.items():
        # Fold j: the Stage-2 prior N(mu, Sigma) fitted on the three training suites, applied to held-out suite j.
        # The coefficient vector lives in Stage-2 coordinates (log10 for log-spaced nonlinear coefficients);
        # evidence.to_native converts it to the native values the form takes.
        block            = blocks[suite]
        prior_mean       = fold.s2.mu
        prior_precision  = np.linalg.inv(MAP_PRIOR_WIDENING * fold.s2.Sigma)
        whitener         = stage1.Whitener(block.cfv)
        number_of_boxes  = len(block.y)

        loss_per_box = []
        for box in range(number_of_boxes):
            if not block.mask[box].all():                  # skip boxes with any masked bin (z = 0: all-or-nothing)
                continue
            # [[box]] keeps a leading axis of length 1, the (n_boxes, ...) shape the form expects.
            box_observables = {name: values[[box]] for name, values in block.obs.items()}
            whitened_truth  = whitener.w(block.y[[box]])

            def negative_log_posterior(vector):
                # 0.5 dS^T C_pred^-1 dS + 0.5 (c - mu)^T Sigma^-1 (c - mu), up to a constant.
                prediction = form.predict(box_observables, redshifts, evidence.to_native(form, fold.coeff_order, vector))
                if not np.all(np.isfinite(prediction)):
                    return 1e30                            # a huge value steers Nelder-Mead away from invalid regions
                residual = whitened_truth - whitener.w(prediction)
                offset   = vector - prior_mean
                return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ prior_precision @ offset)

            # Derivative-free minimisation from the prior mean, with the engine's tolerances; then L_P at the MAP.
            best = minimize(negative_log_posterior, prior_mean.copy(), method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
            map_prediction    = form.predict(box_observables, redshifts, evidence.to_native(form, fold.coeff_order, best.x))
            whitened_residual = whitener.w(map_prediction - block.y[[box]])
            loss_per_box.append(float(np.sum(whitened_residual ** 2)))

        loss_per_suite[suite] = float(np.mean(loss_per_box))

    # Same keys as the engine's map_diagnostic_widened_prior, so the harness reads the result unchanged.
    mean_over_suites = float(np.mean(list(loss_per_suite.values())))
    return {"L_map_diagnostic_widened_prior": mean_over_suites, "per_fold": loss_per_suite, "per_fold_per_z": {},
            "prior_widening": MAP_PRIOR_WIDENING,
            "label": "L_P (C_pred = C_frac/h at V_survey) at the per-box MAP under the unwidened fold prior"}


def chi2_without_gate(original_per_suite):
    '''
    Wrap chi2.per_suite: chi^2_nu is still computed (now with C_pred), but it no longer decides "presentable".
    The old bar (mean <= 2, std <= 1) was calibrated for C_fv; its verdict is kept as "chi2_bar_pass".

    Parameters
    ----------

    original_per_suite  ::   function
                             core.engine.chi2.per_suite


    Returns
    -------
    per_suite           :   function
                             same outputs, with "presentable" = True so that G0_U alone sets the trial status
    '''
    def per_suite(form, fold_parameters, blocks, redshifts):
        # chi^2_nu per held-out suite at the per-box MAP; the bar is config.CHI2_MEAN_MAX = 2 and CHI2_STD_MAX = 1
        # on the mean and standard deviation over the four suites.
        result = original_per_suite(form, fold_parameters, blocks, redshifts)
        result["chi2_bar_pass"] = result["presentable"]
        result["presentable"]   = True
        return result

    return per_suite


def apply():
    '''
    Install the P-space, no-C_disc engine in memory. Call before importing Loop.evaluate.

    Each replacement is an assignment to a module attribute, so it affects every later call made through that module
    (e.g. scoring.L_metric). Calling apply() twice is harmless: the two wrappers carry an is_p_space flag and are not
    wrapped again.

    Returns
    -------
    None
    '''
    # Set the survey side before pspace.LP computes (and caches) any C_frac.
    os.environ["PSPACE_SURVEY_SIDE"] = str(SURVEY_BOX_SIDE_MPC_H)

    import numpy as np
    import yaml

    import core.common.config as config
    import core.engine.chi2 as chi2
    import core.engine.evidence as evidence
    import core.engine.scoring as scoring
    import core.run.score_forms as score_forms

    # 1. C_pred = C_frac / h at the survey volume, in every suite block
    if not getattr(score_forms.build_blocks, "is_p_space", False):
        score_forms.build_blocks = build_blocks_with_predictive_covariance(score_forms.build_blocks)
        score_forms.build_blocks.is_p_space = True

    # 2. no discrepancy term: C_disc = 0, and Stage 1 is fitted once
    #    (evidence.py imported c_disc by name, so it is replaced in evidence's namespace, not in cov's)
    evidence.c_disc         = zero_discrepancy
    evidence.N_ALTERNATIONS = N_STAGE1_ALTERNATIONS

    # 3. losses in P space; MAP prior not widened (chi2.py reads this constant too); chi^2 not a gate
    config.PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC = MAP_PRIOR_WIDENING
    scoring.L_metric                         = loss_in_p_space
    scoring.map_diagnostic_widened_prior     = map_loss_in_p_space
    if not getattr(chi2.per_suite, "is_p_space", False):
        chi2.per_suite = chi2_without_gate(chi2.per_suite)
        chi2.per_suite.is_p_space = True

    # forms with no linear coefficient return numpy floats; let the trial-state YAML write them (ablation/run_arm.py)
    yaml.SafeDumper.add_representer(np.float64, lambda dumper, value: dumper.represent_float(float(value)))
