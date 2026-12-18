"""The C_fit engine of cfit_engine with the shear-response survey covariance V_survey in place of the
diag(1 + S) C_survey diag(1 + S) term.

The likelihood covariance of the paper is C_fit = C_fv/h + (survey term), where C_fv is the finite-volume (cosmic
variance) covariance of S at CAMELS volume and h = (27 - 16 - 2)/(27 - 1) = 9/26 is the Hartlap factor. This module
sets the survey term to V_survey:

  Stage 1, suite s:        C_fit,s     = C_fv,s / h + V_survey        (= Shivam's W_training[s]^-1)
  held out, fold j, box b: C_fit^(-j)  = C_fv^(-j) / h + V_survey     (= Shivam's W_heldout[j]^-1, the same for every box)
V_survey = W_survey_marg^-1 of Shivam's run (BCemu2021 fiducial, cosmology marginalized), a covariance of the absolute
residual Delta S at the 16 nodes, so no per-box (1 + S_b) mapping is applied. Here "Shivam" is S. Pandey, who built
the LSST Y10 cosmic-shear response matrices in shear_response/; W_survey_marg is the 16 x 16 Fisher (inverse
covariance) matrix of the 16 node amplitudes of S from cosmic shear, with the cosmological parameters marginalized.
C_fv^(-j) is the mean C_fv of the three training suites, so the held-out suite's own cosmic variance is never used.

Importing this module installs p_engine_cfit (which installs the C_fit engine) and then wraps score_forms.build_blocks once
more: the C_fit wrapper builds the blocks and computes the finite-volume terms, and this wrapper overwrites
internal_covariance, final_whitener and cfv. Every engine function reads only those three, so nothing else changes.
On install it checks both identities above against Shivam's exported weights.

The paper's runs use agentic_loop/v4_engine.py, which imports this module and then replaces SURVEY_COVARIANCE by
V_bcemu_flat (vbcemu/build_v_bcemu.py) and check_against_shivam by its own check; build_blocks reads both module
globals at call time.

Input:  shear_response/shear_response_covariance/fold_matrices.npz (W_survey_marg, W_training, W_heldout, suites)
Output: none on disk; the engine is changed in memory.
Needs the repository root, base_engine and cfit_engine on sys.path.
"""
from pathlib import Path

import numpy as np

import p_engine_cfit                    # installs the C_fit engine first
import core.run.score_forms as score_forms

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT        = Path(__file__).resolve().parents[1]      # the repository root
SHIVAM_WEIGHT_FILE = (REPOSITORY_ROOT / "shear_response" / "shear_response_covariance"
                      / "fold_matrices.npz")
HARTLAP            = p_engine_cfit.HARTLAP                    # h = (27 - 16 - 2) / (27 - 1) = 9/26, divides C_fv only
IDENTITY_TOLERANCE = 1e-6               # relative agreement of C_fit with Shivam's W^-1


def load_survey_covariance():
    '''
    V_survey = W_survey_marg^-1 of Shivam's run, and his per-suite weights for the install check.

    Returns
    -------
    survey_covariance   :   numpy.ndarray
                             array of shape (16, 16), covariance of Delta S (absolute, not fractional) at the 16 k
                             nodes of config.K_GRID

    weights             :   dict
                             suites (list of the 4 suite names, the order of the first axis below),
                             W_heldout (4, 16, 16) = inverse of C_fv^(-j)/h + V_survey for held-out suite j,
                             W_training (4, 16, 16) = inverse of C_fv,s/h + V_survey for suite s
    '''
    with np.load(SHIVAM_WEIGHT_FILE) as stored:
        survey_covariance = np.linalg.inv(stored["W_survey_marg"])     # Fisher matrix -> covariance
        weights = {"suites": list(stored["suites"]), "W_heldout": stored["W_heldout"],
                   "W_training": stored["W_training"]}
    survey_covariance = 0.5 * (survey_covariance + survey_covariance.T)       # symmetric to round-off
    return survey_covariance, weights


# Loaded once at import. v4_engine overwrites SURVEY_COVARIANCE with V_bcemu_flat after importing this module.
SURVEY_COVARIANCE, SHIVAM_WEIGHTS = load_survey_covariance()


def check_against_shivam(block, suite):
    '''
    Assert that the new Stage-1 and held-out covariances of one suite are the inverses of Shivam's W_training and
    W_heldout (same C_fv, same Hartlap factor, same V_survey). The test is C @ W = identity, entry by entry, to
    IDENTITY_TOLERANCE.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         block after the overwrite

    suite           ::   str
                         its suite
    '''
    index          = SHIVAM_WEIGHTS["suites"].index(suite)
    held_out_check = block.cfv @ SHIVAM_WEIGHTS["W_heldout"][index]                     # C_fit^(-j) W_heldout[j]
    stage1_check   = block.internal_covariance @ SHIVAM_WEIGHTS["W_training"][index]    # C_fit,s W_training[s]
    identity       = np.eye(len(block.cfv))
    assert np.max(np.abs(held_out_check - identity)) < IDENTITY_TOLERANCE, f"{suite}: C_fit^(-j) != W_heldout^-1"
    assert np.max(np.abs(stage1_check - identity)) < IDENTITY_TOLERANCE, f"{suite}: C_fit,s != W_training^-1"


def build_blocks_with_shear_response(cfit_build_blocks):
    '''
    Wrap the C_fit build_blocks so that every block uses V_survey in Stage 1 and in the held-out step.

    Parameters
    ----------

    cfit_build_blocks   ::   function
                             score_forms.build_blocks as installed by p_engine_cfit


    Returns
    -------
    build_blocks        :   function
                             same signature and outputs
    '''
    def build_blocks(form, redshifts):
        '''
        Build the suite blocks with the C_fit engine, then replace their survey term by SURVEY_COVARIANCE.

        Parameters
        ----------

        form                ::   core.engine.forms.Form
                                 the equation being scored

        redshifts           ::   tuple
                                 redshifts of the data, (0.0,) in the paper


        Returns
        -------
        blocks              :   dict
                                 suite -> core.engine.evidence.SuiteBlock, with internal_covariance, final_whitener
                                 and cfv overwritten

        number_scored       :   dict
                                 as returned by the wrapped build_blocks

        number_excluded     :   dict
                                 as returned by the wrapped build_blocks
        '''
        blocks, number_scored, number_excluded = cfit_build_blocks(form, redshifts)
        for suite, block in blocks.items():
            number_of_boxes  = block.y.shape[0]                                             # LH boxes of this suite
            # Stage 1 of suite s: its own C_fv,s / h plus the survey covariance (one matrix for the whole suite)
            stage1           = block.finite_volume_covariance / HARTLAP + SURVEY_COVARIANCE
            # held-out step with this suite as j: mean training-suite C_fv / h plus the survey covariance
            held_out         = block.held_out_finite_volume + SURVEY_COVARIANCE              # C_fv^(-j)/h already
            # V_survey is a covariance of absolute Delta S, so every box shares the same matrix (no 1 + S_b factor)
            per_box_held_out = np.repeat(held_out[None, :, :], number_of_boxes, axis=0)     # (n_boxes, 16, 16)

            # overwrite the only three attributes the engine reads for covariances
            block.internal_covariance = stage1
            block.final_whitener      = p_engine_cfit.PerBoxCovarianceWhitener(per_box_held_out)
            block.cfv                 = held_out
            check_against_shivam(block, suite)
        return blocks, number_scored, number_excluded

    return build_blocks


def apply():
    '''
    Install the V_survey wrapper once (on top of the C_fit engine). The installed function carries the attribute
    is_vsurvey, so a second call does nothing.
    '''
    if getattr(score_forms.build_blocks, "is_vsurvey", False):
        return
    score_forms.build_blocks = build_blocks_with_shear_response(score_forms.build_blocks)
    score_forms.build_blocks.is_p_space = True        # so base_engine's apply() leaves it alone
    score_forms.build_blocks.is_vsurvey = True


# installing at import, as p_engine_cfit does
apply()
