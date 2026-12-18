"""The P-space benchmark loss and the P-space finite-volume covariance C_frac.

For a held-out box b of suite j:

    P_model,b(k) = P_DMO,b(k) * (1 + S_model,b(k))                       the model is the power spectrum itself
    dP_b         = P_model,b - P_hydro,b = P_DMO,b * dS_b                 residual in P
    L_P,b        = dP_b^T  (C_P,b / h)^-1  dP_b                           the loss
    C_P,b        = diag(P_DMO,b)  C_frac,j  diag(P_DMO,b)                 per-box covariance of P

C_frac,j is the covariance of P_hydro / <P_hydro> over the 27 CV boxes of suite j. It is the finite-volume covariance of
P_hydro, with the sample variance kept: in S that variance cancels, because hydro and DMO share initial conditions.
It is shrunk 10 % toward its diagonal (the same rule as the engine's C_fv), and h = (27 - 16 - 2) / 26 is the Hartlap
factor (dividing C by h multiplies its inverse by h < 1, which corrects the bias of the inverse of a covariance
estimated from 27 samples in 16 dimensions). There is no model-discrepancy term (C_disc).

Since dP_b = P_DMO,b dS_b, the P_DMO factors cancel and L_P,b = dS_b^T (C_frac,j / h)^-1 dS_b exactly. The fits
therefore use that S form. The module has the same functions as finite_volume_loss/Lcorr.py (H, cfv, whiten, L_boxes, L), so
code written for Lcorr can take it in its place. L_boxes_P computes the P form explicitly, as a check.

Survey volume. At the CAMELS volume, (25 Mpc/h)^3, sigma_P/P is 0.2-0.5, so every model sits inside
sample variance. The environment variable PSPACE_SURVEY_SIDE sets the side L_survey in Mpc/h of a survey volume
V = L_survey^3. C_frac is then multiplied by V_CAMELS / V_survey, the Gaussian 1/V scaling, which ignores super-sample and
non-Gaussian terms. If the variable is unset, the CAMELS volume is used. Every output file name carries the volume tag,
e.g. "_V1000" for (1000 Mpc/h)^3; there is no tag at the CAMELS volume.

Pipeline position:
  * input  : pspace/data/pk_z000_16bins.h5 (the 27 CV spectra per suite, through pspace/pk_data.py);
  * readers: base_engine/p_engine/patch.py (which sets PSPACE_SURVEY_SIDE = 1000 and uses C_frac / h) and
             cfit_engine/p_engine_cfit.py (HARTLAP).

Run the self-test (CAMELS volume only):  python -m pspace.LP
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

# The repository root (the parent of pspace/), put first on the import path so that `core` can be imported when this
# file is run directly.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np

import core.common.config as config

#####################################################################
# Settings
#####################################################################
N_CV_BOXES = 27                               # CV boxes per suite (fiducial parameters, different initial conditions)
# Hartlap factor h = (n - p - 2) / (n - 1) with n = 27 samples and p = 16 k-bins: h = 9/26 ~ 0.346.
# Note that config.HARTLAP_FACTOR is the reciprocal, 26/9; here the covariance is divided by h, i.e. inflated by 26/9.
HARTLAP = (N_CV_BOXES - config.N_K - 2) / (N_CV_BOXES - 1)
H = HARTLAP                                   # the name finite_volume_loss/Lcorr.py uses
CAMELS_BOX_SIDE = 25.0                        # Mpc/h


def survey_box_side():
    """Side of the survey volume in Mpc/h (default: the CAMELS box itself).

    Returns
    -------
    side        :   float
                     L_survey in Mpc/h, from the environment variable PSPACE_SURVEY_SIDE (default 25)
    """
    return float(os.environ.get("PSPACE_SURVEY_SIDE", CAMELS_BOX_SIDE))


def volume_factor():
    """V_CAMELS / V_survey: the factor that multiplies the CAMELS covariance of P.

    A Gaussian power-spectrum variance scales as 1 / (number of modes) ~ 1 / V, hence (L_CAMELS / L_survey)^3.
    For L_survey = 1000 Mpc/h this is (25 / 1000)^3 = 1.5625e-5.

    Returns
    -------
    factor      :   float
                     (CAMELS_BOX_SIDE / survey_box_side())^3, dimensionless
    """
    return (CAMELS_BOX_SIDE / survey_box_side()) ** 3


def volume_tag():
    """'' at the CAMELS volume, else e.g. '_V1000' for a (1000 Mpc/h)^3 survey.

    Returns
    -------
    tag         :   str
                     suffix that output file names carry, so results at different volumes never overwrite each other
    """
    side = survey_box_side()
    return "" if side == CAMELS_BOX_SIDE else f"_V{side:g}"


def tagged(path):
    """The same path with the volume tag inserted before the suffix (losses.json -> losses_V1000.json).

    Parameters
    ----------

    path        ::   str or pathlib.Path
                     output path without a volume tag


    Returns
    -------
    tagged_path :   pathlib.Path
                     the path with volume_tag() appended to its stem
    """
    path = Path(path)
    return path.with_name(path.stem + volume_tag() + path.suffix)


@lru_cache(maxsize=None)
def fractional_covariance(suite):
    """C_frac: shrunk 16x16 covariance of P_hydro / <P_hydro> over the suite's 27 CV boxes, rescaled to the survey
    volume.

    The result is cached per suite. Because the volume factor is read when the function first runs for a suite,
    PSPACE_SURVEY_SIDE must be set before the first call (base_engine/p_engine/patch.py sets it in apply()).

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name (e.g. "IllustrisTNG")


    Returns
    -------
    covariance  :   numpy.ndarray
                     array of shape (16, 16): C_frac,j * (V_CAMELS / V_survey), dimensionless (a covariance of
                     fractional residuals dP / P, equivalently of dS since dP / P_DMO = dS)
    """
    import core.engine.cov as engine_covariance
    from pspace.pk_data import cv_spectra

    # Fractional power of each CV box: P_hydro divided by the mean P_hydro of the 27 CV boxes, shape (27, 16).
    p_hydro_cv, _ = cv_spectra(suite)
    fractional_power = p_hydro_cv / p_hydro_cv.mean(axis=0)
    # engine_covariance.cfv at one redshift = empirical covariance followed by the 10 % shrinkage toward the diagonal
    camels_covariance = np.asarray(engine_covariance.cfv(fractional_power, 1)["C"], float)
    return camels_covariance * volume_factor()


def cfv(suite):
    """Lcorr-compatible name: the covariance (of the fractional residual dS) that this loss whitens with.

    Note that, unlike Lcorr.cfv, this is C_frac (the covariance of P_hydro, sample variance kept), not the engine's
    C_fv of S; the Hartlap factor is applied later, in whitening_matrix.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name


    Returns
    -------
    covariance  :   numpy.ndarray
                     array of shape (16, 16), fractional_covariance(suite)
    """
    return fractional_covariance(suite)


@lru_cache(maxsize=None)
def whitening_matrix(suite):
    """Matrix W with |W d|^2 = d^T (C_frac / h)^-1 d.

    With the Cholesky factorisation C_frac / h = L L^T, W = L^-1, because d^T (L L^T)^-1 d = |L^-1 d|^2.

    Parameters
    ----------

    suite           ::   str
                         CAMELS suite name


    Returns
    -------
    whitener        :   numpy.ndarray
                         array of shape (16, 16), lower triangular
    """
    cholesky_factor = np.linalg.cholesky(fractional_covariance(suite) / HARTLAP)
    return np.linalg.inv(cholesky_factor)


def whiten(residuals, suite):
    """Whiten fractional residuals dS (n_boxes, 16), one row per box.

    Parameters
    ----------

    residuals   ::   numpy.ndarray
                     array of shape (n_boxes, 16), dS = S_model - S_true per box

    suite       ::   str
                     suite whose C_frac is used


    Returns
    -------
    whitened    :   numpy.ndarray
                     array of shape (n_boxes, 16); row b is W dS_b (rows times W^T is W applied to each row)
    """
    return residuals @ whitening_matrix(suite).T


def L_boxes(predicted_suppression, true_suppression, suite):
    """L_P for each box, computed in the equivalent S form.

    Parameters
    ----------

    predicted_suppression   ::   numpy.ndarray
                                 array of shape (n_boxes, 16), S_model

    true_suppression        ::   numpy.ndarray
                                 array of shape (n_boxes, 16), S of the simulation

    suite                   ::   str
                                 suite whose C_frac is used


    Returns
    -------
    losses                  :   numpy.ndarray
                                 1d array of length n_boxes: dS_b^T (C_frac / h)^-1 dS_b
    """
    whitened = whiten(predicted_suppression - true_suppression, suite)
    return np.sum(whitened ** 2, axis=1)


def L(predicted_suppression, true_suppression, suite):
    """Mean L_P over the boxes of one suite where both prediction and truth are finite.

    Parameters
    ----------

    predicted_suppression   ::   numpy.ndarray
                                 array of shape (n_boxes, 16), S_model (NaN rows are skipped)

    true_suppression        ::   numpy.ndarray
                                 array of shape (n_boxes, 16), S of the simulation (NaN rows are skipped)

    suite                   ::   str
                                 suite whose C_frac is used


    Returns
    -------
    mean_loss               :   float
                                 mean over usable boxes of dS_b^T (C_frac / h)^-1 dS_b
    """
    # A box is used only if all 16 bins of both arrays are finite.
    usable = np.isfinite(true_suppression).all(axis=1) & np.isfinite(predicted_suppression).all(axis=1)
    return float(np.mean(L_boxes(predicted_suppression[usable], true_suppression[usable], suite)))


def L_boxes_P(predicted_power, true_power, dmo_power, suite):
    """L_P for each box, computed explicitly in P with the per-box covariance C_P,b.

    Parameters
    ----------

    predicted_power     ::   numpy.ndarray
                             array of shape (n_boxes, 16), P_model in (Mpc/h)^3

    true_power          ::   numpy.ndarray
                             array of shape (n_boxes, 16), P_hydro in (Mpc/h)^3

    dmo_power           ::   numpy.ndarray
                             array of shape (n_boxes, 16), P_DMO in (Mpc/h)^3

    suite               ::   str
                             suite whose C_frac is used


    Returns
    -------
    losses              :   numpy.ndarray
                             1d array of length n_boxes: dP_b^T (C_P,b / h)^-1 dP_b
    """
    inverse_fractional = np.linalg.inv(fractional_covariance(suite) / HARTLAP)
    losses = np.empty(len(true_power))
    for box in range(len(true_power)):
        residual = predicted_power[box] - true_power[box]
        # C_P,b = diag(P_DMO) C diag(P_DMO), so C_P,b^-1 = diag(1/P_DMO) C^-1 diag(1/P_DMO): element [k, k'] of C^-1
        # divided by P_DMO(k) P_DMO(k'), which is the outer-product division below. Units: (Mpc/h)^-6.
        inverse_cp_box = inverse_fractional / np.outer(dmo_power[box], dmo_power[box])
        losses[box] = residual @ inverse_cp_box @ residual
    return losses


def self_test():
    """Check the loss on a simple baseline prediction, built from the data in the repository:
    1. the explicit P form equals the S form;
    2. putting C_fv in place of C_frac on this code path reproduces finite_volume_loss/Lcorr.py exactly.
    It also prints how much larger the P covariance is than C_fv at the lowest and highest k.

    The baseline predicts, for every LH box of a suite, the mean S of that suite's boxes (no halo observables). Both
    checks are identities that hold for any prediction, so a baseline is enough to test the code.

    Returns
    -------
    None
    """
    # Imported here, not at the top, so that importing this module does not load the S-space loss and its settings.
    from finite_volume_loss import Lcorr as old_loss
    import pspace.pk_data as pk_data

    for suite in config.SUITES:
        # P_hydro, P_DMO and the engine's S of the scored LH boxes, each of shape (n_boxes, 16); S may hold NaN
        p_hydro, p_dmo, true_suppression = pk_data.lh_spectra(suite)
        mean_suppression = np.nanmean(true_suppression, axis=0)                      # (16,)
        baseline = np.broadcast_to(mean_suppression, true_suppression.shape)         # (n_boxes, 16)
        usable = np.isfinite(true_suppression).all(axis=1)

        # Check 1: the loss computed in P with C_P,b equals the loss computed in S with C_frac (ratio - 1 ~ 0).
        predicted_power = p_dmo[usable] * (1 + baseline[usable])
        loss_p_form = L_boxes_P(predicted_power, p_hydro[usable], p_dmo[usable], suite)
        loss_s_form = L_boxes(baseline[usable], true_suppression[usable], suite)
        p_vs_s = np.max(np.abs(loss_p_form / loss_s_form - 1))

        # Check 2: the same whitening code, fed with Lcorr's C_fv / h, gives back Lcorr's loss.
        cfv_whitener = np.linalg.inv(np.linalg.cholesky(old_loss.cfv(suite) / old_loss.H))
        whitened_with_cfv = (baseline[usable] - true_suppression[usable]) @ cfv_whitener.T
        loss_with_cfv = np.mean(np.sum(whitened_with_cfv ** 2, axis=1))
        old_loss_value = old_loss.L(baseline, true_suppression, suite)
        reproduction = abs(loss_with_cfv / old_loss_value - 1)

        # sigma_frac / sigma_fv per bin: how much larger the P-space error is than the S-space error of C_fv.
        ratio = np.sqrt(np.diag(fractional_covariance(suite)) / np.diag(old_loss.cfv(suite)))
        print(f"{suite:13s} P vs S form: {p_vs_s:.1e}  Lcorr reproduced: {reproduction:.1e}  "
              f"L_P(baseline) = {loss_s_form.mean():8.2f}  L_S(baseline) = {old_loss_value:8.2f}  "
              f"sigma_frac/sigma_fv: lowest k {ratio[0]:.0f}, highest k {ratio[-1]:.1f}")
        assert p_vs_s < 1e-8 and reproduction < 1e-10


if __name__ == "__main__":
    assert volume_tag() == "", "the self-test compares with the CAMELS-volume loss; unset PSPACE_SURVEY_SIDE"
    self_test()
