"""Correlated benchmark loss: for a box b of suite j,
    L_b = dS_b^T (C_fv,j / h)^{-1} dS_b,   h = (27 - 16 - 2)/26 (Hartlap),
with C_fv,j suite j's own engine CV covariance (empirical 16x16 over the 27 CV boxes, shrinkage 0.10 toward the diagonal).
L(set) = mean over boxes within a suite, then mean over suites. No C_disc. Replaces the diagonal sigma_k weighting.

Here dS_b = S_predicted - S_truth of box b in the 16 k bins (S = P_hydro / P_DMO - 1), and C_fv,j / h is the
finite-volume (cosmic-variance) covariance of S at CAMELS volume, from the 27 CV boxes of suite j, divided by the
Hartlap factor h so that its inverse is an unbiased estimate of the inverse covariance.

Where it sits: a helper module of the benchmark (benchmarks/bench.py imports whiten, L and H); it reads
the CV boxes of each suite through the engine's loader (core.data.suppression_io, from artifacts/data/). Nothing is
written to disk.
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

M = Path(__file__).resolve().parents[1]                              # the repository root
os.environ.setdefault("PK_NS_DIR", str(M / "cache" / "ns_Lc"))         # engine's registry/log folder (config.NS);
                                                                     # cache/ is git-ignored
sys.path.insert(0, str(M))                                           # makes core/ importable

import numpy as np

from core.common import config as C

N_CV = 27                                    # CV boxes per suite (same parameters, different initial phases)
H = (N_CV - C.N_K - 2) / (N_CV - 1)          # Hartlap factor (27 - 16 - 2) / 26 = 9/26 for 16 k bins


@lru_cache(maxsize=None)
def cfv(suite):
    '''
    The engine's finite-volume covariance C_fv of one suite: the empirical covariance of S over its 27 CV boxes,
    shrunk 10% toward its diagonal (core.engine.cov.cfv at one redshift). Computed once per suite (cached).

    Parameters
    ----------

    suite           ::   str
                         IllustrisTNG, SIMBA, Astrid or Swift-EAGLE


    Returns
    -------
    covariance      :   numpy.ndarray
                         array of shape (16, 16), without the Hartlap factor
    '''
    from core.data import suppression_io as IO
    from core.engine import cov as CV
    # the CV set's S (27, 16); require_valid=False keeps every CV box (no cut on D or f_b); n_z = 1 (z = 0 only)
    return np.asarray(CV.cfv(IO.load(suite, "CV", require_valid=False).y, 1)["C"], float)


@lru_cache(maxsize=None)
def whitener(suite):
    """Matrix Wm with Wm @ d = whitened residual, so |Wm d|^2 = d^T (C/h)^{-1} d.

    With C / h = L L^T (Cholesky), Wm = L^-1: then |L^-1 d|^2 = d^T (L L^T)^-1 d. Computed once per suite (cached).

    Parameters
    ----------

    suite           ::   str
                         the suite whose C_fv is used


    Returns
    -------
    Wm              :   numpy.ndarray
                         array of shape (16, 16), the inverse Cholesky factor of C_fv / h
    """
    Lc = np.linalg.cholesky(cfv(suite) / H)
    return np.linalg.inv(Lc)


def whiten(d, suite):
    '''
    Whitened residuals of several boxes of one suite.

    Parameters
    ----------

    d               ::   numpy.ndarray
                         array of shape (n_boxes, 16), residuals dS, one box per row

    suite           ::   str
                         the suite whose C_fv / h whitens them


    Returns
    -------
    whitened        :   numpy.ndarray
                         array of shape (n_boxes, 16), rows Wm @ d_b (written as d @ Wm^T for all rows at once)
    '''
    return d @ whitener(suite).T


def L_boxes(pred, y, suite):
    '''
    The correlated loss L_b of every box of one suite.

    Parameters
    ----------

    pred            ::   numpy.ndarray
                         array of shape (n_boxes, 16), predicted S

    y               ::   numpy.ndarray
                         array of shape (n_boxes, 16), true S

    suite           ::   str
                         the suite the boxes belong to


    Returns
    -------
    losses          :   numpy.ndarray
                         1d array of shape (n_boxes,), dS_b^T (C_fv,j / h)^-1 dS_b
    '''
    r = whiten(pred - y, suite)
    return np.sum(r * r, axis=1)                   # squared norm of each whitened row


def L(pred, y, suite):
    '''
    The suite loss: the mean of L_b over the boxes whose truth and prediction are finite in every k bin.

    Parameters
    ----------

    pred            ::   numpy.ndarray
                         array of shape (n_boxes, 16), predicted S

    y               ::   numpy.ndarray
                         array of shape (n_boxes, 16), true S

    suite           ::   str
                         the suite the boxes belong to


    Returns
    -------
    loss            :   float
                         mean L_b over the usable boxes (dimensionless)
    '''
    m = np.isfinite(y).all(axis=1) & np.isfinite(pred).all(axis=1)      # usable boxes
    return float(np.mean(L_boxes(pred[m], y[m], suite)))
