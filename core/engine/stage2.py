"""
Stage 2: the fold prior -- population mean mu and between-suite covariance Sigma of the coefficients.

Each training suite s contributes its Stage 1 posterior (c_hat_s, W_s). The suites are treated as draws from a
population:

    c_hat_s ~ N(mu, Sigma_suite + W_s),
    Sigma_suite ~ IW(nu = p + 2, Psi = diag(var_s c_hat_s, ddof=1) + mean_s W_s)

IW is an inverse-Wishart prior on Sigma_suite; its scale Psi comes from the training suites only (their scatter plus
their mean fit noise), never from the held-out suite. Sigma_suite is found by MAP (Cholesky-parameterised, L-BFGS,
deterministic start); mu is the closed-form generalized-least-squares (GLS) solution given Sigma. Off-diagonals
retained. Each fold has only three training suites, too few to determine a covariance alone; the prior regularizes it.

The result (mu, Sigma) is the fold prior N(mu, Sigma) of the paper, under which each held-out box marginalizes its
coefficients.

Used by: core/engine/evidence.py (fit_training), core/engine/scoring.py, stage2_polish/ and the per-box engines.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Stage2Result:
    """
    Fold prior from Stage 2.

    Attributes
    ----------
    mu          ::  numpy.ndarray
                    (p,) population mean, Stage-2 coordinates (log10 for log-spaced coefficients)

    Sigma       ::  numpy.ndarray
                    (p, p) between-suite covariance (MAP)

    nu          ::  float
                    inverse-Wishart degrees of freedom

    Psi         ::  numpy.ndarray
                    (p, p) inverse-Wishart scale matrix

    converged   ::  bool
                    L-BFGS-B success flag

    objective   ::  float
                    minimized negative log posterior (up to constants)

    n_suites    ::  int
                    number of suites that entered
    """
    mu: np.ndarray
    Sigma: np.ndarray
    nu: float
    Psi: np.ndarray
    converged: bool
    objective: float
    n_suites: int


def quantization_var(form, n_lin: int) -> np.ndarray:
    """
    Grid quantisation variance (du^2/12) per nonlinear coordinate; zero for linear coefficients.
    A discrete grid cannot resolve a coefficient below its node spacing, so this variance (that of a uniform
    distribution of width du, the mean node spacing in Stage-2 coordinates) is added to each W_s.

    Parameters
    ----------
    form        ::  Form
                    the equation

    n_lin       ::  int
                    number of linear coefficients (they come first in the coefficient vector)

    Returns
    -------
    q           ::  numpy.ndarray
                    (n_lin + n_nl,) variances; zeros for the linear part
    """
    q = np.zeros(n_lin + len(form.nl))
    for i, c in enumerate(form.nl):
        u = form.nl[c].to_coord(form.nl[c].nodes())
        q[n_lin + i] = (np.mean(np.diff(u)) ** 2) / 12.0
    return q


def _gls_mu(chats, Ws, Sigma):
    """
    GLS mean given Sigma: mu = (sum_s Pi_s)^-1 sum_s Pi_s c_hat_s with Pi_s = (Sigma + W_s)^-1.

    Parameters
    ----------
    chats       ::  list of numpy.ndarray
                    (p,) Stage 1 posterior means, one per suite

    Ws          ::  list of numpy.ndarray
                    (p, p) Stage 1 posterior covariances, one per suite

    Sigma       ::  numpy.ndarray
                    (p, p) between-suite covariance

    Returns
    -------
    mu          ::  numpy.ndarray
                    (p,) population mean
    """
    A = 0; b = 0
    for c, W in zip(chats, Ws):
        Pi = np.linalg.inv(Sigma + W)
        A = A + Pi; b = b + Pi @ c
    return np.linalg.solve(A, b)


def _unpack(theta, p):
    """
    Build Sigma = L L^T from its unconstrained parameter vector.

    theta holds the lower triangle of L, row by row, with the log of the diagonal entries; exponentiating the diagonal
    keeps L invertible, so Sigma is always positive definite.

    Parameters
    ----------
    theta       ::  numpy.ndarray
                    (p (p + 1) / 2,) parameters

    p           ::  int
                    dimension

    Returns
    -------
    Sigma       ::  numpy.ndarray
                    (p, p)
    """
    L = np.zeros((p, p))
    L[np.tril_indices(p)] = theta
    L[np.diag_indices(p)] = np.exp(L[np.diag_indices(p)])
    return L @ L.T


def _objective(theta, chats, Ws, nu, Psi, p):
    """
    Negative log posterior of Sigma (mu profiled out at its GLS value), up to constants.

    log posterior = sum_s log N(c_hat_s | mu, Sigma + W_s)                      (likelihood)
                    - (nu + p + 1)/2 log det Sigma - 1/2 tr(Psi Sigma^-1)        (inverse-Wishart prior)

    Parameters
    ----------
    theta       ::  numpy.ndarray
                    Cholesky parameters of Sigma (see _unpack)

    chats       ::  list of numpy.ndarray
                    Stage 1 posterior means

    Ws          ::  list of numpy.ndarray
                    Stage 1 posterior covariances (plus quantization variance)

    nu          ::  float
                    inverse-Wishart degrees of freedom

    Psi         ::  numpy.ndarray
                    (p, p) inverse-Wishart scale

    p           ::  int
                    dimension

    Returns
    -------
    value       ::  float
                    the negative log posterior; 1e300 if a matrix is not positive definite or the value is not finite
    """
    S = _unpack(theta, p)
    try:
        mu = _gls_mu(chats, Ws, S)
        val = 0.0
        # Gaussian likelihood of each suite's c_hat: -1/2 log det(S + W) - 1/2 r^T (S + W)^-1 r via Cholesky
        for c, W in zip(chats, Ws):
            Lt = np.linalg.cholesky(S + W)
            r = np.linalg.solve(Lt, c - mu)
            val += -np.sum(np.log(np.diag(Lt))) - 0.5 * r @ r
        # inverse-Wishart log density; sum log diag(Ls) = 1/2 log det S, and Li^T Li = S^-1
        Ls = np.linalg.cholesky(S)
        Li = np.linalg.inv(Ls)
        val += -(nu + p + 1) * np.sum(np.log(np.diag(Ls))) - 0.5 * np.trace(Psi @ Li.T @ Li)
    except np.linalg.LinAlgError:
        return 1e300
    return -val if np.isfinite(val) else 1e300


def fit(chats, Ws, Psi=None, nu=None) -> Stage2Result:
    """
    Fit the fold prior (mu, Sigma) to the Stage 1 posteriors of the training suites.

    Parameters
    ----------
    chats       ::  list of numpy.ndarray
                    (p,) Stage 1 posterior mean of each training suite

    Ws          ::  list of numpy.ndarray
                    (p, p) Stage 1 posterior covariance of each training suite (with the quantization variance added)

    Psi         ::  numpy.ndarray or None
                    inverse-Wishart scale; None means diag(variance of the c_hat over suites, ddof=1) + mean W

    nu          ::  float or None
                    inverse-Wishart degrees of freedom; None means p + 2

    Returns
    -------
    result      ::  Stage2Result
    """
    chats = [np.asarray(c, float) for c in chats]
    Ws = [np.asarray(W, float) for W in Ws]
    p = len(chats[0])
    if Psi is None:   # training-suite scatter + fit noise; never the held-out suite
        scat = np.var(np.stack(chats), axis=0, ddof=1) if len(chats) > 1 else np.zeros(p)
        Psi = np.diag(scat) + np.mean(Ws, axis=0)
    nu = p + 2 if nu is None else nu
    assert np.all(np.linalg.eigvalsh(Psi) > 0), "IW scale Psi must be positive definite"

    # deterministic starting point: S0 = diag(scatter of the c_hat) + Psi, written as Cholesky parameters
    S0 = np.diag(np.var(np.stack(chats), axis=0, ddof=1) if len(chats) > 1 else np.diag(Psi)) + Psi
    L0 = np.linalg.cholesky(S0)
    th0 = L0[np.tril_indices(p)].copy()
    # positions of the diagonal entries within the row-by-row lower triangle; they are stored as logs
    di = [i for i, (r, c) in enumerate(zip(*np.tril_indices(p))) if r == c]
    th0[di] = np.log(th0[di])

    # MAP of Sigma, then the GLS mean at that Sigma
    res = minimize(_objective, th0, args=(chats, Ws, nu, Psi, p), method="L-BFGS-B",
                   options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-9})
    S = _unpack(res.x, p)
    return Stage2Result(_gls_mu(chats, Ws, S), S, nu, Psi, bool(res.success), float(res.fun), len(chats))
