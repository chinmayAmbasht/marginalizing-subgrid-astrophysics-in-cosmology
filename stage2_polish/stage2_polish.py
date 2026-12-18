"""Converged Stage-2 fit: polish the engine's L-BFGS-B optimum to the true MAP.

Where this sits in the pipeline
-------------------------------
For each leave-one-suite-out fold, Stage 1 fits the coefficients of an equation to each of the three training suites
(estimates c_hat_s with covariances W_s), and Stage 2 (core/engine/stage2.py) combines them into the fold prior
N(mu, Sigma):

    c_hat_s ~ N(mu, Sigma_suite + W_s),        Sigma_suite ~ IW(nu, Psi)       (inverse-Wishart prior)

Stage 2 finds the MAP of Sigma_suite; mu is set to its closed-form generalised-least-squares (GLS) value given
Sigma. The fold prior (mu, Sigma) then enters the per-box evidence log Z of every held-out box, so an error in Stage 2
goes straight into the score of an equation.

Problem. core/engine/stage2.fit maximizes the Stage-2 posterior of Sigma_suite (inverse-Wishart prior, 3 training
suites, Cholesky parameters) with L-BFGS-B and finite-difference gradients. On some inputs it stops, reporting success,
at a point whose objective is up to ~75 nats worse than the optimum, and which point it stops at changes with
round-off of 1e-12 in its inputs. The held-out log Z({}) of a fold (the evidence with the empty set of per-box
coefficients R = {}) then moves by up to ~350 nats between platforms.

Fix. The objective, the parameterisation, the prior and the starting point are unchanged; only the optimization is
completed:
  1. the engine's own fit (unchanged);
  2. restart L-BFGS-B from its optimum until the objective improves by less than RESTART_TOLERANCE;
  3. one BFGS pass with gradient tolerance BFGS_OPTIONS["gtol"], kept only if it lowers the objective.
Checked: for T59, T09, T12, S5 and G138, every fold reaches one optimum (objective and held-out log Z({}) identical to
all printed digits) from the exact inputs and from 6 copies perturbed by 1e-12.

Inputs and outputs: none on disk; the module replaces one function in memory.

Use: import this module and call apply() before the folds are fitted (agentic_loop/v4_engine.py does this).
evidence.fit_training calls S2.fit through the module attribute, so replacing stage2.fit is enough. apply() is
idempotent.
"""
import numpy as np
from scipy.optimize import minimize

import core.engine.stage2 as stage2

#####################################################################
# Settings
#####################################################################
MAX_RESTARTS      = 50          # L-BFGS-B restarts from the previous optimum
RESTART_TOLERANCE = 1e-12       # nats: stop restarting when one restart improves the objective by less than this
# tolerances tighter than the engine's own (ftol 1e-13, gtol 1e-9 in stage2.fit)
LBFGS_OPTIONS     = {"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12}
BFGS_OPTIONS      = {"gtol": 1e-10, "maxiter": 20000}    # final pass with a dense inverse-Hessian estimate

ENGINE_FIT = stage2.fit         # the engine's original fit, kept for step 1 (v4_engine checks it was replaced)


def prior_settings(chats, Ws, Psi, nu):
    '''
    The inverse-Wishart settings stage2.fit uses when Psi and nu are not given (the engine's default prior).
    The same formulas as inside stage2.fit, so the polishing steps optimize exactly the engine's objective:
    Psi = diag(sample variance of c_hat_s over the training suites) + mean_s W_s, and nu = p + 2.

    Parameters
    ----------
    chats       :: list of np.ndarray (p,)
                    Stage-1 coefficient estimates of the training suites (Stage-2 coordinates)
    Ws          :: list of np.ndarray (p, p)
                    their covariances, including the quantisation variance
    Psi         :: np.ndarray (p, p) or None
                    IW scale; None for the engine default
    nu          :: float or None
                    IW degrees of freedom; None for the engine default p + 2

    Returns
    -------
    Psi         :: np.ndarray (p, p)
                    IW scale actually used
    nu          :: float
                    IW degrees of freedom actually used
    '''
    p = len(chats[0])                                       # number of coefficients of the equation
    if Psi is None:
        # scatter of the suite-level estimates (ddof=1: unbiased sample variance) plus the mean Stage-1 fit noise
        scatter = np.var(np.stack(chats), axis=0, ddof=1) if len(chats) > 1 else np.zeros(p)
        Psi = np.diag(scatter) + np.mean(Ws, axis=0)
    if nu is None:
        nu = p + 2
    return Psi, nu


def cholesky_parameters(Sigma):
    '''
    Sigma as the engine's parameter vector: lower-triangle Cholesky entries, log on the diagonal (stage2._unpack).
    This is the inverse of stage2._unpack: Sigma = L L^T with L lower triangular; theta holds the entries of L in
    np.tril_indices order (row by row), with each diagonal entry replaced by its logarithm, so that every real theta
    maps to a positive-definite Sigma.

    Parameters
    ----------
    Sigma       :: np.ndarray (p, p)
                    positive-definite between-suite covariance

    Returns
    -------
    theta       :: np.ndarray (p (p + 1) / 2,)
                    unconstrained parameter vector read by stage2._objective
    '''
    p = Sigma.shape[0]
    cholesky = np.linalg.cholesky(Sigma)                    # lower-triangular L with Sigma = L L^T
    theta = cholesky[np.tril_indices(p)].copy()
    # positions in theta that hold a diagonal entry of L (row == column); those are stored as log(L_ii)
    diagonal_positions = [index for index, (row, column) in enumerate(zip(*np.tril_indices(p))) if row == column]
    theta[diagonal_positions] = np.log(theta[diagonal_positions])
    return theta


def polished_fit(chats, Ws, Psi=None, nu=None):
    '''
    Stage 2 at its MAP: the engine's fit, then L-BFGS-B restarts and a final BFGS pass on the same objective.
    Same signature and return type as stage2.fit, so apply() can put it in its place.

    Parameters
    ----------
    chats       :: list of np.ndarray (p,)
                    Stage-1 coefficient estimates of the training suites
    Ws          :: list of np.ndarray (p, p)
                    their covariances, including the quantisation variance
    Psi, nu     :: as stage2.fit
                    inverse-Wishart scale and degrees of freedom; None for the engine defaults

    Returns
    -------
    result      :: stage2.Stage2Result
                    mu (GLS given Sigma), Sigma, nu, Psi, converged (engine flag), objective (polished), n_suites
    '''
    # step 1: the engine's own fit, unchanged
    chats = [np.asarray(c, float) for c in chats]
    Ws = [np.asarray(W, float) for W in Ws]
    engine_result = ENGINE_FIT(chats, Ws, Psi, nu)
    if engine_result.n_suites < 2:
        return engine_result                                # a single suite has no between-suite scatter to polish
    Psi, nu = prior_settings(chats, Ws, Psi, nu)
    p = len(chats[0])
    arguments = (chats, Ws, nu, Psi, p)                     # the extra arguments of stage2._objective(theta, ...)

    # step 2: restart L-BFGS-B from the best point so far until one restart gains less than RESTART_TOLERANCE.
    # stage2._objective is the negative log posterior of Sigma in nats (up to a constant): lower is better.
    theta = cholesky_parameters(engine_result.Sigma)
    objective = stage2._objective(theta, *arguments)
    for _ in range(MAX_RESTARTS):
        restart = minimize(stage2._objective, theta, args=arguments, method="L-BFGS-B", options=LBFGS_OPTIONS)
        improvement = objective - restart.fun               # positive when the restart found a lower objective
        if restart.fun < objective:
            theta = restart.x
            objective = restart.fun
        if improvement < RESTART_TOLERANCE:
            break

    # step 3: one BFGS pass, kept only if it lowers the objective further
    final = minimize(stage2._objective, theta, args=arguments, method="BFGS", options=BFGS_OPTIONS)
    if final.fun < objective:
        theta = final.x
        objective = final.fun

    # the fold prior at the polished optimum: Sigma from theta, then mu as the GLS mean given that Sigma
    Sigma = stage2._unpack(theta, p)
    mu = stage2._gls_mu(chats, Ws, Sigma)
    return stage2.Stage2Result(mu, Sigma, nu, Psi, engine_result.converged, float(objective), len(chats))


def apply():
    '''
    Replace stage2.fit with polished_fit (once). polished_fit carries the attribute is_polished, so a second call
    sees it and does nothing.
    '''
    if getattr(stage2.fit, "is_polished", False):
        return
    polished_fit.is_polished = True
    stage2.fit = polished_fit
