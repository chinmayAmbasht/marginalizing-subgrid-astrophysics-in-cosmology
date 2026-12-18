"""
Held-out predictive evidence log Z_cross: how well the fold prior predicts a held-out suite.

Per fold j:  Stage 1 + C_disc (2 alternations) on training suites only -> Stage 2 (mu, Sigma)
             Z_pred,j(R) = int N(c_R | mu_R, Sigma_RR) prod_b L_jb(c_R, c_-R(c_R); C_fv,j + C_disc) dc_R
The box product sits INSIDE the integral: all boxes of the held-out suite share one c_R (the shared-coefficient score
log Z_cross; the paper's headline per-box evidence, where each box marginalizes its own c_R, is built on these
functions in perbox_evidence/ and agentic_loop/). R is the marginalization set: the coefficients integrated over;
the others, c_-R, sit at their conditional mean given c_R under N(mu, Sigma).
Nothing is fitted, profiled or argmax'd on the held-out suite except the quadrature centring (`_adaptive_center`),
a numerical device whose location is never stored.

The integral over c_R (|R| <= 5) is done by Gauss-Hermite quadrature on a Gaussian fitted to the integrand around its
peak (a Laplace approximation used only to place the nodes); convergence is checked by repeating with 4 more nodes.

Used by: core/engine/scoring.py, core/engine/chi2.py, core/run/score_forms.py and the per-box engines.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import stage1 as S1
from . import stage2 as S2
from .cov import c_disc
from .par import pmap
from ..common import config as C
from .stage1 import BlockWhitener, Whitener, LOG2PI

N_ALTERNATIONS = 2                                 # C_disc re-estimations between Stage 1 rounds (3 Stage 1 rounds)
QUAD_NODES = {1: 17, 2: 17, 3: 13, 4: 9, 5: 7}     # Gauss-Hermite nodes per dimension for each |R|; checked at +4
QUAD_CONV_TOL = 0.01                               # nats


@dataclass
class SuiteBlock:
    """
    Scored boxes of one suite (LH, D_valid, features finite) plus its C_fv.

    Attributes
    ----------
    name        ::  str
                    suite name

    obs         ::  dict
                    feature name -> array (n_box,) or (n_box, n_z), only the features the form uses

    y           ::  numpy.ndarray
                    (n_box, n_y) targets S(k)

    mask        ::  numpy.ndarray
                    (n_box, n_y) bool availability

    cfv         ::  numpy.ndarray
                    (n_y, n_y) finite-volume covariance of the suite
    """
    name: str
    obs: dict
    y: np.ndarray
    mask: np.ndarray
    cfv: np.ndarray


@dataclass
class FoldFit:
    """
    Everything fitted on the training suites of one leave-one-suite-out fold.

    Attributes
    ----------
    held_out        ::  str or None
                        the held-out suite (None for fits that hold nothing out)

    training        ::  list[str]
                        the training suites

    s1              ::  dict
                        training suite -> Stage1Result of the final round

    cdisc           ::  numpy.ndarray
                        (n_y, n_y) diagonal C_disc used in the final round

    s2              ::  Stage2Result
                        the fold prior (mu, Sigma)

    coeff_order     ::  list[str]
                        coefficient names in the order of mu

    cdisc_history   ::  list
                        diagonal of C_disc after each alternation
    """
    held_out: object
    training: list
    s1: dict                     # suite -> Stage1Result (final round)
    cdisc: np.ndarray
    s2: S2.Stage2Result
    coeff_order: list
    cdisc_history: list = field(default_factory=list)


def fit_training(form, blocks: dict, training: list, redshifts, held_out=None) -> FoldFit:
    """
    Fit the fold prior on the training suites: Stage 1 with C_disc alternation, then Stage 2.

    Round 0 fits Stage 1 with C_fit = C_fv; C_disc is then estimated from the MAP residuals and Stage 1 is refitted
    with C_fit = C_fv + C_disc, N_ALTERNATIONS times. The final Stage 1 posteriors (plus the grid quantization
    variance) go into Stage 2.

    Parameters
    ----------
    form        ::  Form
                    the equation

    blocks      ::  dict
                    suite -> SuiteBlock (must contain every training suite)

    training    ::  list[str]
                    training suites

    redshifts   ::  sequence of float
                    redshift blocks

    held_out    ::  str or None
                    held-out suite, passed on for the leakage checks of c_disc

    Returns
    -------
    fold        ::  FoldFit
    """
    ny = next(iter(blocks.values())).y.shape[1]
    Cd = np.zeros((ny, ny))
    hist = []
    for it in range(N_ALTERNATIONS + 1):
        # Stage 1 of every training suite with the current C_disc (suites are independent -> pmap)
        s1 = dict(zip(training, pmap(lambda s: S1.run(form, blocks[s].obs, blocks[s].y, blocks[s].cfv + Cd, redshifts,
                                                      blocks[s].mask), list(training))))   # suites independent
        if it == N_ALTERNATIONS:
            break
        # re-estimate C_disc from the residuals at each suite's MAP node
        res = {s: S1.residuals_at(form, blocks[s].obs, blocks[s].y, redshifts, s1[s].map_coeffs) for s in training}
        if C.CFV_MODE == "blockdiag":        # masked blocks never enter C_disc
            res = {s: np.where(blocks[s].mask, r, np.nan) for s, r in res.items()}
        Cd = c_disc(res, {s: np.diag(blocks[s].cfv) for s in training}, training, held_out)
        hist.append(np.diag(Cd).copy())
    # Stage 2 on the final Stage 1 posteriors, each W_s widened by the grid quantization variance
    order = s1[training[0]].coeff_order
    q = S2.quantization_var(form, len(form.lin))
    chats = [s1[s].c_hat for s in training]
    Ws = [s1[s].W + np.diag(q) for s in training]
    s2 = S2.fit(chats, Ws)
    return FoldFit(held_out, list(training), s1, Cd, s2, order, hist)


def to_native(form, order, u):
    """
    Coefficient vector in Stage-2 coordinates -> dict in native units.

    Parameters
    ----------
    form        ::  Form
                    the equation

    order       ::  list[str]
                    coefficient names in the order of u

    u           ::  numpy.ndarray
                    coefficient vector (log10 for log-spaced nonlinear coefficients)

    Returns
    -------
    coeffs      ::  dict
                    name -> value in native units
    """
    d = {}
    for name, v in zip(order, u):
        d[name] = form.nl[name].from_coord(v) if name in form.nl else v
    return d


def make_loglik(form, block: SuiteBlock, Cpred, redshifts):
    """
    Build the log-likelihood of a whole suite block as a function of the coefficients.

    log L(c) = sum_b log N(y_b | S_pred,b(c), C_pred) over the boxes and their valid entries.

    Parameters
    ----------
    form        ::  Form
                    the equation

    block       ::  SuiteBlock
                    the boxes to evaluate

    Cpred       ::  numpy.ndarray
                    (n_y, n_y) covariance of one box, here C_fv + C_disc

    redshifts   ::  sequence of float
                    redshift blocks

    Returns
    -------
    ll          ::  callable
                    ll(coeffs: dict of native values) -> float, nats; -inf where the prediction is undefined
    """
    nb, ny = block.y.shape
    if C.CFV_MODE == "blockdiag":
        # block-diagonal Cpred, ragged blocks: each box contributes only its valid z-blocks
        wt = BlockWhitener(Cpred, C.N_K, block.mask)
        const = -0.5 * wt.N * LOG2PI - 0.5 * wt.logdet_boxes
        valid = block.mask
    else:
        wt = Whitener(Cpred)
        const = -0.5 * nb * ny * LOG2PI - 0.5 * nb * wt.logdet
        valid = None
    # whiten the data once; each call then whitens only the prediction
    yw = wt.w(block.y)

    def ll(coeffs: dict) -> float:
        '''
        Log-likelihood of the block at given coefficients.

        Parameters
        ----------
        coeffs      ::  dict
                        every coefficient, native units

        Returns
        -------
        log_L       ::  float
                        nats; -inf if the prediction overflows or is not finite on a valid entry
        '''
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                pred = form.predict(block.obs, redshifts, coeffs)
        except (OverflowError, ZeroDivisionError):
            return -np.inf                     # undefined prediction (Python-float overflow): excluded, never repaired
        if not np.all(np.isfinite(pred if valid is None else pred[valid])):
            return -np.inf                     # undefined prediction: excluded, never repaired
        r = yw - wt.w(pred)
        return const - 0.5 * float(np.einsum("by,by->", r, r))
    return ll


def conditional(mu, Sigma, R_idx):
    """
    Return (mu_R, Sigma_RR, function c_R -> full vector with c_-R at its conditional mean).

    For a Gaussian N(mu, Sigma) split into R and its complement O:
        E[c_O | c_R] = mu_O + Sigma_OR Sigma_RR^-1 (c_R - mu_R).

    Parameters
    ----------
    mu          ::  numpy.ndarray
                    (p,) mean

    Sigma       ::  numpy.ndarray
                    (p, p) covariance

    R_idx       ::  list[int]
                    indices of the marginalized coefficients

    Returns
    -------
    muR         ::  numpy.ndarray
                    (|R|,) marginal mean of c_R

    SRR         ::  numpy.ndarray
                    (|R|, |R|) marginal covariance of c_R

    full        ::  callable
                    full(c_R) -> (p,) vector with c_R in place and c_O at its conditional mean
    """
    p = len(mu)
    R = np.array(R_idx, int)
    O = np.array([i for i in range(p) if i not in set(R_idx)], int)
    muR, SRR = mu[R], Sigma[np.ix_(R, R)]
    if len(O) and len(R):
        B = Sigma[np.ix_(O, R)] @ np.linalg.inv(SRR)      # regression matrix Sigma_OR Sigma_RR^-1
    else:
        B = np.zeros((len(O), len(R)))

    def full(cR):
        '''
        Complete c_R to the full coefficient vector.

        Parameters
        ----------
        cR          ::  numpy.ndarray
                        (|R|,) values of the marginalized coefficients

        Returns
        -------
        c           ::  numpy.ndarray
                        (p,) full vector, Stage-2 coordinates
        '''
        c = np.empty(p)
        c[R] = cR
        if len(O):
            c[O] = mu[O] + (B @ (np.asarray(cR) - muR) if len(R) else 0.0)
        return c
    return muR, SRR, full


def conditional_precision_route(mu, Sigma, R_idx, cR):
    """
    Independent route (precision matrix) to the same conditional mean, used to cross-check `conditional`.

    With Lambda = Sigma^-1: E[c_O | c_R] = mu_O - Lambda_OO^-1 Lambda_OR (c_R - mu_R).

    Parameters
    ----------
    mu          ::  numpy.ndarray
                    (p,) mean

    Sigma       ::  numpy.ndarray
                    (p, p) covariance

    R_idx       ::  list[int]
                    indices of the marginalized coefficients

    cR          ::  numpy.ndarray
                    (|R|,) values of the marginalized coefficients

    Returns
    -------
    c           ::  numpy.ndarray
                    (p,) full vector
    """
    p = len(mu)
    R = np.array(R_idx, int); O = np.array([i for i in range(p) if i not in set(R_idx)], int)
    Lam = np.linalg.inv(Sigma)
    c = np.empty(p); c[R] = cR
    c[O] = mu[O] - np.linalg.solve(Lam[np.ix_(O, O)], Lam[np.ix_(O, R)] @ (np.asarray(cR) - mu[R]))
    return c


def _log_gauss(x, m, S):
    """
    Log density of a multivariate normal N(m, S) at x.

    Parameters
    ----------
    x           ::  numpy.ndarray
                    (d,) point

    m           ::  numpy.ndarray
                    (d,) mean

    S           ::  numpy.ndarray
                    (d, d) covariance

    Returns
    -------
    log_density ::  float
                    nats
    """
    d = x - m
    sgn, ld = np.linalg.slogdet(S)
    return -0.5 * (len(m) * LOG2PI + ld + d @ np.linalg.solve(S, d))


def _adaptive_center(logf, x0, scale):
    """
    Laplace centring for the quadrature only. Returns (centre, covariance) of a Gaussian proposal.

    The peak of logf is found with BFGS from x0; the Hessian of -logf at the peak is estimated by central finite
    differences with step 1e-4 * scale; its inverse is the proposal covariance. Non-positive Hessian eigenvalues are
    replaced by 1 / max(scale)^2, so the proposal is always a proper Gaussian.

    Parameters
    ----------
    logf        ::  callable
                    log integrand of c_R

    x0          ::  numpy.ndarray
                    (d,) starting point (the prior mean mu_R)

    scale       ::  numpy.ndarray
                    (d,) typical width of each coordinate (the prior standard deviations)

    Returns
    -------
    m           ::  numpy.ndarray
                    (d,) centre

    Cov         ::  numpy.ndarray
                    (d, d) proposal covariance

    hessian_pd  ::  bool
                    True if the finite-difference Hessian was positive definite (no eigenvalue replaced)
    """
    def obj(x):
        '''
        Negative log integrand, with undefined regions turned into a high wall (1e300).

        Parameters
        ----------
        x           ::  numpy.ndarray
                        (d,) point

        Returns
        -------
        value       ::  float
        '''
        v = -logf(x)
        return v if np.isfinite(v) else 1e300   # centring device only: an undefined region is a wall, not data
    r = minimize(obj, x0, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
    m = r.x
    # Hessian by central differences: H_ij = [f(+i+j) - f(+i-j) - f(-i+j) + f(-i-j)] / (4 h_i h_j)
    d = len(m); h = 1e-4 * np.maximum(scale, 1e-12)
    H = np.zeros((d, d))
    f0 = obj(m)
    for i in range(d):
        for j in range(i, d):
            ei = np.zeros(d); ej = np.zeros(d); ei[i] = h[i]; ej[j] = h[j]
            H[i, j] = H[j, i] = (obj(m + ei + ej) - obj(m + ei - ej) - obj(m - ei + ej) + obj(m - ei - ej)) / (4 * h[i] * h[j])
    # invert through the eigen-decomposition, after guarding against non-positive curvature
    w, V = np.linalg.eigh(H)
    w = np.where(w > 0, w, 1.0 / np.maximum(scale.max(), 1e-12) ** 2)   # guard non-PD Hessian (recorded)
    return m, V @ np.diag(1.0 / w) @ V.T, bool(np.all(np.linalg.eigvalsh(H) > 0))


def gh_integrate(logf, m, Cov, n):
    """
    log int exp(logf(x)) dx with Gauss-Hermite nodes on N(m, Cov). Returns (logI, weight at outer nodes).

    Change of variables x = m + sqrt(2) A t with Cov = A A^T (Cholesky), so dx = 2^(d/2) det(A) dt and
        int f(x) dx = 2^(d/2) det(A) int exp(-|t|^2) [f(x(t)) exp(|t|^2)] dt
                    ~ 2^(d/2) det(A) sum_i w_i f(x_i) exp(|t_i|^2),
    with the product rule of n one-dimensional Gauss-Hermite nodes per dimension (n^d points). The sum is done in
    log space (log-sum-exp) to avoid overflow.

    Parameters
    ----------
    logf        ::  callable
                    log integrand, (d,) -> float

    m           ::  numpy.ndarray
                    (d,) centre of the node grid

    Cov         ::  numpy.ndarray
                    (d, d) covariance that sets the spread of the nodes

    n           ::  int
                    nodes per dimension

    Returns
    -------
    logI        ::  float
                    log of the integral, nats

    tail        ::  float
                    fraction of the integral carried by the outermost nodes (large -> nodes too narrow)
    """
    d = len(m)
    x1, w1 = hermgauss(n)                                 # 1d nodes and weights for weight function exp(-t^2)
    A = np.linalg.cholesky(Cov)
    # product grid of nodes, (n^d, d), and the log of the product weights, (n^d,)
    grids = np.meshgrid(*([x1] * d), indexing="ij")
    X = np.stack([g.ravel() for g in grids], axis=1)
    lw = np.sum(np.log(np.stack(np.meshgrid(*([w1] * d), indexing="ij"), 0).reshape(d, -1).T), axis=1)
    vals = np.array([logf(m + np.sqrt(2.0) * A @ x) for x in X])
    terms = lw + vals + np.sum(X ** 2, axis=1)            # log of w_i f(x_i) exp(|t_i|^2)
    logI = logsumexp(terms) + 0.5 * d * np.log(2.0) + np.sum(np.log(np.diag(A)))
    # nodes on the outer edge of the grid in any dimension
    outer = np.any(np.abs(X) >= np.abs(x1).max() - 1e-12, axis=1)
    tail = float(np.exp(logsumexp(terms[outer]) - logsumexp(terms))) if outer.any() else 0.0
    return float(logI), tail


def logZ_pred(form, fold: FoldFit, block: SuiteBlock, R_names, redshifts, n_nodes=None, check_conv=True):
    """
    Predictive evidence of a held-out block under the fold prior, marginalizing the coefficients in R_names.

    Parameters
    ----------
    form        ::  Form
                    the equation

    fold        ::  FoldFit
                    fit on the training suites (gives mu, Sigma and C_disc)

    block       ::  SuiteBlock
                    the held-out boxes

    R_names     ::  list[str]
                    names of the marginalized coefficients (empty: evaluate at the prior mean)

    redshifts   ::  sequence of float
                    redshift blocks

    n_nodes     ::  int or None
                    Gauss-Hermite nodes per dimension; None means QUAD_NODES[|R|]

    check_conv  ::  bool
                    repeat with n + 4 nodes and record the difference

    Returns
    -------
    out         ::  dict
                    "logZ" (nats), "n_nodes", "tail_mass", "hessian_pd" and, if checked, "conv_delta" (nats) and
                    "converged" (conv_delta < QUAD_CONV_TOL)
    """
    order = fold.coeff_order
    R_idx = [order.index(c) for c in R_names]
    mu, Sig = fold.s2.mu, fold.s2.Sigma
    ll = make_loglik(form, block, block.cfv + fold.cdisc, redshifts)
    muR, SRR, full = conditional(mu, Sig, R_idx)
    # empty R: no integral; every coefficient at the prior mean
    if not R_idx:
        return {"logZ": ll(to_native(form, order, mu)), "n_nodes": 0, "tail_mass": 0.0, "converged": True,
                "conv_delta": 0.0, "hessian_pd": True}

    def logf(cR):
        '''
        Log integrand: log prior N(c_R | mu_R, Sigma_RR) + log-likelihood of the block at the completed vector.

        Parameters
        ----------
        cR          ::  numpy.ndarray
                        (|R|,) marginalized coefficients, Stage-2 coordinates

        Returns
        -------
        value       ::  float
                        nats
        '''
        return _log_gauss(cR, muR, SRR) + ll(to_native(form, order, full(cR)))

    # place the nodes on a Laplace approximation of the integrand, then integrate
    m, Cov, pd = _adaptive_center(logf, muR.copy(), np.sqrt(np.diag(SRR)))
    n = n_nodes or QUAD_NODES[len(R_idx)]
    lz, tail = gh_integrate(logf, m, Cov, n)
    out = {"logZ": lz, "n_nodes": n, "tail_mass": tail, "hessian_pd": pd}
    if check_conv:
        lz2, _ = gh_integrate(logf, m, Cov, n + 4)
        out["conv_delta"] = abs(lz2 - lz)
        out["converged"] = out["conv_delta"] < QUAD_CONV_TOL
    return out
