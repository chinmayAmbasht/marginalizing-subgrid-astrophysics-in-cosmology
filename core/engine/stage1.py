"""
Stage 1: one coefficient vector per suite, fit JOINTLY across that suite's boxes.

Model of one suite: every box b has y_b = h0(eta) + X_b(eta) c + noise, noise ~ N(0, C_fit), with one shared coefficient
vector (c, eta) for the whole suite. The nonlinear coefficients eta live on a product grid of nodes eta_g with a
discrete uniform prior; at each node the linear coefficients c are integrated analytically under their Gaussian prior
N(mu_p, Sigma_p) (Form.lin_prior). This gives

    log Z_g = log int N(c | mu_p, Sigma_p) prod_b N(y_b | h0 + X_b c, C_fit) dc       (closed form, below)
    log Z   = log( (1/n_nodes) sum_g Z_g )                                            (log-sum-exp)

Returns the suite evidence, node weights, and the FULL posterior mean and covariance of c = (c_lin, u), where u is the
Stage-2 coordinate of eta (log10 for log-spaced coefficients). These (c_hat_s, W_s) are the inputs of Stage 2.

Whitening: with C_fit = L L^T (Cholesky), r -> L^-1 r turns every chi^2 into a plain sum of squares; masked entries
are handled by BlockWhitener (block-diagonal C) or by grouping boxes with identical masks (Whitener).

Used by: core/engine/evidence.py (fit_training), core/engine/chi2.py, core/engine/scoring.py and the engines built on
top of core/.
"""
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp

from ..common import config as C

LOG2PI = np.log(2.0 * np.pi)


@dataclass
class Stage1Result:
    """
    Result of a Stage 1 fit of one suite.

    Attributes
    ----------
    logZ        ::  float
                    suite evidence, nats: log of the mean of Z_g over the grid nodes

    logZ_nodes  ::  numpy.ndarray
                    (n_nodes,) log Z_g at each node of the nonlinear grid

    P           ::  numpy.ndarray
                    (n_nodes,) posterior weight of each node, Z_g / sum Z_g

    c_hat       ::  numpy.ndarray
                    (n_lin + n_nl,) posterior mean of (c_lin, u)

    W           ::  numpy.ndarray
                    (n_lin + n_nl, n_lin + n_nl) posterior covariance of (c_lin, u), including lin-nl cross terms

    map_node    ::  int
                    index of the node with the largest Z_g

    map_coeffs  ::  dict
                    every coefficient at the MAP node, native units (the linear ones at their conditional mean);
                    used for the C_disc residuals

    n_boxes     ::  int
                    boxes in the fit

    n_nodes     ::  int
                    nodes of the nonlinear grid

    coeff_order ::  list[str]
                    coefficient names in the order of c_hat (linear first, then nonlinear)
    """
    logZ: float
    logZ_nodes: np.ndarray
    P: np.ndarray
    c_hat: np.ndarray            # (n_lin + n_nl,)
    W: np.ndarray                # full covariance, incl. lin-nl cross terms
    map_node: int
    map_coeffs: dict             # native units, for C_disc residuals
    n_boxes: int
    n_nodes: int
    coeff_order: list


def node_list(form):
    """
    All nodes of the product grid of the form's nonlinear coefficients.

    Parameters
    ----------
    form        ::  Form
                    the equation

    Returns
    -------
    names       ::  list[str]
                    nonlinear coefficient names

    nodes       ::  list[dict]
                    one {name: value (native units)} per grid point, n_nodes_1 * n_nodes_2 * ... of them; [{}] for a
                    form with no nonlinear coefficient
    """
    names = list(form.nl)
    axes = [form.nl[c].nodes() for c in names]
    return names, [dict(zip(names, v)) for v in itertools.product(*axes)] if names else [{}]


class Whitener:
    """Cholesky whitening of a fixed C_fit; also the masked (ragged) path, grouped by mask pattern."""

    def __init__(self, Cfit):
        '''
        Factor C_fit = L L^T once.

        Parameters
        ----------
        Cfit        ::  numpy.ndarray
                        (n_y, n_y) symmetric positive-definite covariance
        '''
        self.C = Cfit
        self.L = np.linalg.cholesky(Cfit)
        self.logdet = 2.0 * np.sum(np.log(np.diag(self.L)))   # log det C_fit = 2 sum log L_ii

    def w(self, A):
        '''
        Whiten: return L^-1 a for every vector a along the n_y axis.

        Parameters
        ----------
        A           ::  numpy.ndarray
                        (n_b, n_y) or (n_b, n_y, m)

        Returns
        -------
        A_white     ::  numpy.ndarray
                        same shape as A
        '''
        if A.ndim == 2:
            return solve_triangular(self.L, A.T, lower=True).T
        # 3d: move n_y to the front and flatten the other axes, so one triangular solve handles every column
        nb, ny, m = A.shape
        B = solve_triangular(self.L, A.transpose(1, 0, 2).reshape(ny, nb * m), lower=True)
        return B.reshape(ny, nb, m).transpose(1, 0, 2)


class BlockWhitener:
    """Block-diagonal C (one n_k x n_k block per z) with a per-entry availability mask that is constant
    within each z-block. Whitening is per block, then masked entries are set to exactly 0, so a masked block contributes
    nothing to any sum -- identical to deleting it. logdet_boxes: sum over each box's valid blocks."""

    def __init__(self, Cfit, n_k, mask):
        '''
        Check the block structure and factor each diagonal block.

        Parameters
        ----------
        Cfit        ::  numpy.ndarray
                        (n_y, n_y) covariance, exactly block-diagonal with n_z blocks of size n_k

        n_k         ::  int
                        block size (k bins per redshift)

        mask        ::  numpy.ndarray
                        (n_b, n_y) bool availability, constant within each z-block of a box
        '''
        ny = Cfit.shape[0]
        self.n_k, self.n_z = n_k, ny // n_k
        assert self.n_z * n_k == ny
        # boolean pattern of the diagonal blocks; everything outside them must be exactly zero
        Bm = np.kron(np.eye(self.n_z, dtype=bool), np.ones((n_k, n_k), bool))
        assert not np.any(Cfit[~Bm]), "BlockWhitener needs an exactly block-diagonal C"
        self.mask = np.asarray(mask, bool)
        mb = self.mask.reshape(len(self.mask), self.n_z, n_k)
        assert np.all(mb == mb[:, :, :1]), "mask must be constant within each z-block"
        self.bmask = mb[:, :, 0]                                     # (n_b, n_z)
        # one Cholesky factor and log-determinant per redshift block
        self.Ls = [np.linalg.cholesky(Cfit[i * n_k:(i + 1) * n_k, i * n_k:(i + 1) * n_k]) for i in range(self.n_z)]
        self.logdet_z = np.array([2.0 * np.sum(np.log(np.diag(L))) for L in self.Ls])
        # sum over boxes of log det of the covariance of their valid entries (the Gaussian normalization)
        self.logdet_boxes = float(np.sum(self.bmask * self.logdet_z[None, :]))
        self.N = int(self.mask.sum())                                # number of valid entries over all boxes

    def w(self, A):
        '''
        A: (n_b, n_y[, m]) -> per-block whitened, masked entries exactly 0. Masked entries are zeroed BEFORE the
        (within-block) solve, and the mask is all-or-nothing per block, so L^-1 0 = 0 exactly and nothing leaks.

        Parameters
        ----------
        A           ::  numpy.ndarray
                        (n_b, n_y) or (n_b, n_y, m), boxes in the same order as the mask

        Returns
        -------
        A_white     ::  numpy.ndarray
                        same shape as A
        '''
        mk = self.mask if A.ndim == 2 else self.mask[:, :, None]
        A = np.where(mk, A, 0.0)
        out = np.empty(A.shape)
        nk = self.n_k
        for i, L in enumerate(self.Ls):
            sl = slice(i * nk, (i + 1) * nk)                         # entries of redshift block i
            if A.ndim == 2:
                out[:, sl] = solve_triangular(L, A[:, sl].T, lower=True).T
            else:
                nb, _, m = A.shape
                B = solve_triangular(L, A[:, sl, :].transpose(1, 0, 2).reshape(nk, nb * m), lower=True)
                out[:, sl, :] = B.reshape(nk, nb, m).transpose(1, 0, 2)
        return out


def _node_terms(form, obs, redshifts, eta, yw, wt):
    """
    Sufficient statistics of the linear problem at one node, summed over boxes (whitened quantities).

    Parameters
    ----------
    form        ::  Form
                    the equation

    obs         ::  dict
                    features of the boxes

    redshifts   ::  sequence of float
                    redshift blocks

    eta         ::  dict
                    nonlinear coefficients at this node, native units

    yw          ::  numpy.ndarray
                    (n_b, n_y) whitened targets

    wt          ::  Whitener or BlockWhitener
                    whitening operator of C_fit

    Returns
    -------
    XtX         ::  numpy.ndarray
                    (n_lin, n_lin) sum_b X_b^T C^-1 X_b

    Xtr         ::  numpy.ndarray
                    (n_lin,) sum_b X_b^T C^-1 (y_b - h0_b)

    rr          ::  float
                    sum_b (y_b - h0_b)^T C^-1 (y_b - h0_b)
    """
    h0, X = form.design(obs, redshifts, eta)
    rw = yw - wt.w(h0)                                   # whitened residual of the offset term
    Xw = wt.w(X) if X.shape[-1] else X
    XtX = np.einsum("bym,byn->mn", Xw, Xw)
    Xtr = np.einsum("bym,by->m", Xw, rw)
    rr = float(np.einsum("by,by->", rw, rw))
    return XtX, Xtr, rr


def _groups(mask):
    """
    Group boxes by identical availability pattern (ragged path), so each group shares one sub-covariance.

    Parameters
    ----------
    mask        ::  numpy.ndarray
                    (n_b, n_y) bool

    Returns
    -------
    groups      ::  list of (numpy.ndarray, numpy.ndarray)
                    (pattern (n_y,) bool, indices of the boxes with that pattern)
    """
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    return [(pats[i], np.flatnonzero(inv.ravel() == i)) for i in range(len(pats))]


def run(form, obs, y, Cfit, redshifts, mask=None, force_masked=False) -> Stage1Result:
    """
    Stage 1 fit of one suite: evidence and posterior of its shared coefficient vector.

    Parameters
    ----------
    form            ::  Form
                        the equation

    obs             ::  dict
                        feature name -> array (n_b,) or (n_b, n_z)

    y               ::  numpy.ndarray
                        (n_b, n_y) targets S(k)

    Cfit            ::  numpy.ndarray
                        (n_y, n_y) covariance of one box (C_fv of the suite, plus C_disc after the first round)

    redshifts       ::  sequence of float
                        redshift blocks

    mask            ::  numpy.ndarray or None
                        (n_b, n_y) bool availability; None means all entries available

    force_masked    ::  bool
                        use the group-by-mask path even when the block-diagonal path would apply

    Returns
    -------
    result          ::  Stage1Result
    """
    nb, ny = y.shape
    mu_p, Sig_p = form.lin_prior()
    nlin = len(form.lin)
    if C.CFV_MODE == "blockdiag" and not force_masked:
        # one group; per-block whitening with masked blocks zeroed (== deleting them)
        m = np.ones((nb, ny), bool) if mask is None else np.asarray(mask, bool)
        assert m.any(axis=1).all(), "a box with no valid block reached Stage 1"
        wt = BlockWhitener(Cfit, C.N_K, m)
        prep = [(np.ones(ny, bool), np.arange(nb), wt, obs, wt.w(np.where(m, y, 0.0)))]
        return _run_nodes(form, prep, False, wt.N, wt.logdet_boxes, redshifts, nb, mu_p, Sig_p, nlin)

    # general path: one group if nothing is masked, else one group per distinct mask pattern, each with the
    # sub-covariance of its available entries
    if mask is None or (mask.all() and not force_masked):
        groups = [(np.ones(ny, bool), np.arange(nb))]
        masked = False
    else:
        groups = _groups(mask)
        masked = True
    prep = []
    for pat, idx in groups:
        sub = np.ix_(pat, pat)
        wt = Whitener(Cfit[sub])
        o = {kk: v[idx] for kk, v in obs.items()}
        yw = wt.w(y[np.ix_(idx, pat)])
        prep.append((pat, idx, wt, o, yw))
    # total number of data entries and total log det over boxes (Gaussian normalization)
    N_tot = sum(len(idx) * pat.sum() for pat, idx in groups)
    logdetC_tot = sum(len(idx) * wt.logdet for pat, idx, wt, o, yw in prep)
    return _run_nodes(form, prep, masked, N_tot, logdetC_tot, redshifts, nb, mu_p, Sig_p, nlin)


def _run_nodes(form, prep, masked, N_tot, logdetC_tot, redshifts, nb, mu_p, Sig_p, nlin):
    """
    Loop over the nonlinear grid: analytic linear marginal at each node, then mix the nodes.

    At node g, with Lambda = Sigma_p^-1 + X^T C^-1 X and q = Sigma_p^-1 mu_p + X^T C^-1 r (r = y - h0):
        log Z_g = -N/2 log 2 pi - 1/2 log det C - 1/2 log det Sigma_p - 1/2 log det Lambda
                  - 1/2 (r^T C^-1 r + mu_p^T Sigma_p^-1 mu_p - q^T Lambda^-1 q),
    and the conditional posterior of c is N(Lambda^-1 q, Lambda^-1).

    Parameters
    ----------
    form        ::  Form
                    the equation

    prep        ::  list of tuples
                    per box group: (pattern, box indices, whitener, features, whitened targets)

    masked      ::  bool
                    True if groups use sub-vectors (pattern) of the entries

    N_tot       ::  int
                    total number of data entries

    logdetC_tot ::  float
                    sum over boxes of log det C

    redshifts   ::  sequence of float
                    redshift blocks

    nb          ::  int
                    number of boxes

    mu_p        ::  numpy.ndarray
                    (n_lin,) prior mean of the linear coefficients

    Sig_p       ::  numpy.ndarray
                    (n_lin, n_lin) prior covariance of the linear coefficients

    nlin        ::  int
                    number of linear coefficients

    Returns
    -------
    result      ::  Stage1Result
    """
    names, nodes = node_list(form)
    logZ = np.empty(len(nodes))
    # per node: conditional posterior mean M[g] and covariance V[g] of the linear coefficients
    M = np.zeros((len(nodes), nlin)); V = np.zeros((len(nodes), nlin, nlin))
    if nlin:
        Sp_inv = np.linalg.inv(Sig_p)
        logdet_Sp = np.linalg.slogdet(Sig_p)[1]
        pr = float(mu_p @ Sp_inv @ mu_p)
    for g, eta in enumerate(nodes):
        # sufficient statistics summed over box groups
        XtX = np.zeros((nlin, nlin)); Xtr = np.zeros(nlin); rr = 0.0
        for pat, idx, wt, o, yw in prep:
            if not masked:
                a, b, c = _node_terms(form, o, redshifts, eta, yw, wt)
            else:
                a, b, c = _node_terms_masked(form, o, redshifts, eta, yw, wt, pat)
            XtX += a; Xtr += b; rr += c
        # Gaussian normalization of the data
        base = -0.5 * N_tot * LOG2PI - 0.5 * logdetC_tot
        if nlin:
            # posterior precision Lambda and its Cholesky factor (also gives log det Lambda)
            Lam = Sp_inv + XtX
            q = Sp_inv @ mu_p + Xtr
            cf = cho_factor(Lam, lower=True)
            m = cho_solve(cf, q)                                    # conditional posterior mean Lambda^-1 q
            logdet_L = 2.0 * np.sum(np.log(np.diag(cf[0])))
            logZ[g] = base - 0.5 * logdet_Sp - 0.5 * logdet_L - 0.5 * ((rr + pr) - q @ m)
            M[g] = m
            V[g] = cho_solve(cf, np.eye(nlin))                      # conditional posterior covariance Lambda^-1
        else:
            logZ[g] = base - 0.5 * rr

    # node weights P_g = Z_g / sum Z_g, computed stably with log-sum-exp
    lse = logsumexp(logZ)
    P = np.exp(logZ - lse)

    # posterior of the full vector (c_lin, u) as a mixture over nodes: each node contributes (M[g], u_g)
    U = np.array([[form.nl[c].to_coord(nd[c]) for c in names] for nd in nodes]) if names else np.zeros((len(nodes), 0))
    Cg = np.concatenate([M, U], axis=1)                            # (n_nodes, n_lin + n_nl)
    c_hat = P @ Cg                                                 # mixture mean
    D = Cg - c_hat
    # mixture covariance = between-node scatter + mean within-node covariance (linear block only; u is fixed per node)
    W = np.einsum("g,gi,gj->ij", P, D, D)
    W[:nlin, :nlin] += np.einsum("g,gij->ij", P, V)

    # MAP node and its coefficients in native units
    gm = int(np.argmax(logZ))
    mapc = {c: float(M[gm, i]) for i, c in enumerate(form.lin)}
    mapc.update({c: float(nodes[gm][c]) for c in names})
    # suite evidence: uniform discrete prior 1/n_nodes on the nodes
    return Stage1Result(float(lse - np.log(len(nodes))), logZ, P, c_hat, W, gm, mapc, nb, len(nodes),
                        list(form.lin) + names)


def _node_terms_masked(form, o, redshifts, eta, yw, wt, pat):
    """
    As _node_terms, for one group of boxes that share the availability pattern `pat` (only those entries used).

    Parameters
    ----------
    form        ::  Form
                    the equation

    o           ::  dict
                    features of the group's boxes

    redshifts   ::  sequence of float
                    redshift blocks

    eta         ::  dict
                    nonlinear coefficients at this node, native units

    yw          ::  numpy.ndarray
                    (n_group, n_available) whitened targets

    wt          ::  Whitener
                    whitening operator of the sub-covariance of the available entries

    pat         ::  numpy.ndarray
                    (n_y,) bool availability pattern

    Returns
    -------
    XtX, Xtr, rr :: numpy.ndarray, numpy.ndarray, float
                    as in _node_terms
    """
    h0, X = form.design(o, redshifts, eta)
    h0 = h0[:, pat]; X = X[:, pat, :]
    rw = yw - wt.w(h0)
    Xw = wt.w(X) if X.shape[-1] else X
    return (np.einsum("bym,byn->mn", Xw, Xw), np.einsum("bym,by->m", Xw, rw),
            float(np.einsum("by,by->", rw, rw)))


def residuals_at(form, obs, y, redshifts, coeffs):
    """
    Residuals y - S_pred at given coefficients (used for C_disc).

    Parameters
    ----------
    form        ::  Form
                    the equation

    obs         ::  dict
                    features of the boxes

    y           ::  numpy.ndarray
                    (n_b, n_y) targets

    redshifts   ::  sequence of float
                    redshift blocks

    coeffs      ::  dict
                    every coefficient, native units

    Returns
    -------
    residuals   ::  numpy.ndarray
                    (n_b, n_y)
    """
    return y - form.predict(obs, redshifts, coeffs)
