"""
Covariances of the box likelihood: the finite-volume covariance C_fv and the model-discrepancy term C_disc.

C_fv  : per suite, from all 27 CV boxes (same parameters, different initial seeds), so it measures the sample
        variance of S(k) in a (25 Mpc/h)^3 box. With the registered C.CFV_MODE = "blockdiag" each redshift block is the
        empirical n_k x n_k covariance of the CV boxes, shrunk toward its diagonal:
            C_fv = (1 - CV_SHRINKAGE) S + CV_SHRINKAGE diag(S),
        and there are no cross-redshift terms (at z = 0 alone this is simply the shrunk 16 x 16 CV covariance).
        The other assembly (C.CFV_MODE != "blockdiag") builds S = sigma_{kz} sigma_{k'z'} R_k[k,k'] R_z[z,z']
        (R_k = mean over z of per-z CV k-k correlations, R_z = mean over k of per-k CV z-z correlations; at n_z = 1 S is
        exactly the empirical covariance). The Hartlap factor is reported, not applied.
C_disc: diagonal over the stacked index, moment-matched from TRAINING-suite Stage-1 residuals only: the mean squared
        residual minus the C_fv variance, averaged over the training suites and clipped at zero.

Used by: core/run/score_forms.py (cfv), core/engine/evidence.py (c_disc), and the engines built on top of core/.
"""
import numpy as np

from ..common import config as C


def _corr(a):
    """
    Sample correlation and covariance matrices of the columns of a data matrix.

    Parameters
    ----------
    a           ::  numpy.ndarray
                    (n_samples, n_variables)

    Returns
    -------
    corr        ::  numpy.ndarray
                    (n_variables, n_variables) correlation matrix

    cov         ::  numpy.ndarray
                    (n_variables, n_variables) sample covariance (ddof = 1)
    """
    c = np.cov(a, rowvar=False)
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s), c


def cfv_pieces(y_cv: np.ndarray, n_z: int):
    """
    Ingredients of the separable C_fv: per-entry standard deviations and the shared k-k and z-z correlations.

    Parameters
    ----------
    y_cv        ::  numpy.ndarray
                    (27, n_k * n_z) CV targets, k fastest

    n_z         ::  int
                    number of redshift blocks

    Returns
    -------
    sigma       ::  numpy.ndarray
                    (n_y,) standard deviation of each entry over the CV boxes (ddof = 1)

    Rk          ::  numpy.ndarray
                    (n_k, n_k) UNSHRUNK k-k correlation, mean over z of the per-z correlations

    Rz          ::  numpy.ndarray
                    (n_z, n_z) UNSHRUNK z-z correlation, mean over k of the per-k correlations (ones for n_z = 1)

    Rk_per_z    ::  numpy.ndarray
                    (n_z, n_k, n_k) per-redshift k-k correlations

    Rz_per_k    ::  numpy.ndarray
                    (n_k, n_z, n_z) per-k z-z correlations
    """
    nb, ny = y_cv.shape
    assert ny == C.N_K * n_z
    Y = y_cv.reshape(nb, n_z, C.N_K)                       # (box, z, k)
    sigma = np.std(y_cv, axis=0, ddof=1)
    Rk_per_z = np.stack([_corr(Y[:, i, :])[0] for i in range(n_z)])
    Rk = Rk_per_z.mean(axis=0)
    if n_z > 1:
        Rz_per_k = np.stack([_corr(Y[:, :, j])[0] for j in range(C.N_K)])
        Rz = Rz_per_k.mean(axis=0)
    else:
        Rz_per_k = np.ones((C.N_K, 1, 1))
        Rz = np.ones((1, 1))
    return sigma, Rk, Rz, Rk_per_z, Rz_per_k


def assemble(sigma, Rk, Rz):
    """
    Separable assembly sigma_{kz} sigma_{k'z'} R_k R_z, index (z, k) with k fastest.

    Parameters
    ----------
    sigma       ::  numpy.ndarray
                    (n_z * n_k,) standard deviations

    Rk          ::  numpy.ndarray
                    (n_k, n_k) k-k correlation

    Rz          ::  numpy.ndarray
                    (n_z, n_z) z-z correlation

    Returns
    -------
    S           ::  numpy.ndarray
                    (n_y, n_y) covariance; kron(Rz, Rk) puts z on the slow index and k on the fast one
    """
    return np.kron(Rz, Rk) * np.outer(sigma, sigma)


def shrink(S):
    """
    Shrinkage toward the diagonal: (1-l) S + l diag(S) == shrinking the correlation toward identity.

    With l = C.CV_SHRINKAGE = 0.10 the variances are unchanged and every off-diagonal correlation is scaled by 0.9,
    which keeps a covariance estimated from only 27 boxes well conditioned.

    Parameters
    ----------
    S           ::  numpy.ndarray
                    (n, n) covariance

    Returns
    -------
    S_shrunk    ::  numpy.ndarray
                    (n, n) shrunk covariance
    """
    return (1.0 - C.CV_SHRINKAGE) * S + C.CV_SHRINKAGE * np.diag(np.diag(S))


def lw_lambda(y, T):
    """
    Ledoit-Wolf shrinkage intensity of the sample covariance toward a given target T (target variance ignored).

    lambda = sum_ij Var(S_ij) / sum_ij (S_ij - T_ij)^2, clipped to [0, 1], with Var(S_ij) estimated from the samples.

    Parameters
    ----------
    y           ::  numpy.ndarray
                    (n_samples, n_variables) data

    T           ::  numpy.ndarray
                    (n_variables, n_variables) shrinkage target

    Returns
    -------
    lam         ::  float
                    shrinkage intensity in [0, 1]

    S           ::  numpy.ndarray
                    (n_variables, n_variables) sample covariance (ddof = 1)
    """
    n = y.shape[0]
    X = y - y.mean(0)
    S = X.T @ X / (n - 1)
    # estimated variance of each entry of S, from the spread of the per-sample outer products x_i x_i^T
    var = np.zeros_like(S)
    for i in range(n):
        xi = X[i][:, None] * X[i][None, :]
        var += (xi - S * (n - 1) / n) ** 2
    var *= n / ((n - 1) ** 3)
    return float(np.clip(var.sum() / ((S - T) ** 2).sum(), 0.0, 1.0)), S


def cfv(y_cv: np.ndarray, n_z: int) -> dict:
    """
    C_fv of one suite from its CV boxes.

    With C.CFV_MODE = "blockdiag" (the registered choice) this returns cfv_blockdiag. Otherwise: for n_z = 1 the
    shrunk empirical covariance; for n_z > 1, S = (1-lam) S_emp + lam S_sep with lam the Ledoit-Wolf intensity toward
    the separable assembly, then diagonal shrinkage.

    Parameters
    ----------
    y_cv        ::  numpy.ndarray
                    (n_cv, n_k * n_z) CV targets S(k), k fastest

    n_z         ::  int
                    number of redshift blocks

    Returns
    -------
    cf          ::  dict
                    "C" (n_y, n_y) the covariance, plus diagnostics: "sigma", "cond" (condition number), "min_eig",
                    "lw_lambda", "hartlap_factor", "hartlap_applied", "n_cv" and, outside blockdiag mode, the
                    correlation pieces "R_k", "R_z", "_Rk_per_z", "_Rz_per_k"
    """
    if C.CFV_MODE == "blockdiag":
        return cfv_blockdiag(y_cv, n_z)
    sigma, Rk, Rz, Rk_per_z, Rz_per_k = cfv_pieces(y_cv, n_z)
    lam = None
    if n_z == 1:
        # with one redshift the separable assembly IS the empirical covariance; use it exactly
        S = np.cov(y_cv, rowvar=False)
    else:
        Ssep = assemble(sigma, Rk, Rz)
        lam, Semp = lw_lambda(y_cv, Ssep)
        S = (1.0 - lam) * Semp + lam * Ssep
    Cm = shrink(S)
    ev = np.linalg.eigvalsh(Cm)                           # ascending eigenvalues
    return {"C": Cm, "sigma": sigma, "R_k": Rk, "R_z": Rz, "cond": float(ev[-1] / ev[0]), "lw_lambda": lam,
            "min_eig": float(ev[0]), "hartlap_factor": C.HARTLAP_FACTOR, "hartlap_applied": C.HARTLAP_APPLIED,
            "n_cv": int(y_cv.shape[0]), "_Rk_per_z": Rk_per_z, "_Rz_per_k": Rz_per_k}


def cfv_blockdiag(y_cv: np.ndarray, n_z: int) -> dict:
    """
    Block-diagonal C_fv in z. Block z = empirical 16x16 CV covariance at that z with the
    registered diagonal shrinkage, i.e. the z=0 covariance at every z; NO cross-z terms (CV z-z correlation ignored).

    Parameters
    ----------
    y_cv        ::  numpy.ndarray
                    (n_cv, n_k * n_z) CV targets S(k), k fastest

    n_z         ::  int
                    number of redshift blocks

    Returns
    -------
    cf          ::  dict
                    "C" (n_y, n_y) the covariance, "sigma" (n_y,), "cond", "min_eig", "lw_lambda" (None),
                    "hartlap_factor", "hartlap_applied", "n_cv", "assembly"
    """
    nb, ny = y_cv.shape
    assert ny == C.N_K * n_z
    Cm = np.zeros((ny, ny))
    for i in range(n_z):
        # entries of redshift block i: columns i*n_k ... (i+1)*n_k - 1
        sl = slice(i * C.N_K, (i + 1) * C.N_K)
        Cm[sl, sl] = shrink(np.cov(y_cv[:, sl], rowvar=False))
    ev = np.linalg.eigvalsh(Cm)                           # ascending eigenvalues
    return {"C": Cm, "sigma": np.std(y_cv, axis=0, ddof=1), "cond": float(ev[-1] / ev[0]), "lw_lambda": None,
            "min_eig": float(ev[0]), "hartlap_factor": C.HARTLAP_FACTOR, "hartlap_applied": C.HARTLAP_APPLIED,
            "n_cv": int(nb), "assembly": "blockdiag_z"}


def cfv_z0_reference(y_cv: np.ndarray) -> np.ndarray:
    """
    Independent z=0-only implementation of the published C_fv (16x16), used to cross-check `cfv`.

    Parameters
    ----------
    y_cv        ::  numpy.ndarray
                    (n_cv, n_k) CV targets at z = 0

    Returns
    -------
    C_fv        ::  numpy.ndarray
                    (n_k, n_k) shrunk empirical covariance
    """
    S = np.cov(y_cv, rowvar=False)
    return (1.0 - C.CV_SHRINKAGE) * S + C.CV_SHRINKAGE * np.diag(np.diag(S))


def cfv_kronecker(y_cv: np.ndarray, n_z: int) -> np.ndarray:
    """
    Sensitivity alternative: R_z (x) C_k, a single k-shape rescaled per redshift (not used for scoring).

    Parameters
    ----------
    y_cv        ::  numpy.ndarray
                    (n_cv, n_k * n_z) CV targets, k fastest

    n_z         ::  int
                    number of redshift blocks

    Returns
    -------
    C           ::  numpy.ndarray
                    (n_y, n_y) Kronecker-product covariance
    """
    nb = y_cv.shape[0]
    Y = y_cv.reshape(nb, n_z, C.N_K)
    sigma, Rk, Rz, _, _ = cfv_pieces(y_cv, n_z)
    Rk = (1.0 - C.CV_SHRINKAGE) * Rk + C.CV_SHRINKAGE * np.eye(C.N_K)
    # sigma(z, k) is approximated as amp(z) * shape(k): an rms amplitude per z times one common k-shape
    amp = np.sqrt(np.mean(sigma.reshape(n_z, C.N_K) ** 2, axis=1))         # one scale per z
    shape = np.sqrt(np.mean((sigma.reshape(n_z, C.N_K) / amp[:, None]) ** 2, axis=0))  # one k-shape
    Ck = Rk * np.outer(shape, shape)
    return np.kron(Rz * np.outer(amp, amp), Ck)


def separability(cf: dict) -> dict:
    """
    Spread of the per-bin empirical correlations around the shared ones used by the separable assembly.

    Parameters
    ----------
    cf          ::  dict
                    output of `cfv` in the separable mode (needs "R_k", "R_z", "_Rk_per_z", "_Rz_per_k")

    Returns
    -------
    stats       ::  dict
                    max |off-diagonal deviation| of each per-z k-k correlation from R_k ("kk_maxabs_dev_per_z"), of
                    each per-k z-z correlation from R_z ("zz_maxabs_dev_per_k", and for the lowest 3 k bins), and
                    their maxima "kk_dev_max", "zz_dev_max"
    """
    Rk_unshrunk, Rz = cf["R_k"], cf["R_z"]
    off_k = ~np.eye(C.N_K, dtype=bool)
    dk = [float(np.max(np.abs(r[off_k] - Rk_unshrunk[off_k]))) for r in cf["_Rk_per_z"]]
    nz = Rz.shape[0]
    if nz > 1:
        off_z = ~np.eye(nz, dtype=bool)
        dz = [float(np.max(np.abs(r[off_z] - Rz[off_z]))) for r in cf["_Rz_per_k"]]
        dz_low = dz[:3]
    else:
        dz, dz_low = [], []
    return {"kk_maxabs_dev_per_z": dk, "zz_maxabs_dev_per_k": dz, "zz_maxabs_dev_lowest3k": dz_low,
            "kk_dev_max": max(dk) if dk else None, "zz_dev_max": max(dz) if dz else None}


def c_disc(residuals: dict, cfv_diag: dict, training: list, held_out=None) -> np.ndarray:
    """
    Diagonal moment-matched discrepancy covariance C_disc.

    For each entry (z, k): C_disc = max(0, mean over training suites s of [ <r_s^2> - C_fv,s ]), where <r_s^2> is
    the mean over suite s's boxes of the squared Stage-1 residual. It absorbs the part of the residual scatter that
    finite volume does not explain (the equation's misfit).

    residuals: suite -> (n_s, n_y) Stage-1 residuals at the MAP node, for TRAINING suites only.
    The held-out suite must not be present in `residuals` or `training` (machine-checked).

    Parameters
    ----------
    residuals   ::  dict
                    training suite -> (n_box, n_y) residuals y - S_pred; NaN marks masked entries

    cfv_diag    ::  dict
                    training suite -> (n_y,) diagonal of that suite's C_fv

    training    ::  list[str]
                    the training suites of the fold

    held_out    ::  str or None
                    the held-out suite, used only for the leakage checks

    Returns
    -------
    C_disc      ::  numpy.ndarray
                    (n_y, n_y) diagonal matrix
    """
    if held_out is not None:
        assert held_out not in training, "held-out suite listed as a C_disc training suite"
        assert held_out not in residuals, "held-out residuals passed to C_disc"
    assert set(residuals) == set(training)
    # ragged blocks: masked entries arrive as NaN and are left out of the per-entry mean (never filled)
    mean = lambda r: np.mean(r ** 2, axis=0) if np.isfinite(r).all() else np.nanmean(r ** 2, axis=0)
    terms = [mean(residuals[s]) - cfv_diag[s] for s in training]
    assert np.isfinite(terms).all(), "an entry has no valid training box in some suite"
    return np.diag(np.maximum(0.0, np.mean(terms, axis=0)))


def separability_null(cf: dict, n_sim: int = 200, seed: int = 42) -> dict:
    """
    Noise baseline for the separability statistics: draw n_cv samples from the ASSEMBLED (separable)
    covariance itself, recompute the same max-deviation statistics. Observed >> null => separability violated.

    Parameters
    ----------
    cf          ::  dict
                    output of `cfv` in the separable mode

    n_sim       ::  int
                    number of simulated CV sets

    seed        ::  int
                    random seed

    Returns
    -------
    stats       ::  dict
                    observed statistics, null medians and 95th percentiles, and p-values (fraction of null sets with
                    a deviation at least as large as observed) for the k-k, z-z and lowest-3-k z-z deviations
    """
    rng = np.random.default_rng(seed)
    n_cv, nz = cf["n_cv"], cf["R_z"].shape[0]
    Ls = np.linalg.cholesky(cf["C"])
    obs = separability(cf)
    kk, zz, zz3 = [], [], []
    for _ in range(n_sim):
        # n_cv Gaussian draws with covariance C = Ls Ls^T, shape (n_cv, n_y)
        y = (Ls @ rng.standard_normal((Ls.shape[0], n_cv))).T
        s = separability(cfv(y, nz))
        kk.append(s["kk_dev_max"]); zz.append(s["zz_dev_max"] or 0.0); zz3.append(max(s["zz_maxabs_dev_lowest3k"] or [0.0]))
    pct = lambda a, v: float(np.mean(np.array(a) >= v))   # one-sided p-value
    return {"kk_obs": obs["kk_dev_max"], "kk_null_median": float(np.median(kk)), "kk_null_p95": float(np.percentile(kk, 95)),
            "kk_p_value": pct(kk, obs["kk_dev_max"]),
            "zz_obs": obs["zz_dev_max"], "zz_null_median": float(np.median(zz)), "zz_null_p95": float(np.percentile(zz, 95)),
            "zz_p_value": pct(zz, obs["zz_dev_max"]) if obs["zz_dev_max"] is not None else None,
            "zz_low3k_obs": max(obs["zz_maxabs_dev_lowest3k"]) if obs["zz_maxabs_dev_lowest3k"] else None,
            "zz_low3k_null_p95": float(np.percentile(zz3, 95)),
            "zz_low3k_p_value": pct(zz3, max(obs["zz_maxabs_dev_lowest3k"])) if obs["zz_maxabs_dev_lowest3k"] else None,
            "n_sim": n_sim}
