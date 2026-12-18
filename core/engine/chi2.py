"""
Reduced chi^2 of each held-out suite: a goodness-of-fit screen ("presentable" bar) next to the evidence.

For each leave-one-suite-out fold j (trained on the other 3 suites), each box of the held-out suite j gets its MAP
coefficients under the box likelihood (C_fv + diag C_disc) times the fold prior N(mu_j, W Sigma_j), with
W = C.PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC (1.30), by Nelder-Mead started at mu_j. Residuals are then whitened by C_fv only
(the bar) and by C_fv + C_disc (reported). chi2_nu[j] = sum r^2 / sum (n_valid - n_coeff) over suite j's boxes.

Presentable: mean_j chi2_nu (C_fv) <= C.CHI2_MEAN_MAX and std_j (ddof=0, 4 suites) <= C.CHI2_STD_MAX.
The screen is reported only; it never changes log Z_cross or the ladder.

Used by: core/run/score_forms.py (per_suite, fold_params) and the engines in base_engine/ and cfit_engine/.
"""
import numpy as np
from scipy.optimize import minimize

from ..common import config as C
from . import evidence as E
from . import stage1 as S1
from .par import pmap


def _suite(args):
    """
    Per-box MAP fits and chi^2 of one held-out suite; one pmap task of `per_suite`.

    Parameters
    ----------
    args        ::  tuple (Form, dict, SuiteBlock, sequence of float)
                    (form, fold parameters {"mu", "Sigma", "order", "cdisc_diag"} of the fold that holds this suite
                    out, the suite's scored boxes, redshifts)

    Returns
    -------
    result      ::  dict
                    "chi2_nu_Cfv" and "chi2_nu_Cfv_Cdisc" (reduced chi^2 with the two whitenings), "nu" (degrees of
                    freedom summed over boxes), "n_box", and per-(z, k) mean signed and mean squared residuals
                    (diagonally whitened by C_fv), "resid_mean_signed" and "resid_mean_sq", each (n_z, n_k)
    """
    form, f, b, redshifts = args
    # fold prior N(mu, W Sigma) in Stage-2 coordinates; Si is its precision matrix
    W = C.PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC
    mu, Si = np.asarray(f["mu"], float), np.linalg.inv(W * np.asarray(f["Sigma"], float))
    cd = np.diag(f["cdisc_diag"])
    # accumulators: chi^2 with C_fv only (rfv), with C_fv + C_disc (rall), degrees of freedom (nu), and the
    # per-(z, k) residual sums for the residual table
    rfv = rall = 0.0; nu = 0
    sq_k = np.zeros((len(redshifts), C.N_K)); sg_k = np.zeros((len(redshifts), C.N_K)); n_k = np.zeros((len(redshifts), C.N_K))
    for i in range(len(b.y)):
        # this box alone (index lists [i] keep the leading box axis of length 1)
        o = {k: v[[i]] for k, v in b.obs.items()}; mi = b.mask[[i]]
        # whiteners for the two covariances: wt for C_fv + C_disc (the fit), wf for C_fv only (the bar)
        wt = S1.BlockWhitener(b.cfv + cd, C.N_K, mi); wf = S1.BlockWhitener(b.cfv, C.N_K, mi)
        yw = wt.w(b.y[[i]])

        def neg(c):
            '''
            Negative log posterior of the box (up to a constant) at Stage-2 coordinates c.

            Parameters
            ----------
            c           ::  numpy.ndarray
                            (n_coeff,) coefficients in Stage-2 coordinates (log10 for log-spaced ones)

            Returns
            -------
            value       ::  float
                            0.5 chi^2 + 0.5 (c - mu)^T Si (c - mu); 1e30 where the prediction is not finite
                            (a wall that Nelder-Mead steps away from)
            '''
            pred = form.predict(o, redshifts, E.to_native(form, f["order"], c))
            if not np.all(np.isfinite(pred[mi])):
                return 1e30
            r = yw - wt.w(pred); d = c - mu
            return 0.5 * float(np.sum(r * r)) + 0.5 * float(d @ Si @ d)
        c = minimize(neg, mu.copy(), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}).x

        # whitened residuals at the MAP point, with both covariances
        pred = form.predict(o, redshifts, E.to_native(form, f["order"], c))
        r_all = yw - wt.w(pred); r_fv = wf.w(b.y[[i]]) - wf.w(pred)
        rall += float(np.sum(r_all ** 2)); rfv += float(np.sum(r_fv ** 2))
        # degrees of freedom: valid entries of the box minus the fitted coefficients
        nu += int(mi.sum()) - form.n_coeff
        # residual table (diagonal-whitened by C_fv, per (z, k)): the loop agent's feedback, never a score
        d = np.where(mi[0], (b.y[i] - pred[0]) / np.sqrt(np.diag(b.cfv)), np.nan).reshape(len(redshifts), C.N_K)
        ok = np.isfinite(d)
        sg_k[ok] += d[ok]; sq_k[ok] += d[ok] ** 2; n_k[ok] += 1
    with np.errstate(invalid="ignore"):
        return {"chi2_nu_Cfv": rfv / nu, "chi2_nu_Cfv_Cdisc": rall / nu, "nu": nu, "n_box": len(b.y),
                "resid_mean_signed": (sg_k / n_k).tolist(), "resid_mean_sq": (sq_k / n_k).tolist()}


def per_suite(form, fold_par, blocks, redshifts):
    """
    Reduced chi^2 of every held-out suite, and the presentable verdict. Suites run in parallel (PK_NPAR).

    Parameters
    ----------
    form        ::  Form
                    the equation

    fold_par    ::  dict
                    {suite j: {"mu", "Sigma", "order", "cdisc_diag"}} for the fold holding j out (from fold_params)

    blocks      ::  dict
                    suite -> SuiteBlock of scored boxes

    redshifts   ::  sequence of float
                    redshift blocks

    Returns
    -------
    out         ::  dict
                    "per_suite" chi2_nu (C_fv), "per_suite_Cfv_Cdisc", "mean" and "std" (ddof = 0) over suites,
                    "pooled" (total chi^2 over total degrees of freedom), "residuals" tables, "prediction" (a
                    description) and "presentable" (bool)
    """
    js = list(fold_par)
    res = dict(zip(js, pmap(_suite, [(form, fold_par[j], blocks[j], redshifts) for j in js])))
    v = np.array([res[j]["chi2_nu_Cfv"] for j in js])
    out = {"per_suite": {j: res[j]["chi2_nu_Cfv"] for j in js},
           "per_suite_Cfv_Cdisc": {j: res[j]["chi2_nu_Cfv_Cdisc"] for j in js},
           "mean": float(v.mean()), "std": float(v.std()),
           "pooled": float(sum(res[j]["chi2_nu_Cfv"] * res[j]["nu"] for j in js) / sum(res[j]["nu"] for j in js)),
           "residuals": {j: {k: res[j][k] for k in ("resid_mean_signed", "resid_mean_sq", "n_box")} for j in js},
           "prediction": "per-box MAP, fold prior x1.30; whitened by C_fv (bar) and C_fv + C_disc (reported)"}
    out["presentable"] = bool(out["mean"] <= C.CHI2_MEAN_MAX and out["std"] <= C.CHI2_STD_MAX)
    return out


def fold_params(folds):
    """
    FoldFit objects (scoring.cross_suite_folds) -> the stored-fold dict used here and by gate0.upturn.

    Parameters
    ----------
    folds       ::  dict
                    held-out suite -> FoldFit

    Returns
    -------
    fold_par    ::  dict
                    held-out suite -> {"mu", "Sigma" (fold prior, Stage-2 coordinates), "order" (coefficient
                    names), "cdisc_diag", "s2_converged", "stage1": {training suite: {"logZ", "c_hat", "W",
                    "max_P" (largest node weight), "map_node"}}}, all JSON-serializable
    """
    return {j: {"mu": f.s2.mu.tolist(), "Sigma": f.s2.Sigma.tolist(), "order": f.coeff_order,
                "cdisc_diag": np.diag(f.cdisc).tolist(), "s2_converged": f.s2.converged,
                "stage1": {s: {"logZ": r.logZ, "c_hat": r.c_hat.tolist(), "W": r.W.tolist(),
                               "max_P": float(r.P.max()), "map_node": r.map_node} for s, r in f.s1.items()}}
            for j, f in folds.items()}
