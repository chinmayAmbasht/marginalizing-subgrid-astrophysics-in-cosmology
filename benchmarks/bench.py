"""Fig. 3 benchmark: correlated L (finite_volume_loss/Lcorr.py: own-suite C_fv / Hartlap h) for baselines and the best
analytic forms, three settings. (Superseded diagonal-sigma_k results: bench.json.)

Boxes: the z = 0 LH boxes of every suite that the engine scores (core.data.suppression_io.load, D valid), 16 bins.
L(set) = mean over suites j of the mean over boxes b of j of dS_b^T (C_fv,j/h)^-1 dS_b.
Here dS_b = S_predicted - S_truth of box b in the 16 k bins (S = P_hydro / P_DMO - 1, k in h/Mpc), C_fv,j is the
finite-volume covariance of S from the 27 CV boxes of suite j, and h = 9/26 is the Hartlap factor (see Lcorr.py).

Settings
  within   : 5-fold CV inside each suite (train and test on the same simulator)
  pooled   : 5-fold CV over the 4 suites pooled (test boxes from simulators seen in training)
  transfer : leave-one-suite-out (train on 3 suites, predict the 4th)

Models
  RF            : scikit-learn RandomForestRegressor (300 trees, min_samples_leaf=5, seed 0), multi-output over the 16 bins;
                  features f_b/(Omega_b/Omega_m), D, Omega_m, sigma_8, Omega_b/Omega_m and the 6 mass-binned f_b(M)/(Omega_b/Omega_m)
                  (Pandey+23-style; NaN mass bins -> -1). No target data at test time.
  vD20 published: van Daalen+20 Eq. 5 with the Table-3 f_bar,200c constants (a=2.111, b=0.0038, c=1.371, d=-5.816, e=-0.4005);
                  our f_b,200c uses a 5e12-1e14 Msun mask rather than their 6e13-2e14 Msun. Calibrated for k <= 1 only.
  vD20 refit    : same functional form, (a, b, c, d, e) refit by correlated (C_fv/h-whitened) least squares on the training boxes.
  analytic forms: population fit of all coefficients by correlated (C_fv/h-whitened) least squares on the training boxes (variable
                  projection: linear coefficients solved exactly, nonlinear ones by a start grid + Nelder-Mead) for
                  within / pooled / transfer-population. Their transfer zero-shot and per-box MAP use the registered pipeline
                  (fold prior from Stage 2, benchmarks/preds/<key>.npz).

Where it sits: an auxiliary benchmark script; its baseline scores are stored in benchmarks/bench_corr.json.

Inputs:  artifacts/data/ through core.data.suppression_io (LH boxes, and the CV boxes inside Lcorr.py);
         benchmarks/ranking.json (form key -> submission file) and benchmarks/preds/<key>.npz (pipeline
         predictions), both needed only for the analytic forms. Neither is part of this release: without form keys
         the script scores the three baselines (RF, vD20 published, vD20 refit) and needs neither file.
Output: benchmarks/bench_corr.json (the file name in OUT; results are added to an existing file).
Usage (from the repository root): python -m benchmarks.bench [form keys ...]

Note: form_fit_factory, used only for form keys, imports Loop.plot_fits (form_of).
"""
import itertools
import json
import os
import sys
from pathlib import Path

M = Path(__file__).resolve().parents[1]                              # the repository root (benchmarks/..)
os.environ.setdefault("PK_NS_DIR", str(M / "cache" / "ns_B"))        # engine's registry/log folder (config.NS);
                                                                     # cache/ is git-ignored
os.environ.setdefault("PK_NPAR", "1")                                # worker count, recorded in the provenance
sys.path.insert(0, str(M))                                           # makes core/ importable

import numpy as np
from scipy.optimize import least_squares, minimize

from core.common import config as C
from core.data import suppression_io as IO

OUT = M / "benchmarks" / "bench_corr.json"          # results file (read, updated, rewritten)
# the correlated loss of finite_volume_loss/Lcorr.py (own-suite C_fv / Hartlap h)
from finite_volume_loss import Lcorr as LC
K = np.asarray(C.K_GRID)                     # the 16 k bins, h/Mpc
SEED = 0                                     # seed of the fold split and of the random forest
# van Daalen+20 Table-3 constants of their Eq. 5 with f_bar,200c (published, not refit)
VD200 = dict(a=2.111, b=0.0038, c=1.371, d=-5.816, e=-0.4005)


def data():
    '''
    Load the z = 0 LH boxes of every suite with the observables the models use.

    Returns
    -------
    data_by_suite   :   dict
                         suite name -> (observables, truth). observables maps "f_b", "D", "Omega_m", "sigma_8",
                         "Omega_b_over_Omega_m" to arrays (n_boxes,), "f_b_M" to (n_boxes, 6) and "_suite" to the
                         suite name of each box; truth is S of shape (n_boxes, 16). Only boxes with every k bin valid
                         and finite D and f_b are kept.
    '''
    out = {}
    for s in C.SUITES:
        d = IO.load(s, "LH")
        # keep the first (z = 0) column of each observable: per-box arrays are reshaped to (n_boxes, n_z) and
        # column 0 taken; f_b_M, of shape (n_boxes, n_z, 6), keeps its 6 mass bins at z index 0
        o = {k: np.asarray(v, float).reshape(len(d.y), -1)[:, 0] if np.ndim(v) <= 2 else np.asarray(v, float)[:, 0, :]
             for k, v in d.obs.items() if k in ("f_b", "D", "Omega_m", "sigma_8", "Omega_b_over_Omega_m", "f_b_M")}
        # boxes valid in all 16 bins with finite D and f_b
        ok = d.mask.all(axis=1) & np.isfinite(o["D"]) & np.isfinite(o["f_b"])
        o = {k: v[ok] for k, v in o.items()}
        # suite label of each box, used to pick the right C_fv when the suites are pooled
        o["_suite"] = np.full(int(ok.sum()), s, dtype=object)
        out[s] = (o, d.y[ok])
    return out


def feats(o):
    '''
    The random-forest feature matrix: f_b/(Omega_b/Omega_m), D, Omega_m, sigma_8, Omega_b/Omega_m and the 6 mass-binned
    f_b(M)/(Omega_b/Omega_m), with empty mass bins (NaN) set to -1.

    Parameters
    ----------

    o               ::   dict
                         observables of the boxes, as made by data()


    Returns
    -------
    features        :   numpy.ndarray
                         array of shape (n_boxes, 11)
    '''
    w = o["Omega_b_over_Omega_m"]
    fm = np.where(np.isfinite(o["f_b_M"]), o["f_b_M"] / w[:, None], -1.0)
    return np.column_stack([o["f_b"] / w, o["D"], o["Omega_m"], o["sigma_8"], w, fm])


def L(pred, y, suite):
    '''
    The correlated loss of one suite: mean over its boxes of dS_b^T (C_fv,j / h)^-1 dS_b (Lcorr.L).

    Parameters
    ----------

    pred            ::   numpy.ndarray
                         array of shape (n_boxes, 16), predicted S

    y               ::   numpy.ndarray
                         array of shape (n_boxes, 16), true S

    suite           ::   str
                         the suite of the boxes, which selects C_fv,j


    Returns
    -------
    loss            :   float
                         mean loss over the boxes with finite prediction and truth
    '''
    return LC.L(pred, y, suite)


def wres(o, d):
    """Per-box correlated whitening of residuals d (n_b, 16) by each box's own suite C_fv / h.

    Parameters
    ----------

    o               ::   dict
                         observables of the boxes; only o["_suite"] is used

    d               ::   numpy.ndarray
                         array of shape (n_boxes, 16), residuals


    Returns
    -------
    whitened        :   numpy.ndarray
                         array of shape (n_boxes, 16) whose squared row norm is the loss of each box
    """
    out = np.empty_like(d)
    # whiten each suite's rows with that suite's covariance
    for s in np.unique(o["_suite"]):
        m = o["_suite"] == s
        out[m] = LC.whiten(d[m], s)
    return out


def cat(parts):
    '''
    Concatenate several (observables, truth) pairs box by box.

    Parameters
    ----------

    parts           ::   list
                         (observables, truth) pairs as in data()


    Returns
    -------
    pooled          :   tuple
                         (observables, truth) of all boxes, in the order of parts
    '''
    o = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    return o, np.concatenate([p[1] for p in parts])


def sub(o, i):
    '''
    Select boxes from an observables dict.

    Parameters
    ----------

    o               ::   dict
                         observables of the boxes

    i               ::   numpy.ndarray
                         indices (or boolean mask) of the boxes to keep


    Returns
    -------
    selected        :   dict
                         the same keys with only the chosen boxes
    '''
    return {k: v[i] for k, v in o.items()}


# ---------------- models: fit(o, y) -> predictor(o) ----------------
# Every model is a function that takes training observables o and truth y (n_boxes, 16) and returns a predictor:
# a function of test observables that returns predicted S (n_test, 16).
def rf_fit(o, y):
    '''
    Fit the random-forest baseline (one multi-output forest for the 16 bins).

    Parameters
    ----------

    o               ::   dict
                         training observables

    y               ::   numpy.ndarray
                         array of shape (n_boxes, 16), training S


    Returns
    -------
    predictor       :   function
                         test observables -> predicted S of shape (n_test, 16)
    '''
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=6).fit(feats(o), y)
    return lambda q: m.predict(feats(q))


def vd_pred(o, p):
    '''
    The van Daalen+20 Eq. 5 form, S(k) = -r(k) exp(d f_t + e), with f_t = f_b / (Omega_b / Omega_m) and
    r(k) = (2^a + 2^b X) / (k^-a + X k^-b), X = (c f_t)^(b - a), as coded below.

    Parameters
    ----------

    o               ::   dict
                         observables of the boxes (uses "f_b" and "Omega_b_over_Omega_m")

    p               ::   dict
                         the constants a, b, c, d, e


    Returns
    -------
    prediction      :   numpy.ndarray
                         array of shape (n_boxes, 16), predicted S; may hold inf or NaN for unphysical constants
    '''
    ft = o["f_b"] / o["Omega_b_over_Omega_m"]
    X = (p["c"] * ft[:, None]) ** (p["b"] - p["a"])          # shape (n_boxes, 1), broadcast over the k bins
    # floating-point warnings are silenced: a least-squares trial step may give overflow or NaN
    with np.errstate(all="ignore"):
        r = (2 ** p["a"] + 2 ** p["b"] * X) / (K[None, :] ** -p["a"] + X * K[None, :] ** -p["b"])
        return -r * np.exp(p["d"] * ft[:, None] + p["e"])


def vd_pub_fit(o, y):
    '''
    The published van Daalen+20 form: nothing is fitted, the training boxes are ignored.

    Parameters
    ----------

    o               ::   dict
                         training observables (unused)

    y               ::   numpy.ndarray
                         training S (unused)


    Returns
    -------
    predictor       :   function
                         test observables -> S from the Table-3 constants VD200
    '''
    return lambda q: vd_pred(q, VD200)


def vd_refit(o, y):
    '''
    Refit the five van Daalen+20 constants by correlated least squares on the training boxes, starting from VD200.

    Parameters
    ----------

    o               ::   dict
                         training observables

    y               ::   numpy.ndarray
                         array of shape (n_boxes, 16), training S


    Returns
    -------
    predictor       :   function
                         test observables -> S from the refit constants
    '''
    names = list(VD200)
    def res(v):
        '''
        Whitened residuals of all training boxes, flattened; non-finite entries replaced by 1e3 to push the
        optimiser away.

        Parameters
        ----------

        v               ::   list
                             the constants (a, b, c, d, e)


        Returns
        -------
        residuals       :   numpy.ndarray
                             1d array of length 16 n_boxes
        '''
        r = wres(o, vd_pred(o, dict(zip(names, v))) - y).ravel()
        return np.where(np.isfinite(r), r, 1e3)
    v = least_squares(res, [VD200[n] for n in names], method="trf", max_nfev=4000).x
    p = dict(zip(names, v))
    return lambda q: vd_pred(q, p)


def form_fit_factory(sub_json):
    '''
    Build the population fitter of one analytic form (variable projection: the linear coefficients are solved by
    least squares for each value of the nonlinear ones, which are found by a start grid and Nelder-Mead).

    Parameters
    ----------

    sub_json        ::   dict
                         the form's submission record, read from the file named in benchmarks/ranking.json


    Returns
    -------
    fit             :   function
                         fit(o, y) -> predictor, like the other models
    '''
    # form_of turns a submission into a form object (features, nonlinear coefficients form.nl, linear coefficients
    # form.lin, design matrix, prediction); Loop.plot_fits is not part of this release
    from Loop.plot_fits import form_of
    form = form_of("bench", sub_json, 11)
    nl = list(form.nl)                       # names of the nonlinear coefficients

    def obs(o):
        '''
        The observables the form uses.

        Parameters
        ----------

        o               ::   dict
                             observables of the boxes


        Returns
        -------
        form_obs        :   dict
                             only the keys in form.features
        '''
        return {f: o[f] for f in form.features}

    def lin_solve(o, y, eta):
        '''
        Solve for the linear coefficients at fixed nonlinear ones by whitened least squares.

        Parameters
        ----------

        o               ::   dict
                             training observables

        y               ::   numpy.ndarray
                             array of shape (n_boxes, 16), training S

        eta             ::   dict
                             nonlinear coefficient name -> value


        Returns
        -------
        coefficients    :   numpy.ndarray or None
                             the linear coefficients (empty if the form has none); None if the design is not finite

        chi2            :   float
                             summed squared whitened residual; 1e30 marks a failed evaluation
        '''
        # the form is S = h0 + X c: h0 (n_boxes, 16) is the part without linear coefficients and
        # X (n_boxes, 16, n_linear) holds one column per linear coefficient
        h0, X = form.design(obs(o), C.REDSHIFTS, eta)
        if not (np.isfinite(h0).all() and np.isfinite(X).all()):
            return None, 1e30
        r = wres(o, y - h0)                  # whitened target of the linear fit
        if not form.lin:
            return np.zeros(0), float(np.sum(r ** 2))
        # whiten each design column like the residuals, then flatten boxes x bins into rows
        Xw = np.stack([wres(o, X[..., i]) for i in range(X.shape[-1])], axis=-1)
        A = Xw.reshape(-1, Xw.shape[-1]); b = r.ravel()
        # drop non-finite rows, but give up if more than 1% of them are bad
        good = np.isfinite(A).all(axis=1) & np.isfinite(b)
        if good.mean() < 0.99:
            return None, 1e30
        c, *_ = np.linalg.lstsq(A[good], b[good], rcond=None)
        return c, float(np.sum((b[good] - A[good] @ c) ** 2))

    def to_eta(u):
        '''
        Map Stage-2 coordinates (log10 for log-spaced coefficients) to nonlinear coefficient values.

        Parameters
        ----------

        u               ::   sequence
                             one coordinate per nonlinear coefficient, in the order of nl


        Returns
        -------
        eta             :   dict
                             nonlinear coefficient name -> value
        '''
        return {n: form.nl[n].from_coord(x) for n, x in zip(nl, u)}

    def fit(o, y):
        '''
        Fit all coefficients of the form to the training boxes.

        Parameters
        ----------

        o               ::   dict
                             training observables

        y               ::   numpy.ndarray
                             array of shape (n_boxes, 16), training S


        Returns
        -------
        predictor       :   function
                             test observables -> predicted S of shape (n_test, 16)
        '''
        # start grid: 4 interior points of 6 evenly spaced coordinates between each coefficient's bounds
        grids = [np.linspace(form.nl[n].to_coord(form.nl[n].lo), form.nl[n].to_coord(form.nl[n].hi), 6)[1:-1] for n in nl]
        best = (np.inf, None)                # (chi2, coordinates) of the best grid point
        for u in itertools.product(*grids):
            _, s = lin_solve(o, y, to_eta(u))
            if s < best[0]:
                best = (s, np.array(u))
        # polish the best grid point with Nelder-Mead on the profiled chi2
        if nl:
            u = minimize(lambda u: lin_solve(o, y, to_eta(u))[1], best[1], method="Nelder-Mead",
                         options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 3000}).x
        else:
            u = np.zeros(0)
        # linear coefficients at the optimum, merged with the nonlinear ones
        eta = to_eta(u); c, _ = lin_solve(o, y, eta)
        coeffs = dict(eta) | dict(zip(form.lin, c))
        return lambda q: form.predict(obs(q), C.REDSHIFTS, coeffs)
    return fit


# ---------------- settings ----------------
def kfold(n, k=5):
    '''
    Split n box indices into k folds after a seeded random permutation.

    Parameters
    ----------

    n               ::   int
                         number of boxes

    k               ::   int
                         number of folds


    Returns
    -------
    folds           :   list
                         k index arrays (test sets), of near-equal size
    '''
    idx = np.random.default_rng(SEED).permutation(n)
    return np.array_split(idx, k)


def run_within(fitter, D):
    '''
    The "within" setting: 5-fold cross-validation inside each suite.

    Parameters
    ----------

    fitter          ::   function
                         a model, fit(o, y) -> predictor

    D               ::   dict
                         suite -> (observables, truth), as made by data()


    Returns
    -------
    losses          :   dict
                         suite -> correlated loss of its out-of-fold predictions
    '''
    out = {}
    for s, (o, y) in D.items():
        pred = np.full_like(y, np.nan)       # out-of-fold predictions, filled fold by fold
        for te in kfold(len(y)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            pred[te] = fitter(sub(o, tr), y[tr])(sub(o, te))
        out[s] = L(pred, y, s)
    return out


def run_pooled(fitter, D):
    '''
    The "pooled" setting: 5-fold cross-validation over the boxes of all four suites together, scored per suite.

    Parameters
    ----------

    fitter          ::   function
                         a model, fit(o, y) -> predictor

    D               ::   dict
                         suite -> (observables, truth), as made by data()


    Returns
    -------
    losses          :   dict
                         suite -> correlated loss of the out-of-fold predictions of its boxes
    '''
    o, y = cat(list(D.values()))
    # suite label of each pooled box
    lab = np.concatenate([[s] * len(D[s][1]) for s in D])
    pred = np.full_like(y, np.nan)
    for te in kfold(len(y)):
        tr = np.setdiff1d(np.arange(len(y)), te)
        pred[te] = fitter(sub(o, tr), y[tr])(sub(o, te))
    return {s: L(pred[lab == s], y[lab == s], s) for s in D}


def run_transfer(fitter, D):
    '''
    The "transfer" setting: leave one suite out, fit on the other three, predict the held-out suite.

    Parameters
    ----------

    fitter          ::   function
                         a model, fit(o, y) -> predictor

    D               ::   dict
                         suite -> (observables, truth), as made by data()


    Returns
    -------
    losses          :   dict
                         held-out suite -> correlated loss of its predictions
    '''
    out = {}
    for s in D:
        o, y = cat([D[t] for t in D if t != s])
        out[s] = L(fitter(o, y)(D[s][0]), D[s][1], s)
    return out


def pipeline_transfer(key):
    '''
    Transfer losses of an analytic form from the predictions of the registered pipeline: zero-shot (S at the fold
    prior mean) and per-box MAP.

    Parameters
    ----------

    key             ::   str
                         the form's key


    Returns
    -------
    losses          :   dict or None
                         {"zero_shot": suite -> loss, "map": suite -> loss}; None if benchmarks/preds/<key>.npz
                         is missing
    '''
    p = M / "benchmarks" / "preds" / f"{key}.npz"
    if not p.exists():
        return None
    # the npz holds, per suite, the truth "<suite>__y" and the predictions "<suite>__zs" and "<suite>__map"
    z = np.load(p); r = {"zero_shot": {}, "map": {}}
    for s in C.SUITES:
        # boxes with a finite truth in every bin
        y = z[f"{s}__y"]; m = np.isfinite(y).all(axis=1)
        r["zero_shot"][s] = L(z[f"{s}__zs"][m], y[m], s); r["map"][s] = L(z[f"{s}__map"][m], y[m], s)
    return r


def summarize(d):
    '''
    Attach the mean over suites to per-suite losses.

    Parameters
    ----------

    d               ::   dict
                         suite -> loss


    Returns
    -------
    summary         :   dict
                         {"per_suite": d, "mean": mean of the losses over the suites}
    '''
    return {"per_suite": d, "mean": float(np.mean(list(d.values())))}


def analytic_form_submissions():
    '''
    The submission file of every analytic form listed in benchmarks/ranking.json. Stops with a message when that
    list, or the form loader Loop/plot_fits.py that form_fit_factory needs, is missing: the baselines (no form keys
    on the command line) need neither.

    Returns:
        submission_of_key :: dict -- form key -> path of its submission json, relative to the repository root
    '''
    ranking_file   = M / "benchmarks" / "ranking.json"
    form_loader    = M / "Loop" / "plot_fits.py"
    if not ranking_file.exists():
        sys.exit(f"missing {ranking_file}: scoring analytic forms needs the list of form keys and submission files, "
                 f"which is not part of this release; run without form keys to score the baselines")
    if not form_loader.exists():
        sys.exit(f"missing {form_loader}: scoring analytic forms needs its form_of(); run without form keys to score "
                 f"the baselines")

    # ranking.json lists each form's key and the path (relative to the repository root) of its submission file
    ranking_rows      = json.loads(ranking_file.read_text())
    submission_of_key = {}
    for row in ranking_rows:
        submission_of_key[row["key"]] = row["submission"]
    return submission_of_key


def main(keys):
    '''
    Score the baselines and the requested analytic forms in all settings and write OUT.

    Parameters
    ----------

    keys            ::   list
                         form keys from benchmarks/ranking.json; these are always rescored, while baselines
                         already present in OUT are skipped
    '''
    D = data()
    print({s: len(v[1]) for s, v in D.items()}, flush=True)
    # start from the existing results so that earlier entries are kept
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["_meta"] = {"loss": "correlated: dS^T (C_fv,j/h)^-1 dS, own-suite C_fv, h=%.4f" % LC.H, "n_boxes": {s: len(v[1]) for s, v in D.items()}, "seed": SEED}
    models = {"RF": rf_fit, "vD20 published": vd_pub_fit, "vD20 refit": vd_refit}
    # analytic forms only when keys are given: their submission files are listed in ranking.json
    if keys:
        submission_of_key = analytic_form_submissions()
        for k in keys:
            models[k] = form_fit_factory(json.loads((M / submission_of_key[k]).read_text()))
    for name, f in models.items():
        # skip models already scored, unless they were requested on the command line
        if name in res and name not in keys:
            continue
        r = {"within": summarize(run_within(f, D)), "pooled": summarize(run_pooled(f, D)),
             "transfer_population": summarize(run_transfer(f, D))}
        # analytic forms also get the pipeline's zero-shot and MAP transfer losses, when available
        if name in keys:
            pt = pipeline_transfer(name)
            if pt:
                r["transfer_zero_shot"] = summarize(pt["zero_shot"]); r["transfer_map"] = summarize(pt["map"])
        res[name] = r
        # rewrite the file after every model, so finished results survive an interrupted run
        OUT.write_text(json.dumps(res, indent=1))
        print(name, {k: round(v["mean"], 2) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    # command-line arguments: the form keys to score
    main(sys.argv[1:])
