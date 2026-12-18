"""
G0_U at z = 0: the end-slope consistency check used by the agentic loop's harness (agentic_loop/evaluate_v4.py).

Grid: 16 bins with k <= 9.92 h/Mpc. At z = 0 the data mostly still dives at the last bins (16-30 % of TNG,
Astrid and Swift boxes have a non-negative last step, SIMBA 51 %), so an upturn is not required. Instead the fitted end
step S(9.92) - S(8.67) must lie inside the pooled-data [1 %, 99 %] range of the 3726 LH boxes
(artifacts/upturn_calib_z0.json), for >= F_PASS of boxes per coefficient set: every fold's mu and every training suite's
Stage-1 c_hat, over all scored boxes of all suites (as core/engine/gate0.upturn).

Inputs: artifacts/upturn_calib_z0.json (read at import)
"""
import json

import numpy as np

from ..common import config as C
from . import evidence as E

# calibration of the end step on the data: k grid, quantile levels "q" and the end-step value at each level
CALIB = json.loads((C.ARTIFACTS / "upturn_calib_z0.json").read_text())
# the band uses only the last two bins, so an optional low-k cut (C.KMIN) keeps it valid
assert CALIB["k_grid"][-len(C.K_GRID):] == list(C.K_GRID) and (C.KMIN > 0 or len(CALIB["k_grid"]) == C.N_K) and tuple(C.REDSHIFTS) == (0.0,)
# allowed range of the end step: the 1 % and 99 % quantiles over the data boxes
BAND = (CALIB["end_step_quantiles"][CALIB["q"].index(0.01)], CALIB["end_step_quantiles"][CALIB["q"].index(0.99)])
F_PASS = 0.90                                      # fraction of boxes that must pass, per coefficient set


def upturn_z0(form, folds, blocks, redshifts):
    """
    Check that the fitted end step S(k_16) - S(k_15) stays inside the data band for enough boxes.

    Parameters
    ----------
    form        ::  Form
                    the equation

    folds       ::  dict
                    the stored fold form {suite: {"mu", "order", "stage1": {s: {"c_hat"}}}} (chi2.fold_params)

    blocks      ::  dict
                    suite -> SuiteBlock (features of the scored boxes)

    redshifts   ::  sequence of float
                    redshift blocks (z = 0 only; not used beyond the signature)

    Returns
    -------
    result      ::  dict
                    "G0_U" (bool, True if every coefficient set passes), "min_frac_pass", "band", "worst" (up to 6
                    failing sets) and "rule"
    """
    K = np.asarray(C.K_GRID, float)
    lo, hi = BAND
    # coefficient sets to test: each fold's mu and each training suite's c_hat, in native units
    sets = []
    for j, f in folds.items():
        sets.append((f"mu[{j}]", E.to_native(form, f["order"], np.asarray(f["mu"], float))))
        sets += [(f"c_hat[{j}/{s}]", E.to_native(form, f["order"], np.asarray(r["c_hat"], float))) for s, r in f["stage1"].items()]
    # features of every valid box, pooled over suites, as columns (n_box_total, 1); per-z features take their z = 0
    # column
    feats = []
    for b in blocks.values():
        v = b.mask[:, 0]
        feats.append([np.asarray(b.obs[x], float).reshape(len(b.y), -1)[:, 0][v] for x in form.features])
    F = [np.concatenate([fs[i] for fs in feats])[:, None] for i in range(len(form.features))]
    fr, worst = {}, []
    for name, c in sets:
        # S on the data k grid for every box, (n_box_total, n_k)
        with np.errstate(all="ignore"):
            S = np.asarray(form._f_full(K[None, :], 0.0, *F, *[c[x] for x in form.nl], *[c[x] for x in form.lin]), float)
        S = np.broadcast_to(S, (len(F[0]) if F else 1, len(K)))
        step = S[:, -1] - S[:, -2]                                  # end step S(9.92) - S(8.67)
        fr[name] = float(np.mean(np.isfinite(step) & (step >= lo) & (step <= hi)))
        if fr[name] < F_PASS:
            worst.append({"set": name, "frac_pass": fr[name], "median_end_step": float(np.nanmedian(step))})
    return {"G0_U": not worst, "min_frac_pass": min(fr.values()), "band": [lo, hi], "worst": worst[:6],
            "rule": "end step S(k_16) - S(k_15) in pooled-data [1%, 99%] at z = 0, >= 0.90 of boxes per coefficient set"}
