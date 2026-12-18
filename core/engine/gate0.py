"""
Gate 0: physical checks of a candidate equation, before any fitting, at EVERY registered redshift.

G0_1  S -> 0 as k -> 0 (baryons cannot change the power on very large scales)
G0_2  leading low-k term ~ k^2 (no k^0, no k^1); a leading k^n with n > 2 passes and is noted
G0_3  S bounded as k -> infinity
G0_U  small-scale upturn from stellar feedback at the FITTED coefficients on the data k-grid (upturn(); needs the
      cross-suite folds, so it is merged after fitting; scores never depend on Gate 0). The agentic loop's harness
      uses the z = 0 version in core/engine/g0u_z0.py instead.
early-time flag (recorded, NOT gating): |S(k, z=z_max)| << |S(k, z=0)|

Each of G0_1-3 is decided symbolically (SymPy limits and series, with coefficients and features positive) and also by a
numeric probe in 50-digit arithmetic at random coefficient and feature values; when the two disagree the check passes
only if both pass.

Used by: core/run/score_forms.py and agentic_loop/evaluate_v4.py (check).
"""
import signal

import numpy as np
import sympy as sp

from ..common import config as C


class _Timeout(Exception):
    """Raised when a SymPy operation exceeds its time limit."""
    pass


def _with_timeout(fn, sec=20):
    """
    Run fn() with a wall-clock limit (Unix SIGALRM), so a hard symbolic limit cannot hang the scoring.

    Parameters
    ----------
    fn          ::  callable
                    function of no arguments

    sec         ::  int
                    time limit, seconds

    Returns
    -------
    result      ::  object
                    fn(); raises _Timeout if the limit is reached
    """
    def h(*_):
        '''
        Signal handler: abort the running operation.
        '''
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, h)
    signal.alarm(sec)
    try:
        return fn()
    finally:
        # always cancel the alarm and restore the previous handler
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _symbolic(form, zval):
    """
    Symbolic G0_1-3 at one redshift: limit at k -> 0, series to order k^2, limit at k -> infinity.

    Parameters
    ----------
    form        ::  Form
                    the equation (uses its SymPy expression)

    zval        ::  float
                    redshift, substituted exactly

    Returns
    -------
    out         ::  dict
                    "G0_1", "G0_2", "G0_3" (True, False, or None when SymPy fails or times out, with the error name
                    in "<check>_err"), and "G0_2_leading" (the leading low-k power, e.g. "k^2")
    """
    k = form._sym["k"]; zs = form._sym["z"]
    e = form._sym["expr"].subs(zs, sp.nsimplify(zval))
    out = {}
    # G0_1: S -> 0 as k -> 0 from above
    try:
        lim0 = _with_timeout(lambda: sp.limit(e, k, 0, "+"))
        out["G0_1"] = bool(sp.simplify(lim0) == 0)
    except Exception as ex:          # noqa: BLE001 -- recorded, numeric fallback decides
        out["G0_1"] = None; out["G0_1_err"] = type(ex).__name__
    # G0_2: Taylor series around k = 0 up to k^2; the k^0 and k^1 coefficients must vanish
    try:
        ser = _with_timeout(lambda: sp.series(e, k, 0, 3).removeO())
        c0 = sp.simplify(ser.coeff(k, 0)); c1 = sp.simplify(ser.coeff(k, 1)); c2 = sp.simplify(ser.coeff(k, 2))
        out["G0_2"] = bool(c0 == 0 and c1 == 0)
        out["G0_2_leading"] = "k^0" if c0 != 0 else ("k^1" if c1 != 0 else ("k^2" if c2 != 0 else "k^n,n>2"))
        # fractional powers: series may contain k**(1/2) etc. -> any power < 2 fails
        powers = [t.as_coeff_exponent(k)[1] for t in sp.Add.make_args(sp.expand(ser)) if t.has(k)]
        if any(p.is_number and p < 2 for p in powers):
            out["G0_2"] = False
    except Exception as ex:          # noqa: BLE001
        out["G0_2"] = None; out["G0_2_err"] = type(ex).__name__
    # G0_3: finite limit as k -> infinity
    try:
        liminf = _with_timeout(lambda: sp.limit(e, k, sp.oo))
        out["G0_3"] = bool(liminf.is_finite) if liminf.is_finite is not None else None
    except Exception as ex:          # noqa: BLE001
        out["G0_3"] = None; out["G0_3_err"] = type(ex).__name__
    return out


def _probe_points(form, rng, n=24):
    """
    Random coefficient and feature values for the numeric probe.

    Linear coefficients: |N(MU_A, 1)| for an amplitude, N(0, 1) otherwise; nonlinear coefficients: a random node of
    their grid; features: uniform over ranges that cover the CAMELS boxes (D in [0.005, 0.12], f_b in [0.03, 0.15],
    Omega_m in [0.1, 0.5], sigma_8 in [0.6, 1.0], Omega_b/Omega_m in [0.1, 0.5], f_b_M_i in [0.03, 0.16]).

    Parameters
    ----------
    form        ::  Form
                    the equation

    rng         ::  numpy.random.Generator
                    random generator

    n           ::  int
                    number of probe points

    Returns
    -------
    points      ::  list of (dict, dict)
                    (coefficients, features) per point, native units
    """
    pts = []
    for _ in range(n):
        c = {}
        for name in form.lin:
            c[name] = abs(rng.normal(C.MU_A, 1.0)) if form.roles[name] == "amplitude" else rng.normal(0, 1.0)
        for name, s in form.nl.items():
            nodes = s.nodes(); c[name] = float(rng.choice(nodes))
        f = {"D": rng.uniform(0.005, 0.12), "f_b": rng.uniform(0.03, 0.15), "Omega_m": rng.uniform(0.1, 0.5),
             "sigma_8": rng.uniform(0.6, 1.0), "Omega_b_over_Omega_m": rng.uniform(0.1, 0.5)}
        for i in range(6):
            f[f"f_b_M_{i}"] = rng.uniform(0.03, 0.16)
        pts.append((c, f))
    return pts


def _mp_eval(form):
    """
    50-digit evaluation of the full expression: a double-precision probe at k ~ 1e-6 suffers
    catastrophic cancellation in forms like 1 - 1/sqrt(1 + x^2) and reports a spurious slope.

    The mpmath function is compiled once and cached on the form as form._f_mp.

    Parameters
    ----------
    form        ::  Form
                    the equation

    Returns
    -------
    f_mp        ::  callable
                    f_mp(k, z, *features, *nonlinear coefficients, *linear coefficients) -> mpmath number
    """
    import mpmath
    if not hasattr(form, "_f_mp"):
        k = form._sym["k"]; z = form._sym["z"]
        args = [k, z] + [form._sym["feats"][f] for f in form.features] + \
               [form._sym["coeffs"][c] for c in form.nl] + [form._sym["coeffs"][c] for c in form.lin]
        form._f_mp = sp.lambdify(args, form._sym["expr"], "mpmath")
    mpmath.mp.dps = 50                                   # 50 significant decimal digits
    return form._f_mp


def _numeric(form, zval, rng):
    """
    Numeric probe (50-digit): small-k scaling slope, k->0 value, large-k boundedness.

    At each probe point the local slope d log|S| / d log k between k = 1e-12 and 2e-12 must be >= 0.5 (S vanishes,
    G0_1) and >= 1.9 (leading power ~k^2, G0_2); S must be finite up to k = 1e12, |S(1e12)| <= 1e3, and
    |S(1e12)| <= 10 max(|S(1e8)|, 1e-3) (G0_3). Every probe point must pass.

    Parameters
    ----------
    form        ::  Form
                    the equation

    zval        ::  float
                    redshift

    rng         ::  numpy.random.Generator
                    random generator for the probe points

    Returns
    -------
    out         ::  dict
                    "G0_1", "G0_2", "G0_3" (bool)
    """
    import mpmath
    # grids allow transition scales down to ~1e-8 h/Mpc, so the low-k slope is probed at 1e-12 h/Mpc
    ks = [mpmath.mpf("1e-12"), mpmath.mpf("2e-12"), mpmath.mpf("1e-11"), mpmath.mpf("2e-11")]
    # grids allow transition scales up to ~1e8 h/Mpc (e.g. k1 D^beta (1+z)^b_z), so the large-k
    # boundedness probe extends to 1e12; the test compares S(1e12) with S(1e8).
    kb = [mpmath.mpf(x) for x in ("1e2", "1e4", "1e6", "1e8", "1e10", "1e12")]
    fm = _mp_eval(form)
    ok1 = ok2 = ok3 = True
    for c, f in _probe_points(form, rng):
        args = [mpmath.mpf(f[x]) for x in form.features]
        lin = [mpmath.mpf(c[x]) for x in form.lin]
        nl = [mpmath.mpf(c[x]) for x in form.nl]

        def ev(kk):
            '''
            S at the probe point for each k in kk; NaN where it is undefined or complex.

            Parameters
            ----------
            kk          ::  list of mpmath.mpf
                            wavenumbers, h/Mpc

            Returns
            -------
            S           ::  numpy.ndarray
                            1d float array, same length as kk
            '''
            out = []
            for v in kk:
                try:
                    r = fm(v, mpmath.mpf(zval), *args, *nl, *lin)
                    out.append(float(mpmath.re(r)) if abs(mpmath.im(r)) == 0 else np.nan)
                except (ZeroDivisionError, ValueError, OverflowError):
                    out.append(np.nan)
            return np.array(out)
        s = ev(ks); sb = ev(kb)
        if not np.all(np.isfinite(s)):
            ok1 = False
            continue
        # local power-law slope between k = 1e-12 and 2e-12: log2(|S(2e-12)| / |S(1e-12)|); skipped if S = 0 there
        nz = np.abs(s) > 0
        if nz[0] and nz[1]:
            slope = np.log(abs(s[1]) / abs(s[0])) / np.log(2.0)
            if slope < 0.5:          # S does not vanish as k -> 0 (constant term)
                ok1 = False
            if slope < 1.9:          # leading power below k^2
                ok2 = False
        # boundedness: finite everywhere, not huge, and not still growing between 1e8 and 1e12
        if not np.all(np.isfinite(sb)) or abs(sb[-1]) > 1e3 or abs(sb[-1]) > 10 * max(abs(sb[-3]), 1e-3):
            ok3 = False
    return {"G0_1": ok1, "G0_2": ok2, "G0_3": ok3}


def check(form, redshifts=C.REDSHIFTS, seed=C.SEED):
    """
    Run G0_1-3 at every redshift and combine the symbolic and numeric verdicts.

    The symbolic verdict decides when it exists; if SymPy failed the numeric verdict decides; if both exist and
    disagree, the check passes only if both pass (conservative; the disagreement is recorded).

    Parameters
    ----------
    form        ::  Form
                    the equation

    redshifts   ::  sequence of float
                    redshifts to check

    seed        ::  int
                    random seed of the probe points

    Returns
    -------
    result      ::  dict
                    "G0_1", "G0_2", "G0_3" (True if they pass at every z), "gate0_passed", "G0_by_redshift"
                    (per-z details) and "G0_early_time_flag" (None with a single redshift)
    """
    rng = np.random.default_rng(seed)
    by_z = {}
    for z in redshifts:
        sym = _symbolic(form, z)
        num = _numeric(form, z, rng)
        r = {}
        for g in ("G0_1", "G0_2", "G0_3"):
            r[g] = sym[g] if sym.get(g) is not None else num[g]
            r[f"{g}_numeric"] = num[g]
            r[f"{g}_symbolic"] = sym.get(g)
            if sym.get(g) is not None and sym[g] != num[g]:
                r[f"{g}_disagree"] = True
                r[g] = bool(sym[g] and num[g])   # disagreement resolved conservatively; recorded
        r["G0_2_leading"] = sym.get("G0_2_leading")
        by_z[f"{z:.2f}"] = r
    flags = {g: all(by_z[z][g] for z in by_z) for g in ("G0_1", "G0_2", "G0_3")}
    # early-time flag: response at highest z vs z=0, at probe points
    early = None
    if len(redshifts) > 1:
        ratios = []
        for c, f in _probe_points(form, np.random.default_rng(seed + 1)):
            args = [f[x] for x in form.features]
            ev = lambda zz: np.asarray(form._f_full(np.array(C.K_GRID), zz, *args, *[c[x] for x in form.nl],
                                                    *[c[x] for x in form.lin]), float)
            with np.errstate(all="ignore"):
                a0, a1 = np.max(np.abs(ev(min(redshifts)))), np.max(np.abs(ev(max(redshifts))))
            ratios.append(a1 / a0 if a0 > 0 else np.nan)
        early = {"median_ratio_zmax_over_z0": float(np.nanmedian(ratios)),
                 "flag_small": bool(np.nanmedian(ratios) < 0.1)}
    return {**flags, "gate0_passed": all(flags.values()), "G0_by_redshift": by_z, "G0_early_time_flag": early}


def _upturn_params():
    """
    The registered G0_U thresholds from core/common/config.py.

    Returns
    -------
    params      ::  tuple (float, float, float, float)
                    (k_star [h/Mpc], z_split, delta_hi, f_pass)
    """
    p = (C.G0_U_KSTAR, C.G0_U_ZSPLIT, C.G0_U_DHI, C.G0_U_FPASS)
    assert None not in p, "G0_U parameters are not registered yet (core/analysis/upturn_calib.py)"
    return p


def upturn_box(S, K, z):
    """
    Per-box G0_U verdict on S (n_box, n_k) over the data k-grid K. On k >= k*: at z >= z_split the rise
    S(k_max) - min S must be >= dhi (an upturn); at z < z_split the end step S(k_max) - S(k_prev) must be >= 0
    (no further dive; flat or a mild upturn passes). Returns (pass (n_box,), rise (n_box,), end_step (n_box,)).

    Parameters
    ----------
    S           ::  numpy.ndarray
                    (n_box, n_k) predicted suppression

    K           ::  numpy.ndarray
                    (n_k,) wavenumbers, h/Mpc

    z           ::  float
                    redshift (selects the rule)

    Returns
    -------
    ok          ::  numpy.ndarray
                    (n_box,) bool

    rise        ::  numpy.ndarray
                    (n_box,) S(k_max) - min over k >= k* of S

    step        ::  numpy.ndarray
                    (n_box,) S(k_max) - S(k_prev), the last step of the grid
    """
    kstar, zsplit, dhi, _ = _upturn_params()
    sel = np.asarray(K) >= kstar
    assert sel.sum() >= 2, "G0_U needs at least two k-bins at k >= k*"
    Ss = S[:, sel]
    rise = Ss[:, -1] - np.min(Ss, axis=1)
    step = Ss[:, -1] - Ss[:, -2]
    ok = rise >= dhi if z >= zsplit else step >= 0.0
    return ok & np.isfinite(rise), rise, step


def upturn(form, folds, blocks, redshifts):
    """
    G0_U: stellar feedback enhances S at small scales, so S turns back up at high k.
    Evaluated at every fold's prior mean mu and every training suite's Stage-1 c_hat (Stage-2
    coordinates -> native), over the feature values of all scored boxes of all suites at each z (valid blocks only),
    on the data k-grid. Passes when, for every (z, coefficient set), at least G0_U_FPASS of the boxes pass upturn_box.

    Parameters
    ----------
    form        ::  Form
                    the equation

    folds       ::  dict
                    the stored form {suite: {"mu", "order", "stage1": {s: {"c_hat"}}}} (chi2.fold_params)

    blocks      ::  dict
                    suite -> SuiteBlock (features of the scored boxes)

    redshifts   ::  sequence of float
                    redshift blocks

    Returns
    -------
    result      ::  dict
                    "G0_U" (bool), "by_z" (smallest passing fraction and rule per z), "worst" (up to 10 failing
                    coefficient sets), "n_coeff_sets", "params", "rule"
    """
    from . import evidence as E
    kstar, zsplit, dhi, fpass = _upturn_params()
    K = np.asarray(C.K_GRID, float)
    # coefficient sets to test: each fold's mu and each training suite's c_hat, in native units
    sets = []
    for j, f in folds.items():
        sets.append((f"mu[{j}]", E.to_native(form, f["order"], np.asarray(f["mu"], float))))
        sets += [(f"c_hat[{j}/{s}]", E.to_native(form, f["order"], np.asarray(r["c_hat"], float))) for s, r in f["stage1"].items()]
    by_z, worst = {}, []
    for iz, z in enumerate(redshifts):
        # features of every box valid at this z, pooled over suites, as columns (n_box_total, 1)
        feats = []
        for b in blocks.values():
            v = b.mask[:, iz * C.N_K]                     # validity of the box's z-block (first entry of the block)
            feats.append([(np.asarray(b.obs[x], float)[:, iz] if np.ndim(b.obs[x]) == 2 else np.asarray(b.obs[x], float))[v]
                          for x in form.features])
        F = [np.concatenate([fs[i] for fs in feats])[:, None] for i in range(len(form.features))]
        fr = []
        for name, c in sets:
            # S on the data k grid for every box, (n_box_total, n_k)
            with np.errstate(all="ignore"):
                S = np.asarray(form._f_full(K[None, :], z, *F, *[c[x] for x in form.nl], *[c[x] for x in form.lin]), float)
            S = np.broadcast_to(S, (len(F[0]) if F else 1, len(K)))
            ok, rise, step = upturn_box(S, K, z)
            f_ok = float(ok.mean())
            fr.append(f_ok)
            if f_ok < fpass:
                worst.append({"z": float(z), "set": name, "frac_pass": f_ok, "median_rise": float(np.nanmedian(rise)),
                              "median_end_step": float(np.nanmedian(step))})
        by_z[f"{z:.2f}"] = {"min_frac_pass": min(fr), "rule": "rise >= dhi" if z >= zsplit else "end step >= 0"}
    worst = sorted(worst, key=lambda w: w["frac_pass"])[:10]
    return {"G0_U": not worst and all(v["min_frac_pass"] >= fpass for v in by_z.values()), "by_z": by_z, "worst": worst,
            "n_coeff_sets": len(sets), "params": {"k_star": kstar, "z_split": zsplit, "delta_hi": dhi, "f_pass": fpass},
            "rule": "v2 G0_U: upturn at high k from stellar feedback; fold mu and Stage-1 c_hat, all boxes, data k-grid"}


def apply_upturn(g0, up):
    """
    Merge G0_U into a Gate-0 record (gate0_passed = G0_1 & G0_2 & G0_3 & G0_U).

    Parameters
    ----------
    g0          ::  dict
                    output of check

    up          ::  dict
                    output of upturn

    Returns
    -------
    g0_merged   ::  dict
                    a copy of g0 with "G0_U", "upturn" and the updated "gate0_passed"
    """
    g0 = dict(g0); g0["G0_U"] = up["G0_U"]; g0["upturn"] = up
    g0["gate0_passed"] = bool(g0["G0_1"] and g0["G0_2"] and g0["G0_3"] and up["G0_U"])
    return g0
