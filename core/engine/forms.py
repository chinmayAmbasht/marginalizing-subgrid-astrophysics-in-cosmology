"""
Candidate equations ("forms") for the suppression S(k): parsing, linearity check and evaluation.

A form is linear in `lin` and arbitrary in `nl`:   S = h0(k, z, x; eta) + sum_j c_j g_j(k, z, x; eta).
Here x are the halo observables and cosmology of a box (the features), c_j the linear coefficients and eta the
nonlinear coefficients. The engine integrates the linear coefficients analytically and puts the nonlinear ones on a
grid of nodes (core/engine/stage1.py), so the split matters: SymPy checks that the expression really is linear in every
coefficient listed in `lin`, and builds the basis functions g_j = dS/dc_j and the offset h0 = S(c = 0) once.

A form is written as a SymPy string in the symbols k (h/Mpc), z, the features of ALLOWED_FEATURES and its coefficient
names, e.g. "-a * D * (k/k1)**2 / (1 + (k/k1)**2)" with lin = ["a"] and nl = {"k1": {...}}.

Used by: every engine module, core/run/score_forms.py and the per-box engines built on top of core/.
"""
import hashlib
import json
from dataclasses import dataclass, field, asdict

import numpy as np
import sympy as sp

from ..common import config as C

# feature symbols a form may use; f_b_M_<i> are the per-mass-bin stacked f_b (stacks/f_baryon_200c)
#   D                     baryon deficit Omega_b/Omega_m - f_b of halos with 5e12 < M200c < 1e14 Msun/h
#   f_b                   mean baryon fraction of those halos
#   Omega_m, sigma_8      cosmology of the box
#   Omega_b_over_Omega_m  cosmic baryon fraction
BASE_FEATURES = ("D", "f_b", "Omega_m", "sigma_8", "Omega_b_over_Omega_m")
N_FB_M_BINS = 6                                  # halo mass bins of the stacked f_b
FB_M_FEATURES = tuple(f"f_b_M_{i}" for i in range(N_FB_M_BINS))
ALLOWED_FEATURES = BASE_FEATURES + FB_M_FEATURES
# Role of each coefficient. "amplitude" sets the Stage 1 prior mean C.MU_A (see lin_prior); the others are labels.
ROLES = ("amplitude", "scale", "exponent", "redshift-evolution", "other")


@dataclass
class NLSpec:
    """
    Grid of one nonlinear coefficient: its range, spacing and number of nodes.

    Attributes
    ----------
    lo          ::  float
                    lowest node (native units, e.g. h/Mpc for a scale)

    hi          ::  float
                    highest node

    spacing     ::  str
                    "log" (log-spaced nodes; for positive scales) or "lin" (linearly spaced; for exponents)

    n_nodes     ::  int
                    number of nodes, at most 41
    """
    lo: float
    hi: float
    spacing: str          # "log" | "lin"
    n_nodes: int = 41          # grid nodes per nonlinear coefficient (C.NL_GRID_NODES)

    def nodes(self) -> np.ndarray:
        '''
        The grid nodes in native units.

        Returns
        -------
        nodes       ::  numpy.ndarray
                        1d array of n_nodes values from lo to hi
        '''
        assert self.spacing in ("log", "lin") and self.hi > self.lo and 2 <= self.n_nodes <= 41
        if self.spacing == "log":
            assert self.lo > 0
            return np.logspace(np.log10(self.lo), np.log10(self.hi), self.n_nodes)
        return np.linspace(self.lo, self.hi, self.n_nodes)

    def to_coord(self, v):       # Stage-2 / evidence coordinate
        '''
        Convert a native value to the coordinate used by Stage 2 and the evidence integral (log10 for log spacing).

        Parameters
        ----------
        v           ::  float or numpy.ndarray
                        value(s) in native units

        Returns
        -------
        u           ::  float or numpy.ndarray
                        log10(v) if spacing is "log", else v
        '''
        return np.log10(v) if self.spacing == "log" else v

    def from_coord(self, u):
        '''
        Inverse of to_coord: from the Stage 2 coordinate back to native units.

        Parameters
        ----------
        u           ::  float or numpy.ndarray
                        coordinate value(s)

        Returns
        -------
        v           ::  float or numpy.ndarray
                        10**u if spacing is "log", else u
        '''
        return 10.0 ** u if self.spacing == "log" else u


@dataclass
class Form:
    """
    One candidate equation for S(k): its expression, coefficients and features, compiled to NumPy functions.

    Attributes
    ----------
    form_id     ::  str
                    identifier, e.g. "T64" (a loop trial) or "S1" (a seed form)

    expr        ::  str
                    SymPy expression of S in k, z, the features and the coefficients

    lin         ::  list[str]
                    names of the coefficients S is linear in

    nl          ::  dict
                    name -> NLSpec (or a dict of NLSpec fields) for each nonlinear coefficient

    roles       ::  dict
                    coefficient name -> one of ROLES, for every coefficient

    features    ::  list[str]
                    the features of ALLOWED_FEATURES the expression uses

    notes       ::  str
                    free text
    """
    form_id: str
    expr: str
    lin: list
    nl: dict                     # name -> NLSpec (or dict)
    roles: dict                  # coeff name -> role
    features: list = field(default_factory=list)
    notes: str = ""

    def __post_init__(self):
        '''
        Turn the nl entries into NLSpec objects and compile the expression (runs after the dataclass __init__).
        '''
        self.nl = {k: (v if isinstance(v, NLSpec) else NLSpec(**v)) for k, v in self.nl.items()}
        self._compile()

    # ---- identity ----------------------------------------------------------------------------
    def canonical(self) -> str:
        '''
        Canonical JSON text of the form (sorted keys), so two equal forms give the same string.

        Returns
        -------
        text        ::  str
                        JSON of expr, lin, nl, roles and features
        '''
        return json.dumps({"expr": self.expr, "lin": list(self.lin),
                           "nl": {k: asdict(v) for k, v in sorted(self.nl.items())},
                           "roles": dict(sorted(self.roles.items())), "features": sorted(self.features)},
                          sort_keys=True)

    def sha256(self) -> str:
        '''
        SHA-256 hash of the expression string (the identity used by the freeze file in core/engine/registry.py).

        Returns
        -------
        digest      ::  str
                        hexadecimal hash
        '''
        return hashlib.sha256(self.expr.encode()).hexdigest()   # hash of the expression string

    @property
    def coeff_names(self) -> list:
        '''
        All coefficient names: the linear ones first, then the nonlinear ones (the engine's coefficient order).

        Returns
        -------
        names       ::  list[str]
        '''
        return list(self.lin) + list(self.nl)

    @property
    def n_coeff(self) -> int:
        '''
        Total number of coefficients.

        Returns
        -------
        n           ::  int
        '''
        return len(self.coeff_names)

    # ---- compile -----------------------------------------------------------------------------
    def _compile(self):
        '''
        Parse and check the expression, then build NumPy functions for h0, the basis g_j and the full S.

        Checks (each an assertion): only permitted features are used and no feedback parameter; every coefficient
        has a role; lin and nl do not overlap; the expression uses no unknown symbol and every declared coefficient;
        and S is linear in each linear coefficient (all second derivatives d^2 S / dc_a dc_b vanish).
        '''
        # symbols: k, z and the features are positive; log-spaced nonlinear coefficients are positive too, which
        # lets SymPy simplify powers and limits (used by Gate 0)
        k, z = sp.symbols("k z", positive=True)
        feats = {f: sp.Symbol(f, positive=True) for f in ALLOWED_FEATURES}
        csyms = {c: sp.Symbol(c, real=True) for c in self.coeff_names}
        for c in self.nl:
            csyms[c] = sp.Symbol(c, positive=(self.nl[c].spacing == "log"), real=True)

        # bookkeeping checks on the declared features and coefficients
        bad = set(self.features) - set(ALLOWED_FEATURES)
        assert not bad, f"{self.form_id}: features not permitted: {bad}"
        for f in self.features:
            assert not any(x in f for x in C.FORBIDDEN_FEATURES[:4]), f"forbidden feature {f}"
        assert set(self.roles) == set(self.coeff_names), f"{self.form_id}: roles must cover every coefficient"
        assert all(r in ROLES for r in self.roles.values())
        assert not set(self.lin) & set(self.nl)

        # parse the expression with exactly the declared symbols
        local = {"k": k, "z": z, **{f: feats[f] for f in self.features}, **csyms}
        e = sp.sympify(self.expr, locals=local)
        used = {s.name for s in e.free_symbols}
        allowed = {"k", "z"} | set(self.features) | set(self.coeff_names)
        assert used <= allowed, f"{self.form_id}: unknown symbols {used - allowed}"
        missing = set(self.coeff_names) - used
        assert not missing, f"{self.form_id}: declared coefficients not in expression: {missing}"

        # linearity check: every second derivative with respect to two linear coefficients must vanish
        lin_s = [csyms[c] for c in self.lin]
        for a in lin_s:
            for b in lin_s:
                assert sp.simplify(sp.diff(e, a, b)) == 0, f"{self.form_id}: not linear in {a},{b}"

        # decomposition S = h0 + sum_j c_j g_j with g_j = dS/dc_j and h0 = S at c_lin = 0
        basis = [sp.diff(e, a) for a in lin_s]
        h0 = sp.simplify(e.subs({a: 0 for a in lin_s}))

        # NumPy functions; argument order: k, z, features (in self.features order), nonlinear coefficients
        # (in self.nl order); the full expression also takes the linear coefficients last
        args = [k, z] + [feats[f] for f in self.features] + [csyms[c] for c in self.nl]
        self._sym = {"k": k, "z": z, "feats": feats, "coeffs": csyms, "expr": e}
        self._f_basis = [sp.lambdify(args, g, "numpy") for g in basis]
        self._f_h0 = sp.lambdify(args, h0, "numpy")
        self._f_full = sp.lambdify(args + lin_s, e, "numpy")

    # ---- evaluation --------------------------------------------------------------------------
    @staticmethod
    def grid_kz(redshifts):
        '''
        The (k, z) value of every entry of the stacked target vector.

        Parameters
        ----------
        redshifts   ::  sequence of float
                        redshift blocks

        Returns
        -------
        kk          ::  numpy.ndarray
                        1d array (n_k * n_z,) of k in h/Mpc, C.K_GRID repeated for each z block

        zz          ::  numpy.ndarray
                        1d array (n_k * n_z,) of z, each redshift repeated n_k times
        '''
        kk = np.tile(np.array(C.K_GRID), len(redshifts))          # k fastest within each z block
        zz = np.repeat(np.array(redshifts, float), C.N_K)
        return kk, zz

    def _args(self, obs, redshifts, eta):
        '''
        Argument list for the compiled functions, shaped to broadcast to (n_box, n_y).

        Parameters
        ----------
        obs         ::  dict
                        feature name -> array (n_box,) or per-z (n_box, n_z)

        redshifts   ::  sequence of float
                        redshift blocks

        eta         ::  dict
                        nonlinear coefficient name -> value in native units

        Returns
        -------
        args        ::  list
                        [k (1, n_y), z (1, n_y), feature columns (n_box, 1) or (n_box, n_y), eta values (floats)]
        '''
        kk, zz = self.grid_kz(redshifts)
        fa = [_feat_cols(obs[f], C.N_K) for f in self.features]
        return [kk[None, :], zz[None, :]] + fa + [float(eta[c]) for c in self.nl]

    def design(self, obs, redshifts, eta):
        '''
        Return (h0, X): h0 (n_b, n_y), X (n_b, n_y, n_lin), at nonlinear values eta (dict, native units).

        With these, the prediction for linear coefficients c is S = h0 + X @ c.

        Parameters
        ----------
        obs         ::  dict
                        feature name -> array (n_box,) or (n_box, n_z)

        redshifts   ::  sequence of float
                        redshift blocks

        eta         ::  dict
                        nonlinear coefficient name -> value in native units

        Returns
        -------
        h0          ::  numpy.ndarray
                        (n_box, n_y) offset

        X           ::  numpy.ndarray
                        (n_box, n_y, n_lin) design matrix (basis functions); (n_box, n_y, 0) for a form with no
                        linear coefficient
        '''
        a = self._args(obs, redshifts, eta)
        nb = len(next(iter(obs.values())))
        ny = C.N_K * len(redshifts)
        # broadcast_to + copy: a term that does not depend on the box (or on k) still gets the full shape
        h0 = np.broadcast_to(np.asarray(self._f_h0(*a), float), (nb, ny)).copy()
        X = np.stack([np.broadcast_to(np.asarray(g(*a), float), (nb, ny)) for g in self._f_basis], axis=-1) \
            if self.lin else np.zeros((nb, ny, 0))
        return h0, X

    def predict(self, obs, redshifts, coeffs):
        '''
        Predict S for each box at given coefficient values.

        Parameters
        ----------
        obs         ::  dict
                        feature name -> array (n_box,) or (n_box, n_z)

        redshifts   ::  sequence of float
                        redshift blocks

        coeffs      ::  dict
                        every coefficient in native units

        Returns
        -------
        S           ::  numpy.ndarray
                        (n_box, n_y) predicted suppression
        '''
        h0, X = self.design(obs, redshifts, {c: coeffs[c] for c in self.nl})
        cl = np.array([coeffs[c] for c in self.lin])
        return h0 + (X @ cl if self.lin else 0.0)

    def feature_ok(self, obs) -> np.ndarray:
        '''
        Boxes whose used features are all finite (undefined predictions are excluded, never repaired).
        With per-z features (n_b, n_z) a box is kept if at least one z-block has every feature finite.

        Parameters
        ----------
        obs         ::  dict
                        feature name -> array

        Returns
        -------
        ok          ::  numpy.ndarray
                        (n_box,) bool
        '''
        bo = self.feature_block_ok(obs)
        return bo if bo.ndim == 1 else bo.any(axis=1)

    def feature_block_ok(self, obs) -> np.ndarray:
        '''
        (n_b,) for box-level features only, else (n_b, n_z): blocks whose used features are all finite.

        Parameters
        ----------
        obs         ::  dict
                        feature name -> array (n_box,) or (n_box, n_z)

        Returns
        -------
        ok          ::  numpy.ndarray
                        (n_box,) or (n_box, n_z) bool
        '''
        nb = len(next(iter(obs.values())))
        ok = np.ones(nb, bool)
        for f in self.features:
            a = np.isfinite(np.asarray(obs[f], float))
            # promote `ok` to (n_box, 1) the first time a per-z feature appears, and broadcast box-level features
            # against per-z ones, so the result is per (box, z) as soon as any used feature is per z
            if a.ndim > ok.ndim:
                ok = ok[:, None]
            ok = ok & (a[:, None] if a.ndim < ok.ndim else a)
        return ok

    # ---- priors ------------------------------------------------------------------------------
    def lin_prior(self):
        '''
        Stage 1 Gaussian prior on the linear coefficients.

        Mean C.MU_A for a coefficient with role "amplitude" and 0 otherwise; independent, each of width C.SIGMA_A.

        Returns
        -------
        mu          ::  numpy.ndarray
                        (n_lin,) prior mean

        Sigma       ::  numpy.ndarray
                        (n_lin, n_lin) diagonal prior covariance
        '''
        mu = np.array([C.MU_A if self.roles[c] == "amplitude" else 0.0 for c in self.lin])
        return mu, np.diag(np.full(len(self.lin), C.SIGMA_A ** 2))

    def to_record(self) -> dict:
        '''
        The form as a plain dictionary (the "record" stored in the freeze file).

        Returns
        -------
        record      ::  dict
                        form_id, expr, lin, nl (as dicts), roles, features, notes
        '''
        return {"form_id": self.form_id, "expr": self.expr, "lin": list(self.lin),
                "nl": {k: asdict(v) for k, v in self.nl.items()}, "roles": self.roles,
                "features": list(self.features), "notes": self.notes}


def obs_with_fbm(obs: dict) -> dict:
    """
    Expose per-mass-bin f_b columns as f_b_M_<i> features ((n_b, 6) or, per z, (n_b, n_z, 6)).

    Parameters
    ----------
    obs         ::  dict
                    observables from core/data/suppression_io.py, possibly with an "f_b_M" array

    Returns
    -------
    out         ::  dict
                    a copy of obs with extra entries f_b_M_0 ... f_b_M_5, each (n_box,) or (n_box, n_z)
    """
    out = dict(obs)
    if "f_b_M" in obs:
        for i in range(obs["f_b_M"].shape[-1]):
            out[f"f_b_M_{i}"] = obs["f_b_M"][..., i]
    return out


def _feat_cols(v, n_k):
    """
    Feature -> broadcastable against (n_b, n_y). Box-level (n_b,) -> (n_b, 1), unchanged. Per-z (n_b, n_z)
    -> repeated over k to (n_b, n_z*n_k), k fastest; non-finite (invalid-block) entries get a finite placeholder (the
    feature's median over valid entries) so masked blocks stay finite -- they are masked out of every likelihood.

    Parameters
    ----------
    v           ::  numpy.ndarray
                    feature values, (n_box,) or (n_box, n_z)

    n_k         ::  int
                    k bins per redshift block

    Returns
    -------
    cols        ::  numpy.ndarray
                    (n_box, 1) or (n_box, n_z * n_k)
    """
    a = np.asarray(v, float)
    if a.ndim == 1:
        return a[:, None]
    assert a.ndim == 2
    fin = np.isfinite(a)
    if not fin.all():
        a = np.where(fin, a, np.median(a[fin]) if fin.any() else 1.0)
    return np.repeat(a, n_k, axis=1)
