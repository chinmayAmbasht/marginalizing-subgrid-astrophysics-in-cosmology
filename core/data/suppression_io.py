"""
The engine's ONLY reader of targets and observables.

Returns, per (suite, set), the stacked target vector y_b = [S(k_1..k_16, z_1), ..., S(k_1..k_16, z_nz)]
(k fastest within each redshift block), joined to observables by box_id -- never by array position.
Selection is by registered redshift (file name from the anchor), never by file order.
With the z = 0 analysis there is one redshift block, so y_b is S(k) at the 16 bins of C.K_GRID.

Pipeline position
-----------------
Reads:  artifacts/data/pk_suppression_z<ZZZ>_allk.h5 (targets, from core/data/build_suppression.py);
        artifacts/data/observables_zfb.h5 for the LH boxes (from core/data/observables_zfb.py);
        artifacts/data/observables_z000.h5 for the CV boxes (from core/data/observables.py).
Returns: SuiteData objects, used by the engine (core/engine/*), by core/run/score_forms.py and by the other engines.
"""
from dataclasses import dataclass, field

import h5py
import numpy as np

from ..common import config as C
from ..common.provenance import log_read
from . import camels_inputs
from .loader import kgrid_columns


def zfile(z: float):
    """
    Path of the suppression file of one redshift.

    Parameters
    ----------
    z           ::  float
                    redshift, e.g. 0.0

    Returns
    -------
    path        ::  pathlib.Path
                    artifacts/data/pk_suppression_z<ZZZ>_allk.h5 with ZZZ = round(100 z), e.g. z000
    """
    return C.DATA_OUT / f"pk_suppression_z{int(round(z * 100)):03d}_allk.h5"


@dataclass
class SuiteData:
    """
    Targets, availability mask and observables of the boxes of one (suite, set), all aligned row by row.

    Attributes
    ----------
    suite       ::  str
                    one of C.SUITES

    set_name    ::  str
                    "LH" or "CV"

    redshifts   ::  tuple of float
                    the redshift blocks stacked in `y` (here (0.0,))

    box_ids     ::  numpy.ndarray
                    (n_box,) box names, e.g. "LH_17"

    y           ::  numpy.ndarray
                    (n_box, n_k * n_z) suppression S(k) = P_hydro/P_DMO - 1; columns k fastest within each z block

    mask        ::  numpy.ndarray
                    (n_box, n_k * n_z) bool, True where the entry may enter a likelihood

    obs         ::  dict
                    observable name -> array aligned with box_ids: box-level (n_box,) for Omega_b, Omega_m,
                    sigma_8, Omega_b_over_Omega_m; per-z (n_box, n_z) for f_b and D and (n_box, n_z, 6) for f_b_M
                    on the LH boxes; box-level (n_box,) f_b, D and (n_box, n_mass_bins) f_b_M on the CV boxes

    valid       ::  numpy.ndarray
                    (n_box,) bool, True for boxes kept in the analysis (D > 0 and finite)
    """
    suite: str
    set_name: str
    redshifts: tuple
    box_ids: np.ndarray            # (n_box,) str
    y: np.ndarray                  # (n_box, n_k * n_z)
    mask: np.ndarray               # (n_box, n_k * n_z) bool -- True = entry available
    obs: dict = field(default_factory=dict)   # permitted features only, aligned to box_ids
    valid: np.ndarray = None       # D_valid (box-level exclusion)


def load(suite: str, set_name: str, redshifts=None, require_valid=True) -> SuiteData:
    """
    Load the targets and observables of one (suite, set).

    Parameters
    ----------
    suite           ::  str
                        one of C.SUITES

    set_name        ::  str
                        "LH" (fitted and scored boxes) or "CV" (cosmic-variance boxes, for C_fv)

    redshifts       ::  sequence of float or None
                        redshift blocks to stack; None means C.REDSHIFTS

    require_valid   ::  bool
                        if True, drop the boxes whose observables are invalid (D <= 0, missing f_b)

    Returns
    -------
    data            ::  SuiteData
                        targets, mask and observables of the (retained) boxes
    """
    redshifts = C.REDSHIFTS if redshifts is None else redshifts
    # the processed data are built by ./reproduce.sh build; without them, stop with a message on how to build them
    camels_inputs.require_files(camels_inputs.ENGINE_DATA_FILES)

    # read S(k) at the 16 registered k bins from each redshift file, checking that all files list the boxes in the
    # same order
    blocks, ids0 = [], None
    for z in redshifts:
        with h5py.File(log_read(zfile(z)), "r") as f:
            assert abs(float(f.attrs["redshift_anchor"]) - z) < 1e-12
            cols = kgrid_columns(f["k_hmpc"][()])          # the 16 columns of the 443-bin native grid
            ids = f[f"{suite}/{set_name}/box_ids"][()].astype(str)
            d = f[f"{suite}/{set_name}/delta"][()][:, cols]   # (n_box, 16)
        if ids0 is None:
            ids0 = ids
        assert np.array_equal(ids, ids0), "box order differs across redshift files"
        blocks.append(d)
    y = np.concatenate(blocks, axis=1)               # k fastest within each z block
    assert y.shape[1] == C.N_K * len(redshifts)

    # LH boxes take their observables per (box, z) from observables_zfb.h5
    if C.ANCHOR_DESIGN == "fb_measured_z" and set_name == "LH":
        return _load_zfb(suite, set_name, tuple(redshifts), ids0, y, require_valid)

    # other sets (CV) take box-level z = 0 observables from observables_z000.h5
    with h5py.File(log_read(C.DATA_OUT / "observables_z000.h5"), "r") as f:
        g = f[f"{suite}/{set_name}"]
        oid = g["box_ids"][()].astype(str)
        pos = {b: i for i, b in enumerate(oid)}
        idx = np.array([pos[b] for b in ids0])          # join by box_id
        obs = {k: g[k][()][idx] for k in ("f_b", "D", "Omega_b", "Omega_m", "sigma_8")}
        obs["Omega_b_over_Omega_m"] = obs["Omega_b"] / obs["Omega_m"]
        if "f_b_M_mean" in g:
            obs["f_b_M"] = g["f_b_M_mean"][()][idx]
            obs["f_b_M_count"] = g["f_b_M_count"][()][idx]
        valid = g["D_valid"][()][idx]
    # guard: no feedback parameter (A_SN1, A_SN2, A_AGN1, A_AGN2) may appear among the observables
    for k in obs:
        assert not any(b in k for b in C.FORBIDDEN_FEATURES[:4]), f"forbidden feature {k}"
    # with box-level observables nothing is ragged: an entry is available wherever the target is finite
    mask = np.isfinite(y)
    sd = SuiteData(suite, set_name, tuple(redshifts), ids0, y, mask, obs, valid)
    if require_valid:
        sd = subset(sd, valid)
    return sd


def subset(sd: SuiteData, sel) -> SuiteData:
    """
    Select a subset of boxes, keeping every array aligned.

    Parameters
    ----------
    sd          ::  SuiteData
                    data to select from

    sel         ::  numpy.ndarray
                    boolean mask (n_box,) or integer indices of the boxes to keep

    Returns
    -------
    subset_data ::  SuiteData
                    the selected boxes
    """
    return SuiteData(sd.suite, sd.set_name, sd.redshifts, sd.box_ids[sel], sd.y[sel], sd.mask[sel],
                     {k: v[sel] for k, v in sd.obs.items()}, sd.valid[sel])


def _load_zfb(suite, set_name, redshifts, ids0, y, require_valid):
    """
    Attach per-(box, z) observables from observables_zfb.h5 (f_b, D, f_b_M at each z; cosmology per box).
    Entry mask = block validity (f_b valid, D(z) > 0) repeated over k, AND finite target. Never imputed.

    Parameters
    ----------
    suite           ::  str
                        one of C.SUITES

    set_name        ::  str
                        "LH"

    redshifts       ::  tuple of float
                        redshift blocks of `y`; each must be one of the file's tabulated redshifts

    ids0            ::  numpy.ndarray
                        (n_box,) box ids in the row order of `y`

    y               ::  numpy.ndarray
                        (n_box, n_k * n_z) targets

    require_valid   ::  bool
                        if True, drop boxes with no valid redshift block

    Returns
    -------
    data            ::  SuiteData
                        targets, mask and observables; obs["f_b"], obs["D"] are (n_box, n_z), obs["f_b_M"] is
                        (n_box, n_z, 6); `valid` is True for boxes with at least one valid block
    """
    with h5py.File(log_read(C.OBS_ZFB), "r") as f:
        # columns of the requested redshifts in the file's 12-value grid
        zg = [float(v) for v in f["redshifts"][()]]
        zi = [zg.index(z) for z in redshifts]                   # exact registered labels, asserted by index()
        g = f[f"{suite}/{set_name}"]
        oid = g["box_ids"][()].astype(str)
        pos = {b: i for i, b in enumerate(oid)}
        idx = np.array([pos[b] for b in ids0])                  # join by box_id
        # per-z observables (n_box, n_z) and box-level cosmology (n_box,)
        obs = {k: g[k][()][idx][:, zi] for k in ("f_b", "D")}
        for k in ("Omega_b", "Omega_m", "sigma_8"):
            obs[k] = g[k][()][idx]
        obs["Omega_b_over_Omega_m"] = obs["Omega_b"] / obs["Omega_m"]
        obs["f_b_M"] = g["f_b_M_mean"][()][idx][:, zi, :]       # (n_box, n_z, 6)
        obs["f_b_M_count"] = g["f_b_M_count"][()][idx][:, zi, :]
        bv = g["block_valid"][()][idx][:, zi]                    # (n_box, n_z) bool
    # guard: no feedback parameter may appear among the observables
    for k in obs:
        assert not any(b in k for b in C.FORBIDDEN_FEATURES[:4]), f"forbidden feature {k}"
    assert np.all(np.isfinite(obs["D"][bv]) & (obs["D"][bv] > 0))
    # entry mask (n_box, n_z * n_k): each block's validity repeated over its n_k bins, k fastest, as in y
    mask = np.repeat(bv, C.N_K, axis=1) & np.isfinite(y)
    # a box is valid if any of its (z, k) entries is available
    sd = SuiteData(suite, set_name, tuple(redshifts), ids0, y, mask, obs, mask.reshape(len(y), len(redshifts), C.N_K).any(axis=2).any(axis=1))
    if require_valid:
        sd = subset(sd, sd.valid)
    return sd
