"""
Per-box halo observables at z = 0 from the CAMELS halo profile catalogues: f_b, D and the per-mass-bin f_b.

Definitions
-----------
f_b      = mean over halos with FB_MASS_MIN < M200c < FB_MASS_MAX of halo/f_baryon_200c  (mean_ratio)
D        = OmegaBaryon/Omega_m - f_b      (the baryon deficit of the halos relative to the cosmic baryon fraction)
f_b_M    = the catalogue's stacked f_baryon_200c in each of its mass bins (mean and halo count per bin)
Never imputed, never floored: no in-mask halo -> f_b = NaN with a reason in f_b_source; D <= 0 or
non-finite -> D_valid = False and the box is excluded downstream.
Subgrid (feedback) parameters are written ONLY to the group 'diagnostic_labels_NOT_FEATURES', so no equation can
use them.

Pipeline position
-----------------
Reads:  DATA_ROOT/Profiles/<Suite>/<Set>/<box>/profiles_z000_snap090.hdf5 (LH and CV boxes of the four suites), and
        the box lists of the raw power-spectrum folders. DATA_ROOT is $CAMELS_RAW_DATA (core/common/config.py); without
        it the script stops with a message on what is needed.
Writes: artifacts/data/observables_z000.h5, groups <Suite>/<Set> with one entry per box:
          box_ids, f_b, D, D_valid, Omega_b, Omega_m, sigma_8, n_halo_in_mask, f_b_source, Omega_b_source,
          f_b_M_mean and f_b_M_count (n_box, n_mass_bins), f_b_M_edges_log10 (log10 M200c [Msun/h] bin edges),
          diagnostic_labels_NOT_FEATURES/{A_SN1, A_SN2, A_AGN1, A_AGN2, seed};
        C.LOGS/observables_summary.json (exclusion counts per suite and set, and the SHA-256 of the file).
Read by: core/data/suppression_io.py, for the CV set (the LH observables come from observables_zfb.h5).

Usage:  python -m core.data.observables
"""
import hashlib
import json
from multiprocessing import Pool

import h5py
import numpy as np

from ..common import config as C
from ..common import provenance as P
from . import loader as L


def _one_box(suite, set_name, box):
    """
    Measure the observables of one box from its z = 0 halo profile catalogue.

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES

    set_name    ::  str
                    "LH" or "CV"

    box         ::  str
                    box directory name, e.g. "LH_0"

    Returns
    -------
    rec         ::  dict
                    "box_id", "f_b" (NaN if no halo in the mass window), "f_b_source" (how f_b was obtained, or why
                    it is missing), "n_halo_in_mask", "Omega_b", "Omega_b_source", "Omega_m", "sigma_8",
                    "f_b_M" (dict with per-mass-bin "mean", "count" and "edges_log10", or None) and "labels"
                    (the box's feedback parameters and seed, for diagnostics only)
    """
    path = C.DATA_ROOT / C.PROFILE_DIR / suite / set_name / box / C.PROFILE_FILE
    rec = {"box_id": box}

    # a box without a profile file gets NaN observables and is later excluded through D_valid = False
    if not path.exists():
        rec.update(f_b=np.nan, f_b_source="profile file missing", n_halo_in_mask=0, Omega_b=np.nan,
                   Omega_b_source="missing", Omega_m=np.nan, sigma_8=np.nan, f_b_M=None, labels={})
        return rec

    with h5py.File(P.log_read(path), "r") as f:
        # per-halo mass and baryon fraction inside R200c
        M = f["halo/M200c_Msun_h"][()]                 # M200c, Msun/h
        fb_h = f["halo/f_baryon_200c"][()]             # M_baryon(<R200c) / M200c per halo

        # f_b = mean of the per-halo ratios over halos in the mass window (both ends exclusive)
        m = (M > C.FB_MASS_MIN) & (M < C.FB_MASS_MAX) & np.isfinite(fb_h)
        n = int(m.sum())
        if n >= C.FB_MIN_HALOS:
            rec["f_b"], rec["f_b_source"] = float(np.mean(fb_h[m])), f"mean_ratio over {n} halos"
        else:
            rec["f_b"] = np.nan
            rec["f_b_source"] = f"no halo with {C.FB_MASS_MIN:.0e}<M200c<{C.FB_MASS_MAX:.0e} (catalog has {len(M)})"
        rec["n_halo_in_mask"] = n

        # cosmology of the box: Omega_b from the file attribute when present, else the registered CAMELS value
        if "OmegaBaryon" in f.attrs:
            rec["Omega_b"], rec["Omega_b_source"] = float(f.attrs["OmegaBaryon"]), "attr OmegaBaryon"
        else:
            rec["Omega_b"], rec["Omega_b_source"] = C.OMEGA_B_FALLBACK, "REGISTERED FALLBACK 0.049"
        sp = f["simulation_parameters"]
        rec["Omega_m"] = float(sp["Omega_m"][()])
        rec["sigma_8"] = float(sp["sigma_8"][()])

        # stacked f_baryon_200c in mass bins (optional group in the catalogue)
        st = f.get("stacks/f_baryon_200c")
        if st is not None:
            rec["f_b_M"] = {"mean": st["mean"][()], "count": st["count"][()],
                            "edges_log10": f["stacks/mass_bin_edges_log10_M200c_Msun_h"][()]}
        else:
            rec["f_b_M"] = None

        # feedback parameters and seed: kept only as diagnostic labels, never as equation features
        rec["labels"] = {k: float(sp[k][()]) for k in ("A_SN1", "A_SN2", "A_AGN1", "A_AGN2", "seed") if k in sp}
    return rec


def _one_set(args):
    """
    Measure the observables of every box of one (suite, set); one worker task of `build`.

    Parameters
    ----------
    args        ::  tuple (str, str)
                    (suite, set_name)

    Returns
    -------
    result      ::  tuple (str, str, list[dict], list[str])
                    suite, set_name, one record per box from `_one_box` (box order of loader.list_boxes), and the
                    files this worker read
    """
    suite, set_name = args
    boxes = L.list_boxes(suite, set_name)
    return suite, set_name, [_one_box(suite, set_name, b) for b in boxes], P.reads()


def build(nproc=6):
    """
    Measure the observables of all boxes of the four suites (LH and CV) and write observables_z000.h5.

    Parameters
    ----------
    nproc       ::  int
                    number of worker processes (at most the 8 suite-set pairs are used)

    Returns
    -------
    out         ::  pathlib.Path
                    the written file, artifacts/data/observables_z000.h5
    """
    # stop early, with a message on what is needed, if the raw folders are not there: the box lists come from the
    # power-spectrum folders, the observables from the halo profile catalogues
    needed_folders = L.raw_power_spectrum_folders()
    needed_folders[C.PROFILE_DIR] = f"halo profile catalogues <Suite>/<Set>/<box>/{C.PROFILE_FILE}"
    L.require_raw_data(needed_folders)

    # one parallel task per (suite, set)
    tasks = [(s, st) for s in C.SUITES for st in C.SCORED_SETS]
    with Pool(min(nproc, len(tasks))) as pool:
        res = pool.map(_one_set, tasks)
    # every file the workers read must lie inside the repository or the raw-data folder
    bad = [p for r in res for p in r[3] if not (p.startswith(str(C.REPOSITORY_ROOT)) or p.startswith(str(C.DATA_ROOT)))]
    assert not bad, f"out-of-scope reads: {bad[:3]}"
    out = C.DATA_OUT / "observables_z000.h5"
    C.DATA_OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    with h5py.File(out, "w") as f:
        f.attrs["_provenance"] = P.dumps(P.provenance("observables", redshifts=[0.0],
                                                      fb_min_halos=C.FB_MIN_HALOS,
                                                      definition="D = OmegaBaryon/Omega_m - f_b,200c(z=0)"))
        for suite, set_name, recs, _ in res:
            g = f.create_group(f"{suite}/{set_name}")

            # box-level arrays, one entry per box in the order of `recs`
            fb = np.array([r["f_b"] for r in recs])
            ob = np.array([r["Omega_b"] for r in recs])
            om = np.array([r["Omega_m"] for r in recs])
            D = ob / om - fb                      # NaN propagates; never floored
            valid = np.isfinite(D) & (D > 0)      # boxes kept by the engine (require_valid in suppression_io.load)
            g.create_dataset("box_ids", data=np.array([r["box_id"] for r in recs], dtype="S16"))
            g.create_dataset("f_b", data=fb)
            g.create_dataset("D", data=D)
            g.create_dataset("D_valid", data=valid)
            g.create_dataset("Omega_b", data=ob)
            g.create_dataset("Omega_m", data=om)
            g.create_dataset("sigma_8", data=np.array([r["sigma_8"] for r in recs]))
            g.create_dataset("n_halo_in_mask", data=np.array([r["n_halo_in_mask"] for r in recs]))
            g.create_dataset("f_b_source", data=np.array([r["f_b_source"] for r in recs], dtype="S96"))
            g.create_dataset("Omega_b_source", data=np.array([r["Omega_b_source"] for r in recs], dtype="S32"))

            # per-mass-bin f_b, shape (n_box, n_mass_bins); boxes without stacks keep NaN means and zero counts.
            # All boxes must share the same mass-bin edges (asserted).
            has = [r["f_b_M"] is not None for r in recs]
            if any(has):
                ref = next(r["f_b_M"] for r in recs if r["f_b_M"] is not None)
                nb = len(ref["mean"])
                fbm = np.full((len(recs), nb), np.nan); cnt = np.zeros((len(recs), nb), int)
                for i, r in enumerate(recs):
                    if r["f_b_M"] is not None:
                        assert np.array_equal(r["f_b_M"]["edges_log10"], ref["edges_log10"])
                        fbm[i], cnt[i] = r["f_b_M"]["mean"], r["f_b_M"]["count"]
                g.create_dataset("f_b_M_mean", data=fbm)
                g.create_dataset("f_b_M_count", data=cnt)
                g.create_dataset("f_b_M_edges_log10", data=ref["edges_log10"])

            # feedback parameters go to a separate, clearly named group (NaN where a box lacks them)
            d = g.create_group("diagnostic_labels_NOT_FEATURES")
            for k in C.FORBIDDEN_FEATURES:
                d.create_dataset(k, data=np.array([r["labels"].get(k, np.nan) for r in recs]))

            # count the excluded boxes by reason, for the summary log
            excl = ~valid
            missing = np.array([r["f_b_source"] == "profile file missing" for r in recs])
            nohalo = np.array([r["f_b_source"].startswith("no halo") for r in recs])
            dnonpos = excl & ~missing & ~nohalo           # halos measured but D <= 0 (f_b >= cosmic)
            summary[f"{suite}/{set_name}"] = {
                "n_box": len(recs), "n_excluded": int(excl.sum()),
                "n_excluded_profile_file_absent": int(missing.sum()),
                "n_excluded_no_halo_in_mask": int(nohalo.sum()),
                "n_excluded_D_nonpositive": int(dnonpos.sum()),
                "profile_absent_box_ids": [r["box_id"] for r, m in zip(recs, missing) if m],
                "n_profile_present_Omega_b_fallback": int(sum(r["Omega_b_source"] not in ("attr OmegaBaryon", "missing")
                                                              for r in recs)),
                "Omega_m_median_no_halo_excluded": float(np.median(om[nohalo])) if nohalo.any() else None,
                "Omega_m_median_retained": float(np.median(om[valid])) if valid.any() else None,
                "Omega_m_of_profile_absent": "unknown in scope (no parameter source in DATA_ROOT)",
            }
    # checksum of the written file and the exclusion summary go to the log folder
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    C.LOGS.mkdir(parents=True, exist_ok=True)
    (C.LOGS / "observables_summary.json").write_text(json.dumps({"path": str(out), "sha256": sha,
                                                                  "summary": summary}, indent=1))
    print(json.dumps(summary, indent=1))
    return out


if __name__ == "__main__":
    build()
