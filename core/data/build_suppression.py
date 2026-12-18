"""
Build the suppression S(k, z) = P_hydro/P_dm - 1 of every CAMELS box from the raw power spectra.

For each suite (IllustrisTNG, SIMBA, Astrid, Swift-EAGLE) and each scored set (LH, CV), every box has a hydro run and a
gravity-only (DM) run from the same initial conditions. The total-matter spectra of the pair, on the native 443-bin
k grid, give S(k) = P_hydro(k)/P_dm(k) - 1 on all k (the "allk" file); the engine later picks its 16 bins from it
(core/data/suppression_io.py).

Pipeline position
-----------------
Reads:  DATA_ROOT/<suite dir>/<Set>/<box>/Pk_m_z=<label>.txt (hydro and DM; see core/data/loader.py). DATA_ROOT is
        $CAMELS_RAW_DATA (core/common/config.py); without it the script stops with a message on what to download.
Writes: artifacts/data/pk_suppression_z<ZZZ>_allk.h5, one file per redshift (ZZZ = 100 z, e.g. z000), with
          k_hmpc                       root dataset, the native k grid in h/Mpc (443 values)
          <Suite>/<Set>/box_ids        box names, e.g. "LH_0"
          <Suite>/<Set>/delta          S(k) per box, shape (n_box, 443)
        and attributes redshift_anchor, definition, k_nyquist and _provenance (JSON, including the map from the
        requested redshift to the label of each directory);
        a short JSON log with the SHA-256 of each written file in C.LOGS.
Read by: core/data/suppression_io.py (the engine), pspace/pk_data.py and several figure scripts.

Usage:  python -m core.data.build_suppression [--z 0.00 0.47 ...] [--nproc 6]
"""
import argparse
import hashlib
import json
from multiprocessing import Pool

import h5py
import numpy as np

from ..common import config as C
from ..common import provenance as P
from . import loader as L


def reference_k() -> np.ndarray:
    """
    Read the reference k grid: the native grid of IllustrisTNG LH_0 (hydro) at the z = 0 label.

    Every other suite's native grid is checked against it (they agree to < 1e-8 relative) and the output file stores it.

    Returns
    -------
    k           ::  numpy.ndarray
                    1d array of 443 wavenumbers in h/Mpc
    """
    k, _ = L.read_pk(L.pk_path("IllustrisTNG", "hydro", "LH", "LH_0", L.match_label(0.0, L.available_labels("IllustrisTNG", "hydro"))))
    return k


def _build_one(args):
    """
    Compute S(k) at every requested redshift for all boxes of one (suite, set); one worker task of `build`.

    Parameters
    ----------
    args        ::  tuple (str, str, tuple of float)
                    (suite, set_name, redshifts), e.g. ("SIMBA", "LH", (0.0,))

    Returns
    -------
    result      ::  dict
                    "suite", "set", "boxes" (list of box ids), "delta" ({z: array (n_box, 443)} of S(k)),
                    "labels_used" (the file labels read at each z, for hydro and DM), "k_rel_offset_vs_ref" (largest
                    relative difference between this suite's k grid and the reference grid) and "reads" (files read)
    """
    suite, set_name, redshifts = args
    k_ref = reference_k()
    boxes = L.list_boxes(suite, set_name)
    # one output array per redshift: rows = boxes in `boxes` order, columns = the 443 native k bins
    delta = {z: np.empty((len(boxes), C.N_K_RAW)) for z in redshifts}
    used = {z: {"hydro": set(), "dm": set()} for z in redshifts}
    max_off, k_native0 = 0.0, None
    for i, b in enumerate(boxes):
        for z in redshifts:
            # resolve the file label of this box's snapshot nearest to z, separately for hydro and DM
            lh = L.box_label(suite, "hydro", set_name, b, z)
            ld = L.box_label(suite, "dm", set_name, b, z)
            used[z]["hydro"].add(lh); used[z]["dm"].add(ld)
            kh, ph = L.read_pk(L.pk_path(suite, "hydro", set_name, b, lh))
            kd, pd = L.read_pk(L.pk_path(suite, "dm", set_name, b, ld))
            if k_native0 is None:
                k_native0 = kh
            # k grid identical across redshift and boxes within a suite (asserted bitwise), and hydro==DM
            assert np.array_equal(kh, k_native0), f"{suite}/{set_name}/{b} z={z}: k differs within suite"
            assert np.array_equal(kd, kh) or np.max(np.abs(kd / kh - 1)) < C.K_GRID_NORMALIZE_TOL
            # check that this suite's grid matches the reference grid (Swift-EAGLE differs by ~5e-10) and record
            # the offset; the output then uses the reference grid for all suites
            _, off = L.common_k(kh, k_ref)
            max_off = max(max_off, off)
            # the suppression, bin by bin on the native grid
            delta[z][i] = ph / pd - 1.0
    return {"suite": suite, "set": set_name, "boxes": boxes, "delta": delta,
            "labels_used": {f"{z:.2f}": {k: sorted(v) for k, v in u.items()} for z, u in used.items()},
            "k_rel_offset_vs_ref": max_off, "reads": P.reads()}


def build(redshifts, nproc=6):
    """
    Build and write one pk_suppression_z<ZZZ>_allk.h5 file per redshift, covering all suites and scored sets.

    The (suite, set) pairs run in parallel worker processes; their results are then written in the order of
    C.SUITES and C.SCORED_SETS.

    Parameters
    ----------
    redshifts   ::  sequence of float
                    redshifts to build, e.g. [0.0]

    nproc       ::  int
                    number of worker processes (at most the 8 suite-set pairs are used)

    Returns
    -------
    written     ::  dict
                    {"0.00": {"path": str, "sha256": str}, ...}, one entry per written file
    """
    # stop early, with a message on what to download, if the raw power spectra are not there
    L.require_raw_data(L.raw_power_spectrum_folders())
    C.DATA_OUT.mkdir(parents=True, exist_ok=True)
    # one task per (suite, set): 4 suites x 2 sets = 8 tasks
    tasks = [(s, st, tuple(redshifts)) for s in C.SUITES for st in C.SCORED_SETS]
    with Pool(min(nproc, len(tasks))) as pool:
        results = pool.map(_build_one, tasks)
    k_ref = reference_k()
    lmap = L.label_map(redshifts)

    # every file the workers read must lie inside the repository or the raw-data folder
    n_reads = sum(len(r["reads"]) for r in results)
    bad = [p for r in results for p in r["reads"]
           if not (p.startswith(str(C.REPOSITORY_ROOT)) or p.startswith(str(C.DATA_ROOT)))]
    assert not bad, f"out-of-scope reads: {bad[:3]}"

    written = {}
    for z in redshifts:
        # file name: z = 0.47 -> "z047"
        out = C.DATA_OUT / f"pk_suppression_z{int(round(z * 100)):03d}_allk.h5"
        prov = P.provenance("data_build", redshifts=[z],
                            source="DATA_ROOT raw Pk_m_z=<label>.txt, hydro and DM",
                            definition="delta = P_hydro/P_dm - 1, total matter",
                            label_map=lmap[f"{z:.2f}"],
                            k_reference="IllustrisTNG/LH/LH_0 native grid",
                            k_rel_offset_vs_ref={f"{r['suite']}/{r['set']}": r["k_rel_offset_vs_ref"] for r in results},
                            labels_used={f"{r['suite']}/{r['set']}": r["labels_used"][f"{z:.2f}"] for r in results},
                            n_files_read_total=n_reads)
        with h5py.File(out, "w") as f:
            f.create_dataset("k_hmpc", data=k_ref)                 # (443,) h/Mpc
            f.attrs["redshift_anchor"] = z
            f.attrs["definition"] = "delta = P_hydro/P_dm - 1, matter"
            f.attrs["k_nyquist"] = C.K_NYQUIST
            f.attrs["_provenance"] = P.dumps(prov)
            for r in results:
                g = f.create_group(f"{r['suite']}/{r['set']}")
                g.create_dataset("box_ids", data=np.array(r["boxes"], dtype="S16"))   # fixed-length byte strings
                g.create_dataset("delta", data=r["delta"][z])     # (n_box, 443), S(k) per box
        # checksum so later readers can confirm they use exactly this file
        written[f"{z:.2f}"] = {"path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        print(f"wrote {out.name}")
    return written


if __name__ == "__main__":
    # command line: redshifts to build (default: the registered C.REDSHIFTS) and number of worker processes
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, nargs="+", default=list(C.REDSHIFTS))
    ap.add_argument("--nproc", type=int, default=6)
    a = ap.parse_args()
    w = build(a.z, a.nproc)
    # log the written paths and checksums, e.g. logs/build_suppression_0.00.json
    C.LOGS.mkdir(parents=True, exist_ok=True)
    (C.LOGS / f"build_suppression_{'_'.join(w)}.json").write_text(json.dumps(w, indent=1))
