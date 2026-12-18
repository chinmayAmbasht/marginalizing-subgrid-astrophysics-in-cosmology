"""
Full scoring of frozen forms with the shared-coefficient engine: Gate 0 (G0_1-3 + G0_U), cross-suite folds on the
41-node grid, ladder -> log Z_cross, per-suite chi^2, and the zero-shot L.

For each form id: the form is rebuilt from its frozen record, checked by Gate 0, and the four leave-one-suite-out fold
priors are fitted; the forward ladder then selects the marginalization set R by log Z_cross, and the zero-shot loss,
the upturn check G0_U and the chi^2 screen are added. One row per form goes to the registry and the full record to a
JSON file. The paper's per-box evidence is computed by perbox_evidence/ and agentic_loop/, which reuse
`build_blocks` from this module (see the README).

Pipeline position
-----------------
Reads:  the freeze file (core/engine/registry.py; artifacts/candidates_frozen.jsonl or PK_FROZEN) and the processed
        data in artifacts/data/ (via core/data/suppression_io.py)
Writes: <C.NS>/registry.csv (one row per form), <C.NS>/scores/<form_id>.json (ladder, folds, Gate 0, chi^2),
        <C.NS>/logs/score_<form_id>.log; with PK_NO_REGISTRY=1, <C.NS>/scores/registry_rows/<form_id>.json instead of
        the registry row

Usage:  python -m core.run.score_forms --forms ID [ID ...] [--nproc 1] [--max-boxes N]
        (--nproc 1 scores forms one after another and lets PK_NPAR parallelize inside each form; --nproc N > 1 scores
        N forms at once; --max-boxes N keeps only the first N scored LH boxes of each suite, a test of the pipeline
        on a subset of the data whose scores are not those of the full run)

Example: score the rank 1 trial of the agentic loop (frozen in agentic_loop/harness/candidates_frozen.jsonl) with
this engine, writing into cache/score_forms/ instead of artifacts/ (about 10 minutes on one core):
        PK_FROZEN=agentic_loop/harness/candidates_frozen.jsonl PK_NS_DIR=cache/score_forms \
            python -m core.run.score_forms --forms T64

Environment: PK_MAX_BOXES=N has the same effect as --max-boxes N (the option sets it, so worker processes see it).
"""
import argparse
import json
import os
import time
import traceback
from multiprocessing import Pool

# one BLAS/OpenMP thread per process: the parallelism comes from the process pools (--nproc, PK_NPAR) instead
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

from ..common import config as C
from ..common import provenance as P
from ..data import suppression_io as IO
from ..engine import chi2 as X2
from ..engine import cov as CV
from ..engine import evidence as E
from ..engine import gate0 as G0
from ..engine import registry as REG
from ..engine import scoring as SC
from ..engine.forms import Form, obs_with_fbm

SCORES = C.NS / "scores"                 # folder of the per-form JSON records
MAX_BOXES_VARIABLE = "PK_MAX_BOXES"      # environment variable of the reduced test run (unset: every scored box)


def form_from_frozen(row, n_nodes=None) -> Form:
    """
    Rebuild a Form from its frozen row, optionally forcing the number of grid nodes of every nonlinear coefficient.

    Parameters
    ----------
    row         ::  dict
                    a row of the freeze file (its "record" holds the form)

    n_nodes     ::  int or None
                    nodes per nonlinear coefficient; None keeps the frozen value (or C.NL_GRID_NODES if absent)

    Returns
    -------
    form        ::  Form
    """
    r = dict(row["record"])
    # n_nodes given: drop the frozen n_nodes and use n_nodes; n_nodes None: keep the frozen spec, with
    # C.NL_GRID_NODES only as the default when the spec has no n_nodes
    nl = {k: {"n_nodes": n_nodes or C.NL_GRID_NODES, **({k2: v2 for k2, v2 in v.items() if k2 != "n_nodes"} if n_nodes else v)}
          for k, v in r["nl"].items()}
    return Form(r["form_id"], r["expr"], r["lin"], nl, r["roles"], r["features"], r.get("notes", ""))


def build_blocks(form, redshifts):
    """
    Load the scored boxes of every suite for one form, with each suite's C_fv.

    A box is scored if its observables are valid, every feature the form uses is finite, and at least one redshift
    block remains available.

    Parameters
    ----------
    form        ::  Form
                    the equation (its features decide which boxes are usable)

    redshifts   ::  sequence of float
                    redshift blocks

    Returns
    -------
    blocks      ::  dict
                    suite -> SuiteBlock (LH boxes, the form's features only, C_fv from the suite's CV boxes)

    nscored     ::  dict
                    suite -> number of scored boxes

    nexcl       ::  dict
                    suite -> number of valid boxes excluded (a used feature not finite, or no available block, or
                    beyond the first PK_MAX_BOXES scored boxes in a reduced test run)
    """
    # reduced test run: keep only the first max_boxes scored boxes of each suite (None: all of them)
    max_boxes_text = os.environ.get(MAX_BOXES_VARIABLE)
    max_boxes = int(max_boxes_text) if max_boxes_text else None

    blocks, nscored, nexcl = {}, {}, {}
    for s in C.SUITES:
        # LH boxes (fitted and scored) and their observables, with f_b_M split into f_b_M_0 ... f_b_M_5
        d = IO.load(s, "LH", redshifts)
        obs = obs_with_fbm(d.obs)
        ok = form.feature_ok(obs)
        # C_fv of the suite from all its CV boxes
        cv = IO.load(s, "CV", redshifts, require_valid=False)
        cf = CV.cfv(cv.y, len(redshifts))
        fb = form.feature_block_ok(obs)            # a block is scored only where every feature the form uses is finite
        mask = d.mask & (np.repeat(fb, C.N_K, axis=1) if fb.ndim == 2 else fb[:, None])
        ok &= mask.any(axis=1)
        if max_boxes is not None:
            scored_rows = np.flatnonzero(ok)            # row indices of the scored boxes, in box order
            ok[scored_rows[max_boxes:]] = False
        blocks[s] = E.SuiteBlock(s, {f: np.asarray(obs[f])[ok] for f in form.features}, d.y[ok], mask[ok], cf["C"])
        nscored[s] = int(ok.sum()); nexcl[s] = int((~ok).sum())
    return blocks, nscored, nexcl


def _upsert(row):
    """
    Write one registry row. With PK_NO_REGISTRY=1 (e.g. many cluster jobs at once) each job writes only its row
    as <C.NS>/scores/registry_rows/<form_id>.json, and the registry is rebuilt from those files afterwards.

    Parameters
    ----------
    row         ::  dict
                    registry columns -> values

    Returns
    -------
    None
    """
    if os.environ.get("PK_NO_REGISTRY"):
        d = SCORES / "registry_rows"; d.mkdir(parents=True, exist_ok=True)
        # write to a hidden temporary file and rename, so a partly written file is never seen
        tmp = d / f".{row['form_id']}.json.tmp"
        tmp.write_text(json.dumps(REG._clean(row), indent=1, default=str)); os.replace(tmp, d / f"{row['form_id']}.json")
        return
    REG.upsert(row)


def _log(fid, msg):
    """
    Append a time-stamped line to the form's log file, <C.LOGS>/score_<form_id>.log.

    Parameters
    ----------
    fid         ::  str
                    form id

    msg         ::  str
                    message

    Returns
    -------
    None
    """
    C.LOGS.mkdir(parents=True, exist_ok=True)
    with open(C.LOGS / f"score_{fid}.log", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def score_one(row):
    """
    Score one frozen form and record the result (or the failure) in the registry and the scores folder.

    Parameters
    ----------
    row         ::  dict
                    a row of the freeze file

    Returns
    -------
    result      ::  tuple (str, str)
                    (form_id, status) with status "ok", "unscorable" (the form does not compile) or "error"
    """
    redshifts = C.REDSHIFTS
    fid = row["form_id"]
    t0 = time.time()
    base = {"form_id": fid, "symbolic_expr": row["expr"], "seed": C.SEED}

    # rebuild the form on the full 41-node grid; a form that does not compile is recorded as unscorable
    try:
        # loop freezes may carry a coarser nonlinear grid; full scoring uses C.NL_GRID_NODES = 41 nodes
        form = form_from_frozen(row, n_nodes=C.NL_GRID_NODES)
        assert all(v.n_nodes == C.NL_GRID_NODES for v in form.nl.values())
    except Exception as ex:      # noqa: BLE001 -- unscorable as submitted; never repaired
        _upsert({**base, "notes": f"UNSCORABLE as submitted: {type(ex).__name__}: {ex}",
                 "_provenance": P.provenance("unscorable", redshifts=list(redshifts))})
        _log(fid, f"unscorable: {ex}")
        return fid, "unscorable"
    try:
        base.update(n_coeff=form.n_coeff, coeff_roles=form.roles)

        # 1. physical checks G0_1-3 (recorded; the scores below do not depend on them)
        g0 = G0.check(form, redshifts=redshifts)
        _log(fid, f"gate0 G0_1-3 {g0['gate0_passed']}")

        # 2. data and the four leave-one-suite-out fold priors
        blocks, nscored, nexcl = build_blocks(form, redshifts)
        folds = SC.cross_suite_folds(form, blocks, redshifts)
        _log(fid, f"folds done {time.time()-t0:.0f}s")

        # 3. forward ladder over marginalization sets -> log Z_cross of the selected set R
        lad = SC.ladder(form, folds, blocks, redshifts)
        _log(fid, f"ladder done R={lad['selected_R']} {time.time()-t0:.0f}s")
        R = lad["selected_R"]
        sel = lad["steps"][[s["R"] for s in lad["steps"]].index(R)] if R else lad["steps"][0]

        # 4. reporting quantities: zero-shot loss, upturn check, chi^2 screen
        lz = SC.L_zero_shot(form, folds, blocks, redshifts)
        fold_par = X2.fold_params(folds)
        g0 = G0.apply_upturn(g0, G0.upturn(form, fold_par, blocks, redshifts))
        _log(fid, f"gate0 with G0_U {g0['gate0_passed']} (G0_U {g0['G0_U']})")
        x2 = X2.per_suite(form, fold_par, blocks, redshifts)
        _log(fid, f"chi2 mean {x2['mean']:.3f} std {x2['std']:.3f} {time.time()-t0:.0f}s")

        # 5. assemble the registry row; mu and Sigma are averaged over the four folds for the summary columns
        prov = P.provenance("cross_suite_logZ", redshifts=list(redshifts), quad_nodes=E.QUAD_NODES,
                            n_alternations=E.N_ALTERNATIONS, n_boxes_scored=nscored, n_boxes_feature_excluded=nexcl)
        mu_all = np.mean([np.array(f.s2.mu) for f in folds.values()], axis=0)
        Sig_all = np.mean([np.array(f.s2.Sigma) for f in folds.values()], axis=0)
        ev = np.linalg.eigvalsh(Sig_all)
        out = {
            **base,
            "G0_1": g0["G0_1"], "G0_2": g0["G0_2"], "G0_3": g0["G0_3"], "G0_U": g0["G0_U"], "gate0_passed": g0["gate0_passed"],
            "G0_by_redshift": g0["G0_by_redshift"], "G0_early_time_flag": g0["G0_early_time_flag"],
            "marg_coords": R, "n_marginalized": len(R), "ladder_mode": "forward one-at-a-time, sigma_fold ddof=1",
            "S_cross": lad["logZ_cross"], "sigma_fold": sel["sigma_fold"], "S_cross_by_marg_set": lad["all_tried"],
            "rank_promotion_arithmetic": lad["steps"],
            "L_zero_shot": lz["L_zero_shot"],
            "chi2_nu_per_suite": x2["per_suite"], "chi2_nu_mean": x2["mean"], "chi2_nu_std": x2["std"],
            "chi2_nu_Cfv_Cdisc_per_suite": x2["per_suite_Cfv_Cdisc"], "presentable": x2["presentable"],
            "n_boxes_scored": nscored,
            "n_boxz_scored": {s: int(b.mask.reshape(len(b.y), len(redshifts), C.N_K)[:, :, 0].sum()) for s, b in blocks.items()},
            "tail_mass": sel.get("tail", {}),
            "mu": dict(zip(folds[C.SUITES[0]].coeff_order, mu_all.tolist())),
            "Sigma_suite_eigenvalues": ev.tolist(),
            "variance_fraction": (ev / ev.sum()).tolist() if ev.sum() > 0 else None,
            "C_finite_volume": "per-suite, 27 CV boxes, shrink 0.10, Hartlap reported not applied",
            "C_discrepancy": {j: float(np.sum(v["cdisc_diag"])) for j, v in fold_par.items()},
            "cfv_assembly": C.CFV_ASSEMBLY, "notes": f"elapsed {time.time()-t0:.0f}s; v2 zfb6, 16 k-bins <= {C.KMAX}",
            "_provenance": prov,
        }

        # 6. write the registry row and the full JSON record (temporary file + rename)
        _upsert(out)
        SCORES.mkdir(parents=True, exist_ok=True)
        tmpf = SCORES / f".{fid}.json.tmp"
        tmpf.write_text(json.dumps({"row": REG._clean(out), "ladder": REG._clean(lad), "L_zero_shot": lz, "folds": fold_par,
                                    "gate0": REG._clean(g0), "chi2": REG._clean(x2), "_provenance": prov}, indent=1, default=str))
        os.replace(tmpf, SCORES / f"{fid}.json")
        _log(fid, f"DONE logZ_cross={lad['logZ_cross']:.2f} {time.time()-t0:.0f}s")
        return fid, "ok"
    except Exception as ex:      # noqa: BLE001 -- record the failure, never delete
        _log(fid, f"ERROR {traceback.format_exc()}")
        _upsert({**base, "notes": f"SCORING ERROR (recorded, not a rejection): {type(ex).__name__}: {ex}",
                 "_provenance": P.provenance("scoring_error", redshifts=list(redshifts))})
        return fid, "error"


def main():
    """
    Command-line entry point: score the requested frozen forms, serially or in a process pool.

    Returns
    -------
    None
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", required=True)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--max-boxes", type=int, default=None,
                    help="reduced test run: score only the first N scored LH boxes of each suite")
    a = ap.parse_args()
    # the environment variable reaches build_blocks in this process and in the worker processes of the pool
    if a.max_boxes is not None:
        os.environ[MAX_BOXES_VARIABLE] = str(a.max_boxes)
    # every requested id must already be frozen
    rows = [r for r in REG.frozen_rows() if r["form_id"] in a.forms]
    assert {r["form_id"] for r in rows} == set(a.forms), f"not frozen: {set(a.forms) - {r['form_id'] for r in rows}}"
    print(f"scoring {len(rows)} forms at z={list(C.REDSHIFTS)}", flush=True)
    if a.nproc == 1:                     # in-process, so PK_NPAR can parallelize inside the form
        for r in rows:
            print("%s: %s" % score_one(r), flush=True)
        return
    # maxtasksperchild=1: a fresh process per form
    with Pool(a.nproc, maxtasksperchild=1) as pool:
        for fid, st in pool.imap_unordered(score_one, rows):
            print(f"{fid}: {st}", flush=True)


if __name__ == "__main__":
    main()
