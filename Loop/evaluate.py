"""
The earlier loop harness: score one submitted equation (a "form") at z = 0 and record it as the next trial.

What it is for in this release
------------------------------
The harness of the paper's loop, agentic_loop/evaluate_v4.py, imports this module and reuses its bookkeeping: the
trial records (trial_state.yaml), the lock that makes trials run one at a time (_acquire), the form limits (_check) and
the residual table the agents read (_residual_md). evaluate_v4.py replaces the engine and the score. The run() function
below is the earlier harness as a whole, which scores with the engine of core/ alone (log Z_cross with the forward
promotion ladder, C_fv + C_disc likelihood). It is kept so that evaluate_v4.py runs unchanged; the paper's scores come
from evaluate_v4.py, never from run().

Settings of the earlier loop: z = 0 only, 16 k bins with k <= 9.92 h/Mpc, at most 6 coefficients of which 1-2 are
nonlinear (up to 6 nonlinear in "base mode", PK_ML4PS_BASE set, used for the seed forms).

A submission is a JSON file:
  {"expr": "...", "lin": ["A", ...], "nl": {"k0": {"lo": 0.1, "hi": 10, "spacing": "log"}, ...},
   "roles": {"A": "amplitude", "k0": "scale", ...}, "features": ["D", ...],
   "hypothesis": "...", "predicted_logZ_cross": 107500, "predicted_chi2_mean": 6.0}
run() assigns the next trial id T<nn>, freezes the form (candidates_frozen.jsonl) before any number exists, then runs
  Gate 0 (G0_1-3, the physical checks) -> leave-one-suite-out folds on the full grid (config.LOOP_NL_NODES = 41 nodes
  per nonlinear coefficient) -> G0_U (z = 0 end-slope band) -> log Z_cross with the forward promotion ladder (which
  coefficients each held-out suite marginalizes) -> per-suite chi^2_nu (C_fv, per-box MAP) and the benchmark losses
  L (zero-shot, and per-box MAP under the fold prior widened by 1.30).
Every submission counts against BUDGET (rejections included).

Files (in the harness folder LOOP: this Loop/ folder, or the folder named by PK_ML4PS_LOOP_DIR):
    trial_state.yaml          one record per trial, appended
    residuals/T<nn>.md        per-suite residual table of each scored trial
    presentable.jsonl         the trials that pass G0_U and the chi^2 bar
    candidates_frozen.jsonl   the freeze file (PK_FROZEN, default LOOP/candidates_frozen.jsonl)
    .trial.lock               held while a trial is scored
    ns/                       the engine's cache (PK_NS_DIR, default LOOP/ns)

Environment (optional): PK_ML4PS_LOOP_DIR (harness folder), PK_ML4PS_BUDGET (trial budget, default 50),
PK_ML4PS_BASE (base mode: up to 6 nonlinear coefficients), PK_NPAR (processes for the fold fits, default 4),
PK_NS_DIR and PK_FROZEN (engine cache and freeze file).

Usage (from the repository root):
    PK_ML4PS_LOOP_DIR=<empty folder> python -m Loop.evaluate <submission.json>
Without PK_ML4PS_LOOP_DIR the records are written into this Loop/ folder.
One trial takes about 8 minutes on one core (PK_NPAR=1; tested with agentic_loop/Base/sub/S1.json).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

#####################################################################
# Harness folder and engine environment (set before the engine is imported, which reads them)
#####################################################################
# LOOP: the harness folder (records, residual tables, lock); SBX: the repository root, put on sys.path so that
# core/ imports.
LOOP = Path(os.environ.get("PK_ML4PS_LOOP_DIR", Path(__file__).resolve().parent))
SBX = Path(__file__).resolve().parents[1]
os.environ.setdefault("PK_NS_DIR", str(LOOP / "ns"))                          # engine cache (config.NS)
os.environ.setdefault("PK_FROZEN", str(LOOP / "candidates_frozen.jsonl"))     # freeze file of core/engine/registry.py
os.environ.setdefault("PK_NPAR", "4")                                         # processes: the four folds in parallel
sys.path.insert(0, str(SBX))

import numpy as np
import yaml

# Engine modules of core/ (short names as in the earlier harness):
#   C config, X2 chi^2 per suite and residuals, G0 Gate 0, g0u_z0 the end-slope check G0_U, REG the freeze file,
#   SC fold fits, ladder and losses, Form with its allowed features and roles, build_blocks the per-suite data
from core.common import config as C
from core.engine import chi2 as X2
from core.engine import gate0 as G0
from core.engine import g0u_z0
from core.engine import registry as REG
from core.engine import scoring as SC
from core.engine.forms import ALLOWED_FEATURES, Form, ROLES
from core.run.score_forms import build_blocks

#####################################################################
# Settings
#####################################################################
# STATE trial records, PRES presentable trials, RESID residual tables, LOCK the one-trial-at-a-time lock file
STATE, PRES, RESID, LOCK = LOOP / "trial_state.yaml", LOOP / "presentable.jsonl", LOOP / "residuals", LOOP / ".trial.lock"
BUDGET = int(os.environ.get("PK_ML4PS_BUDGET", "50"))   # trials allowed (50 in the earlier loop; evaluate_v4.py sets its own)
LOCK_WAIT = 3600                                         # seconds to wait for another trial's lock


def _trials():
    '''
    The trial records written so far.

    Returns
    -------
    trials          ::   list
                         trial records (dicts) from trial_state.yaml; empty if the file does not exist yet
    '''
    return (yaml.safe_load(STATE.read_text()) or {}).get("trials", []) if STATE.exists() else []


def _append(rec):
    '''
    Append one record to trial_state.yaml. The new state goes to a temporary file that then replaces the old one, so a
    reader never sees a half-written file.

    Parameters
    ----------

    rec             ::   dict
                         the trial record (trial id, equation, status, scores)
    '''
    t = _trials() + [rec]
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump({"budget": BUDGET, "n_used": len(t), "trials": t}, sort_keys=False, width=120))
    os.replace(tmp, STATE)


def _check(sub):
    '''
    Check a submission against the form limits: at most C.MAX_COEFF coefficients, 1-2 nonlinear coefficients (up to 6
    in base mode), only allowed features, no forbidden feature (a simulation's feedback parameter or its seed) in the
    expression, and one allowed role for every coefficient.

    Parameters
    ----------

    sub             ::   dict
                         the submission JSON (expr, lin, nl, roles, features)


    Returns
    -------
    error           ::   str or None
                         the first broken limit, or None if the submission is within the limits
    '''
    lin, nl = list(sub.get("lin", [])), dict(sub.get("nl", {}))
    if len(lin) + len(nl) > C.MAX_COEFF:
        return f"{len(lin) + len(nl)} coefficients > {C.MAX_COEFF}"
    if not 1 <= len(nl) <= (6 if os.environ.get("PK_ML4PS_BASE") else 2):   # base mode: the seed forms (Base/, not the loop)
        return f"{len(nl)} nonlinear coefficients (need 1-2)"
    bad = [f for f in sub.get("features", []) if f not in ALLOWED_FEATURES]
    if bad:
        return f"features not allowed: {bad} (allowed: {list(ALLOWED_FEATURES)})"
    if any(x in sub.get("expr", "") for x in C.FORBIDDEN_FEATURES):
        return "forbidden feature in the expression"
    if set(sub.get("roles", {})) != set(lin) | set(nl) or not set(sub["roles"].values()) <= set(ROLES):
        return f"roles must cover every coefficient with one of {ROLES}"
    return None


def _residual_md(tid, expr, x2):
    '''
    Write the residual table residuals/<tid>.md: per held-out suite, the mean signed and the mean squared residual
    (data minus the per-box MAP prediction, in units of the C_fv diagonal sigma) at every (z, k). It is the feedback
    the agents read; it is never a score.

    Parameters
    ----------

    tid             ::   str
                         trial id, e.g. "T07"

    expr            ::   str
                         the form's expression

    x2              ::   dict
                         output of core.engine.chi2.per_suite ("residuals", "per_suite")
    '''
    z = list(C.REDSHIFTS)
    K = C.K_GRID                                                      # the 16 k nodes, h/Mpc
    L = [f"# Residuals {tid}", "", f"`{expr}`", "",
         "Per held-out suite (leave-one-suite-out, per-box MAP prediction): mean signed and mean squared residual in units of the "
         "C_fv diagonal sigma, per (z, k). Positive = data above the prediction.", ""]
    # One section per held-out suite j: a table of signed residuals and a table of squared residuals (rows: z)
    for j, r in x2["residuals"].items():
        L += [f"## {j} (held out; chi2_nu {x2['per_suite'][j]:.2f}, {r['n_box']} boxes)", "",
              "mean signed | " + " | ".join(f"k={k:.2f}" for k in K), "|".join(["---"] * (len(K) + 1))]
        L += [f"z={zz:.2f} | " + " | ".join(f"{v:+.2f}" for v in row) for zz, row in zip(z, r["resid_mean_signed"])]
        L += ["", "mean squared | " + " | ".join(f"k={k:.2f}" for k in K), "|".join(["---"] * (len(K) + 1))]
        L += [f"z={zz:.2f} | " + " | ".join(f"{v:.1f}" for v in row) for zz, row in zip(z, r["resid_mean_sq"])]
        L += [""]
    RESID.mkdir(exist_ok=True)
    (RESID / f"{tid}.md").write_text("\n".join(L))


def _holder_alive():
    '''
    Whether the process that holds the lock is still running (the lock file holds its process id).

    Returns
    -------
    alive           ::   bool
                         True if the holder runs (or, for a lock without a process id, if the lock is younger than
                         LOCK_WAIT seconds)
    '''
    try:
        pid = int(LOCK.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time() - LOCK.stat().st_mtime < LOCK_WAIT    # no pid (old-style lock): trust it for an hour
    # Signal 0 checks that the process exists without sending anything
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _acquire():
    '''
    Take the harness lock: wait while another agent's trial is being scored, and take over a lock whose process has
    died. The lock file is created atomically (O_CREAT | O_EXCL) and holds this process's id. Exits after LOCK_WAIT
    seconds of waiting.
    '''
    t0, said = time.time(), False
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            return
        except FileExistsError:
            # A lock exists: remove it if its holder has died, then try again at once
            try:
                if not _holder_alive():
                    os.unlink(LOCK)
                    continue
            except FileNotFoundError:
                continue
        if time.time() - t0 > LOCK_WAIT:
            sys.exit("HARNESS ERROR: waited an hour for Loop/.trial.lock (trial not counted)")
        if not said:
            print("another agent's trial is being evaluated; waiting for the lock ...", flush=True)
            said = True
        time.sleep(5)


def run(path):
    '''
    Score one submission with the engine of core/ and append its record to trial_state.yaml (the earlier harness).

    Outcomes (the record's "status"): rejected (form limits, or does not compile), gate0_fail (a physical check
    fails), presentable (G0_U and the chi^2 bar pass), scored (otherwise). A harness error (an exception in this code
    or the engine) records nothing and exits with status 2.

    Parameters
    ----------

    path            ::   str
                         path of the submission JSON
    '''
    _acquire()
    try:
        #####################################################################
        # budget check, next trial id, and the base record
        #####################################################################
        n = len(_trials())
        if n >= BUDGET:
            sys.exit(f"budget exhausted ({n}/{BUDGET} trials)")
        tid = f"T{n + 1:02d}"
        sub = json.loads(Path(path).read_text())
        t0 = time.time()
        rec = {"trial": tid, "expr": sub.get("expr"), "lin": sub.get("lin"), "nl": sub.get("nl"), "features": sub.get("features"),
               "hypothesis": sub.get("hypothesis", ""), "predicted_logZ_cross": sub.get("predicted_logZ_cross"), "predicted_chi2_mean": sub.get("predicted_chi2_mean"),
               "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}

        #####################################################################
        # form limits and compilation (a rejection is recorded)
        #####################################################################
        err = _check(sub)
        form = None
        if not err:
            try:
                nn = C.LOOP_NL_NODES if len(sub["nl"]) <= 2 else 21      # 3+ nonlinear (base mode only): 21 nodes each
                nl = {k: {"lo": float(v["lo"]), "hi": float(v["hi"]), "spacing": v["spacing"], "n_nodes": nn}
                      for k, v in sub["nl"].items()}
                form = Form(tid, sub["expr"], list(sub["lin"]), nl, dict(sub["roles"]), list(sub["features"]))
            except Exception as ex:     # noqa: BLE001 -- does not compile: recorded, counts as a trial
                err = f"does not compile: {type(ex).__name__}: {ex}"
        if err:
            _append({**rec, "status": "rejected", "reason": err, "seconds": round(time.time() - t0)})
            print(f"{tid}: REJECTED {err}")
            return

        #####################################################################
        # freeze before any number exists, then Gate 0
        #####################################################################
        REG.freeze(form, proposer="ml4ps-loop-agent", batch="ml4ps-loop")
        g0 = G0.check(form, redshifts=C.REDSHIFTS)
        if not (g0["G0_1"] and g0["G0_2"] and g0["G0_3"]):
            bad = {k: g0[k] for k in ("G0_1", "G0_2", "G0_3")}
            _append({**rec, "status": "gate0_fail", "gate0": bad, "seconds": round(time.time() - t0)})
            print(f"{tid}: GATE 0 FAIL {bad}")
            return

        #####################################################################
        # folds, G0_U, the log Z_cross ladder, chi^2 per suite and the losses
        #####################################################################
        # blocks: suite -> SuiteBlock; folds: held-out suite -> FoldFit (Stage 1 + Stage 2 on the three other suites)
        blocks, _, _ = build_blocks(form, C.REDSHIFTS)
        folds = SC.cross_suite_folds(form, blocks, C.REDSHIFTS)
        fp = X2.fold_params(folds)                                       # the folds as plain dicts (mu, Sigma, order)
        up = g0u_z0.upturn_z0(form, fp, blocks, C.REDSHIFTS)             # G0_U: end slope within the data's range
        lad = SC.ladder(form, folds, blocks, C.REDSHIFTS)                # log Z_cross ladder and its selected set R
        x2 = X2.per_suite(form, fp, blocks, C.REDSHIFTS)                 # chi^2_nu per held-out suite, residuals
        lz = SC.L_zero_shot(form, folds, blocks, C.REDSHIFTS)            # loss at the fold mean
        lm = SC.map_diagnostic_widened_prior(form, folds, blocks, C.REDSHIFTS)   # loss at the per-box MAP
        _residual_md(tid, form.expr, x2)

        #####################################################################
        # the record (the index of the selected set among the ladder steps gives its sigma_fold and fold totals)
        #####################################################################
        ok = bool(up["G0_U"] and x2["presentable"])
        rec.update({"status": "presentable" if ok else "scored",
                    "gate0": {"G0_1": True, "G0_2": True, "G0_3": True, "G0_U": up["G0_U"],
                              "G0_U_min_frac_pass": round(up["min_frac_pass"], 3)},
                    "logZ_cross": round(lad["logZ_cross"], 1), "marginalized": lad["selected_R"],
                    "sigma_fold": round(lad["steps"][[st["R"] for st in lad["steps"]].index(lad["selected_R"])]["sigma_fold"], 1),
                    "ladder": [{"R": st["R"], "logZ_cross": round(st["logZ_cross"], 1), "promoted": st["promoted"]} for st in lad["steps"]],
                    "logZ_pred_per_fold": {j: round(v, 1) for j, v in
                                           lad["steps"][[st["R"] for st in lad["steps"]].index(lad["selected_R"])]["per_fold"].items()},
                    "L_zero_shot": round(lz["L_zero_shot"], 3), "L_zero_shot_per_fold": {j: round(v, 3) for j, v in lz["per_fold"].items()},
                    "L_map": round(lm["L_map_diagnostic_widened_prior"], 3), "L_map_per_fold": {j: round(v, 3) for j, v in lm["per_fold"].items()},
                    "chi2_per_suite": {j: round(v, 3) for j, v in x2["per_suite"].items()},
                    "chi2_mean": round(x2["mean"], 3), "chi2_std": round(x2["std"], 3),
                    "chi2_Cfv_Cdisc_per_suite": {j: round(v, 3) for j, v in x2["per_suite_Cfv_Cdisc"].items()},
                    "fold_mu": {j: dict(zip(f["order"], np.round(f["mu"], 4).tolist())) for j, f in fp.items()},
                    "residuals": f"Loop/residuals/{tid}.md", "n_coeff": form.n_coeff, "nl_nodes": nn, "seconds": round(time.time() - t0)})
        _append(rec)
        # A presentable trial is also listed, with its frozen row, in presentable.jsonl
        if ok:
            row = next(r for r in REG.frozen_rows() if r["form_id"] == tid)
            with open(PRES, "a") as f:
                f.write(json.dumps({"form_id": tid, "frozen": row, "chi2_mean": x2["mean"], "chi2_std": x2["std"]}) + "\n")
        print(f"{tid}: {rec['status'].upper()} logZ_cross {lad['logZ_cross']:.1f} marg {lad['selected_R']} "
              f"chi2 mean {x2['mean']:.2f} std {x2['std']:.2f} L_zero {lz['L_zero_shot']:.2f} L_map {lm['L_map_diagnostic_widened_prior']:.2f} "
              f"per suite {rec['chi2_per_suite']} G0_U {up['G0_U']} ({rec['seconds']}s)")
    except SystemExit:
        # budget exhausted or lock timeout: exit with its message, nothing recorded
        raise
    except Exception:            # noqa: BLE001 -- harness error: recorded, the trial is NOT counted
        print("HARNESS ERROR (trial not counted):\n" + traceback.format_exc())
        sys.exit(2)
    finally:
        # release the lock so the next queued submission can start
        os.unlink(LOCK)


if __name__ == "__main__":
    run(sys.argv[1])
