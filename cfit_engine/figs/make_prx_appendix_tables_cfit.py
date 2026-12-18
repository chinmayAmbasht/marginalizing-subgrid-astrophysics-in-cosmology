"""The three appendix tables of the C_fit run: the promotion ladder of rank 1, the pool of all 65 candidate forms, and
the comparison with symbolic regression and the seed-grammar enumeration.

Where this file sits in the pipeline
------------------------------------
This script turns the score records of the C_fit run (60 loop trials T01-T60, the 5 seed forms S1-S5, and the
PySR and seed-grammar ablation arms) into LaTeX tables. Every equation was scored with the likelihood covariance
C_fit = C_fv/h + C_survey (see README.md).

In this release the paper's tables are written by paper_figures/tables/make_prx_tables_v4.py from the per-box run.
That script imports this file as a module and reuses three of its pieces: form_latex (re-exported from form_latex.py),
marginalized_symbols and NOTATION. Running main() here writes the tables of the C_fit run from its records listed
below, which ship in cfit_engine/ (its T01-T60 are not the trials of the per-box loop in agentic_loop/).

Inputs (paths relative to cfit_engine/ unless stated otherwise)
---------------------------------------------------------------
    harness/trial_state.yaml          the 60 loop trials T01-T60 (rank 1 = T59) and the promotion ladder of each
    stage0/stage0_evidence.json       the scores of the seed forms S1-S5
    Base/sub/S<n>.json                the equation (Python expression string) of each seed form
    ablation_cfit/A1/shard_*          the 42 PySR equations rescored with C_fit; the MSE picks (the equation PySR
                                      itself chose by mean squared error) come from ablation/A1/manifest.jsonl at the
                                      repository root
    ablation_cfit/A3/shard_*          the top 60 forms of the seed grammar by the C_fit prescreen
    out/restricted_rescore/<key>.json L_MAP and chi^2_nu of each equation at the restricted per-box MAP

Units and definitions
---------------------
    log Z_cross, Delta log Z and sigma_fold are stored as totals over all held-out boxes (nats) and printed in nats per
    held-out box, that is divided by N_HELD_OUT_BOXES = 3726.
    chi^2_nu and L_MAP are taken at the restricted per-box MAP: only the marginalized coefficients are refitted to each
    box, the others stay at their conditional prior mean. nu = 16 - M per box (16 k bins, M marginalized
    coefficients).
    L_0 (zero-shot, at the fold prior mean) and L_MAP (adapted, at the per-box MAP) are the harness losses
    r^T [C_fit,b^(-j)]^-1 r with r = Delta S = S_model - S_b, averaged over each held-out suite's boxes and then over
    the four suites.

Outputs
-------
    paper_outputs/Tables/cfit_ladder_rows.tex, cfit_pool_table.tex, cfit_ablation_table.tex
    cfit_engine/out/ablation_cfit.json   (the numbers quoted in the appendix text)

Run (from the repository root):  python cfit_engine/figs/make_prx_appendix_tables_cfit.py
"""
import json
from pathlib import Path

import yaml

from form_latex import form_latex          # Python expression string of an equation -> LaTeX (cfit_engine/figs/)

#####################################################################
# Settings
#####################################################################
RUN_DIR          = Path(__file__).resolve().parents[1]          # cfit_engine/
REPOSITORY_ROOT      = RUN_DIR.parent                               # repository root
TRIAL_STATE_FILE = RUN_DIR / "harness" / "trial_state.yaml"     # records of the loop trials T01-T60
STAGE0_FILE      = RUN_DIR / "stage0" / "stage0_evidence.json"  # scores of the seed forms S1-S5
SEED_DIR         = RUN_DIR / "Base" / "sub"                     # submission json (equation) of each seed form
ABLATION_DIR     = RUN_DIR / "ablation_cfit"                    # A1: PySR equations, A3: seed-grammar enumeration
MANIFEST_FILE    = REPOSITORY_ROOT / "ablation" / "A1" / "manifest.jsonl"   # one line per PySR equation (pysr_best flag)
SUMMARY_FILE     = RUN_DIR / "out" / "ablation_cfit.json"
TABLE_DIR        = REPOSITORY_ROOT / "paper_outputs" / "Tables"
N_HELD_OUT_BOXES = 3726            # IllustrisTNG 943, SIMBA 918, Astrid 927, Swift-EAGLE 938
N_K_BINS         = 16              # k bins of S(k), so nu = N_K_BINS - M per box
RESTRICTED_DIR   = RUN_DIR / "out" / "restricted_rescore"   # restricted per-box MAP: L_map, chi2_nu
N_GRAMMAR_FORMS  = 60              # top forms of the seed-grammar prescreen run through the pipeline
SCORED_STATUSES  = ("scored", "presentable")   # trial statuses that carry a valid log Z_cross
POOL_FORM_WIDTH  = r"0.46\textwidth"           # width of the parbox that holds the equation in the pool table
POOL_ROWS_PER_FLOAT = 13           # rows per full-page table* float of the pool table
# coefficient name in the equation code -> LaTeX symbol in the tables (names not listed are printed as they are)
SYMBOL_OF_NAME   = {"k0": "k_0", "k1": "k_1", "k00": "k_{00}", "b1": "b_1", "b2": "b_2", "A0": "A_0"}
# the shorthand used by form_latex, defined once in the pool-table caption
NOTATION         = (r"$W(u)=u^2/(1+u^2)$, $W_n(u)=u^n/(1+u^2)^{n/2}$, $V_n(v)=v/(1+v)^n$; "
                    r"$\tilde{\sigma}=\sigma_8/0.8$, $\tilde{D}=D/0.05$, $\omega_b=\Omega_b/\Omega_m$, $q=f_b/\omega_b$, "
                    r"$\tilde{d}=D/(0.3\,\omega_b)$.")


def marginalized_symbols(names):
    '''
    The marginalized coefficients as a LaTeX list, for the "Marginalized" column of the tables.

    Parameters
    ----------

    names           ::   list
                         coefficient names as in the equation code, e.g. ["A", "k1"]


    Returns
    -------
    symbols         :   str
                         e.g. "$A$, $k_1$", or "none" if the list is empty
    '''
    if not names:
        return "none"
    return ", ".join(f"${SYMBOL_OF_NAME.get(name, name)}$" for name in names)


def restricted_summary(key):
    '''
    L_MAP and chi^2_nu of one equation at the restricted per-box MAP (written by
    cfit_engine/restricted_rescore_cfit.py): only the marginalized coefficients are refitted to each held-out box, the
    others stay at their conditional prior mean.

    Parameters
    ----------

    key             ::   str
                         equation key: T## (loop trial), S# (seed form), VD (van Daalen+20), C_c## or U_c## (constrained
                         or unconstrained PySR) or G### (seed-grammar form)


    Returns
    -------
    L_map           :   float
                         mean over the four held-out suites of the per-suite mean loss r^T [C_fit,b^(-j)]^-1 r

    chi2_nu         :   float
                         mean over the suites of chi^2 / nu, nu = 16 - M per box
    '''
    summary = json.loads((RESTRICTED_DIR / f"{key}.json").read_text())
    return summary["L_map"], summary["chi2_nu"]


def loop_and_seed_records():
    '''
    The 65 forms of the loop, the 60 trials and the 5 seeds, in one record format.

    Returns
    -------
    records         :   dict
                         label (T01..T60, S1..S5) -> dict with expr, logZ_cross, sigma_fold, n_coeff, marginalized,
                         chi2_mean, L_zero, L_map, chi2_nu, and for the trials the promotion ladder;
                         logZ_cross and sigma_fold are totals over the held-out boxes, in nats
    '''
    #####################################################################
    # Loop trials: every score is already in the harness trial records
    #####################################################################
    records = {}
    for trial in yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]:
        records[trial["trial"]] = {"expr": trial["expr"], "logZ_cross": trial["logZ_cross"],
                                   "sigma_fold": trial["sigma_fold"], "n_coeff": trial["n_coeff"],
                                   "marginalized": trial["marginalized"], "chi2_mean": trial["chi2_mean"],
                                   "L_zero": trial["L_zero_shot"], "L_map": trial["L_map"], "ladder": trial["ladder"]}

    #####################################################################
    # Seed forms: stage0_evidence.json maps each seed (S1..S5) to its stage-0 candidate key, whose scores it holds;
    # the equation text itself comes from the seed's submission json
    #####################################################################
    stage0 = json.loads(STAGE0_FILE.read_text())
    candidate_of_key = {candidate["key"]: candidate for candidate in stage0["candidates"]}
    for seed, key in stage0["seeds"].items():
        candidate = candidate_of_key[key]
        records[seed] = {"expr": json.loads((SEED_DIR / f"{seed}.json").read_text())["expr"],
                         "logZ_cross": candidate["logZ_cross"], "sigma_fold": candidate["sigma_fold"],
                         "n_coeff": candidate["n_coeff"], "marginalized": candidate["marginalized"],
                         "chi2_mean": candidate["chi2_mean"], "L_zero": candidate["L_zero"], "L_map": candidate["L_map"]}

    # The tables quote L_MAP and chi^2_nu at the restricted per-box MAP, so the harness L_map is overwritten here
    for label, record in records.items():                       # restricted per-box MAP
        record["L_map"], record["chi2_nu"] = restricted_summary(label)
    return records


def ranked_labels(records):
    '''
    The labels ordered by log Z_cross, best (largest evidence) first.

    Parameters
    ----------

    records         ::   dict
                         label -> record (loop_and_seed_records)


    Returns
    -------
    labels          :   list
                         labels, rank 1 first
    '''
    return sorted(records, key=lambda label: records[label]["logZ_cross"], reverse=True)


def ladder_rows(record):
    '''
    Rows of the promotion ladder of rank 1, in nats per held-out box.

    The forward ladder tries sets R of marginalized coefficients (|R| <= 2) in turn. Each step's gain is measured
    against the last promoted step (the first step, with no earlier promotion, shows "--"). A step is promoted only if
    its gain exceeds sigma_fold; that decision is stored in the record and copied here.

    Parameters
    ----------

    record          ::   dict
                         the record of rank 1, with its ladder: a list of steps, each a dict with "R" (list of
                         marginalized coefficient names), "logZ_cross" (total nats) and "promoted" (bool)


    Returns
    -------
    text            :   str
                         LaTeX rows (marginalized coefficients & log Z_cross per box & gain & promoted)
    '''
    lines             = []
    last_promoted_box = None          # log Z_cross per box of the last promoted step
    for step in record["ladder"]:
        logZ_box = step["logZ_cross"] / N_HELD_OUT_BOXES                     # nats per held-out box
        gain     = "--" if last_promoted_box is None else f"{logZ_box - last_promoted_box:.3f}"
        promoted = "yes" if step["promoted"] else "no"
        lines.append(f"{marginalized_symbols(step['R'])} & ${logZ_box:.3f}$ & {gain} & {promoted} \\\\")
        if step["promoted"]:
            last_promoted_box = logZ_box
    return "\n".join(lines) + "\n"


def pool_table(records):
    '''
    Table of all forms, ranked by log Z_cross with C_fit, as consecutive full-width table* floats of POOL_ROWS_PER_FLOAT
    rows (longtable cannot be used: revtex4-2 and the subcaption package both define longtable*).

    Parameters
    ----------

    records         ::   dict
                         label -> record of the 65 forms (loop_and_seed_records)


    Returns
    -------
    text            :   str
                         LaTeX (the table* floats; the first holds the caption and label, the others a
                         "(continued)" caption)
    '''
    labels    = ranked_labels(records)
    best_logZ = records[labels[0]]["logZ_cross"]          # rank 1, total nats; Delta log Z is relative to it

    #####################################################################
    # Header and caption (the caption goes in the first float only)
    #####################################################################
    header = (r"\toprule Rank & id & $p$ & Functional form $\mathcal{S}$ & $M$ & Marginalized & $\Delta\log Z$ & "
              r"$\sigma_\mathrm{fold}$ & $\chi^2_\nu$ & $L_0$ & $L_\mathrm{MAP}$ \\ \midrule")
    caption = (r"\caption{\textbf{All " + str(len(labels)) + r" candidate equations, scored with $C_\mathrm{fit}$,} ranked by "
               r"$\log Z_\mathrm{cross}$. S1--S5 are the seed forms and T01--T60 the equations of the agentic loop. $p$ is the "
               r"number of coefficients, and we marginalize the $M$ coefficients listed under Marginalized. $\Delta\log Z$ and "
               r"$\sigma_\mathrm{fold}$ are in nats per held-out box, $\Delta\log Z$ relative to rank~1. "
               r"$L_0$ and $L_\mathrm{MAP}$ are the zero-shot and adapted losses "
               r"$r^\top [C_{\mathrm{fit},b}^{(-j)}]^{-1} r$ with $r=\Delta\mathcal{S}$, averaged over the boxes of each suite "
               r"and then over the suites. " + NOTATION + r"\label{tab:pool_cfit}}")

    #####################################################################
    # One LaTeX row per form, in rank order; totals are converted to nats per held-out box
    #####################################################################
    rows = []
    for rank, label in enumerate(labels, start=1):
        record          = records[label]
        number_of_coefficients = record["n_coeff"]                                          # p
        delta_box       = (record["logZ_cross"] - best_logZ) / N_HELD_OUT_BOXES             # <= 0, nats per box
        sigma_fold_box  = record["sigma_fold"] / N_HELD_OUT_BOXES                           # nats per box
        rows.append(f"{rank} & {label} & {number_of_coefficients} & "
                    f"\\parbox[t]{{{POOL_FORM_WIDTH}}}{{\\raggedright ${form_latex(record['expr'])}$}} & "
                    f"{len(record['marginalized'])} & {marginalized_symbols(record['marginalized'])} & "
                    f"${delta_box:+.3f}$ & {sigma_fold_box:.2f} & {record['chi2_nu']:.2f} & {record['L_zero']:.1f} & "
                    f"{record['L_map']:.2f} \\\\")

    #####################################################################
    # Split the rows into full-page table* floats ([p] placement), each with its own tabular and header
    #####################################################################
    lines = []
    for first_row in range(0, len(rows), POOL_ROWS_PER_FLOAT):
        lines.append(r"\begin{table*}[p]")
        lines.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}")
        if first_row == 0:
            lines.append(caption)
        else:
            lines.append(r"\caption*{Table~\ref{tab:pool_cfit} (continued).}")
        lines.append(r"\begin{tabular}{r l r l r l r r r r r}")
        lines.append(header)
        lines.extend(rows[first_row:first_row + POOL_ROWS_PER_FLOAT])
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def labelled_trials(arm_dir):
    '''
    Every trial of every shard of one ablation arm, keyed by its form id (PySR equation or grammar form).

    Each shard ran its equations as harness trials; label_of_trial.json maps those trial ids back to the form ids
    (e.g. U_c12, C_c14 or a seed-grammar id). Shards without that file are skipped.

    Parameters
    ----------

    arm_dir         ::   pathlib.Path
                         folder holding shard_<n>/trial_state.yaml and shard_<n>/label_of_trial.json


    Returns
    -------
    trials          :   dict
                         form id -> trial record (expr, status, logZ_cross, sigma_fold, n_coeff, marginalized,
                         chi2_mean, L_zero, L_map); a score missing from the trial record is None
    '''
    trials = {}
    for shard_dir in sorted(arm_dir.glob("shard_*")):
        label_file = shard_dir / "label_of_trial.json"
        if not label_file.exists():
            continue
        label_of_trial = json.loads(label_file.read_text())           # harness trial id -> form id
        for trial in yaml.safe_load((shard_dir / "trial_state.yaml").read_text())["trials"]:
            if trial["trial"] in label_of_trial:
                # .get: a trial that was not scored (e.g. one that failed the physical checks) lacks these fields
                trials[label_of_trial[trial["trial"]]] = {
                    "expr": trial["expr"], "status": trial["status"], "logZ_cross": trial.get("logZ_cross"),
                    "sigma_fold": trial.get("sigma_fold"), "n_coeff": trial.get("n_coeff"),
                    "marginalized": trial.get("marginalized"), "chi2_mean": trial.get("chi2_mean"),
                    "L_zero": trial.get("L_zero_shot"), "L_map": trial.get("L_map")}
    return trials


def best_row(name, records, best_logZ, sigma_fold_box):
    '''
    One row of the comparison table: the number of equations run through the pipeline and the scores of the best one.

    Parameters
    ----------

    name            ::   str
                         row label

    records         ::   dict
                         form id -> record, the equations of this search (records without a status count as scored)

    best_logZ       ::   float
                         log Z_cross of rank 1 (whole held-out set, nats)

    sigma_fold_box  ::   float
                         sigma_fold of rank 1, nats per box


    Returns
    -------
    row             :   dict
                         name, n_equations, n_gate0_fail (equations that failed the physical checks), best (form id),
                         expr, logZ_box and delta_box (nats per box), delta_sigma (delta_box in units of sigma_fold of
                         rank 1), chi2_nu, L_map (restricted per-box MAP), marginalized, p (number of coefficients)
    '''
    #####################################################################
    # Keep the scored equations; count those that failed the physical checks (status "gate0_fail")
    #####################################################################
    scored = {}
    for form_id, record in records.items():
        if record.get("status", "scored") in SCORED_STATUSES and record.get("logZ_cross") is not None:
            scored[form_id] = record
    number_failing_gate0 = sum(1 for record in records.values() if record.get("status") == "gate0_fail")

    #####################################################################
    # The best equation of this search by log Z_cross, and its distance from rank 1
    #####################################################################
    best_id   = max(scored, key=lambda form_id: scored[form_id]["logZ_cross"])
    best      = scored[best_id]
    delta_box = (best["logZ_cross"] - best_logZ) / N_HELD_OUT_BOXES          # nats per box, <= 0 if rank 1 wins
    row = {"name": name, "n_equations": len(records), "n_gate0_fail": number_failing_gate0, "best": best_id,
           "expr": best["expr"], "logZ_box": best["logZ_cross"] / N_HELD_OUT_BOXES, "delta_box": delta_box,
           "delta_sigma": delta_box / sigma_fold_box, "chi2_nu": None, "L_map": None,
           "marginalized": best["marginalized"], "p": best["n_coeff"]}
    row["L_map"], row["chi2_nu"] = restricted_summary(best_id)    # restricted per-box MAP
    return row


def ablation_rows(records):
    '''
    Rows of the comparison with non-agentic search: the agent loop, PySR with MSE or log Z selection (unconstrained and
    halo-model constrained), the seed-grammar enumeration and the best seed form.

    Parameters
    ----------

    records         ::   dict
                         label -> record of the 65 forms of the loop


    Returns
    -------
    rows            :   list
                         row dicts (best_row), agent loop first and best seed form last

    sigma_fold_box  :   float
                         sigma_fold of rank 1, nats per box
    '''
    #####################################################################
    # Reference: rank 1 of the loop sets the zero of Delta log Z and the unit sigma_fold
    #####################################################################
    loop_records   = {label: record for label, record in records.items() if label.startswith("T")}
    seed_records   = {label: record for label, record in records.items() if label.startswith("S")}
    rank_one       = max(loop_records.values(), key=lambda record: record["logZ_cross"])
    best_logZ      = rank_one["logZ_cross"]
    sigma_fold_box = rank_one["sigma_fold"] / N_HELD_OUT_BOXES

    #####################################################################
    # The two ablation arms: A1 = PySR equations, A3 = seed-grammar enumeration
    #####################################################################
    pysr_trials    = labelled_trials(ABLATION_DIR / "A1")
    grammar_trials = labelled_trials(ABLATION_DIR / "A3")
    assert len(grammar_trials) == N_GRAMMAR_FORMS, f"seed-grammar arm has {len(grammar_trials)} of {N_GRAMMAR_FORMS} forms"

    #####################################################################
    # PySR's own pick by mean squared error, one per variant ("U" unconstrained, "C" halo-model constrained), read from
    # the manifest lines flagged pysr_best; "cid" is the form id (e.g. U_c12)
    #####################################################################
    mse_pick_of_variant = {}
    for line in MANIFEST_FILE.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("pysr_best"):
            mse_pick_of_variant[entry["variant"]] = entry["cid"]
    unconstrained = {form_id: record for form_id, record in pysr_trials.items() if form_id.startswith("U_")}
    constrained   = {form_id: record for form_id, record in pysr_trials.items() if form_id.startswith("C_")}
    unconstrained_mse = {mse_pick_of_variant["U"]: pysr_trials[mse_pick_of_variant["U"]]}
    constrained_mse   = {mse_pick_of_variant["C"]: pysr_trials[mse_pick_of_variant["C"]]}

    #####################################################################
    # One row per search; "MSE selection" rows hold the single MSE pick, "log Z selection" rows the best of all
    # equations of that PySR variant
    #####################################################################
    rows = [best_row("Agent loop", loop_records, best_logZ, sigma_fold_box),
            best_row("Unconstrained symbolic regression, MSE selection", unconstrained_mse, best_logZ, sigma_fold_box),
            best_row("Constrained symbolic regression, MSE selection", constrained_mse, best_logZ, sigma_fold_box),
            best_row(r"Unconstrained symbolic regression, $\log Z$ selection", unconstrained, best_logZ, sigma_fold_box),
            best_row(r"Constrained symbolic regression, $\log Z$ selection", constrained, best_logZ, sigma_fold_box),
            best_row("Seed-grammar enumeration", grammar_trials, best_logZ, sigma_fold_box)]
    best_seed_row = best_row("Best seed form", seed_records, best_logZ, sigma_fold_box)
    best_seed_row["n_equations"] = 1                 # one row for the best seed, as in the C_survey table
    rows.append(best_seed_row)
    return rows, sigma_fold_box


def ablation_table(rows):
    '''
    The comparison table as a LaTeX tabular.

    Parameters
    ----------

    rows            ::   list
                         row dicts (best_row)


    Returns
    -------
    text            :   str
                         LaTeX tabular (search, number of equations, log Z_cross per box, Delta vs rank 1, chi^2_nu,
                         L_MAP)
    '''
    lines = [r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrr}",
             r"\toprule",
             r"Search & Equations & $\log Z_\mathrm{cross}$/box & $\Delta$ vs rank 1 & $\chi^2_\nu$ & $L_\mathrm{MAP}$ \\",
             r"\midrule"]
    for row in rows:
        lines.append(f"{row['name']} & {row['n_equations']} & ${row['logZ_box']:.3f}$ & ${row['delta_box']:+.3f}$ & "
                     f"{row['chi2_nu']:.2f} & {row['L_map']:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    '''
    Write the three tables and the summary json, and print the numbers for the appendix text.

    Returns
    -------
    None
    '''
    #####################################################################
    # Collect the 65 loop and seed forms and check that rank 1 is the expected trial
    #####################################################################
    records = loop_and_seed_records()
    labels  = ranked_labels(records)
    assert labels[0] == "T59", f"rank 1 is {labels[0]}, not T59"

    #####################################################################
    # Write the ladder, the pool table, the comparison table and the summary json
    #####################################################################
    (TABLE_DIR / "cfit_ladder_rows.tex").write_text(ladder_rows(records[labels[0]]))
    (TABLE_DIR / "cfit_pool_table.tex").write_text(pool_table(records))
    rows, sigma_fold_box = ablation_rows(records)
    (TABLE_DIR / "cfit_ablation_table.tex").write_text(ablation_table(rows))
    SUMMARY_FILE.write_text(json.dumps({"sigma_fold_box": sigma_fold_box, "rank_one": labels[0], "rows": rows}, indent=1))

    #####################################################################
    # Print the numbers quoted in the appendix text
    #####################################################################
    print(ladder_rows(records[labels[0]]))
    for row in rows:
        print(f"{row['name'][:45]:45s} n={row['n_equations']:3d} fail={row['n_gate0_fail']:3d} best={row['best']:8s} "
              f"{row['logZ_box']:9.3f} {row['delta_box']:+8.3f} ({row['delta_sigma']:+.2f} sigma) chi2 {row['chi2_nu']:.2f} "
              f"L_map {row['L_map']:.2f} marg {row['marginalized']} p {row['p']}")
    print("sigma_fold/box of rank 1:", round(sigma_fold_box, 3))


if __name__ == "__main__":
    main()
