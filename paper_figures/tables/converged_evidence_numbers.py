"""The numbers of the PRX text and tables recomputed with the converged per-box evidence.

The converged-evidence run reran the Gaussian per-box ladder of all 152 forms of forms_v4.txt with the multistart MAP
fits and converged per-box evidence of robust_fits/, a per-box tolerance tightened to 1e-5 nats and a Richardson retry
(results/converged_evidence). The paper's "log Z_cross per box" is this per-box score.

Sources of each quantity:
    per-box evidence, ladders, sigma_fold, per-suite totals   the converged-evidence run (every form of forms_v4.txt)
    the 21 unconstrained PySR forms rescored after the v4 run  the v4 run (EXTRA_OUTPUT_DIR)
    losses L_0, L_MAP, chi^2_nu                                the v4 run (converged_tables.py replaces them with the
                                                               losses of the multistart MAP fits)
    flat-prior per-box scores                                  the v4 run (the flat ladder was not rerun)

Where this file sits in the pipeline: it imports make_prx_tables_v4.py (as TABLES) for its paths and table functions,
and converged_tables.py in turn imports this file and replaces converged_record() to swap in the multistart losses.
The table code is make_prx_tables_v4.py (imported, never edited); only the record of each form changes.

Units and conventions: log-evidence values are in nats. "score" is the sum of the per-box log-evidence log Z_b over the
four leave-one-suite-out folds and all 3726 held-out boxes; "per box" values divide by 3726 (or by the number of
boxes of one suite for per-suite values). sigma_fold is the scatter of the score between folds, the noise scale of the
ladder's promotion rule.

Inputs
    results/converged_evidence/per_box_gaussian/<key>.json   converged per-box Gaussian ladder of each form
    agentic_loop/analysis/out/per_box_gaussian/, per_box_flat/, losses/   the v4 run (paths via make_prx_tables_v4)
    agentic_loop/harness/trial_state.yaml, agentic_loop/Base/sub/S*.json  formulas of the loop trials and seed forms
    ablation/A1/subs/<key>.json                                formulas of the PySR equations (C_c##, U_c##)
    paper_figures/tables/tables_v4_summary.json                the v4 run's summary, printed for comparison
Outputs
    paper_figures/tables/converged_evidence/{v4_main_rows,v4_ladder_rows,v4_ablation_table}.tex and
    converged_summary.json; prints every number the text quotes, next to its v4 value.
Run (from the repository root):  python paper_figures/tables/converged_evidence_numbers.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

#####################################################################
# Settings
#####################################################################
THIS_DIR          = Path(__file__).resolve().parent              # paper_figures/tables/
REPOSITORY_ROOT       = THIS_DIR.parents[1]                          # the repository root
TABLE_SCRIPT      = THIS_DIR / "make_prx_tables_v4.py"           # the table code, imported as TABLES
CONVERGED_DIR       = (REPOSITORY_ROOT / "results" / "converged_evidence"
                     / "per_box_gaussian")                       # per-box Gaussian ladders of the 152 forms
V4_SUMMARY  = THIS_DIR / "tables_v4_summary.json"          # the numbers now in the paper
OUTPUT_DIR        = THIS_DIR / "converged_evidence"              # converged_tables.py points this elsewhere
SUITE_BOXES       = {"IllustrisTNG": 943, "SIMBA": 918, "Astrid": 927, "Swift-EAGLE": 938}   # held-out boxes per suite
N_TOP_PRIOR       = 5                                            # top equations compared under the two priors


def load_table_module():
    '''
    Import make_prx_tables_v4.py as a module, for its paths and its table functions
    (its main() does not run, since its __name__ is not "__main__").

    Returns
    -------
    module          :   module
                         make_prx_tables_v4
    '''
    specification = importlib.util.spec_from_file_location("make_prx_tables_v4", TABLE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


TABLES = load_table_module()


def converged_record(key):
    '''
    Scores of one form from the converged-evidence run (v4 for the forms the converged-evidence
    run did not run), and its v4 losses at the selected set. converged_tables.py replaces this
    function by a wrapper that swaps in the multistart losses.

    Parameters
    ----------
    key             ::   str
                         T##, S#, VD, C_c##, U_c## or G###

    Returns
    -------
    record          :   dict
                         key, score (nats, summed over folds and boxes), logZ_box (nats per box), selected_R,
                         sigma_fold_box (nats per box), n_coeff, ladder, sets,
                         L_zero, L_map, chi2_nu (NaN if the v4 run has no losses at this set), source
                         ("converged" or "v4")
    '''
    # The per-box Gaussian ladder: the converged run's file if there is one, otherwise the v4 run's
    converged_file = CONVERGED_DIR / f"{key}.json"
    v4_dir = TABLES.output_directory_of(key)
    if converged_file.exists():
        per_box = json.loads(converged_file.read_text())
        source  = "converged"
    else:
        per_box = json.loads((v4_dir / "per_box_gaussian" / f"{key}.json").read_text())
        source  = "v4"

    # The selected set R and its entry in "sets" (keyed by "+".join(R), "" for the empty set).
    # The losses file names use set_name(R) instead ("none" for the empty set).
    selected_R   = per_box["selected_R"]
    selected_set = per_box["sets"]["+".join(selected_R)]
    losses_file  = v4_dir / "losses" / f"{key}__gaussian__{TABLES.set_name(selected_R)}.json"
    if losses_file.exists():
        losses = json.loads(losses_file.read_text())
    else:
        # the converged run selected a set at which the v4 run computed no losses: mark them as missing
        losses = {"L_zero": float("nan"), "L_map": float("nan"), "chi2_nu": float("nan")}

    # sigma_fold in the json is for the total score; dividing by the 3726 held-out boxes gives nats per box
    record = {"key": key, "score": per_box["score"], "logZ_box": per_box["score_per_box"],
              "selected_R": selected_R, "sigma_fold_box": selected_set["sigma_fold"] / TABLES.N_HELD_OUT_BOXES,
              "n_coeff": per_box["n_coeff"], "ladder": per_box["ladder"], "sets": per_box["sets"],
              "L_zero": losses["L_zero"], "L_map": losses["L_map"], "chi2_nu": losses["chi2_nu"], "source": source}
    return record


def loop_and_seed_records():
    '''
    The loop trials T01-T65 and the seeds S1-S5 with their formulas, as make_prx_tables_v4.loop_and_seed_records but
    with the converged-evidence scores.

    Returns
    -------
    records         :   dict
                         key -> converged_record plus expr (sympy-parsable string), lin (linear coefficient
                         names), nl_names (sorted nonlinear coefficient names)
    '''
    records = {}

    # The 65 loop trials and their formulas, from the loop's trial record
    for trial in yaml.safe_load(TABLES.TRIAL_STATE_FILE.read_text())["trials"]:
        record = converged_record(trial["trial"])
        record["expr"]     = trial["expr"]
        record["lin"]      = list(trial["lin"])
        record["nl_names"] = sorted(trial["nl"])         # "nl" maps each nonlinear coefficient to its prior range
        records[trial["trial"]] = record

    # The five seed forms, from their submission files (the file stem is the key, S1 ... S5)
    for seed_file in sorted(TABLES.SEED_DIR.glob("S*.json")):
        submission = json.loads(seed_file.read_text())
        record = converged_record(seed_file.stem)
        record["expr"]     = submission["expr"]
        record["lin"]      = list(submission["lin"])
        record["nl_names"] = sorted(submission["nl"])
        records[seed_file.stem] = record
    return records


def fixed_form_records():
    '''
    The fixed comparison forms (seeds excluded), as make_prx_tables_v4.fixed_form_records but with
    the converged-evidence scores, and the formulas of the symbolic-regression forms.

    Returns
    -------
    records         :   dict
                         key -> converged_record (with expr for C_ and U_ forms)
    '''
    records = {}
    keys    = TABLES.form_keys_in(TABLES.FIXED_FORMS_FILE) + TABLES.form_keys_in(TABLES.EXTRA_FORMS_FILE)
    for key in keys:
        # the seed forms are also listed in the fixed-forms file; they are already in loop_and_seed_records
        if key.startswith("S"):
            continue
        records[key] = converged_record(key)
        # halo-model (C_) and unconstrained (U_) PySR equations: the formula from their submission file,
        # for the auto-written symbolic-regression row of Table I
        if key[:2] in ("C_", "U_"):
            submission = json.loads((REPOSITORY_ROOT / "ablation" / "A1" / "subs" / f"{key}.json").read_text())
            records[key]["expr"] = submission["expr"]
    return records


def suite_evidence_per_box(record, set_key):
    '''
    The per-box log-evidence of each held-out suite for one marginalized set.

    Parameters
    ----------
    record          ::   dict
                         converged_record
    set_key         ::   str
                         set name as in the per-box json, e.g. "k1+E", "k1" or "" for none

    Returns
    -------
    per_suite       :   dict
                         suite -> summed log-evidence of its boxes / number of its boxes (nats per box)
    '''
    # per_fold maps the held-out suite of each leave-one-suite-out fold to the sum of log Z_b over its boxes (nats)
    per_fold  = record["sets"][set_key]["per_fold"]
    per_suite = {}
    for suite, boxes in SUITE_BOXES.items():
        per_suite[suite] = per_fold[suite] / boxes
    return per_suite


def flat_prior_scores(keys):
    '''
    Per-box scores and selected sets of forms under the flat prior (the v4 run, unchanged by the
    multistart and converged-evidence runs).

    Parameters
    ----------
    keys            ::   list
                         form keys

    Returns
    -------
    scores          :   dict
                         key -> per-box score (nats per box)
    selected        :   dict
                         key -> selected set (list)
    sigma_fold_box  :   dict
                         key -> sigma_fold of the selected set (nats per box)
    '''
    scores         = {}
    selected       = {}
    sigma_fold_box = {}
    for key in keys:
        per_box = json.loads((TABLES.output_directory_of(key) / "per_box_flat" / f"{key}.json").read_text())
        scores[key]         = per_box["score_per_box"]
        selected[key]       = per_box["selected_R"]
        sigma_fold_box[key] = per_box["sets"]["+".join(per_box["selected_R"])]["sigma_fold"] / TABLES.N_HELD_OUT_BOXES
    return scores, selected, sigma_fold_box


def main():
    '''
    Recompute the tables and the quoted numbers with the converged-evidence scores, write them,
    and print them next to the v4 run.
    '''
    # Records of every form (scores from the converged run) and the v4 summary for the comparison printout
    records       = loop_and_seed_records()
    fixed_records = fixed_form_records()
    v4      = json.loads(V4_SUMMARY.read_text())
    OUTPUT_DIR.mkdir(exist_ok=True)

    ##############################################################
    # Tables (make_prx_tables_v4 functions, the converged-evidence run records)
    ##############################################################
    # facts: rank 1, the family rows shown, the simplest tie, the best seed and SR keys, the rank of every pool form
    rows_text, facts = TABLES.main_rows(records, fixed_records)
    rank_one         = records[facts["rank_one"]]
    ablation         = TABLES.ablation_rows(records, fixed_records)
    rank_of_key      = facts["rank_of_key"]

    (OUTPUT_DIR / "v4_main_rows.tex").write_text(rows_text)
    (OUTPUT_DIR / "v4_ladder_rows.tex").write_text(TABLES.ladder_rows(rank_one))
    (OUTPUT_DIR / "v4_ablation_table.tex").write_text(TABLES.ablation_table(ablation))

    ##############################################################
    # Quantities quoted in the text
    ##############################################################
    # Gaps (nats per box) between rank 1 and the best trial of each family shown, and the ladder of rank 1 per box
    best_seed      = records[facts["best_seed"]]
    best_sr        = fixed_records[facts["best_constrained"]]
    family_gaps    = [rank_one["logZ_box"] - records[group[0]]["logZ_box"] for group in facts["groups"]]
    ladder_box     = [step["total"] / TABLES.N_HELD_OUT_BOXES for step in rank_one["ladder"]]

    # Per-suite evidence per box of rank 1 (at its selected set and after only its first ladder step),
    # of the best seed and of the best halo-model SR equation, each at its own selected set.
    # ladder[0] is the empty set; ladder[1]["R"][0] is the coefficient chosen at the first step. A ladder with no
    # second step (nothing tested beyond the empty set) has no first step: the empty set stands in for it, so the
    # second-step change below is zero.
    rank_one_suites   = suite_evidence_per_box(rank_one, "+".join(rank_one["selected_R"]))
    if len(rank_one["ladder"]) > 1:
        first_step_set = rank_one["ladder"][1]["R"][0]                                    # only the first promoted
    else:
        first_step_set = ""
    rank_one_first    = suite_evidence_per_box(rank_one, first_step_set)
    best_seed_suites  = suite_evidence_per_box(best_seed, "+".join(best_seed["selected_R"]))
    best_sr_suites    = suite_evidence_per_box(best_sr, "+".join(best_sr["selected_R"]))

    # Outside SIMBA: the largest spread of the three forms within one suite, and the largest change from the second
    # ladder step of rank 1 within one suite (both nats per box). They show that the differences sit in SIMBA.
    other_suites       = [suite for suite in SUITE_BOXES if suite != "SIMBA"]
    spread_other       = max(max(rank_one_suites[suite], best_seed_suites[suite], best_sr_suites[suite])
                             - min(rank_one_suites[suite], best_seed_suites[suite], best_sr_suites[suite])
                             for suite in other_suites)
    second_step_other  = max(abs(rank_one_suites[suite] - rank_one_first[suite]) for suite in other_suites)

    ##############################################################
    # Gaussian against flat prior (App. dependence_prior)
    ##############################################################
    # Rank correlation of the per-box scores of the loop and seed pool under the two priors, and how many forms
    # select the same set R under both
    keys                    = TABLES.ranked_keys(records)
    flat_scores, flat_R, flat_sigma = flat_prior_scores(keys)
    gaussian_values         = np.array([records[key]["logZ_box"] for key in keys])
    flat_values             = np.array([flat_scores[key] for key in keys])
    spearman_priors         = spearmanr(gaussian_values, flat_values).statistic
    number_same_set         = sum(1 for key in keys if sorted(flat_R[key]) == sorted(records[key]["selected_R"]))

    # The top N_TOP_PRIOR forms under each prior, and the spread of the scores (nats per box) of their union
    # under each prior; then where rank 1 falls under the flat prior
    flat_ranked             = sorted(keys, key=lambda key: flat_scores[key], reverse=True)
    top_gaussian            = keys[:N_TOP_PRIOR]
    top_flat                = flat_ranked[:N_TOP_PRIOR]
    top_either              = sorted(set(top_gaussian) | set(top_flat))
    spread_gaussian_top     = max(records[key]["logZ_box"] for key in top_either) - min(records[key]["logZ_box"] for key in top_either)
    spread_flat_top         = max(flat_scores[key] for key in top_either) - min(flat_scores[key] for key in top_either)
    flat_top_key            = flat_ranked[0]
    rank_one_flat_rank      = flat_ranked.index(facts["rank_one"]) + 1

    # Everything the text quotes, for converged_tables.py and for checking the paper's numbers
    summary = {"rank_one": facts["rank_one"], "rank_one_logZ_box": rank_one["logZ_box"],
               "sigma_fold_box": rank_one["sigma_fold_box"], "groups": facts["groups"],
               "family_gaps": family_gaps, "simplest_tie": facts["simplest_tie"],
               "simplest_gap_in_sigma": facts["simplest_gap_in_sigma"], "within_noise": facts["within_noise"],
               "best_seed": facts["best_seed"], "best_constrained": facts["best_constrained"],
               "ladder_box": ladder_box, "rank_one_suites": rank_one_suites, "rank_one_first_suites": rank_one_first,
               "best_seed_suites": best_seed_suites, "best_constrained_suites": best_sr_suites,
               "spread_other_suites": spread_other, "second_step_other_suites": second_step_other,
               "spearman_priors": spearman_priors, "number_same_set": number_same_set,
               "top_gaussian": top_gaussian, "top_flat": top_flat, "rank_one_flat_rank": rank_one_flat_rank,
               "flat_top": flat_top_key, "ablation_rows": ablation, "rank_of_key": rank_of_key,
               "sources": {key: record["source"] for key, record in {**records, **fixed_records}.items()}}
    (OUTPUT_DIR / "converged_summary.json").write_text(json.dumps(summary, indent=1))

    ##############################################################
    # Report, the converged-evidence run against the v4 run
    ##############################################################
    print(f"rank 1: {facts['rank_one']} {rank_one['logZ_box']:.4f}/box (v4 {v4['rank_one']} "
          f"{v4['rank_one_logZ_box']:.4f}); sigma_fold {rank_one['sigma_fold_box']:.4f} "
          f"(v4 {v4['sigma_fold_box']:.4f})")
    print("families shown (best first):", [group[0] for group in facts["groups"]],
          "| the v4 run:", [group[0] for group in v4["groups"]])
    print("ranks of the family rows:", [rank_of_key[group[0]] for group in facts["groups"]])
    print("family gaps below rank 1 (nats/box):", [round(gap, 3) for gap in family_gaps])
    print(f"simplest tie: {facts['simplest_tie']} rank {rank_of_key[facts['simplest_tie']]}, "
          f"{facts['simplest_gap_in_sigma']:.2f} sigma_fold below (v4 {v4['simplest_tie']} rank "
          f"{v4['rank_of_key'][v4['simplest_tie']]}, {v4['simplest_gap_in_sigma']:.2f})")
    print(f"best seed {facts['best_seed']} rank {rank_of_key[facts['best_seed']]}, "
          f"{rank_one['logZ_box'] - best_seed['logZ_box']:.3f}/box below")
    # ladder of rank 1 per box, and the gain of each step over the previous one
    print("ladder (per box):", [round(value, 3) for value in ladder_box],
          "gains:", [round(ladder_box[i] - ladder_box[i - 1], 3) for i in range(1, len(ladder_box))])
    print("rank 1 per suite at R:", {suite: round(value, 2) for suite, value in rank_one_suites.items()})
    print("rank 1 per suite at first R:", {suite: round(value, 2) for suite, value in rank_one_first.items()})
    print("best seed per suite:", {suite: round(value, 2) for suite, value in best_seed_suites.items()})
    print("best halo-model SR per suite:", {suite: round(value, 2) for suite, value in best_sr_suites.items()})
    print(f"spread of the three in the other suites: {spread_other:.2f}; second step in other suites: "
          f"{second_step_other:.2f}")
    print(f"SIMBA gaps below rank 1: best seed {rank_one_suites['SIMBA'] - best_seed_suites['SIMBA']:.2f}, "
          f"halo-model SR {rank_one_suites['SIMBA'] - best_sr_suites['SIMBA']:.2f}")
    print(f"priors: Spearman {spearman_priors:.3f}; same set {number_same_set}; top Gaussian {top_gaussian}; "
          f"top flat {top_flat}; union {len(top_either)} forms spread Gaussian {spread_gaussian_top:.3f} "
          f"flat {spread_flat_top:.3f}")
    print(f"  rank 1 flat rank {rank_one_flat_rank}, {flat_scores[flat_top_key] - flat_scores[facts['rank_one']]:.3f}"
          f"/box below flat top {flat_top_key} (flat sigma_fold of rank 1 {flat_sigma[facts['rank_one']]:.2f}); "
          f"{flat_top_key} lies {rank_one['logZ_box'] - records[flat_top_key]['logZ_box']:.3f}/box below rank 1 "
          f"under the Gaussian prior; rank 1 flat score {flat_scores[facts['rank_one']]:.2f}")
    # one line per ablation row: equations searched, best form, its score per box and its gap to rank 1
    # in nats per box and in units of sigma_fold, and whether its score came from the converged run
    for row in ablation:
        print(f"{row['name'][:48]:48s} n={row['n_equations']:3d} best={row['best']:6s} {row['logZ_box']:8.3f} "
              f"{row['delta_box']:+8.3f} ({row['delta_sigma']:+.1f} sigma) [{summary['sources'][row['best']]}]")
    print("forms not from the converged-evidence run:", sorted(key for key, source in summary["sources"].items() if source != "converged"))
    print("forms with no v4 losses at the converged-evidence set:",
          sorted(key for key, record in {**records, **fixed_records}.items() if np.isnan(record["L_map"])))


if __name__ == "__main__":
    main()
