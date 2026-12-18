"""
Turn the Stage 0 results into the loop's starting point (the setup and the gate calibration of the earlier loop, in
one script, on the per-box score).

Pipeline position: run_stage0.sh runs stage0_v4.py (which scores the 15 Stage 0 candidates with
evaluate_v4.py --stage0, one harness folder per shard), then this script. Its outputs are what the agents of the loop
start from, and harness/gate.json is read by evaluate_v4.py at every trial.

Reads the scores of the 15 candidates (stage0/shard_<n>/trial_state.yaml + key_of_trial.json) and
  1. regression: each seed S1-S5 scored by this harness must reproduce its reference per-box ladder under V_bcemu,
     computed earlier with the same engine and the same prior in a reference run (stage0/expected_seeds/S<n>.json): the same
     selected R and every common set's total within REGRESSION_TOLERANCE;
  2. writes stage0/stage0_evidence.json: per candidate logZ_box, R, sigma_fold, logZ_box_single_best, chi^2, L_zero,
     G0_U, and the Spearman rank correlations of logZ_box_single_best, L_zero and chi^2 mean with logZ_box;
  3. the gate (the earlier loop's one-coefficient rule, additive in log Z):
        a trial gets the full ladder if  logZ_box_single_best >= best so far - gate_margin,
        best so far = highest logZ_box_single_best among the seeds and every earlier trial,
        gate_margin = SAFETY_MARGIN * max over the seeds of (best candidate value - seed value);
     so every seed would have passed the gate set by the best candidate, with a 10 % safety margin;
  4. writes Base/residuals/S<n>.md, Base/RESULT.md, harness/gate.json, harness/seeds.json, harness/lab_notebook.md
     (header), and brief.md and workflow_rounds.js from their templates (this machine's paths filled in).

Inputs:
    stage0/candidates.json                      -- the candidate keys and which candidate is which seed S1-S5
    stage0/shard_<n>/{trial_state.yaml, key_of_trial.json, residuals/}   -- written by stage0_v4.py
    <cache>/shard_<n>/per_box/T##.json          -- the per-box ladders of the Stage 0 trials (evaluate_v4.py); where
                                                   the cache has none, the copy of the run in
                                                   stage0/shard_<n>/per_box/T##.json
    stage0/expected_seeds/S<n>.json             -- the reference per-box ladders of the seeds
    brief_template.md, workflow_rounds_template.js
All scores are in nats (log evidence summed over the 3726 complete held-out boxes); higher is better.

Environment (optional):
    V4_STAGE0_DIR        the Stage 0 folder (default agentic_loop/stage0); stage0_evidence.json is written into it
    V4_SETUP_OUTPUT_DIR  where Base/, harness/, brief.md, workflow_rounds.js, submissions/ and scratch/ are written
                         (default agentic_loop/, the folder the loop ran in)
    V4_CACHE_ROOT        the cache folder of evaluate_v4.py (default agentic_loop/cache)

The shipped agentic_loop/ already holds the outputs of this script as the run used them (gate.json was set to let
every trial pass after the first trials), and harness/ holds the loop's trials, so a run with the default folders
stops at once, before it writes anything, at the check that the harness has no trials. To rerun it on the shipped Stage 0 records without touching them, write to folders of your own:
    cp -r agentic_loop/stage0 cache/stage0_copy
    V4_STAGE0_DIR=cache/stage0_copy V4_SETUP_OUTPUT_DIR=cache/setup_output python agentic_loop/setup_loop_v4.py
This takes seconds. The regression passes for S1-S5; cache/setup_output/Base/residuals/, Base/RESULT.md and
harness/seeds.json equal the shipped files; stage0_evidence.json equals the shipped one up to the last digit of a
p-value; gate.json gets gate_margin 17454.9 nats, the margin of the four screened trials, where the shipped file holds
the value 1e12 that the loop used afterwards.

Run (from the repository root):  python agentic_loop/setup_loop_v4.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

# <track> is agentic_loop/; REPOSITORY_ROOT is the repository root
TRACK_DIR   = Path(__file__).resolve().parent
REPOSITORY_ROOT = TRACK_DIR.parent

#####################################################################
# Settings
#####################################################################
STAGE0_DIR            = Path(os.environ.get("V4_STAGE0_DIR", TRACK_DIR / "stage0"))         # as stage0_v4.py
OUTPUT_DIR            = Path(os.environ.get("V4_SETUP_OUTPUT_DIR", TRACK_DIR))              # the loop's folder
CACHE_ROOT            = Path(os.environ.get("V4_CACHE_ROOT", TRACK_DIR / "cache"))   # as evaluate_v4.py
CANDIDATE_FILE        = STAGE0_DIR / "candidates.json"
EXPECTED_PER_BOX_DIR  = STAGE0_DIR / "expected_seeds"            # reference V_bcemu per-box ladders of S1-S5
SEED_DIR              = OUTPUT_DIR / "Base"
HARNESS_DIR           = OUTPUT_DIR / "harness"
BRIEF_TEMPLATE        = TRACK_DIR / "brief_template.md"
WORKFLOW_TEMPLATE     = TRACK_DIR / "workflow_rounds_template.js"
SAFETY_MARGIN         = 1.10           # the gate margin is 10 % looser than the seeds strictly need (as before)
GATE_QUANTITY         = "logZ_box_single_best"   # highest per-box score over single-coefficient sets R = {c}, nats
REGRESSION_TOLERANCE  = 0.5            # nats on a total over 3726 boxes (same code; the totals agree to round-off)
NUMBER_OF_BOXES       = 3726           # complete held-out boxes over the four suites (as v4_engine.NUMBER_OF_BOXES)


def load_shard_records(shard_dir):
    '''
    Trial records of one Stage-0 harness folder, each with its candidate key attached.

    In a shard the trials are numbered T01, T02, ... in the order they were scored; key_of_trial.json maps each of
    these Stage 0 trial ids to the candidate's own key (e.g. {"T01": "T11"}).

    Parameters
    ----------

    shard_dir       ::   pathlib.Path
                         a folder with trial_state.yaml and key_of_trial.json


    Returns
    -------
    records         :   list
                         trial records (dicts) with extra "key" and "shard_dir"
    '''
    key_of_trial = json.loads((shard_dir / "key_of_trial.json").read_text())
    trials       = yaml.safe_load((shard_dir / "trial_state.yaml").read_text())["trials"]
    records = []
    for trial in trials:
        record = dict(trial)
        record["key"]       = key_of_trial[trial["trial"]]
        record["shard_dir"] = str(shard_dir)
        records.append(record)
    return records


def stored_per_box_file(record):
    '''
    The per-box ladder that evaluate_v4.py stored for one Stage 0 trial: the cache copy
    (<cache>/shard_<n>/per_box/T##.json, written when Stage 0 runs), else the copy of the run shipped next to the
    shard's records (stage0/shard_<n>/per_box/T##.json).

    Parameters
    ----------

    record          ::   dict
                         the trial's Stage-0 record (with shard_dir and trial)


    Returns
    -------
    path            :   pathlib.Path
                         the JSON file with "selected_R", "steps" and "sets"
    '''
    shard_name = Path(record["shard_dir"]).name
    cache_file = CACHE_ROOT / shard_name / "per_box" / f"{record['trial']}.json"
    if cache_file.exists():
        return cache_file
    return Path(record["shard_dir"]) / "per_box" / f"{record['trial']}.json"


def check_regression(seed_name, record):
    '''
    The per-box ladder of one seed, as scored by this harness, against its reference ladder (stage0/expected_seeds/,
    V_bcemu).

    The two ladders must select the same set R, and every set scored by both must have the same total within
    REGRESSION_TOLERANCE.

    Parameters
    ----------

    seed_name       ::   str
                         S1 .. S5

    record          ::   dict
                         the seed's Stage-0 record (with shard_dir and trial)


    Returns
    -------
    result          :   dict
                         seed, selected_R_v4 (this harness), selected_R_reference (the reference run), n_common_sets,
                         largest_difference (nats) over the common sets, passed
    '''
    # The reference ladder, and the one evaluate_v4.py stored in the cache (store_per_box_values); both are JSON
    # with "selected_R" and "sets" (set name -> total, ...)
    expected = json.loads((EXPECTED_PER_BOX_DIR / f"{seed_name}.json").read_text())
    stored   = json.loads(stored_per_box_file(record).read_text())

    # Compare the totals of the sets both ladders scored, and the selected sets
    common_sets  = sorted(set(expected["sets"]) & set(stored["sets"]))
    differences  = [abs(stored["sets"][name]["total"] - expected["sets"][name]["total"]) for name in common_sets]
    largest      = float(max(differences))
    same_set     = list(record["marginalized"]) == list(expected["selected_R"])
    return {"seed": seed_name, "selected_R_v4": record["marginalized"], "selected_R_reference": expected["selected_R"],
            "n_common_sets": len(common_sets), "largest_difference": largest,
            "passed": bool(same_set and largest < REGRESSION_TOLERANCE)}


def seed_result_markdown(seeds):
    '''
    The text of Base/RESULT.md: what the seeds are and how they score on this run's harness.

    The file holds one table row per seed (total and per-box logZ_box, selected R, gate quantity, chi^2_nu, L_zero,
    G0_U) followed by each seed's expression, coefficients and features.

    Parameters
    ----------

    seeds           ::   list
                         seed records in the order S1..S5, each with "seed_name"


    Returns
    -------
    text            :   str
                         markdown
    '''
    lines = ["# Seed forms for agentic_loop",
             "",
             "Model: P_hydro = (1 + S(k)) P_DMO(k). The forms below model S(k). They were scored with this run's harness",
             "(C_fit = C_fv/h + V_bcemu, no C_disc; score = per-box evidence logZ_box; see the brief). Submissions:",
             "`Base/sub/<name>.json`; residual tables: `Base/residuals/<name>.md`.",
             "",
             "| seed | logZ_box (total) | logZ_box/box | marginalized | best single R = {c} | chi2_nu mean | chi2_nu per suite (TNG, SIMBA, Astrid, Swift) | L_zero | G0_U |",
             "|---|---|---|---|---|---|---|---|---|"]

    # One table row per seed
    for seed in seeds:
        per_suite = ", ".join(f"{value:.2f}" for value in seed["chi2_per_suite"].values())
        lines.append(f"| {seed['seed_name']} | {seed['logZ_box']:.1f} | {seed['logZ_box'] / NUMBER_OF_BOXES:.3f} | "
                     f"{seed['marginalized']} | {seed[GATE_QUANTITY]:.1f} ({seed['single_best_coefficient']}) | "
                     f"{seed['chi2_mean']:.3f} | {per_suite} | {seed['L_zero_shot']:.2f} | {seed['gate0']['G0_U']} |")
    lines += [""]

    # One bullet per seed: the equation, its linear and nonlinear coefficients, and the halo features it uses
    for seed in seeds:
        lines += [f"- **{seed['seed_name']}**: `{seed['expr']}`  (lin {seed['lin']}, nl {list(seed['nl'])}, "
                  f"features {seed['features']})"]
    return "\n".join(lines) + "\n"


def spearman(first, second):
    '''
    Spearman rank correlation of two lists, as a dict for the json files.

    Parameters
    ----------

    first, second   ::   list
                         values per candidate, in the same candidate order


    Returns
    -------
    result          :   dict
                         rho, p_value, n
    '''
    correlation = spearmanr(first, second)
    return {"rho": float(correlation.statistic), "p_value": float(correlation.pvalue), "n": len(first)}


def fill_template(template_path, replacements):
    '''
    A template's text with its <<NAME>> placeholders replaced; every placeholder must be filled.

    The check ignores the text "<<'EOF'", a shell here-document marker that templates may contain and that is not a
    placeholder.

    Parameters
    ----------

    template_path   ::   pathlib.Path
                         the template

    replacements    ::   dict
                         placeholder name -> text


    Returns
    -------
    text            :   str
                         the filled text
    '''
    text = template_path.read_text()
    for name, value in replacements.items():
        text = text.replace(f"<<{name}>>", value)
    assert "<<" not in text.replace("<<'EOF'", ""), f"{template_path.name}: a placeholder is left"
    return text


def main():
    '''
    Collect Stage 0, check the regression, set the gate, and prepare Base/, harness/, brief.md and the workflow.
    '''
    # The loop starts from an empty harness: stop before anything is written if it already has trials (as the
    # shipped agentic_loop/harness/ has)
    if (HARNESS_DIR / "trial_state.yaml").exists():
        sys.exit(f"{HARNESS_DIR} already has trials: set V4_SETUP_OUTPUT_DIR (and V4_STAGE0_DIR) to folders of your "
                 f"own, see the header of this script")

    #####################################################################
    # collect the Stage 0 records of every shard
    #####################################################################
    candidates_file = json.loads(CANDIDATE_FILE.read_text())
    seed_keys       = candidates_file["seeds"]                                    # {"S1": "T35", ...}
    candidate_keys  = [candidate["key"] for candidate in candidates_file["candidates"]]

    records = []
    for shard_dir in sorted(STAGE0_DIR.glob("shard_*")):
        records += load_shard_records(shard_dir)

    # Every candidate must have a full per-box score, and every R = {} total must match log Z_cross({})
    scored  = [record for record in records if record.get("logZ_box") is not None]
    missing = sorted(set(candidate_keys) - {record["key"] for record in scored})
    assert not missing, f"candidates without a per-box score: {missing}"
    assert all(record["empty_set_check"] for record in scored), "a candidate fails the R = {} check"
    scored.sort(key=lambda record: -record["logZ_box"])                         # best candidate first
    record_of_key = {record["key"]: record for record in scored}

    #####################################################################
    # 1. regression of the seeds against the reference run (stage0/expected_seeds/)
    #####################################################################
    seeds = []
    for seed_name, key in seed_keys.items():
        seed = dict(record_of_key[key])
        seed["seed_name"] = seed_name
        seeds.append(seed)
    regression = [check_regression(seed["seed_name"], seed) for seed in seeds]
    for result in regression:
        print(f"regression {result}")
    if not all(result["passed"] for result in regression):
        sys.exit("REGRESSION FAILED: the v4 harness does not reproduce the reference per-box ladders; stop and report")

    #####################################################################
    # 2. rank correlations over the candidates
    #####################################################################
    # How well each cheap quantity ranks the candidates like the final score logZ_box does. L_zero and chi^2 are
    # losses (lower is better), so they are correlated with -logZ_box; a positive rho means agreement in every case.
    final_scores  = [record["logZ_box"] for record in scored]
    gate_values   = [record[GATE_QUANTITY] for record in scored]
    zero_losses   = [record["L_zero_shot"] for record in scored]
    chi2_means    = [record["chi2_mean"] for record in scored]
    correlations  = {"spearman_single_best_vs_logZ_box": spearman(gate_values, final_scores),
                     "spearman_L_zero_vs_minus_logZ_box": spearman(zero_losses, [-value for value in final_scores]),
                     "spearman_chi2_vs_minus_logZ_box": spearman(chi2_means, [-value for value in final_scores])}

    #####################################################################
    # 3. gate
    #####################################################################
    # gate_margin = 1.10 x the largest shortfall of a seed's gate value below the best candidate's (nats)
    best_candidate = max(gate_values)
    seed_values    = {seed["seed_name"]: seed[GATE_QUANTITY] for seed in seeds}
    largest_gap    = max(best_candidate - value for value in seed_values.values())
    gate_margin    = SAFETY_MARGIN * largest_gap
    best_seed      = max(seed_values.values())                                  # the starting "best so far"
    gate_settings  = {"gate_quantity": GATE_QUANTITY, "higher_is_better": True, "gate_margin": round(gate_margin, 1),
                      "best_seed_value": round(best_seed, 1),
                      "rule": "trial needs logZ_box_single_best >= best logZ_box_single_best so far (seeds and earlier "
                              "trials) - gate_margin to get the full per-box ladder; logZ_box_single_best = highest "
                              "per-box evidence over single-coefficient sets (the ladder's first step); gate_margin = "
                              "1.10 * max over seeds of (best candidate value - seed value)",
                      **correlations}

    # The per-candidate summary of stage0/stage0_evidence.json, best logZ_box first
    table = [{"key": record["key"], "logZ_box": record["logZ_box"], "logZ_box_per_box": record["logZ_box_per_box"],
              "marginalized": record["marginalized"], "sigma_fold": record["sigma_fold"],
              GATE_QUANTITY: record[GATE_QUANTITY], "single_best_coefficient": record["single_best_coefficient"],
              "logZ_box_empty": record["logZ_box_empty"], "chi2_mean": record["chi2_mean"],
              "chi2_per_suite": record["chi2_per_suite"], "L_zero": record["L_zero_shot"],
              "G0_U": record["gate0"]["G0_U"], "n_coeff": record["n_coeff"], "seconds": record["seconds"]}
             for record in scored]
    (STAGE0_DIR / "stage0_evidence.json").write_text(json.dumps(
        {"candidates": table, "seeds": seed_keys, "gate": gate_settings, "regression": regression,
         "seed_values": seed_values, "best_candidate": best_candidate, "largest_seed_gap": largest_gap}, indent=1))

    #####################################################################
    # 4. seed folder, harness, brief and workflow
    #####################################################################
    # Residual tables of the seeds, retitled from their Stage 0 trial id to the seed name
    (SEED_DIR / "residuals").mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        residual_text = (Path(seed["shard_dir"]) / "residuals" / f"{seed['trial']}.md").read_text()
        residual_text = residual_text.replace(f"# Residuals {seed['trial']}", f"# Residuals {seed['seed_name']} (seed)")
        (SEED_DIR / "residuals" / f"{seed['seed_name']}.md").write_text(residual_text)
    (SEED_DIR / "RESULT.md").write_text(seed_result_markdown(seeds))

    # The loop's harness folder must be empty of trials; it gets the gate, the seed summary and the notebook header
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    assert not (HARNESS_DIR / "trial_state.yaml").exists(), "the loop harness already has trials"
    (HARNESS_DIR / "gate.json").write_text(json.dumps(gate_settings, indent=1))
    seed_summary = [{"seed": seed["seed_name"], "logZ_box": seed["logZ_box"], "marginalized": seed["marginalized"],
                     GATE_QUANTITY: seed[GATE_QUANTITY], "residuals": f"agentic_loop/Base/residuals/"
                                                                       f"{seed['seed_name']}.md"} for seed in seeds]
    (HARNESS_DIR / "seeds.json").write_text(json.dumps(seed_summary, indent=1))
    notebook_header = ("# agentic_loop lab notebook (append-only)\n\n"
                       "Seeds: `agentic_loop/Base/RESULT.md` (S1-S5, scored with this run's harness). The "
                       "engine: P = (1+S) P_DMO,\nC_fit = C_fv/h + V_bcemu, no C_disc. Primary score: logZ_box, the "
                       "per-box evidence (higher is better).\n"
                       f"Cheap gate: the full ladder runs only if logZ_box_single_best >= best so far - "
                       f"{gate_margin:.1f} (start: best seed {best_seed:.1f}); otherwise the trial is SCREENED.\n\n")
    (HARNESS_DIR / "lab_notebook.md").write_text(notebook_header)
    for folder in (OUTPUT_DIR / "submissions", HARNESS_DIR / "proposals", OUTPUT_DIR / "scratch"):
        folder.mkdir(exist_ok=True)

    # The brief and the round workflow, with the repository path, the Python interpreter and the Stage 0 rank
    # correlations filled in
    replacements = {"ROOT": str(REPOSITORY_ROOT), "PYTHON": sys.executable,
                    "RHO_SINGLE": f"{correlations['spearman_single_best_vs_logZ_box']['rho']:.2f}",
                    "RHO_L_ZERO": f"{correlations['spearman_L_zero_vs_minus_logZ_box']['rho']:.2f}",
                    "RHO_CHI2": f"{correlations['spearman_chi2_vs_minus_logZ_box']['rho']:.2f}"}
    (OUTPUT_DIR / "brief.md").write_text(fill_template(BRIEF_TEMPLATE, replacements))
    (OUTPUT_DIR / "workflow_rounds.js").write_text(fill_template(WORKFLOW_TEMPLATE, {"ROOT": str(REPOSITORY_ROOT),
                                                                                    "PYTHON": sys.executable}))

    #####################################################################
    # print the candidate table, the correlations and the gate
    #####################################################################
    seed_of_key = {key: name for name, key in seed_keys.items()}
    for row in table:
        print(f"  {row['key']:5s} {seed_of_key.get(row['key'], '  '):3s} logZ_box/box {row['logZ_box_per_box']:8.3f}  "
              f"R {row['marginalized']}  single best {row[GATE_QUANTITY]:10.1f}  chi2 {row['chi2_mean']:7.3f}  "
              f"L_zero {row['L_zero']:9.2f}  G0_U {row['G0_U']}  ({row['seconds']} s)")
    print(f"correlations: {correlations}")
    print(f"gate: best candidate {best_candidate:.1f}, largest seed gap {largest_gap:.1f}, margin {gate_margin:.1f} nats, "
          f"best seed {best_seed:.1f}")


if __name__ == "__main__":
    main()
