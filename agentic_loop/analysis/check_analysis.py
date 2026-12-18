"""Checks of the analysis of all 152 equations, read-only, printed and written to <output>/analysis_checks.json.

Per form of analysis/forms_v4.txt:
  done             which steps have their output (gaussian, logz_cross, flat, and the losses of the selected sets)
  empty set        sum_b log Z_b({}) = log Z_cross({}) of the same folds (gaussian step), flat({}) = Gaussian({})
  V_bcemu reference   fixed forms only (same engine, same Gaussian prior, same V_bcemu_flat covariance): every log Z_cross
                   ladder step both runs scored (87 forms), and every per-box set both runs scored (S1-S5, G029), must
                   agree within TOLERANCE (agentic_loop/expected/*_vbcemu).
                   Earlier reference values computed with V_survey in place of V_bcemu are not compared.
  quadrature       the largest convergence change and tail weight of the selected sets, both priors
Run (from the repository root):  python agentic_loop/analysis/check_analysis.py

Where it sits: run after analyse_form.py has run on every key (run_analysis_node.sh). "reference" is a run of
the same engine on another machine; its outputs are in agentic_loop/expected/ (per_box_vbcemu/: S1-S5 and G029,
logz_cross_vbcemu/: the 87 fixed forms). It takes a few seconds and rewrites analysis/out/analysis_checks.json, which
it reproduces exactly from the shipped outputs.

Inputs:   analysis/forms_v4.txt, analysis/out/{per_box_gaussian,per_box_flat,logz_cross,losses}/ (from analyse_form.py),
          agentic_loop/expected/per_box_vbcemu/<key>.json and expected/logz_cross_vbcemu/<key>.json (the reference)
Output:   analysis/out/analysis_checks.json (one row per form) and a summary on stdout
All evidence values are in nats.
"""
import json
import os
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent         # agentic_loop/analysis/
TRACK_DIR    = ANALYSIS_DIR.parent                     # agentic_loop/

#####################################################################
# Settings
#####################################################################
OUTPUT_ROOT   = Path(os.environ.get("V4_ANALYSIS_OUTPUT", ANALYSIS_DIR / "out"))
FORMS_FILE    = ANALYSIS_DIR / "forms_v4.txt"
EXPECTED_DIR  = TRACK_DIR / "expected"
PER_BOX_REFERENCE_DIR = EXPECTED_DIR / "per_box_vbcemu"       # reference run, V_bcemu_flat
LADDER_REFERENCE_DIR  = EXPECTED_DIR / "logz_cross_vbcemu"    # reference run, V_bcemu_flat
REFERENCE_LABEL       = "V_bcemu reference"                       # name of the reference run in the printed summary
TOLERANCE     = 0.5            # nats on totals over 3726 boxes (same code and platform: round-off only)


def read_json(path):
    '''
    A json file, or None if it does not exist.

    Parameters:
        path :: pathlib.Path -- the file

    Returns:
        contents :: dict or None -- the parsed file, None if the file is missing
    '''
    return json.loads(path.read_text()) if path.exists() else None


def largest_set_difference(new_sets, expected_sets):
    '''
    The largest |difference| of the totals of the sets two per-box runs both scored.

    Parameters:
        new_sets      :: dict -- set name -> {"total", ...} of this run ("sets" of a per_box_gaussian/<key>.json)
        expected_sets :: dict -- the same for the reference run

    Returns:
        largest :: float or None -- nats; None if no set is common
    '''
    common = set(new_sets) & set(expected_sets)
    if not common:
        return None
    return max(abs(new_sets[name]["total"] - expected_sets[name]["total"]) for name in common)


def largest_ladder_difference(new_record, expected_record):
    '''
    The largest |difference| of log Z_cross over the ladder steps two runs both scored.

    Parameters:
        new_record      :: dict -- model_comparison-format record with "ladder" (a list of {"R", "logZ_cross"}) of
                                   this run (logz_cross/<key>.json)
        expected_record :: dict -- the same for the reference run

    Returns:
        largest :: float or None -- nats; None if no step is common
    '''
    # Key each step by its set name ("k0+A", "" for R = {}) so steps can be matched between the two runs.
    expected_steps = {"+".join(step["R"]): step["logZ_cross"] for step in expected_record["ladder"]}
    differences    = [abs(step["logZ_cross"] - expected_steps["+".join(step["R"])]) for step in new_record["ladder"]
                      if "+".join(step["R"]) in expected_steps]
    return max(differences) if differences else None


def check_form(key):
    '''
    The checks of one form.

    Parameters:
        key :: str -- model key

    Returns:
        row :: dict -- key, done steps, checks and differences (fields are left out when their inputs are missing)
    '''
    # The outputs of analyse_form.py; None marks a step that has not run.
    gaussian   = read_json(OUTPUT_ROOT / "per_box_gaussian" / f"{key}.json")
    flat       = read_json(OUTPUT_ROOT / "per_box_flat" / f"{key}.json")
    logz_cross = read_json(OUTPUT_ROOT / "logz_cross" / f"{key}.json")
    row = {"key": key, "gaussian": gaussian is not None, "flat": flat is not None,
           "logz_cross": logz_cross is not None}

    # Gaussian step: predictions done (the loss file of the selected set exists), the R = {} check, and the
    # quadrature diagnostics of the selected set.
    if gaussian is not None:
        selected_loss = OUTPUT_ROOT / "losses" / f"{key}__gaussian__{'+'.join(gaussian['selected_R']) or 'none'}.json"
        row["predictions"]     = selected_loss.exists()
        row["empty_set_check"] = gaussian["empty_set_check"]
        selected = gaussian["sets"]["+".join(gaussian["selected_R"])]
        row["gaussian_conv_max"] = selected["conv_max"]
        row["gaussian_tail_max"] = selected["tail_max"]

    # Flat step: flat({}) = Gaussian({}), the convergence of the selected set, and the number of boxes whose
    # integral was undefined, summed over every scored set.
    if flat is not None:
        row["flat_empty_check"] = flat["flat_equals_gaussian_empty"]
        selected = flat["sets"]["+".join(flat["selected_R"])]
        row["flat_conv_max"]    = selected["conv_max"]
        row["flat_n_undefined"] = sum(entry.get("n_undefined", 0) for entry in flat["sets"].values())

    # Comparison with the reference run, for the forms it scored.
    expected_per_box = read_json(PER_BOX_REFERENCE_DIR / f"{key}.json")
    expected_ladder  = read_json(LADDER_REFERENCE_DIR / f"{key}.json")
    if gaussian is not None and expected_per_box is not None:
        row["reference_per_box_difference"] = largest_set_difference(gaussian["sets"], expected_per_box["sets"])
        row["reference_same_R"]             = gaussian["selected_R"] == expected_per_box["selected_R"]
    if logz_cross is not None and expected_ladder is not None:
        row["reference_logz_cross_difference"] = largest_ladder_difference(logz_cross, expected_ladder)
    return row


def main():
    '''
    Check every form of forms_v4.txt and print a summary.

    Parameters:
        none

    Returns:
        None :: NoneType -- writes OUTPUT_ROOT/analysis_checks.json and prints the summary
    '''
    assert LADDER_REFERENCE_DIR.is_dir(), \
        f"{LADDER_REFERENCE_DIR} is missing: it holds the reference run's log Z_cross ladders (shipped with the repository)"
    # Model keys: first word of each non-comment line.
    keys = [line.split()[0] for line in FORMS_FILE.read_text().splitlines() if line.strip() and line[0] != "#"]
    rows = [check_form(key) for key in keys]
    (OUTPUT_ROOT / "analysis_checks.json").write_text(json.dumps(rows, indent=1))

    # How many forms have each step done.
    for step in ("gaussian", "logz_cross", "flat", "predictions"):
        print(f"{step:12s} done: {sum(bool(row.get(step)) for row in rows)}/{len(rows)}")

    # Forms that fail either R = {} check (a missing check, None, is not a failure).
    failures = [row["key"] for row in rows if row.get("empty_set_check") is False or row.get("flat_empty_check") is False]
    print(f"R = {{}} check failures: {failures}")

    # Agreement with the reference run.
    per_box_differences = [row["reference_per_box_difference"] for row in rows
                           if row.get("reference_per_box_difference") is not None]
    ladder_differences  = [row["reference_logz_cross_difference"] for row in rows
                           if row.get("reference_logz_cross_difference") is not None]
    if per_box_differences:
        print(f"{REFERENCE_LABEL} per-box: {len(per_box_differences)} forms, largest difference "
              f"{max(per_box_differences):.3g} nats; R differs for "
              f"{[row['key'] for row in rows if row.get('reference_same_R') is False]}")
    if ladder_differences:
        print(f"{REFERENCE_LABEL} log Z_cross: {len(ladder_differences)} forms, largest difference "
              f"{max(ladder_differences):.3g}")
    out_of_tolerance = [row["key"] for row in rows
                        if (row.get("reference_per_box_difference") or 0) > TOLERANCE
                        or (row.get("reference_logz_cross_difference") or 0) > TOLERANCE]
    print(f"beyond {TOLERANCE} nats: {out_of_tolerance}")


if __name__ == "__main__":
    main()
