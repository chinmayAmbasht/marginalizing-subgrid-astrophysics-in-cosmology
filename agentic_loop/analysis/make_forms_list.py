"""After the loop: the list of forms to analyse, analysis/forms_v4.txt.

  loop trials   every trial of this loop that was scored (presentable, scored or screened), most coefficients first
                (the expensive forms start first, so the shards balance)
  fixed forms   analysis/fixed_forms.txt (S1-S5, VD, C_c##, U_c##, G###, in the order of that file)
Shard s of n takes the lines s, s + n, s + 2n, ... (run_analysis_node.sh).

Where it sits: run after the loop has finished. run_analysis_node.sh reads forms_v4.txt and runs analyse_form.py on
each key of its shard.

Inputs:   harness/trial_state.yaml     the loop's trial records (written by evaluate_v4.py)
          analysis/fixed_forms.txt     one key per line of the comparison forms; lines that start with "#" are comments
Output:   analysis/forms_v4.txt        a "#" header line, then one model key per line

Environment (optional): V4_FORMS_FILE, the list to write (default analysis/forms_v4.txt).

The shipped analysis/forms_v4.txt holds the same 152 keys in another order (loop trials by chi^2 mean, then the fixed
forms by their chi^2_nu in the reference run), into which the list was re-sorted to balance the shards of the analysis
rerun. The order decides only which node analyses which form, never a result. To compare without overwriting it:
    V4_FORMS_FILE=cache/forms_v4.txt python agentic_loop/analysis/make_forms_list.py

Run (from the repository root):  python agentic_loop/analysis/make_forms_list.py
"""
import os
from pathlib import Path

import yaml

ANALYSIS_DIR = Path(__file__).resolve().parent         # agentic_loop/analysis/
TRACK_DIR    = ANALYSIS_DIR.parent                     # agentic_loop/

#####################################################################
# Settings
#####################################################################
TRIAL_STATE_FILE = TRACK_DIR / "harness" / "trial_state.yaml"
FIXED_FORMS_FILE = ANALYSIS_DIR / "fixed_forms.txt"
FORMS_FILE       = Path(os.environ.get("V4_FORMS_FILE", ANALYSIS_DIR / "forms_v4.txt"))
COUNTED_STATUSES = ("presentable", "scored", "screened")    # every status of a trial that the harness scored


def main():
    '''
    Write analysis/forms_v4.txt: the loop's scored trials, then the fixed comparison forms.

    Parameters:
        none

    Returns:
        None :: NoneType -- the list is written to FORMS_FILE and a one-line summary is printed
    '''
    # Loop trials the harness scored, sorted by number of coefficients, largest first (the sort is stable, so trials
    # with the same number keep their record order).
    trials      = yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]
    loop_trials = [trial for trial in trials if trial.get("status") in COUNTED_STATUSES]
    loop_trials.sort(key=lambda trial: -int(trial.get("n_coeff", 0)))

    # Comparison forms, in file order, without blank lines and comment lines.
    fixed_forms = [line.strip() for line in FIXED_FORMS_FILE.read_text().splitlines()
                   if line.strip() and not line.startswith("#")]

    # One header line (skipped by run_analysis_node.sh), then one key per line.
    lines = ["# key   (loop trials first, most coefficients first; then the fixed forms; shard = line index mod n)"]
    lines += [trial["trial"] for trial in loop_trials]
    lines += fixed_forms
    FORMS_FILE.write_text("\n".join(lines) + "\n")
    print(f"{FORMS_FILE}: {len(loop_trials)} loop trials + {len(fixed_forms)} fixed forms")


if __name__ == "__main__":
    main()
