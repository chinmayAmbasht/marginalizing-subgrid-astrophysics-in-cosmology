"""The loop's state for the rounds workflow: the parent of the next round and the budget used, as one JSON
line. The parent is the record with the highest logZ_box among the seeds (harness/seeds.json) and the trials that got
the full ladder (status presentable or scored); before the first trial it is the best seed.

Where it sits: the orchestration of the rounds (workflow_rounds.js) runs this script at the start of every round and
passes the printed line to the agents, who build their proposals on the parent equation.

Inputs:   harness/seeds.json        the seed forms with their logZ_box (written when the loop was set up)
          harness/trial_state.yaml  every trial so far, appended by evaluate_v4.py (may not exist before trial 1)
Output:   one JSON line on stdout, e.g.
          {"best_trial": "T23", "best_logZ_box": 151000.0, "best_is_seed": false, "n_used": 12, "n_records": 14,
           "budget": 65}
          logZ_box is the per-box evidence summed over the four folds and all held-out boxes, in nats (higher is
          better).

Run (from the repository root):  python agentic_loop/loop_state.py
"""
import json
import os
from pathlib import Path

import yaml

TRACK_DIR   = Path(__file__).resolve().parent                                   # agentic_loop/
HARNESS_DIR = Path(os.environ.get("V4_HARNESS_DIR", TRACK_DIR / "harness"))     # as evaluate_v4.py

#####################################################################
# Settings
#####################################################################
SCORED_STATUSES = ("presentable", "scored")       # records with a full per-box ladder
DEFAULT_BUDGET  = 60                              # number of trials, used only if trial_state.yaml has no budget


def main():
    '''
    Print {"best_trial", "best_logZ_box", "best_is_seed", "n_used", "n_records", "budget"} as one JSON line.

    best_trial is the seed or trial id with the highest logZ_box, best_is_seed says whether it is a seed form, n_used
    counts the trials charged to the budget (successful trials, as counted by evaluate_v4.py), n_records counts every
    record in trial_state.yaml, and budget is the total number of trials allowed.

    Parameters:
        none

    Returns:
        None :: NoneType -- the result is printed to stdout
    '''
    # Candidates for the parent: (id, logZ_box in nats, is_seed). Every seed form is a candidate.
    candidates = [(seed["seed"], float(seed["logZ_box"]), True)
                  for seed in json.loads((HARNESS_DIR / "seeds.json").read_text())]

    # Read the trial records; before the first trial the file does not exist, and an empty file loads as None.
    state_file = HARNESS_DIR / "trial_state.yaml"
    state      = yaml.safe_load(state_file.read_text()) if state_file.exists() else {}
    state      = state or {}

    # Add every trial that got the full per-box ladder (screened or failed trials have no comparable logZ_box).
    for trial in state.get("trials", []):
        if trial.get("status") in SCORED_STATUSES and trial.get("logZ_box") is not None:
            candidates.append((trial["trial"], float(trial["logZ_box"]), False))

    # The parent is the candidate with the highest evidence.
    best_id, best_value, best_is_seed = max(candidates, key=lambda candidate: candidate[1])
    print(json.dumps({"best_trial": best_id, "best_logZ_box": best_value, "best_is_seed": best_is_seed,
                      "n_used": int(state.get("n_used", 0)), "n_records": int(state.get("n_records", 0)),
                      "budget": int(state.get("budget", DEFAULT_BUDGET))}))


if __name__ == "__main__":
    main()
