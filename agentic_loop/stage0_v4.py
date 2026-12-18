"""Stage 0 of agentic_loop: score the 15 Stage-0 candidates of the two earlier runs (the seeds S1-S5 among them)
with the loop's harness, without the gate (evaluate_v4.py --stage0).

The candidates are split into shards; each shard is scored one form at a time in its own harness folder
(stage0/shard_<n>/), because a harness scores one form at a time (lock). Each shard records, for every form, its
candidate key and stage-0 trial id in stage0/shard_<n>/key_of_trial.json. Resumable: keys already recorded are skipped.
run_stage0.sh starts the shards in parallel, then setup_loop_v4.py.

Where it sits: this is the step before the loop. Its outputs (the per-box ladders of the candidates) are read by
setup_loop_v4.py, which checks the seeds, calibrates the gate and writes Base/, harness/ and the agents' brief.

Inputs:   stage0/candidates.json               the candidates: {"candidates": [{"key", "submission"}, ...]}, the key
                                               being the candidate's id in the earlier runs (e.g. "T11") and the
                                               submission the path of its equation file (stage0/candidates/<key>.json)
Outputs:  stage0/shard_<n>/trial_state.yaml    one record per scored candidate (written by evaluate_v4.py)
          stage0/shard_<n>/key_of_trial.json   stage-0 trial id (T01, T02, ...) -> candidate key
          stage0/shard_<n>/...                 the harness's other files (freeze file, residual tables, ...)

Environment (optional): V4_STAGE0_DIR (the Stage 0 folder, default agentic_loop/stage0: candidates.json is read
from it and the shard folders are written into it), and the variables of evaluate_v4.py (V4_WORKERS, V4_CACHE_ROOT,
PK_NPAR, V4_TEST_BOXES_PER_SUITE), which the harness processes inherit.

The shipped agentic_loop/stage0/ already holds the scored shards of the run, so this script skips every candidate
there. To rerun Stage 0, point V4_STAGE0_DIR at a folder of your own that holds a candidates.json (its submission
paths are relative to the repository root, or absolute).

Run (from the repository root):  V4_WORKERS=<n> python agentic_loop/stage0_v4.py <shard index> <number of shards>
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

TRACK_DIR   = Path(__file__).resolve().parent          # agentic_loop/
REPOSITORY_ROOT = TRACK_DIR.parent                         # the repository root

#####################################################################
# Settings
#####################################################################
STAGE0_DIR     = Path(os.environ.get("V4_STAGE0_DIR", TRACK_DIR / "stage0"))   # shard folders are written here
CANDIDATE_FILE = STAGE0_DIR / "candidates.json"       # the candidates and which of them are the seeds S1-S5
HARNESS_FILE   = TRACK_DIR / "evaluate_v4.py"         # the loop's harness, run once per candidate in a subprocess


def harness_environment(harness_dir):
    '''
    The environment of one evaluate_v4.py --stage0 process: its harness folder, base mode and PYTHONPATH.

    Parameters:
        harness_dir :: pathlib.Path -- the shard's harness folder

    Returns:
        environment :: dict -- a copy of os.environ with the harness settings added
    '''
    environment = dict(os.environ)
    # evaluate_v4.py keeps its trial records, freeze file and residual tables in V4_HARNESS_DIR.
    environment["V4_HARNESS_DIR"] = str(harness_dir)
    # Base mode: Loop.evaluate._check (the form limits) then allows up to 6 nonlinear coefficients instead of 1-2.
    # Every Stage 0 candidate has 1-2, so the setting changes no result.
    environment["PK_ML4PS_BASE"]  = "1"
    environment["PYTHONPATH"]     = f"{REPOSITORY_ROOT}:{REPOSITORY_ROOT / 'base_engine'}"
    return environment


def release_orphaned_freeze(harness_dir, number_of_recorded_trials):
    '''
    After a harness error the trial is not recorded, but its id may be frozen; remove that freeze row (as the earlier
    run did).

    The freeze file (candidates_frozen.jsonl, one JSON row per trial id, see core/engine/registry.py) is written before
    a form is scored and refuses a changed expression under an id already frozen. If the harness crashed after
    freezing, the next candidate would get the same id and be refused, so the orphaned row is removed.

    Parameters:
        harness_dir               :: pathlib.Path -- the shard's harness folder
        number_of_recorded_trials :: int          -- trials recorded so far; the orphaned id is the next one

    Returns:
        None :: NoneType -- candidates_frozen.jsonl is rewritten without the orphaned row
    '''
    frozen_file = harness_dir / "candidates_frozen.jsonl"
    orphan_id   = f"T{number_of_recorded_trials + 1:02d}"          # trial ids are T01, T02, ... in record order
    if not frozen_file.exists():
        return
    # splitlines(True) keeps the line endings, so the kept rows are written back unchanged.
    kept_lines = [line for line in frozen_file.read_text().splitlines(True)
                  if json.loads(line)["record"]["form_id"] != orphan_id]
    frozen_file.write_text("".join(kept_lines))
    print(f"harness error: released frozen id {orphan_id}", flush=True)


def score_forms(harness_dir, forms):
    '''
    Score forms one at a time in one harness folder and record which trial id each key got.

    Each form is scored by running evaluate_v4.py --stage0 in a subprocess; afterwards the new record at the end of
    trial_state.yaml gives the trial id the harness assigned, which is stored with the candidate key in
    key_of_trial.json. A key already in key_of_trial.json is skipped, so an interrupted shard can be restarted.

    Parameters:
        harness_dir :: pathlib.Path -- the harness folder
        forms       :: list         -- list of (key, submission path)

    Returns:
        None :: NoneType -- results are written to the harness folder
    '''
    key_file   = harness_dir / "key_of_trial.json"
    state_file = harness_dir / "trial_state.yaml"
    harness_dir.mkdir(parents=True, exist_ok=True)
    environment = harness_environment(harness_dir)

    for key, submission_path in forms:
        # Re-read the key map each time, so it always matches the records written so far.
        key_of_trial = json.loads(key_file.read_text()) if key_file.exists() else {}
        if key in key_of_trial.values():
            print(f"{key}: already scored, skipped", flush=True)
            continue

        # Score the form; only the tail of its output is printed (the full log is long).
        completed = subprocess.run([sys.executable, str(HARNESS_FILE), str(submission_path), "--stage0"],
                                   cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True)
        print(f"{key}: {completed.stdout.strip()[-600:]} {completed.stderr.strip()[-400:]}", flush=True)

        # If the number of records did not grow, the harness failed before it recorded the trial.
        trials_before = len(key_of_trial)
        trials        = yaml.safe_load(state_file.read_text())["trials"] if state_file.exists() else []
        if len(trials) == trials_before:
            release_orphaned_freeze(harness_dir, trials_before)        # harness error: nothing recorded
            continue

        # The last record is the one just written: map its trial id to the candidate key.
        key_of_trial[trials[-1]["trial"]] = key
        key_file.write_text(json.dumps(key_of_trial, indent=1))


def candidate_forms(shard_index, number_of_shards):
    '''
    The candidates of one shard (every number_of_shards-th candidate, in the order of the candidate file).

    Parameters:
        shard_index      :: int -- 0 .. number_of_shards - 1
        number_of_shards :: int -- how many shards run in parallel

    Returns:
        forms :: list -- list of (key, submission path), the path absolute (pathlib.Path)
    '''
    candidates = json.loads(CANDIDATE_FILE.read_text())["candidates"]
    forms = []
    # Round-robin assignment: candidate number `position` goes to shard position mod number_of_shards.
    for position, candidate in enumerate(candidates):
        if position % number_of_shards == shard_index:
            forms.append((candidate["key"], REPOSITORY_ROOT / candidate["submission"]))
    return forms


if __name__ == "__main__":
    shard_index      = int(sys.argv[1])
    number_of_shards = int(sys.argv[2])
    score_forms(STAGE0_DIR / f"shard_{shard_index}", candidate_forms(shard_index, number_of_shards))
