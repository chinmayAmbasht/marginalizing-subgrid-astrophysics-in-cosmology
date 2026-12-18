#!/usr/bin/env bash
#
# run_stage0.sh
#
# Purpose : run once on a compute node before the loop: Stage 0 (the 15 candidates, scored by the v4
#           harness without the gate, NUMBER_OF_SHARDS harness folders in parallel), then setup_loop_v4.py
#           (regression of the seeds against their expected per-box ladders, gate calibration, Base/, harness/,
#           brief.md, workflow_rounds.js).
#           Resumable: candidates already scored are skipped. Stops if setup's regression check fails.
# Inputs  : agentic_loop/stage0/candidates.json and the candidate equations in agentic_loop/stage0/candidates/
# Outputs : agentic_loop/stage0/shard_<n>/ (one harness folder per shard, see stage0_v4.py),
#           agentic_loop/logs/stage0_shard<n>.log (one log per shard), and the files setup_loop_v4.py writes
# Usage   : cd <repository root>
#           export PYTHON_EXECUTABLE=<python of an environment with numpy, scipy, sympy, h5py and pyyaml>
#           mkdir -p agentic_loop/logs
#           nohup bash agentic_loop/run_stage0.sh > agentic_loop/logs/stage0.log 2>&1 &
# Optional environment (defaults in brackets):
#           NUMBER_OF_SHARDS [3], V4_WORKERS [the cores left after SPARE_CORES, shared by the shards], PK_NPAR [4],
#           V4_LOG_DIR [agentic_loop/logs]; and, passed on to the Python scripts, V4_STAGE0_DIR [agentic_loop/stage0],
#           V4_SETUP_OUTPUT_DIR [agentic_loop], V4_CACHE_ROOT [agentic_loop/cache], V4_TEST_BOXES_PER_SUITE [unset].
#
# The shipped agentic_loop/stage0/ holds every scored candidate, so with the default folders the shards skip every
# candidate and setup_loop_v4.py stops at once because agentic_loop/harness/ already holds the loop's trials. To
# rerun, give your own folders. A reduced test (one candidate scored on one core, per-box steps on 20 boxes per
# suite, 10-15 minutes; see the header of evaluate_v4.py):
#           cp -r agentic_loop/stage0 cache/stage0_test        # then remove the last candidate of one shard from its
#                                                               # key_of_trial.json and trial_state.yaml
#           V4_STAGE0_DIR=cache/stage0_test V4_SETUP_OUTPUT_DIR=cache/setup_test V4_CACHE_ROOT=cache/test_cache \
#           V4_LOG_DIR=cache/stage0_test_logs V4_WORKERS=1 PK_NPAR=1 V4_TEST_BOXES_PER_SUITE=20 \
#           bash agentic_loop/run_stage0.sh
#
# No `set -e`: a failing shard must not kill the other shards; the setup step at the end is checked explicitly.
set -uo pipefail

# ---- settings -------------------------------------------------------------------
TRACK_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # agentic_loop
REPOSITORY_ROOT="$(cd "$TRACK_DIRECTORY/.." && pwd)"                    # the repository root
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"                         # override with an environment's python
NUMBER_OF_SHARDS="${NUMBER_OF_SHARDS:-3}"                                  # 15 candidates: 5 per shard
SPARE_CORES=2                                                              # left for the shell
LOG_DIRECTORY="${V4_LOG_DIR:-$TRACK_DIRECTORY/logs}"                       # one log per shard

# cores this process may use: nproc honours OMP_NUM_THREADS (some clusters set it to 1), so ask the scheduler affinity
AVAILABLE_CORES=$("$PYTHON_EXECUTABLE" -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())")
# per-box worker processes of each shard (read by evaluate_v4.py); the remaining cores are shared evenly by the shards
export V4_WORKERS="${V4_WORKERS:-$(( (AVAILABLE_CORES - SPARE_CORES) / NUMBER_OF_SHARDS ))}"
# the four leave-one-suite-out folds are fitted in parallel
export PK_NPAR="${PK_NPAR:-4}"
# one linear-algebra thread per process: the worker processes already use every core
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# the repository root and base_engine must be importable (relative paths: the script cds to the root below)
export PYTHONPATH=".:base_engine"

# ---- check the environment ------------------------------------------------------
cd "$REPOSITORY_ROOT"
mkdir -p "$LOG_DIRECTORY"
echo "node $(hostname), $AVAILABLE_CORES cores; $NUMBER_OF_SHARDS shards x $V4_WORKERS workers; started $(date +%H:%M:%S)"
# stop at once if a required package is missing, before hours of scoring start
"$PYTHON_EXECUTABLE" -c "import numpy, scipy, sympy, h5py, yaml; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__)" || exit 1

# ---- Stage 0: one background process per shard ------------------------------------
for SHARD_INDEX in $(seq 0 $(( NUMBER_OF_SHARDS - 1 ))); do
    "$PYTHON_EXECUTABLE" "$TRACK_DIRECTORY/stage0_v4.py" "$SHARD_INDEX" "$NUMBER_OF_SHARDS" \
        > "$LOG_DIRECTORY/stage0_shard${SHARD_INDEX}.log" 2>&1 &
done
# wait for every shard to finish
wait
echo "== stage 0 finished $(date +%H:%M:%S)"
# summary: every log line that starts with a T id and a colon (the result lines of the candidates), first 200 characters
grep -h "^T[0-9]*:" "$LOG_DIRECTORY"/stage0_shard*.log | cut -c1-200

# ---- set up the loop ----------------------------------------------------------------
"$PYTHON_EXECUTABLE" "$TRACK_DIRECTORY/setup_loop_v4.py" || { echo "SETUP FAILED: stop and report"; exit 1; }
echo "== setup done $(date +%H:%M:%S); the loop can start"
