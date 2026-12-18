#!/usr/bin/env bash
#
# run_robust_node.sh
#
# Purpose : multistart run on one node of a computing cluster: rerun the Gaussian per-box ladder and the predictions of
#           one shard of the forms list with multistart MAP fits and converged per-box evidence
#           (robust_fits/analyse_form_robust.py). Shard s of n holds the lines s, s + n, s + 2n, ...
#           For every form it first copies the v4 flat and log Z_cross outputs (unchanged by the multistart fits) from
#           analysis/out into analysis/out_multistart, then runs the steps gaussian and predictions there.
#           FORMS_IN_PARALLEL forms at once, each with V4_WORKERS processes. After the shard it packs
#           analysis/out_multistart and analysis/logs_multistart into analysis/results_multistart_shard<s>.tar.gz; rerunning
#           skips done steps and repacks.
#           Optional env overrides: FORMS_FILE (default analysis/forms_v4.txt), FORMS_IN_PARALLEL (default 4),
#           V4_WORKERS (default usable cores / FORMS_IN_PARALLEL), FOLD_PROCESSES (default 4: PK_NPAR, the folds
#           fitted in parallel).
#           A quick test of one cheap form on one machine (C_c02, one coefficient, a few minutes):
#               printf 'C_c02\n' > /tmp/one_form.txt
#               FORMS_FILE=/tmp/one_form.txt FOLD_PROCESSES=1 FORMS_IN_PARALLEL=1 V4_WORKERS=1 \
#                   bash robust_fits/run_robust_node.sh 0 1
# Usage   : cd <repository root>
#           export PYTHON_EXECUTABLE=$WORK/envs/perbox/bin/python
#           nohup bash robust_fits/run_robust_node.sh <shard> <number of shards> \
#               > agentic_loop/analysis/run_multistart_shard<shard>.log 2>&1 &
#           After every shard is done: python3 robust_fits/compare_multistart.py
#
# No `set -e`: a form that fails is logged and the shard goes on with the next form.
set -uo pipefail

SHARD_INDEX="$1"                 # this node's shard, 0 .. NUMBER_OF_SHARDS - 1
NUMBER_OF_SHARDS="$2"            # how many nodes share the forms list

# ---- settings -------------------------------------------------------------------
TRACK_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # robust_fits
REPOSITORY_ROOT="$(cd "$TRACK_DIRECTORY/.." && pwd)"                      # the repository root
ANALYSIS_DIRECTORY="$REPOSITORY_ROOT/agentic_loop/analysis"
V4_OUTPUT="$ANALYSIS_DIRECTORY/out"                                          # the v4 run, read only
MULTISTART_OUTPUT="$ANALYSIS_DIRECTORY/out_multistart"
LOG_DIRECTORY="$ANALYSIS_DIRECTORY/logs_multistart"
RESULTS_ARCHIVE="$ANALYSIS_DIRECTORY/results_multistart_shard${SHARD_INDEX}.tar.gz"
FORMS_FILE="${FORMS_FILE:-$ANALYSIS_DIRECTORY/forms_v4.txt}"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"                         # needs numpy, scipy, sympy, h5py, yaml
SPARE_CORES=2                                                               # left for the shell
FOLD_PROCESSES="${FOLD_PROCESSES:-4}"                                       # PK_NPAR: the four folds in parallel
STEPS="gaussian,predictions"                                               # flat and log Z_cross are copied

# cores this process may use (sched_getaffinity respects a cluster's CPU binding; macOS has only cpu_count), and the
# worker processes of each form when FORMS_IN_PARALLEL forms run at once
AVAILABLE_CORES=$("$PYTHON_EXECUTABLE" -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())")
USABLE_CORES=$(( AVAILABLE_CORES - SPARE_CORES ))
FORMS_IN_PARALLEL="${FORMS_IN_PARALLEL:-4}"
export V4_WORKERS="${V4_WORKERS:-$(( USABLE_CORES / FORMS_IN_PARALLEL ))}"
[ "$V4_WORKERS" -lt 1 ] && V4_WORKERS=1
# exported so the analyse_one_form calls started by xargs below (new bash processes) see them
export PYTHON_EXECUTABLE STEPS V4_OUTPUT MULTISTART_OUTPUT LOG_DIRECTORY
export V4_ANALYSIS_OUTPUT="$MULTISTART_OUTPUT"                               # where analyse_form.py writes
export PK_NPAR="$FOLD_PROCESSES"                                             # engine: fold fits in parallel
# one BLAS thread per process: the parallelism comes from the processes, and forked pools can hang with threaded BLAS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=".:base_engine"                                            # repository root and the fold-fit engine

# ---- checks and this shard's keys --------------------------------------------------
cd "$REPOSITORY_ROOT"
mkdir -p "$MULTISTART_OUTPUT/per_box_flat" "$MULTISTART_OUTPUT/logz_cross" "$LOG_DIRECTORY"
[ -f "$FORMS_FILE" ] || { echo "missing $FORMS_FILE"; exit 1; }
[ -d "$V4_OUTPUT/per_box_flat" ] || { echo "missing $V4_OUTPUT/per_box_flat: the v4 outputs are needed"; exit 1; }
# drop comment lines, keep every NUMBER_OF_SHARDS-th line starting at line SHARD_INDEX (0-based), take the key column
SHARD_KEYS=$(grep -v '^#' "$FORMS_FILE" | awk -v shard="$SHARD_INDEX" -v shards="$NUMBER_OF_SHARDS" \
    '(NR - 1) % shards == shard {print $1}')
echo "node $(hostname), $AVAILABLE_CORES cores; multistart shard $SHARD_INDEX of $NUMBER_OF_SHARDS: $(echo $SHARD_KEYS | wc -w) forms"
echo "$FORMS_IN_PARALLEL forms at once x $V4_WORKERS workers; output $MULTISTART_OUTPUT; started $(date +%H:%M:%S)"
# stop at once if the Python environment lacks a package the engine needs
"$PYTHON_EXECUTABLE" -c "import numpy, scipy, sympy, h5py, yaml; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__)" || exit 1

# copy the unchanged v4 steps of one form, then rerun the steps that use the multistart fits; one log per form
#   analyse_one_form <key>
# A form without the two v4 json outputs is skipped; cp -n never overwrites a file copied before, so a rerun is safe.
# The per-box arrays of the flat ladder (per_box_flat/<key>.npz) are copied when present: analyse_form.py reads only
# the json (its flat bounds), and the arrays are not part of this release.
analyse_one_form() {
    local model_key="$1"
    local start_seconds=$SECONDS
    local copied_file
    for copied_file in "per_box_flat/${model_key}.json" "logz_cross/${model_key}.json"; do
        if [ ! -f "$V4_OUTPUT/$copied_file" ]; then
            echo "$model_key: SKIPPED, no v4 output $copied_file"
            return
        fi
        cp -n "$V4_OUTPUT/$copied_file" "$MULTISTART_OUTPUT/$copied_file"
    done
    if [ -f "$V4_OUTPUT/per_box_flat/${model_key}.npz" ]; then
        cp -n "$V4_OUTPUT/per_box_flat/${model_key}.npz" "$MULTISTART_OUTPUT/per_box_flat/${model_key}.npz"
    fi
    if "$PYTHON_EXECUTABLE" robust_fits/analyse_form_robust.py "$model_key" --steps "$STEPS" \
            >> "$LOG_DIRECTORY/${model_key}.log" 2>&1; then
        echo "$model_key: done in $(( SECONDS - start_seconds )) s"
    else
        echo "$model_key: FAILED after $(( SECONDS - start_seconds )) s, see $LOG_DIRECTORY/${model_key}.log"
    fi
}
export -f analyse_one_form                                                   # visible to the bash started by xargs

# ---- run: one key per line, FORMS_IN_PARALLEL forms at once, each in its own bash ---------------------
echo $SHARD_KEYS | tr ' ' '\n' | xargs -P "$FORMS_IN_PARALLEL" -n 1 bash -c 'analyse_one_form "$0"'
echo "== multistart shard $SHARD_INDEX finished $(date +%H:%M:%S)"

# ---- pack the outputs and logs of this shard into one archive to copy back ---------------------------
tar czf "$RESULTS_ARCHIVE" -C "$ANALYSIS_DIRECTORY" out_multistart logs_multistart \
    $(cd "$ANALYSIS_DIRECTORY" && ls run_multistart_shard*.log 2>/dev/null)
echo "multistart shard $SHARD_INDEX done; download $RESULTS_ARCHIVE"
