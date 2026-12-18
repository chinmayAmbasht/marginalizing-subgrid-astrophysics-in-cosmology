#!/usr/bin/env bash
#
# run_analysis_node.sh
#
# Purpose : one compute node: the post-loop analysis of one shard of
#           analysis/forms_v4.txt. Shard s of n holds the lines s, s + n, s + 2n, ... (most expensive first).
#           FORMS_IN_PARALLEL forms at once, each analyse_form.py with V4_WORKERS processes (every step for that form:
#           Gaussian per-box ladder, log Z_cross, flat per-box ladder, predictions). After the shard it packs
#           analysis/out and analysis/logs into analysis/results_shard<s>.tar.gz; rerunning skips done steps and
#           repacks.
#           Optional env overrides: FORMS_IN_PARALLEL (default 4), V4_WORKERS (default usable cores / FORMS_IN_PARALLEL),
#           PK_NPAR (default 4), V4_FORMS_FILE (default analysis/forms_v4.txt), V4_ANALYSIS_OUTPUT (default
#           analysis/out), V4_LOG_DIR (default analysis/logs), V4_RESULTS_ARCHIVE (default
#           analysis/results_shard<s>.tar.gz); V4_CACHE_ROOT and V4_TEST_BOXES_PER_SUITE are passed on to
#           analyse_form.py.
# Inputs  : analysis/forms_v4.txt (written by make_forms_list.py), shard index and number of shards as arguments
# Outputs : analysis/out/ (written by analyse_form.py), analysis/logs/<key>.log (one log per form),
#           analysis/results_shard<s>.tar.gz
# Usage   : cd <repository root>
#           export PYTHON_EXECUTABLE=<python of an environment with numpy, scipy, sympy, h5py and pyyaml>
#           nohup bash agentic_loop/analysis/run_analysis_node.sh <shard> <number of shards> \
#               > agentic_loop/analysis/run_shard<shard>.log 2>&1 &
#           The shipped analysis/out/ holds every output, so with the default folders each form only refits its folds
#           and skips every step. A reduced test (one form on one core, every step after the fold fits on 20 boxes
#           per suite, 10-20 minutes; see the header of analyse_form.py):
#               echo S1 > cache/forms_test.txt
#               V4_FORMS_FILE=cache/forms_test.txt V4_ANALYSIS_OUTPUT=cache/test_analysis V4_LOG_DIR=cache/test_logs \
#               V4_RESULTS_ARCHIVE=cache/results_test.tar.gz V4_CACHE_ROOT=cache/test_cache FORMS_IN_PARALLEL=1 \
#               V4_WORKERS=1 PK_NPAR=1 V4_TEST_BOXES_PER_SUITE=20 bash agentic_loop/analysis/run_analysis_node.sh 0 1
#
# No `set -e`: a failing form must not stop the shard; each form's exit status is reported by analyse_one_form.
set -uo pipefail

SHARD_INDEX="$1"                                                            # 0 .. NUMBER_OF_SHARDS - 1
NUMBER_OF_SHARDS="$2"                                                       # nodes the forms are split over

# ---- settings -------------------------------------------------------------------
ANALYSIS_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"         # agentic_loop/analysis
REPOSITORY_ROOT="$(cd "$ANALYSIS_DIRECTORY/../.." && pwd)"               # the repository root
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"
SPARE_CORES=2                                                               # left for the shell
FOLD_PROCESSES="${PK_NPAR:-4}"                                              # PK_NPAR: the four folds in parallel

# cores this process may use (scheduler affinity where it exists; nproc may honour OMP_NUM_THREADS=1)
AVAILABLE_CORES=$("$PYTHON_EXECUTABLE" -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())")
USABLE_CORES=$(( AVAILABLE_CORES - SPARE_CORES ))
FORMS_IN_PARALLEL="${FORMS_IN_PARALLEL:-4}"
# per-box worker processes of each analyse_form.py (read by analyse_form.py); at least 1
export V4_WORKERS="${V4_WORKERS:-$(( USABLE_CORES / FORMS_IN_PARALLEL ))}"
[ "$V4_WORKERS" -lt 1 ] && V4_WORKERS=1
export PYTHON_EXECUTABLE                                                    # read by analyse_one_form in xargs
export PK_NPAR="$FOLD_PROCESSES"
# one linear-algebra thread per process: the worker processes already use every core
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=".:base_engine"                                           # relative to the repository root
FORMS_FILE="${V4_FORMS_FILE:-$ANALYSIS_DIRECTORY/forms_v4.txt}"
OUTPUT_DIRECTORY="${V4_ANALYSIS_OUTPUT:-$ANALYSIS_DIRECTORY/out}"           # read by analyse_form.py
LOG_DIRECTORY="${V4_LOG_DIR:-$ANALYSIS_DIRECTORY/logs}"
RESULTS_ARCHIVE="${V4_RESULTS_ARCHIVE:-$ANALYSIS_DIRECTORY/results_shard${SHARD_INDEX}.tar.gz}"

# ---- select this shard's forms and check the environment ----------------------------
cd "$REPOSITORY_ROOT"
mkdir -p "$OUTPUT_DIRECTORY" "$LOG_DIRECTORY"
# absolute paths, so that the folders stay right in the xargs subshells and in tar below
OUTPUT_DIRECTORY="$(cd "$OUTPUT_DIRECTORY" && pwd)"
LOG_DIRECTORY="$(cd "$LOG_DIRECTORY" && pwd)"
export V4_ANALYSIS_OUTPUT="$OUTPUT_DIRECTORY"
[ -f "$FORMS_FILE" ] || { echo "missing $FORMS_FILE: run analysis/make_forms_list.py first"; exit 1; }
# drop the "#" header lines, then keep every NUMBER_OF_SHARDS-th key starting at SHARD_INDEX (awk's NR counts from 1)
SHARD_KEYS=$(grep -v '^#' "$FORMS_FILE" | awk -v shard="$SHARD_INDEX" -v shards="$NUMBER_OF_SHARDS" \
    '(NR - 1) % shards == shard {print $1}')
echo "node $(hostname), $AVAILABLE_CORES cores; shard $SHARD_INDEX of $NUMBER_OF_SHARDS: $(echo $SHARD_KEYS | wc -w) forms"
echo "$FORMS_IN_PARALLEL forms at once x $V4_WORKERS workers; started $(date +%H:%M:%S)"
# stop at once if a required package is missing
"$PYTHON_EXECUTABLE" -c "import numpy, scipy, sympy, h5py, yaml; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__)" || exit 1

# analyse one form; one log per form; a failure is reported and the shard goes on
analyse_one_form() {
    local model_key="$1"
    local start_seconds=$SECONDS                                            # bash's seconds since the shell started
    if "$PYTHON_EXECUTABLE" agentic_loop/analysis/analyse_form.py "$model_key" \
            >> "$LOG_DIRECTORY/${model_key}.log" 2>&1; then
        echo "$model_key: done in $(( SECONDS - start_seconds )) s"
    else
        echo "$model_key: FAILED after $(( SECONDS - start_seconds )) s, see $LOG_DIRECTORY/${model_key}.log"
    fi
}
# make the function and the log folder visible to the `bash -c` subshells that xargs starts
export -f analyse_one_form
export LOG_DIRECTORY

# ---- run: FORMS_IN_PARALLEL forms at a time, one key per subshell (the key arrives as $0) ----
echo $SHARD_KEYS | tr ' ' '\n' | xargs -P "$FORMS_IN_PARALLEL" -n 1 bash -c 'analyse_one_form "$0"'
echo "== shard $SHARD_INDEX finished $(date +%H:%M:%S)"

# ---- pack the results, the per-form logs and any run_shard*.log files for download ---
# each -C names the folder of the entries that follow it (absolute paths, so the order of the -C options is free)
tar czf "$RESULTS_ARCHIVE" \
    -C "$(dirname "$OUTPUT_DIRECTORY")" "$(basename "$OUTPUT_DIRECTORY")" \
    -C "$(dirname "$LOG_DIRECTORY")" "$(basename "$LOG_DIRECTORY")" \
    -C "$ANALYSIS_DIRECTORY" $(cd "$ANALYSIS_DIRECTORY" && ls run_shard*.log 2>/dev/null)
echo "shard $SHARD_INDEX done; download $RESULTS_ARCHIVE"
