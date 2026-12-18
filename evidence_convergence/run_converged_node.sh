#!/usr/bin/env bash
#
# run_converged_node.sh
#
# Purpose : converged-evidence run on one node of a computing cluster. Shard s of n holds the lines s, s + n,
#           s + 2n, ... of each forms list (comment lines skipped).
#           Every form runs evidence_convergence/analyse_form_converged.py, which runs the post-loop analysis
#           agentic_loop/analysis/analyse_form.py with the converged evidence of converged_evidence.py installed.
#           Part 1: the converged log Z_cross ladder (step logz_cross) of the shard's forms of analysis/forms_v4.txt,
#                   into analysis/out_converged_zcross (ZCROSS_IN_PARALLEL forms at once, PK_NPAR fold processes each).
#           Part 2: the Gaussian per-box ladder (step gaussian) with the grid fix of the shard's forms of
#                   robust_fits/forms_priority.txt, into analysis/out_converged_perbox (FORMS_IN_PARALLEL forms
#                   at once, V4_WORKERS processes each).
#           Every integral writes a record to <output>/diagnostics/<key>/ (CONVERGED_DIAGNOSTICS); a form whose
#           output is missing has its records cleared before it runs, so a rerun never doubles them. The v4 run's
#           analysis/out and the multistart run's analysis/out_multistart are only read. After both parts it packs the outputs and
#           logs into analysis/results_converged_shard<s>.tar.gz; rerunning skips done forms and repacks.
#           Optional env overrides: SKIP_ZCROSS=1, SKIP_PERBOX=1, ZCROSS_IN_PARALLEL (default usable cores / 5),
#           FORMS_IN_PARALLEL (default 4), V4_WORKERS (default usable cores / FORMS_IN_PARALLEL),
#           FOLD_PROCESSES (default 4: PK_NPAR, the folds fitted in parallel), ZCROSS_FORMS_FILE and PERBOX_FORMS_FILE
#           (the two forms lists, defaults below; a short list gives a quick test run).
#           A quick test of one cheap form on one machine (C_c02, one coefficient, a few minutes):
#               printf 'C_c02\n' > /tmp/one_form.txt
#               ZCROSS_FORMS_FILE=/tmp/one_form.txt PERBOX_FORMS_FILE=/tmp/one_form.txt FOLD_PROCESSES=1 \
#               ZCROSS_IN_PARALLEL=1 FORMS_IN_PARALLEL=1 V4_WORKERS=1 bash evidence_convergence/run_converged_node.sh 0 1
# Usage   : cd <repository root>
#           export PYTHON_EXECUTABLE=$WORK/envs/perbox/bin/python
#           nohup bash evidence_convergence/run_converged_node.sh <shard> <number of shards> \
#               > agentic_loop/analysis/run_converged_shard<shard>.log 2>&1 &
#           After every shard is done: python3 evidence_convergence/compare_converged.py
#
# No `set -e`: a form that fails is logged and the shard goes on with the next form.
set -uo pipefail

SHARD_INDEX="$1"                 # this node's shard, 0 .. NUMBER_OF_SHARDS - 1
NUMBER_OF_SHARDS="$2"            # how many nodes share the forms lists

# ---- settings -------------------------------------------------------------------
TRACK_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # evidence_convergence
REPOSITORY_ROOT="$(cd "$TRACK_DIRECTORY/.." && pwd)"                      # the repository root
ANALYSIS_DIRECTORY="$REPOSITORY_ROOT/agentic_loop/analysis"
ZCROSS_OUTPUT="$ANALYSIS_DIRECTORY/out_converged_zcross"
PERBOX_OUTPUT="$ANALYSIS_DIRECTORY/out_converged_perbox"
LOG_DIRECTORY="$ANALYSIS_DIRECTORY/logs_converged"
RESULTS_ARCHIVE="$ANALYSIS_DIRECTORY/results_converged_shard${SHARD_INDEX}.tar.gz"
ZCROSS_FORMS_FILE="${ZCROSS_FORMS_FILE:-$ANALYSIS_DIRECTORY/forms_v4.txt}"                          # all 152 forms
PERBOX_FORMS_FILE="${PERBOX_FORMS_FILE:-$REPOSITORY_ROOT/robust_fits/forms_priority.txt}"  # the 31 multistart priority forms
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"                         # needs numpy, scipy, sympy, h5py, yaml
SPARE_CORES=2                                                               # left for the shell
FOLD_PROCESSES="${FOLD_PROCESSES:-4}"                                       # PK_NPAR: the four folds in parallel
PROCESSES_PER_ZCROSS_FORM=$(( FOLD_PROCESSES + 1 ))                         # the form's process and its fold workers

# cores this process may use (sched_getaffinity respects a cluster's CPU binding; macOS has only cpu_count), and the
# split of the usable cores between forms run at once and the processes of each form
AVAILABLE_CORES=$("$PYTHON_EXECUTABLE" -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())")
USABLE_CORES=$(( AVAILABLE_CORES - SPARE_CORES ))
ZCROSS_IN_PARALLEL="${ZCROSS_IN_PARALLEL:-$(( USABLE_CORES / PROCESSES_PER_ZCROSS_FORM ))}"
FORMS_IN_PARALLEL="${FORMS_IN_PARALLEL:-4}"
PERBOX_WORKERS="${V4_WORKERS:-$(( USABLE_CORES / FORMS_IN_PARALLEL ))}"
[ "$ZCROSS_IN_PARALLEL" -lt 1 ] && ZCROSS_IN_PARALLEL=1
[ "$PERBOX_WORKERS" -lt 1 ] && PERBOX_WORKERS=1
# exported so the analyse_one_form calls started by xargs below (new bash processes) see them
export PYTHON_EXECUTABLE LOG_DIRECTORY PERBOX_WORKERS
export PK_NPAR="$FOLD_PROCESSES"                                             # engine: fold fits in parallel
# one BLAS thread per process: the parallelism comes from the processes, and forked pools can hang with threaded BLAS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=".:base_engine"                                            # repository root and the fold-fit engine

# ---- checks ---------------------------------------------------------------------
cd "$REPOSITORY_ROOT"
mkdir -p "$ZCROSS_OUTPUT" "$PERBOX_OUTPUT" "$LOG_DIRECTORY"
for FORMS_FILE in "$ZCROSS_FORMS_FILE" "$PERBOX_FORMS_FILE"; do
    [ -f "$FORMS_FILE" ] || { echo "missing $FORMS_FILE"; exit 1; }
done
# shard_keys <forms file>: drop comment lines, keep every NUMBER_OF_SHARDS-th line starting at line SHARD_INDEX
# (0-based), print the first column (the form's key)
shard_keys() {                                                               # the shard's keys of one forms list
    grep -v '^#' "$1" | awk -v shard="$SHARD_INDEX" -v shards="$NUMBER_OF_SHARDS" \
        '(NR - 1) % shards == shard {print $1}'
}
ZCROSS_KEYS=$(shard_keys "$ZCROSS_FORMS_FILE")
PERBOX_KEYS=$(shard_keys "$PERBOX_FORMS_FILE")
echo "node $(hostname), $AVAILABLE_CORES cores; converged-evidence shard $SHARD_INDEX of $NUMBER_OF_SHARDS:" \
     "$(echo $ZCROSS_KEYS | wc -w) log Z_cross forms, $(echo $PERBOX_KEYS | wc -w) per-box forms; started $(date +%H:%M:%S)"
# stop at once if the Python environment lacks a package the engine needs
"$PYTHON_EXECUTABLE" -c "import numpy, scipy, sympy, h5py, yaml; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__)" || exit 1

# run one step of one form into one output folder; one log per form and step
#   analyse_one_form <key> <step: logz_cross or gaussian> <output folder> <worker processes>
# A form whose output JSON exists is skipped, so a rerun only does what is missing.
analyse_one_form() {
    local model_key="$1"
    local step="$2"
    local output_root="$3"
    local workers="$4"
    local step_folder="per_box_gaussian"
    [ "$step" = "logz_cross" ] && step_folder="logz_cross"
    local start_seconds=$SECONDS
    local diagnostics_folder="$output_root/diagnostics/$model_key"
    if [ -f "$output_root/$step_folder/${model_key}.json" ]; then
        echo "$model_key $step: already done"
        return
    fi
    rm -rf "$diagnostics_folder"                                              # records of an unfinished run
    if V4_ANALYSIS_OUTPUT="$output_root" CONVERGED_DIAGNOSTICS="$diagnostics_folder" V4_WORKERS="$workers" \
            "$PYTHON_EXECUTABLE" evidence_convergence/analyse_form_converged.py "$model_key" --steps "$step" \
            >> "$LOG_DIRECTORY/${model_key}__${step}.log" 2>&1; then
        echo "$model_key $step: done in $(( SECONDS - start_seconds )) s"
    else
        echo "$model_key $step: FAILED after $(( SECONDS - start_seconds )) s, see $LOG_DIRECTORY/${model_key}__${step}.log"
    fi
}
export -f analyse_one_form                                                   # visible to the bash started by xargs

# ---- part 1: converged log Z_cross of every form ------------------------------------------
if [ "${SKIP_ZCROSS:-0}" != "1" ]; then
    echo "== part 1: log Z_cross, $ZCROSS_IN_PARALLEL forms at once x $PK_NPAR fold processes"
    # one key per line; xargs runs ZCROSS_IN_PARALLEL forms at once, each in its own bash, with 1 per-box worker
    # (log Z_cross has no per-box step; its parallelism is the PK_NPAR fold processes)
    echo $ZCROSS_KEYS | tr ' ' '\n' | xargs -P "$ZCROSS_IN_PARALLEL" -n 1 \
        bash -c 'analyse_one_form "$0" logz_cross "'"$ZCROSS_OUTPUT"'" 1'
    echo "== part 1 finished $(date +%H:%M:%S)"
fi

# ---- part 2: Gaussian per-box ladder of the priority forms, with the grid fix ---------------------
if [ "${SKIP_PERBOX:-0}" != "1" ]; then
    echo "== part 2: per-box ladder, $FORMS_IN_PARALLEL forms at once x $PERBOX_WORKERS workers"
    # FORMS_IN_PARALLEL forms at once, each with PERBOX_WORKERS processes for the per-box integrals
    echo $PERBOX_KEYS | tr ' ' '\n' | xargs -P "$FORMS_IN_PARALLEL" -n 1 \
        bash -c 'analyse_one_form "$0" gaussian "'"$PERBOX_OUTPUT"'" "$PERBOX_WORKERS"'
    echo "== part 2 finished $(date +%H:%M:%S)"
fi

# ---- pack the outputs, records and logs of this shard into one archive to copy back ------------------
tar czf "$RESULTS_ARCHIVE" -C "$ANALYSIS_DIRECTORY" out_converged_zcross out_converged_perbox logs_converged \
    $(cd "$ANALYSIS_DIRECTORY" && ls run_converged_shard*.log 2>/dev/null)
echo "converged-evidence shard $SHARD_INDEX done; download $RESULTS_ARCHIVE"
