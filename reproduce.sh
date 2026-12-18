#!/bin/bash
# Reproduce the paper's tables and figures from the stored results, or rescore an equation with the engine.
#
# Usage (from the repository root):
#   ./reproduce.sh build           once, after downloading CAMELS: build the processed data from the raw CAMELS files
#                                  in $CAMELS_RAW_DATA and restore the measured S(k) and halo observables of every box
#                                  into the figure inputs (see the README, section "CAMELS data")
#   ./reproduce.sh quick           tables and figures from the stored results (a few minutes; needs build)
#   ./reproduce.sh score <key>     rescore one equation, e.g. T64 (rank 1): about 30 min on 8 cores (needs build)
#   ./reproduce.sh paper           as quick, and also write the paper PDFs (500 dpi) to paper_outputs/Figures/
#
# The repository includes no CAMELS data: the figure inputs are tracked as <name>.model.npz (model curves, losses and
# coefficients only), and build writes the full <name>.npz next to each (git-ignored).
#
# Outputs: tables in paper_outputs/Tables/, figure PNGs next to each script (PDFs in paper_outputs/Figures/).
#
# Environment: CAMELS_RAW_DATA (for build) is the folder of the raw CAMELS data, by default camels_raw_data next to the
#   repository. Optional: REPRODUCE_KEEP_GOING=1 runs every step even after a failure and reports the count at the end.
#   For score: V4_WORKERS (per-box worker processes, default 8) and PK_NPAR (folds fitted in parallel, default 4);
#   on a small machine use V4_WORKERS=1 PK_NPAR=1. A cheap key for a first test: ./reproduce.sh score C_c02
#   (one coefficient, a few minutes with one worker).
# The figures use LaTeX labels, so a LaTeX installation is needed.

set -euo pipefail                              # stop at the first failed command, unset variable or failed pipe
REPOSITORY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # the folder of this script: the repository root
cd "$REPOSITORY_DIR"
# the scripts import the engine and the figure helpers as top-level modules from these folders
export PYTHONPATH=".:base_engine:base_engine/figs:cfit_engine/figs:ctol/figs"
export MPLBACKEND=Agg                          # matplotlib without a display: figures are only saved to files
MODE="${1:-quick}"                             # quick (default), paper, build or score

FAILED_STEPS=0                                 # failed steps, counted when REPRODUCE_KEEP_GOING=1
run_step() {
    # run_step <label> <python script> [arguments ...]: print the label and run the script; stop on a failure,
    # unless REPRODUCE_KEEP_GOING=1 (then count it and go on)
    local step_label="$1"
    shift
    echo "=== $step_label"
    if [ "${REPRODUCE_KEEP_GOING:-0}" = "1" ]; then
        python "$@" || { echo "FAILED: $step_label"; FAILED_STEPS=$((FAILED_STEPS + 1)); }
    else
        python "$@"
    fi
}

paper_pdf_option() {
    # paper_pdf_option <pdf name>: the --paper option in paper mode, nothing otherwise
    if [ "$MODE" = "paper" ]; then
        echo "--paper paper_outputs/Figures/$1"
    fi
}

copy_converged_tables() {
    # copy_converged_tables: put the main, ladder and ablation tables written with the converged per-box evidence and
    # the multistart losses in place of the single-run ones (the pool table is unchanged); a missing table counts as a
    # failed step
    local converged_table_dir="paper_figures/tables/converged_tables"
    local table_name
    for table_name in v4_main_rows.tex v4_ladder_rows.tex v4_ablation_table.tex; do
        if [ -f "$converged_table_dir/$table_name" ]; then
            cp "$converged_table_dir/$table_name" "paper_outputs/Tables/$table_name"
        else
            echo "FAILED: missing $converged_table_dir/$table_name"
            FAILED_STEPS=$((FAILED_STEPS + 1))
        fi
    done
}

case "$MODE" in
    # ---- processed CAMELS data and full figure inputs, from the raw CAMELS files in $CAMELS_RAW_DATA ---------------
    build)
        run_step "Processed data: S(k) of every box (artifacts/data/pk_suppression_z000_allk.h5)" -m core.data.build_suppression
        run_step "Processed data: halo observables of the CV boxes (artifacts/data/observables_z000.h5)" -m core.data.observables
        run_step "Processed data: halo observables of the LH boxes (artifacts/data/observables_zfb.h5)" -m core.data.observables_zfb
        run_step "Processed data: P_hydro and P_DMO of every box (pspace/data/pk_z000_16bins.h5)" -m pspace.pk_data
        run_step "Figure inputs: restore the measured S(k) and halo observables of every box" -m core.data.stage_truth
        ;;
    # ---- tables and figures from the stored results ------------------------------------------------------------
    quick|paper)
        # stop with a message on how to build the CAMELS-derived inputs if ./reproduce.sh build has not been run
        python -m core.data.camels_inputs || exit 1
        run_step "Pool table (and single-run Tables I-III)" paper_figures/tables/make_prx_tables_v4.py
        run_step "Tables I-III and the ablation table: converged evidence, multistart losses" paper_figures/tables/converged_tables.py
        copy_converged_tables
        run_step "Fig. 1a: suppression of the CAMELS suites" ctol/figs/fig_pk_suppression_obs.py
        run_step "Money plot (held-out SIMBA, with unconstrained SR)" paper_figures/money_plot/fig_money_plot_v4_unconstrained.py $(paper_pdf_option money_plot_v4.pdf)
        run_step "Held-out losses heatmap" paper_figures/heatmap/fig_heldout_losses_heatmap_v4.py $(paper_pdf_option heldout_losses_heatmap_v4.pdf)
        run_step "Median held-out box" paper_figures/heldout_median/fig_heldout_median_delta_s.py $(paper_pdf_option heldout_median_v4.pdf)
        run_step "Toy model, term by term" paper_figures/toy_model/fig_loop_matched_terms.py --toy-v2-no-condensation --all-free --suite Swift-EAGLE --horizontal $(paper_pdf_option toy_model_terms_v4.pdf)
        run_step "Held-out fits (appendix; multistart MAP fits)" paper_figures/heldout_fits/fig_heldout_fits_v4.py $(paper_pdf_option heldout_fits_v4.pdf)
        run_step "Covariances (appendix)" paper_figures/covariances/fig_covariances_vbcemu.py $(paper_pdf_option covariances_vbcemu.pdf)
        run_step "van Daalen+20 and BCemu comparison (appendix)" paper_figures/bcemu_comparison/compare_literature.py $(paper_pdf_option heldout_fits_literature_v4.pdf)
        run_step "Gaussian and flat prior fits (appendix; multistart MAP fits)" paper_figures/prior_comparison/fig_prior_fits_v4.py $(paper_pdf_option prior_fits_v4.pdf)
        ;;
    # ---- rescore one equation with the engine (fold fits, per-box evidence ladder) under both priors ------------
    score)
        EQUATION_KEY="${2:?give an equation key, e.g. T64}"   # keys: T## trials, S# seeds, G###, C_c##, U_c##, VD
        # stop with a message on how to build the CAMELS-derived inputs if ./reproduce.sh build has not been run
        python -m core.data.camels_inputs || exit 1
        export V4_ANALYSIS_OUTPUT="$REPOSITORY_DIR/rescored/out"    # outputs, kept apart from the stored results
        export V4_CACHE_ROOT="$REPOSITORY_DIR/rescored/cache"       # engine cache of the fold fits
        run_step "Rescore $EQUATION_KEY (Gaussian and flat priors)" agentic_loop/analysis/analyse_form.py "$EQUATION_KEY" --steps gaussian,flat
        echo "Compare rescored/out/per_box_gaussian/$EQUATION_KEY.json with agentic_loop/analysis/out/per_box_gaussian/$EQUATION_KEY.json"
        ;;
    *)
        echo "unknown mode: $MODE (build, quick, paper or score <key>)"
        exit 1
        ;;
esac

# with REPRODUCE_KEEP_GOING=1 the failures were only counted: report them and exit with an error
if [ "$FAILED_STEPS" -gt 0 ]; then
    echo "$FAILED_STEPS step(s) failed"
    exit 1
fi
