"""The v4 post-loop analysis of one form with the multistart fits installed (robust_fits.py: multistart MAP fits, converged
per-box evidence).

Where it sits in the pipeline
    agentic_loop/analysis/analyse_form.py is the post-loop analysis of one equation ("form"): it fits the four
    leave-one-suite-out folds and runs the per-box ladder, the log Z_cross ladder, the flat-prior ladder and the
    held-out predictions. This wrapper runs it with the three replacement functions of robust_fits.py (multistart
    Gaussian MAP, multistart flat MAP, converged per-box evidence). It is started once per form by
    robust_fits/run_robust_node.sh; compare_multistart.py and fig_lmap_multistart.py read its outputs, and the paper's
    losses come from them (results/multistart_fits/).

How it works
    Runs agentic_loop/analysis/analyse_form.py unchanged: its module body (environment, engine import) is executed
    under another name, so its main() does not start; the replacement functions are installed; then its main() runs.
    The output folder must differ from the v4 one (V4_ANALYSIS_OUTPUT, set by run_robust_node.sh), and it must already
    hold the v4 flat and log Z_cross outputs of the form (copied by run_robust_node.sh): neither step uses a replaced
    function, so both are skipped and the predictions read the v4 flat bounds.

Inputs
    <V4_ANALYSIS_OUTPUT>/per_box_flat/<key>.json and <V4_ANALYSIS_OUTPUT>/logz_cross/<key>.json (copied v4 outputs)
Outputs
    written by analyse_form.py under <V4_ANALYSIS_OUTPUT>: per_box_gaussian/<key>.json and .npz, losses/, box_losses/,
    heldout_fits/, money_plot_bands/, predictions/

Run (from the repository root):
    V4_ANALYSIS_OUTPUT=agentic_loop/analysis/out_multistart \
        python robust_fits/analyse_form_robust.py <key> --steps gaussian,predictions
"""
import os
import runpy
import sys
from pathlib import Path

#####################################################################
# Paths
#####################################################################
TRACK_DIR        = Path(__file__).resolve().parent                     # robust_fits/
REPOSITORY_ROOT      = TRACK_DIR.parent                                    # the repository root
ANALYSIS_SCRIPT  = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "analyse_form.py"
V4_OUTPUT        = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "out"   # the v4 run's outputs, never written here
COPIED_STEPS     = ("per_box_flat", "logz_cross")          # v4 outputs the multistart run reuses


def check_output_folder(model_key):
    '''
    Assert that the analysis writes to its own folder and that the copied v4 steps are there.

    analyse_form.py skips a step whose output file exists, so the copied flat and log Z_cross outputs make it skip
    those two steps (their results do not depend on the replaced functions).

    Parameters
    ----------

    model_key       ::   str
                         the form's key
    '''
    # the same fallback as analyse_form.py: an unset V4_ANALYSIS_OUTPUT means the v4 folder, which is refused
    output_root = Path(os.environ.get("V4_ANALYSIS_OUTPUT", str(V4_OUTPUT))).resolve()
    assert output_root != V4_OUTPUT.resolve(), "set V4_ANALYSIS_OUTPUT: the multistart run must not write into the v4 outputs"

    # the copied v4 steps must be in place before the run starts
    for folder in COPIED_STEPS:
        copied = output_root / folder / f"{model_key}.json"
        assert copied.exists(), f"missing {copied}: copy the v4 {folder} output first (run_robust_node.sh does)"


def main():
    '''
    Execute the analysis module body, install the multistart replacements, then run its main().

    The command-line arguments are those of analyse_form.py, <key> [--steps <step>[,<step> ...]].
    '''
    model_key = sys.argv[1]                       # the form's key, e.g. T64 (rank 1)
    check_output_folder(model_key)
    sys.path.insert(0, str(TRACK_DIR))            # makes robust_fits.py importable

    # run the analysis script's module body only (its `if __name__ == "__main__"` block is skipped); its globals,
    # among them the imported v4_engine module and main(), come back as a dict
    analysis = runpy.run_path(str(ANALYSIS_SCRIPT), run_name="analyse_form_multistart")   # body only, no main()

    # replace the engine functions before main() forks its worker pools, so that the workers inherit them
    import robust_fits
    robust_fits.install(analysis["v4_engine"])
    robust_fits.check_installed(analysis["v4_engine"])
    print(f"{model_key}: multistart fits installed (multistart MAP, converged per-box evidence)", flush=True)

    # now run the analysis steps named by --steps
    analysis["main"]()


if __name__ == "__main__":
    main()
