"""The v4 post-loop analysis of one form with the converged evidence installed (converged_evidence.py: the multistart run's multistart MAP fits
and converged per-box evidence, the per-box grid fix, converged log Z_cross and per-integral records).

Where it sits in the pipeline
    agentic_loop/analysis/analyse_form.py is the post-loop analysis of one equation ("form"): it fits the four
    leave-one-suite-out folds (fold prior mu, Sigma from the three training suites) and then runs its steps (per-box
    ladder, log Z_cross ladder, flat prior, predictions). This wrapper runs that script with the functions of
    converged_evidence.py swapped in, so that every evidence integral is converged and recorded.
    It is started once per form and step by evidence_convergence/run_converged_node.sh; compare_converged.py reads
    its outputs and records afterwards.

How it works
    Runs agentic_loop/analysis/analyse_form.py unchanged: its module body (environment, engine import) is executed
    under another name, so its main() does not start; the replacement functions of converged_evidence.py are installed
    into the engine modules; then its main() runs. The output folder must be neither the v4 run's (analysis/out) nor
    the multistart run's (analysis/out_multistart). Two uses (run_converged_node.sh):
        --steps logz_cross   log Z_cross ladder, into analysis/out_converged_zcross
        --steps gaussian     Gaussian per-box ladder, into analysis/out_converged_perbox
    The records go to the folder named by CONVERGED_DIAGNOSTICS (set per form by run_converged_node.sh).

Inputs
    the form's submission (looked up by analyse_form.py from its key) and the processed CAMELS data in artifacts/data/
Outputs
    <V4_ANALYSIS_OUTPUT>/logz_cross/<key>.json or <V4_ANALYSIS_OUTPUT>/per_box_gaussian/<key>.json and .npz (written by
    analyse_form.py), and one JSON line per integral in <CONVERGED_DIAGNOSTICS>/records_<process id>.jsonl

Run (from the repository root):
    V4_ANALYSIS_OUTPUT=agentic_loop/analysis/out_converged_zcross \
    CONVERGED_DIAGNOSTICS=agentic_loop/analysis/out_converged_zcross/diagnostics/<key> \
        python evidence_convergence/analyse_form_converged.py <key> --steps logz_cross
"""
import os
import runpy
import sys
from pathlib import Path

#####################################################################
# Paths
#####################################################################
TRACK_DIR        = Path(__file__).resolve().parent                  # evidence_convergence/
REPOSITORY_ROOT      = TRACK_DIR.parent                                 # the repository root
MULTISTART_DIR      = REPOSITORY_ROOT / "robust_fits"                   # holds robust_fits.py (used by converged_evidence)
ANALYSIS_DIR     = REPOSITORY_ROOT / "agentic_loop" / "analysis"
ANALYSIS_SCRIPT  = ANALYSIS_DIR / "analyse_form.py"                 # the analysis that runs with the replacements
PROTECTED_OUTPUT = (ANALYSIS_DIR / "out", ANALYSIS_DIR / "out_multistart")       # never written by the converged-evidence run


def check_output_folder():
    '''
    Assert that the analysis writes to a converged-evidence folder, not the v4 run's or the multistart run's.

    The output folder is read from the environment variable V4_ANALYSIS_OUTPUT, which analyse_form.py also reads.
    When it is unset, analyse_form.py would write into the v4 folder analysis/out, so the check then fails too.
    '''
    # analyse_form.py falls back to analysis/out when V4_ANALYSIS_OUTPUT is unset: use the same fallback here
    output_root = Path(os.environ.get("V4_ANALYSIS_OUTPUT", str(PROTECTED_OUTPUT[0]))).resolve()

    # stop before anything is written if the output would overwrite a finished run
    for protected in PROTECTED_OUTPUT:
        assert output_root != protected.resolve(), f"set V4_ANALYSIS_OUTPUT: the converged-evidence run must not write into {protected}"


def main():
    '''
    Execute the analysis module body, install the converged-evidence replacements, then run its main().

    The command-line arguments are those of analyse_form.py, <key> [--steps <step>[,<step> ...]]; analyse_form.py
    reads them itself from sys.argv when its module body runs.
    '''
    model_key = sys.argv[1]                       # the form's key, e.g. T64 (rank 1)
    check_output_folder()

    # make robust_fits.py and converged_evidence.py importable (both live outside the analysis folder)
    sys.path.insert(0, str(MULTISTART_DIR))
    sys.path.insert(0, str(TRACK_DIR))

    # run the analysis script's module body only: with a run_name other than "__main__" its
    # `if __name__ == "__main__"` block is skipped, and its globals (v4_engine, main, ...) come back as a dict
    analysis = runpy.run_path(str(ANALYSIS_SCRIPT), run_name="analyse_form_converged")   # body only, no main()

    # swap the engine functions for the converged versions, then check that every swap took effect; this must happen
    # before main() forks its worker pools, so that the workers inherit the replaced functions
    import converged_evidence
    converged_evidence.install(analysis["v4_engine"])
    converged_evidence.check_installed(analysis["v4_engine"])
    diagnostics_folder = os.environ.get(converged_evidence.DIAGNOSTICS_VARIABLE, "(none)")
    print(f"{model_key}: converged evidence installed (the multistart run, grid fix, converged log Z_cross); records in "
          f"{diagnostics_folder}", flush=True)

    # now run the analysis itself (the steps named by --steps)
    analysis["main"]()


if __name__ == "__main__":
    main()
