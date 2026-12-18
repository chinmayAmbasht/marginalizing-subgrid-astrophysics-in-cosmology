"""The PRX tables (Table I, Table II and the ablation table) with the converged per-box evidence and the losses of
the multistart MAP fits.

Where this file sits in the pipeline
------------------------------------
This is the last step of the table chain, and the one whose output the paper uses:

    make_prx_tables_v4.py            table code (rows, ladder, pool, ablation) on the single-start v4 run's records
      -> converged_evidence_numbers.py   the same table code on the converged per-box evidence
                                          (results/converged_evidence/per_box_gaussian/<key>.json)
        -> converged_tables.py           (this file) the same again, with the losses of the multistart MAP fits

converged_evidence_numbers.py builds the tables from the converged per-box scores but takes L_0, L_MAP and chi2_nu
from the single-start fits of the v4 run. This wrapper runs it unchanged, except that each form's losses at its
selected set come from the multistart MAP fits (results/multistart_fits/losses), whose per-box selections equal those
of the converged evidence for all 152 forms of forms_v4.txt. Forms without multistart fits (the 21 unconstrained PySR
forms rescored after the v4 run) keep their single-start losses; the report lists them.

How the substitution works: converged_evidence_numbers.py fetches the record of every form through its module-level
function converged_record(key). main() below replaces that function, inside the imported module, by a wrapper that
calls the original and then overwrites L_zero, L_map and chi2_nu with the multistart values. The table code itself is
not copied or edited.

Losses (as defined in make_prx_tables_v4.py): with r = Delta S the residual of a held-out box over the 16 k bins,
L_0 = r^T C_fit^-1 r at the fold-prior mean (zero-shot) and L_MAP = the same at the per-box MAP of the marginalized
coefficients R; each is averaged over the boxes of a suite and then over the four suites. chi2_nu = L_MAP / (16 - M),
M = |R|. All three are dimensionless.

Inputs
    paper_figures/tables/converged_evidence_numbers.py       imported as a module (and, through it,
                                                              make_prx_tables_v4.py)
    results/multistart_fits/losses/<key>__gaussian__<R>.json  multistart MAP losses at the selected set R
Outputs
    paper_figures/tables/converged_tables/{v4_main_rows,v4_ladder_rows,v4_ablation_table}.tex and
    converged_summary.json (reproduce.sh copies the .tex files to paper_outputs/Tables/)

Prints the report of converged_evidence_numbers.py, then the losses next to the v4 run's.
Run (from the repository root):  python paper_figures/tables/converged_tables.py
"""
import importlib.util
import json
from pathlib import Path

#####################################################################
# Settings
#####################################################################
THIS_DIR        = Path(__file__).resolve().parent                        # paper_figures/tables/
REPOSITORY_ROOT     = THIS_DIR.parents[1]                                    # the repository root
NUMBERS_SCRIPT  = THIS_DIR / "converged_evidence_numbers.py"             # the script this file wraps
MULTISTART_LOSSES  = REPOSITORY_ROOT / "results" / "multistart_fits" / "losses"   # <key>__gaussian__<R>.json
OUTPUT_DIR      = THIS_DIR / "converged_tables"                          # replaces the wrapped script's OUTPUT_DIR


def load_numbers_module():
    '''
    Import converged_evidence_numbers.py as a module (its main() does not run, since its
    __name__ is not "__main__"). Importing it also imports make_prx_tables_v4.py as its TABLES.

    Returns
    -------
    module          :   module
                         converged_evidence_numbers
    '''
    specification = importlib.util.spec_from_file_location("converged_evidence_numbers", NUMBERS_SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


#####################################################################
# Module-level state shared by the functions below
#####################################################################
NUMBERS                  = load_numbers_module()
V4_RECORD_FUNCTION = NUMBERS.converged_record   # the original record function, kept before main() replaces it
LOSS_SOURCES             = {}          # key -> "multistart" or "v4"
V4_LOSSES          = {}          # key -> (L_zero, L_map, chi2_nu) of the v4 run


def record_with_multistart_losses(key):
    '''
    The converged-evidence record of one form, with the multistart losses at its selected set
    when the multistart run has them. Also stores the v4 losses in V4_LOSSES and the source of
    the losses ("multistart" or "v4") in LOSS_SOURCES, for the report.

    Parameters
    ----------

    key             ::   str
                         T##, S#, VD, C_c##, U_c## or G###


    Returns
    -------
    record          :   dict
                         as converged_evidence_numbers.converged_record, with L_zero, L_map, chi2_nu
                         from the multistart run (dimensionless, mean over boxes then suites)
    '''
    # The record with the converged per-box evidence and the single-start v4 losses; keep the v4 losses for the report
    record = V4_RECORD_FUNCTION(key)
    V4_LOSSES[key] = (record["L_zero"], record["L_map"], record["chi2_nu"])

    # The multistart losses file of this form at its selected set R (file names use "none" for the empty set).
    # Without one (the 21 later-rescored unconstrained PySR forms) the v4 losses stay.
    set_name    = NUMBERS.TABLES.set_name(record["selected_R"])
    losses_file = MULTISTART_LOSSES / f"{key}__gaussian__{set_name}.json"
    if not losses_file.exists():
        LOSS_SOURCES[key] = "v4"
        return record

    # Overwrite the three losses with the multistart values; the evidence fields of the record are unchanged
    losses = json.loads(losses_file.read_text())
    record["L_zero"]  = losses["L_zero"]
    record["L_map"]   = losses["L_map"]
    record["chi2_nu"] = losses["chi2_nu"]
    LOSS_SOURCES[key] = "multistart"
    return record


def print_losses(keys):
    '''
    Print L_0, L_MAP and chi2_nu of the given forms, the multistart run next to the v4 run.
    Reads the rank of each form from converged_summary.json, so main() must have written it.
    The columns headed "(s2)" hold the v4 run's L_MAP and chi2_nu.

    Parameters
    ----------

    keys            ::   list
                         form keys (str)
    '''
    summary = json.loads((OUTPUT_DIR / "converged_summary.json").read_text())
    print(f"\n{'key':<7} {'rank':>4} {'R':<12} {'L_0':>8} {'L_MAP':>8} {'(s2)':>8} {'chi2_nu':>8} {'(s2)':>8}  source")
    for key in keys:
        record = NUMBERS_RECORDS[key]
        v4_zero, v4_map, v4_chi2 = V4_LOSSES[key]
        # forms outside the ranked loop and seed pool (e.g. VD) have no rank: printed as "-"
        rank = summary["rank_of_key"].get(key, "-")
        print(f"{key:<7} {rank:>4} {'+'.join(record['selected_R']) or '{}':<12} {record['L_zero']:8.3f} "
              f"{record['L_map']:8.3f} {v4_map:8.3f} {record['chi2_nu']:8.3f} {v4_chi2:8.3f}  "
              f"{LOSS_SOURCES[key]}")


NUMBERS_RECORDS = {}   # key -> the record (with the losses actually used) of every form the tables fetched


def main():
    '''
    Run converged_evidence_numbers.main() with the multistart losses and the new output folder, then print the losses.
    '''
    # Replace the record function and the output folder inside the imported module. Its functions look up
    # converged_record and OUTPUT_DIR as module globals at call time, so they now use the wrapper and this folder.
    def recording_function(key):
        '''
        The record of one form with the multistart losses (record_with_multistart_losses),
        also stored in NUMBERS_RECORDS for the report.

        Parameters
        ----------

        key             ::   str
                             form key


        Returns
        -------
        record          :   dict
                             record_with_multistart_losses(key)
        '''
        record = record_with_multistart_losses(key)
        NUMBERS_RECORDS[key] = record
        return record

    NUMBERS.converged_record = recording_function
    NUMBERS.OUTPUT_DIR     = OUTPUT_DIR
    NUMBERS.main()                                   # writes the tables and converged_summary.json, prints its report

    # Which forms kept the single-start v4 losses
    v4_only = sorted(key for key, source in LOSS_SOURCES.items() if source == "v4")
    print(f"\nlosses from the multistart run: {sum(1 for source in LOSS_SOURCES.values() if source == 'multistart')} forms; "
          f"from the v4 run: {v4_only}")

    # The forms that appear in the tables: the best trial of each structural family shown in Table I, the best seed,
    # the best halo-model SR equation and the best form of each ablation row; then rank 1 (T64) and van Daalen+20 (VD).
    # Each key is printed once, in this order.
    summary = json.loads((OUTPUT_DIR / "converged_summary.json").read_text())
    table_keys = [group[0] for group in summary["groups"]] + [summary["best_seed"], summary["best_constrained"]]
    table_keys += [row["best"] for row in summary["ablation_rows"]]
    unique_keys = []
    for key in table_keys + ["T64", "VD"]:
        if key in NUMBERS_RECORDS and key not in unique_keys:
            unique_keys.append(key)
    print_losses(unique_keys)


if __name__ == "__main__":
    main()
