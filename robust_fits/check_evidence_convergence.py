"""
Convergence of the per-box evidence log Z_b(R) of one form after the grid fix (converged_evidence.fixed_window_integral,
installed over robust_fits.converged_window_integral: a long window starts coarser so that its step is always halved at
least MINIMUM_HALVINGS times).

Reads the per-box diagnostics (one JSON line per box and set R, with the fields kind, R, suite, logZ, route, converged,
conv_delta) from the files records_<pid>.jsonl that converged_evidence.write_record writes (only the records of kind
"box" are used), and the per-box Gaussian ladders before and after the fix.
Prints, per set R, the boxes on each route, the boxes whose
trapezoid rule did not converge to GRID_TOLERANCE, the boxes never halved, and the change of the summed log Z_b.
Draws one figure: (a) the change of log Z_b per box for the selected set, unconverged boxes marked; (b) the last
change of the dense-grid estimates of every two-parameter set against the tolerance.

Input:  <diagnostics folder>/records_<pid>.jsonl   (CONVERGED_DIAGNOSTICS of analyse_form_converged.py)
        <new output>/per_box_gaussian/<key>.npz, .json   (after the fix)
        <old output>/per_box_gaussian/<key>.npz, .json   (the multistart run before the fix)
Output: robust_fits/figs/evidence_convergence_<key>.png

Per-box arrays (.npz) hold one array of log Z_b (nats) per set and suite, key "<R joined by +>__<suite>", boxes in
the same order in both runs; a record is matched to its box by (R, suite, log Z), so log Z must agree exactly.

Run (from the repository root), after the converged-evidence per-box run (new output, with its diagnostics folder)
and the multistart run (old output) of the same form, for example
    python robust_fits/check_evidence_convergence.py \
        agentic_loop/analysis/out_converged_perbox/diagnostics/<key> \
        agentic_loop/analysis/out_converged_perbox agentic_loop/analysis/out_multistart <key>
In general:
    python robust_fits/check_evidence_convergence.py <diagnostics folder> <new output> <old output> [key]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

#####################################################################
# Settings
#####################################################################
DIAGNOSTICS_DIR  = Path(sys.argv[1])                                # the per-box records of the new run
NEW_OUTPUT       = Path(sys.argv[2])                                # analysis output folder after the fix
OLD_OUTPUT       = Path(sys.argv[3])                                # analysis output folder before the fix
MODEL_KEY        = sys.argv[4] if len(sys.argv) > 4 else "T64"      # T64 is the rank 1 equation
FIGURE_DIR       = Path(__file__).resolve().parent / "figs"
SUITES           = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
SUITE_COLORS     = {"IllustrisTNG": "#648fff", "SIMBA": "#eb6834", "Astrid": "#785ef0",
                    "Swift-EAGLE": "#ffb000"}                       # PRX Fig. 1 (IBM, SIMBA orange)
GRID_TOLERANCE   = 1e-3                                             # nats, as robust_fits.GRID_TOLERANCE
REVIEW_DPI       = 200                                             # resolution of the PNG


def read_diagnostics():
    '''
    All per-box records of the diagnostics folder, keyed by (set R, suite, log Z) so that each matches one box of
    the stored per-box arrays. A box evaluated twice (same R, same log Z) keeps one record.

    Returns
    -------
    records         :   dict
                         (R, suite, logZ) -> record dict (route, converged, conv_delta, grid_points, ...)
    '''
    # one file per worker process; a later record with the same key replaces an earlier one; records of other kinds
    # (the log Z_cross integrals, kind "zcross") are skipped
    records = {}
    for diagnostics_file in sorted(DIAGNOSTICS_DIR.glob("records_*.jsonl")):
        for line in diagnostics_file.read_text().splitlines():
            record = json.loads(line)
            if record["kind"] != "box":
                continue
            records[(record["R"], record["suite"], record["logZ"])] = record
    return records


def box_records(records, per_box_arrays, set_name):
    '''
    The diagnostics record of every box of one set, in the order of the stored per-box arrays.

    Parameters
    ----------

    records             ::   dict
                             output of read_diagnostics

    per_box_arrays      ::   numpy.lib.npyio.NpzFile
                             the new per-box log Z_b arrays, keys "<R>__<suite>"

    set_name            ::   str
                             R joined by "+", e.g. "k1+E"


    Returns
    -------
    matched             :   dict
                             suite -> list of record dicts (None where no record matched)
    '''
    # look each stored log Z_b up by (R, suite, log Z); a box whose value has no record gives None
    matched = {}
    for suite in SUITES:
        log_evidences  = per_box_arrays[f"{set_name}__{suite}"]
        matched[suite] = [records.get((set_name, suite, float(log_z))) for log_z in log_evidences]
    return matched


def print_set_table(records, new_arrays, old_arrays, set_names):
    '''
    Print, per set R, the boxes on each route, the unconverged and never-halved boxes, the largest last change, and
    the change of the summed log Z_b from the old to the new run.

    Parameters
    ----------

    records             ::   dict
                             output of read_diagnostics

    new_arrays          ::   numpy.lib.npyio.NpzFile
                             per-box log Z_b after the fix

    old_arrays          ::   numpy.lib.npyio.NpzFile
                             per-box log Z_b before the fix

    set_names           ::   list
                             R names to report
    '''
    header = (f"{'R':<7} {'boxes':>6} {'grid':>6} {'unmatched':>9} {'not conv':>8} {'never halved':>12} "
              f"{'max delta':>10} {'sum dlogZ':>10} {'max |dlogZ|':>11}")
    print(header)
    for set_name in set_names:
        # the records of every box of this set, all suites together; None where no record matched
        matched = box_records(records, new_arrays, set_name)
        all_records = [record for suite in SUITES for record in matched[suite]]
        found       = [record for record in all_records if record is not None]

        # counts over the boxes: on the grid route, not converged to GRID_TOLERANCE, never halved (conv_delta None)
        number_boxes      = len(all_records)
        number_unmatched  = number_boxes - len(found)
        number_grid       = sum(record["route"] == "dense_grid" for record in found)
        number_unconverged = sum(not record["converged"] for record in found)
        number_never      = sum(record["conv_delta"] is None for record in found)
        finite_deltas     = [record["conv_delta"] for record in found if record["conv_delta"] is not None]
        largest_delta     = max(finite_deltas) if finite_deltas else 0.0

        # change of log Z_b per box from the old to the new run (nats), all suites
        delta_log_z = np.concatenate([new_arrays[f"{set_name}__{suite}"] - old_arrays[f"{set_name}__{suite}"]
                                      for suite in SUITES])
        print(f"{set_name:<7} {number_boxes:>6} {number_grid:>6} {number_unmatched:>9} {number_unconverged:>8} "
              f"{number_never:>12} {largest_delta:>10.2e} {np.sum(delta_log_z):>10.3f} "
              f"{np.max(np.abs(delta_log_z)):>11.3f}")


def draw_figure(records, new_arrays, old_arrays, selected_name, pair_names):
    '''
    (a) change of log Z_b per box for the selected set, unconverged boxes circled; (b) last change of the dense-grid
    estimates of every two-parameter set, against GRID_TOLERANCE.

    Parameters
    ----------

    records             ::   dict
                             output of read_diagnostics

    new_arrays          ::   numpy.lib.npyio.NpzFile
                             per-box log Z_b after the fix

    old_arrays          ::   numpy.lib.npyio.NpzFile
                             per-box log Z_b before the fix

    selected_name       ::   str
                             the selected R, e.g. "k1+E"

    pair_names          ::   list
                             the two-parameter sets of the ladder
    '''
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    #####################################################################
    # (a) change of log Z_b per box, selected set
    #####################################################################
    # boxes along the x axis suite after suite (first_index is the offset of the current suite)
    matched     = box_records(records, new_arrays, selected_name)
    first_index = 0
    for suite in SUITES:
        delta_log_z   = new_arrays[f"{selected_name}__{suite}"] - old_arrays[f"{selected_name}__{suite}"]
        box_indices   = first_index + np.arange(len(delta_log_z))
        unconverged   = np.array([record is not None and not record["converged"] for record in matched[suite]])
        left_axis.scatter(box_indices, delta_log_z, s=6, color=SUITE_COLORS[suite], label=suite)
        left_axis.scatter(box_indices[unconverged], delta_log_z[unconverged], s=60, facecolors="none",
                          edgecolors="black", linewidths=1.0)
        first_index  += len(delta_log_z)
    left_axis.scatter([], [], s=60, facecolors="none", edgecolors="black", label="not converged")   # legend entry only
    left_axis.axhline(0.0, color="grey", lw=0.8)
    left_axis.set_yscale("symlog", linthresh=1e-3)          # linear within +-1e-3 nats, logarithmic beyond
    left_axis.set_xlabel("held-out box")
    left_axis.set_ylabel(r"$\log Z_b$ (grid fix) $-$ $\log Z_b$ (before the fix)  [nats]")
    left_axis.set_title(f"(a) {MODEL_KEY}, R = {{{selected_name.replace('+', ', ')}}}")
    left_axis.legend(fontsize=9, markerscale=2)

    #####################################################################
    # (b) last change of the dense-grid estimates, two-parameter sets
    #####################################################################
    # histogram of conv_delta (nats) over boxes on the grid route; values below 1e-9 go into the first bin
    histogram_bins = np.logspace(-9, 1, 41)
    for set_name in pair_names:
        matched = box_records(records, new_arrays, set_name)
        deltas  = [record["conv_delta"] for suite in SUITES for record in matched[suite]
                   if record is not None and record["route"] == "dense_grid" and record["conv_delta"] is not None]
        deltas  = np.clip(np.array(deltas), histogram_bins[0], None)
        right_axis.hist(deltas, bins=histogram_bins, histtype="step", lw=1.6, label=set_name)
    right_axis.axvline(GRID_TOLERANCE, color="black", ls="--", lw=1.0, label="tolerance")
    right_axis.set_xscale("log")
    right_axis.set_xlabel("last change of the dense-grid log integral [nats]")
    right_axis.set_ylabel("boxes")
    right_axis.set_title("(b) dense-grid convergence, two-parameter sets")
    right_axis.legend(fontsize=9)

    FIGURE_DIR.mkdir(exist_ok=True)
    figure_path = FIGURE_DIR / f"evidence_convergence_{MODEL_KEY}.png"
    figure.savefig(figure_path, dpi=REVIEW_DPI, bbox_inches="tight")
    print(f"figure: {figure_path}")


def main():
    '''
    Read the diagnostics and both per-box ladders, print the table and the scores, draw the figure.
    '''
    records    = read_diagnostics()
    new_arrays = np.load(NEW_OUTPUT / "per_box_gaussian" / f"{MODEL_KEY}.npz")
    old_arrays = np.load(OLD_OUTPUT / "per_box_gaussian" / f"{MODEL_KEY}.npz")
    new_summary = json.loads((NEW_OUTPUT / "per_box_gaussian" / f"{MODEL_KEY}.json").read_text())
    old_summary = json.loads((OLD_OUTPUT / "per_box_gaussian" / f"{MODEL_KEY}.json").read_text())

    set_names     = [name for name in new_summary["sets"] if name]                  # "" (no R) has no integral
    pair_names    = [name for name in set_names if "+" in name]
    selected_name = "+".join(new_summary["selected_R"])
    # R = {} has no integral and no records: panel (a) then shows the first set with one coefficient instead
    if not selected_name:
        selected_name = set_names[0]

    print(f"{MODEL_KEY}: {len(records)} diagnostics records")
    print_set_table(records, new_arrays, old_arrays, set_names)
    print(f"selected R: before {old_summary['selected_R']}, after {new_summary['selected_R']}")
    print(f"score per box: before {old_summary['score_per_box']:.5f}, after {new_summary['score_per_box']:.5f} nats")
    draw_figure(records, new_arrays, old_arrays, selected_name, pair_names)


if __name__ == "__main__":
    main()
