"""Compare the converged-evidence results with the v4 run (log Z_cross) and the multistart run (per-box ladder), and summarise their records.

  log Z_cross   for every form in both analysis/out/logz_cross and analysis/out_converged_zcross/logz_cross: log Z_cross
                and the selected R of both runs; from the records, the fold integrals where the converged-evidence run differs from the
                engine by more than ENGINE_TOLERANCE, the engine's failed checks (+4 nodes, outer weight, Hessian),
                the dense-grid and multi-mode integrals and the unconverged ones. Then the per-box against log Z_cross
                ranking with both log Z_cross values: do the two scores order the forms alike? (This check is called
                "item 6" in the outputs.)
  per box       for every form in analysis/out_converged_perbox/per_box_gaussian: score per box and selected R of
                the multistart and converged-evidence runs, and per set R the boxes on the grid route, the unconverged and never-halved ones
                and the largest last change.
Writes analysis/out_converged/comparison.json and comparison.txt (also printed).

Where it sits in the pipeline
    the last step of the converged-evidence run: run_converged_node.sh runs analyse_form_converged.py for every form
    (writing the outputs and the per-integral records read here); this script only reads files and writes the report.

Inputs (all under agentic_loop/analysis/)
    out/logz_cross/<key>.json                        the v4 run's log Z_cross ladder
    out_multistart/per_box_gaussian/<key>.json       the multistart run's per-box ladder (out/ is the fallback)
    out_converged_zcross/logz_cross/<key>.json       the converged log Z_cross ladder
    out_converged_zcross/diagnostics/<key>/records_<process id>.jsonl, and the same under out_converged_perbox/:
                                                     one JSON line per integral (converged_evidence.write_record)
    out_converged_perbox/per_box_gaussian/<key>.json the converged per-box ladder

Run (from the repository root, after every shard of run_converged_node.sh is done):
    python3 evidence_convergence/compare_converged.py
"""
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

#####################################################################
# Paths and settings
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parent.parent
ANALYSIS_DIR     = REPOSITORY_ROOT / "agentic_loop" / "analysis"
V4_OUTPUT        = ANALYSIS_DIR / "out"
MULTISTART_OUTPUT   = ANALYSIS_DIR / "out_multistart"
ZCROSS_OUTPUT    = ANALYSIS_DIR / "out_converged_zcross"
PERBOX_OUTPUT    = ANALYSIS_DIR / "out_converged_perbox"
COMPARISON_DIR   = ANALYSIS_DIR / "out_converged"
ENGINE_TOLERANCE = 0.01          # nats: the engine's +4-node tolerance, also the "differs from the engine" threshold
TAIL_LIMIT       = 0.01          # outer-node weight above which Gauss-Hermite is not trusted
ROWS_PRINTED     = 40            # rows of the log Z_cross table in the text report (highest converged first)


def read_records(output_root, model_key, kind):
    '''
    The diagnostics records of one form and kind, one per integral (an integral computed twice, as the selected R of
    the log Z_cross ladder is, is kept once).

    Parameters
    ----------

    output_root     ::   pathlib.Path
                         a converged-evidence output folder

    model_key       ::   str
                         the form's key

    kind            ::   str
                         "zcross" or "box"


    Returns
    -------
    records         :   list
                         record dicts
    '''
    # every worker process wrote its own records_<process id>.jsonl; read them all. A record is identified by its
    # set R, its suite and its log Z (rounded to 1e-9 nats), so the same integral computed twice is stored once.
    unique_records = {}
    for records_file in sorted((output_root / "diagnostics" / model_key).glob("records_*.jsonl")):
        for line in records_file.read_text().splitlines():
            record = json.loads(line)
            if record["kind"] != kind:
                continue
            unique_records[(record["R"], record["suite"], round(record["logZ"], 9))] = record
    return list(unique_records.values())


def zcross_row(model_key):
    '''
    The log Z_cross comparison of one form.

    Parameters
    ----------

    model_key       ::   str
                         the form's key


    Returns
    -------
    row             :   dict
                         v4 and converged log Z_cross and selected R, and the counts over the form's fold integrals
    '''
    v4_summary    = json.loads((V4_OUTPUT / "logz_cross" / f"{model_key}.json").read_text())
    converged_summary = json.loads((ZCROSS_OUTPUT / "logz_cross" / f"{model_key}.json").read_text())
    records       = read_records(ZCROSS_OUTPUT, model_key, "zcross")      # one per (fold, set R) with |R| > 0

    # converged minus engine log Z_pred of each fold integral (nats; positive: the converged integral is larger),
    # and the integrals where the engine's own checks already failed (+4 nodes, outer-node weight, Hessian)
    differences   = [record["logZ"] - record["engine_logZ"] for record in records]
    engine_failed = [record for record in records
                     if record["engine_conv_delta"] >= ENGINE_TOLERANCE or record["engine_tail_mass"] > TAIL_LIMIT
                     or not record["engine_hessian_pd"]]
    row = {"key": model_key,
           "v4_logZ_cross": v4_summary["logZ_cross"], "v4_R": v4_summary["marginalized"],
           "converged_logZ_cross": converged_summary["logZ_cross"], "converged_R": converged_summary["marginalized"],
           "sigma_fold": converged_summary["sigma_fold"],
           "converged_ladder": converged_summary["ladder"],
           "fold_integrals": len(records),
           "differs_from_engine": sum(abs(difference) > ENGINE_TOLERANCE for difference in differences),
           "largest_gain_over_engine": max(differences) if differences else 0.0,
           "largest_loss_against_engine": min(differences) if differences else 0.0,
           "engine_checks_failed": len(engine_failed),
           "dense_grid": sum(record["route"] == "dense_grid" for record in records),
           "several_modes": sum(record["number_of_modes"] > 1 for record in records),
           "engine_only": sum(record["route"] == "engine_only" for record in records),
           "not_converged": sum(not record["converged"] for record in records)}
    return row


def perbox_row(model_key):
    '''
    The per-box comparison of one priority form.

    Parameters
    ----------

    model_key       ::   str
                         the form's key


    Returns
    -------
    row             :   dict
                         the multistart and converged-evidence runs score per box and selected R, and per set R the record counts
    '''
    converged_summary = json.loads((PERBOX_OUTPUT / "per_box_gaussian" / f"{model_key}.json").read_text())
    multistart_file  = MULTISTART_OUTPUT / "per_box_gaussian" / f"{model_key}.json"
    multistart       = json.loads(multistart_file.read_text()) if multistart_file.exists() else None
    records       = read_records(PERBOX_OUTPUT, model_key, "box")         # one per (box, set R)

    # per set R: boxes integrated, boxes on the grid route, boxes whose step halving did not reach GRID_TOLERANCE,
    # boxes never halved (conv_delta None), and the largest last change of the accepted estimate (nats)
    records_by_set = defaultdict(list)
    for record in records:
        records_by_set[record["R"]].append(record)
    sets = {}
    for set_name, set_records in sorted(records_by_set.items()):
        finite_deltas = [record["conv_delta"] for record in set_records if record["conv_delta"] is not None]
        sets[set_name] = {"boxes": len(set_records),
                          "dense_grid": sum(record["route"] == "dense_grid" for record in set_records),
                          "not_converged": sum(not record["converged"] for record in set_records),
                          "never_halved": sum(record["conv_delta"] is None for record in set_records),
                          "largest_last_change": max(finite_deltas) if finite_deltas else 0.0}
    selected_name = "+".join(converged_summary["selected_R"])        # set names join the coefficients with "+"
    row = {"key": model_key,
           "multistart_score_per_box": multistart["score_per_box"] if multistart else None,
           "multistart_R": multistart["selected_R"] if multistart else None,
           "converged_score_per_box": converged_summary["score_per_box"],
           "converged_R": converged_summary["selected_R"],
           "selected_not_converged": sets.get(selected_name, {}).get("not_converged", 0),
           "sets": sets}
    return row


def item6_ranking(zcross_rows):
    '''
    Spearman correlation between the per-box score (the multistart run where present, else the v4 run) and log Z_cross, the v4 run
    and the converged-evidence run, over the forms that have all three.

    Parameters
    ----------

    zcross_rows     ::   list
                         output of zcross_row for every form


    Returns
    -------
    ranking         :   dict
                         number_of_forms, spearman_v4, spearman_converged, per_box_source
    '''
    per_box_scores = []
    v4_values      = []
    converged_values   = []
    sources        = set()

    # collect, form by form, the per-box score (nats per box) and both log Z_cross values; a form without any per-box
    # ladder is left out
    for row in zcross_rows:
        per_box_file = MULTISTART_OUTPUT / "per_box_gaussian" / f"{row['key']}.json"
        source       = "out_multistart"
        if not per_box_file.exists():
            per_box_file = V4_OUTPUT / "per_box_gaussian" / f"{row['key']}.json"
            source       = "out"
        if not per_box_file.exists():
            continue
        per_box_scores.append(json.loads(per_box_file.read_text())["score_per_box"])
        v4_values.append(row["v4_logZ_cross"])
        converged_values.append(row["converged_logZ_cross"])
        sources.add(source)
    # Spearman rank correlation: 1 means the two scores order the forms identically
    ranking = {"number_of_forms": len(per_box_scores),
               "spearman_v4": float(spearmanr(per_box_scores, v4_values)[0]),
               "spearman_converged": float(spearmanr(per_box_scores, converged_values)[0]),
               "per_box_source": sorted(sources)}
    return ranking


def report_lines(zcross_rows, perbox_rows, ranking):
    '''
    The text report.

    Parameters
    ----------

    zcross_rows     ::   list
                         output of zcross_row

    perbox_rows     ::   list
                         output of perbox_row

    ranking         ::   dict
                         output of item6_ranking


    Returns
    -------
    lines           :   list
                         lines of comparison.txt
    '''
    #####################################################################
    # log Z_cross: totals over every form, the forms whose selected R changed, and the ranking check
    #####################################################################
    lines = []
    changed_R      = [row for row in zcross_rows if row["v4_R"] != row["converged_R"]]
    fold_integrals = sum(row["fold_integrals"] for row in zcross_rows)
    lines.append(f"log Z_cross: {len(zcross_rows)} forms, {fold_integrals} fold integrals with |R| > 0")
    lines.append(f"  differ from the engine by > {ENGINE_TOLERANCE} nats: "
                 f"{sum(row['differs_from_engine'] for row in zcross_rows)}; engine checks failed: "
                 f"{sum(row['engine_checks_failed'] for row in zcross_rows)}; dense grid: "
                 f"{sum(row['dense_grid'] for row in zcross_rows)}; several modes: "
                 f"{sum(row['several_modes'] for row in zcross_rows)}; engine only (|R| > 2): "
                 f"{sum(row['engine_only'] for row in zcross_rows)}; NOT CONVERGED: "
                 f"{sum(row['not_converged'] for row in zcross_rows)}")
    lines.append(f"  selected R changed in {len(changed_R)} forms: "
                 + ", ".join(f"{row['key']} {row['v4_R']}->{row['converged_R']}" for row in changed_R))
    lines.append(f"  item 6, Spearman(per-box score, log Z_cross) over {ranking['number_of_forms']} forms: "
                 f"the v4 run {ranking['spearman_v4']:+.3f}, converged {ranking['spearman_converged']:+.3f} "
                 f"(per-box from {ranking['per_box_source']})")
    lines.append("")

    #####################################################################
    # log Z_cross table, one row per form (highest converged log Z_cross first; nats)
    #####################################################################
    lines.append(f"{'key':<7} {'v4 logZ_cross':>14} {'converged':>14} {'change':>10} {'v4 R':<10} {'conv R':<10} "
                 f"{'differ':>6} {'max gain':>9} {'grid':>5} {'not conv':>8}")
    ordered = sorted(zcross_rows, key=lambda row: -row["converged_logZ_cross"])
    for row in ordered[:ROWS_PRINTED]:
        change = row["converged_logZ_cross"] - row["v4_logZ_cross"]
        lines.append(f"{row['key']:<7} {row['v4_logZ_cross']:>14.1f} {row['converged_logZ_cross']:>14.1f} "
                     f"{change:>10.1f} {'+'.join(row['v4_R']) or '-':<10} {'+'.join(row['converged_R']) or '-':<10} "
                     f"{row['differs_from_engine']:>6} {row['largest_gain_over_engine']:>9.1f} "
                     f"{row['dense_grid']:>5} {row['not_converged']:>8}")
    lines.append("")

    #####################################################################
    # per-box table: score per box of the multistart (MS) and converged runs, and the unconverged boxes per set
    #####################################################################
    lines.append(f"per box: {len(perbox_rows)} priority forms")
    lines.append(f"{'key':<7} {'MS /box':>9} {'conv /box':>9} {'change':>8} {'MS R':<8} {'conv R':<8} "
                 f"{'unconverged boxes per set (never halved)':<40}")
    for row in sorted(perbox_rows, key=lambda row: -row["converged_score_per_box"]):
        multistart_score = row["multistart_score_per_box"]
        change        = row["converged_score_per_box"] - multistart_score if multistart_score is not None else float("nan")
        set_counts    = ", ".join(f"{name} {entry['not_converged']} ({entry['never_halved']})"
                                  for name, entry in row["sets"].items() if entry["not_converged"])
        lines.append(f"{row['key']:<7} {multistart_score if multistart_score is not None else float('nan'):>9.4f} "
                     f"{row['converged_score_per_box']:>9.4f} {change:>8.4f} {'+'.join(row['multistart_R'] or []):<8} "
                     f"{'+'.join(row['converged_R']):<8} {set_counts or 'all converged'}")
    return lines


def main():
    '''
    Compare every form that has converged-evidence outputs, then write and print the report.
    '''
    # forms with a converged log Z_cross that also have a v4 one; forms with a converged per-box ladder
    zcross_keys = sorted(path.stem for path in (ZCROSS_OUTPUT / "logz_cross").glob("*.json")
                         if (V4_OUTPUT / "logz_cross" / path.name).exists())
    perbox_keys = sorted(path.stem for path in (PERBOX_OUTPUT / "per_box_gaussian").glob("*.json"))

    zcross_rows = [zcross_row(model_key) for model_key in zcross_keys]
    perbox_rows = [perbox_row(model_key) for model_key in perbox_keys]
    ranking     = item6_ranking(zcross_rows)
    lines       = report_lines(zcross_rows, perbox_rows, ranking)

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    comparison = {"zcross": zcross_rows, "perbox": perbox_rows, "item6": ranking}
    (COMPARISON_DIR / "comparison.json").write_text(json.dumps(comparison, indent=1, default=float))
    (COMPARISON_DIR / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
