"""Compare the multistart analysis (out_multistart) with the v4 analysis (out), form by form.

For every form with a Gaussian per-box ladder in both folders:
  ranking   per-box score per box (selected set), v4 and the multistart run, with both ranks and the gap to the next form
  ladder    selected set, path and the M = 1, 2 totals of both runs; the largest convergence change and the number of
            boxes on the grid route of the multistart run; per_fold_change, the change of each fold total of log Z_b
            at the selected sets (nats summed over the fold's held-out boxes)
  losses   mean L_MAP per held-out suite of every (prior, set) predicted in both runs
Writes <multistart output>/comparison.json and prints the top of the ranking.

Where it sits in the pipeline
    after robust_fits/run_robust_node.sh has run analyse_form_robust.py for every form; it only reads the two analysis
    output folders (written by agentic_loop/analysis/analyse_form.py) and writes the comparison.

Inputs (in each of the two output folders)
    per_box_gaussian/<key>.json    the Gaussian per-box ladder: score_per_box (nats per held-out box), selected_R,
                                   path, and per set R ("+"-joined names, "" for R = {}) its totals per fold
    losses/<key>__<prior>__<set>.json
                                   held-out losses of one prior and set: L_map per suite and pooled

Run (from the repository root, after the multistart results are unpacked):
    python3 robust_fits/compare_multistart.py [<v4 output folder> <multistart output folder>]
"""
import json
import sys
from pathlib import Path

#####################################################################
# Paths and settings
#####################################################################
REPOSITORY_ROOT    = Path(__file__).resolve().parent.parent
ANALYSIS_DIR   = REPOSITORY_ROOT / "agentic_loop" / "analysis"
# both folders are given, or neither (then the default folders are used)
V4_OUTPUT      = Path(sys.argv[1]) if len(sys.argv) > 2 else ANALYSIS_DIR / "out"
MULTISTART_OUTPUT   = Path(sys.argv[2]) if len(sys.argv) > 2 else ANALYSIS_DIR / "out_multistart"
ROWS_PRINTED   = 20                 # forms printed, best multistart rank first


def gaussian_ladders(output_root):
    '''
    The Gaussian per-box ladder of every form in one output folder.

    Parameters
    ----------

    output_root     ::   pathlib.Path
                         an analysis output folder


    Returns
    -------
    ladders         :   dict
                         key -> per_box_gaussian json
    '''
    folder = output_root / "per_box_gaussian"
    return {path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))}


def ranks(scores):
    '''
    Rank (1 = best) of every key by score, highest first.

    Parameters
    ----------

    scores          ::   dict
                         key -> score


    Returns
    -------
    rank_of_key     :   dict
                         key -> int
    '''
    ordered = sorted(scores, key=lambda key: -scores[key])
    return {key: position + 1 for position, key in enumerate(ordered)}


def suite_losses(output_root, key):
    '''
    Mean L_MAP per held-out suite of every (prior, set) predicted for one form.

    Parameters
    ----------

    output_root     ::   pathlib.Path
                         an analysis output folder

    key             ::   str
                         the form


    Returns
    -------
    losses          :   dict
                         "prior/set" -> {suite -> mean L_MAP, "pooled" -> mean over suites}
    '''
    # one losses file per (prior, set) predicted for this form; L_MAP is the whitened residual squared at the
    # per-box MAP, averaged over the boxes of a suite
    losses = {}
    for path in sorted((output_root / "losses").glob(f"{key}__*.json")):
        stored = json.loads(path.read_text())
        name   = f"{stored['prior']}/{'+'.join(stored['marginalized']) or 'none'}"
        losses[name] = {suite: values["L_map"] for suite, values in stored["suites"].items()}
        losses[name]["pooled"] = stored["L_map"]
    return losses


def main():
    '''
    Build and write the comparison, and print the top of the multistart ranking.
    '''
    # forms with a Gaussian per-box ladder in both runs
    v4_ladders    = gaussian_ladders(V4_OUTPUT)
    multistart_ladders = gaussian_ladders(MULTISTART_OUTPUT)
    common_keys   = sorted(set(v4_ladders) & set(multistart_ladders))

    # scores (nats per box at the selected set) and ranks of both runs; forms ordered by their multistart rank
    v4_scores    = {key: v4_ladders[key]["score_per_box"] for key in common_keys}
    multistart_scores = {key: multistart_ladders[key]["score_per_box"] for key in common_keys}
    v4_rank      = ranks(v4_scores)
    multistart_rank   = ranks(multistart_scores)
    multistart_order  = sorted(common_keys, key=lambda key: multistart_rank[key])

    # one entry per form: rank, score and ladder of both runs; the score gap to the next form of the multistart
    # ranking; the largest convergence change and the grid-route boxes per set; the change of each fold total at the
    # selected sets (nats summed over the fold's held-out boxes, not per box); and the suite losses
    forms = {}
    for position, key in enumerate(multistart_order):
        old, new = v4_ladders[key], multistart_ladders[key]
        next_key = multistart_order[position + 1] if position + 1 < len(multistart_order) else None
        new_sets = new["sets"]
        forms[key] = {
            "v4": {"rank": v4_rank[key], "score_per_box": old["score_per_box"], "selected_R": old["selected_R"],
                   "path": old["path"]},
            "multistart": {"rank": multistart_rank[key], "score_per_box": new["score_per_box"],
                        "selected_R": new["selected_R"], "path": new["path"],
                        "gap_to_next": (new["score_per_box"] - multistart_scores[next_key]) if next_key else None,
                        "conv_max": max(entry["conv_max"] for entry in new_sets.values()),
                        "n_dense_grid": {name: entry["n_dense_grid"] for name, entry in new_sets.items() if name}},
            "change_per_box": new["score_per_box"] - old["score_per_box"],
            "per_fold_change": {suite: (new_sets["+".join(new["selected_R"])]["per_fold"][suite]
                                                - old["sets"]["+".join(old["selected_R"])]["per_fold"][suite])
                                        for suite in new_sets[""]["per_fold"]},
            "losses_v4": suite_losses(V4_OUTPUT, key),
            "losses_multistart": suite_losses(MULTISTART_OUTPUT, key)}

    summary = {"v4_output": str(V4_OUTPUT), "multistart_output": str(MULTISTART_OUTPUT), "n_forms": len(common_keys),
               "forms": forms}
    (MULTISTART_OUTPUT / "comparison.json").write_text(json.dumps(summary, indent=1))

    # the top of the multistart ranking
    print(f"{len(common_keys)} forms in both runs; per-box score in nats per box")
    print(f"{'key':>8} {'rank':>5} {'v4 rank':>8} {'score':>10} {'v4 score':>10} {'gap':>8}  R (multistart)   R (v4)")
    for key in multistart_order[:ROWS_PRINTED]:
        form = forms[key]
        gap  = form["multistart"]["gap_to_next"]
        print(f"{key:>8} {form['multistart']['rank']:>5} {form['v4']['rank']:>8} "
              f"{form['multistart']['score_per_box']:>10.4f} {form['v4']['score_per_box']:>10.4f} "
              f"{(gap if gap is not None else 0.0):>8.4f}  {'+'.join(form['multistart']['selected_R']):<13} "
              f"{'+'.join(form['v4']['selected_R'])}")
    print(f"wrote {MULTISTART_OUTPUT / 'comparison.json'}")


if __name__ == "__main__":
    main()
