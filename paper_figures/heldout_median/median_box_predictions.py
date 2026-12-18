"""Per-box predictions of one form on a few chosen held-out boxes (zero-shot, Gaussian per-box MAP, flat per-box MAP),
with the unchanged v4 engine, as box_predictions.predictions_task computes them.

Run (from the repository root):
    python paper_figures/heldout_median/median_box_predictions.py <key> <submission json> <gaussian set> [<flat set>] <out npz>
Sets are '+'-joined coefficient names. Boxes: the three example boxes of every suite that the v4 run stored for rank 1
(agentic_loop/analysis/out/heldout_fits/T64__gaussian__k1+E.npz, to check against the stored arrays) and the
in-domain median box of every suite (the rule of the median-box figure).
An empty set ('') means no coefficient is refitted. Set MEDIAN_ROW_<suite> (e.g. MEDIAN_ROW_SIMBA=799, '-' written as
'_') to replace the median box of a suite by a chosen block row. The engine cache goes to
<repository>/cache/median_box_predictions/<key> (git-ignored). One run takes a few minutes (one fold fit).

The two staged files were written with
    MEDIAN_ROW_SIMBA=799 python paper_figures/heldout_median/median_box_predictions.py T64 \
        agentic_loop/submissions/R22_A_combo_k0_Gret.json k1+E k1+k0 <out>/T64.npz
    MEDIAN_ROW_SIMBA=799 python paper_figures/heldout_median/median_box_predictions.py C_c10 \
        ablation/A1/subs/C_c10.json b2 <out>/C_c10.npz
This script uses the v4 engine's single-start per-box MAP. paper_figures/multistart/regenerate_inputs.py later
replaced the MAP curves (<suite>__gaussian, <suite>__flat) and the losses (<suite>__losses) of every box of the staged
files with the multistart MAP fits, so a run of this script reproduces their rows, truth and zero-shot curves, and
regenerate_inputs.py (--keys T64,C_c10) then reproduces the rest.

Notation (as in the paper and README.md):
    S(k)         = P_hydro/P_DMO - 1 at z = 0, on 16 k nodes [h/Mpc]
    zero-shot    S with every coefficient at the fold prior mean mu
    Gaussian MAP the coefficients in the Gaussian set refitted to the box under the Gaussian fold prior (mu, Sigma)
    flat MAP     the coefficients in the flat set refitted under a flat prior between per-suite bounds (stored in
                 agentic_loop/analysis/out/per_box_flat/<key>.json), the others at mu
    loss         L = r^T [C_fit,b^(-j)]^-1 r, r = S_model - S_box (whitened residual squared, summed over the 16 k)

Pipeline position:
    reads    the submission json, the processed CAMELS data through the engine,
             agentic_loop/analysis/out/heldout_fits/T64__gaussian__k1+E.npz (the three example boxes of every suite),
             paper_figures/bcemu_comparison/out/bcemu_in_domain.npz (the boxes inside BCemu's domain) and, with a flat
             set, agentic_loop/analysis/out/per_box_flat/<key>.json (the flat-prior bounds)
    writes   <out npz>; the staged files paper_figures/heldout_median/inputs/{T64,C_c10}.npz have this format and are
             read by fig_heldout_median_delta_s.py (paper_figures/multistart/regenerate_inputs.py later rewrote their
             MAP curves and losses with the multistart MAP fits)

Output .npz keys:
    k                   (16,)          k nodes [h/Mpc]
    <suite>__rows       (4,)           block rows: the three example boxes, then the median box (position 3)
    <suite>__truth      (4, 16)        S of each box from the simulation
    <suite>__zs         (4, 16)        zero-shot S
    <suite>__gaussian   (4, 16)        S at the Gaussian per-box MAP
    <suite>__flat       (4, 16)        S at the flat per-box MAP (only with a flat set)
    <suite>__losses     (4, 2 or 3)    per box: L_0, L_MAP (Gaussian), and L_MAP (flat) with a flat set
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Command line and engine environment (before the engine import)
#####################################################################
REPO            = Path(__file__).resolve().parents[2]                # repository root
USAGE           = ("usage: python paper_figures/heldout_median/median_box_predictions.py <key> <submission json> "
                   "<gaussian set> [<flat set>] <out npz>")
if len(sys.argv) not in (5, 6):
    sys.exit(USAGE)
KEY, SUBMISSION = sys.argv[1], sys.argv[2]                           # form key (e.g. T64) and its submission json
GAUSSIAN_SET    = [name for name in sys.argv[3].split("+") if name]   # '' -> [] (nothing refitted)
# a flat set is given only when there are 5 arguments (key, submission, gaussian set, flat set, output)
FLAT_SET        = [name for name in sys.argv[4].split("+") if name] if len(sys.argv) > 5 else None
OUTPUT          = Path(sys.argv[-1])                                 # the output .npz is always the last argument
CACHE           = REPO / "cache" / "median_box_predictions" / KEY    # engine cache (git-ignored cache/ folder)
# the engine modules read these at import (agentic_loop/v4_engine.py): its cache folder and its freeze file
os.environ["PK_NS_DIR"] = str(CACHE / "ns")
os.environ["PK_FROZEN"] = str(CACHE / "frozen.jsonl")
sys.path.insert(0, str(REPO / "agentic_loop"))                       # for v4_engine

import numpy as np          # noqa: E402

import v4_engine            # noqa: E402
import core.data.camels_inputs as camels_inputs     # noqa: E402

# engine modules installed by v4_engine
config         = v4_engine.config               # core.common.config: K_GRID, REDSHIFTS
comparison     = v4_engine.comparison           # model_comparison_cfit: predictions_of_box, box_loss
flat_prior_map = v4_engine.flat_prior_map       # vsurvey/flat_prior_map.py: flat_box_map

#####################################################################
# Inputs
#####################################################################
# the v4 run's example boxes of rank 1 (the earlier boxes of the held-out fits figure; the staged files' first three
# rows). The current held-out fits inputs show other boxes (shared_boxes.py), so they are not read here.
FIG6_INPUT  = REPO / "agentic_loop/analysis/out/heldout_fits/T64__gaussian__k1+E.npz"
DOMAIN_FILE = REPO / "paper_figures/bcemu_comparison/out/bcemu_in_domain.npz"         # boxes inside BCemu's domain
FLAT_FILE   = REPO / f"agentic_loop/analysis/out/per_box_flat/{KEY}.json"             # flat-prior scores and bounds
SUITES      = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]


def chosen_rows():
    '''
    The block rows of the boxes to predict in every suite: the three example boxes of the v4 run (FIG6_INPUT), then
    the in-domain median box.

    The median box is the box inside BCemu's domain (Omega_b/Omega_m in [0.10, 0.25]) whose S at the last k node
    (k = 9.92 h/Mpc) is closest to the median of that suite's in-domain boxes. The environment variable
    MEDIAN_ROW_<suite> overrides it (used for SIMBA, whose median box is an outlier in L_MAP; see
    fig_heldout_median_delta_s.py).

    Returns
    -------
    rows            :   dict
                         suite -> list of 4 int block rows (median box last)
    '''
    fig6   = np.load(FIG6_INPUT)
    domain = np.load(DOMAIN_FILE, allow_pickle=True)
    rows = {}
    for suite in SUITES:
        # the in-domain boxes of this suite and their S at the highest k node, k = 9.92 h/Mpc
        in_suite = np.where(domain["suite"] == suite)[0]
        last     = domain["truth"][in_suite, -1]

        # the box closest to the 50th percentile of that S
        median   = int(domain["box_row"][in_suite[np.argmin(np.abs(last - np.percentile(last, 50)))]])
        median = int(os.environ.get(f"MEDIAN_ROW_{suite.replace('-', '_')}", median))   # manual override (SIMBA)

        rows[suite] = [int(row) for row in fig6[f"{suite}__rows"]] + [median]
    return rows


def main():
    '''
    Fit the form's four leave-one-suite-out folds, predict the chosen boxes of every held-out suite (zero-shot,
    Gaussian per-box MAP and, with a flat set, flat per-box MAP), compute each box's losses and save them to OUTPUT.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # the engine must carry the polished Stage 2 and the C_fit = C_fv/h + V_bcemu covariance of the v4 run
    v4_engine.check_engine()

    # the form and its four folds (each fold: prior mu, Sigma fitted to the three training suites)
    form          = comparison.form_from_submission(KEY, SUBMISSION)
    blocks, folds = v4_engine.fit_form(form)

    # flat-prior bounds of the flat set, per held-out suite: (lower, upper), 1d arrays over the set's coefficients
    bounds = None
    if FLAT_SET:
        stored = json.loads(FLAT_FILE.read_text())["sets"]["+".join(FLAT_SET)]["bounds"]
        bounds = {suite: (np.array(values["lower"]), np.array(values["upper"])) for suite, values in stored.items()}

    out = {"k": np.asarray(config.K_GRID)}
    for suite, rows in chosen_rows().items():
        # the fold that holds this suite out, and this suite's boxes
        fold, block = folds[suite], blocks[suite]
        truths, zero_shots, gaussian_maps, flat_maps, losses = [], [], [], [], []
        for box in rows:
            # whitener of the held-out covariance C_fit,b^(-j) of this box; truth: S of the box, (16,)
            whitener = block.final_whitener.for_box(box)
            truth    = block.y[box]

            # zero-shot (fold mean) and Gaussian per-box MAP predictions, each (16,), and their losses L_0, L_MAP
            zero_shot, gaussian_map = comparison.predictions_of_box(form, fold, block, box, list(GAUSSIAN_SET))
            row_losses = [comparison.box_loss(whitener, zero_shot, truth),
                          comparison.box_loss(whitener, gaussian_map, truth)]

            if FLAT_SET:
                # flat per-box MAP: the engine wants (1, ...) arrays for one box, and returns S as (1, 16)
                observables = {name: values[[box]] for name, values in block.obs.items()}
                map_rows, _ = flat_prior_map.flat_box_map(form, observables, block.y[[box]], whitener, fold.s2.mu,
                                                          fold.coeff_order, list(FLAT_SET), config.REDSHIFTS,
                                                          bounds[suite])
                flat_maps.append(map_rows[0])
                row_losses.append(comparison.box_loss(whitener, map_rows[0], truth))

            truths.append(truth)
            zero_shots.append(zero_shot)
            gaussian_maps.append(gaussian_map)
            losses.append(row_losses)

        # one block of keys per suite, the boxes along axis 0 in the order of chosen_rows
        out[f"{suite}__rows"]     = np.array(rows)
        out[f"{suite}__truth"]    = np.array(truths)
        out[f"{suite}__zs"]       = np.array(zero_shots)
        out[f"{suite}__gaussian"] = np.array(gaussian_maps)
        out[f"{suite}__losses"]   = np.array(losses)
        if FLAT_SET:
            out[f"{suite}__flat"] = np.array(flat_maps)
        print(suite, rows, np.round(np.array(losses), 2).tolist(), flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT, **out)


if __name__ == "__main__":
    main()
