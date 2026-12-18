"""
Zero-shot loss L_0 of the random forest under the v4 covariance C_fit,b^(-j). The abstract states that a random forest has a lower zero-shot loss than the
equations; this script scores the forest with the same covariance as the equations.

For each held-out suite j:
  1. train the random forest of benchmarks/bench.py (300 trees, min_samples_leaf 5, seed 0; features f_b/omega_b,
     D, Omega_m, sigma_8, omega_b and the six mass-binned f_b(M)/omega_b) on the boxes of the other three suites
  2. predict S at the 16 k nodes of every complete held-out box (no data of the box are used)
  3. score each box as the equations are scored: L_0 = r^T [C_fit,b^(-j)]^-1 r, r = S_forest - S_b, with the per-box
     whitener of the v4 engine (V_bcemu survey covariance, held-out C_fv / h)

Here omega_b = Omega_b/Omega_m is the cosmic baryon fraction, f_b the mean baryon fraction of the halos of a box,
D = omega_b - f_b their baryon deficit and S(k) = P_hydro/P_DMO - 1.

Checks:
  - the whitener reproduces the stored L_0 of rank 1 ({k1, E}) in SIMBA from the money-plot residuals
  - the SIMBA forest residuals agree with the money-plot input money_plot/inputs/bands/RF.npz

Output: heatmap/out/random_forest_zero_shot.npz (suite and L_zero per box, block order of the complete boxes) and
        heatmap/out/random_forest_zero_shot.json (mean L_0 per held-out suite and over all boxes)
        fig_heldout_losses_heatmap_v4.py reads the npz for the random-forest row of the heatmap.
Run (from the repository root, with a Python environment that has scikit-learn):
    python paper_figures/heatmap/random_forest_zero_shot.py
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
# The engine modules read PK_NS_DIR (cache folder) and PK_FROZEN (freeze file) when imported.
HEATMAP_DIR    = Path(__file__).resolve().parent
FIGURES_DIR    = HEATMAP_DIR.parent                             # paper_figures/
REPOSITORY_ROOT    = FIGURES_DIR.parent                             # the repository root
ENGINE_DIR     = REPOSITORY_ROOT / "agentic_loop"                   # holds v4_engine.py
LOOP_DIR = (REPOSITORY_ROOT / "agentic_loop")                 # the agentic_loop folder (submissions, analysis)
CACHE_DIR      = HEATMAP_DIR / "cache" / "random_forest"

os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")                # engine cache folder of this script
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")      # freeze file of this script
os.environ.setdefault("PK_NPAR", "1")                          # serial: no fold fits are run
sys.path.insert(0, str(ENGINE_DIR))
sys.path.insert(0, str(REPOSITORY_ROOT))                           # for benchmarks

import numpy as np                                 # noqa: E402

import v4_engine                                   # noqa: E402  installs the engine
from benchmarks import bench            # noqa: E402
import core.data.camels_inputs as camels_inputs     # noqa: E402

#####################################################################
# Settings
#####################################################################
RANK1_SUBMISSION    = LOOP_DIR / "submissions" / "R22_A_combo_k0_Gret.json"   # only for the blocks: any form
RANK1_BOX_LOSSES    = LOOP_DIR / "analysis" / "out" / "box_losses" / "T64__gaussian__k1+E.npz"
MONEY_PLOT_BANDS    = FIGURES_DIR / "money_plot" / "inputs" / "bands"
OUTPUT_DIR          = HEATMAP_DIR / "out"
OUTPUT_ARRAYS       = OUTPUT_DIR / "random_forest_zero_shot.npz"
OUTPUT_SUMMARY      = OUTPUT_DIR / "random_forest_zero_shot.json"
BOX_MATCH_TOLERANCE = 1e-12          # max |S difference| over the 16 nodes for the same box in two data loaders
CHECK_TOLERANCE     = 1e-6           # relative agreement required of the consistency checks


def build_blocks():
    '''
    The v4 suite blocks, each carrying the per-box held-out whitener of C_fit,b^(-j). The blocks do not depend on
    the fitted coefficients, so no form is fitted.

    Returns
    -------
    blocks          :   dict
                        suite -> SuiteBlock (y: S of every box (n_boxes, 16), final_whitener)
    '''
    v4_engine.check_engine()

    # build_blocks needs a form, but the data and covariances it attaches do not depend on it; rank 1 is used
    form = v4_engine.comparison.form_from_submission("T64", RANK1_SUBMISSION, None)
    blocks, _, _ = v4_engine.score_forms.build_blocks(form, v4_engine.config.REDSHIFTS)
    return blocks


def matching_rows(benchmark_suppression, block, box_rows):
    '''
    Row of the benchmark data loader for every complete box of one block (the two loaders order boxes differently).

    A box is identified by its measured S: the benchmark row whose 16 values agree with the block's row to within
    BOX_MATCH_TOLERANCE (maximum absolute difference over k).

    Parameters
    ----------
    benchmark_suppression   ::  numpy.ndarray
                                S of the benchmark boxes, shape (n_benchmark, 16)
    block                   ::  SuiteBlock
                                engine block of the same suite
    box_rows                ::  numpy.ndarray
                                complete box rows of the block, 1d int

    Returns
    -------
    benchmark_rows          :   numpy.ndarray
                                1d int, same length as box_rows
    '''
    benchmark_rows = []
    for box in box_rows:
        distance = np.max(np.abs(benchmark_suppression - block.y[box][None, :]), axis=1)    # (n_benchmark,)
        row      = int(np.argmin(distance))
        assert distance[row] < BOX_MATCH_TOLERANCE, f"box {box} not found in the benchmark data"
        benchmark_rows.append(row)
    return np.array(benchmark_rows)


def whitened_loss(block, box, prediction):
    '''
    r^T [C_fit,b^(-j)]^-1 r of one prediction, r = S_model - S_b, as the equations are scored
    (cfit_engine/model_comparison_cfit.box_loss).

    Parameters
    ----------
    block           ::  SuiteBlock
                        held-out suite block
    box             ::  int
                        box row in the block
    prediction      ::  numpy.ndarray
                        S predicted at the 16 nodes, shape (16,)

    Returns
    -------
    loss            :   float
                        whitened residual squared, summed over the 16 bins (dimensionless chi^2)
    '''
    return float(v4_engine.comparison.box_loss(block.final_whitener.for_box(box), prediction, block.y[box]))


def check_whitener_against_rank1(blocks):
    '''
    Rebuild rank 1's stored zero-shot losses in SIMBA from its money-plot residuals, to check that this script scores
    with the same covariance as the paper's table and heatmap.

    Raises an AssertionError if the box order differs or the largest relative gap exceeds CHECK_TOLERANCE.

    Parameters
    ----------
    blocks          ::  dict
                        suite -> SuiteBlock
    '''
    block    = blocks["SIMBA"]
    box_rows = v4_engine.complete_box_rows(block)
    bands    = np.load(MONEY_PLOT_BANDS / "T64.npz")      # rank 1's residuals per SIMBA box (money-plot input)
    stored   = np.load(RANK1_BOX_LOSSES)                  # rank 1's stored per-box losses, all four suites

    # the band residual is P_model / P_hydro - 1 = (S_model - S_b) / (1 + S_b)
    # so S_model = S_b + residual (1 + S_b)
    rank1_prediction = bands["truth"] + bands["residual_zero_shot"] * (1.0 + bands["truth"])     # (918, 16)
    assert np.allclose(bands["truth"], block.y[box_rows], atol=BOX_MATCH_TOLERANCE), "SIMBA box order differs"

    # rescore every SIMBA box and compare with the stored L_0, box by box
    rebuilt = np.array([whitened_loss(block, box, rank1_prediction[index]) for index, box in enumerate(box_rows)])
    stored_simba = stored["L_zero"][stored["suite"] == "SIMBA"]
    relative_gap = np.max(np.abs(rebuilt - stored_simba) / stored_simba)
    print(f"check: rank 1 SIMBA L_0 rebuilt {rebuilt.mean():.3f}, stored {stored_simba.mean():.3f}, "
          f"max relative gap {relative_gap:.1e}", flush=True)
    assert relative_gap < CHECK_TOLERANCE, "the whitener differs from the one of the stored losses"


def forest_zero_shot(blocks):
    '''
    Train the forest on three suites, predict the fourth, and score every complete held-out box.

    Parameters
    ----------
    blocks          ::  dict
                        suite -> SuiteBlock

    Returns
    -------
    suite_of_box    :   numpy.ndarray
                        1d str, held-out suite of every box
    zero_losses     :   numpy.ndarray
                        1d float, L_0 of every box
    simba_residual  :   numpy.ndarray
                        (S_forest - S_b) / (1 + S_b) of the SIMBA boxes, shape (918, 16), for the money-plot check
    '''
    # bench.data(): suite -> (observables dict, S array (n_benchmark, 16)) from the benchmark's own loader
    benchmark_data = bench.data()
    suite_of_box   = []
    zero_losses    = []
    simba_residual = None
    for suite, block in blocks.items():
        # Leave-one-suite-out: train on the other three suites, predict every box of this suite.
        observables, suppression = benchmark_data[suite]
        training_parts = [benchmark_data[other] for other in v4_engine.config.SUITES if other != suite]
        training_observables, training_suppression = bench.cat(training_parts)
        random_forest     = bench.rf_fit(training_observables, training_suppression)
        forest_prediction = random_forest(observables)                                 # (n_benchmark, 16)

        # Score the complete boxes of the engine block, matched to their rows in the benchmark loader.
        box_rows       = v4_engine.complete_box_rows(block)
        benchmark_rows = matching_rows(suppression, block, box_rows)
        suite_losses   = [whitened_loss(block, box, forest_prediction[row])
                          for box, row in zip(box_rows, benchmark_rows)]
        suite_of_box.extend([suite] * len(box_rows))
        zero_losses.extend(suite_losses)
        print(f"  {suite}: {len(box_rows)} boxes, mean L_0 of the random forest {np.mean(suite_losses):.1f}", flush=True)

        # Keep the fractional P residuals of SIMBA for the money-plot check.
        if suite == "SIMBA":
            truth          = block.y[box_rows]
            simba_residual = (forest_prediction[benchmark_rows] - truth) / (1.0 + truth)
    return np.array(suite_of_box), np.array(zero_losses), simba_residual


def check_against_money_plot(simba_residual):
    '''
    Compare the SIMBA forest residuals with those plotted in the money plot (trained earlier with the same settings;
    a different scikit-learn version can change the trees slightly, so only the median is compared).

    The comparison is printed for inspection, not asserted.

    Parameters
    ----------
    simba_residual  ::  numpy.ndarray
                        (S_forest - S_b) / (1 + S_b), shape (918, 16)
    '''
    plotted = np.load(MONEY_PLOT_BANDS / "RF.npz")["residual_zero_shot"]
    median_now     = np.median(simba_residual, axis=0)          # median over boxes, per k node (16,)
    median_plotted = np.median(plotted, axis=0)
    print("check: SIMBA median residual of the forest, now / money plot, per k node:", flush=True)
    print("  now     " + " ".join(f"{value:+.3f}" for value in median_now), flush=True)
    print("  plotted " + " ".join(f"{value:+.3f}" for value in median_plotted), flush=True)


def main():
    '''
    Compute, check and save the random forest's zero-shot losses.

    Writes OUTPUT_ARRAYS (npz: suite, L_zero per box) and OUTPUT_SUMMARY (JSON: mean L_0 per suite and pooled).
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    blocks = build_blocks()
    check_whitener_against_rank1(blocks)
    suite_of_box, zero_losses, simba_residual = forest_zero_shot(blocks)
    check_against_money_plot(simba_residual)

    # Suite means and the pooled mean over all held-out boxes (every box weighs the same).
    summary = {"model": "random forest (bench.rf_fit), trained on the three other suites", "covariance": "C_fit,b^(-j)",
               "suites": {suite: {"L_zero": float(np.mean(zero_losses[suite_of_box == suite])),
                                  "n_boxes": int(np.sum(suite_of_box == suite))}
                          for suite in v4_engine.config.SUITES},
               "pooled": {"L_zero": float(np.mean(zero_losses)), "n_boxes": int(zero_losses.size)}}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_ARRAYS, suite=suite_of_box, L_zero=zero_losses)
    OUTPUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
