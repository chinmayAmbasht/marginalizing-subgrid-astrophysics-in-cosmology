"""
The boxes that every held-out fits figure of the paper shows: the held-out fits, the literature comparison and the prior comparison.

They are the boxes of the literature-comparison figure, because BCemu can only be fitted inside its domain: per suite,
the in-domain boxes (Omega_b/Omega_m in [0.10, 0.25]) closest to the 10th, 50th and 90th percentiles of S at
k = 9.92 h/Mpc (bcemu_comparison/compare_literature.py, representative_positions). compare_literature.py stages them in
bcemu_comparison/inputs/rank1_3free.npz; the other figures read them from there.
Box rows are rows of the engine's suite blocks, as in the v4 run's predictions files (box_row).

Where this module sits in the pipeline:
    written by   paper_figures/bcemu_comparison/compare_literature.py (stages rank1_3free.npz)
    read by      paper_figures/heldout_fits/predict_shared_boxes.py, paper_figures/heldout_fits/fig_heldout_fits_v4.py,
                 paper_figures/prior_comparison/fig_prior_fits_v4.py and paper_figures/toy_model/fig_toy_simba_boxes.py,
                 which import it to show the same three boxes per suite

Input file (NumPy .npz, bcemu_comparison/inputs/rank1_3free.npz):
    k                   (16,)     the k nodes of S(k) [h/Mpc]
    <suite>__rows       (3,)      block rows of the 10th, 50th and 90th percentile boxes of that suite
    <suite>__truth      (3, 16)   S(k) = P_hydro/P_DMO - 1 of those boxes, from the simulations
    (the file also holds rank 1's <suite>__zs and <suite>__map curves, which this module does not read)

This module is a library: it has no main() and is only imported.
"""
from pathlib import Path

import numpy as np

#####################################################################
# Paths and suite order
#####################################################################
FIGURES_DIR      = Path(__file__).resolve().parent                                  # paper_figures/
SHARED_BOX_FILE  = FIGURES_DIR / "bcemu_comparison" / "inputs" / "rank1_3free.npz"  # staged by compare_literature.py
# the four CAMELS suites, in the column order of every held-out fits figure (one leave-one-suite-out fold each)
SUITE_ORDER      = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]


def shared_box_rows():
    '''
    The block rows of the shared boxes.

    A block row is the index of a box in the engine's suite block of that suite (core.engine.evidence.SuiteBlock), the
    same index the v4 run's predictions files store under the key box_row.

    Returns
    -------
    rows_of_suite   :   dict
                        suite -> 1d array of 3 block rows (10th, 50th, 90th percentile)
    '''
    staged = np.load(SHARED_BOX_FILE)
    return {suite: staged[f"{suite}__rows"] for suite in SUITE_ORDER}


def shared_box_truths():
    '''
    S of the shared boxes.

    S(k) = P_hydro/P_DMO - 1 of each shared box at z = 0, as measured in the CAMELS simulation of that box.

    Returns
    -------
    k               :   numpy.ndarray
                        1d array of the 16 k nodes [h/Mpc]

    truth_of_suite  :   dict
                        suite -> (3, 16) array of S (axis 0: the boxes in the order of shared_box_rows, axis 1: k)
    '''
    staged = np.load(SHARED_BOX_FILE)
    return staged["k"], {suite: staged[f"{suite}__truth"] for suite in SUITE_ORDER}


def positions_of_rows(predictions, suite, box_rows):
    '''
    Positions of given boxes of one suite in a predictions file (keys suite and box_row).

    A predictions file stacks the boxes of all four held-out suites along its first axis; a box is identified by the
    pair (suite, box_row). This function finds where each requested box sits in that stack, and fails if a box is
    missing or appears twice.

    Parameters
    ----------
    predictions     ::   numpy.lib.npyio.NpzFile or dict
                         predictions of many boxes

    suite           ::   str
                         held-out suite

    box_rows        ::   numpy.ndarray
                         block rows to find

    Returns
    -------
    positions       :   list of int
                        index of each box in the predictions arrays, in the order of box_rows
    '''
    positions = []
    for box_row in box_rows:
        # a box is unique only as the pair (suite, block row): block rows restart at 0 in every suite
        matches = np.where((predictions["suite"] == suite) & (predictions["box_row"] == box_row))[0]
        assert matches.size == 1, f"{suite} box {box_row} found {matches.size} times"
        positions.append(int(matches[0]))
    return positions


def figure_arrays(predictions):
    '''
    Held-out fit arrays of one figure row at the shared boxes, in the v3 format of fig_heldout_fits_cfit.py.

    The v3 figure script (cfit_engine/figs/heldout_fits/fig_heldout_fits_cfit.py) draws one figure row from an .npz
    file with the keys returned here; this function cuts the shared boxes out of a predictions file of many boxes
    and arranges them in that format.

    Parameters
    ----------
    predictions     ::   numpy.lib.npyio.NpzFile or dict
                         predictions with keys suite, box_row, zero_shot, map (the v4 run's predictions files or
                         heldout_fits/shared_box_predictions/)

    Returns
    -------
    arrays          :   dict
                        k, and per suite <suite>__rows, __truth, __zs, __map
                        (__zs: zero-shot S at the fold prior mean, __map: S at the per-box MAP, both (3, 16))
    '''
    # the simulated S and the block rows of the shared boxes, from the staged file
    k, truth_of_suite = shared_box_truths()
    rows_of_suite     = shared_box_rows()

    arrays = {"k": k}
    for suite in SUITE_ORDER:
        # locate the three shared boxes of this suite in the predictions stack, then copy their curves
        positions = positions_of_rows(predictions, suite, rows_of_suite[suite])
        arrays[f"{suite}__rows"]  = rows_of_suite[suite]
        arrays[f"{suite}__truth"] = truth_of_suite[suite]
        # cast to float64: the v4 run's predictions files may store float32
        arrays[f"{suite}__zs"]    = np.asarray(predictions["zero_shot"])[positions].astype(np.float64)
        arrays[f"{suite}__map"]   = np.asarray(predictions["map"])[positions].astype(np.float64)
    return arrays
