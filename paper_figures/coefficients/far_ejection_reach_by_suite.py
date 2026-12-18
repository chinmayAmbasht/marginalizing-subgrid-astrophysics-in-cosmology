"""
Reach of rank 1's far ejection in each held-out suite (Sec. V C closes
with why k1 and E vary across suites).

Rank 1's far-ejection term uses x = k R_x with R_x = D_tilde^(3/4) / k1 and D_tilde = D / 0.05. Its window matches a
Gaussian profile (Sec. V A), and the paper quotes the reach as the root-mean-square radius sqrt(6) R_x of the
profile of Eq. (normalized_profile), as in Sec. V A ("sqrt(6) R_x ~ 0.8 h^-1 Mpc" for a typical box).

Input: bcemu_comparison/out/rank1_in_domain.npz, the prior-free fits of {k1, E, A} to each held-out box inside the BCemu
domain (the fits of the literature appendix); k1 is stored as log10 (Stage-2 coordinates, spacing "log").
The deficit D of each box comes from the v4 engine blocks (box_row indexes the block).
Writer of the input: paper_figures/bcemu_comparison/fit_engine_form_in_domain.py T64.

Here D = Omega_b/Omega_m - f_b is the baryon deficit of the halos of a box (f_b their mean baryon fraction).

Output: coefficients/far_ejection_reach_by_suite.json (per suite: median k1, median D, median and 16-84% reach,
        and the share of boxes whose fitted k1 sits at a bound of its declared range)
Run (from the repository root):  python paper_figures/coefficients/far_ejection_reach_by_suite.py
"""
import json
import os
import sys
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
# The engine modules read PK_NS_DIR (cache folder) and PK_FROZEN (freeze file) when imported.
COEFFICIENTS_DIR = Path(__file__).resolve().parent
FIGURES_DIR      = COEFFICIENTS_DIR.parent                     # paper_figures/
REPOSITORY_ROOT      = FIGURES_DIR.parent                          # the repository root
ENGINE_DIR       = REPOSITORY_ROOT / "agentic_loop"                # holds v4_engine.py
LOOP_DIR   = (REPOSITORY_ROOT / "agentic_loop")              # the agentic_loop folder (submissions)
CACHE_DIR        = COEFFICIENTS_DIR / "cache" / "far_ejection_reach"

os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")               # engine cache folder of this script
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")     # freeze file of this script
os.environ.setdefault("PK_NPAR", "1")                         # serial: only the data blocks are built, no fold fits
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np                       # noqa: E402

import v4_engine                         # noqa: E402  installs the engine
import core.data.camels_inputs as camels_inputs     # noqa: E402

#####################################################################
# Settings
#####################################################################
HELD_OUT_FITS     = FIGURES_DIR / "bcemu_comparison" / "out" / "rank1_in_domain.npz"
RANK1_SUBMISSION  = LOOP_DIR / "submissions" / "R22_A_combo_k0_Gret.json"
OUTPUT_SUMMARY    = COEFFICIENTS_DIR / "far_ejection_reach_by_suite.json"
DEFICIT_PIVOT     = 0.05                 # D_tilde = D / 0.05, as in rank 1
FAR_SCALE_POWER   = 0.75                 # R_x = D_tilde^(3/4) / k1
RMS_PER_RADIUS    = np.sqrt(6.0)         # <r^2> = 6 R^2 for the profile of Eq. (normalized_profile)
PERCENTILES       = (16, 84)             # the 1-sigma-equivalent range of the reach over boxes


def deficit_of_boxes(blocks, suite, box_rows):
    '''
    Halo baryon deficit D of the given boxes of one suite.

    Parameters
    ----------
    blocks          ::  dict
                        suite -> SuiteBlock of the v4 engine
    suite           ::  str
                        suite name
    box_rows        ::  numpy.ndarray
                        1d int, rows of the boxes in the block

    Returns
    -------
    deficit         :   numpy.ndarray
                        1d float, D = omega_b - f_b of each box
    '''
    block           = blocks[suite]
    number_of_boxes = len(block.y)                     # block.y holds the measured S, one row per box

    # block.obs["D"] is reshaped to (boxes, redshifts); the first column is the z = 0 value
    deficit_all     = np.asarray(block.obs["D"]).reshape(number_of_boxes, -1)[:, 0]     # z = 0 column
    return deficit_all[box_rows]


def far_ejection_reach(deficit, k1):
    '''
    Root-mean-square radius of rank 1's far ejection, sqrt(6) D_tilde^(3/4) / k1.

    Parameters
    ----------
    deficit         ::  numpy.ndarray
                        D of each box
    k1              ::  numpy.ndarray
                        k1 of each box, h Mpc^-1

    Returns
    -------
    reach           :   numpy.ndarray
                        h^-1 Mpc
    '''
    scaled_deficit = deficit / DEFICIT_PIVOT                      # D_tilde
    far_radius     = scaled_deficit ** FAR_SCALE_POWER / k1       # R_x in h^-1 Mpc
    return RMS_PER_RADIUS * far_radius


def main():
    '''
    Compute and save the median reach of the far ejection in each held-out suite.

    Writes OUTPUT_SUMMARY (JSON) and prints one line per suite.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Per-box fits of rank 1 inside the BCemu domain: "vector" is (boxes, 5) over parameter_names in Stage-2
    # coordinates, "at_bound" is (boxes, 3) over the free set {k1, E, A}.
    fits            = np.load(HELD_OUT_FITS, allow_pickle=True)
    parameter_names = list(fits["parameter_names"])
    free_names      = list(fits["free_set"])

    # Build the engine's data blocks for rank 1 (needed only for the deficit D of each box; no fit is run).
    v4_engine.check_engine()
    form = v4_engine.comparison.form_from_submission("T64", RANK1_SUBMISSION, None)
    blocks, _, _ = v4_engine.score_forms.build_blocks(form, v4_engine.config.REDSHIFTS)

    summary = {"source": str(HELD_OUT_FITS.relative_to(REPOSITORY_ROOT)), "units": "k1 in h Mpc^-1, reach in h^-1 Mpc",
               "suites": {}}
    for suite in fits["suite_order"]:
        # the held-out boxes of this suite, their fitted k1 (native h/Mpc) and their deficit D
        suite = str(suite)
        in_suite = fits["suite"] == suite
        k1       = 10.0 ** fits["vector"][in_suite, parameter_names.index("k1")]      # stored as log10
        deficit  = deficit_of_boxes(blocks, suite, fits["box_row"][in_suite])
        reach    = far_ejection_reach(deficit, k1)
        k1_at_bound = fits["at_bound"][in_suite, free_names.index("k1")]

        # medians and the 16-84% range over the boxes of the suite
        low, high = np.percentile(reach, PERCENTILES)
        summary["suites"][suite] = {"n_boxes": int(in_suite.sum()), "median_k1": float(np.median(k1)),
                                    "median_D": float(np.median(deficit)), "median_reach": float(np.median(reach)),
                                    "reach_16_84": [float(low), float(high)],
                                    "share_k1_at_bound": float(k1_at_bound.mean())}
        print(f"{suite:12s} median k1 {np.median(k1):5.2f}, median reach {np.median(reach):4.2f} h^-1 Mpc "
              f"(16-84%: {low:.2f}-{high:.2f}), k1 at a bound in {100 * k1_at_bound.mean():.0f}% of boxes", flush=True)

    OUTPUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
