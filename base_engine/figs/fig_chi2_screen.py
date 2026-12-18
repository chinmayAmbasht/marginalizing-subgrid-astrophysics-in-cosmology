"""Figures of the Stage-0 chi^2 screen (base_engine/chi2_screen.py; P-space engine, no C_disc, V = (1000 Mpc/h)^3).

  chi2_screen_ranking : left, every screened form sorted by mean chi^2_nu (per-suite values as coloured dots);
                        right, new chi^2 rank against the old log Z rank (benchmarks/ranking.json).
  chi2_screen_fits    : the 5 lowest-chi^2 forms that pass G0_U (rows) x held-out suites (columns). Top: P(k) data with
                        +-sigma (C_pred), per-box MAP (solid), P_DMO (dotted), for 3 boxes per suite. Bottom: P_model/P_hydro - 1
                        with the +-sigma_P/P band of the median box.

Here chi^2_nu is the reduced chi^2 of each held-out suite at the per-box MAP under its fold prior, computed with the
engine of base_engine/p_engine/patch.py (C_pred = C_frac / h at V = (1000 Mpc/h)^3). G0_1-3 and G0_U are the engine's
physical checks: G0_1 S -> 0 as k -> 0, G0_2 leading low-k term ~ k^2, G0_3 S bounded as k -> infinity
(core/engine/gate0.py), and G0_U the high-k end step S(9.92) - S(8.67) within the range of the data
(core/engine/g0u_z0.py).

Inputs (written by the screen script base_engine/chi2_screen.py, which is not part of this release; its outputs are
included in base_engine/stage0_chi2/). The screened forms are those of the earlier workshop loop: their keys (T01-T60,
P1-P12) and old ranks are not the trial keys of agentic_loop/.
  base_engine/stage0_chi2/<key>.json      one record per screened form, with the keys read below: "key",
                                          "old_rank", "G0_1_3", "G0_U" (booleans), "chi2_mean" and
                                          "chi2_per_suite" ({suite: value});
  base_engine/stage0_chi2/<key>_fits.npz  for each suite: "<suite>__S_true" and "<suite>__S_map" of shape (3, 16) (three
                                          held-out boxes) and "<suite>__sigma_S" of shape (16,);
and pspace/data/pk_z000_16bins.h5 for P_DMO and P_hydro of those boxes.
The helper dmo_power_of_boxes is also imported by cfit_engine/figs/fig_money_plot_cfit.py; that is the part of this file
the paper's figures use.

Output: base_engine/figs/out/chi2_screen_{ranking,fits}.{pdf,png}
Run (from the repository root):  python base_engine/figs/fig_chi2_screen.py
"""
import json
import sys
from pathlib import Path

# base_engine/ (RUN_DIR) and the repository root (REPOSITORY_ROOT); the root goes first on the import path.
RUN_DIR     = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = RUN_DIR.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import pspace.pk_data as pk_data
import core.common.config as config
import core.data.camels_inputs as camels_inputs
import core.figures.panelspec as panel_style

#####################################################################
# Settings
#####################################################################
SCREEN_DIR       = RUN_DIR / "stage0_chi2"
OUTPUT_DIR       = RUN_DIR / "figs" / "out"
K                = np.asarray(config.K_GRID)          # h/Mpc
NUMBER_OF_SEEDS  = 5                                  # number of forms (rows) drawn in chi2_screen_fits
RESIDUAL_LIMIT   = 0.08                               # y-range of the P/P_hydro - 1 panels
LEGEND_HEIGHT_IN = 0.9                                # inches kept free below the grid for the legend


def load_screen():
    '''
    All finished screen records that passed G0_1-3, sorted by mean chi^2_nu (lowest first).

    Returns
    -------
    records     :   list
                     stage0_chi2/<key>.json contents
    '''
    records = []
    for path in SCREEN_DIR.glob("*.json"):
        if path.name == "candidates.json":               # the candidate list of select_candidates.py, not a record
            continue
        record = json.loads(path.read_text())
        # A record without "chi2_mean" is a form whose screen has not finished (or failed before the chi^2 step).
        if record.get("G0_1_3") and "chi2_mean" in record:
            records.append(record)
    records.sort(key=lambda record: record["chi2_mean"])
    return records


def plot_ranking(records):
    '''
    Left: mean and per-suite chi^2_nu of every form; right: new chi^2 rank against old log Z rank.

    Parameters
    ----------

    records     ::   list
                     screen records sorted by chi^2 mean
    '''
    # One row per form; the figure grows by 0.13 inch per form.
    number_of_forms = len(records)
    figure, (chi2_axis, rank_axis) = plt.subplots(1, 2, figsize=(7.0, 0.13 * number_of_forms + 1.4),
                                                  gridspec_kw={"width_ratios": [1.6, 1]})

    # Left panel: a coloured dot per suite and a black tick at the mean over the four suites.
    for row, record in enumerate(records):
        for suite in config.SUITES:
            chi2_axis.plot(record["chi2_per_suite"][suite], row, "o", ms=3, color=panel_style.SUITE_COLOR[suite], alpha=0.8)
        chi2_axis.plot(record["chi2_mean"], row, "|", ms=8, mew=1.6, color="black")

    # Row labels: form key, its old (log Z) rank, and a flag if it fails the high-k check G0_U.
    labels = []
    for record in records:
        gate_note = "" if record["G0_U"] else "  [G0_U fail]"
        labels.append(f"{record['key']} (old {record['old_rank']}){gate_note}")
    chi2_axis.set_yticks(range(number_of_forms), labels, fontsize=panel_style.FS - 3.5)
    chi2_axis.invert_yaxis()                             # lowest chi^2 at the top
    chi2_axis.set_xscale("log")
    chi2_axis.set_xlabel(r"$\chi^2_\nu$ (per-box MAP, $C_\mathrm{pred}=C_\mathrm{frac}/h$, $V=(1000\,h^{-1}\mathrm{Mpc})^3$)",
                         fontsize=panel_style.FS - 1)
    chi2_axis.grid(axis="x", color="0.9", lw=0.5)

    # Right panel: new rank (position in the chi^2-sorted list, 1 = best) against the old log Z_cross rank.
    old_ranks = np.array([record["old_rank"] for record in records])
    new_ranks = np.arange(1, number_of_forms + 1)
    passes    = np.array([record["G0_U"] for record in records])
    rank_axis.plot(old_ranks[passes], new_ranks[passes], "o", ms=3.5, color="#0072B2", label="passes G0_U")
    rank_axis.plot(old_ranks[~passes], new_ranks[~passes], "x", ms=4, color="#D55E00", label="fails G0_U")
    rank_axis.plot([1, 64], [1, 64], color="0.7", lw=0.6, ls=":")          # the line new rank = old rank
    rank_axis.invert_yaxis()
    rank_axis.set_xlabel(r"old rank (log $Z_\mathrm{cross}$, $C_\mathrm{fv}+C_\mathrm{disc}$)", fontsize=panel_style.FS - 1)
    rank_axis.set_ylabel(r"new rank by $\chi^2_\nu$ mean", fontsize=panel_style.FS - 1)
    rank_axis.legend(fontsize=panel_style.FS - 2, frameon=False, loc="lower right")

    # Legend of the left panel, built from proxy artists (one marker per suite plus the mean tick).
    handles = [Line2D([], [], ls="", marker="o", ms=3, color=panel_style.SUITE_COLOR[suite]) for suite in config.SUITES]
    handles.append(Line2D([], [], ls="", marker="|", ms=8, mew=1.6, color="black"))
    chi2_axis.legend(handles, list(config.SUITES) + ["mean over suites"], fontsize=panel_style.FS - 2.5, frameon=False,
                     loc="lower right")
    figure.tight_layout()
    panel_style.save(figure, OUTPUT_DIR / "chi2_screen_ranking")


def dmo_power_of_boxes(suite, true_suppression):
    '''
    P_DMO and P_hydro of the boxes whose true S equals the given rows (matched exactly in pspace/data/pk_z000_16bins.h5).

    The fits files store only S, not box ids, so each box is identified by its S(k): the LH box whose S differs from
    the given row by less than 1e-12 in every bin (an assertion checks that the match is exact).

    Parameters
    ----------

    suite               ::   str
                             CAMELS suite

    true_suppression    ::   numpy.ndarray
                             array of shape (n_boxes, 16), S of the chosen boxes


    Returns
    -------
    p_dmo, p_hydro      :   numpy.ndarray
                             arrays of shape (n_boxes, 16), in (Mpc/h)^3
    '''
    p_hydro_all, p_dmo_all, suppression_all = pk_data.lh_spectra(suite)
    rows = []
    for target in true_suppression:
        # Largest absolute difference over the 16 bins for every LH box (NaN bins ignored); the best box has ~0.
        distance = np.nanmax(np.abs(suppression_all - target), axis=1)
        rows.append(int(np.nanargmin(distance)))
        assert distance[rows[-1]] < 1e-12, suite
    return p_dmo_all[rows], p_hydro_all[rows]


def plot_fits(records):
    '''
    P(k) and P_model/P_hydro - 1 for the lowest-chi^2 forms that pass G0_U.

    Parameters
    ----------

    records     ::   list
                     screen records sorted by chi^2 mean
    '''
    chosen          = [record for record in records if record["G0_U"]][:NUMBER_OF_SEEDS]
    number_of_forms = len(chosen)
    number_of_suites = len(config.SUITES)

    # Grid of 3 rows per form (P(k) panel : residual panel : thin spacer = 2 : 1 : 0.12) by one column per suite.
    # The top and bottom margins are given in inches and converted to figure fractions.
    figure_height = 1.85 * number_of_forms + LEGEND_HEIGHT_IN + 0.3                   # inches
    figure = plt.figure(figsize=(6.6, figure_height))
    grid   = figure.add_gridspec(3 * number_of_forms, number_of_suites, height_ratios=[2, 1, 0.12] * number_of_forms,
                                 left=0.11, right=0.99, top=1 - 0.25 / figure_height,
                                 bottom=LEGEND_HEIGHT_IN / figure_height, wspace=0.08, hspace=0.0)
    for row, record in enumerate(chosen):
        fits = np.load(SCREEN_DIR / f"{record['key']}_fits.npz")
        for column, suite in enumerate(config.SUITES):
            power_axis    = figure.add_subplot(grid[3 * row, column])
            residual_axis = figure.add_subplot(grid[3 * row + 1, column], sharex=power_axis)

            # Three held-out boxes of this suite: true S, S at the per-box MAP, and the 1-sigma error of S per bin.
            # In P, P_model = P_DMO (1 + S) and the 1-sigma error of P is P_DMO * sigma_S (because dP = P_DMO dS).
            true_S        = fits[f"{suite}__S_true"]               # (3, 16)
            map_S         = fits[f"{suite}__S_map"]                # (3, 16)
            sigma_S       = fits[f"{suite}__sigma_S"]              # (16,)  error of S per bin from C_pred
            p_dmo, p_true = dmo_power_of_boxes(suite, true_S)
            p_map         = p_dmo * (1 + map_S)

            # Box order and shades follow the legend: 10th, 50th and 90th percentile of S near k = 10 h/Mpc,
            # light to dark.
            for box, colour in enumerate(panel_style.BOX_SHADES):
                power_axis.errorbar(K, p_true[box], yerr=p_dmo[box] * sigma_S, fmt="o", ms=1.8, lw=0.6, color=colour, zorder=3)
                power_axis.plot(K, p_map[box], color=colour, lw=1.1, zorder=4)
                power_axis.plot(K, p_dmo[box], color="0.55", lw=0.6, ls=":", zorder=1)
                residual_axis.plot(K, p_map[box] / p_true[box] - 1, color=colour, lw=1.1, zorder=4)

            # Grey band: +-sigma_P / P_hydro of the median box (index 1).
            band = p_dmo[1] * sigma_S / p_true[1]
            residual_axis.fill_between(K, -band, band, color="0.85", lw=0, zorder=0)
            residual_axis.axhline(0, color="0.5", lw=0.4, ls=":")
            power_axis.text(0.04, 0.05, rf"$\chi^2_\nu=${record['chi2_per_suite'][suite]:.0f}",
                            transform=power_axis.transAxes, fontsize=panel_style.FS - 2, color="0.25")

            # Axes: log k for both panels, log P in (Mpc/h)^3 for the top one; tick labels only on the outer panels.
            for axis in (power_axis, residual_axis):
                axis.set_xscale("log")
                axis.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
                axis.minorticks_off()
            power_axis.set_yscale("log")
            power_axis.set_ylim(1.5, 2e3)
            residual_axis.set_ylim(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
            residual_axis.set_yticks([-0.05, 0.0, 0.05])
            power_axis.tick_params(labelbottom=False)
            if row == 0:
                power_axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
            if row == number_of_forms - 1:
                residual_axis.set_xlabel(panel_style.K_LABEL)
            else:
                residual_axis.tick_params(labelbottom=False)
            if column == 0:
                power_axis.set_ylabel(f"{record['key']} (old {record['old_rank']})\n" + r"$P(k)\ [h^{-3}\mathrm{Mpc}^3]$",
                                      fontsize=panel_style.FS - 1)
                residual_axis.set_ylabel(r"$P/P_\mathrm{hydro}-1$", fontsize=panel_style.FS - 2)
            else:
                power_axis.tick_params(labelleft=False)
                residual_axis.tick_params(labelleft=False)

    # Shared legend below the grid, from proxy artists: the three boxes, P_DMO, and the grey error band.
    handles = [Line2D([], [], color=colour, lw=1.1, marker="o", ms=2.5) for colour in panel_style.BOX_SHADES]
    handles += [Line2D([], [], color="0.55", lw=0.6, ls=":"), plt.Rectangle((0, 0), 1, 1, fc="0.85", lw=0)]
    labels = [f"held-out box, {percentile}th pct of $\\mathcal{{S}}(k\\simeq10)$: data, per-box MAP" for percentile in (10, 50, 90)]
    labels += [r"$P_\mathrm{DMO}$ of the box", r"$\pm\sigma_P/P$ ($V=(1000\,h^{-1}\mathrm{Mpc})^3$, no $C_\mathrm{disc}$)"]
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0),
                  fontsize=panel_style.FS - 1.5, columnspacing=1.2, handlelength=1.8)
    panel_style.save(figure, OUTPUT_DIR / "chi2_screen_fits")


def main():
    '''
    Load the finished screen records and draw both figures.

    Returns
    -------
    None
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel_style.style()                                   # LaTeX labels, serif font, the shared font sizes
    records = load_screen()
    print(f"{len(records)} forms screened")
    plot_ranking(records)
    plot_fits(records)
    print("wrote", OUTPUT_DIR)


if __name__ == "__main__":
    main()
