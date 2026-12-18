"""
Summary and held-out fits figure of the literature comparison: rank 1 against the van Daalen+20 refit and BCemu, and the toy model of Sec. V B.

Reads out/rank1_in_domain.npz, out/vandaalen_in_domain.npz (fit_engine_form_in_domain.py T64, VD) and
out/bcemu_in_domain.npz (fit_bcemu_in_domain.py) and out/toy_v2_in_domain.npz (fit_engine_form_in_domain.py TOYV2):
the same 2939 boxes with Omega_b/Omega_m inside BCemu's domain,
3 coefficients free per box in each model, the others at the median of the training-box fits of each fold, no prior.

Writes:
  out/comparison_summary.json    per suite and pooled: boxes, mean and median whitened loss (adapted and zero-shot),
                                 median fractional rms error, share of fits at a bound, and the share of boxes where
                                 rank 1 has the lower loss (and rms) than each other model
  inputs/<row>.npz, <row>.json   the staged inputs of the figure, one pair per model (see stage_inputs)
  heldout_fits_literature.png    the paper's held-out fits layout (cfit_engine/figs/heldout_fits/
                                 fig_heldout_fits_cfit.py, imported, not edited): rows rank 1, the toy model,
                                 van Daalen+20 and BCemu, columns the
                                 held-out suites, three boxes per panel (10th, 50th and 90th percentiles of S at
                                 k = 9.92 h/Mpc among the in-domain boxes), adapted fit solid and the suite's mean L_fit
                                 in the corner; the v3 script's zero-shot curves and L_0 are removed after drawing

  with --paper <pdf>: the same figure as a 500-dpi PDF through pgf

Losses: L_fit is the whitened loss r^T C^-1 r of the adapted fit (3 coefficients fitted to the box), and L_0 that of
the zero-shot prediction (every coefficient at the fold median), with r = S_model - S on the 16 k bins and C the
box's likelihood covariance. Both are dimensionless chi^2 values.

This figure is the "van Daalen+20 and BCemu comparison (appendix)" of the README table.
Run (from the repository root):  python3 paper_figures/bcemu_comparison/compare_literature.py [--paper <pdf>]
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Paths and settings
#####################################################################
COMPARISON_DIR    = Path(__file__).resolve().parent
REPOSITORY_ROOT       = COMPARISON_DIR.parents[1]                                          # the repository root
V3_FIGURE_SCRIPT  = REPOSITORY_ROOT / "cfit_engine" / "figs" / "heldout_fits" / "fig_heldout_fits_cfit.py"
OUT_DIR           = COMPARISON_DIR / "out"                                             # the per-model fit outputs
INPUT_DIR         = COMPARISON_DIR / "inputs"                                          # staged inputs of the figure
SUMMARY_FILE      = OUT_DIR / "comparison_summary.json"
OUTPUT_PNG        = COMPARISON_DIR / "heldout_fits_literature.png"
REVIEW_DPI        = 200                    # dpi of the PNG for checking by eye
PAPER_DPI         = 500                    # every paper figure at 500 dpi
PERCENTILES       = (10, 50, 90)           # of S at the last k node, as the paper's held-out fits figure
LAST_BIN          = -1                     # k = 9.92 h/Mpc
# row id, input file, row name, number of coefficients p, free set (in the v3 script's coefficient names)
MODELS = [{"label": "rank1",     "row": "rank1_3free",     "file": "rank1_in_domain.npz",     "name": r"Rank 1",
           "n_coeff": 5, "marginalized": ["k1", "E", "A"]},
          # toy model, Eq. (toy_model): its fit frees the toy's k1, E, A (R_far, -phi, a in the paper's symbols)
          {"label": "toy",       "row": "toy_3free",       "file": "toy_v2_in_domain.npz",    "name": "Toy model",
           "n_coeff": 5, "marginalized": ["toy_R_far", "toy_phi", "toy_a"]},
          {"label": "vandaalen", "row": "vandaalen_3free", "file": "vandaalen_in_domain.npz", "name": "van Daalen+20 (refit)",
           "n_coeff": 5, "marginalized": ["b", "C", "A"]},
          {"label": "bcemu",     "row": "bcemu_3free",     "file": "bcemu_in_domain.npz",     "name": "BCemu",
           "n_coeff": 7, "marginalized": ["log10Mc", "thej", "deta"]}]
# the paper's symbols for BCemu's parameters (Appendix app:cfv)
EXTRA_SYMBOLS = {"log10Mc": r"\log_{10}M_\mathrm{c}", "thej": r"\theta_\mathrm{ej}", "deta": r"\delta_\eta",
                 # the toy model's symbols of Sec. V B, kept apart from rank 1's k_1, E, A
                 "toy_R_far": r"R_\mathrm{far}", "toy_phi": r"\phi", "toy_a": "a"}
# inches below the bottom row for the k-axis labels and the two-line legend; the v3 margin (0.55 in plus 4% of the
# figure height) is sized for five rows and lets the legend overlap the axis labels with three
BOTTOM_MARGIN_IN = 0.75
LEGEND_RENAMES   = {"adapted (per-box MAP)": "adapted (3 coefficients fitted per box)"}   # no prior here
ZERO_SHOT_STYLE  = "--"                       # line style of the v3 script's zero-shot curves
ZERO_SHOT_LABEL  = "zero-shot (prior mean)"   # their legend entry


def fractional_rms(prediction, truth):
    '''
    Root-mean-square over k of the fractional error of P, (S_model - S)/(1 + S), per box.

    Since P_hydro = (1 + S) P_DMO, the fractional error of the predicted hydro power spectrum is
    P_model / P_hydro - 1 = (1 + S_model) / (1 + S) - 1 = (S_model - S) / (1 + S).

    Parameters
    ----------

    prediction      ::   numpy.ndarray
                         array of shape (boxes, 16), S_model on the 16 k bins

    truth           ::   numpy.ndarray
                         array of shape (boxes, 16), measured S


    Returns
    -------
    rms             :   numpy.ndarray
                         1d array (boxes,), dimensionless
    '''
    fractional_error = (prediction - truth) / (1 + truth)                # (boxes, 16)
    return np.sqrt(np.mean(fractional_error ** 2, axis=1))


def statistics_of(selection, data_of_label):
    '''
    Comparison statistics over a selection of boxes.

    Parameters
    ----------

    selection       ::   numpy.ndarray
                         1d array of bool over the boxes

    data_of_label   ::   dict
                         model label -> output of its fit script (rank1 first)


    Returns
    -------
    statistics      :   dict
                         boxes; per model mean and median L_fit and L_0, median fractional rms (adapted, zero-shot),
                         share at a bound; per other model, the share of boxes where rank 1 has the lower loss and the
                         lower rms
    '''
    # Per model: loss and rms statistics of the adapted fit ("loss", "prediction") and of the zero-shot prediction
    # ("zero_shot_loss", "zero_shot"); a fit counts as "at a bound" if any of its free coefficients is.
    statistics = {"boxes": int(np.sum(selection))}
    rms_of     = {}
    for label, data in data_of_label.items():
        truth          = data["truth"][selection]
        rms_of[label]  = fractional_rms(data["prediction"][selection], truth)
        zero_shot_rms  = fractional_rms(data["zero_shot"][selection], truth)
        statistics[label] = {"L_fit_mean":          float(np.mean(data["loss"][selection])),
                             "L_fit_median":        float(np.median(data["loss"][selection])),
                             "L_0_mean":            float(np.mean(data["zero_shot_loss"][selection])),
                             "L_0_median":          float(np.median(data["zero_shot_loss"][selection])),
                             "rms_median":          float(np.median(rms_of[label])),
                             "rms_zero_shot_median": float(np.median(zero_shot_rms)),
                             "at_bound_share":      float(np.mean(data["at_bound"][selection].any(axis=1)))}

    # Head-to-head against rank 1, box by box (the boxes are the same in every model, checked in main).
    rank1_losses = data_of_label["rank1"]["loss"][selection]
    for label, data in data_of_label.items():
        if label == "rank1":
            continue
        statistics[label]["rank1_lower_loss_share"] = float(np.mean(rank1_losses < data["loss"][selection]))
        statistics[label]["rank1_lower_rms_share"]  = float(np.mean(rms_of["rank1"] < rms_of[label]))
    return statistics


def representative_positions(data, suite):
    '''
    Positions of the in-domain boxes of one suite closest to the 10th, 50th and 90th percentiles of S at the last k
    node (strongest suppression first), the rule of the paper's held-out fits figure.

    Parameters
    ----------

    data            ::   numpy.lib.npyio.NpzFile
                         output of one fit script

    suite           ::   str
                         held-out suite


    Returns
    -------
    positions       :   list of int
                         indices into the arrays of data
    '''
    in_suite        = np.where(data["suite"] == suite)[0]
    last_bin_values = data["truth"][in_suite, LAST_BIN]                  # S at k = 9.92 h/Mpc per box of the suite

    # S is negative (suppression), so the 10th percentile is the most suppressed of the three boxes
    positions = []
    for percentile in PERCENTILES:
        target  = np.percentile(last_bin_values, percentile)
        closest = int(np.argmin(np.abs(last_bin_values - target)))
        positions.append(int(in_suite[closest]))
    return positions


def stage_inputs(model, data, suite_order):
    '''
    Write one model's arrays and summary in the format of the v3 held-out fits script (npz: k, <suite>__rows, __truth,
    __zs, __map; json: key, rank, name, n_coeff, marginalized, per-suite L_zero and L_map as suite means).

    The npz holds, per suite, the three representative boxes: their rows in the engine's suite block, the measured S,
    the zero-shot prediction ("zs") and the adapted fit ("map"), each of shape (3, 16). The suite-mean losses in the
    json run over every in-domain box of the suite, not only the three drawn.

    Parameters
    ----------

    model           ::   dict
                         entry of MODELS

    data            ::   numpy.lib.npyio.NpzFile
                         output of the model's fit script

    suite_order     ::   list of str
                         the held-out suites
    '''
    arrays = {"k": data["k"]}
    suites = {}
    for suite in suite_order:
        positions = representative_positions(data, suite)
        in_suite  = data["suite"] == suite
        arrays[f"{suite}__rows"]  = data["box_row"][positions]
        arrays[f"{suite}__truth"] = data["truth"][positions]                 # (3, 16)
        arrays[f"{suite}__zs"]    = data["zero_shot"][positions]
        arrays[f"{suite}__map"]   = data["prediction"][positions]
        suites[suite] = {"L_zero": float(np.mean(data["zero_shot_loss"][in_suite])),
                         "L_map":  float(np.mean(data["loss"][in_suite]))}

    # one npz and one json per model, named by its row id
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(INPUT_DIR / f"{model['row']}.npz", **arrays)
    summary = {"key": model["row"], "rank": None, "name": model["name"], "n_coeff": model["n_coeff"],
               "marginalized": model["marginalized"], "suites": suites}
    (INPUT_DIR / f"{model['row']}.json").write_text(json.dumps(summary, indent=1))


def load_v3_figure_module():
    '''
    Import the v3 held-out fits script as a module and point it at the staged inputs.

    Its FITS_DIR (where draw_figure reads <key>.npz and <key>.json) is redirected to INPUT_DIR, and the LaTeX symbols
    of the BCemu and toy-model coefficients are added to its SYMBOL_OF_NAME table.

    Returns
    -------
    module          :   module
                         fig_heldout_fits_cfit.py reading INPUT_DIR
    '''
    specification = importlib.util.spec_from_file_location("fig_heldout_fits_cfit", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.FITS_DIR = INPUT_DIR
    module.SYMBOL_OF_NAME.update(EXTRA_SYMBOLS)
    return module


def remove_zero_shot(figure, figure_module):
    '''
    Remove what the v3 script draws for the zero-shot prediction (the dashed curves, the L_0 line of each corner
    text and the legend entry) and relabel the adapted line, since these fits have no prior; the legend is redrawn
    with the v3 placement.

    Parameters
    ----------

    figure          ::   matplotlib.figure.Figure
                         the drawn figure

    figure_module   ::   module
                         the v3 held-out fits script (for its panel style)
    '''
    # In every panel: drop the dashed zero-shot curves, and keep only the first line of the corner text.
    for axis in figure.axes:
        for line in list(axis.get_lines()):
            if line.get_linestyle() == ZERO_SHOT_STYLE:
                line.remove()
        for text in axis.texts:
            first_line = text.get_text().split("\n")[0]
            text.set_text(first_line)                  # keeps L_MAP, drops L_0

    # Rebuild the figure legend without the zero-shot entry and with the adapted entry renamed.
    old_legend = figure.legends[0]
    handles    = []
    labels     = []
    for handle, text in zip(old_legend.legend_handles, old_legend.get_texts()):
        label = text.get_text()
        if label == ZERO_SHOT_LABEL:
            continue
        handles.append(handle)
        labels.append(LEGEND_RENAMES.get(label, label))
    old_legend.remove()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.56, -0.005),
                  fontsize=figure_module.panel_style.FS - 1, columnspacing=1.5, handlelength=1.8)


def make_room_for_legend(figure):
    '''
    Raise the bottom row so that the legend sits below the k-axis labels.

    Parameters
    ----------

    figure          ::   matplotlib.figure.Figure
                         the drawn figure
    '''
    # subplots_adjust takes the bottom margin as a fraction of the figure height
    figure_height_in = figure.get_figheight()
    figure.subplots_adjust(bottom=BOTTOM_MARGIN_IN / figure_height_in)


def main():
    '''
    Compare the models, write the summary, stage the inputs and draw the figure.

    Command-line option: --paper <pdf> also saves the figure as a PDF at PAPER_DPI through pgf.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Load the four fit outputs and check that they cover the same boxes with the same data.
    data_of_label = {}
    for model in MODELS:
        data_of_label[model["label"]] = np.load(OUT_DIR / model["file"])
    rank1 = data_of_label["rank1"]
    for label, data in data_of_label.items():
        assert np.array_equal(rank1["box_index"], data["box_index"]), f"{label}: the runs must use the same boxes"
        assert np.allclose(rank1["truth"], data["truth"])
    suite_order = [str(suite) for suite in rank1["suite_order"]]

    # Statistics per held-out suite and pooled over all in-domain boxes, saved as JSON.
    summary = {"boxes": "Omega_b/Omega_m in [0.10, 0.25], every suite",
               "fold_rule": "median of the all-free fits of the training boxes", "prior": "none",
               "free": {label: list(data["free_set"]) for label, data in data_of_label.items()}, "suites": {}}
    for suite in suite_order:
        summary["suites"][suite] = statistics_of(rank1["suite"] == suite, data_of_label)
    summary["suites"]["pooled"] = statistics_of(np.ones(len(rank1["loss"]), bool), data_of_label)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.write_text(json.dumps(summary, indent=1))

    # Print a short table per model.
    for label in data_of_label:
        print(f"== {label}: L_fit mean / median, L_0 mean, rms median (%), rank 1 lower loss")
        for suite, values in summary["suites"].items():
            model_values = values[label]
            share        = model_values.get("rank1_lower_loss_share")
            share_text   = "" if share is None else f"  rank 1 lower on {100 * share:.0f}%"
            print(f"  {suite:12s} n {values['boxes']:4d}  L_fit {model_values['L_fit_mean']:7.2f} /"
                  f" {model_values['L_fit_median']:6.2f}  L_0 {model_values['L_0_mean']:7.1f}"
                  f"  rms {100 * model_values['rms_median']:5.2f}{share_text}")

    # Stage the inputs, draw the figure with the v3 script (one row per model), then strip its zero-shot elements.
    for model in MODELS:
        stage_inputs(model, data_of_label[model["label"]], suite_order)
    figure_module = load_v3_figure_module()
    figure        = figure_module.draw_figure([model["row"] for model in MODELS], figure_module.colors.scheme(None))
    remove_zero_shot(figure, figure_module)
    make_room_for_legend(figure)
    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    print(OUTPUT_PNG)

    # Paper version: the same figure through pgf (PGF_SETTINGS of the v3 script keep proper minus signs).
    if "--paper" in sys.argv:
        paper_path = Path(sys.argv[sys.argv.index("--paper") + 1])
        with mpl.rc_context(figure_module.PGF_SETTINGS):
            figure.savefig(paper_path, dpi=PAPER_DPI, bbox_inches="tight", backend="pgf")
        print(paper_path)
    plt.close(figure)


if __name__ == "__main__":
    main()
