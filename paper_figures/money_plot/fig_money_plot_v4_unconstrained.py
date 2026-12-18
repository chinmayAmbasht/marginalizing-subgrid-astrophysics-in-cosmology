"""PRX money plot (fig:money_plot) with unconstrained symbolic regression next to halo-model symbolic regression.

This is the money plot of the paper (the "held-out SIMBA prediction" of the README table): one held-out SIMBA box with
rank 1, the van Daalen+20 refit, halo-model symbolic regression (C_c10) and the best unconstrained symbolic regression
equation (U_c18), each at its per-box MAP, and in the lower panel the fractional error P_model/P_hydro - 1 over all
918 SIMBA boxes.

Runs paper_figures/money_plot/fig_money_plot_v4.py unchanged, with:
    inputs     the multistart predictions and bands of T64, VD and C_c10 (results/multistart_fits, equal to the
               paper's figure inputs to 0.01 in L_MAP), and those of U_c18 (the unconstrained PySR equation with the
               highest log Z_cross, b_1 marginalized) from a separate multistart run with the same code
               (results/unconstrained_multistart), which reproduces the losses of the main multistart run to 1e-4
    output     the money_plot folder: the v3 renderer reuses the highest rendition number (money_plot_vNN_<style>),
               so the new PNG and .py are renamed with the suffix _unconstrained_sr and never replace the
               three-equation rendition; the wrapper's input files go to money_plot/inputs_unconstrained/; with
               --paper <pdf> the PDF goes to the paper
    staging    the inputs are linked from results/ into inputs_unconstrained/merged_out/ on every run
    style      U_c18 gets its own colour (Tol muted teal #44AA99: CIEDE2000 >= 16.9 against every colour of the
               figure for normal, protan, deutan and tritan vision; Tol vibrant cyan merged with the C_fv band),
               open down-triangles and a legend entry; the v3 script lists only the van Daalen and constrained SR
               labels in its legend, so the legend call is extended

Inputs : results/multistart_fits/{predictions,money_plot_bands}/<key>__gaussian__<R>.npz (T64, VD, C_c10) and
         results/unconstrained_multistart/{predictions,money_plot_bands}/U_c18__gaussian__b1.npz, linked into
         inputs_unconstrained/merged_out/ (symbolic links), plus the inputs fig_money_plot_v4.py reads itself.
Output : paper_figures/money_plot/money_plot_vNN_<style>_unconstrained_sr.{png,py} (the .py is a copy of
         fig_money_plot_v4.py), and the PDF with --paper <pdf>.
Run (from the repository root):
    PYTHONPATH=.:base_engine/figs:cfit_engine/figs \
        python paper_figures/money_plot/fig_money_plot_v4_unconstrained.py [--paper <pdf>]
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.figure
from matplotlib.lines import Line2D

sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Paths
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                              # the repository root
WRAPPER_SCRIPT       = REPOSITORY_ROOT / "paper_figures" / "money_plot" / "fig_money_plot_v4.py"
MULTISTART_OUTPUT    = REPOSITORY_ROOT / "results" / "multistart_fits"                 # T64, VD, C_c10
UNCONSTRAINED_OUTPUT = REPOSITORY_ROOT / "results" / "unconstrained_multistart"        # U_c18, multistart
FIGURE_DIR           = Path(__file__).resolve().parent
INPUT_DIR            = FIGURE_DIR / "inputs_unconstrained"
MERGED_OUTPUT        = INPUT_DIR / "merged_out"                # predictions/ and money_plot_bands/ links

#####################################################################
# The added model
#####################################################################
UNCONSTRAINED_LABEL   = "PySR (unconstrained)"                  # the v3 label: key of the style and marker tables
UNCONSTRAINED_MODEL   = {"key": "U_c18", "label": UNCONSTRAINED_LABEL, "marginalized": ["b1"]}
UNCONSTRAINED_STYLE   = {"color": "#44AA99", "ls": "-", "lw": 2.0}    # Tol muted teal
UNCONSTRAINED_MARKER  = "v"                                     # down-triangle (drawn open)
UNCONSTRAINED_DISPLAY = r"Unconstrained SR ($b_1$ marg.)"       # legend name
RENDITION_SUFFIX      = "_unconstrained_sr"
MULTISTART_KEYS          = ("T64", "VD", "C_c10")               # models read from MULTISTART_OUTPUT


def merge_inputs(models):
    '''
    Link the predictions and bands of every model into one folder, as the wrapper reads them from one output folder.

    For every model and for both subfolders (predictions/, money_plot_bands/), a symbolic link
    MERGED_OUTPUT/<folder>/<key>__gaussian__<R>.npz points to the file in MULTISTART_OUTPUT (T64, VD, C_c10) or in
    UNCONSTRAINED_OUTPUT (U_c18). An existing link or file of that name is replaced.

    Parameters
    ----------

    models          ::   list
                         entries of the wrapper's MODELS (key, label, marginalized)
    '''
    for folder in ("predictions", "money_plot_bands"):
        (MERGED_OUTPUT / folder).mkdir(parents=True, exist_ok=True)
        for model in models:
            source_root = MULTISTART_OUTPUT if model["key"] in MULTISTART_KEYS else UNCONSTRAINED_OUTPUT
            set_name    = "+".join(model["marginalized"]) or "none"
            file_name   = f"{model['key']}__gaussian__{set_name}.npz"
            link        = MERGED_OUTPUT / folder / file_name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(source_root / folder / file_name)


def load_wrapper():
    '''
    Import the v4 money-plot wrapper, fig_money_plot_v4.py, as a module straight from WRAPPER_SCRIPT (its main() does
    not run on import).

    Returns
    -------
    module          :   module
                         fig_money_plot_v4
    '''
    specification = importlib.util.spec_from_file_location("fig_money_plot_v4", WRAPPER_SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def add_unconstrained_to_legend():
    '''
    Append the unconstrained SR entry to the model legend of the v3 script (the legend whose labels name
    marginalized coefficients).

    The entry is an open down-triangle in UNCONSTRAINED_STYLE, inserted after the last adapted-fit label (those
    contain "marg.") and before the zero-shot and random-forest entries. fig_money_plot_v4.py's main() wraps
    Figure.legend once more afterwards (two columns), so at drawing time the two-column change is applied first and
    this insertion second.
    '''
    original_legend = matplotlib.figure.Figure.legend

    def legend_with_unconstrained(figure, handles=None, labels=None, *arguments, **keyword_arguments):
        is_model_legend = labels is not None and any("marg." in str(label) for label in labels)
        if is_model_legend and UNCONSTRAINED_DISPLAY not in labels:   # the wrapper sets ncol = 2 before this call
            proxy = Line2D([], [], marker=UNCONSTRAINED_MARKER, ms=8, markerfacecolor="white",
                           markeredgecolor=UNCONSTRAINED_STYLE["color"], **UNCONSTRAINED_STYLE)
            handles = list(handles)
            labels  = list(labels)
            insert_at = sum(1 for label in labels if "marg." in label)   # after the adapted fits, before the forest
            handles.insert(insert_at, proxy)
            labels.insert(insert_at, UNCONSTRAINED_DISPLAY)
        return original_legend(figure, handles, labels, *arguments, **keyword_arguments)

    matplotlib.figure.Figure.legend = legend_with_unconstrained


def name_rendition():
    '''
    Rename the rendition just written (the newest money_plot_vNN_<style>.png and its .py copy) with RENDITION_SUFFIX.

    Renditions that already carry the suffix are skipped, so an earlier unconstrained rendition is never picked as
    "the newest"; renaming replaces an existing file of the new name.
    '''
    renditions = [png for png in FIGURE_DIR.glob("money_plot_v*.png") if not png.stem.endswith(RENDITION_SUFFIX)]
    newest_png = max(renditions, key=lambda png: png.stat().st_mtime)
    for written in (newest_png, newest_png.with_suffix(".py")):
        if written.exists():
            written.replace(written.with_name(f"{written.stem}{RENDITION_SUFFIX}{written.suffix}"))
            print("renamed", written.name, "with", RENDITION_SUFFIX)


def main():
    '''
    Point the wrapper at the merged inputs, add the model and its style, and draw the figure (--paper passes through).
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Add the fourth model and redirect the wrapper's inputs to inputs_unconstrained/ (its module globals are read
    # at call time, so setting them before wrapper.main() is enough).
    wrapper = load_wrapper()
    wrapper.MODELS          = wrapper.MODELS + [UNCONSTRAINED_MODEL]
    wrapper.ANALYSIS_OUT_DIR = MERGED_OUTPUT
    wrapper.FIGURE_DIR      = FIGURE_DIR
    wrapper.INPUT_DIR       = INPUT_DIR
    wrapper.BANDS_DIR       = wrapper.INPUT_DIR / "bands"
    wrapper.PREDICTION_FILE = wrapper.INPUT_DIR / "money_plot_predictions.npz"
    wrapper.SUMMARY_FILE    = wrapper.INPUT_DIR / "money_plot_predictions.json"
    wrapper.SURVEY_BAND_FILE = wrapper.INPUT_DIR / "c_survey_band.npz"
    wrapper.DISPLAY_NAME[UNCONSTRAINED_LABEL] = UNCONSTRAINED_DISPLAY
    wrapper.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    merge_inputs(wrapper.MODELS)                # link the four models' inputs from results/ into MERGED_OUTPUT

    # Give the new label a line style and marker in the v3 script, by wrapping the wrapper's module loader.
    original_loader = wrapper.load_v3_figure_module

    def loader_with_unconstrained_style():
        '''
        The wrapper's v3 module loader, plus the style and marker of the unconstrained SR curve.

        Returns
        -------
        module          :   module
                             the v3 money-plot script with v4 settings and the added style
        '''
        module = original_loader()
        module.STYLE_OF_LABEL[UNCONSTRAINED_LABEL]  = dict(UNCONSTRAINED_STYLE)
        module.MARKER_OF_LABEL[UNCONSTRAINED_LABEL] = UNCONSTRAINED_MARKER
        return module

    # Draw, then rename the new rendition so that it does not replace the three-equation one.
    wrapper.load_v3_figure_module = loader_with_unconstrained_style
    add_unconstrained_to_legend()
    wrapper.main()
    name_rendition()


if __name__ == "__main__":
    main()
