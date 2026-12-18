"""PRX appendix figure for the v4 run: the
two covariances of C_fit = C_fv,j / h + V_bcemu, per suite.  (Hartlap factor h is written alpha_H in the paper and figure labels)

The layout and helpers are those of ctol/figs/fig_covariances_survey.py (the current appendix figure), which is
imported, not edited. What changes is the survey term:
    C_survey (v3)  LSST Y10 covariance of P / P_hydro - 1 with free band amplitudes, mapped to S per suite with
                   diag(1 + S_bar_j); so the dashed curves differed by suite
    V_bcemu  (v4)  LSST Y10 covariance of S restricted to the 3-parameter BCemu family, flat priors on the emulator
                   domain (V_bcemu_flat of vbcemu/out/v_bcemu.npz); a covariance of the absolute
                   residual of S, the same for every suite and box (agentic_loop/v4_engine.py)

The two terms (README.md and the paper):
    C_fv,j         finite-volume covariance of S(k) = P_hydro/P_DMO - 1 in suite j, estimated from the 27
                   cosmic-variance (CV) boxes of that suite, which share one set of parameters and differ only in
                   their initial conditions (finite_volume_loss/Lcorr.py, cfv, which calls the estimator of
                   core/engine/cov.py)
    h              Hartlap factor (27 - 16 - 2) / (27 - 1) for 27 boxes and 16 k bins; dividing by h < 1 widens C_fv,j
                   to correct the bias of the inverse of a covariance estimated from few samples
    V_bcemu        written C_survey in the paper and in this figure's labels; built by vbcemu/build_v_bcemu.py
Both are 16 x 16 matrices over the 16 k nodes (h/Mpc) of S; S is dimensionless, so the standard deviations are too.

Panels:
    top row        correlation matrix of C_fv,j / h per suite (unchanged from the v3 figure)
    bottom left    correlation matrix of V_bcemu
    bottom right   standard deviation per k bin: sqrt(diag C_fv,j / h) per suite (solid) and sqrt(diag V_bcemu) (dashed,
                   one curve)

Inputs: vbcemu/out/v_bcemu.npz (V_bcemu_flat) and the processed CAMELS CV data of each suite (through
finite_volume_loss/Lcorr.py, read by the imported v3 script).
Printed: the numbers the appendix text quotes (diagonal ranges, correlations, rank, ratio of the two terms per suite).
Output: paper_figures/covariances/covariances_vbcemu.png (review); with --paper also the paper PDF,
        through pdflatex (pgf backend) so the minus signs survive, at 500 dpi.
Run (from the repository root):  python paper_figures/covariances/fig_covariances_vbcemu.py [--paper <pdf path>]
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]                   # repository root
V3_FIGURE_SCRIPT = REPOSITORY_ROOT / "ctol" / "figs" / "fig_covariances_survey.py"
V_BCEMU_FILE     = REPOSITORY_ROOT / "vbcemu" / "out" / "v_bcemu.npz"
V_BCEMU_NAME     = "V_bcemu_flat"                  # flat priors on the BCemu emulator domain
OUTPUT_PNG       = Path(__file__).resolve().parent / "covariances_vbcemu.png"
REVIEW_DPI       = 200
LARGE_SCALE_K    = 1.4                              # h/Mpc, the appendix quotes the ratio of the two terms above it
SURVEY_LABEL     = r"$C_\mathrm{survey}$"              # the paper's symbol for V_bcemu


def load_v3_figure_module():
    '''
    Import the v3 appendix figure script as a module, for its helpers and style (the script itself is not run).

    The script is loaded from its file path (it is not on the import path). Its helpers used here: config (K_GRID,
    SUITES), panel_style, correlated_loss.cfv, HARTLAP, TICK_BINS, K_AXIS_LABEL, correlation_of, draw_correlation,
    print_summary, PGF_SETTINGS and PAPER_DPI.

    Returns
    -------
    module          :   module
                         ctol/figs/fig_covariances_survey.py
    '''
    specification = importlib.util.spec_from_file_location("fig_covariances_survey", V3_FIGURE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def load_v_bcemu():
    '''
    The survey covariance of the v4 run.

    Returns
    -------
    covariance      :   numpy.ndarray
                         array of shape (16, 16), covariance of the absolute residual of S
    '''
    with np.load(V_BCEMU_FILE) as stored:
        covariance = np.array(stored[V_BCEMU_NAME])
    return covariance


def print_appendix_numbers(figure_module, survey, finite_volume_of_suite, k_values):
    '''
    Print the numbers the appendix text quotes.

    For V_bcemu: its variance range, its standard deviation per k node (times 100), the spread of its
    correlations and its numerical rank. For each suite: the summary of C_fv,j / h and the ratio of the diagonals of
    the two terms per k node, which shows where the survey term dominates.

    Parameters
    ----------
    figure_module           ::   module
                                 the v3 figure script (for print_summary and the suite names)

    survey                  ::   numpy.ndarray
                                 V_bcemu, array of shape (16, 16)

    finite_volume_of_suite  ::   dict
                                 suite -> C_fv,j / h, array of shape (16, 16)

    k_values                ::   numpy.ndarray
                                 1d array of the 16 k nodes, h/Mpc
    '''
    # standard deviations, correlation matrix and its off-diagonal entries (16 * 15 of them)
    survey_sigma       = np.sqrt(np.diag(survey))
    survey_correlation = survey / np.outer(survey_sigma, survey_sigma)
    off_diagonal       = survey_correlation[~np.eye(len(survey), dtype=bool)]

    # numerical rank: number of eigenvalues above 1e-10 of the largest (eigvalsh: the matrix is symmetric); with the
    # stored V_bcemu_flat this is 3, the number of BCemu parameters
    eigenvalues        = np.linalg.eigvalsh(survey)
    numerical_rank     = int(np.sum(eigenvalues > 1e-10 * eigenvalues.max()))
    large_scale        = k_values >= LARGE_SCALE_K       # boolean mask over the 16 k nodes

    print(f"V_bcemu: variance {np.diag(survey).min():.2e} (k={k_values[np.argmin(np.diag(survey))]:.2f}) "
          f"to {np.diag(survey).max():.2e} (k={k_values[np.argmax(np.diag(survey))]:.2f})")
    print(f"V_bcemu: sigma per k [%]: {np.round(100 * survey_sigma, 2).tolist()}")
    print(f"V_bcemu: correlation median off-diagonal {np.median(off_diagonal):.2f}, min {off_diagonal.min():.2f}, "
          f"max {off_diagonal.max():.2f}; numerical rank {numerical_rank}")
    print(f"V_bcemu: correlation of neighbouring bins {np.round(np.diag(survey_correlation, 1), 2).tolist()}")

    # per suite: the finite-volume term, and how the survey term compares with it at each k node
    for suite, finite_volume in finite_volume_of_suite.items():
        figure_module.print_summary(suite, finite_volume, "C_fv/h")
        ratio = np.diag(survey) / np.diag(finite_volume)                  # V_bcemu over C_fv,j / h, per k node
        print(f"{suite:12s} diag V_bcemu / diag C_fv/h: {np.round(ratio, 2).tolist()}")
        print(f"{'':12s} V larger at {int(np.sum(ratio > 1))} of 16 nodes; k >= {LARGE_SCALE_K}: "
              f"{ratio[large_scale].min():.2f} to {ratio[large_scale].max():.2f}")


def draw_figure(figure_module, survey, finite_volume_of_suite, k_values):
    '''
    Draw the correlation matrices and the standard deviations, in the layout of the v3 appendix figure.

    Parameters
    ----------
    figure_module           ::   module
                                 the v3 figure script (helpers and style)

    survey                  ::   numpy.ndarray
                                 V_bcemu, array of shape (16, 16)

    finite_volume_of_suite  ::   dict
                                 suite -> C_fv,j / h, array of shape (16, 16)

    k_values                ::   numpy.ndarray
                                 1d array of the 16 k nodes, h/Mpc


    Returns
    -------
    figure                  :   matplotlib.figure.Figure
                                 two rows: four correlation matrices on top; the V_bcemu correlation matrix and the
                                 standard deviations below
    '''
    panel_style   = figure_module.panel_style
    suites        = figure_module.config.SUITES
    axis_label    = figure_module.K_AXIS_LABEL
    # k values printed at the labelled bin indices of the matrix axes (TICK_BINS of the v3 script)
    tick_labels   = [f"{k_values[index]:.2g}" for index in figure_module.TICK_BINS]

    # two subfigures: top row of four matrix panels; bottom row of one matrix panel and one wider line panel
    figure = plt.figure(figsize=(7.2, 4.1), layout="constrained")
    top_subfigure, bottom_subfigure = figure.subfigures(2, 1, height_ratios=[1.0, 1.05])
    top_axes    = top_subfigure.subplots(1, len(suites))
    bottom_axes = bottom_subfigure.subplots(1, 2, width_ratios=[1.0, 2.6])

    # top row: correlation matrix of C_fv,j / h of each suite (image is kept for the shared colour bar)
    for column, suite in enumerate(suites):
        axis  = top_axes[column]
        image = figure_module.draw_correlation(axis, figure_module.correlation_of(finite_volume_of_suite[suite]),
                                               tick_labels)
        axis.set_title(panel_style.SUITE_TEX[suite], fontsize=panel_style.FS)
        if column == 0:
            axis.set_ylabel(r"$C_{\mathrm{fv},j}/\alpha_\mathrm{H}$" + "\n" + axis_label, fontsize=panel_style.FS - 1)

    # bottom left: correlation matrix of V_bcemu (labelled C_survey)
    survey_axis = bottom_axes[0]
    figure_module.draw_correlation(survey_axis, figure_module.correlation_of(survey), tick_labels)
    survey_axis.set_ylabel(SURVEY_LABEL + "\n" + axis_label, fontsize=panel_style.FS - 1)
    survey_axis.set_xlabel(axis_label, fontsize=panel_style.FS - 1)

    # bottom right: standard deviation of S per k node, one solid line per suite and one dashed line for V_bcemu
    sigma_axis = bottom_axes[1]
    for suite in suites:
        colour = panel_style.SUITE_COLOR[suite]
        sigma_axis.plot(k_values, np.sqrt(np.diag(finite_volume_of_suite[suite])), color=colour, lw=1.2,
                        label=panel_style.SUITE_TEX[suite])
    sigma_axis.plot(k_values, np.sqrt(np.diag(survey)), color="black", lw=1.2, ls="--",
                    label=r"$\sqrt{\mathrm{diag}\,C_\mathrm{survey}}$")
    # an empty grey line: a legend entry that says what the solid suite lines are
    sigma_axis.plot([], [], color="0.3", lw=1.2, label=r"$\sqrt{\mathrm{diag}\,C_{\mathrm{fv},j}/\alpha_\mathrm{H}}$")
    sigma_axis.set_xscale("log")
    sigma_axis.set_yscale("log")
    sigma_axis.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])     # h/Mpc
    sigma_axis.minorticks_off()
    sigma_axis.set_xlabel(axis_label, fontsize=panel_style.FS - 1)
    sigma_axis.set_ylabel(r"standard deviation of $\mathcal{S}$", fontsize=panel_style.FS - 1)
    sigma_axis.legend(ncol=2, frameon=False, fontsize=panel_style.FS - 2, loc="lower right")

    # one colour bar for the four top matrices (all correlation images share the colour scale of draw_correlation)
    colorbar = top_subfigure.colorbar(image, ax=list(top_axes), shrink=0.9, pad=0.02)
    colorbar.set_label("correlation", fontsize=panel_style.FS - 1)
    return figure


def main():
    '''
    Print the appendix numbers, draw the figure, save the review PNG and, with --paper, the paper PDF.
    '''
    figure_module = load_v3_figure_module()
    figure_module.panel_style.style()

    # the k nodes, V_bcemu, and C_fv,j / h of every suite (C_fv,j from the 27 CV boxes of suite j)
    k_values = np.asarray(figure_module.config.K_GRID)                    # h/Mpc, (16,)
    survey   = load_v_bcemu()                                             # (16, 16)
    finite_volume_of_suite = {}
    for suite in figure_module.config.SUITES:
        finite_volume_of_suite[suite] = figure_module.correlated_loss.cfv(suite) / figure_module.HARTLAP   # (16, 16)

    print_appendix_numbers(figure_module, survey, finite_volume_of_suite, k_values)
    figure = draw_figure(figure_module, survey, finite_volume_of_suite, k_values)

    figure.savefig(OUTPUT_PNG, dpi=REVIEW_DPI, bbox_inches="tight")
    print(OUTPUT_PNG)
    if "--paper" in sys.argv:
        paper_pdf = Path(sys.argv[sys.argv.index("--paper") + 1])
        with mpl.rc_context(figure_module.PGF_SETTINGS):
            figure.savefig(paper_pdf, dpi=figure_module.PAPER_DPI, bbox_inches="tight", backend="pgf")   # keeps the minus signs
        print(paper_pdf)
    plt.close(figure)


if __name__ == "__main__":
    main()
