'''
PRX Fig. 1b: maximum black-hole (BH) mass against metallicity, reproduced from
Fig. 3(b) of GaiaBH-max-mass (github.com/saraghl/GaiaBH-max-mass,
dr4_fit/fig_cosmic_prescriptions.py) in the plotting scheme
(fig1_oldstyle.style) with Okabe-Ito colours.

The panel shows the 19 Gaia DR4 BHs, the 90% band of m_max([M/H]) from the
DR4 fit, the 90% band of the optimistic DR5 forecast (N_BH = 100, 20% metal-poor
scenario), and the heaviest COSMIC single-star BH for nine prescriptions.

This figure is not part of the cosmology pipeline: it is the second panel of the paper's
Fig. 1 and only shares its plotting scheme.

Inputs (stored in gaia_bh_prescriptions/inputs/; made by the GaiaBH-max-mass repository's
scripts, steps 1 and 5 by scripts/run_pipeline.sh, step 3 separately):
  inputs/results/cosmic_curves.npz                   step 3
  inputs/dr4_fit/fit_dr4_fNone_slope_per_star.npz    step 5, DR4 fit
  inputs/results/dr5_f20.npz                         step 5, DR5 scan
run_pipeline.sh writes fresh copies to the same sub-paths inside the clone; copy them into
inputs/ to draw the figure from them.

External requirement: the GaiaBH-max-mass repository (https://github.com/saraghl/GaiaBH-max-mass),
which is not part of this release. The script imports fig_dr4_mmax.py from its dr4_fit/ folder
(the DR4 BH table, the m_max band and the choice of the DR5 mock catalog), so clone it into
gaia_bh_prescriptions/GaiaBH-max-mass/:
    git clone https://github.com/saraghl/GaiaBH-max-mass.git gaia_bh_prescriptions/GaiaBH-max-mass
Without the clone the script stops with a message that says so.

Outputs:
  gaia_bh_prescriptions/figures/gaia_bh_mmax_prescriptions.png    working PNG
  paper_outputs/Figures/gaia_bh_mmax_prescriptions.pdf            paper PDF (with the 'paper' argument)

Create the Python environment of that repository with
    mamba env create -p ../env-main -f ../GaiaBH-max-mass/environment.yml
and run, from gaia_bh_prescriptions/scripts/,
    ../env-main/bin/python make_figure.py          working PNG in ../figures/
    ../env-main/bin/python make_figure.py paper    also the paper PDF in paper_outputs/Figures/
'''

import os
import sys

# the GaiaBH-max-mass clone in gaia_bh_prescriptions/GaiaBH-max-mass/; its dr4_fit/ folder holds fig_dr4_mmax.py
REPOSITORY_URL    = 'https://github.com/saraghl/GaiaBH-max-mass'
REPOSITORY_DIR    = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'GaiaBH-max-mass'))
HELPER_MODULE     = os.path.join(REPOSITORY_DIR, 'dr4_fit', 'fig_dr4_mmax.py')

# stop before the import below if the clone is missing, and say what to clone where
if not os.path.isfile(HELPER_MODULE):
    sys.exit('Fig. 1b needs the GaiaBH-max-mass repository (' + REPOSITORY_URL + '), which is not part of this\n'
             'release: the script imports dr4_fit/fig_dr4_mmax.py from it. Clone it into\n'
             '    ' + REPOSITORY_DIR + '\n'
             'with\n'
             '    git clone ' + REPOSITORY_URL + '.git ' + REPOSITORY_DIR + '\n'
             'and create its Python environment (see the header of this script).')
sys.path.insert(0, os.path.join(REPOSITORY_DIR, 'dr4_fit'))

import matplotlib
matplotlib.use('Agg')        # no display: the figure is only saved to files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox

import fig_dr4_mmax as gaia_figure_helpers   # the repository's DR4 table, band and catalog helpers


##################################################
#  Paths
##################################################

# WORK_DIR is gaia_bh_prescriptions/
WORK_DIR       = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
INPUT_DIR      = os.path.join(WORK_DIR, 'inputs')                       # the three stored inputs
FIGURE_DIR     = os.path.join(WORK_DIR, 'figures')                      # working PNG
PRX_FIGURE_DIR = os.path.join(WORK_DIR, '..', 'paper_outputs', 'Figures')   # paper PDF, in the repository root
FIGURE_NAME    = 'gaia_bh_mmax_prescriptions'

# the three inputs, stored in gaia_bh_prescriptions/inputs/ (the same sub-paths as in the clone)
COSMIC_CURVES_FILE = os.path.join(INPUT_DIR, 'results', 'cosmic_curves.npz')
DR4_FIT_FILE       = os.path.join(INPUT_DIR, 'dr4_fit', 'fit_dr4_fNone_slope_per_star.npz')
DR5_SCAN_FILE      = os.path.join(INPUT_DIR, 'results', 'dr5_f20.npz')

DR5_N_BH = 100   # optimistic DR5 forecast, panel (b) of the repository's Fig. 3
FEH_AXIS_MAX = 0.0   # [M/H]; x axis ends at the analysis edge, the repository's Fig. 3 goes to 0.35


##################################################
#  Okabe-Ito colours (Okabe & Ito 2008)
##################################################

OKABE_ITO_BLACK          = '#000000'
OKABE_ITO_ORANGE         = '#E69F00'
OKABE_ITO_SKY_BLUE       = '#56B4E9'
OKABE_ITO_BLUISH_GREEN   = '#009E73'
OKABE_ITO_YELLOW         = '#F0E442'
OKABE_ITO_BLUE           = '#0072B2'
OKABE_ITO_VERMILLION     = '#D55E00'
OKABE_ITO_REDDISH_PURPLE = '#CC79A7'
NEUTRAL_GRAY             = '0.55'    # delayed remnants, a recipe change rather than a wind or PISN change

# colours and opacities of the two 90% bands
DR4_BAND_COLOR   = OKABE_ITO_BLUE
DR5_BAND_COLOR   = OKABE_ITO_REDDISH_PURPLE
DR4_BAND_ALPHA   = 0.25
DR5_BAND_ALPHA   = 0.35
DATA_COLOR       = OKABE_ITO_BLACK   # black data markers, as panel (a)

# COSMIC prescriptions of the repository's Fig. 3: key in cosmic_curves.npz -> (label, colour, linestyle)
COSMIC_PRESCRIPTION_STYLES = {
    'baseline': (r'\texttt{COSMIC} reference (rapid)', OKABE_ITO_BLACK,          '-'),
    'delayed':  (r'Delayed remnants (Fryer+12)',       NEUTRAL_GRAY,             (0, (3, 1.2))),
    'wind_2':   (r'Vink winds, no LBV',                OKABE_ITO_BLUISH_GREEN,   (0, (1, 1))),
    'wind_5':   (r'Vink+LBV winds $\times\,0.33$',     OKABE_ITO_VERMILLION,     (0, (6, 1.5, 1, 1.5))),
    'wind_6':   (r'Bj\"orklund+23 winds',              OKABE_ITO_ORANGE,         (0, (5, 1.5))),
    'wind_1':   (r'StarTrack winds',                   OKABE_ITO_SKY_BLUE,       (0, (1.2, 1.2))),
    'wind_0':   (r'Hurley+00 winds',                   OKABE_ITO_YELLOW,         (0, (4, 1.2, 1, 1.2, 1, 1.2))),
    'pisn_-4':  (r'Renzo+22 PPISN',                    OKABE_ITO_BLUE,           (0, (5, 1.5, 1.2, 1.5))),
    'pisn_0':   (r'No PPISN',                          OKABE_ITO_REDDISH_PURPLE, (0, (8, 2))),
}


##################################################
#  Setup Plotting Defaults (fig1_oldstyle.style)
##################################################

plt.rcParams.update({
    'text.usetex'         : True,
    'font.family'         : 'serif',
    'font.serif'          : ['Computer Modern Roman'],
    'font.size'           : 15,
    'axes.labelsize'      : 17,
    'legend.fontsize'     : 14,
    'xtick.labelsize'     : 14,
    'ytick.labelsize'     : 14,
    'axes.linewidth'      : 1.1,
    'xtick.direction'     : 'in',
    'ytick.direction'     : 'in',
    'xtick.top'           : True,
    'ytick.right'         : True,
    'xtick.minor.visible' : True,
    'ytick.minor.visible' : True,
    'xtick.major.size'    : 6,
    'ytick.major.size'    : 6,
    'xtick.minor.size'    : 3,
    'ytick.minor.size'    : 3,
    'xtick.major.width'   : 0.8,
    'ytick.major.width'   : 0.8,
    'xtick.minor.width'   : 0.6,
    'ytick.minor.width'   : 0.6,
    'legend.frameon'      : True,
    'legend.edgecolor'    : 'black',
    'legend.fancybox'     : True,
    'legend.framealpha'   : 1.0,
    'text.latex.preamble' : r'\usepackage{amsmath}',
})

FIGURE_WIDTH_IN   = 6.8    # same canvas as panel (a), pk_suppression_cv_obs
FIGURE_HEIGHT_IN  = 5.2
CURVE_LINE_WIDTH  = 1.8    # COSMIC prescriptions
REFERENCE_WIDTH   = 2.4    # COSMIC reference (rapid), drawn on top
LEGEND_FONT_SIZE  = 10.5   # as the previous panel (b)
Y_MAX             = 125.0  # Msun; 85 in the repository's Fig. 3, raised so the in-axes legend clears the DR4 band (80 Msun)
PNG_DPI           = 200

# PDF through pdflatex: matplotlib's usetex Type-1 subsetting drops the cmsy10
# minus sign (character code 0) from the PDF; type1cm keeps 10.5 pt from being rounded up
PGF_SETTINGS = {'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
                'pgf.preamble': r'\usepackage{type1cm}\usepackage{amsmath}'}

# Margins between the axes frame and the page edge of panel (a),
# measured from paper_outputs/Figures/pk_suppression_cv_obs.pdf (points),
# so both panels scale identically under width=\linewidth
POINTS_PER_INCH         = 72.0
LEFT_PANEL_MARGIN_LEFT  = 60.55   # pt, room for the y tick labels and y label
LEFT_PANEL_MARGIN_RIGHT = 15.97   # pt, overhang of the last x tick label
LEFT_PANEL_MARGIN_TOP   = 7.20    # pt, matplotlib's default 0.1 in pad
LEFT_PANEL_MARGIN_BOT   = 47.62   # pt, room for the x tick labels and x label



def get_left_panel_save_box(figure, axis):
    '''
    Region of the figure to save so that the page has the same margins
    around the axes frame as panel (a) of Fig. 1.

    Parameters
    ----------

    figure             ::   matplotlib.figure.Figure
                            the panel's figure

    axis               ::   matplotlib.axes.Axes
                            the panel's (only) axis


    Returns
    -------
    save_box    :   matplotlib.transforms.Bbox
                     region to save, in inches from the figure's lower-left corner
    '''
    figure_width_in, figure_height_in = figure.get_size_inches()
    axes_box = axis.get_position()   # figure fraction

    # edges of the axes frame, in inches from the figure's lower-left corner
    axes_left_in   = axes_box.x0 * figure_width_in
    axes_right_in  = axes_box.x1 * figure_width_in
    axes_bottom_in = axes_box.y0 * figure_height_in
    axes_top_in    = axes_box.y1 * figure_height_in

    # push each edge outward by panel (a)'s margin (points converted to inches)
    save_left_in   = axes_left_in   - LEFT_PANEL_MARGIN_LEFT  / POINTS_PER_INCH
    save_right_in  = axes_right_in  + LEFT_PANEL_MARGIN_RIGHT / POINTS_PER_INCH
    save_bottom_in = axes_bottom_in - LEFT_PANEL_MARGIN_BOT   / POINTS_PER_INCH
    save_top_in    = axes_top_in    + LEFT_PANEL_MARGIN_TOP   / POINTS_PER_INCH

    save_box = Bbox([[save_left_in, save_bottom_in], [save_right_in, save_top_in]])
    return save_box



def plot_dr4_black_holes(axis, dr4_table):
    '''
    Gaia DR4 BHs with their mass errors: only the 19 fitted BHs ([M/H] <= 0);
    the two outside the analysis range (BH8, BH14) are not drawn.

    Parameters
    ----------

    axis               ::   matplotlib.axes.Axes
                            the panel's axis

    dr4_table          ::   pandas.DataFrame
                            DR4 BHs from fig_dr4_mmax.dr4_bhs(): feh, m_bh, m_bh_lo,
                            m_bh_hi (Msun) and the boolean column 'fitted'


    Returns
    -------
    fitted_handle      :   matplotlib.container.ErrorbarContainer
                            legend handle of the fitted BHs
    '''
    fitted_bhs = dr4_table[dr4_table.fitted]     # rows of the 19 fitted BHs

    # asymmetric vertical error bars: lower and upper mass errors (Msun)

    fitted_handle = axis.errorbar(fitted_bhs.feh, fitted_bhs.m_bh,
                                  yerr=[fitted_bhs.m_bh_lo, fitted_bhs.m_bh_hi],
                                  fmt='o', ms=6, color=DATA_COLOR, mec=DATA_COLOR,
                                  elinewidth=1.1, capsize=0, zorder=6)
    return fitted_handle



def plot_cosmic_prescriptions(axis, cosmic_curves):
    '''
    Heaviest COSMIC single-star BH against [M/H] for each prescription
    of COSMIC_PRESCRIPTION_STYLES.

    Parameters
    ----------

    axis               ::   matplotlib.axes.Axes
                            the panel's axis

    cosmic_curves      ::   numpy.lib.npyio.NpzFile
                            results/cosmic_curves.npz: 'feh' (1d array of [M/H])
                            and 'max_<key>' (1d array of the maximum BH mass, Msun)


    Returns
    -------
    curve_handles      :   list of matplotlib.lines.Line2D
                            one legend handle per prescription
    '''
    curve_handles = []
    for prescription_key, (label, color, linestyle) in COSMIC_PRESCRIPTION_STYLES.items():
        # the COSMIC reference is drawn thicker and above the other curves
        is_reference = prescription_key == 'baseline'
        line_width   = REFERENCE_WIDTH if is_reference else CURVE_LINE_WIDTH
        line_zorder  = 4 if is_reference else 3

        curve, = axis.plot(cosmic_curves['feh'], cosmic_curves['max_' + prescription_key],
                           color=color, ls=linestyle, lw=line_width, zorder=line_zorder, label=label)
        curve_handles.append(curve)
    return curve_handles



def make_figure(for_paper):
    '''
    Draw the panel, save the working PNG in FIGURE_DIR and, for the paper,
    the PDF in PRX_FIGURE_DIR.

    Parameters
    ----------

    for_paper          ::   bool
                            also write the paper PDF (through pgf, which keeps the minus signs)
    '''
    # ---- load the inputs ----
    dr4_table     = gaia_figure_helpers.dr4_bhs()
    # posterior samples of the m_max([M/H]) model parameters from the DR4 fit
    dr4_samples   = np.load(DR4_FIT_FILE)['samples']
    dr5_scan      = np.load(DR5_SCAN_FILE)
    dr5_index     = gaia_figure_helpers.pick_mock(dr5_scan, DR5_N_BH)   # catalog with the median m_PI precision
    dr5_samples   = dr5_scan['samples'][dr5_index]   # posterior samples of that one mock DR5 catalog
    cosmic_curves = np.load(COSMIC_CURVES_FILE)

    # ---- m_max([M/H]) bands on a metallicity grid ----
    feh_grid                      = gaia_figure_helpers.X       # [M/H] from XLIM[0] to the analysis edge (0)
    dr4_low, dr4_median, dr4_high = gaia_figure_helpers.mmax_band(dr4_samples)   # 5, 50, 95 percentiles
    dr5_low, dr5_median, dr5_high = gaia_figure_helpers.mmax_band(dr5_samples)

    feh_axis_min = gaia_figure_helpers.XLIM[0]   # -2.2

    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN))

    # no gray shading of [M/H] > 0
    axis.fill_between(feh_grid, dr4_low, dr4_high, color=DR4_BAND_COLOR, alpha=DR4_BAND_ALPHA, lw=0, zorder=1)
    axis.fill_between(feh_grid, dr5_low, dr5_high, color=DR5_BAND_COLOR, alpha=DR5_BAND_ALPHA, lw=0, zorder=1.1)

    curve_handles = plot_cosmic_prescriptions(axis, cosmic_curves)
    dr4_handle    = plot_dr4_black_holes(axis, dr4_table)

    # ---- axes ----
    axis.set_xlim(feh_axis_min, FEH_AXIS_MAX)
    axis.xaxis.set_major_locator(MultipleLocator(0.5))   # dex; -2.0, -1.5, ..., 0.0
    axis.xaxis.set_minor_locator(MultipleLocator(0.1))
    axis.set_ylim(0, Y_MAX)
    axis.set_xlabel(r'Metallicity $[\mathrm{M/H}]$')
    axis.set_ylabel(r'$m_\mathrm{BH}\ [M_\odot]$')

    # ---- legend: the data and the two bands first, then the COSMIC curves, in two columns ----
    data_handles = [dr4_handle,
                    Patch(facecolor=DR4_BAND_COLOR, alpha=DR4_BAND_ALPHA, edgecolor='none'),
                    Patch(facecolor=DR5_BAND_COLOR, alpha=DR5_BAND_ALPHA, edgecolor='none')]
    data_labels  = [r'Gaia DR4 BHs',
                    r'DR4: $m_\mathrm{max}$, 90\%',
                    r'DR5 ($N_\mathrm{BH} = %d$): $m_\mathrm{max}$, 90\%%' % DR5_N_BH]
    curve_labels = [handle.get_label() for handle in curve_handles]

    axis.legend(handles=data_handles + curve_handles, labels=data_labels + curve_labels,
                loc='upper right', ncol=2, fontsize=LEGEND_FONT_SIZE, handlelength=2.4,
                columnspacing=0.8, labelspacing=0.3, borderaxespad=0.4, frameon=False)

    # ---- save with the same page margins as panel (a) ----
    save_box = get_left_panel_save_box(figure, axis)

    os.makedirs(FIGURE_DIR, exist_ok=True)
    png_path = os.path.join(FIGURE_DIR, FIGURE_NAME + '.png')
    figure.savefig(png_path, dpi=PNG_DPI, bbox_inches=save_box)
    print('saved', png_path)

    # the paper PDF goes through the pgf backend (pdflatex), which keeps the minus signs (see PGF_SETTINGS)
    if for_paper:
        os.makedirs(PRX_FIGURE_DIR, exist_ok=True)
        pdf_path = os.path.join(PRX_FIGURE_DIR, FIGURE_NAME + '.pdf')
        with matplotlib.rc_context(PGF_SETTINGS):
            figure.savefig(pdf_path, bbox_inches=save_box, backend='pgf')
        print('saved', pdf_path)
    plt.close(figure)


if __name__ == '__main__':
    # the optional argument 'paper' also writes the paper PDF
    for_paper_argument = len(sys.argv) > 1 and sys.argv[1] == 'paper'
    make_figure(for_paper_argument)
