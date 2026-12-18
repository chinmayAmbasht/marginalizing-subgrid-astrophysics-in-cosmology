"""Raw CAMELS matter power spectra at z = 0 on the 16 registered k-bins.

The engine models the suppression S(k) = P_hydro(k) / P_DMO(k) - 1. To work with the power spectrum itself,
    P_model(k) = P_DMO(k) * (1 + S_model(k)),
we need every box's own hydro and dark-matter-only (DMO) spectrum. This module reads them from the raw CAMELS files
(the same files and the same reading functions as core/data/build_suppression.py) and stores them in
    pspace/data/pk_z000_16bins.h5   with groups  <suite>/<set>/{box_ids, P_hydro, P_dmo}  and the dataset  k.

Units and layout of the stored file:
  * k        :: 1d array of the 16 registered wavenumbers config.K_GRID, in h/Mpc;
  * P_hydro  :: array of shape (n_boxes, 16), total-matter P(k) of the hydrodynamical run, in (Mpc/h)^3;
  * P_dmo    :: array of shape (n_boxes, 16), P(k) of the matched dark-matter-only run (same initial conditions);
  * box_ids  :: 1d array of byte strings such as b"LH_123", the CAMELS box names, in the order of the rows above.

Checks made when the file is built:
  * P_hydro / P_DMO - 1 reproduces the engine's suppression targets exactly;
  * the LH rows read back in the engine's box order give P_DMO (1 + S) = P_hydro, with S the engine's suppression.

Pipeline position:
  * inputs : the raw CAMELS Pk_m_z=<label>.txt files under config.DATA_ROOT ($CAMELS_RAW_DATA; not included in this
             release, and the script stops with a message on what to download if they are missing), and the engine's
             suppression files in artifacts/data/ (read through core/data/suppression_io.py);
  * output : pspace/data/pk_z000_16bins.h5 (not included in this release; ./reproduce.sh build writes it);
  * readers: pspace/LP.py (the 27 CV boxes, for the finite-volume covariance C_frac),
             base_engine/figs/fig_chi2_screen.py and cfit_engine/figs/fig_money_plot_cfit.py (P_DMO and P_hydro of
             held-out boxes, to draw P(k)).

Run (from the repository root; needs the raw CAMELS data):  python -m pspace.pk_data
"""
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

# The repository root (the parent of pspace/), put first on the import path so that `core` can be imported when this
# file is run directly.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import h5py
import numpy as np

import core.common.config as config
import core.data.camels_inputs as camels_inputs
import core.data.loader as raw_loader
import core.data.suppression_io as suppression_io

#####################################################################
# Settings
#####################################################################
OUTPUT_FILE = REPOSITORY_ROOT / "pspace" / "data" / "pk_z000_16bins.h5"
REDSHIFT = 0.0               # the analysis redshift; the nearest snapshot label to it is read for every box
SETS = ("LH", "CV")          # LH: the 1000 Latin-hypercube boxes per suite; CV: the 27 fiducial "cosmic variance" boxes
TOLERANCE = 1e-12            # absolute, on S: the rebuilt suppression must equal the engine's to float precision


# ---------------------------------------------------------------------------------------------------------------------
# Building the file
# ---------------------------------------------------------------------------------------------------------------------
def reference_k_grid():
    """The full native k grid (443 values) that the engine's suppression file was built on.

    Returns
    -------
    k_reference     :   numpy.ndarray
                         1d array of 443 wavenumbers in h/Mpc (the rows of every raw Pk_m_z=<label>.txt file)
    """
    suppression_file = config.DATA_OUT / "pk_suppression_z000_allk.h5"
    camels_inputs.require_files([suppression_file])      # built first by core/data/build_suppression.py
    with h5py.File(suppression_file, "r") as handle:
        return handle["k_hmpc"][()]


def read_one_spectrum(suite, kind, set_name, box_id):
    """Read one raw spectrum (kind = 'hydro' or 'dm') and return (k, P) on the full native grid.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name, one of config.SUITES (e.g. "IllustrisTNG")

    kind        ::   str
                     "hydro" for the hydrodynamical run, "dm" for its dark-matter-only twin

    set_name    ::   str
                     "LH" or "CV"

    box_id      ::   str
                     CAMELS box name, e.g. "LH_123"


    Returns
    -------
    k           :   numpy.ndarray
                     1d array of 443 wavenumbers in h/Mpc

    power       :   numpy.ndarray
                     1d array of 443 values of the total-matter P(k) in (Mpc/h)^3
    """
    # Each box stores spectra at several snapshots, named by their redshift label (e.g. "Pk_m_z=0.00.txt");
    # box_label picks the label nearest to REDSHIFT for this particular box and asserts that it is close enough.
    label = raw_loader.box_label(suite, kind, set_name, box_id, REDSHIFT)
    path = raw_loader.pk_path(suite, kind, set_name, box_id, label)
    return raw_loader.read_pk(path)


def read_suite_set(suite_and_set):
    """Read P_hydro and P_DMO at the 16 registered bins for every box of one suite and set.

    It takes one tuple argument so that it can be mapped over a multiprocessing pool.

    Parameters
    ----------

    suite_and_set   ::   tuple
                         (suite, set_name), e.g. ("SIMBA", "CV")


    Returns
    -------
    suite           :   str
                         the suite, passed through so the results of the pool can be labelled

    set_name        :   str
                         the set, passed through

    box_ids         :   list
                         box names in integer order (the row order of the two arrays below)

    p_hydro         :   numpy.ndarray
                         array of shape (n_boxes, 16): hydrodynamical P(k) in (Mpc/h)^3 at config.K_GRID

    p_dmo           :   numpy.ndarray
                         array of shape (n_boxes, 16): dark-matter-only P(k) in (Mpc/h)^3 at config.K_GRID
    """
    suite, set_name = suite_and_set
    box_ids = raw_loader.list_boxes(suite, set_name)
    p_hydro = np.empty((len(box_ids), config.N_K))
    p_dmo = np.empty((len(box_ids), config.N_K))

    # The 16 registered k values are picked out of the 443 native rows by exact float match (never interpolated).
    # All boxes of a suite share one native grid, so the column indices are found once, from the first box.
    bin_columns = None
    for row, box_id in enumerate(box_ids):
        k_hydro, power_hydro = read_one_spectrum(suite, "hydro", set_name, box_id)
        _, power_dmo = read_one_spectrum(suite, "dm", set_name, box_id)

        if bin_columns is None:
            # Swift-EAGLE's k grid differs from the reference by ~5e-10; common_k asserts that and adopts the reference.
            k_common, _ = raw_loader.common_k(k_hydro, reference_k_grid())
            bin_columns = raw_loader.kgrid_columns(k_common)

        p_hydro[row] = power_hydro[bin_columns]
        p_dmo[row] = power_dmo[bin_columns]
    return suite, set_name, box_ids, p_hydro, p_dmo


def check_against_engine_suppression(suite, set_name, box_ids, p_hydro, p_dmo):
    """Assert that P_hydro / P_DMO - 1 equals the suppression the engine uses, box by box.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name

    set_name    ::   str
                     "LH" or "CV"

    box_ids     ::   list
                     box names, the row order of p_hydro and p_dmo

    p_hydro     ::   numpy.ndarray
                     array of shape (n_boxes, 16), hydrodynamical P(k) in (Mpc/h)^3

    p_dmo       ::   numpy.ndarray
                     array of shape (n_boxes, 16), dark-matter-only P(k) in (Mpc/h)^3


    Returns
    -------
    max_difference  :   float
                         largest |S_rebuilt - S_engine| over all boxes and bins (dimensionless)
    """
    # require_valid=False: compare every box, including those the engine later drops from scoring.
    engine_data = suppression_io.load(suite, set_name, require_valid=False)

    # Put our rows in the engine's box order before comparing.
    row_of_box = {box_id: row for row, box_id in enumerate(box_ids)}
    rows = np.array([row_of_box[box_id] for box_id in engine_data.box_ids])

    suppression_rebuilt = p_hydro[rows] / p_dmo[rows] - 1.0          # S(k) = P_hydro / P_DMO - 1, shape (n_boxes, 16)
    max_difference = np.nanmax(np.abs(suppression_rebuilt - engine_data.y))
    assert max_difference < TOLERANCE, (suite, set_name, max_difference)
    return max_difference


def build():
    """Read all suites and sets in parallel, check them, and write OUTPUT_FILE.

    Returns
    -------
    None
    """
    # stop early, with a message on what to download, if the raw power spectra are not there
    raw_loader.require_raw_data(raw_loader.raw_power_spectrum_folders())
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # One task per (suite, set): 4 suites x 2 sets = 8 tasks, read by 6 worker processes.
    tasks = [(suite, set_name) for suite in config.SUITES for set_name in SETS]
    with Pool(6) as pool:
        results = pool.map(read_suite_set, tasks)

    # Write the shared k grid once, then one group per suite and set; each group is checked against the engine first.
    with h5py.File(OUTPUT_FILE, "w") as handle:
        handle.create_dataset("k", data=np.asarray(config.K_GRID))
        handle.attrs["definition"] = "raw CAMELS total-matter P(k) at z=0 (nearest label), 16 registered native bins"
        for suite, set_name, box_ids, p_hydro, p_dmo in results:
            max_difference = check_against_engine_suppression(suite, set_name, box_ids, p_hydro, p_dmo)
            group = handle.create_group(f"{suite}/{set_name}")
            group["box_ids"] = np.array(box_ids, dtype="S16")          # fixed-length byte strings (HDF5-friendly)
            group["P_hydro"] = p_hydro
            group["P_dmo"] = p_dmo
            print(f"{suite:13s} {set_name}: {len(box_ids)} boxes, max |S_rebuilt - S_engine| = {max_difference:.1e}")


# ---------------------------------------------------------------------------------------------------------------------
# Reading the file (used by the loss, the fits and the figures)
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def lh_spectra(suite):
    """(P_hydro, P_DMO, S) for the LH boxes of one suite, in the row order of suppression_io.load(suite, "LH").

    That order (D-valid boxes only) is the row order of every stored held-out prediction file.
    The result is cached, so the file is read once per suite and process.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name


    Returns
    -------
    p_hydro     :   numpy.ndarray
                     array of shape (n_valid_boxes, 16), hydrodynamical P(k) in (Mpc/h)^3

    p_dmo       :   numpy.ndarray
                     array of shape (n_valid_boxes, 16), dark-matter-only P(k) in (Mpc/h)^3

    suppression :   numpy.ndarray
                     array of shape (n_valid_boxes, 16), the engine's S(k) of the same boxes (may contain NaN where
                     the engine masks an entry)
    """
    # The engine's LH set keeps only boxes whose baryon-fraction observable D is valid (core/data/suppression_io.py);
    # its box order defines the rows we return.
    engine_data = suppression_io.load(suite, "LH")
    camels_inputs.require_files([OUTPUT_FILE])      # stops with a message if ./reproduce.sh build has not been run
    with h5py.File(OUTPUT_FILE, "r") as handle:
        stored_ids = handle[f"{suite}/LH/box_ids"][()].astype(str)

        # Map each engine box to its row in the stored file, then take those rows in the engine's order.
        row_of_box = {box_id: row for row, box_id in enumerate(stored_ids)}
        rows = np.array([row_of_box[box_id] for box_id in engine_data.box_ids])
        p_hydro = handle[f"{suite}/LH/P_hydro"][()][rows]
        p_dmo = handle[f"{suite}/LH/P_dmo"][()][rows]
    return p_hydro, p_dmo, engine_data.y


def pdmo(suite):
    """P_DMO(k) of the LH boxes of one suite, shape (n_boxes, 16), aligned to the held-out prediction rows.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name


    Returns
    -------
    p_dmo       :   numpy.ndarray
                     array of shape (n_valid_boxes, 16), in (Mpc/h)^3
    """
    return lh_spectra(suite)[1]


def phydro(suite):
    """P_hydro(k) of the LH boxes of one suite, shape (n_boxes, 16), aligned to the held-out prediction rows.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name


    Returns
    -------
    p_hydro     :   numpy.ndarray
                     array of shape (n_valid_boxes, 16), in (Mpc/h)^3
    """
    return lh_spectra(suite)[0]


@lru_cache(maxsize=None)
def cv_spectra(suite):
    """(P_hydro, P_DMO) of the 27 CV boxes of one suite.

    The CV boxes share the fiducial cosmology and astrophysics and differ only in their initial conditions, so their
    scatter measures the finite-volume (cosmic) variance at the CAMELS volume. pspace/LP.py builds C_frac from them.

    Parameters
    ----------

    suite       ::   str
                     CAMELS suite name


    Returns
    -------
    p_hydro     :   numpy.ndarray
                     array of shape (27, 16), hydrodynamical P(k) in (Mpc/h)^3, in stored (integer box) order

    p_dmo       :   numpy.ndarray
                     array of shape (27, 16), dark-matter-only P(k) in (Mpc/h)^3
    """
    camels_inputs.require_files([OUTPUT_FILE])      # stops with a message if ./reproduce.sh build has not been run
    with h5py.File(OUTPUT_FILE, "r") as handle:
        return handle[f"{suite}/CV/P_hydro"][()], handle[f"{suite}/CV/P_dmo"][()]


def check_alignment_with_engine_rows():
    """Assert that the LH rows returned by lh_spectra, in the engine's box order, satisfy P_DMO (1 + S) = P_hydro.

    S is the engine's suppression of the same boxes (suppression_io.load), so the check confirms that the rows of the
    written file are matched to the right engine boxes. Bins the engine masks (NaN in S) are skipped.

    Returns
    -------
    None
    """
    for suite in config.SUITES:
        p_hydro, p_dmo, suppression = lh_spectra(suite)

        # The model relation P_model = P_DMO (1 + S) must give back P_hydro when S is the truth.
        relative_difference = p_dmo * (1 + suppression) / p_hydro - 1          # (n_valid_boxes, 16)
        assert np.nanmax(np.abs(relative_difference)) < TOLERANCE, suite
        print(f"{suite:13s} LH rows aligned with the engine's boxes: {suppression.shape}")


if __name__ == "__main__":
    build()
    check_alignment_with_engine_rows()
