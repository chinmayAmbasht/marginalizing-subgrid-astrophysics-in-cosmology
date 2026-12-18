"""
Checks that the CAMELS-derived inputs exist, with one clear message that says how to create them.

The repository does not include any CAMELS data. The user downloads the CAMELS power spectra and runs
./reproduce.sh build, which
1. builds the processed data (core/data/build_suppression.py, core/data/observables.py, core/data/observables_zfb.py
   and pspace/pk_data.py): the files in PROCESSED_DATA_FILES;
2. restores the measured S(k) and halo observables of every box into the figure inputs (core/data/stage_truth.py):
   each tracked <name>.model.npz, which holds the model curves only, becomes the full <name>.npz next to it, and the
   list of written files goes to STAGING_RECORD.

Every script that needs these files calls require_files or require_staged_inputs first, so that without the build it
stops with the message below instead of a traceback.

The module imports nothing from the repository, so that any script can import it before its other imports.

Run (from the repository root):  python -m core.data.camels_inputs      (checks that the build has been run)
"""
from pathlib import Path

####################################################################################################
# Files written by ./reproduce.sh build
####################################################################################################
# REPOSITORY_ROOT is the repository root: this file is <root>/core/data/camels_inputs.py, so parents[2] is <root>.
REPOSITORY_ROOT     = Path(__file__).resolve().parents[2]
DATA_OUT            = REPOSITORY_ROOT / "artifacts" / "data"           # as config.DATA_OUT
SUPPRESSION_FILE    = DATA_OUT / "pk_suppression_z000_allk.h5"         # S(k) per box, 443 native k bins
OBSERVABLES_CV_FILE = DATA_OUT / "observables_z000.h5"                 # halo observables of the CV boxes, z = 0
OBSERVABLES_LH_FILE = DATA_OUT / "observables_zfb.h5"                  # halo observables of the LH boxes, per z
POWER_SPECTRUM_FILE = REPOSITORY_ROOT / "pspace" / "data" / "pk_z000_16bins.h5"   # P_hydro, P_DMO per box

# the three files the engine's reader (core/data/suppression_io.py) opens
ENGINE_DATA_FILES    = [SUPPRESSION_FILE, OBSERVABLES_CV_FILE, OBSERVABLES_LH_FILE]
PROCESSED_DATA_FILES = ENGINE_DATA_FILES + [POWER_SPECTRUM_FILE]

# written by core/data/stage_truth.py after it has restored every <name>.npz from its <name>.model.npz
STAGING_RECORD = DATA_OUT / "staged_inputs.json"


def missing_data_message(missing_paths):
    '''
    The message printed when CAMELS-derived files are missing: which files, and how to create them.

    Parameters
    ----------

    missing_paths   ::   list of pathlib.Path
                         the files that do not exist


    Returns
    -------
    message         :   str
                         several lines of text
    '''
    missing_lines = []
    for path in missing_paths:
        missing_lines.append(f"  {path.relative_to(REPOSITORY_ROOT)}")

    message_lines = [
        "This script needs CAMELS data, which this repository does not include. Missing:",
        *missing_lines,
        "To create these files:",
        "  1. download the CAMELS matter power spectra as described in the README, section \"CAMELS data\";",
        "  2. set CAMELS_RAW_DATA to the folder that holds them;",
        "  3. run ./reproduce.sh build (it builds the processed data and restores the measured S(k) and halo",
        "     observables of every box into the figure inputs).",
    ]
    message = "\n".join(message_lines)
    return message


def require_files(needed_paths):
    '''
    Stop the calling script with the message of missing_data_message if any of the given files is missing.

    Parameters
    ----------

    needed_paths    ::   list of pathlib.Path
                         files the calling script reads


    Returns
    -------
    None (raises SystemExit when a file is missing)
    '''
    missing_paths = []
    for path in needed_paths:
        if not path.exists():
            missing_paths.append(path)
    if missing_paths:
        raise SystemExit(missing_data_message(missing_paths))


def require_staged_inputs():
    '''
    Stop the calling script with a clear message unless ./reproduce.sh build has been run: the processed data exist
    and core/data/stage_truth.py has restored the full figure inputs.

    Returns
    -------
    None (raises SystemExit when the build has not been run)
    '''
    require_files(PROCESSED_DATA_FILES + [STAGING_RECORD])


if __name__ == "__main__":
    require_staged_inputs()
    print("The processed CAMELS data and the full figure inputs are in place.")
