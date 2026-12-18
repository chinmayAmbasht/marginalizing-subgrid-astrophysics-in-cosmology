"""
Restore the measured S(k) and halo observables of every box into the figure inputs, from the processed CAMELS data.

The repository does not include any CAMELS data. Each figure input that held per-box CAMELS values is tracked as
<name>.model.npz, which keeps the model arrays (predictions, losses, fitted coefficients, box identifiers) and drops
every array of measured values. This script writes the full <name>.npz next to it (git-ignored), with the same arrays
in the same order as the original file, so the figure scripts read the paths they always read.

What is restored, for a key "<prefix><field>" (prefix "" or "<Suite>__"):
    truth, S_true           S(k) = P_hydro/P_DMO - 1 of the box at the 16 k bins of config.K_GRID
    D                       baryon deficit Omega_b/Omega_m - f_b of the box's halos, z = 0
    f_b                     mean baryon fraction of the box's halos with 5e12 < M200c < 1e14 Msun/h, z = 0
    omega_b, fb             Omega_b/Omega_m of the box
    residual                (S_map - S_true) / (1 + S_true) = P_model/P_hydro - 1, from the stored stage_map_prediction
    residual_zero_shot      the same with the zero-shot prediction, from the stored stage_zero_shot_prediction

Which boxes: a box is identified by its suite and its row in the suite's engine block, i.e. its position among the
LH boxes with valid halo observables at z = 0 that core.data.suppression_io.load returns (943 IllustrisTNG, 918 SIMBA,
927 Astrid and 938 Swift-EAGLE boxes, in increasing box number). The rows are read, in this order of preference, from
    stage_box_row (and stage_suite or the scalar suite)    added where the original file had no explicit rows
    <Suite>__rows, <Suite>__box_row, <Suite>__boxes        files with one group of keys per suite
    suite and box_row                                      files with one entry per box
The key stage_key_order lists the keys of the full file in their original order; the keys whose names begin with
"stage_" are used here only and are not written to the full file.

Pipeline position
-----------------
Reads:   artifacts/data/{pk_suppression_z000_allk,observables_z000,observables_zfb}.h5 (through suppression_io), and
         every <name>.model.npz in the repository
Writes:  every <name>.npz next to its <name>.model.npz, and artifacts/data/staged_inputs.json (the list of files)
Run by:  ./reproduce.sh build, after the processed data are built. core/data/strip_truth.py writes the .model.npz files.

Run (from the repository root):  python -m core.data.stage_truth
"""
import json
import zipfile

import numpy as np

from ..common import config
from . import camels_inputs
from . import suppression_io

####################################################################################################
# Settings
####################################################################################################
MODEL_FILE_SUFFIX = ".model.npz"          # <name>.model.npz -> <name>.npz
STAGE_KEY_PREFIX  = "stage_"              # keys used only by this script, never written to the full file
REDSHIFT_COLUMN   = 0                     # observables of the LH boxes are stored as (boxes, redshifts); 0 is z = 0

# field of a restored key -> name of the per-box value table built by load_box_values
MEASURED_FIELDS = {"truth": "S", "S_true": "S", "D": "D", "f_b": "f_b", "omega_b": "omega_b", "fb": "omega_b"}
# residual field -> stored model curve it is computed from
RESIDUAL_FIELDS = {"residual": "stage_map_prediction", "residual_zero_shot": "stage_zero_shot_prediction"}
TRUTH_FIELD     = "truth"                 # the measured S(k) that the residuals of a file are relative to


def load_box_values():
    '''
    The measured values of every box of the engine blocks, read with the engine's own reader.

    Returns
    -------
    box_values      :   dict
                         suite -> {"S": (n, 16) S(k), "D": (n,), "f_b": (n,), "omega_b": (n,) Omega_b/Omega_m},
                         rows in the order of the suite's engine block (n = 943, 918, 927, 938 boxes)
    '''
    camels_inputs.require_files(camels_inputs.ENGINE_DATA_FILES)

    box_values = {}
    for suite in config.SUITES:
        suite_data = suppression_io.load(suite, "LH")
        box_values[suite] = {"S":       suite_data.y[:, :config.N_K],                        # (n, 16)
                             "D":       suite_data.obs["D"][:, REDSHIFT_COLUMN],             # (n,)
                             "f_b":     suite_data.obs["f_b"][:, REDSHIFT_COLUMN],           # (n,)
                             "omega_b": suite_data.obs["Omega_b_over_Omega_m"]}              # (n,)
    return box_values


def split_suite_prefix(key):
    '''
    Split a key such as "SIMBA__truth" into its suite prefix and its field.

    Parameters
    ----------

    key             ::   str
                         array name


    Returns
    -------
    suite           :   str or None
                         the suite of the prefix, None for a key without a suite prefix

    field           :   str
                         the rest of the key, e.g. "truth"
    '''
    for suite in config.SUITES:
        if key.startswith(suite + "__"):
            return suite, key[len(suite) + 2:]
    return None, key


def box_identifiers(model_arrays, suite):
    '''
    The suite(s) and engine-block rows of the boxes of one group of keys.

    Parameters
    ----------

    model_arrays    ::   dict
                         arrays of the .model.npz file

    suite           ::   str or None
                         suite prefix of the group, None for keys without a prefix


    Returns
    -------
    suites          :   str or numpy.ndarray
                         one suite name for the whole group, or a 1d array with the suite of every box

    rows            :   int or numpy.ndarray
                         row of each box in its suite's engine block (a scalar for a single box)
    '''
    if "stage_box_row" in model_arrays:
        rows = model_arrays["stage_box_row"]
        if "stage_suite" in model_arrays:
            return str(model_arrays["stage_suite"]), rows
        return str(model_arrays["suite"]), rows

    if suite is not None:
        for row_key in (f"{suite}__rows", f"{suite}__box_row", f"{suite}__boxes"):
            if row_key in model_arrays:
                return suite, model_arrays[row_key]
        raise KeyError(f"no rows for the {suite} keys")

    return model_arrays["suite"], model_arrays["box_row"]


def measured_values(box_values, table_name, suites, rows):
    '''
    The measured values of some boxes, copied from the per-suite tables.

    Parameters
    ----------

    box_values      ::   dict
                         output of load_box_values

    table_name      ::   str
                         "S", "D", "f_b" or "omega_b"

    suites          ::   str or numpy.ndarray
                         one suite for all boxes, or a 1d array with the suite of every box

    rows            ::   int or numpy.ndarray
                         engine-block rows of the boxes


    Returns
    -------
    values          :   numpy.ndarray
                         (n,) or (n, 16) for n boxes; (16,) or a scalar for a single box
    '''
    if isinstance(suites, str):
        values = box_values[suites][table_name][rows]
        return np.asarray(values)

    # one suite per box: copy box by box
    first_table = box_values[str(suites[0])][table_name]
    values      = np.empty((len(rows),) + first_table.shape[1:], dtype=first_table.dtype)
    for i, (box_suite, row) in enumerate(zip(suites, rows)):
        values[i] = box_values[str(box_suite)][table_name][row]
    return values


def restore_full_arrays(model_arrays, box_values):
    '''
    The arrays of the full file: the stored model arrays plus every measured or residual array, in the original order.

    Parameters
    ----------

    model_arrays    ::   dict
                         arrays of the .model.npz file (name -> numpy.ndarray)

    box_values      ::   dict
                         output of load_box_values


    Returns
    -------
    full_arrays     :   dict
                         name -> numpy.ndarray, ordered as stage_key_order, without the stage_ keys
    '''
    key_order = [str(key) for key in model_arrays["stage_key_order"]]

    # first pass: the stored arrays and the measured values (S, D, f_b, Omega_b/Omega_m)
    restored = {}
    for key in key_order:
        if key in model_arrays:
            restored[key] = model_arrays[key]
            continue
        suite, field = split_suite_prefix(key)
        if field in MEASURED_FIELDS:
            suites, rows  = box_identifiers(model_arrays, suite)
            restored[key] = measured_values(box_values, MEASURED_FIELDS[field], suites, rows)

    # second pass: residuals (S_model - S_true) / (1 + S_true) from the stored model curves and the restored truth
    for key in key_order:
        if key in restored:
            continue
        suite, field = split_suite_prefix(key)
        if field not in RESIDUAL_FIELDS:
            raise KeyError(f"do not know how to restore {key}")
        prefix        = "" if suite is None else suite + "__"
        model_curve   = model_arrays[prefix + RESIDUAL_FIELDS[field]]          # (n, 16) S of the model
        truth         = restored[prefix + TRUTH_FIELD]                         # (n, 16) measured S
        restored[key] = (model_curve - truth) / (1 + truth)                    # P_model / P_hydro - 1

    full_arrays = {key: restored[key] for key in key_order}
    return full_arrays


def is_compressed(npz_path):
    '''
    Whether an npz file was written with np.savez_compressed (deflated members) rather than np.savez.

    Parameters
    ----------

    npz_path        ::   pathlib.Path
                         the file


    Returns
    -------
    compressed      :   bool
    '''
    with zipfile.ZipFile(npz_path) as archive:
        compressed = any(member.compress_type == zipfile.ZIP_DEFLATED for member in archive.infolist())
    return compressed


def full_path_of(model_path):
    '''
    The full file <name>.npz of a <name>.model.npz file.

    Parameters
    ----------

    model_path      ::   pathlib.Path
                         path ending in .model.npz


    Returns
    -------
    full_path       :   pathlib.Path
    '''
    full_name = model_path.name[:-len(MODEL_FILE_SUFFIX)] + ".npz"
    return model_path.with_name(full_name)


def model_files():
    '''
    Every <name>.model.npz file of the repository (hidden folders such as .git or .venv are skipped).

    Returns
    -------
    paths           :   list of pathlib.Path
                         sorted
    '''
    paths = []
    for path in sorted(config.REPOSITORY_ROOT.rglob("*" + MODEL_FILE_SUFFIX)):
        relative_parts = path.relative_to(config.REPOSITORY_ROOT).parts
        if any(part.startswith(".") for part in relative_parts):
            continue
        paths.append(path)
    return paths


def main():
    '''
    Write the full <name>.npz of every <name>.model.npz, then the list of written files.
    '''
    box_values = load_box_values()

    staged_files = []
    for model_path in model_files():
        with np.load(model_path) as stored:
            model_arrays = {key: stored[key] for key in stored.files}
        full_arrays = restore_full_arrays(model_arrays, box_values)
        full_path   = full_path_of(model_path)
        if is_compressed(model_path):
            np.savez_compressed(full_path, **full_arrays)
        else:
            np.savez(full_path, **full_arrays)
        staged_files.append(str(full_path.relative_to(config.REPOSITORY_ROOT)))

    record = {"description": "full figure inputs restored from the processed CAMELS data by core/data/stage_truth.py",
              "number_of_files": len(staged_files),
              "files": staged_files}
    camels_inputs.STAGING_RECORD.write_text(json.dumps(record, indent=1))
    print(f"restored {len(staged_files)} figure inputs; list in "
          f"{camels_inputs.STAGING_RECORD.relative_to(config.REPOSITORY_ROOT)}")


if __name__ == "__main__":
    main()
