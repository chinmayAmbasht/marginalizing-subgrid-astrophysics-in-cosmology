"""
Write the model-only <name>.model.npz of a figure input: the same file without any per-box CAMELS values.

The repository does not include any CAMELS data. This script removes from a figure input every array of measured
values (the keys that core/data/stage_truth.py restores: truth, S_true, D, f_b, omega_b, fb, residual and
residual_zero_shot, with or without a "<Suite>__" prefix) and keeps the model arrays. It adds what the staging step
needs to rebuild the full file exactly:
    stage_key_order                 the keys of the full file, in order
    stage_map_prediction,           the model curves S_model (n, 16) from which a stored residual
    stage_zero_shot_prediction      (S_model - S_true) / (1 + S_true) is recomputed bit for bit; each is the model
                                    curve rounded to the nearest float64 value (within a few units in the last place)
                                    that reproduces the stored residual exactly
    stage_box_row (, stage_suite)   engine-block rows of the boxes, where the file did not store them: for a money-plot
                                    band (all boxes of the suite, in block order) or for the single money-plot box
                                    (suite and row from the money_plot_predictions.json next to it)
Before writing, it rebuilds the full file with core/data/stage_truth.py and stops unless every array, its dtype and the
key order equal the original. It needs the processed CAMELS data (./reproduce.sh build), and it never changes or
removes the full file.

Run (from the repository root):
    python -m core.data.strip_truth <path/name.npz> [...]   strip these files
    python -m core.data.strip_truth                         strip again every full file that has a .model.npz
                                                            (after a script has rewritten the full files)
"""
import json
import sys
from pathlib import Path

import numpy as np

from ..common import config
from . import stage_truth

####################################################################################################
# Settings
####################################################################################################
MAXIMUM_ULP_STEPS = 16                    # largest search distance, in float64 steps, for a residual's model curve


def model_curve_for_residual(residual, truth):
    '''
    A model curve S_model with (S_model - S_true) / (1 + S_true) == residual exactly in float64 arithmetic.

    The curve S_true + residual (1 + S_true) is the model prediction up to rounding; where it does not reproduce the
    stored residual exactly, the neighbouring float64 values are tried, nearest first.

    Parameters
    ----------

    residual        ::   numpy.ndarray
                         (n, 16) stored fractional residual P_model/P_hydro - 1

    truth           ::   numpy.ndarray
                         (n, 16) measured S(k) of the same boxes


    Returns
    -------
    model_curve     :   numpy.ndarray
                         (n, 16) S of the model
    '''
    first_guess = truth + residual * (1 + truth)
    model_curve = first_guess.copy()
    reproduced  = (model_curve - truth) / (1 + truth) == residual

    upward   = first_guess.copy()
    downward = first_guess.copy()
    for step in range(MAXIMUM_ULP_STEPS):
        upward   = np.nextafter(upward, np.inf)
        downward = np.nextafter(downward, -np.inf)
        for candidate in (upward, downward):
            newly_reproduced = ((candidate - truth) / (1 + truth) == residual) & ~reproduced
            model_curve[newly_reproduced] = candidate[newly_reproduced]
            reproduced = reproduced | newly_reproduced
        if np.all(reproduced):
            break

    assert np.all(reproduced), f"{int(np.sum(~reproduced))} residual values cannot be reproduced"
    return model_curve


def row_identifiers(full_path, full_arrays, box_values):
    '''
    The stage_box_row (and stage_suite) entries for a file without explicit box rows, or an empty dict.

    Parameters
    ----------

    full_path       ::   pathlib.Path
                         the full file

    full_arrays     ::   dict
                         its arrays

    box_values      ::   dict
                         output of stage_truth.load_box_values


    Returns
    -------
    identifiers     :   dict
                         {} if the file stores its rows; otherwise stage_box_row (and stage_suite)
    '''
    has_rows = "box_row" in full_arrays or any(key.endswith(("__rows", "__box_row", "__boxes")) for key in full_arrays)
    if has_rows or "truth" not in full_arrays:
        return {}

    truth = full_arrays["truth"]
    if truth.ndim == 1:
        # the single money-plot box: its suite and row are in the json written with it
        box_record  = json.loads(full_path.with_suffix(".json").read_text())
        identifiers = {"stage_suite": np.array(box_record["suite"]), "stage_box_row": np.array(box_record["box_row"])}
        return identifiers

    # a money-plot band: every box of the suite, in block order
    suite                = str(full_arrays["suite"])
    number_of_boxes      = len(box_values[suite]["S"])
    assert len(truth) == number_of_boxes, f"{full_path}: {len(truth)} rows, {number_of_boxes} boxes in {suite}"
    identifiers = {"stage_box_row": np.arange(number_of_boxes)}
    return identifiers


def strip_file(full_path, box_values):
    '''
    Write the .model.npz of one full file, after checking that the staging step rebuilds the full file exactly.

    Parameters
    ----------

    full_path       ::   pathlib.Path
                         the full <name>.npz

    box_values      ::   dict
                         output of stage_truth.load_box_values


    Returns
    -------
    removed_keys    :   list of str
                         the keys that the .model.npz does not store
    '''
    with np.load(full_path) as stored:
        full_arrays = {key: stored[key] for key in stored.files}

    # keep every array that is not a measured value or a residual
    model_arrays = {}
    removed_keys = []
    for key, values in full_arrays.items():
        suite, field = stage_truth.split_suite_prefix(key)
        if field in stage_truth.MEASURED_FIELDS or field in stage_truth.RESIDUAL_FIELDS:
            removed_keys.append(key)
        else:
            model_arrays[key] = values

    # what the staging step needs: the key order, box rows where missing, the model curves of the residuals
    model_arrays["stage_key_order"] = np.array(list(full_arrays))
    model_arrays.update(row_identifiers(full_path, full_arrays, box_values))
    for key in removed_keys:
        suite, field = stage_truth.split_suite_prefix(key)
        if field in stage_truth.RESIDUAL_FIELDS:
            prefix = "" if suite is None else suite + "__"
            truth  = full_arrays[prefix + stage_truth.TRUTH_FIELD]
            model_arrays[prefix + stage_truth.RESIDUAL_FIELDS[field]] = model_curve_for_residual(full_arrays[key], truth)

    # the staging step must give back the original arrays, dtypes and key order
    rebuilt = stage_truth.restore_full_arrays(model_arrays, box_values)
    assert list(rebuilt) == list(full_arrays), f"{full_path}: key order differs"
    for key in full_arrays:
        same_values = np.array_equal(rebuilt[key], full_arrays[key])
        same_dtype  = rebuilt[key].dtype == full_arrays[key].dtype
        same_shape  = rebuilt[key].shape == full_arrays[key].shape
        assert same_values and same_dtype and same_shape, f"{full_path}: {key} is not rebuilt exactly"

    model_path = full_path.with_name(full_path.name[:-len(".npz")] + stage_truth.MODEL_FILE_SUFFIX)
    if stage_truth.is_compressed(full_path):
        np.savez_compressed(model_path, **model_arrays)
    else:
        np.savez(model_path, **model_arrays)
    return removed_keys


def main():
    '''
    Strip the files named on the command line, or every full file that already has a .model.npz.
    '''
    if len(sys.argv) > 1:
        full_paths = [Path(argument).resolve() for argument in sys.argv[1:]]
    else:
        full_paths = [stage_truth.full_path_of(model_path) for model_path in stage_truth.model_files()]

    box_values = stage_truth.load_box_values()
    for full_path in full_paths:
        removed_keys = strip_file(full_path, box_values)
        print(f"{full_path.relative_to(config.REPOSITORY_ROOT)}: removed {len(removed_keys)} arrays", flush=True)


if __name__ == "__main__":
    main()
