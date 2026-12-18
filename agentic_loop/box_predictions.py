"""
Zero-shot and per-box MAP predictions of every complete held-out box at one set R, under either prior.

Each held-out box b of the held-out suite of fold j is predicted twice:
  zero-shot  S at the fold prior mean mu (no data of the box used)
  MAP        the coefficients c_R refitted to the box, then S at that point:
    gaussian   c_R refitted under N(mu_R, Sigma_RR) x the box likelihood, the others at their conditional mean
               (model_comparison_cfit.predictions_of_box -> p_engine_cfit.restricted_box_map)
    flat       c_R refitted under the flat prior between the fold's training-box bounds, the others at mu_O
               (flat_prior_map.flat_box_map); O denotes the coefficients outside R
From the predictions (one parallel pass):
  - the per-box losses L_0 (zero-shot) and L_MAP, each r^T [C_fit^(-j)]^-1 r with r = S_model - S_b;
  - chi^2_nu = sum_b L_MAP,b / (nu n_boxes), nu = 16 - M with M = |R| (the format of the earlier restricted rescoring
    summaries);
  - the fractional error: the rms over the 16 k nodes of (S_model - S_b)/(1 + S_b) = P_model/P_hydro - 1;
  - the money-plot residuals of SIMBA and the three representative boxes of every suite
    (heldout_fits_cfit.representative_boxes).
Worker tasks read FORM, FOLDS, BLOCKS, set by v4_engine.install_fitted before the pool forks.

Pipeline position: called by analysis/analyse_form.py (the post-loop analysis of every equation), which writes the
returned arrays and summaries to the analysis output folder (losses/, box_losses/, heldout_fits/, money_plot_bands/,
predictions/). All S arrays are on the 16-bin k grid of config.K_GRID (h/Mpc) at z = 0.
"""
import numpy as np

import v4_engine

# Engine modules, as installed by v4_engine
config            = v4_engine.config
comparison        = v4_engine.comparison
flat_prior_map    = v4_engine.flat_prior_map
heldout_fits_cfit = v4_engine.heldout_fits_cfit

#####################################################################
# Settings
#####################################################################
BOXES_PER_TASK   = 50                                    # held-out boxes per worker task
MONEY_PLOT_SUITE = comparison.MONEY_PLOT_SUITE          # SIMBA

# filled by v4_engine.install_fitted before the workers fork
FORM   = None          # core.engine.forms.Form being scored
FOLDS  = None          # held-out suite -> FoldFit (fold prior mu, Sigma; coefficient order)
BLOCKS = None          # suite -> SuiteBlock (S of every box, observables, whiteners)


def predictions_task(task):
    '''
    Zero-shot and MAP predictions of one chunk of the complete boxes of one held-out suite (a worker task).

    The chunk is rows first:stop of the suite's complete boxes (v4_engine.complete_box_rows), in block order.

    Parameters
    ----------

    task            ::   tuple
                         (suite, R as a tuple, prior "gaussian" or "flat", first, stop, bounds): bounds (lower,
                         upper) of the suite's fold for the flat prior, else None


    Returns
    -------
    result          :   tuple
                         (suite, first, rows, zero_shot (n, 16), map (n, 16), L_zero (n,), L_map (n,), at_bound (n,))
                         with n the boxes of the chunk; rows are block rows; at_bound marks flat-prior fits that end
                         at a bound
    '''
    suite, marginalized, prior, first, stop, bounds = task
    fold  = FOLDS[suite]
    block = BLOCKS[suite]
    rows  = v4_engine.complete_box_rows(block)[first:stop]

    zero_shots, map_predictions, zero_losses, map_losses, at_bounds = [], [], [], [], []
    for box in rows:
        # The whitener of the box (residuals whitened by C_fit,b^(-j)); truth is S_b, shape (16,)
        whitener = block.final_whitener.for_box(box)
        truth    = block.y[box]
        if prior == "gaussian" or len(marginalized) == 0:
            # Gaussian prior, or nothing refitted (R = {}: the same for both priors)
            zero_shot, map_prediction = comparison.predictions_of_box(FORM, fold, block, box, list(marginalized))
            at_bound = False
        else:
            # Flat prior with R non-empty: the zero-shot prediction comes from the Gaussian route with R = {}, the
            # bounded MAP from flat_prior_map. Observables and truth keep a leading box axis of length 1.
            observables = {name: values[[box]] for name, values in block.obs.items()}
            zero_shot, _ = comparison.predictions_of_box(FORM, fold, block, box, [])
            map_rows, at_bound = flat_prior_map.flat_box_map(FORM, observables, block.y[[box]], whitener, fold.s2.mu,
                                                             fold.coeff_order, list(marginalized), config.REDSHIFTS,
                                                             bounds)
            map_prediction = map_rows[0]                                       # (1, 16) -> (16,)

        # Losses r^T [C_fit,b^(-j)]^-1 r of both predictions
        zero_shots.append(zero_shot)
        map_predictions.append(map_prediction)
        zero_losses.append(comparison.box_loss(whitener, zero_shot, truth))
        map_losses.append(comparison.box_loss(whitener, map_prediction, truth))
        at_bounds.append(at_bound)
    return (suite, first, rows, np.array(zero_shots), np.array(map_predictions), np.array(zero_losses),
            np.array(map_losses), np.array(at_bounds))


def predict_all_boxes(pool, marginalized, prior, bounds_store=None):
    '''
    Predictions and losses of every complete held-out box at one set R.

    The boxes of each held-out suite are split into chunks of BOXES_PER_TASK, scored in parallel, then put back in
    a fixed order: suites in the order of FOLDS, boxes in block order.

    Parameters
    ----------

    pool            ::   multiprocessing.Pool
                         workers forked after v4_engine.install_fitted

    marginalized    ::   list
                         the set R

    prior           ::   str
                         "gaussian" or "flat"

    bounds_store    ::   dict or None
                         (held-out suite, R tuple) -> (lower, upper), needed for the flat prior with R non-empty


    Returns
    -------
    arrays          :   dict
                         suite (str per box), box_row, truth, zero_shot, map (each (n_boxes, 16) or (n_boxes,)),
                         L_zero, L_map, at_bound, k (the 16 k values, h/Mpc)
    '''
    #####################################################################
    # one task per chunk of BOXES_PER_TASK boxes of a held-out suite
    #####################################################################
    marginalized = tuple(marginalized)
    tasks = []
    for suite in FOLDS:
        bounds = None
        if prior == "flat" and marginalized:
            bounds = bounds_store[(suite, marginalized)]
        number_complete = len(v4_engine.complete_box_rows(BLOCKS[suite]))
        for first in range(0, number_complete, BOXES_PER_TASK):
            tasks.append((suite, marginalized, prior, first, min(first + BOXES_PER_TASK, number_complete), bounds))

    # Run the tasks, then sort the chunks by (suite order, first row) so the output order does not depend on the pool
    results = pool.map(predictions_task, tasks)
    suite_order = list(FOLDS)
    results = sorted(results, key=lambda result: (suite_order.index(result[0]), result[1]))

    #####################################################################
    # concatenate the chunks into one array per quantity (one entry per box)
    #####################################################################
    arrays = {"suite": [], "box_row": [], "truth": [], "zero_shot": [], "map": [], "L_zero": [], "L_map": [],
              "at_bound": []}
    for suite, _, rows, zero_shots, map_predictions, zero_losses, map_losses, at_bounds in results:
        arrays["suite"].extend([suite] * len(rows))
        arrays["box_row"].extend(int(row) for row in rows)
        arrays["truth"].extend(BLOCKS[suite].y[rows])
        arrays["zero_shot"].extend(zero_shots)
        arrays["map"].extend(map_predictions)
        arrays["L_zero"].extend(zero_losses)
        arrays["L_map"].extend(map_losses)
        arrays["at_bound"].extend(at_bounds)
    arrays = {name: np.array(values) for name, values in arrays.items()}
    arrays["k"] = np.asarray(config.K_GRID)
    return arrays


def loss_summary(key, form, marginalized, prior, arrays):
    '''
    Per-suite and pooled L_0, L_MAP, chi^2_nu and fractional error (the format of the earlier restricted rescoring
    summaries, plus the median over boxes of the rms fractional error and the share of flat-prior fits at a bound).

    The pooled L_zero, L_map and chi2_nu are means of the four per-suite values (each suite weighted equally); the
    pooled fractional-error medians and the at-bound fraction are taken over all boxes.

    Parameters
    ----------

    key             ::   str
                         model key (e.g. T64, S3, VD)

    form            ::   core.engine.forms.Form
                         the form

    marginalized    ::   list
                         the set R

    prior           ::   str
                         "gaussian" or "flat"

    arrays          ::   dict
                         output of predict_all_boxes


    Returns
    -------
    summary         :   dict
                         key, prior, marginalized, M, n_coeff, dof_per_box, suites, L_zero, L_map, chi2_nu,
                         fractional_rms_median, fractional_rms_zero_shot_median, at_bound_fraction
    '''
    # Degrees of freedom per box: 16 k bins x 1 redshift, minus the M refitted coefficients
    number_free = len(marginalized)
    dof_per_box = config.N_K * len(config.REDSHIFTS) - number_free                 # nu_b = 16 - M

    # rms over the 16 k bins of (S_model - S_b)/(1 + S_b) = P_model/P_hydro - 1, one value per box: (n_boxes,)
    fractional_map  = np.sqrt(np.mean(((arrays["map"] - arrays["truth"]) / (1 + arrays["truth"])) ** 2, axis=1))
    fractional_zero = np.sqrt(np.mean(((arrays["zero_shot"] - arrays["truth"]) / (1 + arrays["truth"])) ** 2, axis=1))

    #####################################################################
    # per held-out suite (in the order the suites appear in the arrays)
    #####################################################################
    summary = {"key": key, "prior": prior, "marginalized": list(marginalized), "M": number_free,
               "n_coeff": form.n_coeff, "dof_per_box": dof_per_box, "suites": {}}
    for suite in dict.fromkeys(arrays["suite"]):
        in_suite        = arrays["suite"] == suite
        map_losses      = arrays["L_map"][in_suite]
        number_of_boxes = int(in_suite.sum())
        summary["suites"][suite] = {"n_boxes": number_of_boxes,
                                    "L_zero": float(np.mean(arrays["L_zero"][in_suite])),
                                    "L_map": float(np.mean(map_losses)),
                                    "chi2_nu": float(np.sum(map_losses)) / (dof_per_box * number_of_boxes),
                                    "fractional_rms_median": float(np.median(fractional_map[in_suite])),
                                    "at_bound_fraction": float(np.mean(arrays["at_bound"][in_suite]))}

    #####################################################################
    # pooled: suite means of the losses, box medians of the fractional error
    #####################################################################
    suite_values = list(summary["suites"].values())
    summary["L_zero"]  = float(np.mean([values["L_zero"] for values in suite_values]))
    summary["L_map"]   = float(np.mean([values["L_map"] for values in suite_values]))
    summary["chi2_nu"] = float(np.mean([values["chi2_nu"] for values in suite_values]))
    summary["fractional_rms_median"]           = float(np.median(fractional_map))
    summary["fractional_rms_zero_shot_median"] = float(np.median(fractional_zero))
    summary["at_bound_fraction"]               = float(np.mean(arrays["at_bound"]))
    return summary


def figure_arrays(arrays):
    '''
    The money-plot bands of SIMBA and the three representative boxes of every held-out suite, taken from the
    predictions (the formats of the earlier money_plot_bands/ and heldout_fits/ outputs).

    The representative boxes are the complete boxes closest to the 10th, 50th and 90th percentiles of S at the last
    k bin (k = 9.92 h/Mpc), strongest suppression first.

    Parameters
    ----------

    arrays          ::   dict
                         output of predict_all_boxes


    Returns
    -------
    band_arrays     :   dict
                         residual, residual_zero_shot, truth (boxes, 16) of the money-plot suite; k; suite

    example_arrays  :   dict
                         k, and per suite: rows (3,), truth, zs, map (3, 16), keyed "<suite>__rows" etc.
    '''
    #####################################################################
    # money-plot bands: fractional residual P_model/P_hydro - 1 of every SIMBA box
    #####################################################################
    in_money_suite = arrays["suite"] == MONEY_PLOT_SUITE
    truth          = arrays["truth"][in_money_suite]
    band_arrays = {"residual": (arrays["map"][in_money_suite] - truth) / (1 + truth),             # P_model/P_hydro - 1
                   "residual_zero_shot": (arrays["zero_shot"][in_money_suite] - truth) / (1 + truth),
                   "truth": truth, "k": arrays["k"], "suite": MONEY_PLOT_SUITE}

    #####################################################################
    # three representative boxes per held-out suite
    #####################################################################
    example_arrays = {"k": arrays["k"]}
    for suite in FOLDS:
        representative_rows = heldout_fits_cfit.representative_boxes(BLOCKS[suite])
        # Find each representative block row among the predicted boxes (position in the flat arrays)
        positions = []
        for row in representative_rows:
            match = np.where((arrays["suite"] == suite) & (arrays["box_row"] == row))[0]
            positions.append(int(match[0]))
        example_arrays[f"{suite}__rows"]  = np.array(representative_rows)
        example_arrays[f"{suite}__truth"] = arrays["truth"][positions]          # (3, 16)
        example_arrays[f"{suite}__zs"]    = arrays["zero_shot"][positions]      # (3, 16)
        example_arrays[f"{suite}__map"]   = arrays["map"][positions]            # (3, 16)
    return band_arrays, example_arrays
