"""Converged log Z_cross and the per-box grid fix for the v4 analysis.

install() first installs the multistart fits (robust_fits/robust_fits.py, unchanged: multistart MAP fits and converged
per-box evidence), then changes three things at run time:

  grid fix       robust_fits.converged_window_integral. The multistart run started a window widened past 257 points per axis
                 (2-D) at the 513-point cap, so its step was never halved and the box was accepted unchecked. Now a
                 long window starts coarser, at most (cap - 1) / 4 + 1 points per axis, so the step is halved at least
                 MINIMUM_HALVINGS times.
  log Z_cross    evidence.logZ_pred (called per fold by scoring.logZ_cross_many). The engine centred Gauss-Hermite by
                 one BFGS run from the prior mean, so a missed mode went unseen, and its +4-node check was not stored.
                 Now the same integrand (conditional fold prior times the held-out suite's likelihood) goes through
                 the multistart run's procedure: scan, modes, Gauss-Hermite only if it passes every check, otherwise the trapezoid
                 rule with the step halved until the log integral changes by less than GRID_TOLERANCE.
  diagnostics    every integral (per box and set R, or per fold and set R for log Z_cross) appends one JSON line to
                 the folder named by the environment variable DIAGNOSTICS_VARIABLE; for log Z_cross the record also
                 holds the engine's estimate and its checks.

No file of the v4 or multistart folders is edited: every change is made in memory, by assigning new functions to
module attributes, so robust_fits.py stays exactly the file the multistart run imported.

Notation (as in the paper)
    fold j       leave-one-suite-out fold: the fold prior N(mu, Sigma) is fitted to the three training suites (Stage 2),
                 suite j is held out
    R            the set of marginalized coefficients (|R| <= 2 on the ladder); c_R their values, mu_R and Sigma_RR the
                 fold prior restricted to them, c_-R(c_R) the conditional prior mean of the other coefficients
    u            whitened prior coordinates, c_R = mu_R + L u with L L^T = Sigma_RR (Cholesky), so the prior is N(0, I)
                 in u and +-8 in u means +-8 prior sigma
    log Z_b(R)   per-box evidence of held-out box b; summed over boxes and folds it is the paper's score log Z
    log Z_cross  the suite-level evidence: the box product sits inside the integral, sum over folds of log Z_pred,j(R)

Where it sits in the pipeline
    installed by evidence_convergence/analyse_form_converged.py (and brute_force_check.py) before the analysis of a
    form starts; its records are summarised by compare_converged.py. The converged per-box Gaussian scores of the
    paper (results/converged_evidence/) come from this module.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import robust_fits

#####################################################################
# Settings
#####################################################################
MINIMUM_HALVINGS     = 2                       # a long window starts coarser, so that its step can still be halved
                                               # this often before the cap (2-D: at most 129 -> 257 -> 513 points)
DIAGNOSTICS_VARIABLE = "CONVERGED_DIAGNOSTICS"   # environment variable: folder for the JSON-lines records; unset = none
ENGINE_TOLERANCE     = 0.01                    # nats: the engine's own +4-node tolerance (evidence.QUAD_CONV_TOL)

# set by install(): the v4 modules and the replaced functions
EVIDENCE           = None          # core.engine.evidence (logZ_pred, gh_integrate, conditional, QUAD_NODES, ...)
PER_BOX_EVIDENCE   = None          # perbox_evidence/per_box_evidence.py (SCAN_POINTS, SCAN_HALF_WIDTH, ...)
ORIGINAL_FUNCTIONS = {}            # name -> the engine function before it was replaced


#####################################################################
# 1. grid fix
#####################################################################
def fixed_window_integral(log_density, window):
    '''
    The integral over one window, as robust_fits.converged_window_integral (trapezoid rule, step halved until the log
    integral changes by less than GRID_TOLERANCE, window widened when its edge holds more than EDGE_LIMIT), but a long
    window starts coarser so that the step is always halved at least MINIMUM_HALVINGS times before MAX_GRID_POINTS.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float

    window              ::   dict
                             a window of robust_fits.mode_window (widened in place when needed)


    Returns
    -------
    result              :   dict
                             log_integral, conv_delta (last change, nats), converged, edge_fraction, grid_points
    '''
    #####################################################################
    # the largest starting grid that can still be halved MINIMUM_HALVINGS times before the cap
    #####################################################################
    dimension      = len(window["centre"])                                # |R|, 1 or 2
    grid_cap       = robust_fits.MAX_GRID_POINTS[dimension]               # total grid points allowed (2-D: 513^2)
    largest_axis   = int(np.floor(grid_cap ** (1.0 / dimension)))         # points per axis at the cap (2-D: 513)
    halving_factor = 2 ** MINIMUM_HALVINGS
    largest_start  = (largest_axis - 1) // halving_factor + 1             # p -> 2p - 1 this often still fits

    # each pass integrates the window to convergence; a pass that leaves too much of the integral on the window edge
    # widens the window and starts again (at most MAX_EXPANSIONS widenings)
    for _ in range(robust_fits.MAX_EXPANSIONS + 1):
        # first grid: step INITIAL_STEP in t (Laplace sigma), capped at largest_start points per axis
        widest_extent   = float(np.max(window["upper"] - window["lower"]))
        points_per_axis = int(np.ceil(widest_extent / robust_fits.INITIAL_STEP)) + 1
        points_per_axis = min(points_per_axis, largest_start)            # a very long window: a coarser start
        points_per_axis = points_per_axis - (points_per_axis + 1) % 2    # odd, for nested halving
        log_integral, edge_fraction, values = robust_fits.trapezoid_log_integral(log_density, window,
                                                                                 points_per_axis, None)

        # halve the step (p points -> 2p - 1 points, the old points are reused) until the log integral changes by
        # less than GRID_TOLERANCE nats or the next grid would pass the cap; conv_delta stays inf if never halved
        conv_delta = np.inf
        converged  = False
        while (2 * points_per_axis - 1) ** dimension <= grid_cap:
            points_per_axis = 2 * points_per_axis - 1
            finer_integral, edge_fraction, values = robust_fits.trapezoid_log_integral(log_density, window,
                                                                                       points_per_axis, values)
            conv_delta   = abs(finer_integral - log_integral)
            log_integral = finer_integral
            if conv_delta < robust_fits.GRID_TOLERANCE:
                converged = True
                break

        # the window holds the integral if its outermost grid points carry at most EDGE_LIMIT of it
        if edge_fraction <= robust_fits.EDGE_LIMIT:
            break
        half_extent     = 0.5 * (window["upper"] - window["lower"])
        window["lower"] = window["lower"] - half_extent                   # widen by 50% on each side
        window["upper"] = window["upper"] + half_extent
    return {"log_integral": log_integral, "conv_delta": float(conv_delta), "converged": converged,
            "edge_fraction": edge_fraction, "grid_points": points_per_axis ** dimension}


#####################################################################
# 2. the converged integral of any log density in whitened prior coordinates
#####################################################################
def converged_log_integral(log_density, dimension):
    '''
    log of the integral of exp(log_density) over u (whitened prior coordinates), by the multistart run's procedure:
      1. scan log_density over +-SCAN_HALF_WIDTH prior sigma;
      2. find its modes (robust_fits.posterior_modes);
      3. Gauss-Hermite at the mode if there is one mode, its Hessian is positive definite, the outer-node weight is at
         most TAIL_LIMIT, +4 nodes agree within GH_TOLERANCE and every high scan point lies in the mode's window;
      4. otherwise the trapezoid rule over non-overlapping windows around the modes (fixed_window_integral).
    The body of robust_fits.converged_box_log_evidence after its integrand is built, so the per-box evidence and
    log Z_cross are integrated the same way.

    Parameters
    ----------

    log_density         ::   function
                             1d array u -> float, normalised so that int exp(log_density) du is the evidence

    dimension           ::   int
                             |R|, 1 or 2


    Returns
    -------
    result              :   dict
                             logZ, route ("quadrature" or "dense_grid"), tail_mass, conv_delta (last change of the
                             accepted estimate, nats), hessian_pd, edge_fraction, gauss_hermite, far_mode_gap,
                             number_of_modes, number_uncovered, converged, grid_points
    '''
    #####################################################################
    # 1-2. scan and modes
    #####################################################################
    # the same scan as the per-box evidence: 41 points (|R| = 1) or 21 x 21 points (|R| = 2) over +-8 prior sigma in u
    points_per_axis = PER_BOX_EVIDENCE.SCAN_POINTS[dimension]
    scan_edge       = np.full(dimension, PER_BOX_EVIDENCE.SCAN_HALF_WIDTH)
    scan_points     = robust_fits.regular_points(-scan_edge, scan_edge, points_per_axis)        # (n_scan, d)
    scan_values     = np.array([log_density(point) for point in scan_points])                   # (n_scan,), nats
    scan_values     = np.where(np.isfinite(scan_values), scan_values, -np.inf)                  # NaN/inf -> 0 density
    scan_step       = 2.0 * PER_BOX_EVIDENCE.SCAN_HALF_WIDTH / (points_per_axis - 1)            # prior sigma

    # polished modes (highest first, each with its Laplace covariance), and the integration windows around them
    modes           = robust_fits.posterior_modes(log_density, scan_points, scan_values, dimension, points_per_axis)
    windows, number_uncovered = robust_fits.integration_windows(modes, scan_points, scan_values, scan_step)

    #####################################################################
    # 3. Gauss-Hermite at a single, Gaussian-looking mode
    #####################################################################
    # Gauss-Hermite on the Gaussian N(mode, Laplace covariance) with the engine's node count, and again with 4 more
    # nodes: their difference measures how well the quadrature has converged; tail_mass is the share of the
    # estimate carried by the outermost nodes (large when the integrand is broader than the Laplace Gaussian)
    best_mode       = modes[0]
    number_of_nodes = EVIDENCE.QUAD_NODES[dimension]
    gh_log_z, tail_mass = EVIDENCE.gh_integrate(log_density, best_mode["mode"], best_mode["covariance"],
                                                number_of_nodes)
    gh_more_nodes, _    = EVIDENCE.gh_integrate(log_density, best_mode["mode"], best_mode["covariance"],
                                                number_of_nodes + 4)
    gh_delta            = abs(gh_more_nodes - gh_log_z)                                  # nats
    result = {"logZ": gh_log_z, "route": "quadrature", "tail_mass": tail_mass, "conv_delta": gh_delta,
              "hessian_pd": best_mode["positive_definite"], "edge_fraction": None, "gauss_hermite": gh_log_z,
              "far_mode_gap": (best_mode["value"] - modes[1]["value"]) if len(modes) > 1 else None,
              "number_of_modes": len(modes), "number_uncovered": number_uncovered, "converged": True,
              "grid_points": 0}

    # accept Gauss-Hermite only if every check passes: one mode, positive-definite Hessian, small tail weight,
    # +4 nodes agree, and no high scan point outside the mode's window
    gaussian_enough = (len(modes) == 1 and best_mode["positive_definite"] and tail_mass <= robust_fits.TAIL_LIMIT
                       and gh_delta < robust_fits.GH_TOLERANCE and number_uncovered == 0)
    if gaussian_enough:
        return result

    #####################################################################
    # 4. converged trapezoid rule over the windows
    #####################################################################
    # the windows do not overlap, so the total integral is the sum of the window integrals: a log-sum-exp of their
    # logs; the result counts as converged only if every window converged
    window_results = [fixed_window_integral(log_density, window) for window in windows]
    result.update({"logZ": float(logsumexp([window["log_integral"] for window in window_results])),
                   "route": "dense_grid",
                   "conv_delta": max(window["conv_delta"] for window in window_results),
                   "edge_fraction": max(window["edge_fraction"] for window in window_results),
                   "converged": all(window["converged"] for window in window_results),
                   "grid_points": int(sum(window["grid_points"] for window in window_results))})
    return result


#####################################################################
# 3. per-box evidence with records
#####################################################################
def recorded_box_log_evidence(form, fold, single, marginalized, check_convergence):
    '''
    log Z_b(R) of one box by the multistart run's converged_box_log_evidence (with the grid fix installed into it), plus one
    diagnostics record (replaces per_box_evidence.robust_box_log_evidence, same arguments and result).

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    fold                ::   core.engine.evidence.FoldFit
                             fold whose held-out suite holds the box

    single              ::   core.engine.evidence.SuiteBlock
                             one-box block

    marginalized        ::   tuple
                             names of R (non-empty, at most 2)

    check_convergence   ::   bool
                             passed on (unused by the multistart run: every box is checked)


    Returns
    -------
    result              :   dict
                             output of robust_fits.converged_box_log_evidence
    '''
    # the integral itself (robust_fits.converged_box_log_evidence calls robust_fits.converged_window_integral through
    # the module attribute, so the grid fix installed by install() is used)
    start  = time.time()
    result = robust_fits.converged_box_log_evidence(form, fold, single, marginalized, check_convergence)

    # one JSON line: which box set and suite, the result's diagnostics and the wall-clock time in seconds
    record = {"kind": "box", "suite": str(fold.held_out), "R": "+".join(marginalized)}
    record.update(integral_record(result))
    record["seconds"] = round(time.time() - start, 3)
    write_record(record)
    return result


#####################################################################
# 4. converged log Z_pred of one fold (the terms of log Z_cross)
#####################################################################
def converged_log_z_pred(form, fold, block, R_names, redshifts, n_nodes=None, check_conv=True):
    '''
    log Z_pred of one held-out suite for the set R, converged (replaces evidence.logZ_pred, same arguments and result
    keys). R = {} is the engine's exact value. Otherwise the engine's integrand, the conditional fold prior
    N(mu_R, Sigma_RR) times the held-out suite's likelihood, is integrated by converged_log_integral in whitened
    prior coordinates c_R = mu_R + L u; the engine's Gauss-Hermite estimate and its checks are recorded next to it.
    A set with |R| > 2 (no grid route) keeps the engine's estimate and is recorded as "engine_only".

    Parameters
    ----------

    form                ::   core.engine.forms.Form
                             the form being scored

    fold                ::   core.engine.evidence.FoldFit
                             the fold (fold prior fold.s2.mu, fold.s2.Sigma)

    block               ::   core.engine.evidence.SuiteBlock
                             the held-out suite's block

    R_names             ::   list
                             names of the marginalized coefficients

    redshifts           ::   tuple
                             redshifts of the block

    n_nodes             ::   int or None
                             Gauss-Hermite nodes of the engine estimate (None: the engine's default)

    check_conv          ::   bool
                             whether the engine estimate is rechecked with +4 nodes (always done when |R| > 0 here)


    Returns
    -------
    result              :   dict
                             logZ, n_nodes, tail_mass, hessian_pd, converged, conv_delta, route, and the engine's
                             engine_logZ, engine_conv_delta, engine_tail_mass, engine_hessian_pd
    '''
    # R = {}: no integral, log Z_pred is the likelihood at the fold mean; the engine's value is exact
    engine_log_z_pred = ORIGINAL_FUNCTIONS["logZ_pred"]
    if not R_names:
        return engine_log_z_pred(form, fold, block, R_names, redshifts, n_nodes, check_conv)

    # the engine's own estimate (BFGS centre from mu_R, then Gauss-Hermite), always with its +4-node check, kept for
    # the record so the two can be compared
    start  = time.time()
    engine = engine_log_z_pred(form, fold, block, list(R_names), redshifts, n_nodes, True)
    engine_record = {"engine_logZ": float(engine["logZ"]), "engine_conv_delta": float(engine["conv_delta"]),
                     "engine_tail_mass": float(engine["tail_mass"]), "engine_hessian_pd": bool(engine["hessian_pd"]),
                     "engine_converged": bool(engine["converged"])}

    # |R| > 2 has no grid route (MAX_GRID_POINTS covers 1 and 2): keep the engine's estimate and record it as such
    dimension = len(R_names)
    if dimension not in robust_fits.MAX_GRID_POINTS:
        result = dict(engine)
        result.update(engine_record)
        result["route"] = "engine_only"
        record = {"kind": "zcross", "suite": str(fold.held_out), "R": "+".join(R_names), "logZ": float(engine["logZ"]),
                  "route": "engine_only", "converged": bool(engine["converged"]),
                  "conv_delta": float(engine["conv_delta"]), **engine_record,
                  "seconds": round(time.time() - start, 3)}
        write_record(record)
        return result

    #####################################################################
    # the engine's integrand, in whitened prior coordinates
    #####################################################################
    coefficient_order = fold.coeff_order
    R_indices         = [coefficient_order.index(name) for name in R_names]

    # conditional fold prior on R (mu_R, Sigma_RR) and the map c_R -> full coefficient vector with c_-R at its
    # conditional prior mean, exactly as inside the engine's logZ_pred
    prior_mean_R, prior_covariance_R, full_coefficients = EVIDENCE.conditional(fold.s2.mu, fold.s2.Sigma, R_indices)
    # the held-out suite's log-likelihood: a product over all its complete boxes (per-box C_fit,b^(-j) in this
    # engine; fold.cdisc is zero and only checked)
    log_likelihood    = EVIDENCE.make_loglik(form, block, block.cfv + fold.cdisc, redshifts)

    # change of variables c_R = mu_R + L u: dc_R = |det L| du, and log |det L| = sum of log diag(L) for a Cholesky
    # factor, so adding log_jacobian keeps the integral over u equal to the integral over c_R
    prior_cholesky    = np.linalg.cholesky(prior_covariance_R)
    log_jacobian      = float(np.sum(np.log(np.diag(prior_cholesky))))

    def log_density(whitened_values):                      # int exp(log_density) du = Z_pred
        '''
        log of conditional prior times likelihood at one point in whitened prior coordinates, plus the log Jacobian.

        Parameters
        ----------

        whitened_values     ::   numpy.ndarray
                                 1d array u of length |R|


        Returns
        -------
        value               :   float
                                 log integrand (nats); -inf where the prediction is undefined
        '''
        coefficients_R = prior_mean_R + prior_cholesky @ whitened_values
        log_prior      = EVIDENCE._log_gauss(coefficients_R, prior_mean_R, prior_covariance_R)
        native         = EVIDENCE.to_native(form, coefficient_order, full_coefficients(coefficients_R))
        return log_prior + log_likelihood(native) + log_jacobian

    # the integral by the multistart run's procedure (Gauss-Hermite if it passes every check, else the grid)
    converged = converged_log_integral(log_density, dimension)

    # the engine's result keys (so log Z_cross is assembled as before), the engine's estimate next to them, and
    # one diagnostics record
    result = {"logZ": float(converged["logZ"]), "n_nodes": EVIDENCE.QUAD_NODES[dimension],
              "tail_mass": float(converged["tail_mass"]), "hessian_pd": bool(converged["hessian_pd"]),
              "converged": bool(converged["converged"]), "conv_delta": float(converged["conv_delta"]),
              "route": converged["route"], **engine_record}
    record = {"kind": "zcross", "suite": str(fold.held_out), "R": "+".join(R_names)}
    record.update(integral_record(converged))
    record.update(engine_record)
    record["seconds"] = round(time.time() - start, 3)
    write_record(record)
    return result


#####################################################################
# 5. records
#####################################################################
def integral_record(result):
    '''
    The fields of one integral's result that go into its diagnostics record.

    Parameters
    ----------

    result              ::   dict
                             output of converged_log_integral or robust_fits.converged_box_log_evidence


    Returns
    -------
    record              :   dict
                             logZ, route, converged, conv_delta (None: never halved), grid_points, number_of_modes,
                             number_uncovered, tail_mass, hessian_pd
    '''
    conv_delta = result["conv_delta"]
    record = {"logZ": float(result["logZ"]),
              "route": result["route"],
              "converged": bool(result["converged"]),
              "conv_delta": float(conv_delta) if np.isfinite(conv_delta) else None,
              "grid_points": int(result["grid_points"]),
              "number_of_modes": int(result["number_of_modes"]),
              "number_uncovered": int(result["number_uncovered"]),
              "tail_mass": float(result["tail_mass"]),
              "hessian_pd": bool(result["hessian_pd"])}
    return record


def write_record(record):
    '''
    Append one record to this process's JSON-lines file in the folder named by DIAGNOSTICS_VARIABLE (nothing when
    the variable is unset).

    Parameters
    ----------

    record              ::   dict
                             JSON-serialisable record
    '''
    diagnostics_folder = os.environ.get(DIAGNOSTICS_VARIABLE)
    if not diagnostics_folder:
        return
    Path(diagnostics_folder).mkdir(parents=True, exist_ok=True)

    # one file per process (the worker pools run many processes at once), so no two processes append to the same
    # file; JSON lines: one JSON object per line, read back by compare_converged.read_records
    diagnostics_file = Path(diagnostics_folder) / f"records_{os.getpid()}.jsonl"
    with open(diagnostics_file, "a") as handle:
        handle.write(json.dumps(record) + "\n")


#####################################################################
# Installation
#####################################################################
def install(v4_engine):
    '''
    Install the multistart fits (robust_fits.install), then the grid fix, the recorded per-box evidence and the converged
    log Z_pred. Call it after importing v4_engine and before any worker pool forks.

    Parameters
    ----------

    v4_engine           ::   module
                             the imported agentic_loop/v4_engine.py
    '''
    global EVIDENCE, PER_BOX_EVIDENCE
    # first the multistart run's three replacements (Gaussian MAP, flat MAP, per-box evidence)
    robust_fits.install(v4_engine)
    EVIDENCE         = v4_engine.evidence
    PER_BOX_EVIDENCE = v4_engine.per_box_evidence

    # keep the engine's functions (called by the replacements and by brute_force_check.py); on a second call this
    # step is skipped, so the stored originals are never overwritten by the replacements
    if ORIGINAL_FUNCTIONS:
        return                                                    # installed already
    ORIGINAL_FUNCTIONS["converged_window_integral"] = robust_fits.converged_window_integral
    ORIGINAL_FUNCTIONS["logZ_pred"]                 = EVIDENCE.logZ_pred
    assert abs(EVIDENCE.QUAD_CONV_TOL - ENGINE_TOLERANCE) < 1e-12, "the engine's +4-node tolerance changed"

    # the replacements: callers look these functions up through the module attribute at call time, so the new
    # versions are used everywhere from now on (per_box_evidence's own robust_box_log_evidence is replaced a second
    # time here, over robust_fits.converged_box_log_evidence, by its recorded version)
    robust_fits.converged_window_integral    = fixed_window_integral
    PER_BOX_EVIDENCE.robust_box_log_evidence = recorded_box_log_evidence
    EVIDENCE.logZ_pred                       = converged_log_z_pred


def check_installed(v4_engine):
    '''
    Assert that the multistart and converged-evidence runs are both in place.

    Parameters
    ----------

    v4_engine           ::   module
                             the imported v4_engine
    '''
    assert v4_engine.p_engine_cfit.restricted_box_map is robust_fits.robust_restricted_box_map, "multistart MAP missing"
    assert robust_fits.converged_window_integral is fixed_window_integral, "grid fix not installed"
    assert v4_engine.per_box_evidence.robust_box_log_evidence is recorded_box_log_evidence, "per-box evidence missing"
    assert v4_engine.evidence.logZ_pred is converged_log_z_pred, "log Z_pred not replaced"
