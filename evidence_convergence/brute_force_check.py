"""Brute-force check of the converged log Z_pred of one fold and one coefficient (a quick check of the converged-evidence run).

Integrates the engine's integrand (conditional fold prior times the held-out suite's likelihood) for a one-coefficient
set R on a uniform grid over +-SCAN_HALF_WIDTH prior sigma, then again on a fine grid around the grid maximum, and
prints both next to the engine's Gauss-Hermite value and the converged-evidence run's converged value.

What is integrated
    For the fold j whose held-out suite is <held-out suite> and R = {<coefficient>}:
        Z_pred,j(R) = int N(c_R | mu_R, Sigma_RR) prod_b L_b(c_R, c_-R(c_R); C_fit,b^(-j)) dc_R
    with mu_R, Sigma_RR the fold prior restricted to R, c_-R(c_R) the conditional prior mean of the other coefficients,
    and the product over every complete held-out box b of suite j (the engine's likelihood with the per-box C_fit).
    log Z_cross sums log Z_pred,j over the four folds. With one coefficient the integral is one-dimensional, so a very
    fine uniform grid gives an answer that needs no assumption about the shape of the integrand.

Where it sits in the pipeline
    a stand-alone check of converged_evidence.converged_log_z_pred (the converged log Z_cross terms); nothing reads
    its output, which is only printed.

Run (from the repository root, on one machine):
    PYTHONPATH=".:base_engine" V4_ANALYSIS_OUTPUT=<a scratch output folder> \
        python evidence_convergence/brute_force_check.py <key> <coefficient> <held-out suite> [<suite> ...]
"""
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

#####################################################################
# Paths and settings
#####################################################################
TRACK_DIR         = Path(__file__).resolve().parent                 # evidence_convergence/
REPOSITORY_ROOT       = TRACK_DIR.parent                                # the repository root
MULTISTART_DIR       = REPOSITORY_ROOT / "robust_fits"
ANALYSIS_SCRIPT   = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "analyse_form.py"
SCAN_HALF_WIDTH   = 8.0            # prior sigma: the coarse grid covers +-8 sigma of the conditional fold prior
COARSE_POINTS     = 2 ** 16 + 1    # coarse grid points (step 2.4e-4 prior sigma)
FINE_HALF_WIDTH   = 200            # coarse steps on each side of the coarse maximum for the fine grid
FINE_POINTS       = 20001          # fine grid points


def trapezoid_log_integral(log_values, step):
    '''
    log of the trapezoid-rule integral of exp(log_values) on a uniform grid.

    The sum is done in log space (log-sum-exp), so that integrands of order exp(1000) or exp(-1000), common for a
    likelihood over thousands of S values, neither overflow nor underflow.

    Parameters
    ----------

    log_values      ::   numpy.ndarray
                         1d array, log integrand on the grid

    step            ::   float
                         grid step


    Returns
    -------
    log_integral    :   float
                         log of the integral (nats)
    '''
    # trapezoid weights 1/2, 1, 1, ..., 1, 1/2, as logs
    log_weights      = np.zeros(len(log_values))
    log_weights[[0, -1]] = np.log(0.5)

    # log( step * sum_i w_i exp(log_values_i) )
    log_integral     = float(logsumexp(log_values + log_weights) + np.log(step))
    return log_integral


def main():
    '''
    Fit the folds of one form, then for each named held-out suite print the engine, converged and brute-force log Z_pred.

    Command-line arguments: <key> <coefficient> <held-out suite> [<suite> ...]; the coefficient is one name of the
    form's coefficient list (fold.coeff_order), the suites are IllustrisTNG, SIMBA, Astrid or Swift-EAGLE.
    '''
    model_key   = sys.argv[1]
    coefficient = sys.argv[2]
    suites      = sys.argv[3:]

    # analyse_form.py parses sys.argv when its body runs: give it the key and no step ("none" runs nothing)
    sys.argv    = [sys.argv[0], model_key, "--steps", "none"]
    sys.path.insert(0, str(MULTISTART_DIR))
    sys.path.insert(0, str(TRACK_DIR))

    # import the engine through the analysis script's module body (its main() does not run)
    analysis = runpy.run_path(str(ANALYSIS_SCRIPT), run_name="brute_force_check")      # body only, no main()
    v4_engine = analysis["v4_engine"]
    import converged_evidence

    #####################################################################
    # Fit the four leave-one-suite-out folds of the form, then install the converged evidence
    #####################################################################
    form          = v4_engine.comparison.form_from_submission(model_key, analysis["submission_of_key"](model_key))
    blocks, folds = v4_engine.fit_form(form)            # blocks: suite -> SuiteBlock; folds: held-out suite -> FoldFit
    v4_engine.install_fitted(form, folds, blocks)
    converged_evidence.install(v4_engine)
    evidence = v4_engine.evidence

    for suite in suites:
        fold  = folds[suite]                            # the fold whose held-out suite is `suite`
        block = blocks[suite]                           # all boxes of the held-out suite

        #####################################################################
        # the two estimates under test: the engine's Gauss-Hermite value and the converged value
        #####################################################################
        engine    = converged_evidence.ORIGINAL_FUNCTIONS["logZ_pred"](form, fold, block, [coefficient],
                                                                      v4_engine.config.REDSHIFTS)
        converged = converged_evidence.converged_log_z_pred(form, fold, block, [coefficient],
                                                            v4_engine.config.REDSHIFTS)

        #####################################################################
        # the same integrand, built here directly from the engine's pieces
        #####################################################################
        coefficient_order = fold.coeff_order
        R_indices         = [coefficient_order.index(coefficient)]
        # conditional fold prior on R: mean mu_R, covariance Sigma_RR, and c_R -> full vector with c_-R at its
        # conditional mean
        prior_mean_R, prior_covariance_R, full_coefficients = evidence.conditional(fold.s2.mu, fold.s2.Sigma,
                                                                                   R_indices)
        # the held-out suite's log-likelihood (per-box C_fit,b^(-j) in this engine; fold.cdisc is zero)
        log_likelihood    = evidence.make_loglik(form, block, block.cfv + fold.cdisc, v4_engine.config.REDSHIFTS)
        prior_sigma       = float(np.sqrt(prior_covariance_R[0, 0]))       # Stage-2 coordinates of the coefficient

        def log_integrand(coefficient_value):
            '''
            log of conditional prior times likelihood at one value of the coefficient.

            Parameters
            ----------

            coefficient_value   ::   float
                                     c_R in Stage-2 coordinates (log10 of the native value for a log-spaced
                                     nonlinear coefficient)


            Returns
            -------
            value               :   float
                                     log integrand (nats); -inf where the prediction is undefined
            '''
            coefficients_R = np.array([coefficient_value])
            log_prior      = evidence._log_gauss(coefficients_R, prior_mean_R, prior_covariance_R)
            native         = evidence.to_native(form, coefficient_order, full_coefficients(coefficients_R))
            value          = log_prior + log_likelihood(native)
            return value if np.isfinite(value) else -np.inf

        #####################################################################
        # coarse uniform grid over +-SCAN_HALF_WIDTH prior sigma around mu_R
        #####################################################################
        coarse_grid   = prior_mean_R[0] + prior_sigma * np.linspace(-SCAN_HALF_WIDTH, SCAN_HALF_WIDTH, COARSE_POINTS)
        coarse_step   = coarse_grid[1] - coarse_grid[0]
        coarse_values = np.array([log_integrand(value) for value in coarse_grid])
        coarse_log_z  = trapezoid_log_integral(coarse_values, coarse_step)

        #####################################################################
        # fine grid of FINE_POINTS points over +-FINE_HALF_WIDTH coarse steps around the coarse maximum: resolves a
        # mode narrower than the coarse step. It covers only that window (about +-0.05 prior sigma), so it equals the
        # full integral only when the integrand is concentrated there.
        #####################################################################
        peak_index    = int(np.argmax(coarse_values))
        fine_lower    = coarse_grid[max(peak_index - FINE_HALF_WIDTH, 0)]
        fine_upper    = coarse_grid[min(peak_index + FINE_HALF_WIDTH, COARSE_POINTS - 1)]
        fine_grid     = np.linspace(fine_lower, fine_upper, FINE_POINTS)
        fine_values   = np.array([log_integrand(value) for value in fine_grid])
        fine_log_z    = trapezoid_log_integral(fine_values, fine_grid[1] - fine_grid[0])

        # all four estimates in nats; the peak position is given in prior sigma from mu_R
        print(f"{model_key} R={{{coefficient}}} {suite}: engine {engine['logZ']:.4f}, converged {converged['logZ']:.4f} "
              f"({converged['route']}), brute force coarse {coarse_log_z:.4f}, fine around peak {fine_log_z:.4f}; "
              f"peak at {(coarse_grid[peak_index] - prior_mean_R[0]) / prior_sigma:+.4f} prior sigma", flush=True)


if __name__ == "__main__":
    main()
