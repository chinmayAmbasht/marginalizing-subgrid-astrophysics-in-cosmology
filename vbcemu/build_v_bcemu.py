"""Build V_bcemu: the LSST Y10 survey covariance of the suppression S(k) when S is restricted to the BCemu family.

V_survey (vsurvey/vsurvey_engine.py) leaves all 16 node amplitudes of S free, so above k ~ 2 h/Mpc the
survey barely constrains S (sigma ~ 100-800 %). Restricting S to the 3-parameter BCemu2021 family
(log10Mc, theta_ej, delta_eta) with Shivam's Gaussian priors on those three parameters gives
    F_theta  = J^T W_survey,marg J + diag(prior_sigma^-2),     J = dS/dtheta = B_fid * d ln B / d theta   (16 x 3)
    V_bcemu  = J F_theta^-1 J^T                                                                            (16 x 16)
the orange curve of shear_response/figs/out/bcemu_projection.png (about 0.4 % at k = 0.36, 3.4 % at k = 9.92).
With those priors delta_eta is set by its prior alone (posterior sigma 0.069 against prior 0.070; the survey alone gives
0.95), so the small-scale width of V_bcemu is the prior's. The Gaussian priors may be too restrictive
for the whole CAMELS set; informed flat priors may be better. Hence a second variant:
    flat      the same linearized survey likelihood N(theta_fid, F_data^-1), F_data = J^T W_survey,marg J, times a flat
              prior on the BCemu emulator domain (FLAT_BOUNDS, the domain used in Shivam's forecast_bcemu_fisher.py),
              V_bcemu,flat = J Cov[theta] J^T with Cov[theta] the covariance of that truncated Gaussian (Monte Carlo).
Both are covariances of the absolute residual Delta S at the 16 nodes, like V_survey, and have rank 3.
V_bcemu_flat is the survey covariance C_survey of the paper's likelihood C_fit = C_fv/h + C_survey: the per-box engine
(agentic_loop/v4_engine.py) reads it from the output file.

Notation: B = 1 + S = P_hydro/P_DMO is the BCemu baryonic boost, B_fid its value at the fiducial parameters theta_fid,
and W_survey,marg the 16 x 16 Fisher matrix of the node amplitudes of S from LSST Y10 cosmic shear with the cosmological
parameters marginalized. "Shivam" is S. Pandey, who computed the shear response and the BCemu derivatives
(shear_response/). The figure and forecast script named above belong to that computation and are not in this release.

Inputs:  Shivam's shear_response/bcemu_fisher_s8/posterior.npz (d ln B / d theta, B_fid, priors) and
         shear_response/shear_response_covariance/fold_matrices.npz (W_survey_marg). A rerun reproduces the included
         vbcemu/out/v_bcemu.npz exactly (fixed random seed).
Output:  vbcemu/out/v_bcemu.npz   (k, V_bcemu_gauss, V_bcemu_flat, V_survey, jacobian_s, boost_fid,
                                                 prior_sigma, flat_lower, flat_upper, theta_fid, names)
Run (from the repository root):  python vbcemu/build_v_bcemu.py
"""
from pathlib import Path

import numpy as np

#####################################################################
# Settings
#####################################################################
TRACK_DIR       = Path(__file__).resolve().parent          # vbcemu/
REPOSITORY_ROOT     = TRACK_DIR.parent                         # the repository root
SHIVAM_OUT_DIR  = REPOSITORY_ROOT / "shear_response"
POSTERIOR_FILE  = SHIVAM_OUT_DIR / "bcemu_fisher_s8" / "posterior.npz"
W_FILE          = SHIVAM_OUT_DIR / "shear_response_covariance" / "fold_matrices.npz"
OUTPUT_FILE     = TRACK_DIR / "out" / "v_bcemu.npz"
BCEMU_NAMES     = ("log10Mc", "theta_ej", "delta_eta")     # the three BCemu2021 baryonic parameters kept free
FLAT_BOUNDS     = {"log10Mc": (11.0, 15.0), "theta_ej": (2.0, 8.0), "delta_eta": (0.05, 0.4)}   # BCemu domain
FLAT_DRAWS      = 4_000_000          # Gaussian draws before truncation to the flat box
FLAT_BATCH      = 500_000            # draws per batch, to bound memory (FLAT_DRAWS is a multiple of it)
RANDOM_SEED     = 20261209
EXPECTED_RANK   = 3                  # J is 16 x 3, so J (...) J^T has rank 3
PERCENT         = 100.0


def bcemu_covariance(node_fisher, jacobian_s, prior_sigma):
    """
    Covariance of S at the 16 nodes when S is restricted to the BCemu family with Gaussian parameter priors.
    This is the linear (Fisher) propagation: the parameter Fisher matrix is the survey Fisher projected onto the
    three parameters plus the prior precision, and its inverse is mapped back to S with the Jacobian.

    Parameters
    ----------
    node_fisher  :: np.ndarray (16, 16)
                     free-node Fisher of absolute S, cosmology marginalized (W_survey,marg)
    jacobian_s   :: np.ndarray (16, 3)
                     dS/dtheta at the 16 nodes for the BCemu parameters
    prior_sigma  :: np.ndarray (3,)
                     Gaussian prior widths on the BCemu parameters

    Returns
    -------
    covariance   :: np.ndarray (16, 16)
                     V_bcemu = J F_theta^-1 J^T, symmetric
    """
    parameter_fisher = jacobian_s.T @ node_fisher @ jacobian_s                # F_data = J^T W J, (3, 3)
    parameter_fisher = parameter_fisher + np.diag(prior_sigma ** -2)          # F_theta = F_data + prior precision
    covariance       = jacobian_s @ np.linalg.inv(parameter_fisher) @ jacobian_s.T
    covariance       = 0.5 * (covariance + covariance.T)                  # symmetric to round-off
    return covariance


def truncated_gaussian_covariance(mean, covariance, lower, upper, number_of_draws, batch_size, seed):
    """
    Covariance of a Gaussian restricted to a box (a Gaussian likelihood times a flat prior), by Monte Carlo.
    Rejection sampling: draw from the Gaussian, keep the draws inside the box, and take their sample covariance.

    Parameters
    ----------
    mean             :: np.ndarray (n,)
                         Gaussian mean (the fiducial parameters)
    covariance       :: np.ndarray (n, n)
                         Gaussian covariance (F_data^-1)
    lower, upper     :: np.ndarray (n,)
                         box of the flat prior
    number_of_draws  :: int
                         Gaussian draws before truncation
    batch_size       :: int
                         draws per batch
    seed             :: int
                         random seed

    Returns
    -------
    box_covariance   :: np.ndarray (n, n)
                         covariance of the draws inside the box
    acceptance       :: float
                         fraction of draws inside the box
    """
    generator     = np.random.default_rng(seed)
    cholesky      = np.linalg.cholesky(covariance)                 # covariance = L L^T
    accepted      = []
    for _ in range(number_of_draws // batch_size):
        unit_draws = generator.standard_normal((batch_size, len(mean)))   # (batch_size, n), N(0, I)
        draws      = mean + unit_draws @ cholesky.T                       # each row ~ N(mean, covariance)
        inside     = np.all((draws >= lower) & (draws <= upper), axis=1)  # (batch_size,) inside the box
        accepted.append(draws[inside])
    accepted       = np.concatenate(accepted)                      # (accepted draws, n)
    box_covariance = np.cov(accepted.T)                            # np.cov wants variables along rows
    acceptance     = len(accepted) / number_of_draws
    return box_covariance, acceptance


def main():
    """Build both V_bcemu variants from Shivam's outputs, print their widths next to V_survey's, and save them."""
    # read the BCemu derivatives and the survey Fisher matrix; keep the rows of the three baryonic parameters
    posterior       = np.load(POSTERIOR_FILE)
    fold_matrices   = np.load(W_FILE)
    parameter_names = [str(name) for name in posterior["names"]]
    baryon_rows     = [parameter_names.index(name) for name in BCEMU_NAMES]

    k_nodes       = posterior["k"]                                       # h/Mpc
    boost_fid     = posterior["ratio_fid"]                               # BCemu 1 + S_fid at z = 0
    jacobian_s    = (posterior["dr_main"][baryon_rows] * boost_fid).T    # dS/dtheta = B dlnB/dtheta, (16, 3)
    baryon_priors = posterior["prior_sigma"][baryon_rows]
    w_survey_marg = fold_matrices["W_survey_marg"]                       # (16, 16) Fisher of absolute S

    theta_fid     = posterior["fid"][baryon_rows]                        # fiducial BCemu parameters
    flat_lower    = np.array([FLAT_BOUNDS[name][0] for name in BCEMU_NAMES])
    flat_upper    = np.array([FLAT_BOUNDS[name][1] for name in BCEMU_NAMES])

    # Gaussian priors (Shivam's)
    v_bcemu_gauss = bcemu_covariance(w_survey_marg, jacobian_s, baryon_priors)

    # flat priors on the emulator domain: Cov[theta] of N(theta_fid, F_data^-1) truncated to the box, mapped with J
    data_fisher        = jacobian_s.T @ w_survey_marg @ jacobian_s
    data_covariance    = np.linalg.inv(data_fisher)
    theta_covariance, acceptance = truncated_gaussian_covariance(theta_fid, data_covariance, flat_lower, flat_upper,
                                                                 FLAT_DRAWS, FLAT_BATCH, RANDOM_SEED)
    v_bcemu_flat       = jacobian_s @ theta_covariance @ jacobian_s.T
    v_bcemu_flat       = 0.5 * (v_bcemu_flat + v_bcemu_flat.T)           # symmetric to round-off

    # V_survey (all 16 node amplitudes free), saved alongside for comparison
    v_survey = np.linalg.inv(w_survey_marg)
    v_survey = 0.5 * (v_survey + v_survey.T)

    # both variants must have rank 3; eigenvalues below 1e-12 of the largest count as zero
    for label, matrix in (("gauss", v_bcemu_gauss), ("flat", v_bcemu_flat)):
        eigenvalues = np.linalg.eigvalsh(matrix)
        rank        = int(np.sum(eigenvalues > 1e-12 * eigenvalues.max()))
        assert rank == EXPECTED_RANK, f"V_bcemu,{label} has rank {rank}, expected {EXPECTED_RANK}"

    # parameter widths: prior, flat box, survey alone, survey + Gaussian prior, survey + flat prior
    gauss_theta_sigma = np.sqrt(np.diag(np.linalg.inv(data_fisher + np.diag(baryon_priors ** -2))))
    print("parameter    prior sigma (gauss)   flat box          sigma data only   sigma gauss   sigma flat")
    for index, name in enumerate(BCEMU_NAMES):
        print(f"{name:10s}   {baryon_priors[index]:10.3f}         [{flat_lower[index]:5.2f}, {flat_upper[index]:5.2f}]"
              f"   {np.sqrt(data_covariance[index, index]):12.3f}   {gauss_theta_sigma[index]:10.3f}"
              f"   {np.sqrt(theta_covariance[index, index]):10.3f}")
    print(f"flat prior: {acceptance:.3f} of the Gaussian draws are inside the box")

    # widths per k node: absolute sigma_S of V_survey, and sigma(B)/B in percent for the two V_bcemu variants
    # (sigma_B = sigma_S because B = 1 + S)
    print(" k [h/Mpc]   sigma_S V_survey   sigma(B)/B gauss [%]   sigma(B)/B flat [%]")
    for index, k_value in enumerate(k_nodes):
        sigma_survey = np.sqrt(v_survey[index, index])
        sigma_gauss  = PERCENT * np.sqrt(v_bcemu_gauss[index, index]) / boost_fid[index]
        sigma_flat   = PERCENT * np.sqrt(v_bcemu_flat[index, index]) / boost_fid[index]
        print(f" {k_value:8.2f}   {sigma_survey:15.4f}   {sigma_gauss:18.2f}   {sigma_flat:18.2f}")

    # save every matrix and the ingredients that built them
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_FILE, k=k_nodes, V_bcemu_gauss=v_bcemu_gauss, V_bcemu_flat=v_bcemu_flat, V_survey=v_survey,
             jacobian_s=jacobian_s, boost_fid=boost_fid, prior_sigma=baryon_priors, flat_lower=flat_lower,
             flat_upper=flat_upper, theta_fid=theta_fid, names=np.array(BCEMU_NAMES))
    print(f"wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
