"""
Does the toy model of Sec. V B (Eq. toy_model) explain rank 1? An exploratory check behind the toy-model section.

Toy-model terms (contributions to the profile change du; S = 2 du + du^2, f_1h = 1 above k ~ 1 h/Mpc):
    ejection      -D W(k R_ej),            R_ej   = r_ej (D / f_b)^(1/2)       (retention law, Sec. V A)
    edge          +beta D W(k R_edge),      R_edge = r_edge
    core          -phi f_b W(k R_core),     R_core = r_core D-tilde^0.91       (entropy floor, Sec. V A)
    condensation  +c f_b W(k R_cond),       R_cond = r_cond
    inner         -g D W_4(k R_in),         R_in   = r_in                      (a rearrangement inside the
                                                                                halo that leaves <r^2> unchanged)
    ejection_w4   -a_ej D W_4(k R_ej),      R_ej as for ejection            (the ejected mass on a W_4 window, as in the
                                                                                u term of rank 1)
with W(u) = u^2 / (1 + u^2) and W_4 = W^2. Every amplitude and radius constant is the same for all boxes.

Here du is the fractional change of the halo's normalized density-profile Fourier transform. Where the one-halo term
dominates the power spectrum (one-halo share f_1h = 1), P_hydro / P_DMO = (1 + du)^2, hence S = 2 du + du^2. Radii are
in Mpc/h, so k R is dimensionless for k in h/Mpc. D-tilde = D / 0.05, as in rank 1.

Variants: the paper's toy model (first four terms), the paper's toy model plus the inner W_4 term, a minimal model
(ejection, core, inner), the minimal model with the ejected mass on a W_4 window (ejection_w4, core, inner), and
that model plus the condensation term. An earlier fit of this kind found the edge and condensation terms unused
(beta, c ~ 0), and with free radius powers it returned 0.56 and 1.00 against the derived 0.5 and 0.91.

Target: rank 1 at the mean of its four fold means (one deterministic function of D, f_b, omega_b), on all 3726
held-out boxes. Each fit minimizes sum over boxes and k of [(S_toy - S_rank1) / sigma_survey(k)]^2, sigma_survey the
LSST Y10 1 sigma on S from C_survey (the yellow band of the money plot): a residual below 1 is within the survey error.

Where it sits in the pipeline:
    reads   toy_model/box_features.npz (stage_box_features.py), coefficients/rank1_fold_coefficients.json,
            vbcemu/out/v_bcemu.npz (the survey covariance restricted to the BCemu family, key V_bcemu_flat)
    writes  toy_model/toy_model_vs_rank1.png, toy_model/toy_model_fit.json
    read by fig_toy_terms_by_suite.py (toy_model_fit.json) and, through the fixed numbers it found (2g = 0.76,
            1/r_in = 4.7 h/Mpc, 1/r_cond = 2.4 h/Mpc), loop_matched_fits.py and toy_v2_term_test.py

Run from the repository root:  python paper_figures/toy_model/fit_toy_model.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # draw to files only, no display needed
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

TOY_MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOY_MODEL_DIR))
from rank1_form import DEFICIT_PIVOT, rank_one_terms, window   # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT       = TOY_MODEL_DIR.parents[1]                   # the repository root
FEATURE_FILE      = TOY_MODEL_DIR / "box_features.npz"
COEFFICIENT_FILE  = TOY_MODEL_DIR.parent / "coefficients" / "rank1_fold_coefficients.json"
SURVEY_FILE       = REPOSITORY_ROOT / "vbcemu" / "out" / "v_bcemu.npz"
FIGURE_FILE       = TOY_MODEL_DIR / "toy_model_vs_rank1.png"
SUMMARY_FILE      = TOY_MODEL_DIR / "toy_model_fit.json"
CORE_POWER        = 0.91                 # R_core proportional to D^0.91 (entropy floor, Sec. V A)
EJECTION_POWER    = 0.5                  # R_ej proportional to (D / f_b)^(1/2) (retention law, Sec. V A)
EXAMPLE_PERCENTILES = (10, 50, 90)       # boxes at these percentiles of D, for the example panel
NUMBER_OF_STARTS  = 24                   # random starts of each global fit
RANDOM_SEED       = 20261211             # fixed seed, so the random starts (and the fit) are reproducible
PERCENT           = 100.0
SUITE_COLORS      = {"IllustrisTNG": "#0072B2", "SIMBA": "#D55E00"}     # Okabe-Ito blue and vermillion
# parameters of each term: (name, lower bound, upper bound); radii as log10 of h^-1 Mpc
TERM_PARAMETERS = {"ejection":     [("log10_r_ej", -2.0, 1.5)],
                   "edge":         [("beta", 0.0, 2.0), ("log10_r_edge", -2.0, 1.0)],
                   "core":         [("phi", 0.0, 3.0), ("log10_r_core", -2.5, 1.0)],
                   "condensation": [("c", 0.0, 3.0), ("log10_r_cond", -3.0, 0.5)],
                   "inner":        [("g", -3.0, 3.0), ("log10_r_in", -2.5, 1.0)],
                   "ejection_w4":  [("a_ej", 0.0, 3.0), ("log10_r_ej_w4", -2.0, 1.5)]}
# variant label -> its terms (keys of TERM_PARAMETERS); the number of constants is the sum over its terms
VARIANTS = {"paper toy model":            ["ejection", "edge", "core", "condensation"],
            "paper toy + inner W4":        ["ejection", "edge", "core", "condensation", "inner"],
            "ejection + core + inner W4":  ["ejection", "core", "inner"],
            "W4 ejection + core + inner W4": ["ejection_w4", "core", "inner"],
            "W4 ejection + core + inner W4 + condensation": ["ejection_w4", "core", "inner", "condensation"]}
VARIANT_COLORS = {"paper toy model": "black", "paper toy + inner W4": "#D55E00",
                  "ejection + core + inner W4": "#0072B2", "W4 ejection + core + inner W4": "#009E73",
                  "W4 ejection + core + inner W4 + condensation": "#CC79A7"}
TERM_COLORS    = {"ejection": "#0072B2", "ejection_w4": "#0072B2", "edge": "#56B4E9", "core": "#009E73", "condensation": "#CC79A7",
                  "inner": "#E69F00"}


def parameter_layout(term_names):
    '''
    Names and bounds of the parameter vector of a variant, in the order of term_names and, within a term, of
    TERM_PARAMETERS.

    Parameters
    ----------
    term_names      ::   list of str
                         keys of TERM_PARAMETERS

    Returns
    -------
    names           :   list of str
                         parameter names, the order of the fit vector
    lower           :   numpy.ndarray
                         1d array of lower bounds, same order
    upper           :   numpy.ndarray
                         1d array of upper bounds, same order
    '''
    entries = [entry for term in term_names for entry in TERM_PARAMETERS[term]]
    names   = [name for name, _, _ in entries]
    lower   = np.array([low for _, low, _ in entries])
    upper   = np.array([high for _, _, high in entries])
    return names, lower, upper


def toy_terms(parameter_values, term_names, k_values, deficit, halo_fraction):
    '''
    The terms of the toy-model profile change du and the resulting S for a set of boxes.

    Parameters
    ----------
    parameter_values ::  dict
                         parameter name -> value (see TERM_PARAMETERS); radii as log10 of Mpc/h
    term_names      ::   list of str
                         the terms of the variant
    k_values        ::   numpy.ndarray
                         (16,) k in h/Mpc
    deficit         ::   numpy.ndarray
                         (N,) D
    halo_fraction   ::   numpy.ndarray
                         (N,) f_b

    Returns
    -------
    terms           :   dict
                         term name -> (N, 16) contribution to du, plus "du" and "S" = 2 du + du^2
    '''
    # Broadcasting layout: boxes along the rows, k along the columns
    k_grid    = k_values[None, :]                # (1, 16)
    deficit_c = deficit[:, None]                 # (N, 1)
    halo_c    = halo_fraction[:, None]           # (N, 1)
    ones      = np.ones((len(deficit), len(k_values)))      # (N, 16), broadcasts box-independent terms to full shape
    value     = parameter_values

    # One block per term; each radius is 10^(log10 r) in Mpc/h, times its box-dependent scaling where it has one
    terms = {}
    if "ejection" in term_names:
        # ejected gas: depth D, reach grows with (D / f_b)^(1/2)
        radius = 10 ** value["log10_r_ej"] * (deficit_c / halo_c) ** EJECTION_POWER
        terms["ejection"] = -deficit_c * window(k_grid * radius, 2)
    if "edge" in term_names:
        # a positive term proportional to D at a fixed radius R_edge
        radius = 10 ** value["log10_r_edge"]
        terms["edge"] = value["beta"] * deficit_c * window(k_grid * radius, 2) * ones
    if "core" in term_names:
        # a gas core whose size grows with the deficit (entropy floor)
        radius = 10 ** value["log10_r_core"] * (deficit_c / DEFICIT_PIVOT) ** CORE_POWER
        terms["core"] = -value["phi"] * halo_c * window(k_grid * radius, 2)
    if "condensation" in term_names:
        # condensed baryons at a fixed radius R_cond; a positive du raises the power
        radius = 10 ** value["log10_r_cond"]
        terms["condensation"] = value["c"] * halo_c * window(k_grid * radius, 2) * ones
    if "ejection_w4" in term_names:
        # the ejection term on the steeper W_4 window, as rank 1's u term
        radius = 10 ** value["log10_r_ej_w4"] * (deficit_c / halo_c) ** EJECTION_POWER
        terms["ejection_w4"] = -value["a_ej"] * deficit_c * window(k_grid * radius, 4)
    if "inner" in term_names:
        # W_4 starts as k^4, so the term has no k^2 part: the mean-square radius <r^2> of the profile is unchanged
        radius = 10 ** value["log10_r_in"]
        terms["inner"] = -value["g"] * deficit_c * window(k_grid * radius, 4) * ones

    # Total profile change and the suppression it implies when the one-halo term dominates
    profile_change = sum(terms[name] for name in term_names)
    terms["du"] = profile_change
    terms["S"]  = 2.0 * profile_change + profile_change ** 2
    return terms


def fit_variant(term_names, k_values, deficit, halo_fraction, target, sigma_survey, random_generator):
    '''
    Global least-squares fit of one toy-model variant to the rank-1 curves, in units of the survey error.

    One set of constants is fitted to all boxes at once (not per box or per suite). The fit is repeated from
    NUMBER_OF_STARTS random starts inside the bounds, and the start with the lowest cost is kept, to avoid local minima.

    Parameters
    ----------
    term_names      ::   list of str
                         the terms of the variant
    k_values        ::   numpy.ndarray
                         (16,) k in h/Mpc
    deficit         ::   numpy.ndarray
                         (N,) D
    halo_fraction   ::   numpy.ndarray
                         (N,) f_b
    target          ::   numpy.ndarray
                         (N, 16) S of rank 1
    sigma_survey    ::   numpy.ndarray
                         (16,) LSST Y10 1 sigma on S
    random_generator ::  numpy.random.Generator
                         for the random starts

    Returns
    -------
    parameter_values :  dict
                         best-fit parameter name -> value
    '''
    names, lower, upper = parameter_layout(term_names)

    def residuals(vector):
        '''
        Residuals of the toy model against rank 1 in units of sigma_survey, flattened for least_squares.

        Parameters
        ----------
        vector          ::   numpy.ndarray
                             1d parameter vector, in the order of names

        Returns
        -------
        residuals       :   numpy.ndarray
                             1d array of N * 16 values, (S_toy - S_rank1) / sigma_survey(k)
        '''
        values = dict(zip(names, vector))
        model  = toy_terms(values, term_names, k_values, deficit, halo_fraction)["S"]
        return ((model - target) / sigma_survey[None, :]).ravel()

    # Multistart: keep the least-squares solution with the lowest cost (half the sum of squared residuals)
    best = None
    for _ in range(NUMBER_OF_STARTS):
        start  = random_generator.uniform(lower, upper)
        # x_scale="jac" rescales the parameters by the Jacobian, since amplitudes and log10 radii differ in scale
        result = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac", max_nfev=4000)
        if best is None or result.cost < best.cost:
            best = result
    return dict(zip(names, best.x.tolist()))


def example_boxes(deficit, suites):
    '''
    Boxes of IllustrisTNG and SIMBA at the EXAMPLE_PERCENTILES of D.

    Parameters
    ----------
    deficit         ::   numpy.ndarray
                         (N,) D
    suites          ::   numpy.ndarray
                         (N,) suite of each box

    Returns
    -------
    examples        :   list of (str, int, int)
                         (suite, percentile, box index); the box of that suite whose D is closest to the percentile
    '''
    examples = []
    for suite in SUITE_COLORS:
        in_suite = np.where(suites == suite)[0]
        for percentile in EXAMPLE_PERCENTILES:
            target_value = np.percentile(deficit[in_suite], percentile)
            box_index    = int(in_suite[np.argmin(np.abs(deficit[in_suite] - target_value))])
            examples.append((suite, percentile, box_index))
    return examples


def main():
    '''
    Fit every variant to rank 1, print and save the summary, and draw the figure.

    toy_model_fit.json holds, per variant: its terms, the best-fit parameters, the number of constants, the rms of the
    residual in units of sigma_survey (all boxes, and the 10% of boxes with the largest D), the share of (box, k)
    points within 1 sigma_survey, and the median |S_toy - S_rank1| / (1 + S_rank1) in percent of P.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    # Box features (N = 3726 held-out boxes)
    features        = np.load(FEATURE_FILE, allow_pickle=True)
    k_values        = features["k"]
    deficit         = features["D"]
    halo_fraction   = features["f_b"]
    cosmic_fraction = features["omega_b"]
    suites          = features["suite"]

    # The target: rank 1 with the mean of its four fold means, the same coefficients for every box
    coefficients = json.loads(COEFFICIENT_FILE.read_text())["mean_over_folds"]
    rank_one     = rank_one_terms(k_values, deficit, halo_fraction, cosmic_fraction, coefficients)
    target       = rank_one["u"] + rank_one["x"] + rank_one["high_k"]
    sigma_survey = np.sqrt(np.diag(np.load(SURVEY_FILE)["V_bcemu_flat"]))      # (16,), on S

    # Fit each variant and collect its scores
    random_generator = np.random.default_rng(RANDOM_SEED)
    results = {}
    for label, term_names in VARIANTS.items():
        values = fit_variant(term_names, k_values, deficit, halo_fraction, target, sigma_survey, random_generator)
        model  = toy_terms(values, term_names, k_values, deficit, halo_fraction)
        scaled_residual = (model["S"] - target) / sigma_survey[None, :]          # (N, 16), in sigma_survey
        deepest = deficit > np.percentile(deficit, 90)                           # the 10% of boxes with the largest D
        # P_hydro/P_DMO = 1 + S, so (S_toy - S_rank1) / (1 + S_rank1) is the relative error on P
        results[label] = {"terms": term_names, "parameters": values, "number_of_constants": len(values),
                          "rms_in_sigma_survey": float(np.sqrt(np.mean(scaled_residual ** 2))),
                          "share_of_points_within_1_sigma": float(np.mean(np.abs(scaled_residual) < 1)),
                          "rms_in_sigma_survey_top_10pct_D": float(np.sqrt(np.mean(scaled_residual[deepest] ** 2))),
                          "median_abs_residual_percent_of_P": float(
                              PERCENT * np.median(np.abs(model["S"] - target) / (1 + target))),
                          "model": model, "scaled_residual": scaled_residual}
        print(f"{label} ({len(values)} constants): rms {results[label]['rms_in_sigma_survey']:.2f} sigma_survey "
              f"(top 10% of D: {results[label]['rms_in_sigma_survey_top_10pct_D']:.2f}), "
              f"{100 * results[label]['share_of_points_within_1_sigma']:.0f}% of points within 1 sigma, "
              f"median |dP/P| {results[label]['median_abs_residual_percent_of_P']:.2f}%")
        print("   ", {name: round(value, 3) for name, value in values.items()})

    # Save the summary without the per-box arrays, then draw
    SUMMARY_FILE.write_text(json.dumps({label: {key: value for key, value in result.items()
                                                if key not in ("model", "scaled_residual")}
                                        for label, result in results.items()}, indent=1))
    draw_figure(k_values, deficit, suites, target, rank_one, results)


def draw_figure(k_values, deficit, suites, target, rank_one, results):
    '''
    Three panels: example boxes (rank 1 against the shown variant, which includes condensation), the terms of both for
    the median-D SIMBA box, and the residual of every variant over all boxes in units of the survey error.

    Parameters
    ----------
    k_values        ::   numpy.ndarray
                         (16,) k in h/Mpc
    deficit         ::   numpy.ndarray
                         (N,) D
    suites          ::   numpy.ndarray
                         (N,) suite of each box
    target          ::   numpy.ndarray
                         (N, 16) S of rank 1
    rank_one        ::   dict
                         rank-1 terms (rank_one_terms)
    results         ::   dict
                         variant label -> fit result with "model" and "scaled_residual"
    '''
    shown_label = "W4 ejection + core + inner W4 + condensation"   # show condensation in all panels
    shown       = results[shown_label]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: rank 1 (solid) and the shown toy variant (dashed) in six example boxes
    example_axis = axes[0]
    examples     = example_boxes(deficit, suites)
    for suite, percentile, box_index in examples:
        color = SUITE_COLORS[suite]
        example_axis.plot(k_values, target[box_index], color=color, lw=2,
                          label=suite if percentile == 50 else None)
        example_axis.plot(k_values, shown["model"]["S"][box_index], color=color, lw=1.5, ls="--")
    # empty lines that only add the line-style entries to the legend
    example_axis.plot([], [], color="black", lw=2, label="rank 1 (fold-mean coefficients)")
    example_axis.plot([], [], color="black", lw=1.5, ls="--",
                      label=f"toy: {shown_label} ({shown['number_of_constants']} constants)")
    example_axis.set_xscale("log")
    example_axis.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    example_axis.set_ylabel(r"$\mathcal{S}(k)$")
    example_axis.set_title("boxes at the 10th, 50th, 90th pct of D")
    example_axis.legend(fontsize=7, loc="lower left")

    # Panel 2: the terms of rank 1 and of the toy model in the median-D SIMBA box. Each linear toy term enters S
    # twice (S = 2 du + du^2), so it is drawn as 2 x term, and du^2 separately
    term_axis   = axes[1]
    median_simba = [box for suite, percentile, box in examples if suite == "SIMBA" and percentile == 50][0]
    term_axis.plot(k_values, rank_one["u"][median_simba], color="#0072B2", lw=2, label=r"rank 1: $u$ term ($W_4$)")
    term_axis.plot(k_values, rank_one["x"][median_simba], color="#009E73", lw=2, label=r"rank 1: $x$ term")
    term_axis.plot(k_values, rank_one["high_k"][median_simba], color="#E69F00", lw=2, label=r"rank 1: $k^4$ term")
    for name in shown["terms"]:
        term_axis.plot(k_values, 2 * shown["model"][name][median_simba], color=TERM_COLORS[name], lw=1.5, ls="--",
                       label=f"toy: 2 x {name}")
    term_axis.plot(k_values, shown["model"]["du"][median_simba] ** 2, color="0.4", lw=1.5, ls=":",
                   label=r"toy: $\delta\tilde u^2$")
    term_axis.axhline(0, color="black", lw=0.6)
    term_axis.set_xscale("log")
    term_axis.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    term_axis.set_title(f"terms, median-D SIMBA box (D = {deficit[median_simba]:.3f})")
    term_axis.legend(fontsize=7, loc="lower left")

    # Panel 3: residual of every variant over all boxes, median and 16-84 percentile band per k, against +-1 sigma
    residual_axis = axes[2]
    for label, result in results.items():
        color = VARIANT_COLORS[label]
        lower, median, upper = np.percentile(result["scaled_residual"], [16, 50, 84], axis=0)    # each (16,)
        residual_axis.fill_between(k_values, lower, upper, color=color, alpha=0.12, lw=0)
        residual_axis.plot(k_values, median, color=color, lw=2,
                           label=f"{label} ({result['number_of_constants']}): rms {result['rms_in_sigma_survey']:.2f}")
    residual_axis.axhspan(-1, 1, color="#F0E442", alpha=0.5, lw=0, zorder=0, label=r"$\pm1\sigma$ LSST ($C_\mathrm{survey}$)")
    residual_axis.axhline(0, color="black", lw=0.6)
    residual_axis.set_xscale("log")
    residual_axis.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    residual_axis.set_ylabel(r"$(\mathcal{S}_\mathrm{toy}-\mathcal{S}_\mathrm{rank\,1})/\sigma_\mathrm{survey}$")
    residual_axis.set_title("all 3726 boxes: median and 16-84%")
    residual_axis.legend(fontsize=7)

    figure.tight_layout()
    figure.savefig(FIGURE_FILE, dpi=150)
    print("saved", FIGURE_FILE)


if __name__ == "__main__":
    main()
