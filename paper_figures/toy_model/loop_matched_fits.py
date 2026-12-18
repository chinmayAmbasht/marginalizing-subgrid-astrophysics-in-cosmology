"""
The toy model scored exactly as the per-box agentic loop scores rank 1. Writes the inputs of the toy-model figures.

The toy model is written in the loop's grammar, one term per rank-1 term, with the coefficient names, roles and prior
ranges of rank 1 (T64, submissions/R22_A_combo_k0_Gret.json):

    rank 1                                                    toy model
    u term     -D W_4(u) [A + 1.15 V_1(u)],                   ejection   -A D W_4(u),             u = k (D/f_b)^(1/2) / k0
               u = k (D/f_b)^(1/2) / k0
    x term     (E omega_b - C D^3/omega_b^2) x^2/(1+x^6)^(1/3) core       +E f_b W(k D-tilde^0.91 / k1)  (E < 0)
               x = k D-tilde^(3/4) / k1                       condensation +C f_b W(k / k_cond)
    k^4 term   -0.72 D q^(1/2) V_1[(k/5)^4]  (fixed)          inner      -g D W_4(k / k_in)       (fixed)

with W = W_2, D-tilde = D/0.05, q = f_b/omega_b. The toy model is linear in A, C, E as the loop requires, so its
du^2 piece (S = 2 du + du^2) is dropped and the factor 2 is absorbed in the amplitudes. Its fixed numbers g, k_in and
k_cond come from the global fit of fit_toy_model.py (8-constant variant: 2g = 0.76, 1/r_in = 4.68,
1/r_cond = 2.42 h/Mpc), rounded to two digits, as rank 1 fixes 0.72 and k_* = 5.

Both forms go through the loop's engine (v4_engine): Stage 1 on the boxes of the three training suites, the polished
Stage 2 fold prior N(mu, Sigma), then for every complete held-out box the restricted MAP of the loop
(p_engine_cfit.restricted_box_map): R = {k1, E} refitted under N(mu_R, Sigma_RR) times the box's C_fit^(-j) likelihood,
A, C, k0 at their conditional prior mean. This copy also returns the MAP coefficients, so the figure can split S into
its terms. The rank-1 MAP is checked against the loop's stored predictions (predictions/T64__gaussian__k1+E.npz).

The held-out likelihood of box b in suite j uses C_fit^(-j) = C_fv^(-j)/h + V_bcemu: C_fv^(-j) the mean finite-volume
covariance of the three training suites, h = 0.346 the Hartlap factor (27 CV boxes, 16 k bins), V_bcemu the LSST Y10
survey covariance of S restricted to the BCemu family (the same matrix for every box).

Toy-model variants (command-line flags) and their output keys:
    (no flag)                 toy            the table above
    --core-omega-b            toy_omegab     core term scaled with omega_b instead of f_b
    --two-step                toy_twostep    far ejection step E omega_b W(k D-tilde^(3/4) / k1) in place of the core
    --paper-toy               toy_paper      the toy model of Sec. V B: near ejection on W (not W_4), far step on
                                             omega_b, condensation, fixed inner term
    --toy-v2                  toy_v2         W_4 ejection, Gaussian far step E (omega_b + D) G(1.18 x), condensation,
                                             fixed inner term; G(y) = 1 - exp(-y^2)
    --toy-v2-depth            toy_v2_depth   toy v2 with rank 1's depth growth A + 1.15 V_1(u) in the near ejection
    --toy-v2-no-condensation  toy_v2_nocond  toy v2 without condensation; C moves to the far step's depletion part,
                                             (E omega_b + C D) G(1.18 x). This is the toy model of the paper figure.

Where it sits in the pipeline:
    reads   agentic_loop/submissions/R22_A_combo_k0_Gret.json (rank 1), the engine's data,
            agentic_loop/analysis/out/predictions/T64__gaussian__k1+E.npz (for the check)
    writes  toy_model/loop_matched/<key>_folds.json (mu, Sigma, coefficient order per fold),
            toy_model/loop_matched/<key>_boxes.npz (per held-out suite: box_row, D, f_b, omega_b, truth, zero_shot, map,
            MAP coefficients in native units), toy_model/loop_matched/<key>_submission.json
            (with --error-bars: toy_model/loop_matched/error_bars.npz)
    read by fig_loop_matched_terms.py (the paper figure), fig_toy_vs_rank1_multistart.py, fig_toy_simba_boxes.py,
            fig_multistart_vs_single_boxes.py and bcemu_comparison/fit_engine_form_in_domain.py (the toy submission)

Layout of <key>_boxes.npz, one group of keys per held-out suite (n = complete boxes of the suite):
    <suite>__box_row             (n,)       row of the box in the suite's engine block
    <suite>__truth               (n, 16)    measured S(k)
    <suite>__zero_shot           (n, 16)    S at the fold prior mean
    <suite>__map                 (n, 16)    S at the per-box MAP
    <suite>__coefficient_<name>  (n,)       MAP value of coefficient <name> (A, C, E dimensionless; k0, k1 in h/Mpc)
    <suite>__D, __f_b, __omega_b (n,)       box features at z = 0

Run from the repository root:  python paper_figures/toy_model/loop_matched_fits.py
                         [--core-omega-b]   (core term scaled with omega_b instead of f_b; key toy_omegab)
                         [--two-step]       (far ejection step in place of the core; key toy_twostep)
                         [--paper-toy]      (the toy model of Sec. V B: W ejection, fixed inner term; key toy_paper)
                         [--toy-v2]         (toy v2: W_4 ejection, Gaussian far step on omega_b + D; key toy_v2)
                         [--toy-v2-depth]   (toy v2 with rank 1's depth growth; key toy_v2_depth)
                         [--toy-v2-no-condensation]  (toy v2 without condensation; key toy_v2_nocond)
                         [--all-free]       (all five coefficients refitted per box, both forms; suffix _allfree)
                         [--error-bars]     (only write the loop's per-box error bars, loop_matched/error_bars.npz)
                         [--multistart]     (the multistart MAP, robust_fits.robust_gaussian_free_values, for both
                                             forms, boxes spread over MULTISTART_WORKERS processes; suffix _multistart)
                         [--max-boxes <N>]  (reduced test run: only the first N complete boxes of each held-out suite;
                                             suffix _first<N>boxes)
The paper figure uses --toy-v2-no-condensation --all-free (and --multistart for the multistart comparison figures).
"""
import json
import os
import sys
import time
from pathlib import Path

#####################################################################
# Paths and environment (before any engine import)
#####################################################################
TOY_MODEL_DIR   = Path(__file__).resolve().parent
REPOSITORY_ROOT     = TOY_MODEL_DIR.parents[1]                                   # the repository root
ENGINE_DIR      = REPOSITORY_ROOT / "agentic_loop"
RESULTS_DIR     = (REPOSITORY_ROOT / "agentic_loop")
RANK_ONE_FILE   = RESULTS_DIR / "submissions" / "R22_A_combo_k0_Gret.json"   # rank 1 (trial T64) as submitted
STORED_MAP_FILE = RESULTS_DIR / "analysis" / "out" / "predictions" / "T64__gaussian__k1+E.npz"
OUTPUT_DIR      = TOY_MODEL_DIR / "loop_matched"

# Toy-model variant, chosen by command-line flags (see the module docstring).
# variant: --core-omega-b scales the core term with omega_b, as
# rank 1's E term, instead of f_b
# variant: --two-step replaces the core by a far ejection step,
# E omega_b W(k D-tilde^(3/4) / k1), the large-scale step that rank 1's E term turned out to be
# --paper-toy: the toy model of Sec. V B,
# -D W(k R_ej) - phi omega_b W(k R_core) + c f_b W(k R_cond): near ejection on W (not W_4); with the fixed
# inner term -g D W_4(k R_in)
PAPER_TOY       = "--paper-toy" in sys.argv
# --toy-v2: each term passed the term-by-term test against its rank-1 partner at the fold means (toy_v2_term_test.py)
TOY_V2          = "--toy-v2" in sys.argv or "--toy-v2-depth" in sys.argv
# --toy-v2-depth: toy v2 with rank 1's depth growth A + 1.15 V_1(u) in the near ejection (diagnosis of feature F2)
TOY_V2_DEPTH    = "--toy-v2-depth" in sys.argv
# --toy-v2-no-condensation: toy v2 without condensation; C moves to the far step's depletion part, E omega_b + C D, as
# rank 1's E omega_b - C D^3/omega_b^2 (diagnosis: the loop drives the condensation coefficient negative)
TOY_V2_NO_CONDENSATION = "--toy-v2-no-condensation" in sys.argv
TOY_V2          = TOY_V2 or TOY_V2_NO_CONDENSATION
# the paper toy implies the two-step far ejection, and the two-step form implies the omega_b scaling
TWO_STEP        = "--two-step" in sys.argv or PAPER_TOY
CORE_OMEGA_B    = "--core-omega-b" in sys.argv or TWO_STEP
# output key of the toy variant; the first matching flag wins, in the order toy_v2_nocond, toy_v2_depth, toy_v2,
# toy_paper, toy_twostep, toy_omegab, toy
TOY_KEY         = "toy_v2_nocond" if TOY_V2_NO_CONDENSATION else "toy_v2_depth" if TOY_V2_DEPTH else "toy_v2" if TOY_V2 else "toy_paper" if PAPER_TOY else ("toy_twostep" if TWO_STEP else ("toy_omegab" if CORE_OMEGA_B else "toy"))
CORE_FEATURE    = "Omega_b_over_Omega_m" if CORE_OMEGA_B else "f_b"    # engine feature name of omega_b or f_b
TOY_FILE        = OUTPUT_DIR / f"{TOY_KEY}_submission.json"
# the engine's scratch folder for this script (git-ignored); the TOY_MODEL_CACHE_DIR environment variable can move it
CACHE_DIR       = Path(os.environ.get("TOY_MODEL_CACHE_DIR", TOY_MODEL_DIR / "cache")) / "loop_matched"

# The engine reads these at import: PK_NS_DIR is where it writes its registry, scores and logs, PK_FROZEN its record
# of frozen forms (JSON lines)
os.environ["PK_NS_DIR"] = str(CACHE_DIR / "ns")
os.environ["PK_FROZEN"] = str(CACHE_DIR / "frozen.jsonl")
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np                        # noqa: E402
from scipy.optimize import minimize      # noqa: E402

import v4_engine                          # noqa: E402  installs the engine

# Short names for the engine modules used below
config        = v4_engine.config          # core.common.config: k grid (N_K = 16 bins), redshifts
evidence      = v4_engine.evidence        # core.engine.evidence: conditional prior, coordinate transforms
comparison    = v4_engine.comparison      # builds a Form from a submission json
p_engine_cfit = v4_engine.p_engine_cfit   # the held-out C_fit engine layer: MAP settings, restricted_box_map

if "--multistart" in sys.argv:
    # the multistart MAP lives in robust_fits/; it is imported only when asked for
    sys.path.insert(0, str(REPOSITORY_ROOT / "robust_fits"))
    import multiprocessing                # noqa: E402
    import robust_fits                    # noqa: E402
    robust_fits.install(v4_engine)        # binds robust_fits to this engine (its replaced functions are not used here)

#####################################################################
# Settings
#####################################################################
# --all-free refits all five coefficients per box, for
# both forms, under the same fold prior; outputs then carry the suffix _allfree
ALL_FREE         = "--all-free" in sys.argv
MARGINALIZED     = ["A", "C", "E", "k0", "k1"] if ALL_FREE else ["k1", "E"]   # else the loop's selected R for rank 1
# --multistart: a single Nelder-Mead run from the prior mean can stop in a local minimum. The multistart MAP
# (robust_fits/robust_fits.py) keeps that fit and adds starts from a scan of the objective
MULTISTART       = "--multistart" in sys.argv
MULTISTART_WORKERS = int(os.environ.get("MULTISTART_WORKERS", "7"))     # default for an 8-core machine, one core left free
# --max-boxes <N>: a reduced test run, only the first N complete boxes of each held-out suite get a per-box MAP (the
# folds are still fitted on every training box); its outputs carry the suffix _first<N>boxes, so they never replace
# the full outputs. Without the flag (the default) every complete box is fitted.
MAX_BOXES        = int(sys.argv[sys.argv.index("--max-boxes") + 1]) if "--max-boxes" in sys.argv else None
REDUCED_SUFFIX   = f"_first{MAX_BOXES}boxes" if MAX_BOXES is not None else ""
SET_SUFFIX       = ("_allfree" if ALL_FREE else "") + ("_multistart" if MULTISTART else "") + REDUCED_SUFFIX
HELD_OUT_SUITES  = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
REDSHIFT_COLUMN  = 0                     # observables are stored as (boxes, redshifts); column 0 is z = 0
MAP_MATCH_TOLERANCE = 2e-4               # largest allowed |S_MAP(here) - S_MAP(loop)| for rank 1 (float32 storage)
INNER_AMPLITUDE  = 0.76                  # 2 g of the global toy fit
INNER_WAVENUMBER = 4.7                   # 1 / r_in, h/Mpc
CONDENSATION_WAVENUMBER = 2.4            # 1 / r_cond, h/Mpc
CORE_POWER       = 0.75 if TWO_STEP else 0.91   # R_core ~ D-tilde^0.91 (entropy floor, Sec. V A); far step as rank 1
EJECTION_WINDOW_POWER = 2 if PAPER_TOY else 4  # Sec. V B: the ejected mass on W; the loop-form variant used W_4

# The toy model as an expression string in the loop's grammar (Python syntax, evaluated by the engine's Form).
# Features: D, f_b, Omega_b_over_Omega_m (= omega_b); k in h/Mpc; A, C, E linear and k0, k1 nonlinear coefficients.
# Each window W_n(y) = y^n / (1 + y^2)^(n/2) is written out in full.
# fixed inner term -0.76 D W_4(k / 4.7), shared by every variant
INNER_EXPRESSION = f" - {INNER_AMPLITUDE}*D*((k/{INNER_WAVENUMBER})**4/(1 + (k/{INNER_WAVENUMBER})**2)**2)"
# default, --core-omega-b, --two-step and --paper-toy: near ejection + core (or far step) + condensation + inner
TOY_EXPRESSION = (f"-A*D*((k*(D/f_b)**0.5/k0)**{EJECTION_WINDOW_POWER}"
                  f"/(1 + (k*(D/f_b)**0.5/k0)**2)**{EJECTION_WINDOW_POWER / 2:g})"
                  f" + E*{CORE_FEATURE}*((k*(D/0.05)**{CORE_POWER}/k1)**2/(1 + (k*(D/0.05)**{CORE_POWER}/k1)**2))"
                  f" + C*f_b*((k/{CONDENSATION_WAVENUMBER})**2/(1 + (k/{CONDENSATION_WAVENUMBER})**2))"
                  + INNER_EXPRESSION)
FAR_GAUSSIAN_SCALE = 1.18                # x^2/(1+x^6)^(1/3) ~ 1 - exp(-(1.18 x)^2), Gaussian ejected-gas profile
if TOY_V2:
    # toy v2: W_4 near ejection + Gaussian far step on (omega_b + D) + condensation + inner
    TOY_EXPRESSION = ("-A*D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)"
                      f" + E*(Omega_b_over_Omega_m + D)*(1 - exp(-({FAR_GAUSSIAN_SCALE}*k*(D/0.05)**0.75/k1)**2))"
                      f" + C*f_b*((k/{CONDENSATION_WAVENUMBER})**2/(1 + (k/{CONDENSATION_WAVENUMBER})**2))"
                      + INNER_EXPRESSION)
if TOY_V2_NO_CONDENSATION:
    # toy v2 without condensation: the far step carries both E omega_b and the depletion part C D
    TOY_EXPRESSION = ("-A*D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)"
                      f" + (E*Omega_b_over_Omega_m + C*D)*(1 - exp(-({FAR_GAUSSIAN_SCALE}*k*(D/0.05)**0.75/k1)**2))"
                      + INNER_EXPRESSION)
if TOY_V2_DEPTH:
    # replace the near ejection -A D W_4(u) by rank 1's -D W_4(u) [A + 1.15 V_1(u)]
    TOY_EXPRESSION = TOY_EXPRESSION.replace(
        "-A*D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)",
        "-D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)"
        "/(1 + (k*(D/f_b)**0.5/k0)))")


def write_toy_submission():
    '''
    The toy model as a loop submission, with rank 1's linear and nonlinear coefficients, ranges, roles and features.

    The submission json has the keys of an agent's submission: expr (the expression string), lin (linear coefficient
    names), nl (nonlinear coefficients with their prior range and spacing, here k0 in [0.02, 2] and k1 in [0.05, 30]
    h/Mpc, both log-spaced), roles, features and hypothesis.

    Returns
    -------
    path            :   pathlib.Path
                         the submission json, toy_model/loop_matched/<key>_submission.json
    '''
    rank_one   = json.loads(RANK_ONE_FILE.read_text())
    submission = {"expr": TOY_EXPRESSION, "lin": rank_one["lin"], "nl": rank_one["nl"], "roles": rank_one["roles"],
                  "features": rank_one["features"],
                  "hypothesis": "toy model of Sec. V B in the loop's grammar, one term per rank-1 term"}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TOY_FILE.write_text(json.dumps(submission, indent=1))
    return TOY_FILE


def map_with_coefficients(form, fold, block, box):
    '''
    The loop's restricted per-box MAP (p_engine_cfit.restricted_box_map, copied line by line) that also returns the
    coefficients: R refitted under its fold prior times the box likelihood, the others at their conditional mean.

    The fit works in Stage-2 coordinates (log10 for the log-spaced k0 and k1, native for A, C, E). The objective is
    the negative log posterior up to a constant,
        0.5 |L^-1 (S_true - S_model)|^2 + 0.5 (c_R - mu_R)^T Sigma_RR^-1 (c_R - mu_R),
    with L the Cholesky factor of the box's C_fit^(-j) (the "whitener") and N(mu_R, Sigma_RR) the fold prior of the
    free coefficients R = MARGINALIZED. The other coefficients follow c_R through their conditional mean given c_R.

    Parameters
    ----------
    form            ::   core.engine.forms.Form
                         the form
    fold            ::   core.engine.evidence.FoldFit
                         fold that holds the box's suite out
    block           ::   core.engine.evidence.SuiteBlock
                         the held-out suite
    box             ::   int
                         row of the box in the block

    Returns
    -------
    zero_shot       :   numpy.ndarray
                         (16,) S at the fold prior mean
    map_prediction  :   numpy.ndarray
                         (16,) S at the restricted MAP
    coefficients    :   dict
                         native MAP coefficients (A, C, E dimensionless; k0, k1 in h/Mpc)
    '''
    # The box's data and covariance, and the conditional fold prior of the free coefficients
    order       = fold.coeff_order                                            # coefficient names in Stage-2 order
    observables = {name: values[[box]] for name, values in block.obs.items()}  # features of this box, shape (1, ...)
    truth       = block.y[[box]]                                              # (1, 16) measured S
    whitener    = block.final_whitener.for_box(box)                           # C_fit^(-j) of this box
    free_index  = [order.index(name) for name in MARGINALIZED]
    # free_mean = mu_R, free_covariance = Sigma_RR; full_vector(c_R) fills the others with their conditional mean
    free_mean, free_covariance, full_vector = evidence.conditional(fold.s2.mu, fold.s2.Sigma, free_index)
    free_precision = np.linalg.inv(free_covariance)
    whitened_truth = whitener.w(truth)

    def negative_log_posterior(free_values):
        '''
        Negative log posterior of the free coefficients (up to a constant): whitened chi^2 / 2 plus prior term.

        Parameters
        ----------
        free_values     ::   numpy.ndarray
                             1d array, c_R in Stage-2 coordinates

        Returns
        -------
        objective       :   float
                             the objective; FAILED_FIT_PENALTY (1e30) if the prediction is not finite
        '''
        coefficients = evidence.to_native(form, order, full_vector(free_values))
        prediction   = form.predict(observables, config.REDSHIFTS, coefficients)
        if not np.all(np.isfinite(prediction)):
            return p_engine_cfit.FAILED_FIT_PENALTY
        residual = whitened_truth - whitener.w(prediction)
        offset   = free_values - free_mean
        return 0.5 * float(np.sum(residual ** 2)) + 0.5 * float(offset @ free_precision @ offset)

    # Minimize: either the multistart MAP, or the loop's single Nelder-Mead run started at the prior mean
    if MULTISTART:
        free_values = robust_fits.robust_gaussian_free_values(form, observables, truth, whitener, fold.s2.mu,
                                                              fold.s2.Sigma, order, MARGINALIZED,
                                                              config.REDSHIFTS)["free_values"]
    else:
        free_values = minimize(negative_log_posterior, free_mean.copy(), method="Nelder-Mead",
                               options=p_engine_cfit.MAP_OPTIONS).x
    # Predictions at the MAP and at the fold prior mean (zero-shot); [0] drops the single-box axis
    coefficients = evidence.to_native(form, order, full_vector(free_values))
    zero_shot    = form.predict(observables, config.REDSHIFTS, evidence.to_native(form, order, fold.s2.mu))
    prediction   = form.predict(observables, config.REDSHIFTS, coefficients)
    return zero_shot[0], prediction[0], {name: float(value) for name, value in coefficients.items()}


POOL_STATE = {}                          # form, fold and block of the suite being fitted, for the forked workers


def map_of_box(box):
    '''
    map_with_coefficients for one box of the suite in POOL_STATE (a forked worker reads the state set before the fork).

    Parameters
    ----------
    box             ::   int
                         row of the box in the block

    Returns
    -------
    result          :   tuple
                         as map_with_coefficients
    '''
    return map_with_coefficients(POOL_STATE["form"], POOL_STATE["fold"], POOL_STATE["block"], box)


def at_redshift_zero(values):
    '''
    One feature of the boxes at z = 0 (redshift-dependent features are (boxes, redshifts)).

    Parameters
    ----------
    values          ::   array-like
                         (N,) or (N, n_z)

    Returns
    -------
    values_z0       :   numpy.ndarray
                         (N,)
    '''
    values = np.asarray(values)
    return values[:, REDSHIFT_COLUMN] if values.ndim == 2 else values


def score_form(key, submission_path):
    '''
    Fit the folds of one form with the loop's engine and compute the restricted MAP of every complete box of the
    held-out suites. Writes <key><suffix>_folds.json and <key><suffix>_boxes.npz to loop_matched/.

    Parameters
    ----------
    key             ::   str
                         "T64" (rank 1) or the toy key (TOY_KEY, e.g. "toy" or "toy_v2_nocond")
    submission_path ::   pathlib.Path
                         the form's submission json

    Returns
    -------
    boxes           :   dict
                         "<suite>__<field>" -> array (the layout of <key>_boxes.npz in the module docstring)
    '''
    # Stage 1 and Stage 2 of the four leave-one-suite-out folds
    start         = time.time()
    form          = comparison.form_from_submission(key, submission_path)
    blocks, folds = v4_engine.fit_form(form)
    print(f"{key}: folds fitted in {time.time() - start:.0f} s", flush=True)

    # Save each fold's prior (mean mu and covariance Sigma in Stage-2 coordinates)
    fold_record = {suite: {"order": list(fold.coeff_order), "mu": fold.s2.mu.tolist(), "Sigma": fold.s2.Sigma.tolist()}
                   for suite, fold in folds.items()}
    (OUTPUT_DIR / f"{key}{SET_SUFFIX}_folds.json").write_text(json.dumps(fold_record, indent=1))

    # Per-box MAP of every complete box of each held-out suite, under the fold that holds that suite out
    boxes = {}
    for suite in HELD_OUT_SUITES:
        block = blocks[suite]
        rows  = v4_engine.complete_box_rows(block)            # boxes with every k bin valid
        if MAX_BOXES is not None:
            rows = rows[:MAX_BOXES]                          # reduced test run (--max-boxes)
        if MULTISTART:
            POOL_STATE.update({"form": form, "fold": folds[suite], "block": block})    # read by the forked workers
            with multiprocessing.get_context("fork").Pool(MULTISTART_WORKERS) as pool:
                results = pool.map(map_of_box, list(rows), chunksize=4)
        else:
            results = [map_with_coefficients(form, folds[suite], block, box) for box in rows]
        # results: one (zero_shot, map_prediction, coefficients) tuple per box
        boxes[f"{suite}__box_row"]   = rows
        boxes[f"{suite}__truth"]     = block.y[rows][:, :config.N_K]
        boxes[f"{suite}__zero_shot"] = np.array([result[0] for result in results])
        boxes[f"{suite}__map"]       = np.array([result[1] for result in results])
        for name in results[0][2]:
            boxes[f"{suite}__coefficient_{name}"] = np.array([result[2][name] for result in results])
        # (name in the output file, name of the engine feature)
        for feature, stored_name in (("D", "D"), ("f_b", "f_b"), ("omega_b", "Omega_b_over_Omega_m")):
            boxes[f"{suite}__{feature}"] = at_redshift_zero(block.obs[stored_name])[rows]
        print(f"{key} {suite}: {len(rows)} boxes, MAP done ({time.time() - start:.0f} s)", flush=True)
    np.savez(OUTPUT_DIR / f"{key}{SET_SUFFIX}_boxes.npz", **boxes)
    return boxes


def check_against_loop(boxes):
    '''
    Assert that the rank-1 MAP computed here is the loop's stored MAP, box by box.

    Parameters
    ----------
    boxes           ::   dict
                         output of score_form for T64
    '''
    stored = np.load(STORED_MAP_FILE, allow_pickle=True)
    for suite in HELD_OUT_SUITES:
        # look up the stored MAP curve of each box by its block row
        in_suite   = stored["suite"] == suite
        stored_map = dict(zip(stored["box_row"][in_suite].tolist(), stored["map"][in_suite]))
        difference = max(np.max(np.abs(stored_map[int(row)] - prediction))
                         for row, prediction in zip(boxes[f"{suite}__box_row"], boxes[f"{suite}__map"]))
        print(f"T64 {suite}: largest |MAP here - MAP of the loop| = {difference:.2e}", flush=True)
        assert difference < MAP_MATCH_TOLERANCE, "the rank-1 MAP does not reproduce the loop"


def write_error_bars():
    '''
    The loop's per-box error bars, sqrt(diag C_fit^(-j)) with C_fit^(-j) = C_fv^(-j)/h + V_bcemu (the held-out
    covariance of the box's likelihood, block.final_whitener), for every complete box of the held-out suites. In
    IllustrisTNG, Astrid and Swift-EAGLE the suite's own bars sqrt(diag C_fv,j) are about half of these or less.
    Also the correlation matrix of each box, and the finite-volume part alone,
    sqrt(diag C_fv^(-j)/h) = sqrt(diag(C_fit^(-j) - V_bcemu)), and the suite's own finite-volume covariance,
    sqrt(diag C_fv,j) (raw, without the Hartlap factor).

    Writes loop_matched/error_bars.npz with, per held-out suite (n = complete boxes):
        <suite>__box_row                   (n,)          row of the box in the suite's engine block
        <suite>__sigma                     (n, 16)       sqrt(diag C_fit^(-j))
        <suite>__correlation               (n, 16, 16)   correlation matrix of C_fit^(-j)
        <suite>__sigma_finite_volume       (n, 16)       sqrt(diag C_fv^(-j)/h)
        <suite>__sigma_own_finite_volume   (16,)         sqrt(diag C_fv,j), from the suite's own CV boxes
    C_fit^(-j) is the same matrix for every box of a suite; it is stored per box to match the per-box files.
    '''
    form      = comparison.form_from_submission("T64", RANK_ONE_FILE)
    blocks, _, _ = v4_engine.score_forms.build_blocks(form, config.REDSHIFTS)
    error_bars = {}
    for suite in HELD_OUT_SUITES:
        whitener    = blocks[suite].final_whitener
        rows        = v4_engine.complete_box_rows(blocks[suite])
        covariances = whitener.covariances[rows][:, :config.N_K, :config.N_K]   # (n, 16, 16), C_fit^(-j) per box
        sigma       = np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))       # (n, 16)
        error_bars[f"{suite}__box_row"]     = rows
        error_bars[f"{suite}__sigma"]       = sigma
        error_bars[f"{suite}__correlation"] = covariances / (sigma[:, :, None] * sigma[:, None, :])
        finite_volume = covariances - v4_engine.V_BCEMU[None, :, :]        # C_fv^(-j)/h, as it enters the loop
        error_bars[f"{suite}__sigma_finite_volume"] = np.sqrt(np.diagonal(finite_volume, axis1=1, axis2=2))
        own_covariance = np.asarray(blocks[suite].finite_volume_covariance)    # C_fv,j of the suite's own CV boxes
        error_bars[f"{suite}__sigma_own_finite_volume"] = np.sqrt(np.diag(own_covariance[:config.N_K, :config.N_K]))
    np.savez(OUTPUT_DIR / "error_bars.npz", **error_bars)
    print("saved", OUTPUT_DIR / "error_bars.npz", flush=True)


def main():
    '''
    Score rank 1 (as a check of the pipeline) and the toy model with the loop's engine, or with --error-bars only
    write the per-box error bars.
    '''
    v4_engine.check_engine()                        # the polished Stage 2 and V_bcemu are installed
    if "--error-bars" in sys.argv:
        write_error_bars()
        return
    toy_path = write_toy_submission()
    rank_one_boxes = score_form("T64", RANK_ONE_FILE)
    if not ALL_FREE and not MULTISTART:
        check_against_loop(rank_one_boxes)          # the loop stored MAPs only for its own R = {k1, E}
    score_form(TOY_KEY, toy_path)


if __name__ == "__main__":
    main()
