"""
Term-by-term test of the toy model against rank 1. The test that selected the terms of toy v2.

Pass test, term by term: each toy term must reproduce its rank-1 partner's shape, sign and scaling at the fold means
on all held-out boxes, within the LSST error.

For every held-out box we evaluate the rank-1 terms at the fold means of the box's suite
(coefficients/rank1_fold_coefficients.json). Each toy term's free constants are fitted per suite, as rank 1's
coefficients are, by minimizing sum over boxes and k of [(toy - rank1) / sigma_LSST(k)]^2, with sigma_LSST the square
root of the diagonal of V_bcemu_flat. A box's score is max over k of |toy - rank1| / sigma_LSST.

    term            rank 1                                         Sec. V B toy                 toy v2
    near ejection   -D W_4(u) [A + 1.15 V_1(u)]                    -A D W(u)                    -A D W_4(u)
    far ejection    (E omega_b - C D^3/omega_b^2) X(x)             E omega_b W(x)               E (omega_b + D)
                                                                                                G(1.18 x)
    inner           -0.72 D q^(1/2) V_1[(k/5)^4]                   -0.76 D W_4(k/4.7)           same as Sec. V B

with u = k (D/f_b)^(1/2) / k0, x = k D-tilde^(3/4) / k1, X(x) = x^2/(1+x^6)^(1/3), W = W_2, G(y) = 1 - exp(-y^2)
(one minus the Fourier window of a Gaussian profile), q = f_b/omega_b. The bounded reach u = k (D/omega_b)^(1/2) / k0
is tested on the toy v2 near ejection. Condensation has no rank-1 partner.

The summary (toy_v2_term_test.json) lists, per term and variant, the fitted constants of each suite and the median,
90th percentile and share below 1 of the box scores, for all boxes and for the strongly depleted boxes (q < 0.35).
The figure shows the cumulative distribution of the box scores, one panel per rank-1 term.

Where it sits in the pipeline:
    reads   toy_model/box_features.npz (stage_box_features.py), coefficients/rank1_fold_coefficients.json,
            vbcemu/out/v_bcemu.npz (key V_bcemu_flat)
    writes  toy_model/toy_v2_term_test.png and toy_model/toy_v2_term_test.json
    the terms it selects are the toy v2 of loop_matched_fits.py (--toy-v2, --toy-v2-no-condensation)
Run from the repository root:  python paper_figures/toy_model/toy_v2_term_test.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

TOY_MODEL_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT   = TOY_MODEL_DIR.parents[1]                                # the repository root
sys.path.insert(0, str(TOY_MODEL_DIR))
sys.path.insert(0, str(REPOSITORY_ROOT / "figure_style"))
import rank1_form                                     # noqa: E402
import fig1_oldstyle as panel_style                   # noqa: E402  the plotting style of Fig. 1 (LaTeX labels)
import matplotlib.pyplot as plt                       # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))       # the repository root, for core.data.camels_inputs
import core.data.camels_inputs as camels_inputs                 # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # overflow of u^n at large u in discarded trial steps

#####################################################################
# Settings
#####################################################################
FEATURE_FILE     = TOY_MODEL_DIR / "box_features.npz"
COEFFICIENT_FILE = TOY_MODEL_DIR.parent / "coefficients" / "rank1_fold_coefficients.json"
SURVEY_FILE      = REPOSITORY_ROOT / "vbcemu" / "out" / "v_bcemu.npz"
FIGURE_FILE      = TOY_MODEL_DIR / "toy_v2_term_test.png"
SUMMARY_FILE     = TOY_MODEL_DIR / "toy_v2_term_test.json"
DEFICIT_PIVOT    = 0.05          # D-tilde = D / 0.05
GAUSSIAN_SCALE   = 1.18          # X(x) ~ 1 - exp(-(1.18 x)^2) to 0.046 (largest absolute difference over all x)
INNER_AMPLITUDE  = 0.76          # fixed inner term of the Sec. V B toy, 2 g
INNER_WAVENUMBER = 4.7           # 1 / r_in, h/Mpc
LOW_RETENTION    = 0.35          # strongly depleted halos: q < 0.35
NUMBER_OF_STARTS = 6             # random starts per suite fit
RANDOM_SEED      = 20261212      # fixed seed, so the random starts (and the fits) are reproducible
FIGURE_DPI       = 200
IBM_BLUE, IBM_MAGENTA, IBM_YELLOW = "#648fff", "#dc267f", "#ffb000"
# legend text of the inner term, with its sign and amplitude; the summary keeps its key "both toys, $D\,W_4(k/4.7)$"
INNER_LEGEND_LABEL = r"both toys, $-0.76\,D\,W_4(k/4.7)$"


#####################################################################
# Boxes and rank-1 terms
#####################################################################
def load_boxes():
    '''
    Box features, the fold-mean coefficients of each box's suite, and the LSST error.

    Each box gets the fold means of the fold that holds its suite out, so the rank-1 terms below are the zero-shot
    terms of that box.

    Returns
    -------
    boxes           :   dict
                         k (16,) in h/Mpc, suite, D, f_b, omega_b (N,), A, C, E, k0, k1 (N,) in native units,
                         sigma (16,) the LSST 1 sigma on S
    '''
    features   = np.load(FEATURE_FILE, allow_pickle=True)
    fold_means = json.loads(COEFFICIENT_FILE.read_text())["means_by_fold"]
    suites     = features["suite"].astype(str)
    boxes      = {name: features[name] for name in ("k", "D", "f_b", "omega_b")}
    boxes["suite"] = suites
    # per-box copies of the fold means of the box's suite
    for name in ("A", "C", "E", "k0", "k1"):
        boxes[name] = np.array([fold_means[suite][name] for suite in suites])
    boxes["sigma"] = np.sqrt(np.diag(np.load(SURVEY_FILE)["V_bcemu_flat"]))
    return boxes


def rank_one_terms(boxes):
    '''
    Rank-1 terms at the fold means, the far term with both its E and C parts.

    Unlike rank1_form.rank_one_terms, the coefficients here differ from box to box (each box has its suite's fold
    means), so they are broadcast as (N, 1) columns too.

    Parameters
    ----------
    boxes           ::   dict
                         output of load_boxes

    Returns
    -------
    terms           :   dict
                         near, far, inner -> (N, 16)
    '''
    # Broadcasting layout: boxes along the rows (N, 1), k along the columns (1, 16)
    k_grid      = boxes["k"][None, :]
    deficit     = boxes["D"][:, None]
    halo        = boxes["f_b"][:, None]
    cosmic      = boxes["omega_b"][:, None]
    # scaled wavenumbers and shapes of Eq. (rank1)
    u_scaled    = k_grid / boxes["k0"][:, None] * np.sqrt(deficit / halo)
    x_scaled    = k_grid * (deficit / DEFICIT_PIVOT) ** 0.75 / boxes["k1"][:, None]
    far_shape   = x_scaled ** 2 / (1.0 + x_scaled ** 6) ** (1.0 / 3.0)                       # X(x)
    near_depth  = boxes["A"][:, None] + rank1_form.FIXED_U_AMPLITUDE * rank1_form.saturating(u_scaled, 1)
    far_amplitude = boxes["E"][:, None] * cosmic - boxes["C"][:, None] * deficit ** 3 / cosmic ** 2
    inner_shape = rank1_form.saturating((k_grid / rank1_form.HIGH_K_PIVOT) ** 4, 1)
    return {"near":  -deficit * rank1_form.window(u_scaled, 4) * near_depth,
            "far":   far_amplitude * far_shape,
            "inner": -rank1_form.FIXED_HIGH_K_WEIGHT * deficit * np.sqrt(halo / cosmic) * inner_shape}


#####################################################################
# Toy terms
#####################################################################
def near_ejection(parameters, boxes, window_power, reach_law):
    '''
    Near ejection -A D W_n(u), u = k R / k0, with the reach R = (D / f_b)^(1/2) or (D / omega_b)^(1/2).

    Since D = omega_b - f_b, (D / omega_b)^(1/2) = (1 - q)^(1/2) is bounded by 1, while (D / f_b)^(1/2) grows without
    bound as the halos lose their baryons (q -> 0).

    Parameters
    ----------
    parameters      ::   numpy.ndarray
                         A, log10 k0 (k0 in h/Mpc)
    boxes           ::   dict
                         output of load_boxes (or a suite subset of it)
    window_power    ::   int
                         n: 2 (Sec. V B toy) or 4 (toy v2)
    reach_law       ::   str
                         "D/f_b" (rank 1) or "D/omega_b" (bounded, (1 - q)^(1/2))

    Returns
    -------
    values          :   numpy.ndarray
                         (N, 16)
    '''
    denominator = boxes["f_b"] if reach_law == "D/f_b" else boxes["omega_b"]
    reach       = np.sqrt(boxes["D"] / denominator)[:, None]                  # (N, 1)
    u_scaled    = boxes["k"][None, :] * reach / 10.0 ** parameters[1]
    return -parameters[0] * boxes["D"][:, None] * rank1_form.window(u_scaled, window_power)


def far_ejection(parameters, boxes, version):
    '''
    Far ejection: E omega_b W(x) (Sec. V B toy) or E (omega_b + D) G(1.18 x) (toy v2), x = k D-tilde^(3/4) / k1.

    Parameters
    ----------
    parameters      ::   numpy.ndarray
                         E, log10 k1 (k1 in h/Mpc)
    boxes           ::   dict
                         output of load_boxes (or a suite subset of it)
    version         ::   str
                         "paper" or "v2"

    Returns
    -------
    values          :   numpy.ndarray
                         (N, 16)
    '''
    x_scaled = boxes["k"][None, :] * (boxes["D"][:, None] / DEFICIT_PIVOT) ** 0.75 / 10.0 ** parameters[1]
    if version == "paper":
        return parameters[0] * boxes["omega_b"][:, None] * rank1_form.window(x_scaled, 2)
    # G(y) = 1 - exp(-y^2): one minus the Fourier window of a Gaussian gas profile
    gaussian_window = 1.0 - np.exp(-(GAUSSIAN_SCALE * x_scaled) ** 2)
    return parameters[0] * (boxes["omega_b"] + boxes["D"])[:, None] * gaussian_window


def inner_rearrangement(boxes):
    '''
    Fixed inner term of both toys, -0.76 D W_4(k / 4.7).

    Parameters
    ----------
    boxes           ::   dict
                         output of load_boxes

    Returns
    -------
    values          :   numpy.ndarray
                         (N, 16)
    '''
    return -INNER_AMPLITUDE * boxes["D"][:, None] * rank1_form.window(boxes["k"][None, :] / INNER_WAVENUMBER, 4)


#####################################################################
# Fits and scores
#####################################################################
def suite_subset(boxes, rows):
    '''
    The boxes of one suite.

    An entry is treated as per-box when it is 1d with one value per box; the shared arrays k and sigma (length 16)
    are passed through unchanged.

    Parameters
    ----------
    boxes           ::   dict
                         output of load_boxes
    rows            ::   numpy.ndarray
                         (N,) boolean mask

    Returns
    -------
    subset          :   dict
                         per-box arrays restricted to rows, shared arrays unchanged
    '''
    return {name: (value[rows] if np.ndim(value) == 1 and len(value) == len(rows) else value)
            for name, value in boxes.items()}


def fit_per_suite(model, start_low, start_high, boxes, target):
    '''
    Fit a toy term per suite to its rank-1 partner, in units of the LSST error.

    For each suite, unbounded least squares from NUMBER_OF_STARTS random starts drawn uniformly between start_low and
    start_high; the start with the lowest cost is kept.

    Parameters
    ----------
    model           ::   callable
                         model(parameters, boxes) -> (n, 16)
    start_low       ::   list
                         lower edges of the random starts
    start_high      ::   list
                         upper edges of the random starts
    boxes           ::   dict
                         output of load_boxes
    target          ::   numpy.ndarray
                         (N, 16) rank-1 partner

    Returns
    -------
    prediction      :   numpy.ndarray
                         (N, 16)
    constants       :   dict
                         suite -> fitted parameters (rounded to 3 decimals)
    '''
    generator  = np.random.default_rng(RANDOM_SEED)
    prediction = np.zeros_like(target)
    constants  = {}
    for suite in np.unique(boxes["suite"]):
        rows   = boxes["suite"] == suite
        subset = suite_subset(boxes, rows)
        best   = None
        for _ in range(NUMBER_OF_STARTS):
            start  = generator.uniform(start_low, start_high)
            # residuals (toy - rank1) / sigma_LSST(k) of every box and k of the suite, flattened
            result = least_squares(lambda values: ((model(values, subset) - target[rows]) / boxes["sigma"]).ravel(),
                                   start)
            if best is None or result.cost < best.cost:
                best = result
        prediction[rows] = model(best.x, subset)
        constants[suite] = [round(float(value), 3) for value in best.x]
    return prediction, constants


def box_scores(prediction, target, boxes):
    '''
    Per-box score, max over k of |toy - rank1| / sigma_LSST.

    Parameters
    ----------
    prediction      ::   numpy.ndarray
                         (N, 16) toy term
    target          ::   numpy.ndarray
                         (N, 16) rank-1 partner
    boxes           ::   dict
                         output of load_boxes (for sigma)

    Returns
    -------
    scores          :   numpy.ndarray
                         (N,); a score below 1 means the toy term is within the LSST error at every k
    '''
    return np.max(np.abs(prediction - target) / boxes["sigma"][None, :], axis=1)


def summarize(scores, depleted):
    '''
    Median, 90th percentile and share of boxes below 1 sigma, for all boxes and for q < 0.35.

    Parameters
    ----------
    scores          ::   numpy.ndarray
                         (N,)
    depleted        ::   numpy.ndarray
                         (N,) boolean mask of q < 0.35

    Returns
    -------
    summary         :   dict
                         "all" and "q_below_0.35" -> {"median", "p90", "share_below_1_sigma"}
    '''
    def statistics(values):
        '''
        Median, 90th percentile and share below 1 of a set of scores, rounded.

        Parameters
        ----------
        values          ::   numpy.ndarray
                             1d array of box scores

        Returns
        -------
        statistics      :   dict
                             "median", "p90", "share_below_1_sigma"
        '''
        return {"median": round(float(np.median(values)), 2), "p90": round(float(np.percentile(values, 90)), 2),
                "share_below_1_sigma": round(float(np.mean(values < 1.0)), 3)}
    return {"all": statistics(scores), "q_below_0.35": statistics(scores[depleted])}


def run_tests(boxes):
    '''
    Fit and score every toy term against its rank-1 partner.

    Parameters
    ----------
    boxes           ::   dict
                         output of load_boxes

    Returns
    -------
    results         :   dict
                         term -> variant -> {"scores": (N,), "constants": dict}
    '''
    terms = rank_one_terms(boxes)
    # ranges of the random starts: ([A, log10 k0] low, high) and ([E, log10 k1] low, high)
    near_start = ([0.5, -1.0], [2.5, 0.5])
    far_start  = ([-0.6, -0.5], [0.0, 0.8])
    # variant label (used in the figure legend and the summary) -> model(parameters, boxes)
    near_variants = {"Sec. V B toy, $W(u)$":
                         lambda values, subset: near_ejection(values, subset, 2, "D/f_b"),
                     "toy v2, $W_4(u)$":
                         lambda values, subset: near_ejection(values, subset, 4, "D/f_b"),
                     r"toy v2, bounded reach $(1-q)^{1/2}$":
                         lambda values, subset: near_ejection(values, subset, 4, "D/omega_b")}
    far_variants = {r"Sec. V B toy, $\omega_b W(x)$":
                        lambda values, subset: far_ejection(values, subset, "paper"),
                    r"toy v2, $(\omega_b + D)\,G(x)$":
                        lambda values, subset: far_ejection(values, subset, "v2")}
    results = {"near": {}, "far": {}, "inner": {}}
    for label, model in near_variants.items():
        prediction, constants = fit_per_suite(model, *near_start, boxes, terms["near"])
        results["near"][label] = {"scores": box_scores(prediction, terms["near"], boxes), "constants": constants}
    for label, model in far_variants.items():
        prediction, constants = fit_per_suite(model, *far_start, boxes, terms["far"])
        results["far"][label] = {"scores": box_scores(prediction, terms["far"], boxes), "constants": constants}
    # the inner term has no free constant: score it directly
    inner_scores = box_scores(inner_rearrangement(boxes), terms["inner"], boxes)
    results["inner"]["both toys, $D\\,W_4(k/4.7)$"] = {"scores": inner_scores, "constants": "fixed"}
    return results


#####################################################################
# Figure
#####################################################################
def variant_color(label):
    '''
    IBM colour of a toy variant: Sec. V B toy yellow, toy v2 blue, bounded reach magenta.

    Parameters
    ----------
    label           ::   str
                         variant label of run_tests

    Returns
    -------
    color           :   str
                         hex colour
    '''
    if "bounded" in label:
        return IBM_MAGENTA
    return IBM_YELLOW if "Sec. V B" in label else IBM_BLUE


def draw_figure(results, depleted):
    '''
    Cumulative share of boxes against the term-by-term score, one panel per rank-1 term.

    Solid lines: all held-out boxes; dashed: the strongly depleted boxes (q < 0.35). The dotted vertical line at a
    score of 1 marks the LSST error.

    Parameters
    ----------
    results         ::   dict
                         output of run_tests
    depleted        ::   numpy.ndarray
                         (N,) boolean mask of q < 0.35
    '''
    panel_style.style()
    titles = {"near": "near ejection", "far": "far ejection ($E$ and $C$ parts)", "inner": "inner rearrangement"}
    figure, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), sharey=True)
    for axis, (term, variants) in zip(axes, results.items()):
        for label, result in variants.items():
            color  = "black" if term == "inner" else variant_color(label)
            legend_label = INNER_LEGEND_LABEL if term == "inner" else label
            # empirical cumulative distribution: sorted scores against evenly spaced fractions 0 to 1
            ordered_all      = np.sort(result["scores"])
            ordered_depleted = np.sort(result["scores"][depleted])
            axis.plot(ordered_all, np.linspace(0, 1, len(ordered_all)), color=color, lw=2.2, label=legend_label)
            axis.plot(ordered_depleted, np.linspace(0, 1, len(ordered_depleted)), color=color, lw=2.2, ls="--")
        axis.axvline(1.0, color="gray", lw=1.0, ls=":")
        axis.set_xscale("log")
        axis.set_xlim(0.02, 10.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel(r"max$_k\,|S_{\rm toy} - S_{\rm rank\,1}|\,/\,\sigma_{\rm LSST}$")
        axis.text(0.04, 0.95, titles[term], transform=axis.transAxes, va="top", ha="left")
        axis.legend(loc="lower right", fontsize=11)
    axes[0].set_ylabel("fraction of held-out boxes")
    # add the dashed-line entry to the first panel's legend and redraw it
    axes[0].plot([], [], color="gray", lw=2.2, ls="--", label="boxes with $q < 0.35$")
    axes[0].legend(loc="lower right", fontsize=11)
    figure.tight_layout()
    figure.savefig(FIGURE_FILE, dpi=FIGURE_DPI, bbox_inches="tight")


def main():
    '''
    Run the term-by-term tests, write and print the summary, and draw the figure.
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    boxes    = load_boxes()
    depleted = boxes["f_b"] / boxes["omega_b"] < LOW_RETENTION           # q < 0.35
    results  = run_tests(boxes)
    summary  = {term: {label: {"constants_per_suite": result["constants"], **summarize(result["scores"], depleted)}
                       for label, result in variants.items()}
                for term, variants in results.items()}
    SUMMARY_FILE.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    draw_figure(results, depleted)


if __name__ == "__main__":
    main()
