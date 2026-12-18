"""Rewrite the staged inputs of the paper figures with the multistart per-box MAP fits.

The per-box MAP of the v4 loop was one Nelder-Mead from the prior mean; map_engine/multistart_map.py replaces it
(p_engine_cfit.restricted_box_map and flat_prior_map.flat_box_map, in the versions of map_engine/). The zero-shot
predictions, the boxes shown, the fold priors, the flat-prior bounds (agentic_loop/analysis/out/per_box_flat/<key>.json)
and the evidence are unchanged.

Rewritten (same formats, same boxes):
  heldout_fits/inputs/{rank1_M1, rank1_M2, rank1_M3, seed, pysr}.{npz,json}       Fig. heldout_fits
  prior_comparison/fits_inputs/rank1_{gaussian,flat}.{npz,json}                    Fig. prior_fits (App. F)
  heldout_median/inputs/{T64,C_c10}.npz                                           Fig. heldout_median
  money_plot/inputs/money_plot_predictions.npz (the MAP curves of T64 and C_c10 at the money-plot box; this
                                                release's money plot reads results/multistart_fits instead)
  with --bands also money_plot/inputs/bands/{T64,VD,C_c10}.npz (the residuals of every SIMBA box) and the VD curve of
  money_plot_predictions.npz
Not rewritten: heldout_fits/shared_box_predictions/T64__gaussian__<R>.npz, money_plot/inputs/bands/<key>.npz and the
VD curve of money_plot_predictions.npz as shipped are the single-start predictions of the v4 engine
(paper_figures/heldout_fits/predict_shared_boxes.py and the v4 run), and no figure of reproduce.sh reads them. The
first run of this script also rewrote them with the multistart fits; those versions are not part of this release, so
this script leaves the shared-box predictions alone and rewrites the bands and the VD curve (the VD job) only with
--bands (918 boxes per model, about 12 minutes each with one worker).
The per-suite losses in the json files are means over all held-out boxes of the multistart per-box losses in
results/multistart_per_box_losses/<key>__<prior>__<R>.npz (one file per fit below; per_box_losses.py in this folder
recomputes their L_0 and L_MAP columns). The pysr row is labelled "Halo model + SR", as in the paper. A run takes about
5 minutes with one worker (fold fits included; about 50 minutes more with --bands); reproduce.sh draws the figures from
the stored inputs and does not run this script.

Run (from the repository root):
    python paper_figures/multistart/regenerate_inputs.py [workers] [--keys T64,S3,C_c10,VD]
  workers   worker processes of the per-box pool (default 9)
  --keys    run only the jobs of these model keys (default: all four; the VD job runs only with --bands). A file is
            rewritten only when every job that feeds it has run: the median-box file of T64 needs both T64 priors,
            and money_plot_predictions.npz is rewritten with the curves of the keys that ran (the others are kept).
            Running the keys one at a time gives the same files as one full run.
  --bands   also rewrite the money-plot bands with the multistart fits (see "Not rewritten" above)
The fold fits are cached under PK_LOCAL_CACHE (default <repository>/cache/multistart, see local_engine.py).
The S3 and VD submissions are read through cfit_engine/model_comparison_cfit.submission_path_of_key
(cfit_engine/Base/sub/).
Reproduction (without --bands): a run reproduces the staged S curves to about 2e-7 and the per-box losses of the
median-box files to about 1e-5 (the fold fits differ from the stored ones by float rounding, ~3e-9 in S), and the json
files byte for byte. The figures drawn from the rewritten inputs equal the shipped PNGs except for at most a few tens
of antialiased pixels that move by one or two grey levels (of 255).

Notation (README): S(k) = P_hydro / P_DMO - 1 at the 16 k bins of CAMELS; R is the set of marginalized coefficients
refitted per box (the "+"-joined names in the file names, e.g. "k1+E"); L_zero is the whitened loss
r^T [C_fit^(-j)]^-1 r of the zero-shot prediction (all coefficients at the fold prior mean mu) and L_map the same loss
at the per-box MAP. Model keys: T64 is the rank 1 loop trial, S3 a seed form, C_c10 a halo-model symbolic-regression
equation and VD van Daalen+20.

How it works: for each fit in main()'s job list the form is fitted once (four leave-one-suite-out folds, cached as a
pickle under engine.CACHE_ROOT / "fits"), stored in module globals, and a fork-based worker pool then computes the
zero-shot and per-box MAP predictions of the requested boxes in parallel. Every rewritten file keeps the boxes,
truths and zero-shot curves of the file it replaces; the script asserts that they agree.
"""
import json
import multiprocessing
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_engine as engine          # noqa: E402  first: sets the BLAS thread variables before numpy loads
import numpy as np
import yaml
import core.data.camels_inputs as camels_inputs     # noqa: E402  the repository root is on the path after local_engine


#####################################################################
# Settings
#####################################################################
REPO         = engine.REPO
FIGURES      = REPO / "paper_figures"
RESULTS_DIR  = REPO / "results" / "multistart_per_box_losses"            # per-box L_0 and multistart L_MAP of each fit
FLAT_DIR     = REPO / "agentic_loop" / "analysis" / "out" / "per_box_flat"   # flat-prior bounds per form and R
FIT_CACHE    = engine.CACHE_ROOT / "fits"                                # pickled (blocks, folds) of each fitted form
SUITES       = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
MONEY_SUITE  = "SIMBA"
MONEY_BOX    = 835                       # block row of the money-plot box (paper_figures/money_plot: the v3 box)
DEFAULT_WORKERS = 9                      # worker processes when the command line gives none
# "map_search" entry of the rewritten json files, as the stored files carry it ("run/multistart_map.py" is the name the
# minimizer had when the files were written; in this release it is map_engine/multistart_map.py)
MAP_SEARCH_LABEL = "multistart (run/multistart_map.py), 2026-12-14"
ALL_KEYS     = ["T64", "S3", "C_c10", "VD"]   # model keys of the job list in main()

# The form being refitted and its fits. install() sets them in the parent process before the worker pool is forked,
# so every worker inherits them without pickling (predict_task reads them).
FORM   = None                            # set in the parent before the pool forks
FOLDS  = None                            # held-out suite -> FoldFit (fold prior N(mu, Sigma))
BLOCKS = None                            # suite -> SuiteBlock (boxes, features, S, covariances)
BOUNDS = None                            # flat prior only: suite -> (lower, upper) arrays over R; None otherwise


def submission(key):
    '''
    The submission json of one model key (loop trials from their record; S#, C_c##, VD from the v3 resolver).

    Parameters
    ----------

    key             ::   str
                         model key: T## (loop trial), S# (seed form), C_c## (halo-model SR) or VD (van Daalen+20)


    Returns
    -------
    path            :   pathlib.Path
                         the submission json (expression, linear and nonlinear coefficients, features)
    '''
    # loop trials: trial_state.yaml records the submission path relative to the repository's agentic_loop/ folder
    if key.startswith("T"):
        trials = yaml.safe_load((REPO / "agentic_loop" / "harness" / "trial_state.yaml").read_text())["trials"]
        record = next(trial for trial in trials if trial["trial"] == key)
        return REPO / "agentic_loop" / Path(record["submission"]).relative_to("agentic_loop")
    return engine.comparison.submission_path_of_key(key)


def install(key):
    '''
    Fit (or load) the folds of one form and set the module globals the workers read.

    Parameters
    ----------

    key             ::   str
                         model key, as submission()


    Returns
    -------
    None            :   sets the globals FORM, FOLDS and BLOCKS
    '''
    global FORM, FOLDS, BLOCKS
    # van Daalen+20 has four nonlinear coefficients, so it uses the coarser node count of model_comparison_cfit
    nodes = engine.comparison.VAN_DAALEN_NODES if key == "VD" else None
    FORM  = engine.comparison.form_from_submission(key, submission(key), nodes)

    # a cached pickle of the same form's fold fits from an earlier run is reused (delete FIT_CACHE to refit)
    cache = FIT_CACHE / f"{key}.pkl"
    if cache.exists():
        BLOCKS, FOLDS = pickle.load(open(cache, "rb"))
    else:
        BLOCKS, FOLDS = engine.fit_form(FORM)
        FIT_CACHE.mkdir(parents=True, exist_ok=True)
        pickle.dump((BLOCKS, FOLDS), open(cache, "wb"))


def predict_task(task):
    '''
    Zero-shot and per-box MAP prediction of one box (a worker task).

    The box belongs to the held-out suite of its fold, so the fold prior comes from the other three suites. Under the
    Gaussian prior the MAP refits the coefficients R under N(mu_R, Sigma_RR) with the others at their conditional
    prior mean (p_engine_cfit.restricted_box_map). Under the flat prior it refits R inside the stored bounds with the
    others at the fold mean mu_O (flat_prior_map.flat_box_map).

    Parameters
    ----------

    task            ::   tuple
                         (suite, block row, prior "gaussian" or "flat", R as a tuple)


    Returns
    -------
    result          :   tuple
                         (suite, row, truth (16,), zero_shot (16,), map (16,), L_zero, L_map)
    '''
    suite, box, prior, marginalized = task
    fold, block = FOLDS[suite], BLOCKS[suite]          # the fold that holds this suite out
    whitener    = block.final_whitener.for_box(box)     # the box's held-out C_fit^(-j) whitening
    truth       = block.y[box]                          # S of the box, (16,)

    # zero shot and Gaussian-prior MAP; for the flat prior R is passed empty, so the second output is the zero shot
    zero_shot, gaussian_map = engine.comparison.predictions_of_box(FORM, fold, block, box,
                                                                   list(marginalized) if prior == "gaussian" else [])
    map_prediction = gaussian_map

    # flat prior: bounded MAP of R inside the fold's flat-prior rectangle (Stage-2 coordinates)
    if prior == "flat":
        observables = {name: values[[box]] for name, values in block.obs.items()}   # features, each of shape (1, ...)
        map_rows, _ = engine.flat_prior_map.flat_box_map(FORM, observables, block.y[[box]], whitener, fold.s2.mu,
                                                         fold.coeff_order, list(marginalized),
                                                         engine.config.REDSHIFTS, BOUNDS[suite])
        map_prediction = map_rows[0]                    # (1, 16) -> (16,)

    # losses r^T [C_fit^(-j)]^-1 r of both predictions, summed over the 16 bins
    return (suite, int(box), np.asarray(truth), np.asarray(zero_shot), np.asarray(map_prediction),
            engine.comparison.box_loss(whitener, zero_shot, truth),
            engine.comparison.box_loss(whitener, map_prediction, truth))


def predict(pool, prior, marginalized, rows_by_suite):
    '''
    Predictions of the installed form at the given boxes.

    Parameters
    ----------

    pool            ::   multiprocessing.Pool
                         forked after install()

    prior           ::   str
                         "gaussian" or "flat"

    marginalized    ::   list
                         the set R

    rows_by_suite   ::   dict
                         suite -> list of block rows


    Returns
    -------
    results         :   dict
                         suite -> dict of arrays rows, truth, zs, map, L_zero, L_map (in the given row order)
    '''
    # one task per box; pool.map keeps the task order, so each suite's outputs stay in the given row order
    tasks   = [(suite, int(row), prior, tuple(marginalized)) for suite, rows in rows_by_suite.items() for row in rows]
    outputs = pool.map(predict_task, tasks, chunksize=1)

    # regroup the flat list of task results by suite; truth, zs and map are arrays of shape (n_rows, 16)
    results = {}
    for suite in rows_by_suite:
        mine = [output for output in outputs if output[0] == suite]
        results[suite] = {"rows": np.array([output[1] for output in mine]),
                          "truth": np.array([output[2] for output in mine]),
                          "zs": np.array([output[3] for output in mine]),
                          "map": np.array([output[4] for output in mine]),
                          "L_zero": np.array([output[5] for output in mine]),
                          "L_map": np.array([output[6] for output in mine])}
    return results


def suite_losses(key, prior, marginalized):
    '''
    Per-suite mean L_zero and multistart L_map over all held-out boxes, read from
    results/multistart_per_box_losses/<key>__<prior>__<R>.npz (stored results: one entry per held-out box, 3726 in
    all; per_box_losses.py in this folder recomputes the two columns read here and compares them with these files).

    Parameters
    ----------

    key             ::   str
                         model key

    prior           ::   str
                         "gaussian" or "flat"

    marginalized    ::   list
                         the set R


    Returns
    -------
    losses          :   dict
                         suite -> {"L_zero": float, "L_map": float}, means over every complete box of that suite
    '''
    # stored arrays, one entry per held-out box: "suite" (name), "L0" (zero-shot loss) and "L_new" (multistart L_map)
    losses_file = RESULTS_DIR / f"{key}__{prior}__{'+'.join(marginalized)}.npz"
    if not losses_file.exists():
        raise FileNotFoundError(f"{losses_file} is missing: it is part of the repository's stored results "
                                f"(restore it with git; paper_figures/multistart/per_box_losses.py recomputes its "
                                f"L0 and L_new columns)")
    with np.load(losses_file) as stored:
        suite, zero, new = stored["suite"], stored["L0"], stored["L_new"]
    return {name: {"L_zero": float(zero[suite == name].mean()), "L_map": float(new[suite == name].mean())}
            for name in SUITES}


def write_fits_input(path, results, losses, check_rows):
    '''
    One held-out fits input (the v3 format: k, <suite>__rows/truth/zs/map; json with per-suite losses), keeping the
    boxes and the zero-shot curves of the file it replaces.

    Parameters
    ----------

    path            ::   pathlib.Path
                         the input without suffix; path.npz and path.json are both rewritten

    results         ::   dict
                         output of predict() at the boxes of the shared-box set

    losses          ::   dict
                         output of suite_losses()

    check_rows      ::   dict
                         suite -> list of block rows stored in path.npz; the new results must have the same rows


    Returns
    -------
    None            :   writes path.npz and path.json
    '''
    # npz: k (16,) in h/Mpc and, per suite, rows (n,), truth, zs and map (n, 16); only map may change
    old = np.load(path.with_suffix(".npz"))
    out = {"k": old["k"]}
    for suite in SUITES:
        assert np.array_equal(results[suite]["rows"], check_rows[suite]), f"{path.name}: boxes changed in {suite}"
        assert np.allclose(results[suite]["truth"], old[f"{suite}__truth"]), f"{path.name}: truth changed"
        assert np.allclose(results[suite]["zs"], old[f"{suite}__zs"], atol=1e-6), f"{path.name}: zero shot changed"
        for name in ("rows", "truth", "zs", "map"):
            out[f"{suite}__{name}"] = results[suite][name]
    np.savez(path.with_suffix(".npz"), **out)

    # json: replace the per-suite mean losses (over all held-out boxes, not only the boxes drawn) and record the search
    record = json.loads(path.with_suffix(".json").read_text())
    for suite in SUITES:
        record["suites"][suite]["L_zero"] = losses[suite]["L_zero"]
        record["suites"][suite]["L_map"]  = losses[suite]["L_map"]
    record["map_search"] = MAP_SEARCH_LABEL
    path.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote", path.relative_to(REPO), flush=True)


def rows_of(path):
    '''
    The boxes (block rows) per suite of a staged npz.

    Parameters
    ----------

    path            ::   pathlib.Path
                         a staged npz with keys <suite>__rows


    Returns
    -------
    rows_by_suite   :   dict
                         suite -> list of int block rows
    '''
    stored = np.load(path)
    return {suite: [int(row) for row in stored[f"{suite}__rows"]] for suite in SUITES}


def write_band(key, results):
    '''
    Money-plot band of one model: fractional residuals (model - truth) / (1 + truth) of every SIMBA box (complete
    boxes in block order), checked against the stored band's truth and zero-shot residuals.

    (S_model - S_b) / (1 + S_b) = P_model / P_hydro,b - 1, the residual in the power spectrum itself.

    Parameters
    ----------

    key             ::   str
                         model key; the band is money_plot/inputs/bands/<key>.npz

    results         ::   dict
                         output of predict() at every complete SIMBA box


    Returns
    -------
    None            :   rewrites the band's "residual" array (n_boxes, 16); the other arrays are kept
    '''
    path   = FIGURES / "money_plot" / "inputs" / "bands" / f"{key}.npz"
    old    = dict(np.load(path))
    simba  = results[MONEY_SUITE]
    truth  = simba["truth"]                             # (n_boxes, 16)
    zero   = (simba["zs"] - truth) / (1 + truth)        # zero-shot fractional residual, must match the stored one
    assert np.allclose(truth, old["truth"]) and np.allclose(zero, old["residual_zero_shot"], atol=1e-6), key
    old["residual"] = (simba["map"] - truth) / (1 + truth)
    np.savez(path, **old)
    print("wrote", path.relative_to(REPO), flush=True)


def parse_command_line(arguments):
    '''
    The worker count and the model keys to run, from the command line ([workers] [--keys K1,K2,...]).

    Parameters
    ----------

    arguments       ::   list
                         sys.argv[1:]


    Returns
    -------
    workers         :   int
                         worker processes of the per-box pool (DEFAULT_WORKERS if none is given)

    selected_keys   :   list
                         model keys whose jobs run (ALL_KEYS without --keys)

    write_bands     :   bool
                         True with --bands: rewrite the money-plot bands
    '''
    workers       = DEFAULT_WORKERS
    selected_keys = list(ALL_KEYS)
    write_bands   = False
    position      = 0
    while position < len(arguments):
        argument = arguments[position]
        if argument == "--bands":
            write_bands = True
            position   += 1
            continue
        if argument == "--keys":
            selected_keys = arguments[position + 1].split(",")
            position += 2
            continue
        workers   = int(argument)
        position += 1

    unknown_keys = [key for key in selected_keys if key not in ALL_KEYS]
    assert not unknown_keys, f"unknown keys {unknown_keys}; choose from {ALL_KEYS}"
    return workers, selected_keys, write_bands


def main():
    '''
    Refit every job of the list below with the multistart per-box MAP and rewrite the staged figure inputs.

    Returns
    -------
    None            :   writes the files listed in the module docstring
    '''
    camels_inputs.require_staged_inputs()      # stops with a message if ./reproduce.sh build has not been run
    global BOUNDS
    start = time.time()
    workers, selected_keys, write_bands = parse_command_line(sys.argv[1:])

    # boxes of the existing staged inputs: the shared held-out boxes of the fits figures and the median-S boxes
    shared       = rows_of(FIGURES / "heldout_fits" / "inputs" / "rank1_M2.npz")
    median_rows  = rows_of(FIGURES / "heldout_median" / "inputs" / "T64.npz")
    fits_inputs  = FIGURES / "heldout_fits" / "inputs"
    prior_inputs = FIGURES / "prior_comparison" / "fits_inputs"
    money_arrays = dict(np.load(FIGURES / "money_plot" / "inputs" / "money_plot_predictions.npz"))

    # key, prior, R, outputs: shared-box fits inputs, median-box role, money-plot model
    # (T64 with R of size M = 1, 2, 3 are the rank 1 rows M=1, M=2, M=3; the median-box role says under which key of
    # heldout_median/inputs/<key>.npz the predictions are stored; the last flag asks for the MAP curve at the money-plot
    # box and, with --bands, the SIMBA money-plot band)
    jobs = [("T64", "gaussian", ["k1"], [fits_inputs / "rank1_M1"], None, False),
            ("T64", "gaussian", ["k1", "E"], [fits_inputs / "rank1_M2", prior_inputs / "rank1_gaussian"], "gaussian", True),
            ("T64", "gaussian", ["k1", "E", "A"], [fits_inputs / "rank1_M3"], None, False),
            ("T64", "flat", ["k1", "k0"], [prior_inputs / "rank1_flat"], "flat", False),
            ("S3", "gaussian", ["k0", "A"], [fits_inputs / "seed"], None, False),
            ("C_c10", "gaussian", ["b2"], [fits_inputs / "pysr"], "gaussian", True),
            ("VD", "gaussian", ["b"], [], None, True)]          # vd.npz: older boxes, not drawn (van Daalen is in App. E2)
    # --keys: keep only the jobs of the selected model keys; the VD job writes only money-plot outputs whose shipped
    # versions are single start, so it runs only with --bands
    jobs = [job for job in jobs if job[0] in selected_keys]
    if not write_bands:
        jobs = [job for job in jobs if job[0] != "VD"]
    median_new = {}                     # (key, prior role) -> predict() output at the median-S boxes
    any_money  = False                  # True once a money-plot curve has been recomputed
    for key, prior, marginalized, fits_paths, median_role, band in jobs:
        install(key)

        # flat prior: the per-suite (per-fold) bounds over R, written by agentic_loop/analysis/analyse_form.py
        BOUNDS = None
        if prior == "flat":
            stored = json.loads((FLAT_DIR / f"{key}.json").read_text())["sets"]["+".join(marginalized)]["bounds"]
            BOUNDS = {suite: (np.array(value["lower"]), np.array(value["upper"])) for suite, value in stored.items()}
        losses = suite_losses(key, prior, marginalized)

        # fork after install() and after BOUNDS is set, so the workers see this job's globals
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            # shared held-out boxes: the held-out fits and prior-fits figures
            results = predict(pool, prior, marginalized, shared)
            for path in fits_paths:
                write_fits_input(path, results, losses, rows_of(path.with_suffix(".npz")))

            # median-S boxes: kept in memory and written after the loop (one file combines the two priors)
            if median_role:
                median_new[(key, median_role)] = predict(pool, prior, marginalized, median_rows)

            # money plot: the MAP curve of the money-plot box itself and, with --bands, every complete SIMBA box for
            # the band
            if band:
                if write_bands:
                    simba_rows = {MONEY_SUITE: [int(row) for row in engine.complete_box_rows(BLOCKS[MONEY_SUITE])]}
                else:
                    simba_rows = {MONEY_SUITE: [MONEY_BOX]}
                band_results = predict(pool, prior, marginalized, simba_rows)
                if write_bands:
                    write_band(key, band_results)
                position = list(band_results[MONEY_SUITE]["rows"]).index(MONEY_BOX)
                assert np.allclose(band_results[MONEY_SUITE]["truth"][position], money_arrays["truth"])
                money_arrays[f"model_map__{key}"] = band_results[MONEY_SUITE]["map"][position].astype(np.float32)
                any_money = True
        print(f"{key} {prior} {marginalized}: {time.time() - start:.0f} s", flush=True)

    # the money-plot curves of the keys that ran replace theirs; the curves of the other keys are kept
    if any_money:
        np.savez(FIGURES / "money_plot" / "inputs" / "money_plot_predictions.npz", **money_arrays)
        print("wrote paper_figures/money_plot/inputs/money_plot_predictions.npz", flush=True)

    # median-S boxes: <suite>__gaussian and <suite>__flat are MAP curves (n_boxes, 16); <suite>__losses has columns
    # (L_zero, L_map Gaussian[, L_map flat]) of shape (n_boxes, 2 or 3)
    for key, roles in (("T64", ("gaussian", "flat")), ("C_c10", ("gaussian",))):
        # a file is rewritten only when the jobs of all its roles ran (see --keys)
        missing_roles = [role for role in roles if (key, role) not in median_new]
        if missing_roles:
            continue
        path = FIGURES / "heldout_median" / "inputs" / f"{key}.npz"
        old  = dict(np.load(path))
        for suite in SUITES:
            gaussian = median_new[(key, "gaussian")][suite]
            assert np.array_equal(gaussian["rows"], old[f"{suite}__rows"]) and np.allclose(gaussian["truth"], old[f"{suite}__truth"])
            old[f"{suite}__gaussian"] = gaussian["map"]
            columns = [gaussian["L_zero"], gaussian["L_map"]]
            if "flat" in roles:
                old[f"{suite}__flat"] = median_new[(key, "flat")][suite]["map"]
                columns.append(median_new[(key, "flat")][suite]["L_map"])
            old[f"{suite}__losses"] = np.stack(columns, axis=1)
        np.savez(path, **old)
        print("wrote", path.relative_to(REPO), flush=True)

    print(f"done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
