"""The forward ladder on a per-box score, for either prior.

Score of a set R:  S(R) = sum over folds j and complete held-out boxes b of log Z_b(R).
Ladder:            from R = {}, add the coefficient whose set scores best; the step is promoted if its gain exceeds
                   sigma_fold (std of the four fold totals) of the simpler set, the registered rule of
                   core/engine/scoring.ladder (as perbox_evidence/per_box_evidence.py); at most MAX_SET_SIZE.
With walk_full_path the ladder keeps scoring the best extension up to MAX_SET_SIZE after a step fails, so the best set of
every size M = 0, 1, 2 is known (the analysis needs them); the selected set is still the last promoted one.

The scorer is a function candidate_sets -> {R: entry}, entry with "total", "per_fold", "sigma_fold", "boxes" and
quadrature diagnostics: gaussian_scorer() (the fold prior N(mu, Sigma)) or flat_per_box.flat_scorer() (the flat prior).

Notation
--------
  R           the marginalized set: the coefficients c_R that each held-out box fits for itself under the fold prior;
              the other coefficients c_-R are fixed to their conditional prior mean given c_R. R = {} is written as
              the empty tuple () in code and as "" (or "none" in array names) in the outputs.
  log Z_b(R)  the evidence of held-out box b with c_R marginalized, in nats
  sigma_fold  the sample standard deviation (ddof = 1) of the four fold totals of a set, in nats
              (core/engine/scoring.sigma_fold)

Where it sits: evaluate_v4.py (each loop trial) and analysis/analyse_form.py (the analysis of all 152 equations) call
forward_ladder(), and write sets_summary() to <key>.json and box_arrays() to <key>.npz.
"""
import numpy as np

import v4_engine

per_box_evidence = v4_engine.per_box_evidence

#####################################################################
# Settings
#####################################################################
MAX_SET_SIZE  = 2               # |R| cap of the per-box ladder
SET_SEPARATOR = "+"             # set names in the outputs: "k0+A"; "" is R = {}


def set_name(marginalized):
    '''
    The name of a set in the outputs.

    Parameters:
        marginalized :: tuple or list -- coefficient names, e.g. ("k0", "A")

    Returns:
        name :: str -- names joined by "+" (e.g. "k0+A"), "" for R = {}
    '''
    return SET_SEPARATOR.join(marginalized)


def gaussian_scorer(pool):
    '''
    The per-box scorer under the fold prior N(mu, Sigma) of the polished Stage 2: per_box_evidence.score_sets
    (R = {} is the engine's own evidence, a non-empty R the mode-aware route).

    The returned function closes over the pool, so forward_ladder can call it with the candidate sets alone.

    Parameters:
        pool :: multiprocessing.Pool -- workers forked after v4_engine.install_fitted

    Returns:
        score_sets :: function -- list of tuples (candidate sets R) -> dict R -> entry, entry holding "total",
                                  "per_fold", "sigma_fold", "boxes" (suite -> list of log Z_b) and the quadrature
                                  diagnostics "conv", "tail", "not_pd", "dense_grid"
    '''
    def score_sets(candidate_sets):
        '''
        Score several marginalized sets with the shared worker pool.

        Parameters:
            candidate_sets :: list -- tuples of coefficient names

        Returns:
            scores :: dict -- R -> entry, as described in gaussian_scorer
        '''
        return per_box_evidence.score_sets(pool, candidate_sets)
    return score_sets


def forward_ladder(score_sets, coefficient_names, walk_full_path=False, scores=None, log_prefix=""):
    '''
    The forward ladder of one form on a per-box score.

    Starting from R = {}, each step tries adding every coefficient not yet in the current set, keeps the extension with
    the highest total, and promotes it if total(extension) - total(current) > sigma_fold(current). The first failed
    step ends the promotions: with walk_full_path=False the walk stops there, with walk_full_path=True it goes on
    (without promoting anything more) so that the best set of every size up to MAX_SET_SIZE is scored.

    Parameters:
        score_sets        :: function     -- list of tuples -> dict R -> entry (gaussian_scorer or
                                             flat_per_box.flat_scorer)
        coefficient_names :: list         -- the form's coefficients in Stage-2 order
        walk_full_path    :: bool         -- keep scoring the best extension after a failed step, up to MAX_SET_SIZE
        scores            :: dict or None -- sets already scored (R -> entry), reused and extended in place
        log_prefix        :: str          -- printed before each progress line

    Returns:
        result :: dict -- selected_R (list, the last promoted set), steps (list of dicts R, total, sigma_fold, gain,
                          threshold, promoted, candidates), path (best set of each size, list of lists), scores
                          (R -> entry, every set scored)
    '''
    # Score R = {} first unless the caller passed it in; it is step 0 and always counts as promoted.
    scores = {} if scores is None else scores
    if () not in scores:
        scores.update(score_sets([()]))
    steps    = [{"R": [], "total": scores[()]["total"], "sigma_fold": scores[()]["sigma_fold"], "promoted": True}]
    current  = ()                   # end of the path walked so far
    selected = ()                   # last promoted set
    still_promoting = True          # becomes False at the first failed step; later steps are never promoted
    path     = [[]]                 # best set of each size, starting with size 0

    # One pass of the loop per set size, up to MAX_SET_SIZE (or fewer if the form has fewer coefficients).
    while len(current) < min(MAX_SET_SIZE, len(coefficient_names)):
        # All one-coefficient extensions of the current set; score only those not scored before.
        candidates = [current + (name,) for name in coefficient_names if name not in current]
        missing    = [candidate for candidate in candidates if candidate not in scores]
        if missing:
            scores.update(score_sets(missing))

        # The registered promotion rule: the gain of the best extension must exceed sigma_fold of the simpler set.
        best      = max(candidates, key=lambda candidate: scores[candidate]["total"])
        gain      = scores[best]["total"] - scores[current]["total"]          # nats
        threshold = scores[current]["sigma_fold"]                             # nats
        promoted  = bool(still_promoting and gain > threshold)

        # Record the step, with the total of every candidate tried, for the outputs and the agents' feedback.
        steps.append({"R": list(best), "total": scores[best]["total"], "sigma_fold": scores[best]["sigma_fold"],
                      "gain": gain, "threshold": threshold, "promoted": promoted,
                      "candidates": {set_name(candidate): scores[candidate]["total"] for candidate in candidates}})
        print(f"{log_prefix}best {list(best)} total {scores[best]['total']:.1f}, gain {gain:.1f} vs sigma_fold "
              f"{threshold:.1f} -> {'promoted' if promoted else 'not promoted'}", flush=True)
        path.append(list(best))

        # Promote, or stop promoting (and stop walking unless the full path is wanted).
        if promoted:
            selected = best
        else:
            still_promoting = False
            if not walk_full_path:
                break
        current = best

    return {"selected_R": list(selected), "steps": steps, "path": path, "scores": scores}


def best_single_coefficient(scores, coefficient_names):
    '''
    The best single-coefficient set among those scored: the gate quantity of the loop.

    evaluate_v4.py scores every R = {c} first; a trial whose value falls more than a margin (harness/gate.json) below
    the highest value among the seeds and earlier trials is screened and does not get the full ladder.

    Parameters:
        scores            :: dict -- R -> entry, holding every single-coefficient set
        coefficient_names :: list -- the form's coefficients

    Returns:
        best_value :: float -- highest total over R = {c}, nats
        best_name  :: str   -- the coefficient that gives it
    '''
    best_name  = max(coefficient_names, key=lambda name: scores[(name,)]["total"])
    best_value = float(scores[(best_name,)]["total"])
    return best_value, best_name


def sets_summary(scores):
    '''
    The per-set totals and diagnostics in the json format of per_box_evidence.py (without the per-box values).

    Diagnostics (all over every fold and box of the set): conv_max is the largest change of log Z_b when the
    Gauss-Hermite quadrature gets more nodes (nats), tail_max the largest probability mass the quadrature leaves in its
    tails, not_pd the number of boxes whose Laplace Hessian was not positive definite, and n_dense_grid the number of
    boxes integrated on a dense grid instead of by quadrature.

    Parameters:
        scores :: dict -- R -> entry

    Returns:
        summary :: dict -- set name -> total, per_fold, sigma_fold, conv_max, tail_max, not_pd, n_dense_grid (and the
                           flat prior's extra diagnostics where present)
    '''
    summary = {}
    for marginalized, entry in scores.items():
        row = {"total": entry["total"], "per_fold": entry["per_fold"], "sigma_fold": entry["sigma_fold"],
               "conv_max": entry["conv"], "tail_max": entry["tail"], "not_pd": entry["not_pd"],
               "n_dense_grid": entry["dense_grid"]}
        # Fields that only the flat-prior scorer (flat_per_box.py) writes.
        for extra in ("bounds", "n_undefined", "n_unresolved", "outside_fraction_max", "resolution_max"):
            if extra in entry:
                row[extra] = entry[extra]
        summary[set_name(marginalized)] = row
    return summary


def box_arrays(scores):
    '''
    The per-box log Z_b of every scored set, keyed as in per_box_evidence.py ("<set or none>__<suite>").

    Parameters:
        scores :: dict -- R -> entry

    Returns:
        arrays :: dict -- name (e.g. "none__SIMBA", "k0+A__Astrid") -> 1d array of log Z_b in nats over the suite's
                          complete boxes, in block order; written to <key>.npz with numpy.savez
    '''
    arrays = {}
    for marginalized, entry in scores.items():
        for suite, values in entry["boxes"].items():
            arrays[f"{set_name(marginalized) or 'none'}__{suite}"] = np.array(values)
    return arrays
