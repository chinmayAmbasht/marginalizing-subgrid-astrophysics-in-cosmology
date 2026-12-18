"""The PRX tables from the v4 per-box loop: the equation table (tab:results), the promotion ladder of rank 1, the pool
of all loop and seed forms, and the comparison with non-agentic search.

Where this file sits in the pipeline
------------------------------------
agentic_loop/analysis/analyse_form.py scores every form and writes, per form key, the per-box ladders
(out/per_box_gaussian/<key>.json, out/per_box_flat/<key>.json) and the held-out losses at each set
(out/losses/<key>__<prior>__<set>.json). This script reads them and writes the LaTeX tables. Its functions are also
imported by converged_evidence_numbers.py and converged_tables.py, which rebuild Table I, the ladder and the ablation
table with the converged per-box evidence and the multistart losses; the paper uses those. The pool table
(v4_pool_table.tex) comes from this script only.

Choices behind the tables:
    score       the per-box evidence under the Gaussian fold prior ranks and is reported, in nats per held-out box (3726
                boxes). The paper calls it log Z_cross: Sec. III C defines log Z_cross as the sum over folds and boxes of
                the per-box predictive evidence. The v4 logz_cross files
                (one coefficient shared by a whole suite) are not shown.
    families loop trials that differ only in numerical constants (prior ranges included) or in
                the fixed high-k term (the term with no k_0 or k_1, e.g. -0.72 D q^{1/2} V_1((k/5)^4)) form one
                structural family; tab:results shows the best trial of each family
Rows of tab:results: the best equations of the five best structural families, the simplest loop equation within
sigma_fold of rank 1 (fewest nodes in the sympy expression tree), the best seed form, then the best unconstrained
PySR equation by log Z, the best halo-model PySR equation by log Z and the van Daalen+20 refit.
Losses at each form's selected R (the v4 run, analysis/out/losses/<key>__gaussian__<R>.json): L_0 zero-shot (the
prediction at the fold-prior mean mu) and L_MAP per-box MAP, r^T [C_fit^(-j)]^-1 r with r = Delta S over the 16 k bins
and C_fit^(-j) the covariance of fold j, mean over each suite's boxes and then over the suites; chi^2_nu
the same mean of chi^2 / (16 - M), with M = |R| the number of marginalized coefficients.
The comparison table follows make_prx_appendix_tables_cfit.py. The v4 run rescored only U_c11 and U_c12 of the 23
unconstrained PySR equations (U_c12 the MSE pick, U_c11 the v3 log Z pick), all 19 constrained ones and all 60
seed-grammar forms. The other 21 unconstrained equations were rescored afterwards by the same analysis
(listed in extra_forms_unconstrained.txt); their outputs sit in EXTRA_OUTPUT_DIR, which in this release is the same
folder as OUTPUT_DIR.

Form keys: T## loop trials, S# seed forms, G### seed-grammar enumeration, C_c## halo-model (constrained) and U_c##
unconstrained PySR equations, VD van Daalen+20.

Inputs
    agentic_loop/harness/trial_state.yaml        the loop trials: key, expression, linear and nonlinear coefficients
    agentic_loop/Base/sub/S*.json                the seed forms
    agentic_loop/analysis/fixed_forms.txt,
    agentic_loop/analysis/extra_forms_unconstrained.txt   keys of the comparison forms
    agentic_loop/analysis/out/{per_box_gaussian,losses}/  scores and losses of every form
    ablation/A1/manifest.jsonl, ablation/A1/subs/<key>.json   PySR candidates, their MSE picks and formulas
    cfit_engine/figs/make_prx_appendix_tables_cfit.py   imported for form_latex, marginalized_symbols and NOTATION
Outputs
    paper_outputs/Tables/v4_main_rows.tex, v4_ladder_rows.tex, v4_pool_table.tex, v4_ablation_table.tex
and paper_figures/tables/tables_v4_summary.json (the numbers quoted in the text).
Run (from the repository root):  python paper_figures/tables/make_prx_tables_v4.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import sympy
import yaml

#####################################################################
# Settings
#####################################################################
REPOSITORY_ROOT      = Path(__file__).resolve().parents[2]         # the repository root
RUN_DIR          = (REPOSITORY_ROOT / "agentic_loop")              # v4 archive, unpacked
OUTPUT_DIR       = RUN_DIR / "analysis" / "out"                # per-box ladders and losses of every form
EXTRA_OUTPUT_DIR = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "out"  # the 21 later rescored U forms (same folder here)
EXTRA_FORMS_FILE = REPOSITORY_ROOT / "agentic_loop" / "analysis" / "extra_forms_unconstrained.txt"
TRIAL_STATE_FILE = RUN_DIR / "harness" / "trial_state.yaml"   # every loop trial: expr, lin, nl, scores
SEED_DIR         = RUN_DIR / "Base" / "sub"                    # S1.json ... S5.json, the seed forms
FIXED_FORMS_FILE = RUN_DIR / "analysis" / "fixed_forms.txt"   # keys of the seeds and comparison forms
MANIFEST_FILE    = REPOSITORY_ROOT / "ablation" / "A1" / "manifest.jsonl"        # PySR MSE picks
V3_TABLE_SCRIPT  = REPOSITORY_ROOT / "cfit_engine" / "figs" / "make_prx_appendix_tables_cfit.py"   # LaTeX helpers
TABLE_DIR        = REPOSITORY_ROOT / "paper_outputs" / "Tables"   # where the .tex tables go
SUMMARY_FILE     = Path(__file__).resolve().parent / "tables_v4_summary.json"
N_HELD_OUT_BOXES = 3726            # IllustrisTNG 943, SIMBA 918, Astrid 927, Swift-EAGLE 938
N_DISTINCT_TOP   = 5               # structural families at the top of tab:results
SCALE_SYMBOLS    = {sympy.Symbol("k0"), sympy.Symbol("k1")}   # wavenumber scales of the u and x terms
N_UNCONSTRAINED_PYSR = 23          # unconstrained PySR equations of the v3 ablation (U_c11 was its log Z pick)
MAIN_FORM_WIDTH  = r"0.55\textwidth"   # width of the formula column of tab:results (LaTeX \parbox)
POOL_FORM_WIDTH  = r"0.42\textwidth"   # width of the formula column of the pool table
POOL_ROWS_PER_FLOAT = 13           # rows per full-page table* float (as the v3 pool table)
# shorthands of tab:results, defined in its caption: the two scaled wavenumbers every loop form of the table shares
MAIN_SHORTHANDS = [(r"k\,\allowbreak (D/f_b)^{1/2}/k_0", "u"),          # u = k (D/f_b)^{1/2} / k_0
                   (r"k\,\allowbreak \tilde{D}^{3/4}/k_1", "x"),        # x = k D~^{3/4} / k_1
                   (r"(q)^{1/2}", r"q^{1/2}"),                            # drop the redundant brackets of form_latex
                   (r"(x)^{", r"x^{"),
                   (r"\tilde{\sigma}^{1/2}", r"(\sigma_8/0.8)^{1/2}"),   # sigma~ is not defined in the caption
                   (r"A\,\allowbreak 0.6/q", r"0.6\,A/q")]                   # number before the coefficient
COSMIC_BARYON_FRACTION_MACRO = r"\fcosmic"   # Omega_b/Omega_m in the paper, written \omega_b by form_latex
# hand-written LaTeX of the PySR and van Daalen+20 rows (key -> (formula, row label)); forms not listed here are
# written by form_latex. Notation as in V3_TABLES.NOTATION (omega_b = Omega_b/Omega_m, q = f_b/omega_b).
HAND_FORMS = {"U_c18": (r"$\mathcal{S} = -A_0\,D\,\dfrac{(b_1/\sigma_8-k)^{4}}{(q\,e^{-\omega_b}+k)^{4}}$",
                        "Symbolic regression (PySR)"),
              "C_c10": (r"$\mathcal{S} = -A_0\,D\,\dfrac{k^{2}e^{2\lambda}}{1+k^{2}e^{2\lambda}}$, $\lambda=\omega_b-b_1 q+b_2$",   # lambda, not h: h is the Hubble parameter
                        "Halo-model symbolic regression (PySR)"),
              "C_c14": (r"$\mathcal{S} = -A_0\,D\,W\!\left(k\,e^{\lambda}\right)$, $\lambda=-\Omega_m-\bigl(q-e^{-b_1 q}\bigr)\,e^{\Omega_m}$",
                        "Halo model + SR (PySR)"),
              "VD":    (r"$\mathcal{S} = -A\,k^{a}\,\dfrac{2^{a}+2^{b}c^{\,b-a}}{1+c^{\,b-a}k^{a-b}}\,e^{d\,(1-D/\omega_b)}$, "
                        r"$c=C\,(1-D/\omega_b)$", "van Daalen+20 (refit)")}


def load_v3_table_module():
    '''
    Import the v3 appendix table script as a module, for form_latex (LaTeX of a Python expression string),
    marginalized_symbols (LaTeX list of coefficient names) and NOTATION (the caption text that defines
    W, W_n, V_n, sigma~, D~, omega_b and q). Its main() does not run.

    Returns
    -------
    module          :   module
                         cfit_engine/figs/make_prx_appendix_tables_cfit.py
    '''
    # The script does "from form_latex import form_latex", so its folder (cfit_engine/figs/) must be importable
    sys.path.insert(0, str(V3_TABLE_SCRIPT.parent))                 # its own import of form_latex
    specification = importlib.util.spec_from_file_location("make_prx_appendix_tables_cfit", V3_TABLE_SCRIPT)
    module        = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


V3_TABLES = load_v3_table_module()


def set_name(marginalized):
    '''
    The file-name form of a set of marginalized coefficients, as in out/losses/<key>__<prior>__<set>.json.
    (The "sets" dictionary inside the per-box json files is keyed by "+".join(R) instead, which is "" for
    the empty set.)

    Parameters
    ----------
    marginalized    ::   list
                         coefficient names, e.g. ["k1", "E"]

    Returns
    -------
    name            :   str
                         e.g. "k1+E", or "none" for the empty set
    '''
    if not marginalized:
        return "none"
    return "+".join(marginalized)


def output_directory_of(key):
    '''
    The analysis output directory that holds a form: the v4 run's, or the later rescore of the extra U forms.
    In this release both are agentic_loop/analysis/out/, so the result is the same folder either way.

    Parameters
    ----------
    key             ::   str
                         T##, S#, VD, C_c##, U_c## or G###

    Returns
    -------
    output_dir      :   Path
                         OUTPUT_DIR if the v4 run scored the form, otherwise EXTRA_OUTPUT_DIR
    '''
    if (OUTPUT_DIR / "per_box_gaussian" / f"{key}.json").exists():
        return OUTPUT_DIR
    return EXTRA_OUTPUT_DIR


def form_keys_in(forms_file):
    '''
    The form keys listed in a forms file, one per line (first word), comments and blank lines skipped.

    Parameters
    ----------
    forms_file      ::   Path
                         e.g. FIXED_FORMS_FILE or EXTRA_FORMS_FILE

    Returns
    -------
    keys            :   list
                         form keys in file order
    '''
    keys = []
    # each non-comment line starts with the key; anything after it on the line is ignored
    for line in forms_file.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        keys.append(line.split()[0])
    return keys


def form_record(key):
    '''
    Scores and losses of one form at its selected set, from the v4 outputs.

    Parameters
    ----------
    key             ::   str
                         T##, S#, VD, C_c##, U_c## or G###

    Returns
    -------
    record          :   dict
                         key, score (nats, summed over the four folds and all 3726 held-out boxes),
                         logZ_box (score per box, nats), selected_R (list of the marginalized coefficient
                         names chosen by the ladder), sigma_fold_box (sigma_fold of the selected set, nats
                         per box), n_coeff (number of coefficients p), ladder (list of ladder steps, each
                         with R, total, sigma_fold, promoted), L_zero, L_map, chi2_nu (dimensionless losses)
    '''
    # The per-box Gaussian ladder of the form and its losses at the selected set R
    output_dir   = output_directory_of(key)
    per_box      = json.loads((output_dir / "per_box_gaussian" / f"{key}.json").read_text())
    selected_R   = per_box["selected_R"]
    selected_set = per_box["sets"]["+".join(selected_R)]
    losses_file  = output_dir / "losses" / f"{key}__gaussian__{set_name(selected_R)}.json"
    if not losses_file.exists():
        raise FileNotFoundError(f"{losses_file} is missing: agentic_loop/analysis/analyse_form.py {key} writes the "
                                f"losses of a form at its selected set")
    losses       = json.loads(losses_file.read_text())

    # sigma_fold in the json is for the total score; dividing by the 3726 held-out boxes gives nats per box.
    # The losses json holds the mean over suites of the per-suite box means (and the per-suite values under "suites").
    record = {"key": key, "score": per_box["score"], "logZ_box": per_box["score_per_box"],
              "selected_R": selected_R, "sigma_fold_box": selected_set["sigma_fold"] / N_HELD_OUT_BOXES,
              "n_coeff": per_box["n_coeff"], "ladder": per_box["ladder"],
              "L_zero": losses["L_zero"], "L_map": losses["L_map"], "chi2_nu": losses["chi2_nu"]}
    return record


def loop_and_seed_records():
    '''
    The loop trials T01-T65 and the seeds S1-S5, with their formulas.

    Returns
    -------
    records         :   dict
                         key -> form_record plus expr (sympy-parsable string), lin (linear coefficient
                         names), nl_names (sorted nonlinear coefficient names)
    '''
    records = {}

    # The 65 loop trials and their formulas, from the loop's trial record
    for trial in yaml.safe_load(TRIAL_STATE_FILE.read_text())["trials"]:
        record = form_record(trial["trial"])
        record["expr"]     = trial["expr"]
        record["lin"]      = list(trial["lin"])
        record["nl_names"] = sorted(trial["nl"])         # "nl" maps each nonlinear coefficient to its prior range
        records[trial["trial"]] = record

    # The five seed forms, from their submission files (the file stem is the key, S1 ... S5)
    for seed_file in sorted(SEED_DIR.glob("S*.json")):
        submission = json.loads(seed_file.read_text())
        record = form_record(seed_file.stem)
        record["expr"]     = submission["expr"]
        record["lin"]      = list(submission["lin"])
        record["nl_names"] = sorted(submission["nl"])
        records[seed_file.stem] = record
    return records


def expression_nodes(expr):
    '''
    Number of nodes in the sympy expression tree (symbols, numbers and operations), the complexity
    measure used to pick the simplest equation within sigma_fold of rank 1.

    Parameters
    ----------
    expr            ::   str
                         the form's expression

    Returns
    -------
    nodes           :   int
                         size of the expression tree
    '''
    expression = sympy.sympify(expr)
    # preorder_traversal visits every node of the tree once (each operation, symbol and number)
    nodes      = sum(1 for _ in sympy.preorder_traversal(expression))
    return nodes


def ranked_keys(records):
    '''
    The keys ordered by per-box score, best first. Sorting by the total score gives the same order as
    by logZ_box, since every form is scored on the same 3726 held-out boxes.

    Parameters
    ----------
    records         ::   dict
                         key -> record

    Returns
    -------
    keys            :   list
                         keys, rank 1 first
    '''
    return sorted(records, key=lambda key: records[key]["score"], reverse=True)


def is_high_k_term(term):
    '''
    Whether a term of the sum is the fixed high-k term: it depends on k but on neither scale k_0 nor k_1.

    Parameters
    ----------
    term            ::   sympy.Expr
                         one term of the form's top-level sum

    Returns
    -------
    high_k          :   bool
                         True for terms such as -0.72 D q^{1/2} V_1((k/5)^4)
    '''
    # high-k term: contains the wavenumber k, but no fitted scale k0 or k1 (its scale, e.g. k = 5 h/Mpc, is fixed)
    symbols = term.free_symbols
    high_k  = sympy.Symbol("k") in symbols and not (symbols & SCALE_SYMBOLS)
    return high_k


def structural_family(expr):
    '''
    Skeleton of a form: its sum without the fixed high-k term, with every non-integer number set to 1.

    Parameters
    ----------
    expr            ::   str
                         the form's expression

    Returns
    -------
    family          :   str
                         sympy srepr of the skeleton; forms that differ only in constants or the high-k term share it
    '''
    # Split the expression into the terms of its top-level sum and drop the fixed high-k term
    expression   = sympy.sympify(expr)
    kept_terms   = [term for term in sympy.Add.make_args(expression) if not is_high_k_term(term)]
    skeleton     = sympy.Add(*kept_terms)

    # Set every non-integer constant (e.g. 1.15, 0.75) to 1, so forms that differ only in constants match;
    # integers (exponents such as 2 or 4) are kept because they change the shape of the form.
    # srepr gives a canonical string of the tree, used as the dictionary key of the family.
    replacements = {number: sympy.Integer(1) for number in skeleton.atoms(sympy.Number) if not number.is_integer}
    family       = sympy.srepr(skeleton.xreplace(replacements))
    return family


def distinct_loop_groups(records):
    '''
    Loop trials grouped by structural family, best family first.

    Parameters
    ----------
    records         ::   dict
                         key -> record of the loop and seed forms

    Returns
    -------
    groups          :   list
                         lists of keys, each sorted by score (best first); groups sorted by their best score
    '''
    # Walk the loop trials (seeds excluded) best first, so each family's list is already sorted by score
    keys_of_family = {}
    for key in ranked_keys(records):
        if not key.startswith("T"):
            continue
        keys_of_family.setdefault(structural_family(records[key]["expr"]), []).append(key)

    # order the families by the score of their best trial (the first key of each list)
    groups = sorted(keys_of_family.values(), key=lambda keys: records[keys[0]]["score"], reverse=True)
    return groups


def shortened_form(expr):
    '''
    LaTeX of a loop form for tab:results, with the shorthands u and x of its caption.

    Parameters
    ----------
    expr            ::   str
                         the form's expression

    Returns
    -------
    form_tex        :   str
                         "$\\mathcal{S} = ...$"
    '''
    # LaTeX from the expression tree, then plain text replacements (MAIN_SHORTHANDS) for the caption's shorthands
    latex = V3_TABLES.form_latex(expr)
    for long_text, short_text in MAIN_SHORTHANDS:
        latex = latex.replace(long_text, short_text)
    form_tex = f"$\\mathcal{{S}} = {latex}$"
    return form_tex


def main_row(rank_text, form_tex, note, record, best_logZ_box):
    '''
    One row of tab:results.

    Parameters
    ----------
    rank_text       ::   str
                         rank, or "--" for the literature rows
    form_tex        ::   str
                         LaTeX of the form (with its $...$)
    note            ::   str
                         small line under the form (ids, p)
    record          ::   dict
                         form_record of the row's form
    best_logZ_box   ::   float
                         per-box score of rank 1

    Returns
    -------
    row             :   str
                         LaTeX row and its spacing line
    '''
    # Columns: rank & formula (with the note under it) & M & marginalized coefficients &
    # Delta log Z_cross relative to rank 1 (nats per box, <= 0) & sigma_fold (nats per box) & L_0 & L_MAP
    delta_box = record["logZ_box"] - best_logZ_box
    row = (f"{rank_text} & \\parbox[t]{{{MAIN_FORM_WIDTH}}}{{\\raggedright {form_tex}\\newline {{\\scriptsize {note}}}}} & "
           f"{len(record['selected_R'])} & {V3_TABLES.marginalized_symbols(record['selected_R'])} & "
           f"${delta_box:+.3f}$ & {record['sigma_fold_box']:.2f} & {record['L_zero']:.1f} & {record['L_map']:.2f} \\\\\n"
           "\\addlinespace[2pt]\n")
    return row


def main_rows(records, fixed_records):
    '''
    The rows of tab:results and the facts the caption quotes.

    Parameters
    ----------
    records         ::   dict
                         key -> record of the loop and seed forms
    fixed_records   ::   dict
                         key -> record of the fixed comparison forms (C_c##, U_c##, G###, VD); the C_ and U_
                         records must carry "expr"

    Returns
    -------
    text            :   str
                         LaTeX rows
    facts           :   dict
                         rank_one, groups (the families shown), simplest_tie with simplest_nodes and
                         rank_one_nodes, simplest_gap_in_sigma, within_noise, best_seed, best_constrained,
                         best_unconstrained, rank_of_key (rank in the loop and seed pool, 1 = best)
    '''
    # Rank the loop and seed pool and take the five best structural families
    keys          = ranked_keys(records)
    rank_of_key   = {key: rank for rank, key in enumerate(keys, start=1)}
    rank_one      = records[keys[0]]
    best_logZ_box = rank_one["logZ_box"]
    groups        = distinct_loop_groups(records)[:N_DISTINCT_TOP]

    # One row per family: its best trial (group[0])
    text = ""
    for group in groups:
        record = records[group[0]]
        note   = f"$p={record['n_coeff']}$"                       # no trial ids in the paper
        text  += main_row(str(rank_of_key[group[0]]), shortened_form(record["expr"]), note,
                          record, best_logZ_box)

    # simplest loop equation within sigma_fold of rank 1: fewest expression-tree nodes, ties broken by the higher score.
    # It gets its own row only if it is not already the best trial of a family shown.
    shown_keys  = [group[0] for group in groups]                    # the rows already in the table
    within_noise = [key for key in keys if key.startswith("T")
                    and record_gap(records[key], rank_one) <= rank_one["sigma_fold_box"]]
    nodes_of_key = {key: expression_nodes(records[key]["expr"]) for key in within_noise}
    simplest     = min(within_noise, key=lambda key: (nodes_of_key[key], -records[key]["score"]))
    if simplest not in shown_keys:
        record = records[simplest]
        text  += main_row(str(rank_of_key[simplest]), shortened_form(record["expr"]),
                          f"simplest within $\\sigma_\\mathrm{{fold}}$ of rank~1, $p={record['n_coeff']}$", record,
                          best_logZ_box)

    # the best of the five seed forms
    best_seed = max((key for key in records if key.startswith("S")), key=lambda key: records[key]["score"])
    record    = records[best_seed]
    text     += main_row(str(rank_of_key[best_seed]), shortened_form(record["expr"]),
                         f"best seed form, $p={record['n_coeff']}$", record, best_logZ_box)

    # Below a rule: the literature rows (rank "--"), the best unconstrained and the best halo-model PySR equation
    # by log Z, and the van Daalen+20 refit
    text += "\\midrule\n"
    constrained_keys   = [key for key in fixed_records if key.startswith("C_")]
    best_constrained   = max(constrained_keys, key=lambda key: fixed_records[key]["score"])
    unconstrained_keys = [key for key in fixed_records if key.startswith("U_")]
    best_unconstrained = max(unconstrained_keys, key=lambda key: fixed_records[key]["score"])
    # hand-written LaTeX from HAND_FORMS when the key has one, otherwise form_latex of its expression
    for key in (best_unconstrained, best_constrained, "VD"):
        record = fixed_records[key]
        if key in HAND_FORMS:
            form_tex, name = HAND_FORMS[key]
        else:
            form_tex, name = shortened_form(record["expr"]), "Symbolic regression (PySR)"
        text += main_row("--", form_tex, f"{name}, $p={record['n_coeff']}$", record, best_logZ_box)

    text = text.replace(r"\omega_b", COSMIC_BARYON_FRACTION_MACRO)   # the paper writes Omega_b/Omega_m as \fcosmic

    # The facts the caption and text quote; the simplest tie's gap to rank 1 is in units of sigma_fold
    facts = {"rank_one": keys[0], "groups": groups, "simplest_tie": simplest,
             "simplest_nodes": nodes_of_key[simplest], "rank_one_nodes": expression_nodes(rank_one["expr"]),
             "simplest_gap_in_sigma": record_gap(records[simplest], rank_one) / rank_one["sigma_fold_box"],
             "within_noise": within_noise, "best_seed": best_seed, "best_constrained": best_constrained, "best_unconstrained": best_unconstrained,
             "rank_of_key": rank_of_key}
    return text, facts


def record_gap(record, rank_one):
    '''
    How far a form's per-box score lies below rank 1's, in nats per box.

    Parameters
    ----------
    record          ::   dict
                         form_record
    rank_one        ::   dict
                         form_record of rank 1

    Returns
    -------
    gap             :   float
                         rank 1 minus the form, nats per box (>= 0)
    '''
    return rank_one["logZ_box"] - record["logZ_box"]


def ladder_rows(record):
    '''
    Rows of the promotion ladder of rank 1, in nats per held-out box.

    Parameters
    ----------
    record          ::   dict
                         form_record of rank 1

    Returns
    -------
    text            :   str
                         LaTeX rows (varying coefficients & log Z_cross per box & gain & promoted)
    '''
    # Each ladder step adds the best remaining coefficient to R. Its gain is measured against the last promoted
    # step ("--" for the first step, the empty set R = {}); "promoted" is the ladder's decision for that step
    # (gain larger than the sigma_fold threshold).
    lines             = []
    last_promoted_box = None
    for step in record["ladder"]:
        logZ_box = step["total"] / N_HELD_OUT_BOXES      # step total (nats, all boxes) -> nats per box
        gain     = "--" if last_promoted_box is None else f"{logZ_box - last_promoted_box:.3f}"
        promoted = "yes" if step["promoted"] else "no"
        lines.append(f"{V3_TABLES.marginalized_symbols(step['R'])} & ${logZ_box:.3f}$ & {gain} & {promoted} \\\\")
        if step["promoted"]:
            last_promoted_box = logZ_box
    return "\n".join(lines) + "\n"


def pool_table(records):
    '''
    All loop and seed forms ranked by per-box score, as consecutive table* floats of POOL_ROWS_PER_FLOAT rows.

    Parameters
    ----------
    records         ::   dict
                         key -> record of the loop and seed forms

    Returns
    -------
    text            :   str
                         LaTeX (the first float holds the caption and label)
    '''
    # Ranking, the column header (repeated in every float) and the caption (first float only)
    keys          = ranked_keys(records)
    best_logZ_box = records[keys[0]]["logZ_box"]
    number_of_trials = sum(1 for key in keys if key.startswith("T"))
    header = (r"\toprule Rank & $p$ & Functional form $\mathcal{S}$ & $M$ & Marginalized & $\Delta\log Z_\mathrm{cross}$ & "
              r"$\sigma_\mathrm{fold}$ & $\chi^2_\nu$ & $L_0$ & $L_\mathrm{MAP}$ \\ \midrule")
    caption = (r"\caption{\textbf{All " + str(len(keys)) + r" candidate equations,} ranked by "
               r"$\log Z_\mathrm{cross}$. Daggers mark the five seed forms; the other " + str(number_of_trials) +
               r" are the equations of the agentic loop. Rows with the same form differ in the prior range of a "
               r"nonlinear coefficient. $p$ is the number of coefficients, and we marginalize the $M$ "
               r"coefficients listed under Marginalized in each box. $\Delta\log Z_\mathrm{cross}$ "
               r"(relative to rank~1) and $\sigma_\mathrm{fold}$ are in nats per held-out box. "
               r"$L_0$ and $L_\mathrm{MAP}$ are the zero-shot and adapted losses "
               r"$r^\top \bigl(C_{\mathrm{fit},b}\bigr)^{-1}r$ per box, with $r=\Delta\mathcal{S}$, averaged over the "
               r"boxes of each suite and then over the suites, and $\chi^2_\nu=L_\mathrm{MAP}/(16-M)$. "
               + V3_TABLES.NOTATION + r"\label{tab:pool_cfit}}")

    # One LaTeX row per form: rank & p & formula & M & marginalized & Delta log Z_cross & sigma_fold & chi2_nu & L_0
    # & L_MAP (log-evidence columns in nats per held-out box)
    rows = []
    for rank, key in enumerate(keys, start=1):
        record    = records[key]
        delta_box = record["logZ_box"] - best_logZ_box
        rank_text = f"{rank}$^\\dagger$" if key.startswith("S") else str(rank)      # dagger: a seed form
        rows.append(f"{rank_text} & {record['n_coeff']} & "
                    f"\\parbox[t]{{{POOL_FORM_WIDTH}}}{{\\raggedright ${V3_TABLES.form_latex(record['expr']).replace('(q)^{1/2}', 'q^{1/2}')}$}} & "
                    f"{len(record['selected_R'])} & {V3_TABLES.marginalized_symbols(record['selected_R'])} & "
                    f"${delta_box:+.3f}$ & {record['sigma_fold_box']:.2f} & {record['chi2_nu']:.2f} & "
                    f"{record['L_zero']:.1f} & {record['L_map']:.2f} \\\\")

    # Split the rows into full-page table* floats of POOL_ROWS_PER_FLOAT rows; the later floats get a
    # "(continued)" caption without a label
    lines = []
    for first_row in range(0, len(rows), POOL_ROWS_PER_FLOAT):
        lines.append(r"\begin{table*}[p]")
        lines.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}")
        if first_row == 0:
            lines.append(caption)
        else:
            lines.append(r"\caption*{Table~\ref{tab:pool_cfit} (continued).}")
        lines.append(r"\begin{tabular}{r r l r l r r r r r}")
        lines.append(header)
        lines.extend(rows[first_row:first_row + POOL_ROWS_PER_FLOAT])
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def best_row(name, keys, all_records, rank_one, number_of_equations):
    '''
    One row of the comparison table: the scores of the best of a set of forms.

    Parameters
    ----------
    name                ::   str
                             row label
    keys                ::   list
                             the forms of this search that the v4 run scored
    all_records         ::   dict
                             key -> form_record
    rank_one            ::   dict
                             form_record of rank 1
    number_of_equations ::   int
                             equations the search ran through the pipeline

    Returns
    -------
    row                 :   dict
                             name, n_equations, best (key), logZ_box (nats per box), delta_box (best minus
                             rank 1, nats per box), delta_sigma (delta_box / sigma_fold of rank 1), chi2_nu,
                             L_map, marginalized (selected R), p (number of coefficients)
    '''
    # the best form of this search by score, and its gap to rank 1 in nats per box and in units of sigma_fold
    best_key  = max(keys, key=lambda key: all_records[key]["score"])
    best      = all_records[best_key]
    delta_box = best["logZ_box"] - rank_one["logZ_box"]
    row = {"name": name, "n_equations": number_of_equations, "best": best_key, "logZ_box": best["logZ_box"],
           "delta_box": delta_box, "delta_sigma": delta_box / rank_one["sigma_fold_box"], "chi2_nu": best["chi2_nu"],
           "L_map": best["L_map"], "marginalized": best["selected_R"], "p": best["n_coeff"]}
    return row


def ablation_rows(records, fixed_records):
    '''
    Rows of the comparison with non-agentic search.

    Parameters
    ----------
    records         ::   dict
                         key -> record of the loop and seed forms
    fixed_records   ::   dict
                         key -> record of the fixed comparison forms

    Returns
    -------
    rows            :   list
                         row dicts (best_row), agent loop first and best seed form last
    '''
    # All records in one dictionary, the loop trials and seeds, and rank 1 (the best loop trial)
    all_records = dict(fixed_records)
    all_records.update(records)
    loop_keys   = [key for key in records if key.startswith("T")]
    seed_keys   = [key for key in records if key.startswith("S")]
    rank_one    = max((records[key] for key in loop_keys), key=lambda record: record["score"])

    # The PySR "MSE selection" picks: the candidate flagged pysr_best in each variant,
    # "U" unconstrained and "C" halo-model (constrained). The manifest has one json object per line.
    mse_pick_of_variant = {}
    for line in MANIFEST_FILE.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("pysr_best"):
            mse_pick_of_variant[entry["variant"]] = entry["cid"]
    # The "log Z selection" rows take the best of all scored equations of a search; stop if any of the 23
    # unconstrained PySR equations has not been scored
    unconstrained_keys = [key for key in fixed_records if key.startswith("U_")]
    if len(unconstrained_keys) != N_UNCONSTRAINED_PYSR:
        raise ValueError(f"{len(unconstrained_keys)} unconstrained forms scored, expected {N_UNCONSTRAINED_PYSR}")
    constrained_keys   = [key for key in fixed_records if key.startswith("C_")]
    grammar_keys       = [key for key in fixed_records if key.startswith("G")]

    # One row per search; the MSE picks and the best seed form count as one equation each
    rows = [best_row("Agent loop", loop_keys, all_records, rank_one, len(loop_keys)),
            best_row("Unconstrained symbolic regression, MSE selection", [mse_pick_of_variant["U"]], all_records, rank_one, 1),
            best_row("Halo-model symbolic regression, MSE selection", [mse_pick_of_variant["C"]], all_records, rank_one, 1),
            best_row(r"Unconstrained symbolic regression, $\log Z$ selection", unconstrained_keys, all_records, rank_one,
                     N_UNCONSTRAINED_PYSR),
            best_row(r"Halo-model symbolic regression, $\log Z$ selection", constrained_keys, all_records, rank_one,
                     len(constrained_keys)),
            best_row("Seed-grammar enumeration", grammar_keys, all_records, rank_one, len(grammar_keys)),
            best_row("Best seed form", seed_keys, all_records, rank_one, 1)]
    return rows


def ablation_table(rows):
    '''
    The comparison table as a LaTeX tabular.

    Parameters
    ----------
    rows            ::   list
                         row dicts (best_row)

    Returns
    -------
    text            :   str
                         LaTeX tabular
    '''
    # Columns: search & equations run through the pipeline & log Z_cross per box of its best form & its gap to
    # rank 1 (nats per box) & chi2_nu & L_MAP
    lines = [r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrr}",
             r"\toprule",
             r"Search & Equations & $\log Z_\mathrm{cross}$/box & $\Delta$ vs rank 1 & $\chi^2_\nu$ & $L_\mathrm{MAP}$ \\",
             r"\midrule"]
    for row in rows:
        lines.append(f"{row['name']} & {row['n_equations']} & ${row['logZ_box']:.3f}$ & ${row['delta_box']:+.3f}$ & "
                     f"{row['chi2_nu']:.2f} & {row['L_map']:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def fixed_form_records():
    '''
    The fixed comparison forms (seeds excluded): those of the v4 run and the 21 unconstrained forms rescored later.

    Returns
    -------
    records         :   dict
                         key -> form_record
    '''
    records = {}
    for key in form_keys_in(FIXED_FORMS_FILE) + form_keys_in(EXTRA_FORMS_FILE):
        # the seed forms are also listed in the fixed-forms file; they are already in loop_and_seed_records
        if key.startswith("S"):
            continue
        records[key] = form_record(key)
    return records


def main():
    '''
    Write the four v4 tables and the summary json, and print the numbers for the captions.
    '''
    # Records of the loop and seed pool and of the comparison forms
    records       = loop_and_seed_records()
    fixed_records = fixed_form_records()

    # The formulas of the halo-model (C_) and unconstrained (U_) PySR equations, from their submission files
    for key in [key for key in fixed_records if key[:2] in ("C_", "U_")]:  # formulas for the auto-written SR row
        submission = json.loads((REPOSITORY_ROOT / "ablation" / "A1" / "subs" / f"{key}.json").read_text())
        fixed_records[key]["expr"] = submission["expr"]

    # Build and write the four tables
    rows_text, facts = main_rows(records, fixed_records)
    rank_one = records[facts["rank_one"]]
    ablation = ablation_rows(records, fixed_records)

    (TABLE_DIR / "v4_main_rows.tex").write_text(rows_text)
    (TABLE_DIR / "v4_ladder_rows.tex").write_text(ladder_rows(rank_one))
    (TABLE_DIR / "v4_pool_table.tex").write_text(pool_table(records))
    (TABLE_DIR / "v4_ablation_table.tex").write_text(ablation_table(ablation))

    # The numbers quoted in the text (read for comparison by converged_evidence_numbers.py)
    summary = {"rank_one": facts["rank_one"], "rank_one_logZ_box": rank_one["logZ_box"],
               "sigma_fold_box": rank_one["sigma_fold_box"], "groups": facts["groups"],
               "simplest_tie": facts["simplest_tie"], "simplest_nodes": facts["simplest_nodes"],
               "rank_one_nodes": facts["rank_one_nodes"], "simplest_gap_in_sigma": facts["simplest_gap_in_sigma"],
               "within_noise": facts["within_noise"], "best_seed": facts["best_seed"],
               "best_constrained": facts["best_constrained"], "ablation_rows": ablation,
               "rank_of_key": facts["rank_of_key"]}
    SUMMARY_FILE.write_text(json.dumps(summary, indent=1))

    # Report for the captions
    print("rank 1:", facts["rank_one"], f"{rank_one['logZ_box']:.3f}/box, sigma_fold {rank_one['sigma_fold_box']:.3f}/box")
    print("distinct groups shown:", facts["groups"])
    print("within sigma_fold of rank 1:", facts["within_noise"])
    print(f"simplest tie: {facts['simplest_tie']} ({facts['simplest_nodes']} nodes against {facts['rank_one_nodes']}), "
          f"{facts['simplest_gap_in_sigma']:.2f} sigma_fold below rank 1")
    print("best seed:", facts["best_seed"], "| best constrained SR:", facts["best_constrained"])
    print(ladder_rows(rank_one))
    for row in ablation:
        print(f"{row['name'][:48]:48s} n={row['n_equations']:3d} best={row['best']:6s} {row['logZ_box']:8.3f} "
              f"{row['delta_box']:+8.3f} ({row['delta_sigma']:+.1f} sigma) chi2 {row['chi2_nu']:.2f} L_map {row['L_map']:.2f}")


if __name__ == "__main__":
    main()
