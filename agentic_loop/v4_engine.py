"""The engine of agentic_loop, installed once by importing this module.

What it does
------------
The scoring engine of this repository is built in layers, each layer a module in its own folder that patches the
layer below it when it is imported. Importing this module stacks those layers in the right order and adds the last
one, so every script of the loop (evaluate_v4.py, per_box_ladder.py, flat_per_box.py, box_predictions.py and the
analysis scripts) scores an equation with exactly the same engine:

  covariance   Stage 1 C_fit,s = C_fv,s/h + V_bcemu; held out C_fit^(-j) = C_fv^(-j)/h + V_bcemu
               (vsurvey/vsurvey_engine.py installs the C_fit engine and V_survey, then this module swaps V_survey
               for V_bcemu: the LSST Y10 survey covariance of S restricted to the 3-parameter BCemu family with flat
               priors on the emulator domain, V_bcemu_flat of vbcemu/out/v_bcemu.npz, built by
               vbcemu/build_v_bcemu.py)
  Stage 2      the converged fit of stage2_polish/stage2_polish.py, installed before any fold is fitted
  per-box      the mode-aware integration of perbox_evidence/per_box_evidence.py, imported for its
               functions only; its globals FORM, FOLDS, BLOCKS are set by install_fitted() before a worker pool forks
Nothing in those folders is edited: the swaps are done by assigning module attributes at import time.

Notation (as in the paper and README.md)
----------------------------------------
  S(k)      the suppression P_hydro/P_DMO - 1 at z = 0, sampled at 16 k nodes
  C_fv      the finite-volume (cosmic-variance) covariance of S of one suite; C_fv^(-j) is the one used for the
            held-out suite j
  h         the Hartlap factor (27 - 16 - 2) / (27 - 1) = 9/26 (cfit_engine/p_engine_cfit.py); dividing C_fv by h
            inflates a covariance estimated from a finite number of boxes
  V_bcemu   a (16, 16) covariance of the absolute residual Delta S that stands for the LSST Y10 cosmic-shear error,
            restricted to the BCemu family (the C_survey term of C_fit = C_fv/h + C_survey)
  fold j    leave-one-suite-out fold: coefficients are fitted to the three other suites, and their population mean mu
            and covariance Sigma (the fold prior) are used to score the boxes of suite j

Use
---
The caller must set PK_NS_DIR and PK_FROZEN (the engine cache and the freeze file) before importing this module: the
engine modules read them at import. evaluate_v4.py and analysis/analyse_form.py set both at their top, before they
import this module.
"""
import os
import sys
from pathlib import Path

#####################################################################
# Paths
#####################################################################
TRACK_DIR   = Path(__file__).resolve().parent          # agentic_loop/
REPOSITORY_ROOT = TRACK_DIR.parent                         # the repository root
# Folders that hold the engine layers; they are put at the front of sys.path so that `import vsurvey_engine`,
# `import per_box_evidence`, ... find the modules of this repository.
ENGINE_PATHS = (REPOSITORY_ROOT, REPOSITORY_ROOT / "base_engine", REPOSITORY_ROOT / "cfit_engine",
                REPOSITORY_ROOT / "vsurvey", REPOSITORY_ROOT / "perbox_evidence",
                REPOSITORY_ROOT / "stage2_polish", TRACK_DIR)
# Environment variables that set the number of threads of the linear-algebra (BLAS) libraries numpy may link to.
BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
IMPORT_KEY  = "v4_engine"           # placeholder key: the v3 modules read a model key from sys.argv[1] at import

#####################################################################
# Environment, set before any engine module is imported
#####################################################################
assert "PK_NS_DIR" in os.environ and "PK_FROZEN" in os.environ, "set PK_NS_DIR and PK_FROZEN before importing v4_engine"
os.environ.setdefault("PK_NPAR", "4")                       # the four folds in parallel
for thread_variable in BLAS_THREAD_VARIABLES:
    os.environ.setdefault(thread_variable, "1")             # one BLAS thread per process (fork pools deadlock otherwise)
# Insert in reverse so that ENGINE_PATHS[0] (the repository root) ends up first on sys.path.
for path in reversed(ENGINE_PATHS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

#####################################################################
# Engine layers, imported in order (each import patches the layer below)
#####################################################################
import core.common.config as config          # noqa: E402  binds config.NS to PK_NS_DIR
import core.engine.registry as registry      # noqa: E402  binds the freeze file to PK_FROZEN
import core.run.score_forms as score_forms   # noqa: E402  binds its scores folder under config.NS
import stage2_polish                            # noqa: E402

# Replace core.engine.stage2.fit (the fit of the fold prior's suite covariance) by the converged fit. This must happen
# before any fold is fitted: the fold fits call stage2.fit through the module attribute.
stage2_polish.apply()                           # before any fold is fitted

# Importing vsurvey_engine installs the C_fit engine (p_engine_cfit) and wraps score_forms.build_blocks so that every
# suite block carries C_fit = C_fv/h + V_survey. V_survey is replaced by V_bcemu below.
import vsurvey_engine                           # noqa: E402,F401  installs C_fit, then V_survey on top

#####################################################################
# V_bcemu in place of V_survey
#####################################################################
V_BCEMU_FILE       = REPOSITORY_ROOT / "vbcemu" / "out" / "v_bcemu.npz"
V_BCEMU_NAME       = "V_bcemu_flat"             # flat priors on the BCemu emulator domain
IDENTITY_TOLERANCE = 1e-10                      # absolute, on C_fit minus its finite-volume part


def load_v_bcemu():
    '''
    The survey covariance of the loop: V_bcemu_flat, a (16, 16) covariance of the absolute residual Delta S at the
    16 k nodes, read from vbcemu/out/v_bcemu.npz.

    Parameters:
        none

    Returns:
        covariance :: numpy.ndarray -- array of shape (16, 16), covariance of Delta S (dimensionless, since S is a
                                       ratio of power spectra minus one)
    '''
    import numpy as np

    # np.array(...) copies the array out of the npz file, so it stays valid after the file is closed.
    with np.load(V_BCEMU_FILE) as stored:
        covariance = np.array(stored[V_BCEMU_NAME])
    return covariance


V_BCEMU = load_v_bcemu()


def check_against_v_bcemu(block, suite):
    '''
    Assert that the Stage-1 and held-out covariances of one suite are C_fv/h + V_bcemu (replaces vsurvey_engine's
    check_against_shivam, which compares with the reference W matrices that hold V_survey).

    vsurvey_engine's build_blocks calls this once per suite block, after it has written the covariances. Subtracting
    the finite-volume part from each covariance must leave V_BCEMU, to within IDENTITY_TOLERANCE.

    Parameters:
        block :: core.engine.evidence.SuiteBlock -- block after the vsurvey_engine overwrite; its
                                                    internal_covariance is the Stage 1 C_fit,s and its cfv the
                                                    held-out C_fit^(-j)
        suite :: str                             -- its suite, used in the error message

    Returns:
        None :: NoneType -- raises AssertionError if either identity fails
    '''
    import numpy as np

    # Stage 1 (fit to the suite's own boxes): C_fit,s - C_fv,s/h, with h the Hartlap factor.
    stage1_extra   = block.internal_covariance - block.finite_volume_covariance / vsurvey_engine.HARTLAP
    # Held out (fold j): held_out_finite_volume already holds C_fv^(-j)/h, so only the survey term should remain.
    held_out_extra = block.cfv - block.held_out_finite_volume
    assert np.max(np.abs(stage1_extra - V_BCEMU)) < IDENTITY_TOLERANCE, f"{suite}: C_fit,s != C_fv,s/h + V_bcemu"
    assert np.max(np.abs(held_out_extra - V_BCEMU)) < IDENTITY_TOLERANCE, f"{suite}: C_fit^(-j) != C_fv^(-j)/h + V_bcemu"


# vsurvey_engine reads these two module attributes each time its build_blocks runs, so assigning them here makes every
# later block use V_bcemu, checked with check_against_v_bcemu.
vsurvey_engine.SURVEY_COVARIANCE    = V_BCEMU   # read by vsurvey_engine's build_blocks at call time
vsurvey_engine.check_against_shivam = check_against_v_bcemu

#####################################################################
# Per-box evidence modules
#####################################################################
# These modules were written as command-line scripts that read a model key from sys.argv at import. A placeholder key
# is put in sys.argv for the duration of the imports, and the real arguments are restored afterwards.
saved_arguments = sys.argv
sys.argv        = [saved_arguments[0], IMPORT_KEY]       # the v3 modules parse sys.argv[1] (and [2]) at import
import per_box_evidence                         # noqa: E402  (imports restricted_rescore_cfit, model_comparison_cfit)
import flat_prior_map                           # noqa: E402
import heldout_fits_cfit                        # noqa: E402
sys.argv        = saved_arguments

import core.engine.evidence as evidence      # noqa: E402
import core.engine.scoring as scoring        # noqa: E402

# Short names for the engine modules the loop scripts use, taken from per_box_evidence so that they are the same
# module objects (with the same installed patches) everywhere.
comparison           = per_box_evidence.comparison                 # model_comparison_cfit
restricted_rescore   = per_box_evidence.restricted_rescore         # restricted_rescore_cfit
p_engine_cfit        = per_box_evidence.p_engine_cfit
NUMBER_OF_BOXES      = 3726                     # complete held-out boxes over the four suites
VAN_DAALEN_NODES     = comparison.VAN_DAALEN_NODES


def check_engine():
    '''
    Assert that the polished Stage 2 and the V_bcemu covariance are installed and that the engine reads the cache
    named in PK_NS_DIR.

    Scripts call this after import, before they score anything, so that a run never silently uses another engine.

    Parameters:
        none

    Returns:
        None :: NoneType -- raises AssertionError if any layer is missing
    '''
    assert getattr(score_forms.build_blocks, "is_vsurvey", False), "V_survey engine not installed"
    assert vsurvey_engine.SURVEY_COVARIANCE is V_BCEMU, "V_bcemu not installed"
    assert config.NS == Path(os.environ["PK_NS_DIR"]), "engine cache not bound to PK_NS_DIR"
    # stage2_polish.apply() replaced stage2.fit; if it is still the original function, the polish is not active.
    assert stage2_polish.stage2.fit is not stage2_polish.ENGINE_FIT, "polished Stage 2 not installed"


def install_fitted(form, folds, blocks):
    '''
    Hand one fitted form to the per-box modules (their worker tasks read module globals). Call it before a worker
    pool is forked, so the workers inherit the folds.

    A worker forked from this process sees the parent's module globals, so setting FORM, FOLDS and BLOCKS here avoids
    sending the fitted folds to the workers with every task.

    Parameters:
        form   :: core.engine.forms.Form -- the form (equation) being scored
        folds  :: dict                   -- held-out suite -> FoldFit (holds the fold prior mu, Sigma fitted to the
                                            three training suites)
        blocks :: dict                   -- suite -> SuiteBlock (data and covariances of each suite)

    Returns:
        None :: NoneType
    '''
    # Imported here, not at the top: flat_per_box imports this module, so a top-level import would be circular.
    import flat_per_box
    import box_predictions

    for module in (per_box_evidence, flat_per_box, box_predictions):
        module.FORM   = form
        module.FOLDS  = folds
        module.BLOCKS = blocks


def fit_form(form):
    '''
    The blocks and the four leave-one-suite-out folds of one form (Stage 1 and the polished Stage 2).

    Parameters:
        form :: core.engine.forms.Form -- the form

    Returns:
        blocks :: dict -- suite -> SuiteBlock (V_bcemu covariances attached)
        folds  :: dict -- held-out suite -> FoldFit
    '''
    # build_blocks returns (blocks, number of boxes scored, number excluded); only the blocks are needed here.
    blocks, _, _ = score_forms.build_blocks(form, config.REDSHIFTS)
    folds        = scoring.cross_suite_folds(form, blocks, config.REDSHIFTS)
    return blocks, folds


def complete_box_rows(block):
    '''
    Rows of the complete boxes of one suite block, in block order. A box is complete when every k bin is valid
    (cfit_engine/p_engine_cfit.complete_boxes); only complete boxes enter the per-box evidence.

    Parameters:
        block :: core.engine.evidence.SuiteBlock -- one suite

    Returns:
        rows :: numpy.ndarray -- 1d array of int, row indices into the block's box axis
    '''
    import numpy as np

    return np.where(p_engine_cfit.complete_boxes(block))[0]


def available_cores():
    '''
    Cores this process may use: os.sched_getaffinity where it exists (on some clusters nproc reports 1 because the
    environment sets OMP_NUM_THREADS=1), else os.cpu_count.

    Parameters:
        none

    Returns:
        number_of_cores :: int -- number of CPU cores available to this process (at least 1)
    '''
    # sched_getaffinity (Linux only) counts the cores this process is allowed to run on.
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def restrict_per_box_steps_to_first_boxes(boxes_per_suite):
    '''
    Reduced test runs only (V4_TEST_BOXES_PER_SUITE in evaluate_v4.py and analysis/analyse_form.py): make every later
    step that loops over complete boxes score only the first boxes_per_suite complete boxes of each suite.

    The per-box modules, the held-out evidence and the predictions find the complete boxes of a suite by calling
    p_engine_cfit.complete_boxes at run time. Replacing that module attribute in memory (the way this module installs
    the engine) therefore restricts every later step to the same boxes. Call it after the folds are fitted (the fold
    fits use every box) and before a worker pool forks, so that the workers inherit it. Scores of such a run are sums
    over the restricted boxes and cannot be compared with full ones.

    Parameters:
        boxes_per_suite :: int -- complete boxes kept per suite (the first ones, in block order)

    Returns:
        None :: NoneType -- p_engine_cfit.complete_boxes is replaced
    '''
    # Imported here, as in the functions above: numpy is first imported by the engine layers, after the BLAS thread
    # variables are set.
    import numpy as np

    all_complete_boxes = p_engine_cfit.complete_boxes          # the engine's function, kept to call it below

    def first_complete_boxes(block):
        '''
        The engine's complete-box mask of one block, with only its first boxes_per_suite complete boxes kept.

        Parameters:
            block :: core.engine.evidence.SuiteBlock -- boxes of one suite (or a single box)

        Returns:
            kept :: numpy.ndarray -- 1d boolean array of shape (n_boxes,)
        '''
        complete      = all_complete_boxes(block)
        complete_rows = np.where(complete)[0]
        kept          = np.zeros_like(complete)
        kept[complete_rows[:boxes_per_suite]] = True
        return kept

    p_engine_cfit.complete_boxes = first_complete_boxes
