"""The v4 engine (agentic_loop/v4_engine.py's install sequence) with the multistart per-box MAP, for
regenerate_inputs.py.

  sys.path         map_engine/ first (the multistart versions of p_engine_cfit.py and flat_prior_map.py, and
                   multistart_map.py), then the repository folders that v4_engine.ENGINE_PATHS names
  vsurvey_engine   loaded from vsurvey/vsurvey_engine.py with its weight file read from
                   shear_response/shear_response_covariance/fold_matrices.npz; its survey covariance is then replaced
                   by V_bcemu_flat (vbcemu/out/v_bcemu.npz), as in v4_engine
  caches           PK_NS_DIR and PK_FROZEN default to <PK_LOCAL_CACHE, else <repository>/cache/multistart>/{ns, frozen.jsonl}
                   (cache/ is git-ignored; set PK_LOCAL_CACHE to put the engine cache elsewhere)

Import it before any engine module. It checks what v4_engine.check_engine checks.

Where it sits in the pipeline
-----------------------------
regenerate_inputs.py imports this module (as `engine`) and then calls fit_form() and complete_box_rows() and the
modules exposed here as attributes (comparison, p_engine_cfit, flat_prior_map, config, evidence, scoring). The
engine it installs is the one the paper's scores use:

  Stage 1, training suite s:        C_fit,s     = C_fv,s / h + V_bcemu
  held out, fold j, every box b:    C_fit^(-j)  = C_fv^(-j) / h + V_bcemu
  Stage 2:                          the converged fit of stage2_polish/stage2_polish.py

with h the Hartlap factor and V_bcemu the LSST Y10 cosmic-shear covariance of S restricted to the BCemu family
(the C_survey term of the README's C_fit = C_fv/h + C_survey). The only difference from agentic_loop/v4_engine.py is
that the per-box MAP modules come from map_engine/ (global multistart search instead of one Nelder-Mead).

Importing has side effects only (environment variables, sys.path, in-memory replacement of engine functions); it
writes no files except the engine caches under PK_NS_DIR.
"""
import os
import sys
import types
from pathlib import Path

#####################################################################
# Paths, caches and thread settings (set before numpy is imported)
#####################################################################
REPO           = Path(__file__).resolve().parents[2]                    # the repository root
MAP_ENGINE_DIR = Path(__file__).resolve().parent / "map_engine"   # the multistart engine modules
DEFAULT_CACHE_ROOT = REPO / "cache" / "multistart"                     # git-ignored scratch folder of the engine
CACHE_ROOT = Path(os.environ.get("PK_LOCAL_CACHE", str(DEFAULT_CACHE_ROOT)))   # engine cache (PK_LOCAL_CACHE overrides)
os.environ.setdefault("PK_NS_DIR", str(CACHE_ROOT / "ns"))               # engine namespace (read by core.common.config)
os.environ.setdefault("PK_FROZEN", str(CACHE_ROOT / "frozen.jsonl"))     # freeze file (read by core.engine.registry)
os.environ.setdefault("PK_NPAR", "4")                                    # the four folds in parallel
# one BLAS thread per process: the scripts fork worker pools, and multithreaded BLAS in forked workers can deadlock
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")
WEIGHT_FILE  = REPO / "shear_response" / "shear_response_covariance" / "fold_matrices.npz"   # vsurvey_engine's input
V_BCEMU_FILE = REPO / "vbcemu" / "out" / "v_bcemu.npz"                  # written by vbcemu/build_v_bcemu.py
V_BCEMU_NAME = "V_bcemu_flat"                                            # flat priors on the BCemu emulator domain


# Put the engine folders at the front of sys.path, in this order of precedence (the list is inserted reversed, so the
# first entry ends up first). map_engine/ comes first, so `import p_engine_cfit` and `import flat_prior_map` anywhere
# in the engine (including inside vsurvey_engine) load the multistart versions, not those of cfit_engine/ or
# agentic_loop/. An entry already on sys.path is moved to the front.
for path in reversed([MAP_ENGINE_DIR, REPO, REPO / "base_engine", REPO / "cfit_engine", REPO / "vsurvey",
                      REPO / "perbox_evidence", REPO / "stage2_polish", REPO / "agentic_loop"]):
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(0, str(path))

import numpy as np                              # noqa: E402
import core.common.config as config          # noqa: E402  binds config.NS to PK_NS_DIR at import
import core.engine.registry as registry      # noqa: E402,F401  imported for its side effect: binds the freeze file
import core.run.score_forms as score_forms   # noqa: E402
import stage2_polish                            # noqa: E402

# the converged Stage-2 fit must be installed before any fold is fitted
stage2_polish.apply()

#####################################################################
# Load vsurvey_engine with an explicit weight-file path
#####################################################################
# vsurvey_engine.py builds the path of its weight file from its own folder. Here its source is executed with that one
# expression replaced by the absolute path WEIGHT_FILE (the same file in this repository); the assert stops the run
# if the expected line is no longer in the source. Registering the module in sys.modules before executing it makes
# the later `import vsurvey_engine` return this copy. Executing it imports p_engine_cfit (the map_engine/ version,
# which installs the C_fit engine) and then wraps score_forms.build_blocks with the survey-covariance term.
if "vsurvey_engine" not in sys.modules:
    source = (REPO / "vsurvey" / "vsurvey_engine.py").read_text()
    old    = ('(REPOSITORY_ROOT / "shear_response" / "shear_response_covariance"\n'
              '                      / "fold_matrices.npz")')
    assert source.count(old) == 1, "vsurvey_engine weight-file line changed"
    module = types.ModuleType("vsurvey_engine")
    module.__file__ = str(REPO / "vsurvey" / "vsurvey_engine.py")
    sys.modules["vsurvey_engine"] = module
    exec(compile(source.replace(old, f'Path("{WEIGHT_FILE}")'), module.__file__, "exec"), module.__dict__)
import vsurvey_engine                           # noqa: E402

# V_bcemu_flat: (16, 16) covariance of the absolute residual Delta S at the 16 k nodes
with np.load(V_BCEMU_FILE) as stored:
    V_BCEMU = np.array(stored[V_BCEMU_NAME])


def check_against_v_bcemu(block, suite):
    '''
    v4_engine.check_against_v_bcemu: C_fit minus its finite-volume part is V_bcemu, in Stage 1 and held out.

    Installed in place of vsurvey_engine.check_against_shivam, which vsurvey_engine's build_blocks calls on every
    suite block after it has set the covariances.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         block after the vsurvey_engine overwrite (internal_covariance = C_fit,s,
                         cfv = C_fit^(-j), finite_volume_covariance = C_fv,s, held_out_finite_volume = C_fv^(-j) / h)

    suite           ::   str
                         its suite (unused; kept for the signature of the function it replaces)


    Returns
    -------
    None            :   raises AssertionError if either difference departs from V_bcemu by 1e-10 or more
    '''
    # Stage 1: C_fit,s - C_fv,s / h; held out: C_fit^(-j) - C_fv^(-j) / h (held_out_finite_volume already has the 1/h)
    stage1_extra   = block.internal_covariance - block.finite_volume_covariance / vsurvey_engine.HARTLAP
    held_out_extra = block.cfv - block.held_out_finite_volume
    assert np.max(np.abs(stage1_extra - V_BCEMU)) < 1e-10
    assert np.max(np.abs(held_out_extra - V_BCEMU)) < 1e-10


# swap the shear-response V_survey for V_bcemu: vsurvey_engine's build_blocks reads both names at call time
vsurvey_engine.SURVEY_COVARIANCE    = V_BCEMU
vsurvey_engine.check_against_shivam = check_against_v_bcemu

#####################################################################
# The per-box modules
#####################################################################
_arguments = sys.argv
sys.argv   = [_arguments[0], "v4_engine"]           # the v3 modules read a model key from sys.argv[1] at import
import model_comparison_cfit as comparison      # noqa: E402
import p_engine_cfit                            # noqa: E402
sys.argv   = _arguments                         # restore the caller's command line
import flat_prior_map                           # noqa: E402
import core.engine.evidence as evidence      # noqa: E402
import core.engine.scoring as scoring        # noqa: E402

# the checks of v4_engine.check_engine: survey-covariance wrapper installed, V_bcemu installed as the survey
# covariance, polished Stage 2 installed, engine cache bound to PK_NS_DIR
assert getattr(score_forms.build_blocks, "is_vsurvey", False), "V_survey engine not installed"
assert vsurvey_engine.SURVEY_COVARIANCE is V_BCEMU, "V_bcemu not installed"
assert stage2_polish.stage2.fit is not stage2_polish.ENGINE_FIT, "polished Stage 2 not installed"
assert config.NS == Path(os.environ["PK_NS_DIR"]), "engine cache not bound to PK_NS_DIR"


def fit_form(form):
    '''
    v4_engine.fit_form: the suite blocks and the four leave-one-suite-out folds of one form.

    Parameters
    ----------

    form            ::   core.engine.forms.Form
                         the form to fit


    Returns
    -------
    blocks          :   dict
                         suite -> core.engine.evidence.SuiteBlock, the boxes of each suite with their covariances

    folds           :   dict
                         held-out suite -> core.engine.evidence.FoldFit, the fold prior N(mu, Sigma) fitted to the
                         three training suites
    '''
    # build_blocks also returns the numbers of scored and excluded boxes, which are not needed here
    blocks, _, _ = score_forms.build_blocks(form, config.REDSHIFTS)
    return blocks, scoring.cross_suite_folds(form, blocks, config.REDSHIFTS)


def complete_box_rows(block):
    '''
    v4_engine.complete_box_rows: rows of the complete boxes of one suite block, in block order.

    Parameters
    ----------

    block           ::   core.engine.evidence.SuiteBlock
                         boxes of one suite


    Returns
    -------
    rows            :   numpy.ndarray
                         1d integer array, the block rows whose 16 k bins are all valid
    '''
    return np.where(p_engine_cfit.complete_boxes(block))[0]
