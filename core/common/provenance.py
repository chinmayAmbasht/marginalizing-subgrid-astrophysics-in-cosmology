"""
Provenance records: which input files a run read, which code state produced a number, and where it ran.

Every reader of raw or processed data in core/ passes its path through `log_read`, so a run can list (and check) the
files it read. `provenance` builds the dictionary that the data builders (core/data/build_suppression.py,
core/data/observables*.py) store as the `_provenance` attribute of their HDF5 files, and that core/run/score_forms.py
stores in every score record. `dumps` turns it into JSON text.

Inputs:  none (reads git state of the repository and the environment)
Outputs: none (returns dictionaries and strings)
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import config as C

# Absolute paths of every file read through log_read in this process (a module-level registry)
_READS: set[str] = set()


def log_read(path) -> Path:
    """
    Record an input path in the read registry and return it resolved; every reader in core/ goes through this.

    Parameters
    ----------
    path        ::  str or pathlib.Path
                    file about to be read

    Returns
    -------
    p           ::  pathlib.Path
                    the same path, made absolute
    """
    p = Path(path).resolve()
    _READS.add(str(p))
    return p


def reads() -> list[str]:
    """
    List the files read so far in this process.

    Returns
    -------
    paths       ::  list[str]
                    sorted absolute paths recorded by log_read
    """
    return sorted(_READS)


def out_of_scope_reads() -> list[str]:
    """
    List the recorded reads that lie outside both the repository and the raw-data folder DATA_ROOT.

    The data builders assert that this list is empty, so no processed file can depend on an undeclared input.

    Returns
    -------
    paths       ::  list[str]
                    recorded paths that are under neither C.REPOSITORY_ROOT (repository root) nor C.DATA_ROOT
    """
    roots = (str(C.REPOSITORY_ROOT.resolve()), str(C.DATA_ROOT.resolve()))
    # a path is in scope if it equals a root or lies below it ("root/..."); the "/" stops "root2" matching "root"
    return [p for p in _READS if not any(p == r or p.startswith(r + "/") for r in roots)]


def git_state() -> dict:
    """
    Describe the code state: the git commit of the repository and whether core/ has uncommitted changes.

    When the code runs from a copy without a .git folder, the commit is read from a PACKAGE_COMMIT file at the
    repository root instead (written when such a copy is packaged).

    Returns
    -------
    state       ::  dict
                    {"commit": str or None, "dirty": bool} and, for a packaged copy, "source": "PACKAGE_COMMIT"
    """
    def run(*a):
        """
        Run a git command in the repository root and return its output, or "" if git cannot be started.

        Parameters
        ----------
        a           ::  str
                        git arguments, e.g. "rev-parse", "HEAD"

        Returns
        -------
        output      ::  str
                        the command's standard output, stripped
        """
        try:
            return subprocess.run(["git", *a], cwd=C.REPOSITORY_ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    commit = run("rev-parse", "HEAD") or None
    if commit is None and (C.REPOSITORY_ROOT / "PACKAGE_COMMIT").exists():
        # packaged copy without .git: the commit the package was built from is recorded in PACKAGE_COMMIT instead
        return {"commit": (C.REPOSITORY_ROOT / "PACKAGE_COMMIT").read_text().strip(), "dirty": False, "source": "PACKAGE_COMMIT"}
    # "dirty" = any uncommitted change under core/, the engine that produces the numbers
    return {"commit": commit, "dirty": bool(run("status", "--porcelain", "--", "core"))}


def execution_site() -> dict:
    """
    Describe where a number was computed (local machine or cluster node) and with how many parallel workers.

    Returns
    -------
    site        ::  dict
                    host name, cluster system and SLURM job id (None when not set), PK_NPAR worker count (see
                    core/engine/par.py), platform, and the Python, NumPy and SciPy versions
    """
    import os, platform, socket
    import numpy, scipy
    return {"host": socket.gethostname(), "cluster": os.environ.get("SLURM_CLUSTER_NAME"),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "pk_npar": os.environ.get("PK_NPAR", "1"),
            "platform": platform.platform(), "python": platform.python_version(),
            "numpy": numpy.__version__, "scipy": scipy.__version__}


def provenance(protocol: str, redshifts=None, **extra) -> dict:
    """
    Build the provenance record stored with every processed data file and every score.

    The record repeats the registered analysis choices (k bins, redshifts, suites, f_b mask, covariance and prior
    conventions) so that a stored number can be traced to the settings that produced it.

    Parameters
    ----------
    protocol    ::  str
                    what produced the output, e.g. "data_build", "observables", "cross_suite_logZ"

    redshifts   ::  sequence of float or None
                    redshifts the output covers; None means the registered C.REDSHIFTS

    extra       ::  keyword arguments
                    further entries specific to the output, added to (and overriding) the standard ones

    Returns
    -------
    d           ::  dict
                    the provenance record (JSON-serializable with `dumps`)
    """
    z = list(C.REDSHIFTS if redshifts is None else redshifts)
    d = {
        "n_k": C.N_K,
        "n_z": len(z),
        "redshifts": z,
        "anchor_design": C.ANCHOR_DESIGN,
        "suites": list(C.SUITES),
        "protocol": protocol,
        "code_state": git_state(),
        "written_at": datetime.now(timezone.utc).isoformat(),
        "hartlap_applied": C.HARTLAP_APPLIED,
        "fb_mask": [C.FB_MASS_MIN, C.FB_MASS_MAX],          # M200c window of f_b, Msun/h
        "fb_convention": C.FB_CONVENTION,
        "sigma_suite_prior": C.SIGMA_SUITE_REG,
        "sigma_suite_3suite_recovery_synthetic": C.SIGMA_SUITE_3SUITE_RECOVERY,
        "nl_grid_nodes": C.NL_GRID_NODES,
        "execution_site": execution_site(),
    }
    d.update(extra)
    return d


def dumps(d: dict) -> str:
    """
    Serialize a provenance record to JSON text (sorted keys; non-JSON values such as paths become strings).

    Parameters
    ----------
    d           ::  dict
                    record from `provenance`

    Returns
    -------
    text        ::  str
                    indented JSON
    """
    return json.dumps(d, indent=1, sort_keys=True, default=str)
