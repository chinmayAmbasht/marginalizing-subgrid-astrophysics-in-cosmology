"""
Raw CAMELS power-spectrum loader: finds the boxes of a suite, resolves snapshot labels and reads Pk files.

The raw data have four known hazards, each handled here:
1. the directory layout differs between suites (C.SUITE_DIRS; SIMBA and Swift-EAGLE sit one level deeper);
2. the redshift label in a file name (Pk_m_z=<label>.txt) differs slightly between directories, so a requested
   redshift is matched to the nearest label within C.Z_LABEL_MATCH_TOL, and the match is asserted to be unambiguous;
3. the z = 127 initial-conditions output is excluded (C.Z_EXCLUDE);
4. Swift-EAGLE's native k grid is offset by ~4.8e-10 (relative) from the other suites: the offset is asserted to be
   below C.K_GRID_NORMALIZE_TOL and the common reference grid is then used.

Raw file format: Pk_m_z=<label>.txt, a text table of C.N_K_RAW = 443 rows and 2 columns, k [h/Mpc] and the total-matter
P(k) [(Mpc/h)^3].

Used by: core/data/build_suppression.py (reads raw files) and core/data/suppression_io.py (`kgrid_columns`).
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..common import config as C
from ..common.provenance import log_read

# Raw spectrum file name; group 1 is the redshift label, e.g. "Pk_m_z=0.00.txt" -> "0.00"
_PK_RE = re.compile(r"^Pk_m_z=(\d+\.\d+)\.txt$")

# Where the raw power spectra come from, quoted in the message of require_raw_data
CAMELS_DOCUMENTATION_URL = "https://camels.readthedocs.io"


def raw_power_spectrum_folders() -> dict[str, str]:
    """
    The raw power-spectrum folders that the build scripts read, with a one-line description of each.

    Returns
    -------
    folders     ::  dict[str, str]
                    path relative to DATA_ROOT -> what it must contain, one entry per hydro and DM directory of
                    each suite in C.SUITE_DIRS (8 entries), e.g.
                    "SIMBA_DM/L25n256" -> "SIMBA gravity-only boxes: LH/LH_<n>/ and CV/CV_<n>/ with Pk_m_z=<z>.txt"
    """
    folders = {}
    for suite in C.SUITES:
        hydro_dir, dm_dir = C.SUITE_DIRS[suite]
        folders[hydro_dir] = f"{suite} hydrodynamical boxes: LH/LH_<n>/ and CV/CV_<n>/ with Pk_m_z=<z>.txt"
        folders[dm_dir]    = f"{suite} gravity-only boxes: LH/LH_<n>/ and CV/CV_<n>/ with Pk_m_z=<z>.txt"
    return folders


def require_raw_data(needed_folders: dict[str, str]) -> None:
    """
    Stop the calling script with a clear message if the raw CAMELS folder, or a folder in it that the script reads,
    is missing.

    The raw data are not part of the repository: only the scripts that rebuild artifacts/data/ (and
    pspace/data/pk_z000_16bins.h5) need them. Their location is C.DATA_ROOT, set by the environment variable
    CAMELS_RAW_DATA (default: the folder camels_raw_data next to the repository).

    Parameters
    ----------
    needed_folders  ::  dict[str, str]
                        path relative to C.DATA_ROOT -> what it must contain (printed for each missing folder)

    Returns
    -------
    None (raises SystemExit when something is missing)
    """
    missing_lines = []
    for relative_path, description in needed_folders.items():
        if not (C.DATA_ROOT / relative_path).is_dir():
            missing_lines.append(f"  {relative_path}/    {description}")
    if not missing_lines:
        return

    message_lines = [
        f"The raw CAMELS data are not in {C.DATA_ROOT}.",
        "This script builds the processed data (artifacts/data/ and pspace/data/), which this repository does not",
        "include. It reads these folders, which are missing:",
        *missing_lines,
        "The matter power spectra Pk_m_z=<z>.txt of the hydrodynamical and gravity-only LH and CV boxes come from the",
        f"CAMELS public data release ({CAMELS_DOCUMENTATION_URL}); arrange them in the layout above. The folders",
        "Profiles/ and f_b_z/ hold halo baryon fractions measured from the CAMELS halo catalogs; they are available from",
        "the authors on request (see the README, section \"CAMELS data\").",
        "Put the folder at <parent of the repository>/camels_raw_data, or set CAMELS_RAW_DATA to its location.",
    ]
    raise SystemExit("\n".join(message_lines))


def suite_dir(suite: str, kind: str) -> Path:
    """
    Return the raw-data directory of a suite's hydro or gravity-only runs.

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES, e.g. "SIMBA"

    kind        ::  str
                    "hydro" for the hydrodynamical runs; any other value (in practice "dm") for the DM-only runs

    Returns
    -------
    path        ::  pathlib.Path
                    DATA_ROOT/<suite directory>, e.g. DATA_ROOT/SIMBA_DM/L25n256
    """
    hydro, dm = C.SUITE_DIRS[suite]
    return C.DATA_ROOT / (hydro if kind == "hydro" else dm)


def list_boxes(suite: str, set_name: str) -> list[str]:
    """
    Box ids present in BOTH hydro and DM trees, ordered by integer index.

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES

    set_name    ::  str
                    simulation set, "LH" or "CV"

    Returns
    -------
    boxes       ::  list[str]
                    box directory names, e.g. ["LH_0", "LH_1", ...], sorted by the integer after "_"
                    (so "LH_10" follows "LH_9", not "LH_1")
    """
    def ids(kind):
        """
        Names of the box directories <set_name>_<n> of one run type.

        Parameters
        ----------
        kind        ::  str
                        "hydro" or "dm"

        Returns
        -------
        names       ::  set[str]
                        directory names such as "LH_0"
        """
        d = suite_dir(suite, kind) / set_name
        return {p.name for p in d.iterdir() if p.is_dir() and p.name.startswith(set_name + "_")}
    h, d = ids("hydro"), ids("dm")
    # every hydro box needs its DM twin (same initial conditions) to form P_hydro/P_dm
    assert h == d, f"{suite}/{set_name}: hydro/DM box sets differ ({len(h ^ d)} mismatched)"
    return sorted(h, key=lambda s: int(s.split("_")[1]))


@lru_cache(maxsize=None)
def available_labels(suite: str, kind: str, set_name: str = "LH", box: str | None = None) -> tuple[str, ...]:
    """
    List the redshift labels of the Pk files present in one box directory (cached).

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES

    kind        ::  str
                    "hydro" or "dm"

    set_name    ::  str
                    simulation set, "LH" or "CV"

    box         ::  str or None
                    box directory name; None means the set's first box, <set_name>_0

    Returns
    -------
    labels      ::  tuple[str, ...]
                    labels as written in the file names (e.g. "0.00", "0.47"), sorted by value, without z = 127
    """
    d = suite_dir(suite, kind) / set_name / (box or f"{set_name}_0")
    labs = []
    for p in d.iterdir():
        m = _PK_RE.match(p.name)
        if m and float(m.group(1)) not in C.Z_EXCLUDE:
            labs.append(m.group(1))
    return tuple(sorted(labs, key=float))


def match_label(anchor: float, labels: tuple[str, ...]) -> str:
    """
    Nearest label to the anchor, asserted within Z_LABEL_MATCH_TOL and strictly nearer than
    the runner-up (no tie). Dense ladders (Astrid_DM, Swift) carry e.g. 0.02 next to 0.00, so a
    'one label in the window' rule is wrong; nearest-unambiguous is the registered rule. Never string-match.

    Parameters
    ----------
    anchor      ::  float
                    requested redshift, e.g. 0.0

    labels      ::  tuple[str, ...]
                    candidate labels from `available_labels`

    Returns
    -------
    label       ::  str
                    the label nearest to the anchor
    """
    # (distance to the anchor, label), nearest first
    d = sorted((abs(float(l) - anchor), l) for l in labels)
    # the small additions (1e-12, 1e-9) absorb floating-point rounding in the distances
    assert d and d[0][0] <= C.Z_LABEL_MATCH_TOL + 1e-12, f"anchor {anchor}: nearest {d[:1]} outside tol"
    assert len(d) == 1 or d[1][0] > d[0][0] + 1e-9, f"anchor {anchor}: tie between {d[0][1]} and {d[1][1]}"
    return d[0][1]


def label_map(redshifts=C.REDSHIFTS, set_name: str = "LH") -> dict:
    """
    anchor -> {suite: {hydro: label, dm: label}} plus median of matched labels.

    Labels are taken from the first box of each suite's set; the result is stored in the provenance of the
    suppression files so a reader can see which snapshot stands for each requested redshift.

    Parameters
    ----------
    redshifts   ::  sequence of float
                    requested redshifts (anchors)

    set_name    ::  str
                    simulation set whose first box is inspected, "LH" by default

    Returns
    -------
    out         ::  dict
                    {"0.00": {"labels": {suite: {"hydro": label, "dm": label}}, "median_label": float,
                    "worst_offset": float (largest |label - anchor| over suites and run types)}, ...}
    """
    out = {}
    for z in redshifts:
        row, vals = {}, []
        for s in C.SUITES:
            lh = match_label(z, available_labels(s, "hydro", set_name))
            ld = match_label(z, available_labels(s, "dm", set_name))
            row[s] = {"hydro": lh, "dm": ld}
            vals += [float(lh), float(ld)]
        out[f"{z:.2f}"] = {"labels": row, "median_label": float(np.median(vals)),
                           "worst_offset": float(max(abs(v - z) for v in vals))}
    return out


def read_pk(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read one raw power-spectrum file (and record the read in the provenance registry).

    Parameters
    ----------
    path        ::  pathlib.Path
                    a Pk_m_z=<label>.txt file

    Returns
    -------
    k           ::  numpy.ndarray
                    1d array of 443 wavenumbers, h/Mpc

    P           ::  numpy.ndarray
                    1d array of 443 total-matter power values, (Mpc/h)^3
    """
    a = np.loadtxt(log_read(path), dtype=np.float64)
    assert a.shape == (C.N_K_RAW, 2), f"{path}: shape {a.shape}"
    return a[:, 0], a[:, 1]


def pk_path(suite: str, kind: str, set_name: str, box: str, label: str) -> Path:
    """
    Build the path of one raw power-spectrum file.

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES

    kind        ::  str
                    "hydro" or "dm"

    set_name    ::  str
                    "LH" or "CV"

    box         ::  str
                    box directory name, e.g. "LH_0"

    label       ::  str
                    redshift label of the file, e.g. "0.00"

    Returns
    -------
    path        ::  pathlib.Path
                    DATA_ROOT/<suite dir>/<set>/<box>/Pk_m_z=<label>.txt
    """
    return suite_dir(suite, kind) / set_name / box / f"Pk_m_z={label}.txt"


def box_label(suite: str, kind: str, set_name: str, box: str, anchor: float) -> str:
    """
    Per-box label resolution (asserted), so a box with an unusual ladder cannot silently mis-pair.

    Parameters
    ----------
    suite       ::  str
                    one of C.SUITES

    kind        ::  str
                    "hydro" or "dm"

    set_name    ::  str
                    "LH" or "CV"

    box         ::  str
                    box directory name

    anchor      ::  float
                    requested redshift

    Returns
    -------
    label       ::  str
                    the label of this box's file nearest to the anchor
    """
    return match_label(anchor, available_labels(suite, kind, set_name, box))


def common_k(k_native: np.ndarray, k_ref: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Assert float-level agreement with the reference grid and adopt it. Returns (k_ref, max rel offset).

    Parameters
    ----------
    k_native    ::  numpy.ndarray
                    1d native k grid of a suite, h/Mpc

    k_ref       ::  numpy.ndarray
                    1d reference k grid (same length), h/Mpc

    Returns
    -------
    k_ref       ::  numpy.ndarray
                    the reference grid, unchanged

    rel         ::  float
                    max |k_native / k_ref - 1| over the bins
    """
    rel = float(np.max(np.abs(k_native / k_ref - 1.0)))
    assert rel < C.K_GRID_NORMALIZE_TOL, f"k-grid offset {rel:.3e} exceeds {C.K_GRID_NORMALIZE_TOL}"
    return k_ref, rel


def kgrid_columns(k: np.ndarray) -> np.ndarray:
    """
    Indices of the registered (k-cut) K_GRID points by EXACT float64 match (never rounding).

    Parameters
    ----------
    k           ::  numpy.ndarray
                    1d full native k grid of a suppression file (443 values), h/Mpc

    Returns
    -------
    idx         ::  numpy.ndarray
                    1d integer array of length C.N_K: the column of `k` that holds each C.K_GRID value
    """
    # -1 marks a registered k value that is missing from the file; the assertion below rejects that case
    idx = [int(np.flatnonzero(k == kk)[0]) if np.any(k == kk) else -1 for kk in C.K_GRID]
    assert all(i >= 0 for i in idx), f"exact k match {sum(i >= 0 for i in idx)}/{len(idx)}"
    assert len(idx) == C.N_K, "k columns do not match the (cut) registered grid"
    return np.array(idx)
