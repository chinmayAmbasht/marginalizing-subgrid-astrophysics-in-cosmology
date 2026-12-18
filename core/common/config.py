"""
Registered constants of the scoring engine: the single place every other module imports its settings from.

What this file fixes
--------------------
- where the raw CAMELS data and the processed data live (paths);
- the four hydrodynamical suites and the two scored simulation sets (LH and CV);
- the k grid on which the suppression S(k) = P_hydro/P_DMO - 1 is fitted (16 native CAMELS bins with k <= 10 h/Mpc);
- the redshift (z = 0 only in this analysis);
- the halo mass window and convention of the baryon-fraction observable f_b;
- the priors, shrinkage and grid sizes used by the Stage 1 fits, the Stage 2 fold prior and the evidence;
- the thresholds of the physical checks (Gate 0) and of the chi^2 screen.

The values were fixed before any equation was scored and must not change between scores that are compared.

Environment variables (all optional; unset means the registered analysis)
-------------------------------------------------------------------------
CAMELS_RAW_DATA=<dir>  folder of the raw CAMELS data (default: camels_raw_data next to the repository); read by
                   ./reproduce.sh build, which writes artifacts/data/ with core/data/build_*.py and core/data/observables*.py
PK_SIGMA_K=paper   use the published sigma_k reporting weights instead of the inflated ones
PK_KMIN=<k>        keep only the k bins with k > <k> h/Mpc (a low-k cut, for diagnostics)
PK_KGRID=k20       append 5 native bins up to 19.98 h/Mpc (an extended grid, for diagnostics)
PK_NS_DIR=<dir>    write registry, scores and logs to <dir> instead of artifacts/<ANALYSIS>/

Inputs:  artifacts/sigma_k_inflated.json (if present)
Outputs: none (constants only)
"""
import os
from pathlib import Path

####################################################################################################
# Paths
####################################################################################################
# REPOSITORY_ROOT is the repository root: this file is <root>/core/common/config.py, so parents[2] is <root>.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# Folder with the raw CAMELS power spectra and halo profiles (read-only): $CAMELS_RAW_DATA, or by default the folder
# camels_raw_data next to the repository. Only the scripts that rebuild artifacts/data/ (core/data/build_*.py and
# core/data/observables*.py) and pspace/data/ (pspace/pk_data.py) read it; they stop with a message if it is missing.
DATA_ROOT = Path(os.environ.get("CAMELS_RAW_DATA", REPOSITORY_ROOT.parent / "camels_raw_data")).resolve()   # the ONE external path, read-only
ARTIFACTS = REPOSITORY_ROOT / "artifacts"
DATA_OUT = ARTIFACTS / "data"          # processed HDF5 data: S(k) per box and halo observables per box
LOGS = ARTIFACTS / "logs"              # replaced below by the analysis namespace, NS / "logs"
PYTHON = "<home>/miniforge3/bin/python"   # placeholder interpreter path; no script in this release reads it

####################################################################################################
# Suites and simulation sets
####################################################################################################
# The four CAMELS hydrodynamical suites. Each leave-one-suite-out (LOSO) fold holds out one of them.
SUITES = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
# LH = Latin-hypercube boxes (cosmology and feedback parameters varied): the boxes that are fitted and scored.
# CV = "cosmic variance" boxes (fiducial parameters, different initial seeds): they give the finite-volume
# covariance C_fv.
SCORED_SETS = ["LH", "CV"]          # 1P is diagnostic only and never scored; CROCODILE not part of project
SEED = 42                           # random seed of the Gate 0 probes and of the same-suite splits

# Hydro and gravity-only (DMO) directories of each suite, relative to DATA_ROOT. The layout is not uniform across
# suites: SIMBA and Swift-EAGLE keep their boxes one level deeper, in L25n256/.
SUITE_DIRS = {
    "IllustrisTNG": ("IllustrisTNG", "IllustrisTNG_DM"),
    "Astrid": ("Astrid", "Astrid_DM"),
    "SIMBA": ("SIMBA/L25n256", "SIMBA_DM/L25n256"),
    "Swift-EAGLE": ("Swift-EAGLE/L25n256", "Swift-EAGLE_DM/L25n256"),
}
PROFILE_DIR = "Profiles"            # Profiles/<Suite>/<Set>/<box>/profiles_z000_snap090.hdf5
PROFILE_FILE = "profiles_z000_snap090.hdf5"   # halo catalogue with per-halo M200c and f_baryon_200c at z = 0

####################################################################################################
# k grid
####################################################################################################
# 16 native CAMELS bins with k <= 10 h/Mpc: the 13 bins with k <= 10 of the earlier workshop paper, plus 3 bins at
# the log-midpoints of its widest gaps (1.619, 3.388, 8.668 h/Mpc). The values are the exact raw k values of the
# z = 0 spectra; the loaders select columns by exact float match and never interpolate.
KMAX = 10.0                         # h/Mpc, largest k of the fitted grid
N_K = 16                            # number of k bins of the fitted grid
K_GRID = [0.3559856489878782, 0.6031648866026231, 0.8579160745827348, 1.1134643105957107, 1.3740399143213644,
          1.6191547045702983, 1.8706866734302718, 2.378144976376236, 2.8786531626794947, 3.3881595783338163,
          3.8883159107320853, 4.894678666149941, 6.151460297009074, 7.65922714936463, 8.667638839289207,
          9.923426157758477]        # h/Mpc
assert len(K_GRID) == N_K == 16 and max(K_GRID) <= KMAX
K_NYQUIST = 32.169908772759484      # h/Mpc, Nyquist wavenumber of a 256^3 mesh in a 25 Mpc/h box (pi * 256 / 25)
K_GRID_NORMALIZE_TOL = 1e-8         # Swift-EAGLE's native k grid is offset by ~4.8e-10 (relative) from the others
N_K_RAW = 443                       # rows in every raw Pk_m_z=<Z>.txt file (columns: k [h/Mpc], P(k))

# sigma_k: per-bin weights of the benchmark loss L = sum_k ((S_pred - S_true) / sigma_k)^2 (scoring.L_metric).
# REPORTING ONLY, never part of the likelihood. SIGMA_K_PAPER are the published values; at the 3 added bins
# (1.619, 3.388, 8.668 h/Mpc) they are interpolated in log-log between the neighbouring published values.
SIGMA_K_PAPER = [0.004924, 0.010072, 0.016245, 0.021262, 0.023966, 0.026314, 0.028568, 0.032752, 0.036514, 0.040064, 0.043331,
                 0.049398, 0.061515, 0.076592, 0.086676, 0.099234]
import os as _os
import json as _json
# By default sigma_k is replaced by an over-estimate that bounds sqrt(diag C_fv) and sqrt(diag C_disc), read from
# artifacts/sigma_k_inflated.json. PK_SIGMA_K=paper, or a missing file, restores the published values.
_SKI = Path(__file__).resolve().parents[2] / "artifacts" / "sigma_k_inflated.json"
SIGMA_K_SOURCE = "paper" if _os.environ.get("PK_SIGMA_K") == "paper" or not _SKI.exists() else "inflated"
SIGMA_K = SIGMA_K_PAPER if SIGMA_K_SOURCE == "paper" else _json.loads(_SKI.read_text())["sigma_k_inflated"]
KCUT = KMAX
# Optional low-k cut: PK_KMIN=0.7 keeps the 14 bins with k > 0.7 h/Mpc (drops 0.356 and 0.603).
# Unset -> the registered 16-bin grid, nothing changes.
KMIN = float(_os.environ.get("PK_KMIN", "0"))
if KMIN > 0:
    # indices of the bins that survive the cut; every per-bin list is cut the same way so they stay aligned
    _keep = [i for i, kk in enumerate(K_GRID) if kk > KMIN]
    K_GRID = [K_GRID[i] for i in _keep]
    SIGMA_K_PAPER = [SIGMA_K_PAPER[i] for i in _keep]
    SIGMA_K = [SIGMA_K[i] for i in _keep]
    N_K = len(K_GRID)
# Optional extended grid (diagnostics): PK_KGRID=k20 appends
# 5 native bins up to 19.98 h/Mpc (exact values in the all-k file) to the 16 registered bins.
# Unset -> the registered 16-bin grid, nothing changes. SIGMA_K is reporting only; its added entries repeat the
# last value.
K_GRID_EXTENSION_K20 = [11.433465169257973, 13.192672870201584, 15.20261612590053, 17.465434241022503,
                        19.978026988578144]   # h/Mpc
KGRID_OPTION = _os.environ.get("PK_KGRID", "")
if KGRID_OPTION == "k20":
    assert KMIN == 0, "PK_KGRID=k20 is not combined with PK_KMIN"
    K_GRID = K_GRID + K_GRID_EXTENSION_K20
    SIGMA_K_PAPER = SIGMA_K_PAPER + [SIGMA_K_PAPER[-1]] * len(K_GRID_EXTENSION_K20)
    SIGMA_K = list(SIGMA_K) + [SIGMA_K[-1]] * len(K_GRID_EXTENSION_K20)
    N_K = len(K_GRID)
    KMAX = 20.0
    KCUT = KMAX

####################################################################################################
# Redshifts
####################################################################################################
# Raw file names carry the snapshot redshift as a label (Pk_m_z=0.00.txt, ...). Labels differ slightly between
# directories, so a requested redshift is matched to the nearest label within this tolerance (core/data/loader.py).
Z_LABEL_MATCH_TOL = 0.02
Z_EXCLUDE = (127.00,)               # the initial-conditions output (z = 127) is never used
ANALYSIS = "z0_k10" if KGRID_OPTION != "k20" else "z0_k20"   # analysis name: z = 0 only, k <= 9.92 h/Mpc
REDSHIFTS = (0.00,)                 # this analysis fits z = 0 only
ZFB_GRID = (0.00, 0.10, 0.21, 0.33, 0.47, 0.61, 0.77, 0.95, 1.15, 1.36, 1.60, 2.00)   # z labels in observables_zfb.h5
N_Z = len(REDSHIFTS)
# How the observables enter: f_b is measured per (box, snapshot), and D(z) = Omega_b/Omega_m - f_b(z) is the baryon
# deficit of the halos. With several redshifts the available (box, z) blocks can be ragged; at z = 0 they are complete.
ANCHOR_DESIGN = "fb_measured_z"     # D(z) = Omega_b/Omega_m - f_b(z), measured per (box, snapshot); ragged blocks
CFV_MODE = "blockdiag"              # per-z empirical N_K x N_K CV covariance, diag shrink 0.10, NO cross-z terms
NS = ARTIFACTS / ANALYSIS           # namespace folder for registry / scores / logs
LOGS = NS / "logs"
if _os.environ.get("PK_NS_DIR"):    # optional separate namespace folder; unset -> nothing changes
    NS = Path(_os.environ["PK_NS_DIR"])
    LOGS = NS / "logs"
FB_Z_DIR = "f_b_z"                  # DATA_ROOT/f_b_z/<Suite>_LH_baryon_power_z0_2.hdf5
OBS_ZFB = DATA_OUT / "observables_zfb.h5"   # per-(box, z) observables written by core/data/observables_zfb.py

####################################################################################################
# Observables
####################################################################################################
# f_b of a box = mean, over its halos with FB_MASS_MIN < M200c < FB_MASS_MAX, of the per-halo baryon fraction
# f_baryon_200c (a "mean of ratios", not the ratio of summed masses).
FB_CONVENTION = "mean_ratio"        # mean over in-mask halos of per-halo f_baryon_200c
FB_MASS_MIN = 5.0e12                # M200c [Msun/h], exclusive
FB_MASS_MAX = 1.0e14                # M200c [Msun/h], exclusive
FB_MIN_HALOS = 1                    # a box needs at least this many halos in the mass window for a valid f_b
OMEGA_B_FALLBACK = 0.049            # registered CAMELS value; used only if OmegaBaryon attr absent
# The feedback parameters and the seed of each box must never enter an equation: equations may use only halo
# observables and cosmology that could be measured.
FORBIDDEN_FEATURES = ("A_SN1", "A_SN2", "A_AGN1", "A_AGN2", "seed")
PERMITTED_FEATURES = ("f_b", "D", "f_b_M", "Omega_b_over_Omega_m", "Omega_m", "sigma_8", "z")

####################################################################################################
# Fitting and evidence
####################################################################################################
# Stage 1 prior on the linear coefficients (Form.lin_prior in core/engine/forms.py): a Gaussian with mean MU_A for a
# coefficient whose role is "amplitude", mean 0 for every other linear coefficient, and width SIGMA_A for all of them.
MU_A = 3.278
SIGMA_A = 3.5
# C_fv = (1 - 0.10) * S_CV + 0.10 * diag(S_CV), with S_CV the sample covariance of the CV boxes
CV_SHRINKAGE = 0.10
N_CV_BOXES = 27                     # CV boxes per suite
# Hartlap factor for the inverse of a sample covariance, (n - 1)/(n - p - 2) = 26/9 with n = 27 boxes and p = 16
# bins. It is stored with every covariance but not applied (the shrinkage above regularizes C_fv instead).
HARTLAP_FACTOR = (N_CV_BOXES - 1) / (N_CV_BOXES - N_K - 2)   # 26/9; REPORTED, NOT APPLIED
HARTLAP_APPLIED = False
LADDER_MAX_COEFF = 5                # largest marginalization set R the promotion ladder in core/engine/scoring.py tries
# Description of the between-suite covariance regularization, written into every output's provenance record
SIGMA_SUITE_REG = "inverse_wishart_map(nu=p+2, Psi=diag(training-suite var of c_hat, ddof=1) + mean training W_s)"
# Nonlinear coefficients are fitted on a grid: log-spaced nodes for positive scales, linear nodes for exponents.
NL_GRID_RULE = "log-uniform for positive scales, linear for exponents, 41 nodes/dim"
NL_GRID_NODES = 41                  # grid nodes per nonlinear coefficient in full scoring
# Synthetic test of how well a 3-suite covariance recovers the true between-suite width (200 repetitions). It is
# copied into the provenance record of every output that quotes a prior width.
SIGMA_SUITE_3SUITE_RECOVERY = {"median_fitted_over_true": [0.20, 0.24], "mean_fitted_over_true": [0.28, 0.31],
                               "best_achievable_mean": [0.91, 1.02], "synthetic": True, "n_reps": 200}
# recorded only; the quadrature sizes in use are QUAD_NODES in core/engine/evidence.py
QUAD_NODES_START = 17
PRIOR_WIDENING_FOR_MAP_DIAGNOSTIC = 1.30   # diagnostic only, never selection

# Gate 0 check G0_U: the small-scale upturn of S(k) caused by stellar feedback. On k >= G0_U_KSTAR (h/Mpc):
#   at z >= G0_U_ZSPLIT, S(k_max) - min S >= G0_U_DHI;
#   at z <  G0_U_ZSPLIT, the last step S(k_max) - S(k_prev) >= 0.
# The check passes when at least a fraction G0_U_FPASS of the boxes pass, for each (z, coefficient set).
# The values were set from the data; the calibration is stored in artifacts/upturn_calib_z0.json.
G0_U_KSTAR = 2.38                   # h/Mpc
G0_U_ZSPLIT = 1.15
G0_U_DHI = 0.005                    # dimensionless rise of S
G0_U_FPASS = 0.90
# Chi^2 screen (core/engine/chi2.py): an equation is "presentable" when, over the 4 leave-one-suite-out held-out suites,
# the mean reduced chi^2 (with C_fv only) is <= 2 and its standard deviation is <= 1.
CHI2_MEAN_MAX = 2.0
CHI2_STD_MAX = 1.0
LOOP_NL_NODES = 41                  # grid nodes per nonlinear coefficient in the agentic loop's harness
MAX_COEFF = 6                       # most coefficients a form may have (checked by Loop/evaluate.py)
ALLOW_CONDITIONING = False          # recorded only; no script in this release reads it
# One-sentence description of how C_fv is assembled, copied into every score record
CFV_ASSEMBLY = (f"{ANALYSIS}: block-diagonal in z; block z = empirical {N_K}x{N_K} CV covariance at z (27 CV boxes), diag "
                "shrink 0.10; NO cross-z terms (CV z-z correlation ignored, disclosed); per suite")
