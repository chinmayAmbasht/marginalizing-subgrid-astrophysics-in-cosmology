#!/usr/bin/env bash
# Inputs of PRX Fig. 1b (GaiaBH-max-mass Fig. 3, panel b): the subset of the repository's
# reproduce_paper.sh that the figure needs. Steps 2 and 4 (COSMIC calibration, Table I) are
# skipped: the reference values the scans draw from are already in config.yaml.
#
#   1. host pool (match the Gaia DR3 query to the Andrae+23 metallicities, then build the pool)
#   5. DR4 fit with alpha(Z) and per-star selection, and the DR5 scan of the 20% metal-poor scenario
#
# Step 1 'query' and step 3 (COSMIC curves) run separately. This script first waits until the
# Andrae+23 download and the Gaia query have finished.
#
#   bash gaia_bh_prescriptions/scripts/run_pipeline.sh       (from the repository root; the script finds its own folder)
#
# Needs (not part of this release): a clone of the GaiaBH-max-mass repository
# (https://github.com/saraghl/GaiaBH-max-mass) in gaia_bh_prescriptions/GaiaBH-max-mass/,
#     git clone https://github.com/saraghl/GaiaBH-max-mass.git gaia_bh_prescriptions/GaiaBH-max-mass
# and its Python environment in gaia_bh_prescriptions/env-main/,
#     mamba env create -p gaia_bh_prescriptions/env-main -f gaia_bh_prescriptions/GaiaBH-max-mass/environment.yml
# The script stops with a message if either is missing.
# Outputs (inside that clone): dr4_fit/fit_dr4_fNone_slope_per_star.npz and results/dr5_f20.npz; logs in
# results/logs/. make_figure.py reads the three figure inputs from gaia_bh_prescriptions/inputs/ (same sub-paths),
# where the copies used for the paper are stored: copy fresh outputs there to draw the figure from them.
set -euo pipefail                     # stop at the first failed command, unset variable or failed pipe

WORK_DIR="$(cd "$(dirname "$0")/.." && pwd)"                         # gaia_bh_prescriptions/
REPOSITORY_DIR="$WORK_DIR/GaiaBH-max-mass"                           # clone of the GaiaBH-max-mass repository
MAIN_PYTHON="$WORK_DIR/env-main/bin/python"                          # that repository's Python environment
ANDRAE_FILE="$REPOSITORY_DIR/data/andrae2023/table_1_catwise.csv.gz"   # Andrae+23 metallicity catalogue
ANDRAE_SIZE_BYTES=3690185839          # exact size on Zenodo record 7945154
CHECK_INTERVAL_SECONDS=60

export PISN_N_MOCKS=4                 # 4 catalogs per N_BH, as in the paper
export SLURM_CPUS_PER_TASK=7          # parallel fits; each catalog has its own seed

# ---- stop early if the clone or its Python environment is missing -------------------------------------------
if [[ ! -d "$REPOSITORY_DIR" ]]; then
    echo "missing $REPOSITORY_DIR: clone https://github.com/saraghl/GaiaBH-max-mass there first:"
    echo "    git clone https://github.com/saraghl/GaiaBH-max-mass.git $REPOSITORY_DIR"
    exit 1
fi
if [[ ! -x "$MAIN_PYTHON" ]]; then
    echo "missing $MAIN_PYTHON: create the Python environment of GaiaBH-max-mass there first:"
    echo "    mamba env create -p $WORK_DIR/env-main -f $REPOSITORY_DIR/environment.yml"
    exit 1
fi

cd "$REPOSITORY_DIR"
mkdir -p results/logs                 # the logs of every step below

# ---- wait for the two downloads started separately, then check that the catalogue is complete -------------
echo "waiting for the Gaia DR3 query and the Andrae+23 download"
# pgrep -f matches the full command line: loop while either download process is still running
while pgrep -f "01_pool.py query" > /dev/null || pgrep -f "table_1_catwise.csv.gz" > /dev/null; do
    sleep "$CHECK_INTERVAL_SECONDS"
done

if [[ ! -f "$ANDRAE_FILE" ]]; then
    echo "missing $ANDRAE_FILE: download table_1_catwise.csv.gz of Andrae+23 (Zenodo record 7945154) there first"
    exit 1
fi
# file size in bytes: GNU stat (Linux) spells it stat -c %s, BSD stat (macOS) stat -f %z; try the GNU form first
andrae_size_bytes=$(stat -c %s "$ANDRAE_FILE" 2>/dev/null || stat -f %z "$ANDRAE_FILE")
if [[ $andrae_size_bytes -lt $ANDRAE_SIZE_BYTES ]]; then
    echo "Andrae+23 table is incomplete ($andrae_size_bytes bytes)"
    exit 1
fi
gzip -t "$ANDRAE_FILE"                # test the gzip stream: fails on a truncated download

# ---- step 1: host pool ----------------------------------------------------------------------------------------
echo "1. match and pool  $(date)"
"$MAIN_PYTHON" -u scripts/01_pool.py match > results/logs/pool_match.log 2>&1
"$MAIN_PYTHON" -u scripts/01_pool.py pool  > results/logs/pool.log       2>&1

# ---- step 5: DR4 fit and DR5 forecast -------------------------------------------------------------------------
# arguments "None slope per_star": the DR4 fit with alpha(Z) and per-star selection; it writes
# dr4_fit/fit_dr4_fNone_slope_per_star.npz
echo "5. DR4 fit (alpha(Z), per-star selection)  $(date)"
"$MAIN_PYTHON" -u dr4_fit/fit_dr4.py None slope per_star > results/logs/dr4_slope.log 2>&1

echo "5. DR5 scan, 20% metal-poor scenario  $(date)"
# PISN_RUN names the scan: DR5, 20% metal-poor scenario (make_figure.py reads results/dr5_f20.npz)
PISN_RUN=dr5_f20 "$MAIN_PYTHON" -u scripts/05_scans.py > results/logs/dr5_f20.log 2>&1

echo "done  $(date)"
