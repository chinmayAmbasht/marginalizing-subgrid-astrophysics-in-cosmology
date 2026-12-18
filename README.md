# Bayesian agentic equation discovery for marginalizing over uncertain subgrid physics

Code, agent prompts, search records and results for the paper
[*Bayesian Agentic Equation Discovery for Marginalizing over Uncertain Subgrid Physics*](https://arxiv.org/abs/2612.25370)
(Ambasht, Wadekar & Pandey 2026, arXiv:2612.25370).

We search for a compact analytic equation for the baryonic suppression of the matter power spectrum,
$\mathcal{S}(k)=P_\mathrm{hydro}/P_\mathrm{DMO}-1$ at $z=0$, that transfers across four CAMELS hydrodynamical suites
(IllustrisTNG, SIMBA, Astrid and Swift-EAGLE). LLM agents propose equations in rounds, and one harness scores every
proposal:

1. **Physical checks.** $\mathcal{S}\to0$ at low $k$, bounded at high $k$.
2. **Fold fits.** For each leave-one-suite-out fold, the coefficients are fitted to the three training suites, and their
   population mean $\boldsymbol\mu$ and covariance $\Sigma$ define the fold prior.
3. **Per-box evidence.** Each held-out box marginalizes its own coefficients $c_R$ under the fold prior; the score
   $\log Z$ sums over folds and held-out boxes. A forward ladder ($|R|\le2$) promotes a coefficient only if it raises
   $\log Z$ by more than the scatter between folds, $\sigma_\mathrm{fold}$.
4. **Likelihood.** The covariance is $C_\mathrm{fit}=C_\mathrm{fv}/h+C_\mathrm{survey}$: the finite-volume scatter of
   each suite and an LSST Y10 cosmic-shear covariance of $\mathcal{S}$ restricted to the BCemu family.

The search ran 65 trials. With the 87 comparison equations (seed forms, symbolic regression, van Daalen+20), 152
equations were scored. The rank 1 equation reaches $\log Z = 43.054$ nats per held-out box (3726 boxes), against
$\sigma_\mathrm{fold}=0.45$.

## Quick start

This repository includes no CAMELS data. Download them first (see [CAMELS data](#camels-data) below), then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export CAMELS_RAW_DATA=/path/to/camels      # the folder described in "CAMELS data"
./reproduce.sh build            # once, about 40 min (most of it reading the raw spectra): the processed data and full figure inputs
./reproduce.sh quick            # a few minutes: the tables and figures from the stored results
./reproduce.sh score T64        # about 30 min on 8 cores: rescore the rank 1 equation with the engine
```

`V4_WORKERS=1 PK_NPAR=1 ./reproduce.sh score C_c02` is a test of the engine that takes a few minutes on a small machine.
Without `./reproduce.sh build`, `quick`, `score` and every script that needs CAMELS data stop with a message that
names the missing files.

The figures use LaTeX labels, so a LaTeX installation is needed. `./reproduce.sh paper` also writes the paper PDFs at
500 dpi to `paper_outputs/Figures/`.

## CAMELS data

The results rest on the CAMELS simulations (https://camels.readthedocs.io), which this repository does not include.

**What to download.** From the CAMELS data release, the matter power spectra `Pk_m_z=<z>.txt` of the
hydrodynamical and gravity-only (`_DM`) LH and CV boxes of IllustrisTNG, SIMBA, Astrid and Swift-EAGLE. The build
reads the $z=0$ spectra (`Pk_m_z=0.00.txt`; a label within 0.02 of $z=0$, such as `Pk_m_z=0.000.txt`, is also
accepted) and, to pair snapshots, the file names of the hydrodynamical LH spectra up to $z=2$; keep each box's
`Pk_m_z=*.txt` files as CAMELS distributes them. The halo baryon-fraction inputs (`Profiles/` and `f_b_z/`) were
measured from the CAMELS halo catalogs; they are available from the authors on request. The two halo-observable
steps of the build need them, and `quick` and `score` need the files those steps write.

**Folder layout.** Put the files in one folder and set `CAMELS_RAW_DATA` to it (default: `camels_raw_data` next to
the repository; see `core/common/config.py` and `core/data/loader.py`):

```
$CAMELS_RAW_DATA/
  IllustrisTNG/     LH/LH_<n>/Pk_m_z=<z>.txt   CV/CV_<n>/Pk_m_z=<z>.txt
  IllustrisTNG_DM/  LH/LH_<n>/...              CV/CV_<n>/...
  Astrid/, Astrid_DM/                          (as IllustrisTNG)
  SIMBA/L25n256/, SIMBA_DM/L25n256/            (one level deeper, in L25n256/)
  Swift-EAGLE/L25n256/, Swift-EAGLE_DM/L25n256/
  Profiles/<Suite>/<Set>/<box>/profiles_z000_snap090.hdf5
  f_b_z/<Suite>_LH_baryon_power_z0_2.hdf5
```

**Build.** `./reproduce.sh build` runs `core/data/build_suppression.py` ($\mathcal{S}(k)$ of every box),
`core/data/observables.py` and `core/data/observables_zfb.py` (halo observables), and `pspace/pk_data.py`
($P_\mathrm{hydro}$ and $P_\mathrm{DMO}$ on the 16 fitted bins), which write `artifacts/data/*.h5` and
`pspace/data/pk_z000_16bins.h5`. Its last step, `core/data/stage_truth.py`, reads these files and writes, from each
tracked `<name>.model.npz`, the full `<name>.npz` next to it: it adds back the measured $\mathcal{S}(k)$ (and, where the
figure uses them, the baryon deficit $D$, $f_b$ and $\Omega_b/\Omega_m$) of the boxes the file names. The full files are
git-ignored and equal the files from which the figures were drawn. Each build script stops with a message listing the
missing folders.

## What reproduces what

All commands run from the repository root with `PYTHONPATH=.:base_engine:base_engine/figs:cfit_engine/figs:ctol/figs`
(as in `reproduce.sh`).

| Paper item | Script | Output |
|---|---|---|
| Pool table | `paper_figures/tables/make_prx_tables_v4.py` | `paper_outputs/Tables/v4_pool_table.tex` |
| Table I (main results), Table II (ladder), ablation table | `paper_figures/tables/converged_tables.py` (converged per-box evidence and multistart losses; `reproduce.sh` copies its tables to `paper_outputs/Tables/`) | `paper_figures/tables/converged_tables/*.tex` |
| Fig. 1a (suppression of the CAMELS suites) | `ctol/figs/fig_pk_suppression_obs.py` | `paper_outputs/Figures/pk_suppression_cv_obs.{png,pdf}` |
| Fig. 1b (black-hole mass prescriptions) | `gaia_bh_prescriptions/scripts/make_figure.py` | needs the GaiaBH-max-mass repository (not included); see below |
| Agentic loop diagram | TikZ source | `paper_figures/loop_diagram/agentic_loops_tikz.tex` |
| Held-out SIMBA prediction (money plot) | `paper_figures/money_plot/fig_money_plot_v4_unconstrained.py` | PNG in `paper_figures/money_plot/` |
| Held-out losses (heatmap) | `paper_figures/heatmap/fig_heldout_losses_heatmap_v4.py` | `heldout_losses_heatmap_v4.png` |
| Median held-out box | `paper_figures/heldout_median/fig_heldout_median_delta_s.py` | `heldout_median_delta_s.png` |
| Toy model, term by term | `paper_figures/toy_model/fig_loop_matched_terms.py --toy-v2-no-condensation --all-free --suite Swift-EAGLE --horizontal` | PNG in `paper_figures/toy_model/` |
| Held-out fits (appendix) | `paper_figures/heldout_fits/fig_heldout_fits_v4.py` (multistart MAP fits) | `heldout_fits_v4.png` |
| Covariances (appendix) | `paper_figures/covariances/fig_covariances_vbcemu.py` | `covariances_vbcemu.png` |
| van Daalen+20 and BCemu comparison (appendix) | `paper_figures/bcemu_comparison/compare_literature.py` | `heldout_fits_literature.png` |
| Gaussian and flat priors (appendix) | `paper_figures/prior_comparison/fig_prior_fits_v4.py` (multistart MAP fits) | `prior_fits_v4.png` |

Each figure script reads small staged inputs (`*/inputs/`, `*/out/`). An input that holds per-box CAMELS values
(the measured $\mathcal{S}(k)$ of a box, or its halo observables) is tracked as `<name>.model.npz`, without those
values; `./reproduce.sh build` writes the full `<name>.npz` next to it (see [CAMELS data](#camels-data)). The scripts that wrote them from the engine's
outputs sit next to them: `paper_figures/heldout_fits/predict_shared_boxes.py`,
`paper_figures/bcemu_comparison/fit_engine_form_in_domain.py`, `paper_figures/coefficients/rank1_fold_coefficients.py`,
`paper_figures/toy_model/loop_matched_fits.py` and `paper_figures/heatmap/random_forest_zero_shot.py`. The held-out
and prior fits figures read the multistart MAP fits, which `paper_figures/multistart/regenerate_inputs.py` wrote with
the engine modules in `paper_figures/multistart/map_engine/`
(`python paper_figures/multistart/regenerate_inputs.py [workers] [--keys T64,S3,C_c10] [--bands]`, about 5 minutes
with one worker; the suite-mean losses come from `results/multistart_per_box_losses/`, whose L_0 and L_MAP columns
`paper_figures/multistart/per_box_losses.py` recomputes and checks). `paper_figures/heldout_median/median_box_predictions.py`
wrote the median-box inputs before the multistart refit; its header gives the two commands. These scripts refit
equations with the engine and take minutes to hours.

`paper_figures/bcemu_comparison/fit_bcemu_in_domain.py` needs BCemu (`pip install BCemu`; the paper used BCemu 2.0.6),
which is not in `requirements.txt`; it stops with this message otherwise. The original BCemu fits (20 MB) are not
included, so its step-1 reference check is skipped. For a short test run, `paper_figures/toy_model/loop_matched_fits.py`
takes `--max-boxes N`, `core/run/score_forms.py` takes `--max-boxes N`, and the `bcemu_comparison` fit scripts read
`COMPARISON_MAX_BOXES=N` and `COMPARISON_WORKERS=1`; reduced outputs carry the suffix `_first<N>boxes` and never
replace the stored ones.

## Agent prompts and search records

| Path | Contents |
|---|---|
| `agentic_loop/brief.md`, `agentic_loop/brief_rounds.md` | the brief every agent received, and the round protocol |
| `agentic_loop/workflow_rounds.js` | the orchestration of the rounds: lanes, proposal and submission passes, cross-talk |
| `agentic_loop/harness/lab_notebook.md` | the shared search notebook: each agent's hypothesis, prediction, outcome and lesson |
| `agentic_loop/harness/proposals/`, `agentic_loop/harness/residuals/` | each round's proposals, and the residual tables the agents read |
| `agentic_loop/harness/trial_state.yaml` | every trial: equation, scores, selected coefficients, status |
| `agentic_loop/submissions/` | the equation each trial submitted (JSON) |
| `agentic_loop/Base/`, `agentic_loop/stage0/` | the five seed forms and the Stage 0 candidates |
| `agentic_loop/evaluate_v4.py` | the harness each trial submitted to |
| `Loop/evaluate.py` | the earlier harness whose bookkeeping (trial records, lock, form limits, residual tables) `evaluate_v4.py` reuses |
| `agentic_loop/expected/` | reference per-box ladders and log $Z_\mathrm{cross}$ that `analysis/check_analysis.py` compares with |

The prompts and records are as they ran, except that machine paths are replaced by placeholders such as
`<repository root>`. The brief names the earlier workshop paper (`Paper/ml4ps.tex`), which the agents could read;
it is not included here.

To rerun the loop, see the headers of `agentic_loop/run_stage0.sh`, `agentic_loop/setup_loop_v4.py` and
`agentic_loop/workflow_rounds.js`; the workflow needs an agent runtime. `agentic_loop/evaluate_v4.py` describes a
test run on one core (`V4_TEST_BOXES_PER_SUITE=20`, about 5–15 minutes).

## Results

`agentic_loop/analysis/out/` holds the scores of all 152 equations: `per_box_gaussian/<key>.json` and
`per_box_flat/<key>.json` (the ladder, the selected coefficients and the per-fold totals under each prior),
`losses/` (held-out losses for each prior and coefficient set) and `logz_cross/` (a shared-coefficient diagnostic).
The paper's Gaussian-prior scores come from a rerun with converged per-box evidence (`robust_fits/`,
`evidence_convergence/`): `results/converged_evidence/per_box_gaussian/<key>.json`; its losses come from the
multistart MAP fits, `results/multistart_fits/losses/`.
Keys: `T##` loop trials, `S#` seed forms, `G###` seed-grammar enumeration, `C_c##` halo-model and `U_c##` unconstrained
PySR equations, `VD` van Daalen+20. `agentic_loop/analysis/forms_v4.txt` lists them all.

## Repository layout

| Folder | Contents |
|---|---|
| `core/` | scoring engine: data loading, equation forms, physical checks, Stage 1 and Stage 2 fits, evidence; `core/data/` builds the processed data from raw CAMELS and restores the full figure inputs |
| `pspace/` | power-spectrum data helpers and the P-space loss (`LP.py`); `./reproduce.sh build` writes `pspace/data/pk_z000_16bins.h5` |
| `artifacts/data/` | where `./reproduce.sh build` writes the processed CAMELS data: $\mathcal{S}(k)$ and halo observables per box (HDF5) |
| `base_engine/`, `cfit_engine/` | the fold-fit engine and the held-out evidence the per-box engine builds on; `cfit_engine/` also holds the records of the earlier C_fit loop that its scripts read (60 trials T01–T60, rank 1 T59: `harness/trial_state.yaml`, `submissions/`, `stage0/`, `ablation_cfit/`, `out/`), and `base_engine/stage0_chi2/` the chi-squared screen of the seed forms. These T## are not the trials of the per-box loop in `agentic_loop/`. |
| `perbox_evidence/`, `stage2_polish/` | per-box evidence under the fold prior; the converged Stage 2 fit that defines it |
| `vsurvey/`, `vbcemu/`, `shear_response/` | the survey covariance: its engine layer, its BCemu-restricted version and its builder, and the cosmic-shear response matrices |
| `robust_fits/`, `evidence_convergence/` | the multistart per-box MAP fits and the converged per-box evidence and log $Z_\mathrm{cross}$ with which the paper's scores and losses were recomputed |
| `results/` | the outputs of that rerun that the tables and figures read (`converged_evidence/`, `multistart_fits/`, `unconstrained_multistart/`, `multistart_per_box_losses/`) |
| `agentic_loop/` | the per-box engine (`v4_engine.py`, `per_box_ladder.py`, `flat_per_box.py`), the loop, its records and the analysis of all 152 equations |
| `paper_figures/` | the scripts and staged inputs of every paper figure and table; `paper_figures/multistart/` rewrites the staged inputs with the multistart MAP fits |
| `ctol/`, `figure_style/`, `ablation/` | figure styles, Fig. 1a, and the inputs of the ablation arms |
| `finite_volume_loss/` | the correlated loss with the finite-volume covariance $C_\mathrm{fv}/h$ and the error bars per suite (`sigma_k_hartlap.json`) |
| `benchmarks/` | the random-forest and baseline benchmark |
| `gaia_bh_prescriptions/` | Fig. 1b inputs and script |
| `paper_outputs/` | where the scripts write the tables and paper PDFs |

## Notes

- **Data.** No CAMELS data, raw or processed, are included; see [CAMELS data](#camels-data). The stored results
  (equations, coefficients, scores, losses, covariances and the model curves of the figures) are included.
- **Not included** because of their size: the per-box arrays of each equation (predictions and losses for every
  held-out box, about 650 MB). `./reproduce.sh score <key>` recomputes them.
- **Fig. 1b** (`gaia_bh_prescriptions/scripts/make_figure.py`) reads its three inputs from
  `gaia_bh_prescriptions/inputs/` and imports `dr4_fit/fig_dr4_mmax.py` from the GaiaBH-max-mass repository
  (https://github.com/saraghl/GaiaBH-max-mass), which is not part of this release. Clone it into
  `gaia_bh_prescriptions/GaiaBH-max-mass/`
  (`git clone https://github.com/saraghl/GaiaBH-max-mass.git gaia_bh_prescriptions/GaiaBH-max-mass`) and create its
  environment (`mamba env create -p gaia_bh_prescriptions/env-main -f gaia_bh_prescriptions/GaiaBH-max-mass/environment.yml`).
  Without it the script stops with a message. Rerunning the upstream pipeline (`run_pipeline.sh`) also needs the
  Andrae+23 table `table_1_catwise.csv.gz` (Zenodo record 7945154).
- **Folder names.** The code ran in a working folder with other names; only the folder names and paths were changed
  for this release.
- **Comments for readers.** Explanatory comments and docstrings (units, array shapes, the paper's notation, each
  step's purpose) were added to every script for this release, so the code can be read without other tools. Apart
  from changes that let every script run from this repository (portable paths and cache folders, messages for
  missing inputs, optional settings for short test runs whose defaults keep the original behaviour, and a few
  bug fixes in plotting and helper scripts), the code is the code that produced the paper's results. None of these
  changes alters a stored result.

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{Ambasht:2026uqq,
    author = "Ambasht, Chinmay and Wadekar, Digvijay and Pandey, Shivam",
    title = "{Bayesian Agentic Equation Discovery for Marginalizing over Uncertain Subgrid Physics}",
    eprint = "2612.25370",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    month = "12",
    year = "2026"
}
```
