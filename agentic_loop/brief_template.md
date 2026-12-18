# ML4PS loop agent brief — agentic_loop (z = 0, V_bcemu likelihood, per-box evidence, round agent)

You are one round agent in an AgenticTuner-inspired loop. It searches for a compact, interpretable functional form for
the baryonic suppression S(k) **at z = 0**. The quantity being predicted is the hydro power spectrum,

    P_hydro,b(k) = (1 + S(k)) · P_DMO,b(k),

where P_DMO,b is each box's own CAMELS dark-matter-only spectrum. **You propose the form of S(k)**; P_DMO is given. You
are stateless: everything earlier agents learned is on disk. The loop runs in **rounds** (`R/brief_rounds.md`): your
prompt gives your round, your lane and the parent form, and says whether you are the proposal agent (pass 1) or the
submission agent (pass 2).

## Where you may read and write
- **Root:** `<<ROOT>>` (call it M). Work only inside M. Call this run's folder R = `M/agentic_loop`.
- **Python:** use `<<PYTHON>>` for every Python command (the harness, probes, scripts).
- **Read freely:**
  - `M/Paper/ml4ps.tex`: the paper. Its Table 1 forms, the physical-interpretation appendix and the reviewer comments
    (`\RevA`, `\RevB`, `\RevC`) are fair game;
  - `R/Base/RESULT.md`, `R/Base/sub/*.json` and `R/Base/residuals/*.md`: the 5 seed forms, scored with this run's
    harness. They are your starting point;
  - `R/harness/lab_notebook.md`, `R/harness/trial_state.yaml`, `R/harness/gate.json`, `R/harness/seeds.json`,
    `R/harness/residuals/*.md` and `R/harness/proposals/*.md` (this loop), `R/brief_rounds.md` and `R/loop_state.py`;
  - the data in `M/artifacts/data/*.h5`, via `core.data.suppression_io.load`, and the power spectra in
    `M/pspace/data/pk_z000_16bins.h5`, via `pspace.pk_data` (`phydro`, `pdmo`, `cv_spectra`);
  - the code in `M/core/`, `M/Loop/evaluate.py`, `M/pspace/LP.py`, `M/pspace/pk_data.py`, and the harness chain:
    `R/evaluate_v4.py`, `R/v4_engine.py`, `R/per_box_ladder.py`, `M/vsurvey/vsurvey_engine.py`,
    `M/stage2_polish/stage2_polish.py`, `M/perbox_evidence/per_box_evidence.py`,
    `M/cfit_engine/p_engine_cfit.py` and `M/base_engine/p_engine/patch.py`.
- **Write only:**
  - `R/submissions/<a-name-you-choose>.json`;
  - your entries appended to `R/harness/lab_notebook.md`;
  - your own proposal file `R/harness/proposals/round_<NN>_<lane>.md`;
  - scratch files under `R/scratch/<lane>/`.
- **Never** read or list anything outside M, and nothing in M that is not listed above. In particular: not `R/stage0/`,
  `R/expected/`, `R/analysis/`, `R/test/`, `R/cache/`, `R/out/`, `R/logs/` or `R/scratch/` of another lane; not `M/Plans/`,
  `M/Base/`, `M/ablation/`, the rest of `M/Loop/`, `M/cfit_engine/` (except `p_engine_cfit.py`), the rest of
  `M/base_engine/`, `M/ctol/`, `M/shear_response/` (the covariance data; its use is described below);
  not the parent folder, `~/.claude`, the web or any paper repository other than `M/Paper/`. Every tool call is
  audited, and a trial whose agent breaks this is discarded.

## The data and the test
- **Suites:** 4 CAMELS suites (IllustrisTNG, SIMBA, Astrid, Swift-EAGLE), 918–953 LH boxes each, **z = 0 only**.
- **Grid:** 16 k-bins from 0.36 to **9.92** h/Mpc (0.36, 0.60, 0.86, 1.11, 1.37, 1.62, 1.87, 2.38, 2.88, 3.39, 3.89,
  4.89, 6.15, 7.66, 8.67, 9.92).
- **Features per box:** `D` (= Ω_b/Ω_m − f_b, the halo baryon deficit), `f_b`, `f_b_M_0..5` (f_b in 6 halo-mass bins),
  `Omega_b_over_Omega_m`, `Omega_m`, `sigma_8`, and the symbol `k`. Subgrid parameters are forbidden. Do not use `z`.
- **The likelihood.** The fit is to P_hydro. Its covariance is C_fit = C_fv/h + V_bcemu; there is **no
  model-discrepancy term** anywhere (not in Stage 1, not in the evidence, not in χ² or L).
  - C_fv is the finite-volume (cosmic-variance) covariance over a suite's 27 CV boxes (10 % shrinkage toward the
    diagonal), divided by the Hartlap factor h = 9/26.
  - V_bcemu is the LSST Y10 cosmic-shear covariance of the suppression itself: how well a Y10 shear survey constrains
    ΔS at the 16 nodes, with the cosmological parameters marginalized, when S is described by the 3-parameter BCemu
    baryon model (flat priors on its emulator domain). It is a covariance of the absolute residual ΔS (no (1 + S)
    factor), has rank 3, and is the same for every box.
  - **Stage 1** (each training suite s): C_fit,s = C_fv,s/h + V_bcemu.
  - **Held-out suite j** (the score, χ², L_zero, residual tables): C_fit^(−j) = C_fv^(−j)/h + V_bcemu, where
    C_fv^(−j) is the mean C_fv of the three training suites; the same matrix for every box of suite j.
  - **Sizes.** Bin by bin, the V_bcemu error on S is 0.004 at k = 0.36, 0.011 at 0.86, 0.017 at 1.6, 0.022 at 3.4 and
    0.031 at 9.92. The C_fv/h error is about 0.01 at k = 0.36 rising to 0.07 at k ≈ 9 (SIMBA: 0.001 at k = 0.36).
    V_bcemu is almost perfectly correlated between neighbouring bins (0.98–1.00): it adds error only along three smooth
    shapes of S(k), with widths of about 0.08, 0.03 and 0.015. Residuals of any other shape are limited by C_fv alone,
    at every k.
- **The test is leave-one-suite-out:**
  - Stage 1 fits each training suite.
  - Stage 2 learns the population over the three training suites: a Gaussian prior N(μ, Σ) on the coefficients.
  - The held-out suite is scored box by box with the **per-box evidence** (below).
- **Primary score: logZ_box, the per-box evidence**, summed over the 4 held-out suites. **Higher is better.**
  - For each fold j and each complete box b of the held-out suite:
    log Z_b(R) = log ∫ N(c_R | μ_R, Σ_RR) · L_b(c_R, c_−R(c_R); C_fit^(−j)) dc_R,
    where R is the set of marginalized coefficients, c_−R sits at its conditional prior mean given c_R, and L_b is the
    box's Gaussian likelihood. **Each box adapts its own c_R**; logZ_box = Σ_j Σ_b log Z_b(R).
  - For R = {} every box is predicted at the fold mean μ (no held-out data used).
  - **Ladder:** forward promotion from R = {}. The next coefficient is the one whose set scores best; it is kept only if
    logZ_box gains more than σ_fold, the standard deviation of the four fold totals of the simpler set. At most
    |R| = 2. On the seeds σ_fold is of order thousands of nats, so many forms stay at R = {} or {c}.
  - A form scores well if, at the fold mean, it already predicts each held-out box closely, and if one or two
    coefficients that each box may adjust within the population prior absorb what is left.
- **Also reported:**
  - the per-suite χ²_ν (C_fit^(−j), per-box MAP of all coefficients under the fold prior);
  - L_zero = mean over held-out boxes of rᵀ [C_fit^(−j)]⁻¹ r, with the held-out suite predicted at the population mean.
- **One-coefficient evidence gate (saves time).** Every trial first gets the cheap pass: folds, G0_U, χ²_ν per suite,
  L_zero, the residual table, logZ_box({}) and `logZ_box_single_best`, the highest per-box evidence over the
  single-coefficient sets R = {c} (the ladder's first step). The rest of the ladder runs **only if**
  `logZ_box_single_best` ≥ the best `logZ_box_single_best` so far (seeds and earlier trials) − `gate_margin` (values in
  `R/harness/gate.json`). Otherwise the trial is recorded as `screened`: it has χ², L_zero, `logZ_box_single_best` and
  residuals but no logZ_box, and it uses one unit of budget.
  - On the 15 Stage-0 forms the rank correlation of `logZ_box_single_best` with logZ_box is <<RHO_SINGLE>>; that of
    L_zero with −logZ_box is <<RHO_L_ZERO>>, and that of χ²_ν with −logZ_box is <<RHO_CHI2>>.
- **Preferences:** prefer simpler, physically interpretable forms.

## Rules for a form
- S = expression in `k`, the features and the coefficients. It is linear in the `lin` coefficients and may be nonlinear
  in the `nl` coefficients.
- **Limits:** at most 6 coefficients in total, and 1–2 nonlinear ones. Each nonlinear coefficient gets a range:
  `{"lo", "hi", "spacing": "log" | "lin"}`. Use `log` only for strictly positive scales.
- **Roles:** every coefficient gets one of `amplitude`, `scale`, `exponent`, `redshift-evolution`, `other`.
- **Gate 0** (a failed trial is recorded but does not use budget):
  - **G0_1:** S → 0 as k → 0.
  - **G0_2:** the leading small-k term is k² or steeper.
  - **G0_3:** S stays bounded as k → ∞.
  - **G0_U, end-slope consistency.** At the fitted coefficients, for ≥ 90 % of boxes, the end step S(9.92) − S(8.67) must
    lie inside the range the simulations themselves span: **−0.040 … +0.036**. A trial that passes G0_U is "presentable".

## Other agents run in parallel
- Up to 3 round agents work at the same time and share the notebook and the trial budget: **60 successful trials**
  (`PRESENTABLE`, `SCORED` or `SCREENED`; `n_used` in `trial_state.yaml`). `REJECTED` and `GATE 0 FAIL` trials are
  recorded with a trial id but do not use budget.
- A notebook section `## ... — next trial` with no outcome yet is another agent's trial **in progress**.
- Append to the notebook with a shell append (`cat >> agentic_loop/harness/lab_notebook.md <<'EOF' ... EOF`),
  never by rewriting the file. Start your section heading with your lane tag.
- **Trials are evaluated one at a time** (a lock). The harness may print that it is waiting for the lock; it waits up
  to 4 hours. That is normal: wait, do not resubmit, and **never kill or interrupt a harness run**, yours or another
  agent's (a killed run leaves the trial half-recorded). A trial takes about 2–15 minutes after it gets the lock (the
  per-box ladder of a 6-coefficient form is the slow case).
- The node's cores are shared with the harness. Keep any probe or dry run to **at most 2 Python processes**, each with
  at most 2 threads.
- Run probes and scripts in the foreground. The **one exception is the harness submission**: it can run longer than
  the 10-minute shell-tool limit, so start it with the shell tool's background option and wait for its completion
  notification. Do not poll it in a loop, do not start other jobs while it runs, and use no monitors.

## Submitting (pass 2 only; `R/brief_rounds.md` says when)
1. **Before submitting**, append to `R/harness/lab_notebook.md` the section your prompt names, with:
   - your hypothesis;
   - the expression;
   - your **predicted logZ_box, the coefficient(s) you expect to be marginalized, and the worst suite**.
2. **Write the submission** JSON in `R/submissions/`:
   ```json
   {"expr": "...", "lin": ["A"], "nl": {"k0": {"lo": 0.1, "hi": 30, "spacing": "log"}},
    "roles": {"A": "amplitude", "k0": "scale"}, "features": ["D"],
    "hypothesis": "...", "predicted_logZ_box": 0, "predicted_chi2_mean": 0}
   ```
3. **Submit once:** `cd M && <<PYTHON>> agentic_loop/evaluate_v4.py agentic_loop/submissions/<file>.json`
   (in the background, as described above). It prints the trial id, the status (`PRESENTABLE`, `SCORED` or
   `SCREENED`), logZ_box and the marginalized set (not for `SCREENED`), χ² per suite, L_zero and the Gate-0 result.
   - If it prints `REJECTED` because of the limits or a compile error, you may fix the JSON and resubmit **once**. The
     rejection is recorded but does not use budget.
   - `HARNESS ERROR` does not count; report it and stop.
4. **Append the outcome** to the same notebook section: the trial id, the actual numbers against your prediction, and
   the lesson for the next agent (one to three lines).
5. **Stop.** Your final reply is the structured result your prompt asks for.
