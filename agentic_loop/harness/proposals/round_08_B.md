# Round 08 — lane B proposal

parent: T19

idea: Narrow the retained-gas scale prior: k1 range [0.05, 30] -> [0.05, 4] (log). The expression is T19's, unchanged. T19's fold-mean
  log10 k1 is bimodal (0.30 in three folds, 0.76 in the Astrid fold). The cap removes the high-k1 mode (Astrid-held-out fold mu now sits at the
  cap, 0.60; the others move to 0.20). That gives the best fold-mean fit so far, and the per-box k0 step becomes much stronger, so k0 and k1 are
  less redundant as the |R|=2 pair. Touches only the k1 prior range (a nonlinear-coefficient range, like T13 did for k0 on T03).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 4, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T19: k^2 leading term from the k1 term, k^4 from the ejection term; both saturate, so S is bounded.)

prediction: logZ_box ~ 155000 (parent 156574.7; low confidence), marginalized {k1, k0}; worst suite SIMBA; chi2 mean ~0.75.
  Floor if the pair misses sigma_fold (~7.9k at {k1}): ~145000 at {k1}. Upside only via a larger {k1,k0} step (pair not dry-run: > 10 min).

evidence: Real-engine dry runs, full box set (scratch/B/dry5.py, dry6.py, dry7.py; logs r8_*.log). Parent T19: {} 96282, chi2 0.765, {k1} 148555.
  k1 hi=4: chi2 0.753 (SIMBA 1.85, best so far), {} 92982 (-3.3k), {k1} 144989 (-3.6k; folds 41763/24449/39840/38936), {k0} 139777
    (folds 40838/19599/40123/39218; T18's {k0} was ~126k scaled from lane A's stride-30 run, so roughly +13k).
  k1 hi=8: {k1} 147801 (-0.75k; folds 41701/25824/39719/40556). k1 hi=2.5: chi2 1.18, {} 60241 -> bad (fold mu pinned at the cap).
  Failed: x scaling D/f_b -> D/Omega_b_over_Omega_m (ejected fraction of the cosmic budget), exponent 0.5: chi2 1.17, {} 62277, {k1} 128459
    (SIMBA 4461); exponent 0.75: chi2 1.06, {k1} 123062 (SIMBA -159). Avoid (lane B R7's runner-up is dead).
  Failed: wider k0 range [0.003, 30]: {k1} 148034 (-0.5k), {k0} 131659 (SIMBA 11660). Neutral to slightly worse.
  General: every structural change probed on T18/T19 in rounds 7-8 moves fold-mean log10 k1 to ~0.6-0.7 in all folds and SIMBA collapses;
    T18's good SIMBA fold needs k1 ~ 2 in the folds trained with Astrid.

runner-up: k1 range [0.05, 8] (milder cap; {k1} only -0.75k below the parent, pair untested).
decision: kept
