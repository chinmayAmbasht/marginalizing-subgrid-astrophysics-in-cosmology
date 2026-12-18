# Round 09 — lane B proposal

parent: T24

idea: Fix the ejection-term tilt amplitude at B = 1: A + B*x/(1+x) -> A + x/(1+x) (5 coefficients: A, C, E, k0, k1).
  T24's fold means of B are all positive and close to 1 (0.86, 1.24, 0.91, 1.30); B only moves the extra deepening per fold and adds a prior dimension.
  Touches only the ejection term's tilt coefficient. Unchanged: x = k*(D/f_b)**0.5/k0, the x^4/(1+x^2)^2 onset, the -D prefactor, and the whole
  retained-gas term (E*Omega_b_over_Omega_m - C*D, y = k*(D/0.05)**0.75/k1, the sharp knee y^2/sqrt(1+y^4)) and both ranges.
  (Distinct from lane A, which sharpens the k1 envelope, and lane C, which changes the C amplitude of the k1 term.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**4)**0.5)
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T24: leading k^2 from the k1 term, the ejection term starts at k^4, and both envelopes saturate, so S is bounded.)

prediction: logZ_box ~ 159500 (parent 158731.9; low-moderate confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.86.
  Floor if the {k1,E} pair misses sigma_fold: the {k1} level, ~147-150k.

evidence: Real-engine cheap pass, full box set (scratch/B/dry9.py; logs scratch/B/r9_b1.log, r9_b0.log). Parent T24: logZ{} 59638.8, chi2 1.323 (SIMBA 4.07), L_zero 67.
  B fixed at 1 (this): logZ{} 70769 (+11.1k), chi2 0.864 (TNG 0.27, SIMBA 2.28, Astrid 0.57, Swift 0.34), L_zero 60.5. Fold mu keep T24's pattern
    (log10 k1 0.38-0.40, Astrid 0.875; E -0.22 to -0.54), so the per-box k1+E pair that carried T24 should survive. A absorbs the per-fold B scatter (0.21-0.58).
  Drop the tilt entirely (A only, runner-up): logZ{} 56214 (-3.4k), chi2 1.104 (SIMBA 3.26), L_zero 68: worse at the fold mean than B = 1.
  Not measured: the per-box sets. My full-box ladder dry run of the sharper knees y^2/(1+y^6)^(1/3) and y^2/(1+y^8)^(1/4) timed out at 25 min
    before {k1} finished (full-box pair sets are too slow for pass 1; use stride sampling). The y^6 envelope is lane A's submission.

runner-up: Drop the ejection tilt altogether (S's first term -D*A*x^4/(1+x^2)^2; 5 coefficients); cheap pass says -3.4k at R={} vs parent, chi2 1.10.
decision: kept
