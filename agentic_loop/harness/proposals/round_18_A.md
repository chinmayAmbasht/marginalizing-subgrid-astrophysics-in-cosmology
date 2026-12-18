# Round 18 — lane A proposal

parent: T50

idea: No improving siblings in round 17 other than the parent (T49, T51 lost), so no combination; lane A proposes freely.
  Retune the fixed amplitude of T50's high-k deepening term: -0.83*D*(k/5)^4/(1+(k/5)^4) -> -0.7*D*(k/5)^4/(1+(k/5)^4).
  It touches only the fixed constant of the G term (no new coefficient, same feature D, same k/5 knee and shape). Unchanged: the whole ejection term
  (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)), the whole k1 term and both ranges. 5 coefficients.
  Purpose: a weaker fixed deepening shifts more of the k>=6 suppression to per-box E/k1; the stride-30 probe shows it is the smaller-loss side of 0.83
  (TNG +62, Astrid +88 scaled), and a full-scale point settles the fixed-G optimum (0.83 is the T47 fold mean, not a tuned value).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.7*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T50. Ready JSON (probe copy): agentic_loop/scratch/A/r18/G0.7.json — set hypothesis/prediction before submitting.)

prediction: logZ_box ~ 159950 (parent T50 160150.1; tie to small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.73 (SIMBA ~1.60).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs, stride 30, full-scale estimates (mean x n_boxes; scratch/A/r18/*.log). T50 ref (ref50.log): chi2 0.715, {} 77256, {k1} 149952, {E} 145081, {k1,E} 157319 (actual 160150).
  G = 0.7 (this, G07.log): chi2 0.725, {k1} 147599 (-2.4k), {k1,E} 157101 (-218, within the ~0.3k stride noise; TNG +62, Astrid +88, Swift -96, SIMBA -272).
  G = 0.95 (G095.log): chi2 0.711, {k1} 149010, {k1,E} 157014 (-305). The fixed-G curve peaks near 0.8: 0.83 is already close to optimal.
  Failed, structural: fix k0 at its fold mean 0.63 (k0fix.log, 4 coeffs): SIMBA collapses (chi2 13.3; {k1,E} 126153, -31k; TNG/Swift/Astrid each +0.1..+0.8k).
    Per-box k0 adaptation is essential for SIMBA even though fold-mean k0 is stable (-0.175..-0.25): do not fix k0.
  Failed: free the tilt amplitude again (1.15 -> B, 6 coeffs; Bfree.log): chi2 0.93 (SIMBA 2.42), {} -15k, {k1} 145010 (-4.9k); pair not reached (timeout) but clearly worse.
  Honest note: no probe beats T50; T50 looks locally optimal in G, k0 and the tilt constant. Lane C's ainv (-12 at stride 60) and gsoft (-28) also lose.

runner-up: Add a sixth coefficient as a mid-k slope correction for the TNG/Swift (+0.8 sigma at k~1) vs SIMBA (-0.3 sigma) residual split, e.g. + H*D*(k/1.5)**2/(1+(k/1.5)**2)**2 (a localized k~1.5 bump, k^2 lead, bounded; unprobed).
decision: kept
