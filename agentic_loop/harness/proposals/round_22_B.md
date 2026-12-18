# Round 22 — lane B proposal

parent: T63

idea: Widen the k1 prior on the low side and trim the unused high side: k1 [0.05, 30] -> [0.03, 20] (log). The expression is unchanged (T63 exactly),
  and k0 stays at T63's [0.02, 2]. This touches only the prior range of the k1 (retained-gas knee) scale. It is distinct from A's combination
  (T63 plus T62's sqrt(f_b/Obm) weight on the fixed G deepening, an expression change to the G term) and from T63's own change (the k0 range).
  Why: the stride-30 probes show the SIMBA fold is sensitive to the low edge of k1. Raising it to 0.1 hurts SIMBA (chi2 1.78), while lowering it to 0.03 helps
  (chi2 1.63 -> 1.54). With 41 nodes, [0.03, 20] also gives a slightly finer grid (0.071 dex vs 0.069; about the same) and drops the unused 20-30 tail.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.02, hi 2, spacing log}; k1 {lo 0.03, hi 20, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as for T63: the expression is unchanged. Probe copy: scratch/B/r22/t63.expr, with RNG=0.02,2,0.03,20.)

prediction: logZ_box ~ 160850 (parent T63 160717.1; a small gain to a tie, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.72
  (SIMBA ~1.54). Floor if the pair misses sigma_fold: the {k1} level, ~150k (gain/need 1.06 at stride 30, T63 1.08, which promoted at 1.64 at full scale).

evidence: Real-engine dry runs at stride 30 (scratch/B/dry12.py, logs in scratch/B/r22/*.log). The T63 reference is scratch/B/r21/k0b.log: {} 2681.9, {k1} 5000.5, {k1,E} 5308.3, chi2 0.731.
  k1 [0.03, 20] (k1w.log, this proposal): chi2 0.718 (SIMBA 1.54, TNG 0.39, Swift 0.44). {} 2602.2 (-80), {k1} 5030.0 (+30), {E} 4890.3, {k1,E} 5314.5 (+6.2, ~+0.19k scaled; SIMBA +10, TNG -2, Swift -1).
  Failed: k1 [0.1, 15] (k1n.log): SIMBA chi2 1.78, {} -291, {k1,E} 5304.0 (-4). k0 [0.02, 1.5] (k0c.log) and k0 [0.02, 3] (k0d.log) both flip SIMBA into the bad mode seen in R21's [0.1, 5]:
    chi2 0.83/0.78 (SIMBA 2.12/1.96), {} about -880, {k1,E} 5291.2/5289.8 (-17/-18). So T63's k0 [0.02, 2] is a narrow sweet spot. Leave the k0 range alone, including in A's combination.
  Honest note: +6 at stride 30 is inside the ~0.3k noise. T63's own probe (+4) had the right sign and gave +191 at full scale. Treat this as a tie to a small gain.

runner-up: Lower the k1 low edge alone, k1 [0.05, 30] -> [0.02, 30] (log), to test whether the SIMBA gain keeps growing as the low edge drops (unprobed; same lever, so it is only a fallback). The different-idea fallback is a k1-term knee exponent retune, (D/0.05)**0.75 -> **0.8 (unprobed).
decision: kept
