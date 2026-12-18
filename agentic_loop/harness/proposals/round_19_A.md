# Round 19 — lane A proposal

parent: T52

idea: Combine rule: T52 (T50 with the fixed G deepening 0.83 -> 0.7) plus the change of the improving sibling T54 (round 18 lane B, +8.7 over T50):
  narrow the k1 prior range from [0.05, 30] to [0.1, 10] (log). The expression of T52 is unchanged; only the k1 nl range changes (finer k1 grid with the
  same 41 nodes, no unused prior volume at the extremes). 5 coefficients (A, C, E lin; k0, k1 nl).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.7*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.1, hi 10, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T52: unchanged expression. Ready JSON (probe copy): agentic_loop/scratch/A/r19/combo.json — set hypothesis/prediction before submitting.)

prediction: logZ_box ~ 160250 (parent T52 160247.1; a tie, low confidence, |delta| < 0.3k), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.74 (SIMBA ~1.64).
  Floor if the pair misses sigma_fold: the {k1} level, ~148k (promotion margin expected ~1.6 as for T52 and T54).

evidence: Real-engine dry run, stride 30, full-scale estimates (scratch/A/r19/combo.log) vs the T52 form at the same stride (scratch/A/r18/G07.log):
  chi2 0.738 (T52 0.725; SIMBA 1.64 vs 1.60), {k1} 147965 (+366), {k1,E} 157021 (-80; TNG +25, SIMBA -43, Astrid -88, Swift +26), pair gain 9.1k vs T52's 9.5k.
  Both deltas are inside the ~0.3k stride-30 noise (in R18 the stride-30 k1-range probe on T50 read -0.45k scaled, the full run gave +9), so the change stacks
  neutrally: no sign that it breaks the k1/E promotion. Fold mu k1 (log10) -0.07..0.45, well inside [0.1, 10]. Not dropped.

runner-up: Push the fixed G deepening further down on T52, -0.7*D*(k/5)**4/(1+(k/5)**4) -> -0.6*D*(k/5)**4/(1+(k/5)**4) (R18 lesson: the fixed-G optimum is at or below 0.7; unprobed).
decision: kept
