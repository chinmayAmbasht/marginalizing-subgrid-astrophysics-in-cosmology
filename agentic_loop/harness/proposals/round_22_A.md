# Round 22 — lane A proposal

parent: T63

idea: Combine rule (sibling T62, +50.3 over T56). Take T63 (T56 with the k0 prior narrowed to [0.02, 2]) and add T62's change to T56: the fixed high-k
  G deepening gets a sqrt(retained-fraction) weight, -0.55*D*(k/5)^4/(1+(k/5)^4) -> -0.72*D*(f_b/Omega_b_over_Omega_m)**0.5*(k/5)^4/(1+(k/5)^4).
  The two changes touch different parts: T63 changes the k0 prior range, and T62 changes the amplitude feature of the G term. The ejection term
  (with the 1.15 tilt), the k1 term and the k1 range are unchanged. 5 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.72*D*(f_b/Omega_b_over_Omega_m)**0.5*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.02, hi 2, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 is the same as for T62 and T63. Probe copy: agentic_loop/scratch/A/r22/combo.json. Set the hypothesis and prediction before submitting.)

prediction: logZ_box ~ 160770 (parent T63 160717.1, plus T62's +50; a near tie, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.725
  (SIMBA ~1.63). Floor if the pair misses sigma_fold: the {k1} level, ~151k.

evidence: Real-engine dry runs at stride 30, sets {k1} and {k1,E} (scratch/A/r22/dry22.py; logs combo.log and t63ref.log, run side by side).
  T63 reference (t63ref): chi2 0.731 (SIMBA 1.628), {k1} 147836, {k1,E} 156947.
  Combination (combo): chi2 0.725 (TNG 0.343, SIMBA 1.628, Astrid 0.514, Swift 0.416), {k1} 148769 (+933), {k1,E} 156745 (-202 scaled), SIMBA mode kept (k0 mu -0.149).
  The changes stack. The G-weight delta on T63 ({k1} +0.93k, pair -0.20k) repeats its delta on T56 ({k1} +0.91k, pair -0.25k at stride 30, and +50 at full scale).
  The k0-range delta on the T62 base (r21/ret05 -> combo: pair +176 scaled) matches T63's full-scale +191. Neither change is dropped.
  Honest note: the pair difference lies inside the ~0.3-0.5k stride-30 noise. Expect a tie to a small gain.

runner-up: Narrow the k0 prior on the high side only, [0.02, 2] -> [0.02, 1.2], on T63 (fold means log10 k0 -0.15..-0.23, so k0 ~0.6-0.7; unprobed). The low side stays open because [0.1, 5] flips SIMBA's mode.
decision: kept
