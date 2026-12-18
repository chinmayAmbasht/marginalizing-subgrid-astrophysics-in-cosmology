# Round 20 — lane B proposal

parent: T56

idea: Sharpen the onset of T56's fixed high-k deepening term, -0.55*D*(k/5)^4/(1+(k/5)^4) -> -0.55*D*(k/5)^6/(1+(k/5)^6).
  It touches only the shape exponent of the G term (same knee k = 5, same 0.55 constant, same D amplitude). The deepening then stays out of
  k < 4 (where the k1/E retained-gas step should act alone) and switches on more abruptly by k ~ 6-10. The ejection term (incl. the 1.15 tilt), the
  k1 term and both nl ranges are unchanged. 5 coefficients.
  Distinct from A (G constant 0.55 -> 0.47: amplitude retune, not shape) and C (ejection tilt 1.15 -> 1.0: other term). A's softer-shape probe
  ((k/5)^4/(1+(k/5)^2)^2) failed; this is the opposite direction, which A did not probe.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*((k/5)**6/(1 + (k/5)**6))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0: G term ~k^6 at small k, saturates at -0.55*D; k^2 lead from the k1 term; G-term end step 9.92 vs 8.67 ~ -0.0005 for D = 0.05, inside G0_U.
   Probe copy: scratch/B/r20/gsharp.expr.)

prediction: logZ_box ~ 160350 (parent T56 160525.7; tie to small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.73 (SIMBA ~1.63).
  Floor if the pair misses sigma_fold: the {k1} level, ~151k (the {k1} step is larger than T56's).

evidence: Real-engine dry runs, stride 30 (x~30 full scale), sets {}, k1, E, k1+E (scratch/B/dry12.py; logs scratch/B/r20/*.log); T56 ref = scratch/B/r19/g055.log
  ({k1} 4998.0, {k1,E} 5304.1, chi2 0.721).
  G sharp x^6 (gsharp.log): chi2 0.729 (SIMBA 1.63), SIMBA keeps T56's mode (k0 mu -0.15); {k1} 5032.1 (+34, ~+1k scaled), {k1,E} 5288.7 (-15, ~-0.47k), sigma 145 (safe promotion).
  Tilt retunes on T56 are flat: 1.0 5302.3 (-2), 1.3 5305.6 (+1.5), 1.5 5299.8 (-4; SIMBA chi2 1.90). (C holds the tilt; I dropped it.)
  Failed: G soft shape (k/5)^4/(1+(k/5)^2)^2 at 0.55 (gsoft.log): SIMBA mode switch (chi2 1.96), {k1,E} -23. Failed: G = 0.4 (g04.log): same SIMBA switch (chi2 1.95, k0 mu -0.125), {k1,E} -14.
  Honest note: every lever on T56 reads inside the ~0.3-0.5k stride-30 noise, whose sign was wrong for the last two G steps; gsharp is the only one that improves {k1}.

runner-up: Make the G-term amplitude steeper in the deficit, -0.55*D -> -0.55*D*(D/0.05)**0.25 (stronger inner deepening for strong-feedback boxes, pivot at D = 0.05; unprobed).
decision: kept
